"""How each leaderboard version scores a run.

Both versions match a run against reference PTAs built from the same donor runs
(references/v1.json, five draws) and average the five draws.

  v1     quality: the AgentLens quality score against the PTA merged from the k
         donors (0.25 coverage + 0.25 coherence + 0.18 stage completeness
         + 0.12 workflow similarity + 0.10 F1 + 0.10 outcome)

  v1.1   quality = 0.75 x reference + 0.25 x edit location, both 0-100 and
         without the outcome:
         reference       the AgentLens score without its outcome term, matched
                         against the consensus core of the reference: the steps
                         that at least 2 donors actually took. A merged state
                         counts a donor only if that donor has a semantically
                         equivalent state (AgentLens' state equivalence), with
                         terminal labels compared without "cd DIR &&" and
                         environment prefixes. Paths end where at least 2 donors
                         end (where possible). A run is measured against what
                         the known-good runs share, so the score does not
                         depend on run length.
         edit location   how much of its closest donor footprint (the set of
                         functions one known-good run changed) the run also
                         changed, with partial credit for neighbouring functions
                         in the call graph and for the same file (edits.py). It
                         asks whether the run contains a known fix, whatever
                         route it took. A run with no detected edit is scored on
                         the reference alone.

Usage:
    reference = build_reference(version, donor_traces, task)
    parts = score_parts(version, candidate, reference, passed)   # {"quality", "reference", "location"}
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from swe_trace_sdk import match, trace as trace_api
from swe_trace_sdk.equivalence import StateEquivalence
from swe_trace_sdk.models import Trace, Transition

import edits

VERSIONS = ("v1", "v1.1")
CORE_MIN_DONORS = 2
CORE_MAX_PATHS = 200
LOCATION_WEIGHT = 0.25

_CMD_PREFIX = re.compile(r"^\s*(?:(?:cd|source|export|pushd)\s+[^&;]+(?:&&|;)\s*|[A-Za-z_][A-Za-z0-9_]*=\S*\s+)+")


@dataclass
class Reference:
    """A reference for one task and draw: the merged PTA, and for v1.1 its consensus core and edit locations."""
    merged: Trace
    core: Trace | None = None
    info: dict = field(default_factory=dict)
    task: str | None = None
    footprints: list | None = None   # each donor's edited (file, function) locations


# ── Building references ───────────────────────────────────────────────────

def tag_donor(tr: Trace, tag: str) -> Trace:
    """Copy of a trace whose state ids carry the donor tag, so merged states record their donors."""
    out = Trace(metadata=dict(tr.metadata))
    rename = {sid: f"{tag}:{sid}" for sid in tr.states}
    for sid, s in tr.states.items():
        s2 = trace_api._copy_state(s, rename[sid])
        out.states[s2.state_id] = s2
    out.initial_state = rename.get(tr.initial_state, tr.initial_state)
    out.transitions = [
        Transition(t.transition_id, rename.get(t.from_state, t.from_state), rename.get(t.to_state, t.to_state),
                   t.action_type, dict(t.action_data or {}), t.step, dict(t.metadata or {}))
        for t in tr.transitions
    ]
    return out


def normalize_terminal_labels(tr: Trace) -> Trace:
    """Copy of a trace whose terminal states are labelled by their first real command.

    The SDK labels a terminal state by the command's first word, so
    "cd /testbed && pytest" becomes terminal:cd and unrelated commands share a
    label (and get consolidated when PTAs merge).
    """
    out = Trace(initial_state=tr.initial_state, metadata=dict(tr.metadata),
                transitions=list(tr.transitions), branches=dict(tr.branches))
    for sid, s in tr.states.items():
        s2 = trace_api._copy_state(s, sid)
        entry = getattr(s, "log_entry", None)
        cmd = (getattr(entry, "args", None) or {}).get("command", "") if entry else ""
        if (s2.resulting_state or "").startswith("terminal:") and cmd.strip():
            stripped = _CMD_PREFIX.sub("", cmd).strip() or cmd.strip()
            s2.resulting_state = "terminal:" + re.sub(r"^python[\d.]*$", "python", stripped.split()[0].lower())
        out.states[sid] = s2
    return out


def merge_donors(donors: list[Trace]) -> Trace:
    """The merged reference PTA (v1), with each state's donors recorded."""
    return trace_api.merge([tag_donor(d, f"d{i}") for i, d in enumerate(donors)], use_llm=False)


def _donor_of(state_id: str) -> str:
    return state_id.split(":", 1)[0]


def semantic_support(merged: Trace, donors: dict[str, Trace]) -> dict[str, set[str]]:
    """For each merged state, the donors that have a semantically equivalent state."""
    eq = StateEquivalence(use_llm=False)
    donor_states = {tag: [s for s in tr.states.values() if s.log_entry] for tag, tr in donors.items()}
    support: dict[str, set[str]] = {}
    for sid, s in merged.states.items():
        if sid == merged.initial_state or not s.log_entry:
            support[sid] = set(donors)
            continue
        support[sid] = {tag for tag, states in donor_states.items() if any(eq.check(s, t).equivalent for t in states)}
    return support


def core_reference(merged: Trace, donors: dict[str, Trace], min_support: int = CORE_MIN_DONORS) -> tuple[Trace, dict]:
    """The merged PTA restricted to the steps that at least min_support donors took.

    Dropped states are contracted: every kept state links to the kept states
    reachable from it through dropped states only. A kept state is a terminal
    when at least min_support donors' runs end at it or after it through
    dropped states. Returns (core, info); falls back to terminals from a single
    donor, then to the merged PTA, when no root-to-terminal path survives.
    """
    support = semantic_support(merged, donors)
    keep = sorted((sid for sid in merged.states if sid == merged.initial_state or len(support[sid]) >= min_support),
                  key=lambda s: (merged.states[s].step, s))
    keep_set = set(keep)
    out_edges: dict[str, list[Transition]] = defaultdict(list)
    for t in merged.transitions:
        out_edges[t.from_state].append(t)
    ends_at: dict[str, set[str]] = {}   # real terminal -> donors whose run ends there
    for sid in merged.metadata.get("real_terminal_ids", []):
        ends_at[sid] = {_donor_of(o) for o in merged.states[sid].metadata.get("original_ids", []) if ":" in o} or {"?"}

    edges: list[tuple[str, str, Transition]] = []
    ending: dict[str, set[str]] = {}
    for sid in keep:
        ending[sid] = set(ends_at.get(sid, set()))
        stack, visited = list(out_edges[sid]), set()
        while stack:
            t = stack.pop()
            if t.to_state in visited:
                continue
            visited.add(t.to_state)
            if t.to_state in keep_set:
                edges.append((sid, t.to_state, t))
            else:
                ending[sid] |= ends_at.get(t.to_state, set())
                stack.extend(out_edges[t.to_state])

    def build(min_ending: int) -> Trace:
        core = Trace(metadata={k: v for k, v in merged.metadata.items() if k != "real_terminal_ids"})
        core.initial_state = merged.initial_state
        for sid in keep:
            core.states[sid] = merged.states[sid]
        seen = set()
        for a, b, t in sorted(edges, key=lambda e: (merged.states[e[0]].step, e[0], merged.states[e[1]].step, e[1])):
            if (a, b) not in seen:
                seen.add((a, b))
                # zero-padded ids, because the matcher orders transitions by id as strings
                core.transitions.append(Transition(f"c{len(core.transitions):05d}", a, b, t.action_type,
                                                   dict(t.action_data or {}), merged.states[b].step))
        core.metadata["real_terminal_ids"] = [s for s in keep if len(ending[s]) >= min_ending]
        return core

    for min_ending, label in ((min_support, ""), (1, "terminals from one donor")):
        core = build(min_ending)
        if len(core.states) >= 2 and match._enumerate_paths(core, max_paths=1):
            n_paths = len(match._enumerate_paths(core, max_paths=CORE_MAX_PATHS + 1))
            return core, {"fallback": label, "states": len(core.states), "paths_capped": n_paths > CORE_MAX_PATHS}
    return merged, {"fallback": "merged PTA", "states": len(merged.states), "paths_capped": False}


def trace_states(tr: Trace) -> list[dict]:
    """A trace's tool-call states as dicts, in step order (the shape edits.py reads)."""
    return sorted((s.to_dict() for s in tr.states.values() if s.log_entry), key=lambda s: s["step"])


def build_reference(version: str, donors: list[Trace], task: str | None = None) -> Reference:
    if version == "v1":
        return Reference(merged=merge_donors(donors))
    if version == "v1.1":
        normalized = {f"d{i}": normalize_terminal_labels(d) for i, d in enumerate(donors)}
        merged = trace_api.merge([tag_donor(d, tag) for tag, d in normalized.items()], use_llm=False)
        core, info = core_reference(merged, normalized)
        footprints = [edits.edit_loci(trace_states(d), task) for d in donors]
        return Reference(merged=merged, core=core, info=info, task=task, footprints=footprints)
    raise ValueError(f"unknown leaderboard version {version!r}; known: {VERSIONS}")


# ── Scores ────────────────────────────────────────────────────────────────

def reference_score(version: str, candidate: Trace, ref: Reference, passed: bool) -> float:
    """v1: the AgentLens quality score (integer, with its outcome term).
    v1.1: the outcome-free AgentLens score against the consensus core (one decimal)."""
    if version == "v1":
        result = match.run(candidate, ref.merged, use_llm=False)
        return float(match.quality_assessment(result, candidate, ref.merged, passed=passed).quality_score)
    if version == "v1.1":
        m = match.run(normalize_terminal_labels(candidate), ref.core, use_llm=False, max_paths=CORE_MAX_PATHS).metrics
        free = (0.25 * m.coverage_percent + 25 * m.coherence_score + 18 * m.stage_completeness
                + 12 * m.workflow_similarity + 0.10 * m.f1_score) / 0.9
        return round(max(0.0, min(100.0, free)), 1)
    raise ValueError(f"unknown leaderboard version {version!r}; known: {VERSIONS}")


def score_parts(version: str, candidate: Trace, ref: Reference, passed: bool) -> dict:
    """The score of one run: {"quality"} for v1; {"quality", "reference", "location"} for v1.1."""
    reference = reference_score(version, candidate, ref, passed)
    if version == "v1":
        return {"quality": reference}
    location = edits.location_score(edits.edit_loci(trace_states(candidate), ref.task), ref.footprints, ref.task)
    quality = reference if location is None else (1 - LOCATION_WEIGHT) * reference + LOCATION_WEIGHT * location
    return {"quality": round(quality, 1), "reference": reference, "location": location}


def score_run(version: str, candidate: Trace, donors: list[Trace], passed: bool, task: str | None = None) -> float:
    """Quality of one run against the reference built from donors."""
    return score_parts(version, candidate, build_reference(version, donors, task), passed)["quality"]

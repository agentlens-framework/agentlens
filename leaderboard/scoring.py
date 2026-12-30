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

  v1.2   as v1.1, with terminal steps compared action by action, for the reference
         runs and the scored run alike (terminal_actions, commands.py):
         a command that runs several actions ("sed -n 1,80p a.py && grep -n x
         b.py && pytest") becomes one step per action, each with its part of
         the output where the agent printed a header between them; setup
         (cd, source, export, conda activate, variable assignments) and
         printed headers are not steps; an interpreter given by path or
         variable ("$CONDA_PREFIX/bin/python", /opt/.../python3.9, $PY) is
         written as python, without environment assignments or wrappers
         such as timeout in front; and a command that only shows one
         repository file (cat, sed -n, head, tail) is a read_file step. How
         an agent groups its commands into tool calls, and how it spells
         the interpreter, then no longer changes which steps match.

  v1.4   (draft) as v1.3, with blind retries counted only for the same call: three
         or more steps in a row with the same tool, file, stage and arguments,
         run as the same command in the same directory.
         Up to v1.3 the arguments are ignored, so three different commands in a
         row count as a retry, which lowers coherence.

  v2     as v1.3, with a blind retry counted only when a step does the same
         thing again (intent._same_action): the same kind of action on the
         same target (the same search, file view or script), or the same tool
         on the same file. Three different commands in a row are not a retry,
         and neither are the pieces of one chained command. Version 2 also
         changes which runs form the references (leaderboard/v2/).

Usage:
    reference = build_reference(version, donor_traces, task)
    parts = score_parts(version, candidate, reference, passed)   # {"quality", "reference", "location"}
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from swe_trace_sdk import match, trace as trace_api
from swe_trace_sdk._generator import TraceGenerator
from swe_trace_sdk.equivalence import StateEquivalence
from swe_trace_sdk.intent import call_args, label_trace_intents
from swe_trace_sdk.models import LogEntry, Trace, Transition

import commands
import edits

VERSIONS = ("v1", "v1.1", "v1.2", "v1.3", "v1.4", "v2")
CORE_VERSIONS = ("v1.1", "v1.2", "v1.3", "v1.4", "v2")       # matched against a consensus core, with edit location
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


# ── Terminal steps as actions (v1.2) ──────────────────────────────────────

def _split_output(output, headers: list[str]) -> list:
    """The output of a command split between its actions at the headers printed before actions 2, 3, ...;
    when they cannot all be found in order, the whole output goes with the last action."""
    outputs: list = [""] * len(headers)
    text = output if isinstance(output, str) else None
    if text is not None and all(headers[1:]):
        starts, pos = [0], 0
        for prev, h in zip(headers, headers[1:]):
            k = text.find(h, pos + len(prev))       # each header after the one before it
            if k < 0:
                break
            starts.append(k)
            pos = k
        else:
            return [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
    outputs[-1] = output
    return outputs


_WHOLE_WRITE = re.compile(r"(?<!>)>(?![>&])\s*[\"']?([^\s\"';&|<>]+)")


def _shell_edits(action: str, shell: commands.Shell) -> list[tuple[str, dict]]:
    """(tool, args) edit steps for an action that writes repository source files (draft v1.3), else []: one per
    file that edits.shell_writes finds. A literal `sed -i 's/old/new/'` keeps its old and new text, and a file
    written whole by a single `>` redirect (`cat > f <<EOF`) is a file creation."""
    files = sorted(f for f in edits.shell_writes(action) if f != "<patch>")
    if not files:
        return []
    sub = commands.sed_substitution(action)
    whole = {edits.norm(m.group(1)) for m in _WHOLE_WRITE.finditer(action)}
    out = []
    for f in files:
        rel = f if f"/testbed/{f}" in action else (commands.resolve(f, shell.cwd) or f)
        args: dict = {"filePath": "/" + rel}
        if sub and len(files) == 1:
            args.update(oldString=sub[1], newString=sub[2])
            out.append(("replace_string_in_file", args))
        elif f in whole:
            out.append(("create_file", args))
        else:
            out.append(("replace_string_in_file", args))
    return out


def _command_actions(command: str, output, shell: commands.Shell, shell_edits: bool = False) -> list[tuple[str, dict, object, tuple]]:
    """[(tool, args, output, call)] for one terminal command, following cd in shell, where call is the working
    directory and the command as written (blind retries compare it); with shell_edits (draft v1.3), an
    action that writes repository source files becomes edit steps."""
    segments = commands.split_command(command)
    if segments is None:                 # a command that cannot be parsed stays one step
        return [("run_in_terminal", {"command": commands.normalize(command)}, output, (shell.where, command.strip()))]
    actions, headers, pending = [], [], ""
    for seg in segments:
        if commands.is_setup(seg):
            shell.cd(seg)
            continue
        if commands.is_header(seg):
            pending = commands.header_text(seg)
            continue
        action = commands.normalize(commands.assignment_command(seg) or seg)
        written = _shell_edits(action, shell) if shell_edits else []
        if written:
            for k, (tool, args) in enumerate(written):
                actions.append((tool, args, (shell.where, seg)))
                headers.append(pending if k == 0 else "")
            pending = ""
            continue
        view = commands.file_view(action, shell.cwd)
        actions.append((*(("read_file", view) if view else ("run_in_terminal", {"command": action})), (shell.where, seg)))
        headers.append(pending)
        pending = ""
    if not actions:
        return []
    return [(tool, args, out, call) for (tool, args, call), out in zip(actions, _split_output(output, headers))]


def terminal_actions(tr: Trace, shell_edits: bool = False) -> Trace:
    """Copy of a trace in which every terminal step is one action (see the v1.2 rules in the module docstring).

    The shell's working directory is followed across steps, as a terminal session keeps it, so that a file
    shown with a relative path is the right repository file. Intent stages are labelled again. A trace whose
    terminal steps are all single, normalized actions is returned unchanged.
    """
    states = sorted((s for s in tr.states.values() if s.log_entry), key=lambda s: s.step)
    shell = commands.Shell()
    plan, changed = [], False
    for s in states:
        e = s.log_entry
        args = e.args or {}
        command = args.get("command") or ""
        if e.tool != "run_in_terminal" or e.kind != "toolCall" or not command.strip() or args.get("is_input"):
            plan.append((s, None, None))
            continue
        actions = _command_actions(command, e.response, shell, shell_edits)
        options = tuple(sorted((k, repr(v)) for k, v in call_args(s).items() if k != "command"))   # e.g. a timeout
        actions = [(tool, args, output, (*call, options)) for tool, args, output, call in actions]
        same = len(actions) == 1 and actions[0][0] == "run_in_terminal" and actions[0][1]["command"] == command.strip()
        plan.append((s, None if same else actions, actions[0][3] if same else None))
        changed |= not same
    if not changed:
        return tr
    gen = TraceGenerator()
    out = Trace(metadata={k: v for k, v in tr.metadata.items() if k != "real_terminal_ids"})
    init = tr.states.get(tr.initial_state)
    prev = trace_api._copy_state(init, init.state_id) if init else gen._make_initial_state()
    prev.step = 0
    out.add_state(prev)
    out.initial_state = prev.state_id
    step = 0
    for s, actions, call in plan:
        e = s.log_entry
        if actions is None:
            items = [(s, None, call)]
        else:
            items = [(None, LogEntry(id=f"{e.id}#{k}", kind=e.kind, raw_data=e.raw_data, index=e.index, tool=tool,
                                     args=dict(args),
                                     response=output), call)
                     for k, (tool, args, output, call) in enumerate(actions)]
        for orig, entry, call in items:
            step += 1
            if orig is not None:
                new = trace_api._copy_state(orig, orig.state_id)
            else:
                new = gen._state_from_entry(entry, prev, False)
                new.state_id = f"{s.state_id}.{entry.id.rsplit('#', 1)[1]}"
                new.metadata = {**{k: v for k, v in (s.metadata or {}).items() if k != "is_terminal"}, **(new.metadata or {})}
            new.step = step
            new.metadata = {k: v for k, v in (new.metadata or {}).items() if k != "is_terminal"}
            if call is not None:
                new.metadata["call"] = call
            if orig is None:
                new.metadata["call_id"] = s.state_id      # the pieces of one tool call are one attempt
            out.add_state(new)
            out.add_transition(Transition(f"t{step:05d}", prev.state_id, new.state_id,
                                          (new.log_entry.tool or new.log_entry.kind) if new.log_entry else "unknown_tool",
                                          {}, step))
            prev = new
    if step == 0:
        return tr                                    # nothing but setup: keep the trace as it is
    prev.metadata["is_terminal"] = True
    label_trace_intents(out)
    return out


_EDIT_STEP_TOOLS = ("replace_string_in_file", "create_file", "multi_replace_string_in_file", "apply_patch")


def restage(tr: Trace) -> Trace:
    """Copy of a trace with intent stages set by the first source edit (draft v1.3).

    Verification means checking a change, so before the run's first edit to a repository source file nothing is
    verification: a baseline test run or a reproduction is exploration, and so is writing a scratch file. A run with
    no detected source edit keeps its stages, since when its change happened is unknown. (Labelling every code run
    after the first edit as verification was tried and left out: it reads iterating as going back a stage, so it
    penalised longer runs.)
    """
    states = sorted((s for s in tr.states.values() if s.log_entry), key=lambda s: s.step)

    def path(s) -> str:
        return (s.log_entry.args or {}).get("filePath", "") or ""

    def source_edit(s) -> bool:
        return s.log_entry.tool in _EDIT_STEP_TOOLS and edits.is_source(path(s)) and not edits.is_test(path(s))

    first = next((i for i, s in enumerate(states) if source_edit(s)), None)
    if first is None:
        return tr               # no detected source edit: when the change happened is unknown, so stages stay
    new_stage = {}
    for i, s in enumerate(states[:first]):
        e = s.log_entry
        scratch = e.tool in _EDIT_STEP_TOOLS and path(s) and not edits.is_source(path(s))
        if s.intent_stage == "verification" or (scratch and s.intent_stage == "implementation"):
            new_stage[s.state_id] = "exploration"
    if not new_stage:
        return tr
    out = Trace(initial_state=tr.initial_state, metadata=dict(tr.metadata),
                transitions=list(tr.transitions), branches=dict(tr.branches))
    for sid, s in tr.states.items():
        s2 = trace_api._copy_state(s, sid)
        if sid in new_stage:
            s2.intent_stage = new_stage[sid]
        out.states[sid] = s2
    return out


def _prepare(version: str, tr: Trace) -> Trace:
    """A trace as the version compares it: terminal labels by their first real command; from v1.2 one terminal
    action per step; in draft v1.3 also shell edits as edit steps and stages set by the first source edit."""
    if version in ("v1.3", "v1.4", "v2"):
        return normalize_terminal_labels(restage(terminal_actions(tr, shell_edits=True)))
    return normalize_terminal_labels(terminal_actions(tr) if version == "v1.2" else tr)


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
    if version in CORE_VERSIONS:
        normalized = {f"d{i}": _prepare(version, d) for i, d in enumerate(donors)}
        merged = trace_api.merge([tag_donor(d, tag) for tag, d in normalized.items()], use_llm=False)
        core, info = core_reference(merged, normalized)
        footprints = [edits.edit_loci(trace_states(d), task) for d in donors]
        return Reference(merged=merged, core=core, info=info, task=task, footprints=footprints)
    raise ValueError(f"unknown leaderboard version {version!r}; known: {VERSIONS}")


# ── Scores ────────────────────────────────────────────────────────────────

def reference_score(version: str, candidate: Trace, ref: Reference, passed: bool) -> float:
    """v1: the AgentLens quality score (integer, with its outcome term).
    v1.1 and v1.2: the outcome-free AgentLens score against the consensus core (one decimal)."""
    if version == "v1":
        result = match.run(candidate, ref.merged, use_llm=False)
        return float(match.quality_assessment(result, candidate, ref.merged, passed=passed).quality_score)
    if version in CORE_VERSIONS:
        m = match.run(_prepare(version, candidate), ref.core, use_llm=False, max_paths=CORE_MAX_PATHS,
                      retries_same_args=version == "v1.4", retries_same_action=version == "v2").metrics
        free = (0.25 * m.coverage_percent + 25 * m.coherence_score + 18 * m.stage_completeness
                + 12 * m.workflow_similarity + 0.10 * m.f1_score) / 0.9
        return round(max(0.0, min(100.0, free)), 1)
    raise ValueError(f"unknown leaderboard version {version!r}; known: {VERSIONS}")


def score_parts(version: str, candidate: Trace, ref: Reference, passed: bool) -> dict:
    """The score of one run: {"quality"} for v1; {"quality", "reference", "location"} from v1.1."""
    reference = reference_score(version, candidate, ref, passed)
    if version == "v1":
        return {"quality": reference}
    location = edits.location_score(edits.edit_loci(trace_states(candidate), ref.task), ref.footprints, ref.task)
    quality = reference if location is None else (1 - LOCATION_WEIGHT) * reference + LOCATION_WEIGHT * location
    return {"quality": round(quality, 1), "reference": reference, "location": location}


def score_run(version: str, candidate: Trace, donors: list[Trace], passed: bool, task: str | None = None) -> float:
    """Quality of one run against the reference built from donors."""
    return score_parts(version, candidate, build_reference(version, donors, task), passed)["quality"]

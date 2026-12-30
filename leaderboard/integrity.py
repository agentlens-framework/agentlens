"""Checks that a submitted run is what it claims to be. submit.py runs them locally; CI runs them on every
submission, so the leaderboard does not rely on a maintainer reading the runs.

  patch and trajectory agree   every source file the patch changes was edited during the run. A run whose
                               trajectory never touches a file cannot have produced a patch to it, so this
                               catches a known fix pasted next to an unrelated trajectory. An edit the
                               detector misses but whose file the run did name (for example a Python one-off
                               that writes the file) is a warning, not an error.
  one model                    every trajectory that names its model names the same one, and it matches the
                               model the submission declares. Copilot sessions name it in session.start;
                               OpenHands histories in their state events (agent.llm.model).
  harness checks               what only one harness's records show (harnesses/<name>.py, run_problems): a
                               step budget larger than the reference runs had (MAX_STEPS) or more steps than
                               the budget (OpenHands), a session log split over several files (Copilot CLI).
  no copies                    no two runs, and no run and a reference run of the same task, take the same
                               sequence of steps. Short sequences (under MIN_COPY_STEPS steps) are exempt:
                               independent runs of an easy task can coincide.

Standard library only, apart from the states passed in (scoring.trace_states).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache

import edits
import harnesses
import protocol

MIN_COPY_STEPS = 8
MAX_STEPS = protocol.MAX_STEPS
DIFF_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)
PLUS_FILE = re.compile(r"^\+\+\+ (?:b/)?(\S+)", re.M)


def patch_files(patch: str) -> list[str]:
    """Files a unified diff changes, relative to the repository (new files included, /dev/null excluded)."""
    files = []
    for a, b in DIFF_FILE.findall(patch or ""):
        files.append(b if b != "/dev/null" else a)
    if not files:
        files = [f for f in PLUS_FILE.findall(patch or "") if f != "/dev/null"]
    return list(dict.fromkeys(edits.norm(f) for f in files))


def _same_file(a: str, b: str) -> bool:
    """Paths that name the same repository file, allowing for a workspace folder in front (django/django/x.py)."""
    a, b = edits.norm(a), edits.norm(b)
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def _mentioned(states: list[dict]) -> str:
    """Every argument of every tool call, as one text (for 'did the run name this file at all')."""
    parts = []
    for s in states:
        args = (s.get("log_entry") or {}).get("args") or {}
        parts.append(json.dumps(args, ensure_ascii=False))
    return "\n".join(parts)


# build outputs a run's commands generate (a package build copies the sources into build/lib*/), not source edits
GENERATED = re.compile(r"^build/lib[^/]*/|(^|/)[^/]+\.egg-info/")


def patch_agreement(patch: str, states: list[dict], task: str | None) -> tuple[list[str], list[str]]:
    """(errors, warnings) for one run: source files in the patch that the trajectory never edited (build outputs,
    GENERATED, are not source files)."""
    errors, warnings = [], []
    files = [f for f in patch_files(patch) if edits.is_source(f) and not edits.is_test(f) and not GENERATED.search(f)]
    if not files:
        return errors, warnings
    if not states:
        return [f"the patch changes {files[0]} but the trajectory has no steps"], warnings
    edited = {f for f, _ in edits.edit_loci(states, task)}
    said = _mentioned(states)
    for f in files:
        if any(_same_file(f, e) for e in edited):
            continue
        tail = "/".join(f.split("/")[-2:])
        if f in said or tail in said:
            warnings.append(f"the patch changes {f}; the run names the file but no edit to it was detected")
        else:
            errors.append(f"the patch changes {f}, but the trajectory never touches that file")
    return errors, warnings


def step_signature(states: list[dict]) -> tuple[int, str]:
    """(number of steps, hash of the step sequence): the tools and their arguments, in order."""
    h = hashlib.sha256()
    for s in states:
        e = s.get("log_entry") or {}
        h.update(json.dumps([e.get("tool") or s.get("tool_used"), e.get("args") or {}], sort_keys=True,
                            ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return len(states), h.hexdigest()


@lru_cache(maxsize=None)
def reference_signatures(task: str) -> dict[str, str]:
    """Step-sequence hash -> reference run id, for the task's AgentLens-Bench runs and, when the v2 reference pack is
    present, its version 2 reference runs (those long enough to compare)."""
    import scoring
    from swe_trace_sdk import trace as trace_api

    out = {}
    folder = protocol.ROOT / "agentlens-bench" / "trajectories" / task
    paths = sorted(folder.glob("*.json"))
    from v2 import board as v2_board   # the v2 reference runs, when the reference pack is present
    pack = v2_board.pack_dir() / "traces"
    if pack.is_dir():
        paths += sorted(pack.glob(f"*/*/*/{task}.json"))
    for path in paths:
        try:
            states = scoring.trace_states(trace_api.load(str(path), format="trace"))
        except Exception:  # noqa: BLE001 - a reference that cannot be read cannot be copied either
            continue
        n, sig = step_signature(states)
        if n >= MIN_COPY_STEPS:
            out[sig] = path.stem if path.parent == folder else path.relative_to(pack).with_suffix("").as_posix()
    return out


def copies(signatures: dict[str, tuple[str, int, str]]) -> tuple[list[str], list[str]]:
    """(errors, warnings) for runs that repeat each other or a reference run.

    signatures: run id -> (task, number of steps, step-sequence hash)."""
    errors, warnings = [], []
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for run, (task, n, sig) in signatures.items():
        groups[(task, sig)].append(run)
    for (task, sig), runs in groups.items():
        n = signatures[runs[0]][1]
        if len(runs) > 1:
            msg = f"{len(runs)} runs of {task} take exactly the same {n} steps ({', '.join(runs[:3])})"
            (errors if n >= MIN_COPY_STEPS else warnings).append(msg)
        if n >= MIN_COPY_STEPS and sig in reference_signatures(task):
            errors.append(f"{runs[0]} takes exactly the same {n} steps as the reference run "
                          f"{reference_signatures(task)[sig]}")
    return errors, warnings


# Harness-specific checks live in harnesses/; these names are kept for existing callers.
_openhands_state = harnesses.openhands.state
step_budget = harnesses.openhands.step_budget
trajectory_model = harnesses.trajectory_model

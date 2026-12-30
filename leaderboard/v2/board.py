"""The AgentLens-Bench v2 leaderboard as the submission scripts see it.

    CONFIG          id, label, the references file, the scoring rule, tier cutoffs and table rules
    tasks()         the 100 tasks
    references()    references/v2.json (written by publish_references.py)
    reference_sets(draw_refs, task)
                    the reference sets a submitted run of the task is scored against in one draw: the board
                    models' own sets (each without one model's runs), as the entries on the board are scored;
                    sets that needed the fallback or have fewer than MIN_DONORS runs are skipped, and if none is
                    left the pooled "_submission" donors are used; a task no model passes has no reference
                    (("none", []): the run is not scored, and counts as a pass or a fail as on the board)
    donor_path(refs, donor, pack)
                    where a donor's trace is: in agentlens-bench (version 1 runs) or in the reference pack
    pack_dir()      the reference pack folder: $AGENTLENS_V2_PACK, else agentlens-bench-v2/ in the repository

Standard library only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEADERBOARD = HERE.parent
ROOT = LEADERBOARD.parent
REFERENCES = LEADERBOARD / "references" / "v2.json"
CUTOFFS = LEADERBOARD / "results" / "v2_cutoffs.json"
MIN_DONORS = 2
SUBMISSION = "_submission"


def _cutoffs() -> dict:
    return json.loads(CUTOFFS.read_text(encoding="utf-8"))["cutoffs"]


CONFIG = {
    "id": "v2",
    "label": "Version 2",
    "reference_version": "v2",
    "scoring": "v2",                  # scoring.py's version: the v1.3 comparison plus the v2 blind-retry rule
    "task_weighted": True,
    "unlucky_fail": True,
    "different_route": True,
    "run_tiers": True,
}


def config() -> dict:
    return {**CONFIG, "thresholds": _cutoffs()}


def references() -> dict:
    if not REFERENCES.is_file():
        raise SystemExit(f"{REFERENCES.relative_to(ROOT)} not found (written by leaderboard/v2/publish_references.py)")
    return json.loads(REFERENCES.read_text(encoding="utf-8"))


def tasks() -> list[str]:
    return list(references()["tasks"])


def reference_sets(draw_refs: dict, task: str) -> list[tuple[str, list[str]]]:
    entry = draw_refs[task]
    sets = [(m, s["donors"]) for m, s in sorted(entry["sets"].items())
            if not s["fallback"] and len(s["donors"]) >= MIN_DONORS]
    if sets:
        return sets
    # no passing run of any model: there is no reference, and the run is not scored (as on the board)
    return [("all", entry[SUBMISSION])] if entry[SUBMISSION] else [("none", [])]


def pack_dir() -> Path:
    return Path(os.environ.get("AGENTLENS_V2_PACK") or ROOT / "agentlens-bench-v2")


def donor_path(refs: dict, donor: str, pack: Path | None = None) -> Path:
    info = refs["donors"][donor]
    if info["path"].startswith("agentlens-bench/"):
        return ROOT / info["path"]
    return (pack or pack_dir()) / info["path"]

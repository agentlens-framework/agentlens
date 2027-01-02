"""The AgentLens-Bench v2 leaderboards as the submission scripts see them.

Every version with "board": "v2" in versions.json (Version 2, 2.1, ...) is one of these leaderboards. Each keeps its
own files, named by its id (files()): its scores, cutoffs, evidence and run table in results/, and its references in
references/<id>.json. Submissions go to the newest one, CURRENT; earlier ones keep their pages.

    IDS, CURRENT    the ids of these versions (newest first), and the newest
    is_board(id)    whether a leaderboard version is one of them
    files(id)       the version's files
    config(id)      id, label, the references file, the scoring rule, tier cutoffs and table rules
    tasks(id)       the 100 tasks
    references(id)  references/<id>.json (written by reference_pack.py publish)
    reference_sets(draw_refs, task)
                    the reference sets a submitted run of the task is scored against in one draw: the board
                    models' own sets (each without one model's runs), as the entries on the board are scored;
                    sets that needed the fallback or have fewer than MIN_DONORS runs are skipped, and if none is
                    left the pooled "_submission" donors are used; a task no model passes has no reference
                    (("none", []): the run is not scored, and counts as a pass or a fail as on the board)
    donor_path(refs, donor, pack, id)
                    where a donor's trace is: in agentlens-bench (version 1 runs) or in the reference pack
    pack_dir(id)    the reference pack folder: $AGENTLENS_V2_PACK, else agentlens-bench-<id>/ in the repository

Standard library only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEADERBOARD = HERE.parent
ROOT = LEADERBOARD.parent
VERSIONS = LEADERBOARD / "versions.json"
MIN_DONORS = 2
RUNS_PER_TASK = 5                   # runs of every task an entry on the table has, as a submission must
SUBMISSION = "_submission"


def _entries() -> list[dict]:
    return [v for v in json.loads(VERSIONS.read_text(encoding="utf-8"))["versions"] if v.get("board") == "v2"]


IDS = tuple(v["id"] for v in _entries())          # newest first, as versions.json lists them
CURRENT = IDS[0]


def is_board(version: str) -> bool:
    return version in IDS


def files(version: str = CURRENT) -> dict[str, Path]:
    results = LEADERBOARD / "results"
    return {"scores": results / f"{version}_scores.csv",
            "scored_references": results / f"{version}_scores.references.json",
            "cutoffs": results / f"{version}_cutoffs.json",
            "evidence": results / f"{version}_tier_evidence.json",
            "review": results / f"{version}_blind_review.json",
            "review_runs": results / f"{version}_blind_review_runs.csv",
            "runs": results / f"{version}_runs.csv",
            "references": LEADERBOARD / "references" / f"{version}.json"}


REFERENCES = files()["references"]
CUTOFFS = files()["cutoffs"]

CONFIG = {
    "scoring": "v2",                  # scoring.py's version: the v1.3 comparison plus the v2 blind-retry rule
    "task_weighted": True,
    "unlucky_fail": True,
    "different_route": True,
    "run_tiers": True,
}


def config(version: str = CURRENT) -> dict:
    label = next(v["label"] for v in _entries() if v["id"] == version)
    cutoffs = json.loads(files(version)["cutoffs"].read_text(encoding="utf-8"))["cutoffs"]
    return {"id": version, "label": label, "reference_version": version, **CONFIG, "thresholds": cutoffs}


def references(version: str = CURRENT) -> dict:
    path = files(version)["references"]
    if not path.is_file():
        raise SystemExit(f"{path.relative_to(ROOT)} not found (written by leaderboard/v2/reference_pack.py publish)")
    return json.loads(path.read_text(encoding="utf-8"))


def tasks(version: str = CURRENT) -> list[str]:
    return list(references(version)["tasks"])


def reference_sets(draw_refs: dict, task: str) -> list[tuple[str, list[str]]]:
    entry = draw_refs[task]
    sets = [(m, s["donors"]) for m, s in sorted(entry["sets"].items())
            if not s["fallback"] and len(s["donors"]) >= MIN_DONORS]
    if sets:
        return sets
    # no passing run of any model: there is no reference, and the run is not scored (as on the board)
    return [("all", entry[SUBMISSION])] if entry[SUBMISSION] else [("none", [])]


def pack_dir(version: str = CURRENT) -> Path:
    return Path(os.environ.get("AGENTLENS_V2_PACK") or ROOT / f"agentlens-bench-{version}")


def donor_path(refs: dict, donor: str, pack: Path | None = None, version: str = CURRENT) -> Path:
    info = refs["donors"][donor]
    if info["path"].startswith("agentlens-bench/"):
        return ROOT / info["path"]
    return (pack or pack_dir(version)) / info["path"]

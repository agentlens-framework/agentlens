"""Score the AgentLens-Bench baseline runs under a leaderboard version.

For every draw in the version's donor lists (references/v1.json), each
trajectory is matched against the reference merged from its donors (see
protocol.py) and scored as scoring.py defines for that version. Pass/fail comes
from the dataset annotations. Writes one row per trajectory and draw to the
version's scores file (results/<version>_scores.csv), which build.py
aggregates.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/build_references.py          # if references/v1.json is missing
    python leaderboard/score.py                     # the current version (versions.json)
    python leaderboard/score.py --version v1 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from swe_trace_sdk import trace as trace_api

import protocol
import scoring

HERE = Path(__file__).resolve().parent
BENCH = protocol.ROOT / "agentlens-bench"
VERSIONS = json.loads((HERE / "versions.json").read_text(encoding="utf-8"))


def version_info(version: str) -> dict:
    for v in VERSIONS["versions"]:
        if v["id"] == version:
            return v
    raise SystemExit(f"unknown version {version!r}; see leaderboard/versions.json")


def score_unit(unit: tuple[str, str, str, dict, list[dict]]) -> list[dict]:
    """Score every run of one task under one draw."""
    version, seed, task, draw, task_rows = unit
    task_dir = BENCH / "trajectories" / task
    traces: dict[str, object] = {}

    def load(tid: str):
        if tid not in traces:
            traces[tid] = trace_api.load(str(task_dir / f"{tid}.json"), format="trace")
        return traces[tid]

    refs: dict[tuple, scoring.Reference] = {}
    out = []
    for r in sorted(task_rows, key=lambda r: r["trajectory_id"]):
        donors, fallback = protocol.reference_for(draw, task, r["model"], r["trajectory_id"])
        key = tuple(donors)
        if key not in refs:
            refs[key] = scoring.build_reference(version, [load(d) for d in donors], task)
        ref = refs[key]
        passed = r["passed"] == "True"
        candidate = load(r["trajectory_id"])
        parts = scoring.score_parts(version, candidate, ref, passed)
        row = {
            "trajectory_id": r["trajectory_id"],
            "task_id": task,
            "model": r["model"],
            "passed": passed,
            "draw": seed,
            "quality_score": int(parts["quality"]) if version == "v1" else parts["quality"],
            "k": len(donors),
            "fallback": fallback,
        }
        if version != "v1":   # v1.1 and later: the reference and location parts
            row.update({"reference_score": parts["reference"],
                        "location_score": "" if parts["location"] is None else parts["location"],
                        "core_fallback": ref.info.get("fallback", "")})
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=VERSIONS["current"], help="leaderboard version (default: the current one)")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    args = ap.parse_args()
    info = version_info(args.version)
    if info.get("board") == "v2":
        raise SystemExit("Version 2 is scored by leaderboard/v2/score_v2.py, from the v2 runs (see leaderboard/v2/README.md)")
    refs = json.loads((HERE / info["references"]).read_text(encoding="utf-8"))
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in protocol.load_annotations():
        by_task[r["task_id"]].append(r)
    units = [(args.version, seed, task, draw, by_task[task]) for seed, draw in refs["draws"].items() for task in sorted(by_task)]

    start, out = time.time(), []
    with Pool(args.workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(score_unit, units), 1):
            out.extend(rows)
            if i % 47 == 0:
                print(f"{i}/{len(units)} task-draws ({time.time() - start:.0f}s)", flush=True)
    out.sort(key=lambda r: (list(refs["draws"]).index(r["draw"]), r["task_id"], r["trajectory_id"]))

    path = HERE / info["scores"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"Scored {len(out)} run-draws under {args.version} in {time.time() - start:.0f}s -> {path.relative_to(protocol.ROOT)}")


if __name__ == "__main__":
    main()

"""Score every AgentLens-Bench v2 run against its v2 references.

Every run (the v1 runs of the older models and the v2 runs of every model, passing and failing) is scored under each
draw against the reference built from its donors (references.py) with the version 2 scoring rule (scoring.py,
version "v2"). Writes one row per run and draw, and the donor table it used.

--donors v1 restricts the donors to the v1 runs (the version 1 reference pool), on the tasks that have v1 runs, to
measure what the new pool changes with the scoring rule held fixed.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/v2/score_v2.py /path/to/agentlens-v2-data --workers 8
    python leaderboard/v2/score_v2.py /path/to/agentlens-v2-data --donors v1 --out leaderboard/results/v2_scores_v1pool.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import resource
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from v2 import pool, references  # noqa: E402

VERSION = "v2"
FIELDS = ["run", "task", "model", "harness", "era", "source", "passed", "draw", "quality_score", "reference_score",
          "location_score", "k", "fallback", "core_fallback"]


def score_unit(unit: tuple) -> tuple[list[dict], float, float]:
    """Score every run of one task under one draw; returns (rows, seconds, peak memory of the process in MB)."""
    import scoring
    from swe_trace_sdk import trace as trace_api
    logging.disable(logging.WARNING)

    seed, task, task_runs, draw, byid, one_per_model, donor_ids = unit
    passing = [r for r in byid.values() if r["task"] == task and r["passed"] and r["id"] in donor_ids]
    start = time.time()
    traces: dict[str, object] = {}

    def load(rid: str):
        if rid not in traces:
            traces[rid] = trace_api.load(byid[rid]["trace"], format="trace")
        return traces[rid]

    refs: dict[tuple, object] = {}
    out = []

    def unscored(r: dict) -> dict:
        """A run with no reference: no other passing run of the task exists. It keeps its pass/fail, no score."""
        return {"run": r["id"], "task": task, "model": r["model"], "harness": r["harness"], "era": r["era"],
                "source": r["source"], "passed": r["passed"], "draw": seed, "quality_score": "", "reference_score": "",
                "location_score": "", "k": 0, "fallback": True, "core_fallback": "no reference"}

    for r in sorted(task_runs, key=lambda r: r["id"]):
        entry = draw.get(r["model"])
        key = tuple(entry["donors"]) if entry else ()
        if r["id"] in key:              # a fallback that drew the scored run itself: draw again without it
            again, _ = references.select(passing, r["model"], int(seed), task, references.K, one_per_model,
                                         exclude=frozenset({r["id"]}))
            key = tuple(d["id"] for d in again)
        if not key:
            out.append(unscored(r))
            continue
        if key not in refs:
            refs[key] = scoring.build_reference(VERSION, [load(d) for d in key], task)
        parts = scoring.score_parts(VERSION, load(r["id"]), refs[key], r["passed"])
        out.append({"run": r["id"], "task": task, "model": r["model"], "harness": r["harness"], "era": r["era"],
                    "source": r["source"], "passed": r["passed"], "draw": seed, "quality_score": parts["quality"],
                    "reference_score": parts["reference"],
                    "location_score": "" if parts["location"] is None else parts["location"],
                    "k": len(key), "fallback": entry["fallback"], "core_fallback": refs[key].info.get("fallback", "")})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    return out, time.time() - start, peak


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="the v2 data folder (runs.csv, runs/), see prepare_runs.py")
    ap.add_argument("--donors", choices=("all", "v1"), default="all", help="which runs may be donors (default: all)")
    ap.add_argument("--candidates", choices=("all", "v1"), default="all", help="which runs to score (default: all)")
    ap.add_argument("--seeds", type=lambda x: tuple(int(v) for v in x.split(",")), default=references.SEEDS,
                    help="experiment: other draws (comma-separated seeds)")
    ap.add_argument("--any-model-order", action="store_true",
                    help="experiment: take donors in the draw's order without preferring unused models")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "v2_scores.csv")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    runs = pool.load(args.data.resolve())
    if args.donors == "v1":
        v1t = pool.v1_tasks()
        runs = [r for r in runs if r["task"] in v1t]
        donor_runs = [r for r in runs if r["source"] == "v1"]
        tab = references.table(donor_runs, seeds=args.seeds, one_per_model=not args.any_model_order)
        # every model on these tasks gets the v1-only reference the selection gives it (a v2-only model: as a submission)
        for draw in tab.values():
            for task, entries in draw.items():
                for m in {r["model"] for r in runs if r["task"] == task}:
                    entries.setdefault(m, entries["_submission"])
    else:
        tab = references.table(runs, seeds=args.seeds, one_per_model=not args.any_model_order)
    byid = {r["id"]: r for r in runs}                 # every run can be a donor
    by_task = defaultdict(list)                       # the runs to score
    for r in runs:
        if args.candidates == "all" or r["source"] == args.candidates:
            by_task[r["task"]].append(r)
    donor_ids = frozenset(r["id"] for r in (donor_runs if args.donors == "v1" else runs))
    units = [(seed, task, by_task[task], tab[seed][task], byid, not args.any_model_order, donor_ids)
             for seed in tab for task in sorted(by_task)]
    # each task-draw's rows are kept in parts/ as soon as it is scored, so a run that stops can be resumed
    parts = args.out.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    fingerprint = json.dumps(tab, sort_keys=True)
    marker = parts / "references.json"
    if marker.is_file() and marker.read_text(encoding="utf-8") != fingerprint:
        raise SystemExit(f"{parts} holds rows scored with other references; remove it to start again")
    marker.write_text(fingerprint, encoding="utf-8")
    part = lambda u: parts / f"{u[0]}__{u[1]}.json"     # noqa: E731
    todo = [u for u in units if not part(u).is_file()]
    print(f"{len(units) - len(todo)} of {len(units)} task-draws already scored; scoring {len(todo)}", flush=True)
    start = time.time()
    try:
        with ProcessPoolExecutor(args.workers) as ex:
            futures = {ex.submit(score_unit, u): u for u in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                u = futures[fut]
                out, secs, peak = fut.result()
                part(u).write_text(json.dumps({"rows": out, "seconds": round(secs, 1), "peak_mb": round(peak)}), encoding="utf-8")
                if i % 25 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)} task-draws ({time.time() - start:.0f}s)", flush=True)
    except BrokenProcessPool:
        left = [f"{u[0]}/{u[1]}" for u in units if not part(u).is_file()]
        raise SystemExit(f"a scoring process stopped (out of memory?); {len(left)} task-draws are not scored yet, e.g. "
                         f"{left[:5]}. Run again (fewer --workers) to resume.")
    rows = []
    for u in units:
        rows += json.loads(part(u).read_text(encoding="utf-8"))["rows"]
    rows.sort(key=lambda r: (list(tab).index(str(r["draw"])), r["task"], r["run"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ref_path = args.out.with_suffix(".references.json")
    ref_path.write_text(json.dumps({"version": VERSION, "k": references.K, "min_donors": references.MIN_DONORS,
                                    "seeds": list(references.SEEDS), "donors": args.donors, "draws": tab}, indent=1),
                        encoding="utf-8")
    print(f"Scored {len(rows)} run-draws in {time.time() - start:.0f}s -> {args.out} (donors: {ref_path.name})")


if __name__ == "__main__":
    main()

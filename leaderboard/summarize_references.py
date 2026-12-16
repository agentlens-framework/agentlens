"""Summarize the fixed reference PTAs that runs are scored against.

For each task and each of the five draws, merges each reference set from
references/<version>.json (each baseline model's set of donors from the other
models, protocol.submission_references; a submission is scored against all of
them, as score_submission.py does) into a PTA and records its donors and its
size, plus the distinct reference runs per task grouped by model. Writes
references/<version>_summary.json, which build.py shows on the leaderboard page
so submitters can see what each task's solution graph consists of.

Re-run it whenever references/<version>.json changes.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/summarize_references.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

from swe_trace_sdk import trace as trace_api

import protocol

HERE = Path(__file__).resolve().parent
BENCH = protocol.ROOT / "agentlens-bench"
REFERENCES = HERE / "references" / f"{protocol.VERSION}.json"
OUT = HERE / "references" / f"{protocol.VERSION}_summary.json"


def main() -> None:
    refs = json.loads(REFERENCES.read_text(encoding="utf-8"))
    annotations = protocol.load_annotations()
    model_of = {r["trajectory_id"]: r["model"] for r in annotations}
    pool = Counter(r["task_id"] for r in annotations if r["passed"] == "True")

    tasks = {}
    for task in sorted(pool | Counter({r["task_id"]: 0 for r in annotations})):
        task_dir = BENCH / "trajectories" / task
        draws, distinct = [], set()
        size: dict[tuple, int] = {}
        for seed, draw in refs["draws"].items():
            sets = []
            for left_out, donors in protocol.submission_references(draw[task]):
                key = tuple(donors)
                if key not in size:
                    merged = trace_api.merge([trace_api.load(str(task_dir / f"{d}.json"), format="trace") for d in donors], use_llm=False)
                    size[key] = len(merged.states)
                sets.append({"left_out": left_out, "donors": donors, "models": [model_of[d] for d in donors], "states": size[key]})
                distinct.update(donors)
            draws.append({"seed": seed, "sets": sets})
        graphs = [s for d in draws for s in d["sets"]]
        tasks[task] = {
            "pool_passing_runs": pool[task],
            "donors_per_draw": max(len(s["donors"]) for s in graphs),
            "states_median": median(s["states"] for s in graphs),
            "states_range": [min(s["states"] for s in graphs), max(s["states"] for s in graphs)],
            "reference_runs": len(distinct),
            "runs_by_model": dict(Counter(model_of[d] for d in sorted(distinct)).most_common()),
            "draws": draws,
        }
        print(f"{task}: {tasks[task]['states_median']} states (median of {len(draws)} draws)")

    OUT.write_text(json.dumps({"version": refs["version"], "tasks": tasks}, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(protocol.ROOT)}")


if __name__ == "__main__":
    main()

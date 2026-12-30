"""Snapshot the source files that edit-location agreement resolves functions in.

For every AgentLens-Bench task, collects the non-test source files that any
baseline run edited, and downloads each at the task's SWE-bench Verified base
commit into references/sources/<task_id>/<path>. references/sources/manifest.json
records each task's repository and base commit. Scoring then needs no network.

Run once by maintainers (needs network). The task metadata comes from the
SWE-bench Verified dataset on Hugging Face. With --runs, the runs listed in an
AgentLens-Bench v2 runs.csv (leaderboard/v2/prepare_runs.py) count too: their
tasks, and the files they edited.

Usage:
    python leaderboard/fetch_sources.py [--runs /path/to/agentlens-v2-data/runs.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import edits
import protocol
from benchmarks import swebench_verified

HERE = Path(__file__).resolve().parent
BENCH = protocol.ROOT / "agentlens-bench"
DATASET = ("https://datasets-server.huggingface.co/rows?dataset=" + swebench_verified.HF_DATASET
           + "&config=default&split=test&offset={}&length=100")


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "agentlens-fetch-sources"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def edited_files(trace_path: Path) -> set[str]:
    """The Python source files a run's trace (Trace.save format) edits."""
    d = json.loads(trace_path.read_text(encoding="utf-8"))
    states = d["states"].values() if isinstance(d["states"], dict) else d["states"]
    return {f for f, _ in edits.edit_loci(sorted((s for s in states if s.get("log_entry")), key=lambda s: s["step"]))
            if f.endswith(".py")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, help="an AgentLens-Bench v2 runs.csv: its tasks and edited files count too")
    args = ap.parse_args()
    tasks = {r["task_id"] for r in csv.DictReader((BENCH / "annotations" / "tasks.csv").open(encoding="utf-8"))}
    v2_runs = list(csv.DictReader(args.runs.open(encoding="utf-8"))) if args.runs else []
    tasks |= {r["task"] for r in v2_runs}
    meta = {}
    for offset in range(0, 500, 100):
        for row in json.loads(get(DATASET.format(offset)))["rows"]:
            r = row["row"]
            if r["instance_id"] in tasks:
                meta[r["instance_id"]] = {"repo": r["repo"], "base_commit": r["base_commit"]}
    missing = sorted(tasks - set(meta))
    if missing:
        raise SystemExit(f"tasks not found in SWE-bench Verified: {missing}")

    files: dict[str, set[str]] = defaultdict(set)
    for r in protocol.load_annotations():
        files[r["task_id"]] |= edited_files(BENCH / "trajectories" / r["task_id"] / f"{r['trajectory_id']}.json")
    for r in v2_runs:
        files[r["task"]] |= edited_files(args.runs.parent / r["trace"])

    fetched = absent = 0
    for task in sorted(files):
        m = meta[task]
        for path in sorted(files[task]):
            dest = edits.SOURCES / task / path
            if dest.exists():
                continue
            try:
                data = get(f"https://raw.githubusercontent.com/{m['repo']}/{m['base_commit']}/{path}")
            except OSError:
                absent += 1     # a file the run created; it has no base version
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            fetched += 1
    edits.SOURCES.mkdir(parents=True, exist_ok=True)
    (edits.SOURCES / "manifest.json").write_text(json.dumps(dict(sorted(meta.items())), indent=1) + "\n", encoding="utf-8")
    print(f"Fetched {fetched} files ({absent} edited files have no base version) for {len(files)} tasks -> {edits.SOURCES}")


if __name__ == "__main__":
    main()

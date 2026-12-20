"""Snapshot the source files that edit-location agreement resolves functions in.

For every AgentLens-Bench task, collects the non-test source files that any
baseline run edited, and downloads each at the task's SWE-bench Verified base
commit into references/sources/<task_id>/<path>. references/sources/manifest.json
records each task's repository and base commit. Scoring then needs no network.

Run once by maintainers (needs network). The task metadata comes from the
SWE-bench Verified dataset on Hugging Face.

Usage:
    python leaderboard/fetch_sources.py
"""

from __future__ import annotations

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


def main() -> None:
    tasks = {r["task_id"] for r in csv.DictReader((BENCH / "annotations" / "tasks.csv").open(encoding="utf-8"))}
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
        d = json.loads((BENCH / "trajectories" / r["task_id"] / f"{r['trajectory_id']}.json").read_text(encoding="utf-8"))
        states = d["states"].values() if isinstance(d["states"], dict) else d["states"]
        for f, _ in edits.edit_loci(sorted((s for s in states if s.get("log_entry")), key=lambda s: s["step"])):
            if f.endswith(".py"):
                files[r["task_id"]].add(f)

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

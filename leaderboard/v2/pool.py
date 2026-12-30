"""The runs of AgentLens-Bench v2: the v1 runs of the older models and the v2 runs of every model, in one table.

Each run is a dict:
    id          unique: the v1 trajectory id, or <harness>/<model>/attempt-<n>/<task> for a v2 run
    task        SWE-bench Verified instance id
    model       model name as the runs record it (the same name in v1 and v2 for a model in both)
    harness     "openhands" or "copilot-cli"
    era         "older" for a model with v1 runs (AgentLens-Bench v1), else "newer"
    family      the model's maker, from its name (anthropic, openai, google)
    passed      True/False: the official SWE-bench grade
    trace       path of the run's trace (Trace.save format)
    source      "v1" or "v2"
    steps       number of tool calls (v2 runs; v1 runs: the annotated number of states)

The era is not a fixed list: a model counts as older exactly when it has runs in AgentLens-Bench v1.

load_table() reads the same runs, without their trace paths, from results/v2_runs.csv (written by write_table from the
data folder), so the leaderboard can be built from the repository alone.

Standard library only.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V1_ANNOTATIONS = ROOT / "agentlens-bench" / "annotations" / "trajectories.csv"
V1_TRAJECTORIES = ROOT / "agentlens-bench" / "trajectories"


def family(model: str) -> str:
    m = model.lower()
    if "claude" in m or m.startswith(("opus", "sonnet", "haiku")):
        return "anthropic"
    if m.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    if "gemini" in m:
        return "google"
    return m.split("-")[0]


def load(data: Path) -> list[dict]:
    """All runs: v1 (agentlens-bench) and v2 (data/runs.csv, written by prepare_runs.py)."""
    runs = []
    with V1_ANNOTATIONS.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            runs.append({"id": r["trajectory_id"], "task": r["task_id"], "model": r["model"], "harness": "openhands",
                         "passed": r["passed"] == "True",
                         "trace": str(V1_TRAJECTORIES / r["task_id"] / f"{r['trajectory_id']}.json"),
                         "source": "v1", "steps": int(r["n_states"])})
    older = {r["model"] for r in runs}
    with (data / "runs.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            runs.append({"id": f"{r['harness']}/{r['model']}/attempt-{r['attempt']}/{r['task']}", "task": r["task"],
                         "model": r["model"], "harness": r["harness"], "passed": r["passed"] == "True",
                         "trace": str(data / r["trace"]), "source": "v2", "steps": int(r["steps"])})
    for r in runs:
        r["era"] = "older" if r["model"] in older else "newer"
        r["family"] = family(r["model"])
    ids = [r["id"] for r in runs]
    if len(ids) != len(set(ids)):
        raise SystemExit("run ids are not unique")
    return runs


def v1_tasks() -> set[str]:
    with V1_ANNOTATIONS.open(newline="", encoding="utf-8") as f:
        return {r["task_id"] for r in csv.DictReader(f)}


RUNS_TABLE = HERE.parent / "results" / "v2_runs.csv"
TABLE_FIELDS = ["id", "task", "model", "harness", "source", "passed", "steps"]


def write_table(data: Path, path: Path = RUNS_TABLE) -> None:
    """The runs, without their trace paths, for building the leaderboard without the data folder."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_FIELDS)
        w.writeheader()
        for r in sorted(load(data), key=lambda r: r["id"]):
            w.writerow({k: r[k] for k in TABLE_FIELDS})


def load_table(path: Path = RUNS_TABLE) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        runs = [{**r, "passed": r["passed"] == "True", "steps": int(r["steps"])} for r in csv.DictReader(f)]
    older = {r["model"] for r in runs if r["source"] == "v1"}
    for r in runs:
        r["era"] = "older" if r["model"] in older else "newer"
        r["family"] = family(r["model"])
    return runs


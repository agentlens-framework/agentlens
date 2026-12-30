"""OpenHands: running it on the benchmark, reading its exports and checking its runs.

A run's trajectory is the OpenHands event history (a JSON list), saved as trajectory.json; the SDK's
`openhands` adapter reads it. OpenHands/benchmarks writes one output.jsonl per attempt, one line per
task with the history and the patch (test_result.git_patch). Evaluation platforms export one run's
output.jsonl, with the OpenHands config (metadata.json: the model and max_iterations) beside it.

This is the one harness the leaderboard can also run itself (`submit.py run --openhands`): run()
sets up OpenHands/benchmarks at a pinned commit and runs it with the reference runs' step budget.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import common
import layout
import protocol
from benchmarks import swebench_verified as bench

NAME = "OpenHands"
SDK_FORMAT = "openhands"
TRAJECTORY_FILE = "trajectory.json"
EXPORT_FILE = "output.jsonl"
EXPORT_PATCH_FILES = ("pinned.patch",)

REPO = "https://github.com/OpenHands/benchmarks"
COMMIT = "07f0e162072b71f43379d46d603bce9786fa07c8"   # OpenHands/benchmarks main, 2026-11-24
DATASET = bench.HF_DATASET
MAX_ITERATIONS = protocol.MAX_STEPS


# ── Reading ───────────────────────────────────────────────────────────────

def read_export(out: Path, exp) -> None:
    """Fill in exp (importer.Export) from the agent output folder of a platform export."""
    rows = []
    for line in (out / EXPORT_FILE).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                exp.errors.append(f"{EXPORT_FILE} has a line that is not JSON")
                return
    rows = [r for r in rows if isinstance(r, dict) and isinstance(r.get("history"), list)]
    if exp.task:
        rows = [r for r in rows if r.get("instance_id") == exp.task] or rows
    if len(rows) != 1:
        exp.errors.append(f"{EXPORT_FILE} should hold one run, it holds {len(rows)}")
        return
    row = rows[0]
    exp.harness = NAME
    exp.task = exp.task or row.get("instance_id")
    exp.trajectory = (TRAJECTORY_FILE, json.dumps(row["history"]).encode("utf-8"))
    exp.patch = (row.get("test_result") or {}).get("git_patch")
    for name in EXPORT_PATCH_FILES:
        if exp.patch is None and (out / name).is_file():
            exp.patch = (out / name).read_text(encoding="utf-8", errors="replace")
    configs = sorted(out.rglob("metadata.json"))
    config = next((c for c in (common.load_json(p) for p in configs)
                   if isinstance(c, dict) and isinstance(c.get("llm"), dict)), None)
    llm_model = ((config or {}).get("llm") or {}).get("model") or ((row.get("metadata") or {}).get("llm") or {}).get("model")
    if llm_model:
        if exp.model and not common.same_model(exp.model, llm_model):
            exp.errors.append(f"the platform says model {exp.model!r} but OpenHands ran {llm_model!r}")
        exp.model = exp.model or llm_model
    if config and isinstance(config.get("max_iterations"), int):
        exp.max_iterations = config["max_iterations"]


def state(path: str | Path) -> dict:
    """The agent settings an OpenHands (V1) history records in its state events: {"model": ..., "max_iterations": ...,
    "actions": number of agent actions}. Empty for files that are not OpenHands histories or do not record them."""
    path = Path(path)
    if path.suffix != ".json":
        return {}
    try:
        events = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(events, list):
        return {}
    out: dict = {"actions": 0}
    for e in events:
        if not isinstance(e, dict):
            continue
        if str(e.get("kind", "")).endswith("ActionEvent"):
            out["actions"] += 1
        value = e.get("value")
        if e.get("kind") == "ConversationStateUpdateEvent" and isinstance(value, dict):
            llm = (value.get("agent") or {}).get("llm") or {}
            if isinstance(llm.get("model"), str) and llm["model"]:
                out.setdefault("model", llm["model"])
            if isinstance(value.get("max_iterations"), int):
                out.setdefault("max_iterations", value["max_iterations"])
    return out


def model_from_file(path: str | Path) -> str | None:
    """The model a history's state events name (older OpenHands versions name none)."""
    return state(path).get("model")


def step_budget(path: str | Path) -> list[str]:
    """Errors for a run whose recorded step budget is larger than the references' or that took more steps."""
    s = state(path)
    budget = s.get("max_iterations")
    if budget is None:
        return []
    errors = []
    if budget > protocol.MAX_STEPS:
        errors.append(f"ran with a budget of {budget} steps; the leaderboard allows at most {protocol.MAX_STEPS}, "
                      "as the reference runs had")
    if s.get("actions", 0) > budget:
        errors.append(f"took {s['actions']} steps, more than its budget of {budget}")
    return errors


def run_problems(trace, path: str | Path) -> list[str]:
    """Errors for an OpenHands history whose recorded step budget is too large; [] for any other file."""
    return step_budget(path)


# ── Running ───────────────────────────────────────────────────────────────

def import_output(output_jsonl: Path, attempt_dir: Path, tasks: list[str]) -> int:
    """Write each task's history and patch from an OpenHands output.jsonl into attempt_dir; return how many."""
    n = 0
    for line in output_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task = row.get("instance_id")
        if task not in tasks or not isinstance(row.get("history"), list):
            continue
        out = attempt_dir / task
        out.mkdir(parents=True, exist_ok=True)
        (out / TRAJECTORY_FILE).write_text(json.dumps(row["history"]), encoding="utf-8")
        (out / "patch.diff").write_text(((row.get("test_result") or {}).get("git_patch")) or "", encoding="utf-8")
        n += 1
    return n


def prepare_checkout(path: Path | None) -> Path:
    """The OpenHands/benchmarks checkout to use, cloned at the pinned commit if needed."""
    if path is not None:
        if not (path / "pyproject.toml").is_file():
            raise SystemExit(f"{path} is not an OpenHands/benchmarks checkout")
        return path
    home = Path(os.environ.get("AGENTLENS_CACHE", Path.home() / ".cache" / "agentlens")) / "openhands-benchmarks"
    if not (home / ".agentlens-ready").is_file():
        for tool in ("git", "uv", "make"):
            if shutil.which(tool) is None:
                raise SystemExit(f"Setting up OpenHands needs {tool}" + (" (https://docs.astral.sh/uv/)" if tool == "uv" else ""))
        if not home.exists():
            common.run(["git", "clone", REPO, str(home)])
        common.run(["git", "-C", str(home), "checkout", "--quiet", COMMIT])
        subprocess.run(["make", "build"], cwd=home, check=True)
        (home / ".agentlens-ready").write_text(COMMIT + "\n", encoding="utf-8")
    return home


def forget_unfinished(outdir: Path, finished: set[str]) -> int:
    """Remove instances without a finished run from an OpenHands output folder's resume files, so that running
    the attempt again retries them. OpenHands records every instance it tried, including those that failed (for
    example on rate limits), and skips them when it resumes. Returns how many were removed; keeps a .bak copy."""
    removed = 0
    for f in sorted(outdir.glob("output.critic_attempt_*.jsonl")):
        lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        keep = []
        for ln in lines:
            try:
                done = json.loads(ln).get("instance_id") in finished
            except ValueError:
                done = False
            if done:
                keep.append(ln)
        if len(keep) < len(lines):
            backup = f.with_name(f.name + ".bak")
            if not backup.exists():
                shutil.copy(f, backup)
            f.write_text("".join(ln + "\n" for ln in keep), encoding="utf-8")
            removed = max(removed, len(lines) - len(keep))
    return removed


def run(root: Path, llm_config: Path, attempts: int, tasks: list[str], workspace: str = "docker", workers: int = 4,
        max_iterations: int = MAX_ITERATIONS, checkout: Path | None = None) -> None:
    """Run OpenHands (OpenHands/benchmarks) on every task for each attempt and import the results into root."""
    if not llm_config.is_file():
        raise SystemExit(f"{llm_config}: LLM config not found. It is a JSON file such as "
                         '{"model": "anthropic/claude-sonnet-4-5", "api_key": "..."}')
    pending = [k for k in range(1, attempts + 1)
               if any(layout.find_trajectory(root / f"attempt-{k}", t) is None for t in tasks)]
    if not pending:
        print(f"All {attempts} attempt(s) already have OpenHands runs")
        return
    if workspace == "docker":
        common.ensure_docker()
    repo = prepare_checkout(checkout)
    work = (root / ".openhands").resolve()
    work.mkdir(parents=True, exist_ok=True)
    ids = work / "tasks.txt"
    ids.write_text("\n".join(tasks) + "\n", encoding="utf-8")
    select = ["--dataset", DATASET, "--split", "test", "--select", str(ids)]
    if workspace == "docker" and not (work / ".images-built").is_file():
        print(f"Building OpenHands Docker images for the {len(tasks)} tasks (once) ...")
        subprocess.run(["uv", "run", "python", "-m", "benchmarks.swebench.build_images", *select], cwd=repo, check=True)
        (work / ".images-built").write_text("", encoding="utf-8")
    for k in pending:
        note = f"attempt-{k}"
        finished = {t for t in tasks if layout.find_trajectory(root / note, t) is not None}
        for out in (p.parent for p in (work / "outputs").rglob("output.jsonl") if p.parent.name.endswith(f"_N_{note}")):
            n = forget_unfinished(out, finished)
            if n:
                print(f"OpenHands, attempt {k}: retrying {n} run(s) that did not finish")
        print(f"OpenHands, attempt {k} of {attempts}: {len(tasks)} tasks (max {max_iterations} steps each) ...")
        try:
            subprocess.run(["uv", "run", "swebench-infer", str(llm_config.resolve()), *select, "--workspace", workspace,
                            "--num-workers", str(workers), "--max-iterations", str(max_iterations),
                            "--output-dir", str(work / "outputs"), "--note", note, "--n-critic-runs", "1"],
                           cwd=repo, check=True)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"OpenHands failed on attempt {k} ({e.returncode}). Run the same command again to resume.") from e
        outputs = sorted(p for p in (work / "outputs").rglob("output.jsonl") if p.parent.name.endswith(f"_N_{note}"))
        if not outputs:
            raise SystemExit(f"OpenHands wrote no output.jsonl for attempt {k} under {work / 'outputs'}")
        n = import_output(outputs[-1], root / note, tasks)
        print(f"  imported {n} of {len(tasks)} runs into {root / note}")
    (root / "agentlens-run.json").write_text(json.dumps({
        "harness": NAME, "openhands_benchmarks_commit": COMMIT if checkout is None else "custom",
        "max_iterations": max_iterations, "workspace": workspace}, indent=2) + "\n", encoding="utf-8")

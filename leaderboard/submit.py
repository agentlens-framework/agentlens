"""Run, score and submit an agent on the AgentLens-Bench leaderboard.

  run       run your agent on every task, evaluate its patches with the official
            SWE-bench Verified harness, and score the runs with AgentLens
  publish   upload the runs and open the leaderboard pull request

Agents run in the OpenHands harness, as the reference runs did:

    python leaderboard/submit.py run --openhands --llm-config llm.json --attempts 5 --jobs 4

sets up OpenHands/benchmarks (pinned commit), runs it on the 47 tasks with the
reference step budget (100), and imports its results. --from-openhands imports
output.jsonl files from OpenHands runs you already have, one per attempt.

For another harness, give run the command that runs your agent on one task. {task_id}, {output_dir}
and {attempt} in it are filled in for each run (they are also set as the
environment variables AGENTLENS_TASK_ID, AGENTLENS_OUTPUT_DIR and
AGENTLENS_ATTEMPT). The command writes two files to {output_dir}:

    trajectory.json     the run's trajectory (OpenHands or ATIF)
    patch.diff          the patch it produced (empty if none)

run keeps them under runs/attempt-<n>/<task_id>/, skips runs that already
finished, adds each attempt's SWE-bench report (report.json), and saves the
scores, which publish reuses.

    python leaderboard/submit.py run --attempts 5 -- python my_agent.py --instance {task_id} --out {output_dir}
    python leaderboard/submit.py publish --name "My Agent" --model "my-model" --upload hf:my-name/agentlens-runs

Already ran your agent? Put the runs in that layout (or pass a predictions.jsonl
per attempt) and call run without a command to evaluate and score them.

Other commands, for doing one step at a time:
  tasks     print the 47 task ids (SWE-bench Verified instance ids)
  evaluate  run the SWE-bench Verified harness on each attempt (Docker, or --modal)
  check     validate the runs
  prepare   score, package and upload into a submission folder
  open-pr   open the pull request for a submission folder (needs gh)

Requires the SDK (pip install ./sdk), Docker or a Modal account for the
SWE-bench harness, and gh for the pull request.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import importlib.util
import os
import shutil
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import protocol
import score_submission as sc

RUNS_PER_TASK = 5   # runs (attempts) of every task that a submission must have
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
UPSTREAM = "agentlens-framework/agentlens"
SWEBENCH_DATASET = "SWE-bench/SWE-bench_Verified"
PREDICTION_FILES = ("predictions.jsonl", "predictions.json", "preds.json", "all_preds.jsonl")
OPENHANDS_REPO = "https://github.com/OpenHands/benchmarks"
OPENHANDS_COMMIT = "07f0e162072b71f43379d46d603bce9786fa07c8"   # OpenHands/benchmarks main, 2026-11-24
OPENHANDS_DATASET = "princeton-nlp/SWE-bench_Verified"
MAX_ITERATIONS = 100   # the step budget the reference runs had
TRAJECTORY_NAMES = ("trajectory_openhands.json", "trajectory.json")


@dataclass
class CheckResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def all_tasks() -> list[str]:
    return sorted({r["task_id"] for r in protocol.load_annotations()})


_BENCH_HASHES: set[str] | None = None


def bench_hashes() -> set[str]:
    """SHA-256 of every AgentLens-Bench trajectory file (to reject copies of the references)."""
    global _BENCH_HASHES
    if _BENCH_HASHES is None:
        _BENCH_HASHES = {sha256_file(p) for p in (protocol.ROOT / "agentlens-bench" / "trajectories").rglob("*.json")}
    return _BENCH_HASHES


# ── Finding runs ──────────────────────────────────────────────────────────

def detect_format(path: Path) -> str:
    """openhands (a list of events), atif (schema_version + steps) or trace (states + transitions)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: not readable JSON ({e})") from e
    if isinstance(data, list):
        return "openhands"
    if isinstance(data, dict) and "steps" in data and "schema_version" in data:
        return "atif"
    if isinstance(data, dict) and "states" in data and "transitions" in data:
        return "trace"
    raise ValueError(f"{path}: not an OpenHands, ATIF or AgentLens trace trajectory")


def read_report(path: Path) -> set[str] | None:
    """Resolved task ids from a SWE-bench harness report, or None if the file is not one."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("resolved_ids"), list):
        return set(data["resolved_ids"])
    # Per-instance reports: {"<task_id>": {"resolved": true}, ...}
    if isinstance(data, dict) and data and all(isinstance(v, dict) and "resolved" in v for v in data.values()):
        return {k for k, v in data.items() if v["resolved"]}
    return None


def _task_dirs(attempt: Path, task: str) -> list[Path]:
    """Folders for one task: named by the task id, or the id followed by a separator."""
    if not attempt.is_dir():
        return []
    return sorted(p for p in attempt.iterdir() if p.is_dir() and p.name.startswith(task)
                  and (p.name == task or p.name[len(task)] in "-_."))


def _find_patch(attempt: Path, task: str) -> Path | None:
    for ext in (".patch", ".diff"):
        if (attempt / f"{task}{ext}").is_file():
            return attempt / f"{task}{ext}"
    for folder in _task_dirs(attempt, task):
        hits = sorted(folder.rglob("*.diff")) + sorted(folder.rglob("*.patch"))
        if hits:
            return hits[0]
    return None


def _find_trajectory(attempt: Path, task: str) -> Path | None:
    if not attempt.is_dir():
        return None
    direct = attempt / f"{task}.json"
    if direct.is_file():
        return direct
    for folder in _task_dirs(attempt, task):
        for name in TRAJECTORY_NAMES:
            hits = sorted(folder.rglob(name))
            if hits:
                return hits[0]
        jsons = [p for p in folder.rglob("*.json") if p.name != "report.json"]
        if len(jsons) == 1:
            return jsons[0]
    return None


def discover_runs(root: Path, tasks: list[str]) -> list[dict]:
    """Runs from a folder of attempts (see the module docstring)."""
    def report_in(folder: Path) -> tuple[Path, set[str]] | None:
        candidates = [folder / "report.json"] + sorted(p for p in folder.glob("*.json") if p.stem not in tasks)
        for c in candidates:
            if c.is_file() and (resolved := read_report(c)) is not None:
                return c, resolved
        return None

    attempts = [root] if report_in(root) else sorted(p for p in root.iterdir() if p.is_dir() and report_in(p))
    if not attempts:
        raise SystemExit(f"{root}: no SWE-bench harness report found. Each attempt folder needs a report.json "
                         "with \"resolved_ids\" (written by the SWE-bench harness), or pass a CSV instead.")
    runs = []
    for attempt in attempts:
        _, resolved = report_in(attempt)
        for task in tasks:
            traj = _find_trajectory(attempt, task)
            if traj is not None:
                runs.append({"task_id": task, "trajectory": str(traj.resolve()), "resolved": task in resolved,
                             "run_id": f"{task}#{len(runs)}", "attempt": attempt.name})
    return runs


def load_runs(source: Path, tasks: list[str]) -> list[dict]:
    """Runs from a folder of attempts or a CSV."""
    if source.is_dir():
        return discover_runs(source, tasks)
    return sc.read_runs(source)


# ── Evaluation with the SWE-bench harness ─────────────────────────────────

def attempt_folders(root: Path, tasks: list[str]) -> list[Path]:
    """Attempt folders: root itself if it holds runs, else its sub-folders that do."""
    def holds_runs(folder: Path) -> bool:
        return any((folder / n).is_file() for n in PREDICTION_FILES + ("report.json",)) or \
            any(_find_trajectory(folder, t) for t in tasks[:5] + tasks[-5:])
    if holds_runs(root):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and holds_runs(p))


def load_predictions(attempt: Path, tasks: list[str]) -> list[dict]:
    """The attempt's patches for our tasks, in SWE-bench prediction format."""
    preds: dict[str, dict] = {}
    for name in PREDICTION_FILES:
        path = attempt / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data = json.loads(text)
            items = list(data.values()) if isinstance(data, dict) else data
        for item in items:
            if item.get("instance_id") in tasks:
                preds[item["instance_id"]] = item
        break
    for task in tasks:
        if task not in preds and (patch := _find_patch(attempt, task)) is not None:
            preds[task] = {"instance_id": task, "model_patch": patch.read_text(encoding="utf-8")}
    for p in preds.values():
        p.setdefault("model_name_or_path", "agent")
        p["model_patch"] = p.get("model_patch") or ""
    return [preds[t] for t in tasks if t in preds]


def ensure_swebench(install: bool) -> None:
    if importlib.util.find_spec("swebench") is not None:
        return
    if not install:
        raise SystemExit("The SWE-bench harness is not installed: pip install swebench")
    print("Installing the SWE-bench harness (pip install swebench) ...")
    run([sys.executable, "-m", "pip", "install", "--quiet", "swebench"])


def ensure_docker() -> None:
    if shutil.which("docker") is None:
        raise SystemExit("The SWE-bench harness runs each task's tests in Docker, which is not installed. "
                         "Install Docker, or evaluate in the cloud with --modal (needs a Modal account: pip install modal && modal setup).")
    try:
        subprocess.run(["docker", "info"], check=True, capture_output=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise SystemExit("Docker is installed but not running; start it and try again.") from e


def report_covers(attempt: Path, preds: list[dict]) -> bool:
    """Whether the attempt's report.json evaluated all of these patches (runs added later need evaluating)."""
    try:
        data = json.loads((attempt / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    ids = data.get("submitted_ids") if isinstance(data, dict) else None
    if not isinstance(ids, list):
        return True     # a report that does not list what it evaluated (e.g. per-instance format): keep it
    return {p["instance_id"] for p in preds} <= set(ids)


def evaluate(root: Path, workers: int = 4, modal: bool = False, install: bool = True, env: dict | None = None,
             tasks: list[str] | None = None) -> list[Path]:
    """Run the SWE-bench Verified harness for every attempt whose report.json is missing or does not cover all of
    its patches (for example after failed runs were retried); return the attempts evaluated. The harness reuses its
    earlier results for patches it already evaluated."""
    tasks = tasks or all_tasks()
    attempts = attempt_folders(root, tasks)
    if not attempts:
        raise SystemExit(f"{root}: no runs yet. Run your agent: python leaderboard/submit.py run -- <command that runs your agent on {{task_id}}>")
    todo = [a for a in attempts if not report_covers(a, load_predictions(a, tasks))]
    for a in attempts:
        if a not in todo:
            print(f"{a.name}: already evaluated (report.json)")
    if not todo:
        return []
    ensure_swebench(install)
    if not modal:
        ensure_docker()
    for attempt in todo:
        preds = load_predictions(attempt, tasks)
        if not preds:
            raise SystemExit(f"{attempt}: no patches found. Add predictions.jsonl (instance_id, model_patch) "
                             "or a <task_id>.patch file per task.")
        missing = len(tasks) - len(preds)
        print(f"{attempt.name}: evaluating {len(preds)} patches with the SWE-bench Verified harness"
              + (f" ({missing} task(s) have no patch and count as unresolved)" if missing else ""))
        work = attempt / ".swebench"
        work.mkdir(exist_ok=True)
        pred_file = work / "predictions.jsonl"
        pred_file.write_text("".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8")
        run_id = f"agentlens-{attempt.name}"
        cmd = [sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", SWEBENCH_DATASET,
               "--predictions_path", str(pred_file.resolve()), "--instance_ids", *[p["instance_id"] for p in preds],
               "--run_id", run_id, "--max_workers", str(workers), "--report_dir", str(work.resolve())]
        if modal:
            cmd += ["--modal", "true"]
        print("$ " + " ".join(cmd[:8]) + " ...")
        try:
            subprocess.run(cmd, check=True, cwd=work, env=env)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"{attempt.name}: the SWE-bench harness failed ({e.returncode}); see the output above") from e
        reports = [p for p in work.glob(f"*.{run_id}.json") if read_report(p) is not None]
        if not reports:
            raise SystemExit(f"{attempt.name}: the harness wrote no report in {work}")
        shutil.copy(reports[0], attempt / "report.json")
        print(f"{attempt.name}: {len(read_report(attempt / 'report.json'))} of {len(tasks)} tasks resolved -> {attempt / 'report.json'}")
    return todo


# ── Running the agent ─────────────────────────────────────────────────────

def run_agent(cmd: list[str], root: Path, attempts: int, jobs: int = 1, tasks: list[str] | None = None) -> list[str]:
    """Run the agent command once per task and attempt; return the runs that produced no trajectory."""
    tasks = tasks or all_tasks()
    if not any("{task_id}" in c for c in cmd):
        print("warning: the command has no {task_id}; it must read AGENTLENS_TASK_ID instead", file=sys.stderr)
    todo = []
    for k in range(1, attempts + 1):
        for task in tasks:
            out = root / f"attempt-{k}" / task
            if _find_trajectory(out.parent, task) is None:
                todo.append((k, task, out))
    done = attempts * len(tasks) - len(todo)
    print(f"Running your agent: {len(todo)} runs to do ({attempts} attempt(s) x {len(tasks)} tasks"
          + (f", {done} already finished" if done else "") + ")")

    def one(item: tuple[int, str, Path]) -> tuple[str, int]:
        k, task, out = item
        out.mkdir(parents=True, exist_ok=True)
        fill = {"{task_id}": task, "{output_dir}": str(out.resolve()), "{attempt}": str(k)}
        argv = []
        for c in cmd:
            for key, value in fill.items():
                c = c.replace(key, value)
            argv.append(c)
        env = {**os.environ, "AGENTLENS_TASK_ID": task, "AGENTLENS_OUTPUT_DIR": str(out.resolve()), "AGENTLENS_ATTEMPT": str(k)}
        with (out / "agent.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        return f"attempt-{k}/{task}", code

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for i, (name, code) in enumerate(pool.map(one, todo), 1):
            attempt, task = name.split("/")
            ok = _find_trajectory(root / attempt, task) is not None
            if not ok:
                failed.append(name)
            print(f"  [{i}/{len(todo)}] {name}: " + ("done" if ok else f"no trajectory (exit {code}, see agent.log)"))
    return failed


def import_openhands(output_jsonl: Path, attempt_dir: Path, tasks: list[str]) -> int:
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
        (out / "trajectory.json").write_text(json.dumps(row["history"]), encoding="utf-8")
        (out / "patch.diff").write_text(((row.get("test_result") or {}).get("git_patch")) or "", encoding="utf-8")
        n += 1
    return n


def openhands_checkout(path: Path | None) -> Path:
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
            run(["git", "clone", OPENHANDS_REPO, str(home)])
        run(["git", "-C", str(home), "checkout", "--quiet", OPENHANDS_COMMIT])
        subprocess.run(["make", "build"], cwd=home, check=True)
        (home / ".agentlens-ready").write_text(OPENHANDS_COMMIT + "\n", encoding="utf-8")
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


def run_openhands(root: Path, llm_config: Path, attempts: int, workspace: str = "docker", workers: int = 4,
                  max_iterations: int = MAX_ITERATIONS, checkout: Path | None = None, tasks: list[str] | None = None) -> None:
    """Run OpenHands (OpenHands/benchmarks) on every task for each attempt and import the results into root."""
    tasks = tasks or all_tasks()
    if not llm_config.is_file():
        raise SystemExit(f"{llm_config}: LLM config not found. It is a JSON file such as "
                         '{"model": "anthropic/claude-sonnet-4-5", "api_key": "..."}')
    pending = [k for k in range(1, attempts + 1)
               if any(_find_trajectory(root / f"attempt-{k}", t) is None for t in tasks)]
    if not pending:
        print(f"All {attempts} attempt(s) already have OpenHands runs")
        return
    if workspace == "docker":
        ensure_docker()
    repo = openhands_checkout(checkout)
    work = (root / ".openhands").resolve()
    work.mkdir(parents=True, exist_ok=True)
    ids = work / "tasks.txt"
    ids.write_text("\n".join(tasks) + "\n", encoding="utf-8")
    common = ["--dataset", OPENHANDS_DATASET, "--split", "test", "--select", str(ids)]
    if workspace == "docker" and not (work / ".images-built").is_file():
        print(f"Building OpenHands Docker images for the {len(tasks)} tasks (once) ...")
        subprocess.run(["uv", "run", "python", "-m", "benchmarks.swebench.build_images", *common], cwd=repo, check=True)
        (work / ".images-built").write_text("", encoding="utf-8")
    for k in pending:
        note = f"attempt-{k}"
        finished = {t for t in tasks if _find_trajectory(root / note, t) is not None}
        for out in (p.parent for p in (work / "outputs").rglob("output.jsonl") if p.parent.name.endswith(f"_N_{note}")):
            n = forget_unfinished(out, finished)
            if n:
                print(f"OpenHands, attempt {k}: retrying {n} run(s) that did not finish")
        print(f"OpenHands, attempt {k} of {attempts}: {len(tasks)} tasks (max {max_iterations} steps each) ...")
        try:
            subprocess.run(["uv", "run", "swebench-infer", str(llm_config.resolve()), *common, "--workspace", workspace,
                            "--num-workers", str(workers), "--max-iterations", str(max_iterations),
                            "--output-dir", str(work / "outputs"), "--note", note, "--n-critic-runs", "1"],
                           cwd=repo, check=True)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"OpenHands failed on attempt {k} ({e.returncode}). Run the same command again to resume.") from e
        outputs = sorted(p for p in (work / "outputs").rglob("output.jsonl") if p.parent.name.endswith(f"_N_{note}"))
        if not outputs:
            raise SystemExit(f"OpenHands wrote no output.jsonl for attempt {k} under {work / 'outputs'}")
        n = import_openhands(outputs[-1], root / note, tasks)
        print(f"  imported {n} of {len(tasks)} runs into {root / note}")
    (root / "agentlens-run.json").write_text(json.dumps({
        "harness": "OpenHands", "openhands_benchmarks_commit": OPENHANDS_COMMIT if checkout is None else "custom",
        "max_iterations": max_iterations, "workspace": workspace}, indent=2) + "\n", encoding="utf-8")


def runs_fingerprint(runs: list[dict]) -> str:
    h = hashlib.sha256(f"{protocol.VERSION}|{sc.CURRENT}|{sc.SCORING_RULE}".encode())
    for r in runs:
        h.update(f"{r['task_id']}|{sha256_file(Path(r['trajectory']))}|{r['resolved']}\n".encode())
    return h.hexdigest()


def score_cached(runs: list[dict], fmt: str, cache_dir: Path | None) -> list[dict]:
    """AgentLens scores for the runs, reusing the scores saved in cache_dir when the runs are unchanged."""
    fp = runs_fingerprint(runs)
    if cache_dir is not None:
        meta, rows = cache_dir / "agentlens-scores.json", cache_dir / "agentlens-scores.csv"
        if meta.is_file() and rows.is_file() and json.loads(meta.read_text(encoding="utf-8")).get("fingerprint") == fp:
            with rows.open(newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
    print(f"Scoring {len(runs)} runs with AgentLens ...")
    scored = sc.score_runs(runs, fmt, sc.load_references())
    if cache_dir is not None:
        sc.write_scores(cache_dir / "agentlens-scores.csv", scored)
        (cache_dir / "agentlens-scores.json").write_text(json.dumps({"fingerprint": fp, "format": fmt}) + "\n", encoding="utf-8")
        with (cache_dir / "agentlens-scores.csv").open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return scored


# ── Checking ──────────────────────────────────────────────────────────────

def check_runs(source: Path, fmt: str = "auto", tasks: set[str] | None = None, load: bool = True,
               runs_per_task: int | None = None) -> tuple[CheckResult, list[dict]]:
    """Validate runs. Returns the result and the runs (each with its detected "format").

    runs_per_task overrides the required runs per task (RUNS_PER_TASK); 0 skips the rule.
    """
    required = RUNS_PER_TASK if runs_per_task is None else runs_per_task
    res = CheckResult()
    task_list = sorted(tasks) if tasks is not None else all_tasks()
    tasks = set(task_list)
    try:
        runs = load_runs(source, task_list)
    except SystemExit as e:
        res.errors.append(str(e))
        return res, []
    if not runs:
        res.errors.append(f"{source}: no runs found")
        return res, []

    unknown = sorted({r["task_id"] for r in runs} - tasks)
    if unknown:
        res.errors.append(f"{len(unknown)} unknown task id(s), e.g. {unknown[:3]}")
    missing_tasks = sorted(tasks - {r["task_id"] for r in runs})
    if missing_tasks:
        res.errors.append(f"{len(missing_tasks)} of {len(tasks)} tasks have no runs, e.g. {missing_tasks[:3]}. "
                          "Include every task; a run that crashed counts as unresolved with its partial trajectory.")
    per_task = Counter(r["task_id"] for r in runs)
    uneven = sorted(t for t, n in per_task.items() if n != required and t in tasks)
    if required and uneven:
        res.errors.append(f"every task needs exactly {required} runs ({required} attempts); {len(uneven)} task(s) differ, e.g. "
                          + ", ".join(f"{t} ({per_task[t]})" for t in uneven[:3]))

    hashes: dict[str, list[str]] = defaultdict(list)
    for r in runs:
        path = Path(r["trajectory"])
        if not path.is_file():
            res.errors.append(f"{r['run_id']}: file not found: {path}")
            continue
        hashes[sha256_file(path)].append(r["run_id"])
    dupes = [ids for ids in hashes.values() if len(ids) > 1]
    if dupes:
        res.errors.append(f"{len(dupes)} trajectory file(s) are listed more than once, e.g. {dupes[0][:3]}")
    copied = [ids[0] for h, ids in hashes.items() if h in bench_hashes()]
    if copied:
        res.errors.append(f"{len(copied)} trajectory file(s) are copies of AgentLens-Bench runs, e.g. {copied[:3]}")
    if not res.ok:
        return res, runs

    formats = Counter()
    for r in runs:
        try:
            r["format"] = detect_format(Path(r["trajectory"])) if fmt == "auto" else fmt
        except ValueError as e:
            res.errors.append(str(e))
            continue
        formats[r["format"]] += 1
    if len(formats) > 1:
        res.errors.append(f"trajectories mix formats {dict(formats)}; use one format for all runs")
    if not res.ok or not load:
        return res, runs

    from swe_trace_sdk import trace as trace_api

    for r in runs:
        try:
            t = trace_api.load(r["trajectory"], format=r["format"])
        except Exception as e:  # noqa: BLE001 - report any parse failure
            res.errors.append(f"{r['run_id']}: cannot read as {r['format']}: {type(e).__name__}: {e}")
            continue
        if len(t.states) < 2:
            res.warnings.append(f"{r['run_id']}: trajectory has no tool calls")
    return res, runs


# ── Packaging and upload ─────────────────────────────────────────────────

def build_archive(runs: list[dict], archive: Path) -> str:
    """Write a reproducible .tar.gz with runs.csv and the trajectories; return its SHA-256."""
    entries, counters = [], Counter()
    for r in runs:
        counters[r["task_id"]] += 1
        name = f"trajectories/{r['task_id']}/run{counters[r['task_id']]}.json"
        entries.append((name, Path(r["trajectory"]), r))

    csv_buf = io.StringIO()
    w = csv.writer(csv_buf, lineterminator="\n")
    w.writerow(["task_id", "trajectory", "resolved"])
    for name, _, r in entries:
        w.writerow([r["task_id"], name, "true" if r["resolved"] else "false"])

    def add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size, info.mtime, info.mode = len(data), 0, 0o644
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        tar.addfile(info, io.BytesIO(data))

    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        add(tar, "runs.csv", csv_buf.getvalue().encode("utf-8"))
        for name, path, _ in entries:
            add(tar, name, path.read_bytes())
    return sha256_file(archive)


def upload(archive: Path, target: str, tag: str) -> str:
    """Upload the archive and return its public download URL.

    hf:<namespace>/<dataset>   a Hugging Face dataset (needs huggingface_hub and a login)
    gh:<owner>/<repo>          a release asset on a GitHub repository you own (needs gh)
    """
    kind, _, repo = target.partition(":")
    if kind == "hf" and repo:
        try:
            from huggingface_hub import HfApi
        except ImportError as e:
            raise SystemExit("Uploading to Hugging Face needs: pip install huggingface_hub, then huggingface-cli login") from e
        api = HfApi()
        api.create_repo(repo, repo_type="dataset", exist_ok=True)
        api.upload_file(path_or_fileobj=str(archive), path_in_repo=archive.name, repo_id=repo, repo_type="dataset")
        return f"https://huggingface.co/datasets/{repo}/resolve/main/{archive.name}"
    if kind == "gh" and repo:
        run(["gh", "release", "create", tag, str(archive), "--repo", repo, "--title", tag,
             "--notes", "Trajectories for an AgentLens-Bench leaderboard submission."])
        return f"https://github.com/{repo}/releases/download/{tag}/{archive.name}"
    raise SystemExit(f"--upload must be hf:<namespace>/<dataset> or gh:<owner>/<repo>, got {target!r}")


def run(cmd: list[str], dry_run: bool = False, capture: bool = False) -> str:
    print("$ " + " ".join(cmd))
    if dry_run:
        return ""
    try:
        out = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    except FileNotFoundError as e:
        raise SystemExit(f"{cmd[0]} is not installed") from e
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"command failed ({e.returncode}): {' '.join(cmd)}\n{e.stderr or ''}") from e
    return (out.stdout or "").strip()


# ── Commands ──────────────────────────────────────────────────────────────

def summary_text(s: dict) -> str:
    """Clean pass rate (the leaderboard's order), pass rate, quality, Lucky and Unlucky fail rates."""
    return (f"clean pass rate {s['clean_pass']:.1f}% · pass rate {s['pass_rate']:.1f}% · quality {s['quality']:.1f} · "
            f"Lucky {s['lucky']:.1f}% · Unlucky fail {s['unlucky_fail']:.1f}%")


def print_result(res: CheckResult) -> None:
    for w in res.warnings:
        print(f"warning: {w}", file=sys.stderr)
    for e in res.errors:
        print(f"error: {e}", file=sys.stderr)


def cmd_tasks(args: argparse.Namespace) -> int:
    print("\n".join(all_tasks()))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    res, runs = check_runs(args.runs, args.format)
    print_result(res)
    if res.ok:
        n_pass = sum(r["resolved"] for r in runs)
        print(f"OK: {len(runs)} runs on {len({r['task_id'] for r in runs})} tasks, {n_pass} resolved "
              f"({runs[0]['format']} trajectories)")
    return 0 if res.ok else 1


def cmd_prepare(args: argparse.Namespace) -> int:
    if not NAME_RE.match(args.out.name):
        print(f"error: the folder name {args.out.name!r} must be lowercase letters, digits, '.', '_' or '-'", file=sys.stderr)
        return 1
    info_path = args.runs / "agentlens-run.json" if args.runs.is_dir() else None
    run_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path is not None and info_path.is_file() else {}
    args.agent = args.agent or run_info.get("harness")
    if not args.agent:
        print("error: pass --agent (the harness your agent ran in)", file=sys.stderr)
        return 1
    res, runs = check_runs(args.runs, args.format)
    print_result(res)
    if not res.ok:
        return 1
    fmt = runs[0]["format"]

    archive = args.archive or Path(f"{args.out.name}-trajectories.tar.gz")
    digest = build_archive(runs, archive)
    print(f"Packaged {len(runs)} {fmt} trajectories -> {archive} (sha256 {digest[:12]}...)")

    refs = sc.load_references()
    rows = score_cached(runs, fmt, args.runs if args.runs.is_dir() else None)
    url = args.trajectories_url
    if args.upload:
        url = upload(archive, args.upload, f"agentlens-{args.out.name}")
        print(f"Uploaded the archive -> {url}")

    args.out.mkdir(parents=True, exist_ok=True)
    sc.write_scores(args.out / "scores.csv", rows)
    args.format, args.trajectories_url = fmt, url
    meta = {**sc.base_metadata(args, refs), "trajectories_sha256": digest,
            "evaluation_logs_url": args.logs_url, "runs": len(runs)}
    if run_info:
        meta["run"] = run_info
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    s = sc.summarize(rows)
    print(f"\n{args.name}: {s['runs']} runs on {s['tasks']} tasks · {summary_text(s)}")
    print(f"Wrote {args.out}/metadata.json and {args.out}/scores.csv\n")
    if getattr(args, "publishing", False):
        return 0
    if not url:
        print(f"Next: upload {archive} to a public URL, set \"trajectories_url\" in {args.out}/metadata.json,\n"
              f"then run: python leaderboard/submit.py open-pr {args.out}")
    else:
        print(f"Next: python leaderboard/submit.py open-pr {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    evaluate(args.runs, workers=args.workers, modal=args.modal)
    return 0


def select_tasks(spec: str | None) -> list[str] | None:
    """--tasks: comma-separated task ids, or N for the first N tasks; None for all tasks."""
    if not spec:
        return None
    tasks = all_tasks()
    if spec.strip().isdigit():
        return tasks[: max(1, int(spec))]
    chosen = [t.strip() for t in spec.split(",") if t.strip()]
    unknown = [t for t in chosen if t not in tasks]
    if unknown:
        raise SystemExit(f"--tasks: unknown task id(s) {unknown}; see: python leaderboard/submit.py tasks")
    return chosen


def cmd_run(args: argparse.Namespace) -> int:
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    args.runs.mkdir(parents=True, exist_ok=True)
    subset = select_tasks(getattr(args, "tasks", None))   # a smoke test on a few tasks; not a submission
    if args.from_openhands:
        tasks = all_tasks()
        for k, path in enumerate(args.from_openhands, 1):
            n = import_openhands(path, args.runs / f"attempt-{k}", tasks)
            print(f"{path}: imported {n} of {len(tasks)} runs as attempt {k}")
    elif args.openhands:
        if args.llm_config is None:
            print("error: --openhands needs --llm-config llm.json", file=sys.stderr)
            return 1
        run_openhands(args.runs, args.llm_config, args.attempts, workspace=args.workspace, workers=args.jobs,
                      max_iterations=args.max_iterations, checkout=args.openhands_dir, tasks=subset)
    elif cmd:
        failed = run_agent(cmd, args.runs, args.attempts, args.jobs, tasks=subset)
        if failed:
            print(f"\n{len(failed)} run(s) produced no trajectory, e.g. {failed[:3]}. Fix the cause and run the same "
                  "command again; finished runs are kept.", file=sys.stderr)
            return 1
    evaluate(args.runs, workers=args.workers, modal=args.modal, tasks=subset)
    if subset:
        res, runs = check_runs(args.runs, tasks=set(subset), runs_per_task=0)
    else:
        res, runs = check_runs(args.runs)
    print_result(res)
    if not res.ok:
        return 1
    rows = score_cached(runs, runs[0]["format"], args.runs)
    s = sc.summarize(rows)
    label = next(v["label"] for v in sc.VERSIONS["versions"] if v["id"] == sc.CURRENT)
    print(f"\nAgentLens leaderboard, {label} · {s['runs']} runs on {s['tasks']} tasks · {summary_text(s)}")
    if subset:
        print(f"\nSmoke test on {len(subset)} task(s): everything works end to end. This is not a submission; "
              f"a submission needs all {len(all_tasks())} tasks with {RUNS_PER_TASK} runs each (run without --tasks).")
        return 0
    print("\nTo submit: python leaderboard/submit.py publish --name \"My Agent\" --model \"my-model\" "
          "--upload hf:<your-name>/agentlens-runs")
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    tasks = all_tasks()
    attempts = attempt_folders(args.runs, tasks) if args.runs.is_dir() else []
    pending = [a.name for a in attempts if not (a / "report.json").is_file()]
    if not attempts or pending:
        print(f"error: {args.runs} has no evaluated runs" + (f" ({', '.join(pending)} not evaluated)" if pending else "")
              + ". Run them first: python leaderboard/submit.py run", file=sys.stderr)
        return 1
    if args.out is None:
        args.out = protocol.ROOT / "leaderboard" / "submissions" / re.sub(r"[^a-z0-9._-]+", "-", args.name.lower()).strip("-.")
    args.publishing = True
    if cmd_prepare(args) != 0:
        return 1
    meta = json.loads((args.out / "metadata.json").read_text(encoding="utf-8"))
    if not str(meta.get("trajectories_url", "")).startswith("https://"):
        print("Upload the archive (or rerun with --upload), set trajectories_url, then run open-pr.")
        return 0
    if not args.yes:
        answer = input(f"Open a public pull request for {args.out.name} on {getattr(args, 'repo', UPSTREAM)}? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print(f"Not opened. When ready: python leaderboard/submit.py open-pr {args.out}")
            return 0
    return cmd_open_pr(argparse.Namespace(folder=args.out, dry_run=False, repo=getattr(args, "repo", UPSTREAM)))


def cmd_open_pr(args: argparse.Namespace) -> int:
    sub = args.folder
    meta_path = sub / "metadata.json"
    if not meta_path.is_file() or not (sub / "scores.csv").is_file():
        print(f"error: {sub} has no metadata.json and scores.csv; run prepare first", file=sys.stderr)
        return 1
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not str(meta.get("trajectories_url", "")).startswith("https://"):
        print(f"error: set \"trajectories_url\" in {meta_path} to the archive's public https:// link first", file=sys.stderr)
        return 1
    rel = sub.resolve().relative_to(protocol.ROOT)
    branch = f"submission/{sub.name}"
    dry = args.dry_run

    target = getattr(args, "repo", None) or UPSTREAM
    user = run(["gh", "api", "user", "--jq", ".login"], dry, capture=True) or "<you>"
    # the target repository as a git remote (added as "target" if no remote points to it)
    remotes = run(["git", "remote", "-v"], dry, capture=True)
    base = next((ln.split()[0] for ln in remotes.splitlines() if re.search(rf"[:/]{re.escape(target)}(\.git)?\s", ln + " ")), None)
    if base is None:
        base = "target"
        run(["git", "remote", "add", base, f"https://github.com/{target}.git"], dry)
    own = target.split("/")[0].lower() == user.lower()
    if own:
        push_to, head = base, branch            # your own repository (e.g. a fork for testing): push the branch to it
    else:
        run(["gh", "repo", "fork", target, "--remote", "--remote-name", "fork"], dry)
        push_to, head = "fork", f"{user}:{branch}"
    run(["git", "fetch", base, "main"], dry)
    run(["git", "switch", "-c", branch, f"{base}/main"], dry)
    run(["git", "add", str(rel)], dry)
    run(["git", "commit", "-m", f"Add {meta['name']} to the leaderboard"], dry)
    run(["git", "push", "-u", push_to, branch], dry)
    body = (f"Leaderboard submission: **{meta['name']}** ({meta['model']}, {meta['agent']}).\n\n"
            f"- Trajectories: {meta['trajectories_url']}\n"
            f"- Harness logs: {meta.get('evaluation_logs_url') or 'not linked'}\n\n"
            "Prepared with `leaderboard/submit.py`. CI re-scores the archive and comments with the result.")
    run(["gh", "pr", "create", "--repo", target, "--head", head, "--base", "main",
         "--title", f"Leaderboard submission: {meta['name']}", "--body", body], dry)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("tasks", help="print the task ids")
    fmt_help = "trajectory format (default: detected from the files)"
    c = sub.add_parser("check", help="validate your runs")
    c.add_argument("runs", type=Path, help="runs folder or CSV")
    c.add_argument("--format", default="auto", choices=("auto",) + sc.FORMATS, help=fmt_help)
    def submission_args(p: argparse.ArgumentParser, out_required: bool, runs_option: bool = False) -> None:
        if runs_option:
            p.add_argument("--runs", type=Path, default=Path("runs"), help="runs folder (default: runs)")
        else:
            p.add_argument("runs", type=Path, help="runs folder or CSV")
        p.add_argument("--format", default="auto", choices=("auto",) + sc.FORMATS, help=fmt_help)
        p.add_argument("--name", required=True, help="display name on the leaderboard")
        p.add_argument("--model", required=True, help="model name and version")
        p.add_argument("--agent", help="agent harness (default: the harness run used, e.g. OpenHands)")
        p.add_argument("--org", default="", help="organization (optional)")
        p.add_argument("--upload", help="upload the archive: hf:<namespace>/<dataset> or gh:<owner>/<repo>")
        p.add_argument("--trajectories-url", default="", help="public link to the archive, if you upload it yourself")
        p.add_argument("--logs-url", default="", help="public link to your SWE-bench harness logs (optional)")
        p.add_argument("--out", type=Path, required=out_required,
                       help="submission folder" + ("" if out_required else " (default: leaderboard/submissions/<name>)"))
        p.add_argument("--archive", type=Path, help="where to write the archive (default: ./<name>-trajectories.tar.gz)")

    def eval_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--workers", type=int, default=4, help="parallel evaluations (at most 75%% of CPU cores)")
        p.add_argument("--modal", action="store_true", help="evaluate in the cloud with Modal instead of local Docker")

    r = sub.add_parser("run", help="run your agent, evaluate with SWE-bench Verified, score with AgentLens")
    r.add_argument("--runs", type=Path, default=Path("runs"), help="runs folder (default: runs)")
    r.add_argument("--tasks", help="smoke test: comma-separated task ids, or N for the first N tasks (not a submission)")
    r.add_argument("--attempts", type=int, default=RUNS_PER_TASK,
                   help=f"attempts per task (default {RUNS_PER_TASK}, the number the leaderboard requires)")
    r.add_argument("--jobs", type=int, default=1, help="agent runs in parallel (default 1; with --openhands, OpenHands workers)")
    r.add_argument("--openhands", action="store_true", help="run OpenHands (OpenHands/benchmarks) as the agent")
    r.add_argument("--llm-config", type=Path, help="OpenHands LLM config JSON, e.g. {\"model\": ..., \"api_key\": ...}")
    r.add_argument("--workspace", default="docker", choices=("docker", "remote"), help="where OpenHands runs tasks (default: docker)")
    r.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS, help=f"OpenHands step budget per task (default {MAX_ITERATIONS}, as the reference runs)")
    r.add_argument("--openhands-dir", type=Path, help="use an existing OpenHands/benchmarks checkout")
    r.add_argument("--from-openhands", type=Path, nargs="+", metavar="OUTPUT_JSONL",
                   help="import OpenHands output.jsonl files you already have, one per attempt")
    eval_args(r)
    r.add_argument("cmd", nargs=argparse.REMAINDER, help="-- followed by the command that runs your agent on one task")
    pub = sub.add_parser("publish", help="upload the runs and open the pull request")
    submission_args(pub, out_required=False, runs_option=True)
    pub.add_argument("--yes", action="store_true", help="open the pull request without asking")
    pub.add_argument("--repo", default=UPSTREAM, help=f"repository to open the pull request on (default: {UPSTREAM}; e.g. your fork, to test)")
    e = sub.add_parser("evaluate", help="run the SWE-bench Verified harness on each attempt")
    e.add_argument("runs", type=Path, help="runs folder")
    eval_args(e)
    p = sub.add_parser("prepare", help="check, score, package and optionally upload")
    submission_args(p, out_required=True)
    o = sub.add_parser("open-pr", help="open the pull request for a prepared submission (needs gh)")
    o.add_argument("folder", type=Path)
    o.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    o.add_argument("--repo", default=UPSTREAM, help=f"repository to open the pull request on (default: {UPSTREAM}; e.g. your fork, to test)")
    args = ap.parse_args()
    handlers = {"tasks": cmd_tasks, "check": cmd_check, "prepare": cmd_prepare, "open-pr": cmd_open_pr,
                "evaluate": cmd_evaluate, "publish": cmd_publish, "run": cmd_run}
    sys.exit(handlers[args.command](args))


if __name__ == "__main__":
    main()

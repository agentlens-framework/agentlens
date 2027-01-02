"""Run, score and submit an agent on the AgentLens-Bench leaderboard.

  run       run your agent on every task, evaluate its patches with the official
            SWE-bench Verified harness, and score the runs with AgentLens
  import    import runs you already have (exports from an evaluation platform)
  start     a guided submission: import or run, then publish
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

    trajectory.json     the run's trajectory (OpenHands or ATIF), or
    events.jsonl        a Copilot CLI / Copilot SDK session's event journal
    patch.diff          the patch it produced (empty if none)

run keeps them under runs/attempt-<n>/<task_id>/, skips runs that already
finished, adds each attempt's SWE-bench report (report.json), and saves the
scores, which publish reuses.

    python leaderboard/submit.py run --attempts 5 -- python my_agent.py --instance {task_id} --out {output_dir}
    python leaderboard/submit.py publish --name "My Agent" --model "my-model" --upload hf:my-name/agentlens-runs

Already ran your agent? Put the runs in that layout (or pass a predictions.jsonl
per attempt) and call run without a command to evaluate and score them.

Have exports from an evaluation platform (one zip per run, Copilot CLI or OpenHands)?

    python leaderboard/submit.py import exports/

reads them, lists anything missing, and writes the runs layout (see importer.py).
start asks which of the two you need and walks you through to the pull request.

Other commands, for doing one step at a time:
  tasks     print the 47 task ids (SWE-bench Verified instance ids)
  evaluate  run the SWE-bench Verified harness on each attempt (Docker, or --modal)
  check     validate the runs
  prepare   score, package and upload into a submission folder
  open-pr   open the pull request for a submission folder (needs gh)

Leaderboard version: every command takes --leaderboard (default: the current version). With
--leaderboard v2 it works on AgentLens-Bench v2: its 100 tasks, its references and scoring rule, and the
harness as part of the entry (model x harness). Scoring v2 needs the v2 reference pack:

    python leaderboard/v2/reference_pack.py fetch
    python leaderboard/submit.py import exports/ --leaderboard v2
    python leaderboard/submit.py publish --leaderboard v2 --name "My Agent" --upload hf:my-name/agentlens-runs

Requires the SDK (pip install ./sdk), Docker or a Modal account for the
SWE-bench harness, and gh for the pull request.

Code layout: this file holds the commands and the checks. The runs folder layout is in layout.py,
the benchmark's tasks and grading in benchmarks/, each harness's export reading, checks and runner in
harnesses/, and small shared helpers in common.py (docs/EXTENDING.md).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import common
import harnesses
import layout
import protocol
import score_submission as sc
from benchmarks import CURRENT as bench
from common import run, sha256_file
from harnesses import openhands as oh

RUNS_PER_TASK = 5   # runs (attempts) of every task that a submission must have
BOARD = sc.CURRENT  # the leaderboard version the commands work on (--leaderboard)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
UPSTREAM = "agentlens-framework/agentlens"

# Names from the modules this file builds on, kept importable from submit.
SWEBENCH_DATASET = bench.DATASET
PREDICTION_FILES = bench.PREDICTION_FILES
read_report = bench.read_report
load_predictions = bench.load_predictions
report_covers = bench.report_covers
ensure_swebench = bench.ensure_harness
ensure_docker = common.ensure_docker
TRAJECTORY_NAMES = layout.TRAJECTORY_NAMES
_task_dirs = layout.task_dirs
_find_patch = layout.find_patch
_find_trajectory = layout.find_trajectory
_provenance = layout.provenance
OPENHANDS_REPO = oh.REPO
OPENHANDS_COMMIT = oh.COMMIT
OPENHANDS_DATASET = oh.DATASET
MAX_ITERATIONS = oh.MAX_ITERATIONS
import_openhands = oh.import_output
openhands_checkout = oh.prepare_checkout
forget_unfinished = oh.forget_unfinished


@dataclass
class CheckResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    models: set[str] = field(default_factory=set)   # the models the trajectories name (those that name one)

    @property
    def ok(self) -> bool:
        return not self.errors


def all_tasks() -> list[str]:
    return sc.board_tasks(BOARD) if sc.v2board.is_board(BOARD) else bench.tasks()


_BENCH_HASHES: set[str] | None = None


def bench_hashes() -> set[str]:
    """SHA-256 of every reference trajectory file (to reject copies of the references): the AgentLens-Bench runs
    and, for a version 2.x leaderboard, its reference runs."""
    global _BENCH_HASHES
    if _BENCH_HASHES is None:
        _BENCH_HASHES = {sha256_file(p) for p in (protocol.ROOT / "agentlens-bench" / "trajectories").rglob("*.json")}
    if sc.v2board.is_board(BOARD):
        return _BENCH_HASHES | {d["sha256"] for d in sc.load_references(BOARD)["donors"].values()}
    return _BENCH_HASHES


# ── Finding runs ──────────────────────────────────────────────────────────

def detect_format(path: Path) -> str:
    """The trajectory's format, detected by the SDK's adapters; one of the formats the leaderboard accepts."""
    from swe_trace_sdk import adapters

    try:
        fmt = adapters.detect(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: not a trajectory in a format the leaderboard accepts ({', '.join(sc.FORMATS)}): {e}") from e
    if fmt not in sc.FORMATS:
        raise ValueError(f"{path}: {fmt} trajectories are not accepted; use one of {', '.join(sc.FORMATS)}")
    return fmt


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
            traj = layout.find_trajectory(attempt, task)
            if traj is not None:
                patch = layout.find_patch(attempt, task)
                prov = layout.provenance(attempt, task)
                runs.append({"task_id": task, "trajectory": str(traj.resolve()), "resolved": task in resolved,
                             "run_id": f"{task}#{len(runs)}", "attempt": attempt.name,
                             "patch": str(patch.resolve()) if patch else "",
                             "started": prov.get("started", ""), "source_run_id": prov.get("platform_run_id", "")})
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
        return any((folder / n).is_file() for n in bench.PREDICTION_FILES + ("report.json",)) or \
            any(layout.find_trajectory(folder, t) for t in tasks[:5] + tasks[-5:])
    if holds_runs(root):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and holds_runs(p))


def evaluate(root: Path, workers: int = 4, modal: bool = False, install: bool = True, env: dict | None = None,
             tasks: list[str] | None = None) -> list[Path]:
    """Run the SWE-bench Verified harness for every attempt whose report.json is missing or does not cover all of
    its patches (for example after failed runs were retried); return the attempts evaluated. The harness reuses its
    earlier results for patches it already evaluated."""
    tasks = tasks or all_tasks()
    attempts = attempt_folders(root, tasks)
    if not attempts:
        raise SystemExit(f"{root}: no runs yet. Run your agent: python leaderboard/submit.py run -- <command that runs your agent on {{task_id}}>")
    todo = [a for a in attempts if not bench.report_covers(a, bench.load_predictions(a, tasks))]
    for a in attempts:
        if a not in todo:
            print(f"{a.name}: already evaluated (report.json)")
    if not todo:
        return []
    bench.ensure_harness(install)
    if not modal:
        common.ensure_docker()
    for attempt in todo:
        preds = bench.load_predictions(attempt, tasks)
        if not preds:
            raise SystemExit(f"{attempt}: no patches found. Add predictions.jsonl (instance_id, model_patch) "
                             "or a <task_id>.patch file per task.")
        missing = len(tasks) - len(preds)
        print(f"{attempt.name}: evaluating {len(preds)} patches with the {bench.NAME} harness"
              + (f" ({missing} task(s) have no patch and count as unresolved)" if missing else ""))
        work = attempt / ".swebench"
        work.mkdir(exist_ok=True)
        pred_file = work / "predictions.jsonl"
        pred_file.write_text("".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8")
        run_id = f"agentlens-{attempt.name}"
        cmd = bench.harness_command(pred_file, [p["instance_id"] for p in preds], run_id, workers=workers, modal=modal)
        print("$ " + " ".join(cmd[:8]) + " ...")
        try:
            subprocess.run(cmd, check=True, cwd=work, env=env)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"{attempt.name}: the SWE-bench harness failed ({e.returncode}); see the output above") from e
        report = bench.find_report(work, run_id)
        if report is None:
            raise SystemExit(f"{attempt.name}: the harness wrote no report in {work}")
        shutil.copy(report, attempt / "report.json")
        print(f"{attempt.name}: {len(bench.read_report(attempt / 'report.json'))} of {len(tasks)} tasks resolved -> {attempt / 'report.json'}")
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
            if layout.find_trajectory(out.parent, task) is None:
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
            ok = layout.find_trajectory(root / attempt, task) is not None
            if not ok:
                failed.append(name)
            print(f"  [{i}/{len(todo)}] {name}: " + ("done" if ok else f"no trajectory (exit {code}, see agent.log)"))
    return failed


def run_openhands(root: Path, llm_config: Path, attempts: int, workspace: str = "docker", workers: int = 4,
                  max_iterations: int = MAX_ITERATIONS, checkout: Path | None = None, tasks: list[str] | None = None) -> None:
    """Run OpenHands on every task (or the given ones) for each attempt; see harnesses/openhands.py."""
    oh.run(root, llm_config, attempts, tasks or all_tasks(), workspace=workspace, workers=workers,
           max_iterations=max_iterations, checkout=checkout)


def runs_fingerprint(runs: list[dict]) -> str:
    h = hashlib.sha256(f"{protocol.VERSION}|{BOARD}|{sc.SCORING_RULE}".encode())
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
    scored = sc.score_runs(runs, fmt, sc.load_references(BOARD), version=BOARD)
    if cache_dir is not None:
        sc.write_scores(cache_dir / "agentlens-scores.csv", scored)
        (cache_dir / "agentlens-scores.json").write_text(json.dumps({"fingerprint": fp, "format": fmt}) + "\n", encoding="utf-8")
        with (cache_dir / "agentlens-scores.csv").open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return scored


# ── Checking ──────────────────────────────────────────────────────────────

def check_runs(source: Path, fmt: str = "auto", tasks: set[str] | None = None, load: bool = True,
               runs_per_task: int | None = None, require_patches: bool = False) -> tuple[CheckResult, list[dict]]:
    """Validate runs. Returns the result and the runs (each with its detected "format").

    runs_per_task overrides the required runs per task (RUNS_PER_TASK); 0 skips the rule.
    require_patches: every run must come with its patch (CI; archives made by this version always have them).
    When the runs are loaded, the integrity checks (integrity.py) run too.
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
    if require_patches:
        no_patch = [r["run_id"] for r in runs if not r.get("patch") or not Path(r["patch"]).is_file()]
        if no_patch:
            res.errors.append(f"{len(no_patch)} run(s) have no patch file, e.g. {no_patch[:3]}; "
                              "package the runs again with the latest submit.py (it includes the patches)")
    platform_ids = Counter(r.get("source_run_id") for r in runs if r.get("source_run_id"))
    reused = [i for i, n in platform_ids.items() if n > 1]
    if reused:
        res.errors.append(f"{len(reused)} platform run id(s) appear more than once, e.g. {reused[:3]}; each run counts once")
    import importer   # importer.when: platform start times
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_task[r["task_id"]].append(r)
    for task, task_runs in by_task.items():
        times = [importer.when(r["started"]) for r in task_runs if r.get("started")]
        if len(times) == len(task_runs) and times != sorted(times):
            res.errors.append(f"{task}: the attempts are not in the order the runs started; attempt 1 must be the first run")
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

    import integrity
    import scoring

    signatures: dict[str, tuple[str, int, str]] = {}
    for r in runs:
        try:
            t = trace_api.load(r["trajectory"], format=r["format"])
        except Exception as e:  # noqa: BLE001 - report any parse failure
            res.errors.append(f"{r['run_id']}: cannot read as {r['format']}: {type(e).__name__}: {e}")
            continue
        if len(t.states) < 2:
            res.warnings.append(f"{r['run_id']}: trajectory has no tool calls")
        states = scoring.trace_states(t)
        if r.get("patch") and Path(r["patch"]).is_file():
            errs, warns = integrity.patch_agreement(Path(r["patch"]).read_text(encoding="utf-8", errors="replace"),
                                                    states, r["task_id"])
            res.errors += [f"{r['run_id']}: {m}" for m in errs]
            res.warnings += [f"{r['run_id']}: {m}" for m in warns]
        n, sig = integrity.step_signature(states)
        signatures[r["run_id"]] = (r["task_id"], n, sig)
        if (model := harnesses.trajectory_model(t, r["trajectory"])) is not None:
            res.models.add(model)
        res.errors += [f"{r['run_id']}: {m}" for m in harnesses.run_problems(t, r["trajectory"])]
    errs, warns = integrity.copies(signatures)
    res.errors += errs
    res.warnings += warns
    distinct = {common.norm_model(m): m for m in res.models}
    if len(distinct) > 1:
        res.errors.append(f"the trajectories ran different models ({', '.join(sorted(distinct.values()))}); "
                          "a submission is one model")
    return res, runs


# ── Packaging and upload ─────────────────────────────────────────────────

def build_archive(runs: list[dict], archive: Path) -> str:
    """Write a reproducible .tar.gz with runs.csv, the trajectories and the patches; return its SHA-256.
    CI evaluates the patches itself, so a run without a patch file gets an empty one (it cannot pass)."""
    entries, counters = [], Counter()
    for r in runs:
        counters[r["task_id"]] += 1
        ext = ".jsonl" if Path(r["trajectory"]).suffix == ".jsonl" else ".json"
        k = counters[r["task_id"]]
        name = f"trajectories/{r['task_id']}/run{k}{ext}"
        patch = f"patches/{r['task_id']}/run{k}.diff"
        entries.append((name, Path(r["trajectory"]), r, patch))

    csv_buf = io.StringIO()
    w = csv.writer(csv_buf, lineterminator="\n")
    w.writerow(["task_id", "trajectory", "resolved", "patch", "started", "source_run_id"])
    for name, _, r, patch in entries:
        w.writerow([r["task_id"], name, "true" if r["resolved"] else "false", patch, r.get("started") or "",
                    r.get("source_run_id") or ""])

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
        for name, path, r, patch in entries:
            add(tar, name, path.read_bytes())
            src = Path(r["patch"]) if r.get("patch") else None
            add(tar, patch, src.read_bytes() if src is not None and src.is_file() else b"")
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
    args.model = args.model or run_info.get("model")
    if not args.agent:
        print("error: pass --agent (the harness your agent ran in)", file=sys.stderr)
        return 1
    if not args.model:
        print("error: pass --model (the model your agent ran)", file=sys.stderr)
        return 1
    res, runs = check_runs(args.runs, args.format)
    print_result(res)
    if not res.ok:
        return 1
    if res.models and not any(common.same_model(args.model, m) for m in res.models):
        print(f"error: --model is {args.model!r} but the trajectories ran {', '.join(sorted(res.models))}", file=sys.stderr)
        return 1
    fmt = runs[0]["format"]

    archive = args.archive or Path(f"{args.out.name}-trajectories.tar.gz")
    digest = build_archive(runs, archive)
    print(f"Packaged {len(runs)} {fmt} trajectories -> {archive} (sha256 {digest[:12]}...)")

    refs = sc.load_references(BOARD)
    rows = score_cached(runs, fmt, args.runs if args.runs.is_dir() else None)
    url = args.trajectories_url
    if args.upload:
        url = upload(archive, args.upload, f"agentlens-{args.out.name}")
        print(f"Uploaded the archive -> {url}")

    args.out.mkdir(parents=True, exist_ok=True)
    sc.write_scores(args.out / "scores.csv", rows)
    args.format, args.trajectories_url = fmt, url
    meta = {**sc.base_metadata(args, refs, BOARD), "trajectories_sha256": digest,
            "evaluation_logs_url": args.logs_url, "runs": len(runs)}
    if run_info:
        meta["run"] = run_info
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    s = sc.summarize(rows, BOARD)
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
            n = oh.import_output(path, args.runs / f"attempt-{k}", tasks)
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
    s = sc.summarize(rows, BOARD)
    label = sc.board(BOARD)["label"]
    print(f"\nAgentLens leaderboard, {label} · {s['runs']} runs on {s['tasks']} tasks · {summary_text(s)}")
    if subset:
        print(f"\nSmoke test on {len(subset)} task(s): everything works end to end. This is not a submission; "
              f"a submission needs all {len(all_tasks())} tasks with {RUNS_PER_TASK} runs each (run without --tasks).")
        return 0
    print("\nTo submit: python leaderboard/submit.py publish --name \"My Agent\" --model \"my-model\" "
          "--upload hf:<your-name>/agentlens-runs")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    """Import runs you already have (exports from an evaluation platform), check them, evaluate and score."""
    import tempfile

    import importer

    subset = select_tasks(args.tasks)          # a smoke test on a few tasks; not a submission
    tasks = subset or all_tasks()
    required = 0 if subset else RUNS_PER_TASK
    with tempfile.TemporaryDirectory(prefix="agentlens-import-") as work:
        res = importer.collect(args.exports, tasks, required, Path(work), model=args.model, harness=args.harness)
    print(importer.report_text(res, tasks, required or RUNS_PER_TASK))
    usable = res.complete if not subset else (not res.errors and bool(res.runs))
    if not usable:
        print(f"\nNothing was written. Fix what is listed above and run import again; a submission needs all "
              f"{len(all_tasks())} tasks with {RUNS_PER_TASK} runs each.", file=sys.stderr)
        return 1
    importer.write_runs(res, args.runs)
    print(f"\nWrote {sum(len(r) for r in res.runs.values())} runs to {args.runs}/")
    pending = [a for a in attempt_folders(args.runs, tasks) if not (a / "report.json").is_file()]
    if pending:
        print(f"{len(pending)} attempt(s) have no test results from the platform; evaluating them with the SWE-bench harness")
        evaluate(args.runs, workers=args.workers, modal=args.modal, tasks=tasks)
    check, runs = check_runs(args.runs, tasks=set(tasks), runs_per_task=0 if subset else None)
    print_result(check)
    if not check.ok:
        return 1
    s = sc.summarize(score_cached(runs, runs[0]["format"], args.runs), BOARD)
    print(f"\n{res.model} in {res.harness}: {s['runs']} runs on {s['tasks']} tasks · {summary_text(s)}")
    if subset:
        print(f"\nSmoke test on {len(subset)} task(s): the import works end to end. This is not a submission.")
        return 0
    print(f'\nTo submit: python leaderboard/submit.py publish --runs {args.runs} --name "My Agent" '
          f"--upload hf:<your-name>/agentlens-runs   (the model and harness come from the import)")
    return 0


def _ask(prompt: str, default: str = "") -> str:
    answer = input(prompt).strip()
    return answer or default


def cmd_start(args: argparse.Namespace) -> int:
    """A guided submission: import the logs you have, or run your agent; then publish."""
    print("AgentLens-Bench leaderboard submission\n")
    runs = Path(_ask("Folder for your runs [runs]: ", "runs"))
    have = _ask("Do you already have logs of your agent's runs, for example exports from an evaluation platform "
                "(one zip per run)? [y/N] ").lower() in ("y", "yes")
    if have:
        where = _ask("Where are they? A folder of export zips, or the zip files (separated by spaces): ")
        if not where:
            print("No logs given.", file=sys.stderr)
            return 1
        ns = argparse.Namespace(exports=[Path(w) for w in where.split()], runs=runs, tasks=None, model=None,
                                harness=None, workers=args.workers, modal=args.modal)
        if cmd_import(ns) != 0:
            return 1
    else:
        kind = _ask("Run OpenHands with your model (o), or your own agent with a command (c)? [o/c] ").lower()
        ns = argparse.Namespace(runs=runs, tasks=None, attempts=RUNS_PER_TASK, jobs=args.jobs, openhands=False,
                                llm_config=None, workspace="docker", max_iterations=MAX_ITERATIONS, openhands_dir=None,
                                from_openhands=None, workers=args.workers, modal=args.modal, cmd=[])
        if kind.startswith("o"):
            ns.openhands, ns.llm_config = True, Path(_ask("Your OpenHands LLM config (JSON with model and api_key) [llm.json]: ",
                                                          "llm.json"))
        else:
            cmd = _ask("The command that runs your agent on one task ({task_id} and {output_dir} are filled in): ")
            if not cmd:
                print("No command given.", file=sys.stderr)
                return 1
            import shlex
            ns.cmd = shlex.split(cmd)
        if cmd_run(ns) != 0:
            return 1
    if _ask("\nPublish these runs to the leaderboard now? [y/N] ").lower() not in ("y", "yes"):
        print(f"When ready: python leaderboard/submit.py publish --runs {runs} --name \"My Agent\" --upload hf:<you>/agentlens-runs")
        return 0
    info = json.loads((runs / "agentlens-run.json").read_text(encoding="utf-8")) if (runs / "agentlens-run.json").is_file() else {}
    ns = argparse.Namespace(runs=runs, format="auto", name=_ask("Name on the leaderboard: "),
                            model=_ask(f"Model [{info.get('model', '')}]: ", info.get("model", "")) or None,
                            agent=_ask(f"Harness [{info.get('harness', '')}]: ", info.get("harness", "")) or None,
                            org=_ask("Organization (optional): "),
                            upload=_ask("Upload the archive to (hf:<namespace>/<dataset> or gh:<owner>/<repo>): ") or None,
                            trajectories_url="", logs_url="", out=None, archive=None, yes=False, repo=UPSTREAM)
    if not ns.name:
        print("A name is needed.", file=sys.stderr)
        return 1
    return cmd_publish(ns)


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
            "Prepared with `leaderboard/submit.py`. CI checks the runs, evaluates every patch with the SWE-bench "
            "harness, re-scores the archive, comments with the result and merges the pull request if everything passes.")
    run(["gh", "pr", "create", "--repo", target, "--head", head, "--base", "main",
         "--title", f"Leaderboard submission: {meta['name']}", "--body", body], dry)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    board = argparse.ArgumentParser(add_help=False)
    board.add_argument("--leaderboard", choices=sc.BOARDS, default=sc.CURRENT,
                       help=f"leaderboard version (default: {sc.CURRENT}; v2: AgentLens-Bench v2)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("tasks", parents=[board], help="print the task ids")
    fmt_help = "trajectory format (default: detected from the files)"
    c = sub.add_parser("check", parents=[board], help="validate your runs")
    c.add_argument("runs", type=Path, help="runs folder or CSV")
    c.add_argument("--format", default="auto", choices=("auto",) + sc.FORMATS, help=fmt_help)
    def submission_args(p: argparse.ArgumentParser, out_required: bool, runs_option: bool = False) -> None:
        if runs_option:
            p.add_argument("--runs", type=Path, default=Path("runs"), help="runs folder (default: runs)")
        else:
            p.add_argument("runs", type=Path, help="runs folder or CSV")
        p.add_argument("--format", default="auto", choices=("auto",) + sc.FORMATS, help=fmt_help)
        p.add_argument("--name", required=True, help="display name on the leaderboard")
        p.add_argument("--model", help="model name and version (default: the model the import found)")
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

    r = sub.add_parser("run", parents=[board], help="run your agent, evaluate with SWE-bench Verified, score with AgentLens")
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
    pub = sub.add_parser("publish", parents=[board], help="upload the runs and open the pull request")
    submission_args(pub, out_required=False, runs_option=True)
    pub.add_argument("--yes", action="store_true", help="open the pull request without asking")
    pub.add_argument("--repo", default=UPSTREAM, help=f"repository to open the pull request on (default: {UPSTREAM}; e.g. your fork, to test)")
    im = sub.add_parser("import", parents=[board], help="import runs you already have (evaluation platform exports), check and score them")
    im.add_argument("exports", type=Path, nargs="+", help="export zips or folders, or a folder that holds them")
    im.add_argument("--runs", type=Path, default=Path("runs"), help="where to write the runs (default: runs; must be empty)")
    im.add_argument("--model", help="import only this model's runs")
    im.add_argument("--harness", help="import only this harness's runs (e.g. openhands, github)")
    im.add_argument("--tasks", help="smoke test: comma-separated task ids, or N for the first N tasks (not a submission)")
    eval_args(im)
    st = sub.add_parser("start", parents=[board], help="guided submission: import your logs or run your agent, then publish")
    st.add_argument("--jobs", type=int, default=1, help="agent runs in parallel, if you run your agent")
    eval_args(st)
    e = sub.add_parser("evaluate", parents=[board], help="run the SWE-bench Verified harness on each attempt")
    e.add_argument("runs", type=Path, help="runs folder")
    eval_args(e)
    p = sub.add_parser("prepare", parents=[board], help="check, score, package and optionally upload")
    submission_args(p, out_required=True)
    o = sub.add_parser("open-pr", parents=[board], help="open the pull request for a prepared submission (needs gh)")
    o.add_argument("folder", type=Path)
    o.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    o.add_argument("--repo", default=UPSTREAM, help=f"repository to open the pull request on (default: {UPSTREAM}; e.g. your fork, to test)")
    args = ap.parse_args()
    global BOARD
    BOARD = args.leaderboard
    handlers = {"tasks": cmd_tasks, "check": cmd_check, "prepare": cmd_prepare, "open-pr": cmd_open_pr,
                "evaluate": cmd_evaluate, "publish": cmd_publish, "run": cmd_run, "import": cmd_import,
                "start": cmd_start}
    sys.exit(handlers[args.command](args))


if __name__ == "__main__":
    main()

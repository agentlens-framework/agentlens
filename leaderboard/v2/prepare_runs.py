"""Prepare the AgentLens v2 runs: one folder per run, from the evaluation platform's batch bundles.

The v2 runs come as one zip per platform batch (a model on a harness, one attempt over the 100 tasks), laid out as
<data>/<harness>/<model>/attempt-<n>/<model>_<harness>_attempt<n>_<run id>.zip. Each bundle holds run_metadata.json
and, per task, swebench.eval.x86_64.<task>-output.zip (the agent's output) with its logs. An attempt can have a
second bundle with the tasks that were run again. <data>/grades.csv lists every graded run (harness, model,
attempt, task, the platform's run id) with its pass/fail: official_grade, from the official SWE-bench harness.

For every row of grades.csv this script takes the task's output from the bundle named by the run id, reads it with
the harness's export reader (harnesses/), checks it, and writes

    <data>/runs/<harness>/<model>/attempt-<n>/<task>/
        trajectory.json or events.jsonl   the run's trajectory, as the harness wrote it
        patch.diff                        the patch the run produced
        trace.json                        the trajectory as the SDK reads it (Trace.save), so scoring parses it once
        provenance.json                   the platform's run id, batch and start time

and <data>/runs.csv, one row per run, and the run table results/v2_runs.csv (pool.write_table). Checks: the bundle and the task's output exist, the output holds the
harness's trajectory, the model the run names is the model in grades.csv, there is a patch, the SDK reads the
trajectory, and no credentials appear in it. Runs that fail a check are listed and left out of runs.csv.

Usage (requires the SDK: pip install ./sdk):
    python leaderboard/v2/prepare_runs.py /path/to/agentlens-v2-data --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import harnesses  # noqa: E402
import importer  # noqa: E402

HARNESSES = {"openhands": harnesses.openhands, "copilot-cli": harnesses.copilot}
MEMBER = "swebench.eval.x86_64.{task}-output.zip"
INDEX_FIELDS = ["harness", "model", "attempt", "task", "run_id", "passed", "format", "trajectory",
                "trace", "patch", "steps", "session_model", "harness_version", "started"]


def bundle_path(data: Path, harness: str, model: str, attempt: str, run: str) -> Path:
    return data / harness / model / f"attempt-{attempt}" / f"{model}_{harness}_attempt{attempt}_{run}.zip"


def prepare_bundle(job: tuple) -> tuple[list[dict], list[str]]:
    """Write the runs of one bundle; return (index rows, problems)."""
    from swe_trace_sdk import trace as trace_api
    logging.disable(logging.WARNING)

    data, harness, model, attempt, run, rows = job
    reader = HARNESSES[harness]
    bundle = bundle_path(data, harness, model, attempt, run)
    out_rows, problems = [], []
    if not bundle.is_file():
        return [], [f"{bundle.relative_to(data)}: bundle not found ({len(rows)} graded runs)"]
    with zipfile.ZipFile(bundle) as z, tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            meta = json.loads(z.read("run_metadata.json"))
        except (KeyError, ValueError):
            meta = {}
        names = set(z.namelist())
        for row in rows:
            task, where = row["task"], f"{harness}/{model}/attempt-{attempt}/{row['task']}"
            member = MEMBER.format(task=task)
            if member not in names:
                problems.append(f"{where}: no {member} in {bundle.name}")
                continue
            inner = tmp / f"{task}.zip"
            inner.write_bytes(z.read(member))
            out = tmp / task
            try:
                importer.safe_unzip(inner, out, [importer.MAX_EXPORT_BYTES])
            except importer.ExportError as e:
                problems.append(f"{where}: {e}")
                continue
            hits = sorted(out.rglob(reader.EXPORT_FILE), key=lambda p: len(p.parts))
            if not hits:
                problems.append(f"{where}: no {reader.EXPORT_FILE} in the task's output")
                continue
            exp = importer.Export(source=f"{bundle.name}:{task}", task=task, model=meta.get("model") or model)
            reader.read_export(hits[0].parent, exp)
            if exp.patch is None:                       # the patch sits at the top of the output folder
                for name in reader.EXPORT_PATCH_FILES:
                    found = sorted(out.rglob(name), key=lambda p: len(p.parts))
                    if found:
                        exp.patch = found[0].read_text(encoding="utf-8", errors="replace")
                        break
            if exp.task != task:
                exp.errors.append(f"the output is for {exp.task}")
            if not common.same_model(exp.model, model):
                exp.errors.append(f"the run names model {exp.model!r}, grades.csv says {model!r}")
            if exp.trajectory is None:
                exp.errors.append("no trajectory")
            if exp.patch is None:
                exp.errors.append("no patch")
            for label, rx in importer.SECRET_RES.items():
                if exp.trajectory and rx.search(exp.trajectory[1].decode("utf-8", "replace")):
                    exp.errors.append(f"the trajectory contains what looks like {label}")
            if exp.errors:
                problems += [f"{where}: {m}" for m in exp.errors]
                continue
            dest = data / "runs" / harness / model / f"attempt-{attempt}" / task
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True)
            traj = dest / exp.trajectory[0]
            traj.write_bytes(exp.trajectory[1])
            (dest / "patch.diff").write_text(exp.patch or "", encoding="utf-8")
            try:
                tr = trace_api.load(str(traj), format=reader.SDK_FORMAT)
            except Exception as e:  # noqa: BLE001 - report any reader failure
                problems.append(f"{where}: the SDK cannot read the trajectory: {type(e).__name__}: {e}")
                shutil.rmtree(dest)
                continue
            tr.save(str(dest / "trace.json"))
            prov = {"platform_run_id": run, "bundle": bundle.name, "started": exp.started or "",
                    "harness_version": exp.harness_version or ""}
            (dest / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
            rel = lambda p: str(p.relative_to(data))   # noqa: E731
            out_rows.append({
                "harness": harness, "model": model, "attempt": attempt, "task": task, "run_id": run,
                "passed": row["official_grade"] == "pass",
                "format": reader.SDK_FORMAT, "trajectory": rel(traj), "trace": rel(dest / "trace.json"),
                "patch": rel(dest / "patch.diff"), "steps": sum(1 for s in tr.states.values() if s.log_entry),
                "session_model": exp.model or "", "harness_version": exp.harness_version or "", "started": exp.started or "",
            })
            shutil.rmtree(out, ignore_errors=True)
            inner.unlink()
    return out_rows, problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="the folder with copilot-cli/, openhands/ and grades.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-table", type=Path, default=None,
                    help="where to write the run table (default: leaderboard/results/v2_runs.csv)")
    args = ap.parse_args()
    data = args.data.resolve()
    grades = list(csv.DictReader((data / "grades.csv").open(encoding="utf-8")))
    seen = Counter((r["harness"], r["model"], r["attempt"], r["task"]) for r in grades)
    dupes = [k for k, n in seen.items() if n > 1]
    if dupes:
        raise SystemExit(f"grades.csv lists {len(dupes)} runs twice, e.g. {dupes[0]}")
    unknown = sorted({r["harness"] for r in grades} - set(HARNESSES))
    if unknown:
        raise SystemExit(f"grades.csv names harnesses this script cannot read: {unknown}")
    bad = sorted({r["official_grade"] for r in grades} - {"pass", "fail"})
    if bad:
        raise SystemExit(f"grades.csv has official_grade values other than pass/fail: {bad}")
    jobs = defaultdict(list)
    for r in grades:
        jobs[(r["harness"], r["model"], r["attempt"], r["run"])].append(r)
    work = [(data, *k, v) for k, v in sorted(jobs.items())]
    rows, problems = [], []
    with Pool(args.workers) as pool:
        for i, (r, p) in enumerate(pool.imap_unordered(prepare_bundle, work), 1):
            rows += r
            problems += p
            print(f"{i}/{len(work)} bundles, {len(rows)} runs", flush=True)
    rows.sort(key=lambda r: (r["harness"], r["model"], int(r["attempt"]), r["task"]))
    with (data / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} of {len(grades)} graded runs prepared -> {data / 'runs.csv'}")
    from v2 import pool
    table = args.run_table or pool.RUNS_TABLE   # the runs without their trace paths, for building the leaderboard
    pool.write_table(data, table)
    print(f"run table -> {table}")
    for p in sorted(problems):
        print(f"problem: {p}")


if __name__ == "__main__":
    main()

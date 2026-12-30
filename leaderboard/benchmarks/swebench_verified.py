"""SWE-bench Verified: the tasks, and grading with the official SWE-bench harness.

A run passes when its patch makes the task's FAIL_TO_PASS tests pass without breaking PASS_TO_PASS,
as judged by the `swebench` package (pinned to HARNESS_VERSION in CI). The harness runs each task in
the task's Docker image, locally or on Modal.

Standard library only.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import common
import layout
import protocol

NAME = "SWE-bench Verified"
DATASET = "SWE-bench/SWE-bench_Verified"            # the harness's --dataset_name
HF_DATASET = "princeton-nlp/SWE-bench_Verified"     # the same tasks on Hugging Face (OpenHands, fetch_sources.py)
HARNESS_VERSION = "5.0.2"                           # pinned in CI, so results do not depend on when they were checked
TASK_ID = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]*__[A-Za-z0-9_.-]+-\d+)")
PREDICTION_FILES = ("predictions.jsonl", "predictions.json", "preds.json", "all_preds.jsonl")


def tasks() -> list[str]:
    """The leaderboard's tasks: those of the AgentLens-Bench reference runs."""
    return sorted({r["task_id"] for r in protocol.load_annotations()})


def load_predictions(attempt: Path, tasks: list[str]) -> list[dict]:
    """The attempt's patches for these tasks, in SWE-bench prediction format."""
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
        if task not in preds and (patch := layout.find_patch(attempt, task)) is not None:
            preds[task] = {"instance_id": task, "model_patch": patch.read_text(encoding="utf-8")}
    for p in preds.values():
        p.setdefault("model_name_or_path", "agent")
        p["model_patch"] = p.get("model_patch") or ""
    return [preds[t] for t in tasks if t in preds]


def ensure_harness(install: bool) -> None:
    if importlib.util.find_spec("swebench") is not None:
        return
    if not install:
        raise SystemExit("The SWE-bench harness is not installed: pip install swebench")
    print("Installing the SWE-bench harness (pip install swebench) ...")
    common.run([sys.executable, "-m", "pip", "install", "--quiet", "swebench"])


def harness_command(pred_file: Path, instance_ids: list[str], run_id: str, workers: int = 1,
                    modal: bool = False) -> list[str]:
    """The SWE-bench harness command that grades pred_file; it writes its report into pred_file's folder."""
    work = pred_file.parent
    cmd = [sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", DATASET,
           "--predictions_path", str(pred_file.resolve()), "--instance_ids", *instance_ids,
           "--run_id", run_id, "--max_workers", str(workers), "--report_dir", str(work.resolve())]
    if modal:
        cmd += ["--modal", "true"]
    return cmd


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


def find_report(work: Path, run_id: str) -> Path | None:
    """The report the harness wrote for run_id in work, or None."""
    reports = [p for p in work.glob(f"*.{run_id}.json") if read_report(p) is not None]
    return reports[0] if reports else None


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

"""Where runs live on disk. Every command reads and writes the same layout:

    runs/
      agentlens-run.json            how the runs were made (harness, model, step budget, ...)
      attempt-<n>/
        report.json                 the benchmark's results for this attempt
        <task_id>/
          trajectory.json           the trajectory (or events.jsonl, ...: TRAJECTORY_NAMES)
          patch.diff                the patch the run produced
          provenance.json           the platform's run id and start time (written by import)

Flat attempts work too: attempt-<n>/<task_id>.json (or .jsonl) with <task_id>.patch or .diff next to it.

Standard library only.
"""

from __future__ import annotations

import json
from pathlib import Path

# Trajectory file names searched for in a task folder, in order. Each harness's TRAJECTORY_FILE
# (harnesses/<name>.py) must be listed; trajectory_openhands.json is the name AgentLens-Bench uses.
TRAJECTORY_NAMES = ("trajectory_openhands.json", "trajectory.json", "events.jsonl")


def task_dirs(attempt: Path, task: str) -> list[Path]:
    """Folders for one task: named by the task id, or the id followed by a separator."""
    if not attempt.is_dir():
        return []
    return sorted(p for p in attempt.iterdir() if p.is_dir() and p.name.startswith(task)
                  and (p.name == task or p.name[len(task)] in "-_."))


def find_patch(attempt: Path, task: str) -> Path | None:
    for ext in (".patch", ".diff"):
        if (attempt / f"{task}{ext}").is_file():
            return attempt / f"{task}{ext}"
    for folder in task_dirs(attempt, task):
        hits = sorted(folder.rglob("*.diff")) + sorted(folder.rglob("*.patch"))
        if hits:
            return hits[0]
    return None


def find_trajectory(attempt: Path, task: str) -> Path | None:
    if not attempt.is_dir():
        return None
    for ext in (".json", ".jsonl"):
        direct = attempt / f"{task}{ext}"
        if direct.is_file():
            return direct
    for folder in task_dirs(attempt, task):
        for name in TRAJECTORY_NAMES:
            hits = sorted(folder.rglob(name))
            if hits:
                return hits[0]
        jsons = [p for p in folder.rglob("*.json") if p.name != "report.json"]
        if len(jsons) == 1:
            return jsons[0]
    return None


def provenance(attempt: Path, task: str) -> dict:
    """The run's provenance.json (written by import: the platform's run id and start time), if any."""
    for folder in task_dirs(attempt, task):
        path = folder / "provenance.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                return {}
            if not isinstance(data, dict):
                return {}
            return {k: str(v) for k, v in data.items() if k in ("started", "platform_run_id") and v}
    return {}

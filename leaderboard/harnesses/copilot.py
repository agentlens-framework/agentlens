"""GitHub Copilot CLI (and the Copilot SDK): reading its exports and checking its runs.

A run's trajectory is the session's event journal (events.jsonl), or the JSON event stream that
`copilot -p ... --output-format json` prints; the SDK's `copilot` adapter reads both. Evaluation
platforms export the stream as copilot-cli.jsonl, with the run's patch as changes.patch.
"""

from __future__ import annotations

import json
from pathlib import Path

import common

NAME = "GitHub Copilot CLI"
SDK_FORMAT = "copilot"
TRAJECTORY_FILE = "events.jsonl"            # the file name in the runs layout
EXPORT_FILE = "copilot-cli.jsonl"           # the trajectory in a platform export
EXPORT_PATCH_FILES = ("changes.patch",)


def read_export(out: Path, exp) -> None:
    """Fill in exp (importer.Export) from the agent output folder of a platform export."""
    data = (out / EXPORT_FILE).read_bytes()
    exp.harness = NAME
    exp.trajectory = (TRAJECTORY_FILE, data)
    for line in data.decode("utf-8", "replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "session.start":
            d = event.get("data") or {}
            exp.harness_version = d.get("copilotVersion") or exp.harness_version
            session_model = d.get("selectedModel")
            if session_model:
                if exp.model and not common.same_model(exp.model, session_model):
                    exp.errors.append(f"the platform says model {exp.model!r} but the session ran {session_model!r}")
                exp.model = session_model
            exp.started = exp.started or d.get("startTime") or ""
            break
    for name in EXPORT_PATCH_FILES:
        if (out / name).is_file():
            exp.patch = (out / name).read_text(encoding="utf-8", errors="replace")
            break


def model_from_file(path: str | Path) -> str | None:
    """The SDK's reading already records the session's model (trace.metadata["model"])."""
    return None


def run_problems(trace, path: str | Path) -> list[str]:
    """Errors for a Copilot session whose log is split over several files (the trace's metadata records it)."""
    journals = trace.metadata.get("journal_files") or []
    if trace.metadata.get("journal_incomplete") or len(journals) > 1:
        # The archive holds one file per run, so a session log split over several files would be
        # scored differently by CI. Copilot only splits it when COPILOT_SESSION_EVENT_LOG_ROTATION_BYTES is set.
        return [f"the Copilot session log is split over several files ({', '.join(journals)})"
                + (" and an earlier one is missing" if trace.metadata.get("journal_incomplete") else "")
                + "; rerun without COPILOT_SESSION_EVENT_LOG_ROTATION_BYTES"]
    return []

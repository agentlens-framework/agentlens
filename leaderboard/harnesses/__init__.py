"""Agent harnesses the leaderboard accepts runs from. One module per harness.

Reading a harness's trajectory is the SDK's job (an adapter in swe_trace_sdk.adapters). What the
leaderboard needs on top of that lives here. A harness module provides:

    NAME                the harness's display name ("OpenHands"), recorded in agentlens-run.json
    SDK_FORMAT          the SDK adapter that reads its trajectories (also in score_submission.FORMATS)
    TRAJECTORY_FILE     the trajectory's file name in the runs layout (also in layout.TRAJECTORY_NAMES)
    EXPORT_FILE         the file that holds the trajectory in an evaluation platform's export
    EXPORT_PATCH_FILES  files that may hold the patch in an export
    read_export(out, exp)
                        fill in an importer.Export from an export's agent output folder: harness,
                        trajectory (file name, bytes), patch, and what the run records about itself
                        (model, harness_version, started, max_iterations), or add to exp.errors
    model_from_file(path)
                        the model a trajectory file names, when the SDK's reading does not record it
    run_problems(trace, path)
                        errors that only this harness's records show (a step budget above the
                        references', a session log split over several files, ...). Every harness's
                        checks run on every run, so each must return [] for runs it does not
                        recognise; this keeps them working on runs saved in the SDK's trace format.

A harness the leaderboard can run itself also has a runner (openhands.run). ALL lists the harnesses;
the order decides which export file is looked for first. See docs/EXTENDING.md.

Standard library only (the SDK's trace objects are passed in).
"""

from __future__ import annotations

from pathlib import Path

from . import copilot, openhands

ALL = (copilot, openhands)

# Files that mark an export's agent output folder: each harness's trajectory, the platform's
# test result, then the patch files.
EXPORT_MARKERS = (tuple(h.EXPORT_FILE for h in ALL) + ("eval.json",)
                  + tuple(name for h in ALL for name in h.EXPORT_PATCH_FILES))


def for_format(fmt: str):
    """The harness whose trajectories the SDK reads as fmt, or None (ATIF, saved traces)."""
    return next((h for h in ALL if h.SDK_FORMAT == fmt), None)


def for_export(out: Path):
    """The harness whose trajectory file is in an export's agent output folder, or None."""
    return next((h for h in ALL if (out / h.EXPORT_FILE).is_file()), None)


def export_names() -> str:
    """The export trajectory files, for messages: 'copilot-cli.jsonl (GitHub Copilot CLI) or output.jsonl (OpenHands)'."""
    return " or ".join(f"{h.EXPORT_FILE} ({h.NAME})" for h in ALL)


def trajectory_model(trace, path: str | Path | None = None) -> str | None:
    """The model a trajectory says it ran: from the SDK's reading or, failing that, from the file itself."""
    model = (trace.metadata or {}).get("model")
    if isinstance(model, str) and model.strip():
        return model
    if path is None:
        return None
    return next((m for h in ALL if (m := h.model_from_file(path))), None)


def run_problems(trace, path: str | Path) -> list[str]:
    """Errors for one run from every harness's own checks. Each check looks only at its own harness's
    records, and a run saved as an SDK trace keeps them (trace.metadata), so all of them run on every run."""
    return [m for h in ALL for m in h.run_problems(trace, path)]

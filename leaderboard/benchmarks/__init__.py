"""Benchmarks the leaderboard evaluates agents on. One module per benchmark.

A benchmark module says which tasks exist and how a patch is graded. It provides:

    NAME                    shown in messages ("SWE-bench Verified")
    DATASET                 the dataset name the grader takes
    HARNESS_VERSION         the grader version CI pins (.github/workflows/leaderboard-verify.yml)
    TASK_ID                 a regex that finds a task id in a file or folder name
    PREDICTION_FILES        files in an attempt folder that hold the attempt's patches
    tasks()                 the leaderboard's task ids, sorted
    load_predictions(attempt, tasks)
                            the attempt's patches, as the grader's prediction records
    ensure_harness(install) check (or install) the grader
    harness_command(pred_file, instance_ids, run_id, workers, modal)
                            the command that grades a predictions file
    find_report(work, run_id)
                            the report that command wrote, or None
    read_report(path)       the resolved task ids in a report, or None if the file is not one
    report_covers(attempt, preds)
                            whether the attempt's report.json graded all of these patches

CURRENT is the benchmark the leaderboard runs on. submit.py and verify_submission.py find tasks and
grade patches only through CURRENT and the names above. The OpenHands runner (harnesses/openhands.py)
and fetch_sources.py are written for SWE-bench and use swebench_verified directly. docs/EXTENDING.md
lists what else a new benchmark needs (reference runs and edit locations).

Standard library only.
"""

from . import swebench_verified

CURRENT = swebench_verified

__all__ = ["CURRENT", "swebench_verified"]

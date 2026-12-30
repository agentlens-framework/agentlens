# Adding a harness or a benchmark

AgentLens scores an agent's process by comparing its trajectory with reference trajectories of the
same task. Supporting another agent harness or another benchmark touches a small, fixed set of files.
This guide lists them.

## How a run flows through the code

1. **The harness writes logs.** Each harness has its own format: an OpenHands event history, a
   Copilot CLI session journal, and so on.
2. **An SDK adapter reads the logs into a `Trace`.** Adapters live in
   [`sdk/src/swe_trace_sdk/adapters/`](../sdk/src/swe_trace_sdk/adapters/README.md), one per format.
   Everything after this point works on traces and does not depend on the harness.
3. **The leaderboard checks and scores the trace.** Scripts are in [`leaderboard/`](../leaderboard):

| File | Holds |
|---|---|
| `submit.py` | The submission commands (`run`, `import`, `check`, `prepare`, `publish`, ...) and `check_runs`, the checks every run goes through. |
| `verify_submission.py` | What CI runs on a submission pull request. |
| `importer.py` | Reading evaluation-platform exports: one zip per run, with `run_metadata.json` and `eval.json`. |
| `integrity.py` | Checks that do not depend on the harness: the patch agrees with the trajectory, and no run is a copy. |
| `layout.py` | The runs folder layout (`runs/attempt-<n>/<task_id>/`) and how files are found in it. |
| `common.py` | Shared helpers: hashing, running commands, Docker, comparing model names. |
| `benchmarks/` | One module per benchmark: its tasks and how a patch is graded. |
| `harnesses/` | One module per harness: reading its exports, its own checks, and a runner if the leaderboard can run it. |
| `scoring.py`, `edits.py`, `protocol.py` | Reference match, edit location, and which reference runs each run is scored against. |

`benchmarks/__init__.py` and `harnesses/__init__.py` list the names every module must provide.
`leaderboard/tests/test_modules.py` checks them, so a module that misses one fails the tests.

## Adding a harness

**1. Read its logs in the SDK.** Follow the steps in the
[adapter guide](../sdk/src/swe_trace_sdk/adapters/README.md). The adapter maps the harness's tool calls
to the canonical tools (`read_file`, `replace_string_in_file`, `run_in_terminal`, ...). It is
registered in `BUILTIN_MODULES` in `adapters/base.py`. After this step, `trace.load(path, format="auto")`
reads the harness's runs.

**2. Add `leaderboard/harnesses/<name>.py`.** Copy `harnesses/copilot.py` as a starting point. It needs:

| Name | What to put there |
|---|---|
| `NAME` | The display name recorded in `agentlens-run.json` and `metadata.json`. |
| `SDK_FORMAT` | The adapter's name from step 1. |
| `TRAJECTORY_FILE` | The trajectory's file name in the runs layout, such as `events.jsonl`. |
| `EXPORT_FILE`, `EXPORT_PATCH_FILES` | Where an evaluation platform's export keeps the trajectory and the patch. |
| `read_export(out, exp)` | Fills in an `importer.Export` from an export's output folder: the trajectory, the patch, and the model and version the run records. |
| `model_from_file(path)` | The model the file names, when the SDK's reading does not record it. Otherwise return None. |
| `run_problems(trace, path)` | Errors that only this harness's records can show, such as a step budget above the references' 100 steps. It runs on every run, so return an empty list for runs of other harnesses. |

**3. Register it.** Edit these three places:

- Add the module to `ALL` in `harnesses/__init__.py`.
- Add `SDK_FORMAT` to `FORMATS` in `score_submission.py`.
- Add `TRAJECTORY_FILE` to `TRAJECTORY_NAMES` in `layout.py`, unless it is already there.

**4. Test it.** `test_modules.py` checks the registration. Add an import test to
`leaderboard/tests/test_import.py` with a small synthetic export, built in the test like the
Copilot and OpenHands ones. Do not commit real platform logs.

**5. Optionally, let the leaderboard run it.** `harnesses/openhands.py` has a `run()` that sets up the
harness and runs it on every task. `submit.py run --openhands` calls it. A new runner needs its own flag
in `submit.py`. A harness without a runner is still supported through `submit.py import` and through
`submit.py run -- <command>`.

## Adding a benchmark

A benchmark needs reference runs before it can be scored, so this is a larger change than a harness.

**1. Add `leaderboard/benchmarks/<name>.py`.** Use `benchmarks/swebench_verified.py` as the model. It
provides the task list, the prediction files, and the official grader's command and report format.
Set `CURRENT` in `benchmarks/__init__.py` to it. `submit.py` and `verify_submission.py` find tasks and
grade patches only through `CURRENT`. The OpenHands runner in `harnesses/openhands.py` and
`fetch_sources.py` are written for SWE-bench and use `swebench_verified` directly, so a new benchmark
needs its own versions of them.

**2. Build the reference set.** Scoring compares each run with passing reference runs of the same
task. The new tasks need:

- reference trajectories under `agentlens-bench/trajectories/<task_id>/`;
- rows in `agentlens-bench/annotations/tasks.csv` and `trajectories.csv` (task, run, model, passed);
- the donor lists, built with `python leaderboard/build_references.py`.

Each task needs passing runs from several models. A run is scored against other models' runs only.
With fewer than two of them (`protocol.MIN_DONORS`), it falls back to any passing runs and is flagged.

**3. Check what edit location assumes.** `edits.py` locates edits in Python functions, and
`fetch_sources.py` fetches the edited files at each task's base commit from the SWE-bench dataset.
For tasks in other languages, or tasks that are not repository fixes, extend `edits.py`. Otherwise
score with reference match only, which needs a new scoring rule in `scoring.py` and a new version
in `versions.json`.

**4. Update CI.** `.github/workflows/leaderboard-verify.yml` installs the grader and evaluates one task
per job. Pin the new grader's version there. Keep it equal to the module's `HARNESS_VERSION`, which
`test_modules.py` checks.

**5. Present it.** `build.py` renders one leaderboard. Showing two benchmarks side by side needs a
benchmark field in each submission's `metadata.json` and a page per benchmark.

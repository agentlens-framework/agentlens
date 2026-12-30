# AgentLens-Bench leaderboard · Version 1.3

The [leaderboard](https://agentlens-framework.github.io/agentlens/leaderboard.html) ranks coding agents on 47 tasks from **SWE-bench Verified** by **clean pass rate**: the share of all runs that pass and are not Lucky, i.e. that solve the task through a sound process. Next to it are the pass rate, the **process quality** (the average quality, 0–100, of each agent's passing runs with every task counting equally, comparing them with known-good runs of the same task), the share of Ideal, Solid and Lucky passes, and the share of **Unlucky fails** (failing runs that score in the Ideal band). Each earlier version keeps its own page, linked from the leaderboard's Versions panel; [`CHANGELOG.md`](CHANGELOG.md) lists what each version changed.

## What your agent is scored against

You submit only your agent's runs.

**Tasks:** 47 tasks from **SWE-bench Verified**, listed in [`agentlens-bench/annotations/tasks.csv`](../agentlens-bench/annotations/tasks.csv).

**References.** For each task, runs are compared with reference PTAs built from passing runs of that task by the 8 models below: 865 runs in total, all with the OpenHands harness. Each PTA is built from up to 5 of these runs (fewer on the few tasks with fewer passing runs).

| Model | Organization | Reference runs |
|---|---|---|
| Claude Opus 4.5 | Anthropic | 152 |
| Claude Opus 4.6 | Anthropic | 149 |
| Claude Sonnet 4.5 | Anthropic | 146 |
| GPT-5.2-Codex | OpenAI | 121 |
| Gemini 2.5 Pro | Google | 81 |
| GPT-4.1 | OpenAI | 80 |
| GPT-5.3-Codex | OpenAI | 80 |
| GPT-4o | OpenAI | 56 |

**How your runs are scored:**
- You only send your own agent's runs. They are never added to any reference, and you don't need to send any extra runs.
- Each model on the table is compared with runs from the other models, not its own, because its own runs would make it look better than it is. (On two tasks that only one other model solved, 7 runs of Opus 4.5 and Sonnet 4.5 have to use a fallback reference that includes their own model's runs.)
- Your runs are compared with each of the models' reference sets in turn (8 per task, or 7 on a few tasks), and the scores are averaged. So your agent is scored against the same references as the models already on the table.
- This is repeated for five fixed random picks of reference runs, the same for everyone.

Two files list the references:
- [`references/v1.json`](references/v1.json) lists the exact runs in every PTA: under `by_model`, each baseline model's set (the runs it is scored against, and one of the sets a submission is scored against).
- [`references/v1_summary.json`](references/v1_summary.json) lists, for each task, its reference runs by model and the size of its PTAs. The leaderboard page shows the same as a table.

## Submit your agent

There are two ways in, and both end in the same pull request and the same checks:
- **You haven't run the benchmark yet:** `run` runs your agent on the 47 tasks (step 2).
- **You already have the runs,** for example exports from an evaluation platform: `import` reads them and tells you exactly what is missing (step 2b).

`python leaderboard/submit.py start` asks which one you need and walks you through to the pull request. Nobody has to send runs to a maintainer: CI checks every submission and re-runs every patch with the SWE-bench harness. A maintainer then approves the pull request, and it merges and appears on the leaderboard by itself.

**You need:**
- Python 3.10–3.12
- [Docker](https://docs.docker.com/get-docker/), for OpenHands and the SWE-bench Verified harness. Alternatively, evaluate in the cloud with `--modal`, which needs a [Modal](https://modal.com) account.
- `git`, `make` and [`uv`](https://docs.astral.sh/uv/), which are used to set up OpenHands
- The [GitHub CLI](https://cli.github.com/) (`gh auth login`) to open the pull request
- `huggingface_hub` (`huggingface-cli login`) if you upload to Hugging Face

### 1. Get the benchmark

```bash
git clone https://github.com/agentlens-framework/agentlens
cd agentlens
pip install ./sdk
```

### 2. Run and score

Agents run in the [OpenHands](https://github.com/OpenHands/benchmarks) harness, which the reference runs also used. Give `run` your model's LLM config:

```bash
echo '{"model": "anthropic/claude-sonnet-4-5", "api_key": "sk-..."}' > llm.json
python leaderboard/submit.py run --openhands --llm-config llm.json --attempts 5 --jobs 4
```

**What `run` does:**
1. **Sets up OpenHands once.** It clones [OpenHands/benchmarks](https://github.com/OpenHands/benchmarks) at a pinned commit into `~/.cache/agentlens` and builds its Docker images for the 47 tasks.
2. **Runs OpenHands on every task, once per attempt.** The leaderboard needs exactly 5 attempts (`--attempts 5`, the default), so every task has 5 runs. Each run gets at most 100 steps, the budget the reference runs had, and there are no retries. `--jobs` sets how many tasks run in parallel.
3. **Evaluates the patches** with the official SWE-bench Verified harness.
4. **Scores the runs** with AgentLens and prints the result.

If it stops, run the same command again; finished attempts are kept.

**Try it on a few tasks first.** `--tasks 2 --attempts 1` (or `--tasks <id>,<id>`) runs, evaluates and scores only those tasks, so you can check your setup and LLM config cheaply. It is a smoke test, not a submission: delete `runs/` (or use another `--runs` folder) before the full run.

**Options:**
- `--max-iterations` changes the step budget.
- `--workspace remote` uses the OpenHands remote runtime instead of local Docker. It needs `RUNTIME_API_KEY`.
- `--openhands-dir` uses your own OpenHands/benchmarks checkout.

Example output:

```
Building OpenHands Docker images for the 47 tasks (once) ...
OpenHands, attempt 1 of 5: 47 tasks (max 100 steps each) ...
  imported 47 of 47 runs into runs/attempt-1
  ...
attempt-1: evaluating 47 patches with the SWE-bench Verified harness
  ...
AgentLens leaderboard, Version 1.3 · 235 runs on 47 tasks · clean pass rate 50.5% · pass rate 83.0% · quality 62.0 · Lucky 39.2% · Unlucky fail 0.0%
```

Everything is kept under `runs/`:
- each run's trajectory and patch, in `runs/attempt-<n>/<task_id>/`
- each attempt's SWE-bench report
- the AgentLens scores

**Already ran OpenHands** on SWE-bench Verified? Import its `output.jsonl` files, one per attempt; `run` then evaluates and scores them:

```bash
python leaderboard/submit.py run --from-openhands attempt1/output.jsonl attempt2/output.jsonl attempt3/output.jsonl attempt4/output.jsonl attempt5/output.jsonl
```

Both current OpenHands (the Software Agent SDK, V1 events) and older OpenHands (V0 trajectories) are read.

**Other harnesses.** Give `run` the command that runs your agent on one task instead:

```bash
python leaderboard/submit.py run --attempts 5 -- python my_agent.py --instance {task_id} --out {output_dir}
```

It fills in `{task_id}`, `{output_dir}` and `{attempt}` for each run; the same values are also set as the environment variables `AGENTLENS_TASK_ID`, `AGENTLENS_OUTPUT_DIR` and `AGENTLENS_ATTEMPT`. Your command saves two files in `{output_dir}`:
- the trajectory: `trajectory.json` in OpenHands or ATIF format, or `events.jsonl` from a GitHub Copilot CLI or Copilot SDK session
- `patch.diff`: the patch, empty if none

**GitHub Copilot CLI.** Copilot keeps each session's log in `$COPILOT_HOME/session-state/<session id>/events.jsonl`. Run Copilot with `COPILOT_HOME` set to a folder inside `{output_dir}`, one session per run, and `run` finds the `events.jsonl` there. The [SDK README](../sdk/README.md#copilot-cli-sessions) describes how Copilot's tools become AgentLens steps.

### 2b. Or import runs you already have

If your agent already ran on the tasks elsewhere, for example on an evaluation platform that exports **one zip per run**, import those exports:

```bash
python leaderboard/submit.py import exports/          # a folder of export zips, or the zip files themselves
```

Two harnesses are read: **GitHub Copilot CLI** (the session's `copilot-cli.jsonl` and `changes.patch`) and **OpenHands** (its `output.jsonl`, and the OpenHands config for the model and the step budget). Each export can be the zip itself, with the agent's output in a nested zip, or an unpacked folder.

**What `import` does:**
1. Reads every export: the task, the model, the harness, the trajectory, the patch and the platform's test result.
2. Checks that they make one submission: one model in one harness (`--model` and `--harness` pick one out of a mix), no run given twice, and no credentials in a trajectory or a patch.
3. **Lists what is missing:** tasks without runs, tasks with fewer than 5 runs, runs without a patch or a test result. Then it stops and writes nothing, so you can add the missing runs and import again.
4. When everything is there, writes the runs in the layout above: the runs of each task become attempts 1 to 5 in the order they started. A task with more than 5 runs keeps the earliest 5, so which runs count never depends on which of them passed.
5. Checks and scores the runs, as `run` does.

Only each run's trajectory and patch are copied, with the platform's run id and start time (`provenance.json`), so every run can be traced back to the platform. The rest of the platform's metadata and logs, which can hold user names and internal links, is not.

`--tasks <id>` tries the import on a few tasks first; it is not a submission. Then publish as below. The model and the harness come from the import, so `--model` and `--agent` are not needed.

### 3. Publish

```bash
python leaderboard/submit.py publish \
  --name "My Agent" --model "my-model-2026-01" --org "My Lab" \
  --upload hf:your-name/agentlens-runs
```

`--agent` defaults to the harness that `run` used (OpenHands); pass it if you used another harness. This packages your runs into a reproducible archive and uploads it. `--upload hf:<namespace>/<dataset>` uses a Hugging Face dataset, `gh:<owner>/<repo>` a GitHub release, and `--trajectories-url` a link you host yourself. It writes `leaderboard/submissions/<name>/`, which holds `metadata.json` and the scores, and asks before it forks the repository and opens the pull request.

**Running the steps one at a time:**

| Step | Command |
|---|---|
| Print the task ids | `python leaderboard/submit.py tasks` |
| Evaluate with the SWE-bench harness | `python leaderboard/submit.py evaluate runs/` (add `--modal` for the cloud) |
| Validate the runs | `python leaderboard/submit.py check runs/` |
| Score, package and upload | `python leaderboard/submit.py prepare runs/ --name … --model … --agent … --upload … --out leaderboard/submissions/my-agent` |
| Open the pull request | `python leaderboard/submit.py open-pr leaderboard/submissions/my-agent` (add `--dry-run` to see the commands, or `--repo <you>/<fork>` to try the whole flow on your own fork) |

**What CI does.** No maintainer reads your runs; CI checks them:
1. Downloads the archive and confirms its SHA-256.
2. **Checks the runs** (`check_runs`, [`integrity.py`](integrity.py)): every task, 5 runs each, every run with its patch, and:
   - **the patch matches the trajectory:** every source file the patch changes was edited during the run;
   - **the declared model:** every trajectory names the model in `metadata.json` (Copilot sessions in their start event, OpenHands histories in their state events, ATIF in its header);
   - **the step budget:** an OpenHands run may not have a budget larger than the reference runs' 100 steps, nor take more steps than its budget;
   - **no copies:** no two runs, and no run and a reference run, take exactly the same steps (8 or more);
   - **provenance:** imported runs carry the platform's run id and start time; a platform run may appear only once, and each task's attempts must be in the order they started (attempt 1 first). The report shows when the runs started.
3. **Evaluates every patch itself** with the official SWE-bench Verified harness, one job per task. Every run's pass/fail must equal CI's result; a disagreement is evaluated once more, for flaky tests.
4. Re-scores the runs and requires an exact match with your `scores.csv`.
5. Comments with the result and a rank preview.
6. **A maintainer approves the pull request.** Once CI has verified the current commit and a maintainer (anyone with write access, other than the author) has approved that same commit, the pull request merges by itself and the leaderboard page is rebuilt. An approval of an earlier commit does not count, and a maintainer who asks for changes blocks the merge.

**What CI rejects:**
- a pull request that does anything but add one new folder under `leaderboard/submissions/` (deleting, renaming or changing an existing submission included; submit new runs under a new name)
- missing tasks, or any task without exactly 5 runs
- runs without a patch (archives from older versions of `submit.py`: package them again)
- a patch that changes a file the trajectory never touches
- trajectories that ran another model than the declared one, or different models
- an OpenHands run with a step budget over 100, or that took more steps than its budget
- a platform run listed twice, or attempts out of the order they started
- the same trajectory listed twice, copies of the reference runs, and runs that repeat each other's steps
- pass/fail that CI's own SWE-bench evaluation does not reproduce
- scores that do not reproduce

**What CI cannot check:** that the 5 runs of a task are the only ones you made. CI requires exactly 5, in the order they started, each a different platform run, and the report shows when they ran, so the approving maintainer can compare with the platform. But no file can prove that no other runs exist. Every merged submission's runs are public, so anyone can look.

**Running CI's checks yourself** before opening the pull request:

```bash
python leaderboard/verify_submission.py verify leaderboard/submissions/my-agent --archive my-agent-trajectories.tar.gz
```

### Version 2

AgentLens-Bench v2 has 100 SWE-bench Verified tasks, and each entry is a model in a harness. Every command takes
`--leaderboard v2`; the steps are the same as above:

```bash
python leaderboard/v2/reference_pack.py fetch                  # the version 2 reference runs, checked by SHA-256
python leaderboard/submit.py run --leaderboard v2 --openhands --llm-config llm.json --attempts 5 --jobs 4
python leaderboard/submit.py import exports/ --leaderboard v2  # or import runs you already have
python leaderboard/submit.py publish --leaderboard v2 --name "My Agent" --upload hf:your-name/agentlens-runs
```

- **Tasks:** `python leaderboard/submit.py tasks --leaderboard v2` prints the 100 task ids; every task needs 5 runs.
- **Harness:** `metadata.json` records it (`harness`: `openhands`, `copilot-cli`, or your harness's name), and the
  board lists your entry under it. OpenHands runs keep the reference runs' step budget of 100.
- **Scoring:** each run is scored against the board models' version 2 reference sets (each drawn without one
  model's runs, from every model and both harnesses), as the entries on the board are, under five draws. Each run gets
  one tier from its quality score averaged over the draws ([`v2/README.md`](v2/README.md)).
- **CI** checks and scores a submission for the version its `metadata.json` names, and also rejects runs that copy a
  version 2 reference run.

## How scores are computed

Each task's reference is a Prefix Tree Acceptor (PTA) merged from up to five passing runs of that task.
- **Which runs:** a baseline model is scored only against runs from other models (the first five of each draw's shuffled order that are not its own), so no model is compared against its own runs. The exception is the fallback rule: when fewer than 2 runs from other models pass a task, the run is scored against the other passing runs of that task, its own model's included (7 runs, on astropy-13236 and seaborn-3069; flagged in each model's details). A submitted run is scored against each baseline model's reference set with at least 2 runs, in turn, and the scores are averaged (`protocol.submission_references`); its sets are averaged within each draw, so every task still counts once. Submitters send only their own runs; they are never added to a reference.
- **Scoring time:** a full submission is scored against up to 8 references per task and draw, about 20 CPU-minutes for 235 runs (about 2 minutes on 10 cores, 5 on a 4-core machine; `score_submission.py` uses every core). CI re-scores in the same time.
- **Draws:** every run is scored under five fixed draws (seeds 42, 1, 2, 3, 4), and the leaderboard averages them.
- **Where the rules are:** the donor lists for every draw, task and model are in [`references/v1.json`](references/v1.json); `protocol.py` defines the rules.

**Version 1.3** ([`scoring.py`](scoring.py)): quality = 0.75 × reference match + 0.25 × edit location. Neither part includes the outcome.
- **Steps:** each tool call is a step, and each command of a terminal call that runs several is a step of its own, for the scored run and the reference runs alike ([`commands.py`](commands.py)).
  - A terminal call that runs several commands (joined with `&&`, `;` or line breaks) is one step per command. Each keeps its part of the output where the agent printed a header between them.
  - Changing directory, environment setup and printed headers are not steps. A loop, `if` block, pipeline or heredoc is one step.
  - An interpreter given by path or variable counts as `python`, without environment variables or wrappers such as `timeout` in front.
  - A command that only shows one repository file (`cat`, `sed -n`, `head`, `tail`) is a file read.
  - A command that writes a repository source file (`sed -i`, `cat > file`, a redirect) is an edit of that file.
- **Stages:** before a run's first change to the repository's source code, nothing counts as verification; a test run, a reproduction or a scratch script there is exploration.
- **Reference match:** the AgentLens score without its outcome term, against the consensus core of the reference PTA, i.e. the steps that at least two of the (up to five) reference runs take. A step counts only if the runs took semantically equivalent steps (AgentLens' state equivalence, ignoring shell prefixes such as `cd`), and paths end where at least two runs end (where no path does, where any reference run ends). The run is compared with one path through the core: among the paths through the most intent stages, the one it matches best.
- **Edit location** ([`edits.py`](edits.py)): how much of the closest **footprint** the run also changed, where a footprint is the set of functions one reference run changed.
  - Each function in the footprint counts 1 if the run edited it, 0.75 if the run edited a function that calls it or is called by it, and 0.5 for the same file.
  - The run takes its best footprint, so containing any known fix gives 100, and extra edits or combining approaches are never penalised.
  - Functions and the call graph come from the repository at the task's base commit (the snapshot in [`references/sources/`](references/sources/), made by `fetch_sources.py`).
  - Only reference runs are used, so no official solution is needed.
  - A run with no detected edit (or a task where no reference run made a detected edit) is scored on the reference match alone.

Tiers: a passing run is **Ideal** at 79 and above, **Lucky** below 61, and **Solid** otherwise. A failing run is an **Unlucky fail** at 79 and above (it went about the fix well and still failed), **Partial-fail** from 58 to 79, and **Off-track** otherwise. Each tier is counted per draw and averaged.

**Ranking:** the table is ordered by **clean pass rate**, the share of runs that pass and are not Lucky (per draw, averaged), shown with a 95% interval for re-running the same tasks.

**Every task counts equally.** Each task has weight 1 in every percentage, shared by its runs, and a task a model has no runs on counts as one failed run. The baseline models have 1 to 6 runs per task (GPT-4o and GPT-4.1 each have no runs on one task); a submission must have **exactly 5 runs of every task** (`submit.py run` makes 5 attempts by default, and `check`/`publish` refuse any other count).

[`CHANGELOG.md`](CHANGELOG.md) describes the earlier versions: version 1.2, which compares shell edits as terminal steps, version 1.1, which compares each tool call as one step, and version 1, which pools all runs and is ordered by quality.

## For maintainers

All scripts run from the repository root.

| Step | Command | Needs |
|---|---|---|
| Regenerate donor lists | `python leaderboard/build_references.py` | standard library |
| Score the baseline runs under a version (a few minutes with 8 workers) | `python leaderboard/score.py [--version v1.3] --workers 8` | SDK |
| Score the submissions on the leaderboard under a new version, from their archives | `python leaderboard/rescore_submissions.py --version v1.3` | SDK |
| Compare a new version with the previous one (length bias, pass/fail AUC, model order, share-matched tier cutoffs) | `python leaderboard/compare_versions.py v1.2 v1.3` | standard library |
| Summarise the reference graphs for the page | `python leaderboard/summarize_references.py` | SDK |
| Snapshot the edited source files at each task's base commit (once; needs network) | `python leaderboard/fetch_sources.py` | standard library |
| Rebuild the leaderboard page (every version, baselines and `submissions/`) | `python leaderboard/build.py` | standard library |
| Run the tests | `python -m unittest discover -s leaderboard/tests` | SDK |

**Code layout.** `submit.py` and `verify_submission.py` hold the commands. Each benchmark is a module in
[`benchmarks/`](benchmarks) (tasks and grading), and each harness is a module in [`harnesses/`](harnesses)
(reading its exports, its own checks, and the OpenHands runner). [`docs/EXTENDING.md`](../docs/EXTENDING.md)
lists the files to add for another harness or benchmark.

**Releasing a new version:**
1. Add its scoring rule to `scoring.py`.
2. Add an entry to the top of `versions.json`, and set `"current"` to it. The entry holds:
   - `id`, `label`, references, the scores file and tier thresholds
   - `default_sort` (`clean_pass` or `quality`), `unlucky_fail` (show the Unlucky fail tier and column) and `lede` (the page's subtitle)
   - `method`: the scoring sentence shown on its page
   - `changes`: what it changes, shown on earlier versions' pages
3. Score the baselines with `score.py --version <id>`, and the submissions with `rescore_submissions.py --version <id>`.
4. Add its entry to `CHANGELOG.md`.
5. Run `build.py`.

`build.py` writes the current version to `website/leaderboard.html` and each earlier version to `website/leaderboard-<id>.html`. Each earlier page shows its frozen table, its scoring method and the changes made since; the Versions panel links them all. New submissions are scored under the current version and record it as `leaderboard_version` in `metadata.json`.

**Workflows**

| Workflow | When it runs | What it does |
|---|---|---|
| `leaderboard-verify.yml` | on pull requests that touch `leaderboard/submissions/` | verifies the submission with the base branch's scripts, evaluates every patch with the SWE-bench harness (one job per task) and uploads a report and a verdict |
| `leaderboard-comment.yml` | after each verification run | posts the report on the pull request, without running code from the pull request |
| `leaderboard-review.yml` | on every pull request review | records the pull request, so the merge workflow checks it again; no access |
| `leaderboard-merge.yml` | after each verification and each review | runs `merge_gate.py` from the default branch: merges a pull request that only adds one new submission folder, whose current commit CI verified and a maintainer approved, then rebuilds the page; it never runs code from the pull request |
| `pages.yml` | on pushes to `main` that touch `website/` or `leaderboard/` | runs `build.py` before deploying, so merged submissions appear without a manual rebuild |
| `leaderboard-tests.yml` | on changes to the leaderboard scripts or the SDK | runs the tests and a test build of the page |

**Reviewing a submission: approve it.** CI does the checking and comments with the result. A maintainer reads the comment (and, if they want, the provenance line against the platform) and approves the pull request; `leaderboard-merge.yml` then merges it and rebuilds the page. A failed submission gets a comment saying why, and is never merged. The rules are in [`merge_gate.py`](merge_gate.py). This needs three repository settings:
- **Branch protection:** require one approving review on `main`, as a second guard. The merge workflow only merges approved pull requests, so it satisfies the rule.
- **Workflow permissions** (Settings → Actions → General): leave the `GITHUB_TOKEN` able to write; `leaderboard-merge.yml` asks for `contents`, `pull-requests` and `actions` write.
- **Fork pull requests** (Settings → Actions → General → approval for running workflows from forks): choose "Require approval for first-time contributors who are new to GitHub", the least strict option. GitHub always asks a maintainer to approve the first workflow run of a brand-new GitHub account; every other contributor's checks start by themselves. The verify workflow has no secrets and no write access, so running it on any pull request is safe.

Run `build.py` locally only if you want to commit an updated `website/leaderboard.html` for previews; the deployed page is always rebuilt.

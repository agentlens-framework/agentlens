# AgentLens-Bench leaderboard · Version 2.1

The [leaderboard](https://agentlens-framework.github.io/agentlens/leaderboard.html) ranks coding agents on 100 tasks from **SWE-bench Verified**. Each entry is a model in a harness (OpenHands, GitHub Copilot CLI, or the harness you submit with), ranked by **clean pass rate**: the share of all runs that pass and are not Lucky, i.e. that solve the task through a sound process. Next to it are the pass rate, the **process quality** (the average quality, 0–100, of the entry's passing runs with every task counting equally, comparing them with known-good runs of the same task), the share of Ideal, Solid, Different route and Lucky passes, and the share of **Unlucky fails** (failing runs that score in the Ideal band). The page also compares the two harnesses on equal terms. Each earlier version keeps its own page, linked from the leaderboard's Versions panel; [`CHANGELOG.md`](CHANGELOG.md) lists what each version changed.

## What your agent is scored against

You submit only your agent's runs.

**Tasks:** 100 tasks from **SWE-bench Verified**. `python leaderboard/submit.py tasks` prints them.

**References.** For each task, runs are compared with reference PTAs built from passing runs of that task by the 8 models in the table's setup, in both harnesses: 2,558 runs in total. Each PTA is built from up to 5 of these runs (fewer on the few tasks with fewer passing runs).

| Model | Harness | Reference runs |
|---|---|---|
| Claude Opus 5.5 | OpenHands · GitHub Copilot CLI | 274 · 271 |
| Claude Sonnet 5.5 | OpenHands · GitHub Copilot CLI | 237 · 214 |
| GPT-6.2 Sol | OpenHands · GitHub Copilot CLI | 195 · 199 |
| GPT-6.3 Astra | OpenHands · GitHub Copilot CLI | 197 · 182 |
| GPT-5.3-Codex | OpenHands · GitHub Copilot CLI | 129 · 141 |
| Claude Opus 4.5 | OpenHands | 207 |
| Claude Opus 4.6 | OpenHands | 192 |
| GPT-4.1 | OpenHands | 120 |

**How your runs are scored:**
- You only send your own agent's runs. They are never added to any reference, and you don't need to send any extra runs.
- A model on the table is never compared with its own runs, in either harness, because its own runs would make it look better than it is.
- Reference runs come from the models on the table, all in the same setup as the table: OpenHands with the pinned harness and its prompt, and GitHub Copilot CLI.
- The five runs of a reference follow fixed rules: one run per model before any model gives a second, older and newer models taking turns, and the two harnesses taking turns where both have passing runs from at least two models. Which model and which run come first is shuffled for each task.
- Your runs are compared with the reference set of each model on the table in turn, and the scores are averaged. So your agent is scored against the same references as the entries already on the table.
- This is repeated for five fixed shuffles, the same for everyone; a run's score is the average of the five.

Two files hold the references:
- [`references/v2.1.json`](references/v2.1.json) lists the exact runs in every reference set, with the SHA-256 of each run's trace.
- The **reference pack** holds the traces of the reference runs. `python leaderboard/v2/reference_pack.py fetch` downloads it from the release and checks every file.

## Submit your agent

There are two ways in, and both end in the same pull request and the same checks:
- **You haven't run the benchmark yet:** `run` runs your agent on the 100 tasks (step 2).
- **You already have the runs,** for example exports from an evaluation platform: `import` reads them and tells you exactly what is missing (step 2b).

`python leaderboard/submit.py start` asks which one you need and walks you through to the pull request. Nobody has to send runs to a maintainer: CI checks every submission and re-runs every patch with the SWE-bench harness. A maintainer then approves the pull request, and it merges and appears on the leaderboard by itself.

**You need:**
- Python 3.10–3.12
- [Docker](https://docs.docker.com/get-docker/), for OpenHands and the SWE-bench Verified harness. Alternatively, evaluate in the cloud with `--modal`, which needs a [Modal](https://modal.com) account.
- `git`, `make` and [`uv`](https://docs.astral.sh/uv/), which are used to set up OpenHands
- The [GitHub CLI](https://cli.github.com/) (`gh auth login`) to open the pull request
- `huggingface_hub` (`huggingface-cli login`) if you upload to Hugging Face

### 1. Get the benchmark and its references

```bash
git clone https://github.com/agentlens-framework/agentlens
cd agentlens
pip install ./sdk
python leaderboard/v2/reference_pack.py fetch
```

### 2. Run and score

Your entry is your model in your harness. With [OpenHands](https://github.com/OpenHands/benchmarks), give `run` your model's LLM config:

```bash
echo '{"model": "anthropic/claude-sonnet-4-5", "api_key": "sk-..."}' > llm.json
python leaderboard/submit.py run --openhands --llm-config llm.json --attempts 5 --jobs 4
```

**What `run` does:**
1. **Sets up OpenHands once.** It clones [OpenHands/benchmarks](https://github.com/OpenHands/benchmarks) at a pinned commit into `~/.cache/agentlens` and builds its Docker images for the 100 tasks.
2. **Runs OpenHands on every task, once per attempt.** The leaderboard needs exactly 5 attempts (`--attempts 5`, the default), so every task has 5 runs. Each run gets at most 100 steps, the budget the OpenHands reference runs had, and there are no retries. `--jobs` sets how many tasks run in parallel.
3. **Evaluates the patches** with the official SWE-bench Verified harness.
4. **Scores the runs** with AgentLens and prints the result.

If it stops, run the same command again; finished attempts are kept.

**Try it on a few tasks first.** `--tasks 2 --attempts 1` (or `--tasks <id>,<id>`) runs, evaluates and scores only those tasks, so you can check your setup and LLM config cheaply. It is a smoke test, not a submission: delete `runs/` (or use another `--runs` folder) before the full run.

**Options:**
- `--max-iterations` changes the step budget.
- `--workspace remote` uses the OpenHands remote runtime instead of local Docker. It needs `RUNTIME_API_KEY`.
- `--openhands-dir` uses your own OpenHands/benchmarks checkout.

At the end, `run` prints a line like:

```
AgentLens leaderboard, Version 2 · 500 runs on 100 tasks · clean pass rate … · pass rate … · quality … · Lucky … · Unlucky fail …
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

**Other harnesses,** such as GitHub Copilot CLI or your own agent. Give `run` the command that runs your agent on one task instead:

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

**Runs per task:** CI requires exactly 5 runs of each task, in the order they started, each a different platform run, and the report shows when they ran, so the approving maintainer can compare with the platform. Every merged submission's runs are public.

**Running CI's checks yourself** before opening the pull request:

```bash
python leaderboard/verify_submission.py verify leaderboard/submissions/my-agent --archive my-agent-trajectories.tar.gz
```

## How scores are computed

Each task's reference is a Prefix Tree Acceptor (PTA) merged from up to five passing runs of that task.
- **Which runs:** reference runs come from the models on the table, in the table's setup, and a model on the table is scored only against runs from other models, in either harness ([`v2/references.py`](v2/references.py)): one run per model before any gives a second, older and newer models taking turns, and the two harnesses taking turns where both have passing runs from at least two models. The exception is the fallback rule: when fewer than 2 runs from other models pass a task, the reference also uses the model's own runs. A task no model passes has no reference: its runs are not scored, and count as a pass (a clean one) or a fail.
- **Your runs:** a submitted run is scored against the reference set of each model on the table, in turn, and the scores are averaged within each draw, so every task still counts once ([`v2/board.py`](v2/board.py)). Submitters send only their own runs; they are never added to a reference.
- **Draws:** every run is scored under five fixed draws (seeds 42, 1, 2, 3, 4); a run's score is their average.
- **Where the rules are:** the donor lists for every draw, task and model are in [`references/v2.1.json`](references/v2.1.json).

**Version 2.x** ([`scoring.py`](scoring.py), rule `v2`): quality = 0.75 × reference match + 0.25 × edit location. Neither part includes the outcome.
- **Steps:** each tool call is a step, and each command of a terminal call that runs several is a step of its own, for the scored run and the reference runs alike ([`commands.py`](commands.py)).
  - A terminal call that runs several commands (joined with `&&`, `;` or line breaks) is one step per command. Each keeps its part of the output where the agent printed a header between them.
  - Changing directory, environment setup and printed headers are not steps. A loop, `if` block, pipeline or heredoc is one step.
  - An interpreter given by path or variable counts as `python`, without environment variables or wrappers such as `timeout` in front.
  - A command that only shows one repository file (`cat`, `sed -n`, `head`, `tail`) is a file read.
  - A command that writes a repository source file (`sed -i`, `cat > file`, a redirect) is an edit of that file.
- **Stages:** before a run's first change to the repository's source code, nothing counts as verification; a test run, a reproduction or a scratch script there is exploration.
- **Reference match:** the AgentLens score without its outcome term, against the consensus core of the reference PTA, i.e. the steps that at least two of the (up to five) reference runs take. A step counts only if the runs took semantically equivalent steps (AgentLens' state equivalence, ignoring shell prefixes such as `cd`), and paths end where at least two runs end (where no path does, where any reference run ends). The run is compared with one path through the core: among the paths through the most intent stages, the one it matches best.
- **Blind retries,** which lower coherence: three or more steps in a row with the same tool, file and stage that do the same thing again, in separate calls: the same kind of action on the same target (the same search, file view or script), or the same tool on the same file. Three different commands in a row are not a retry, and neither are the pieces of one chained command.
- **Edit location** ([`edits.py`](edits.py)): how much of the closest **footprint** the run also changed, where a footprint is the set of functions one reference run changed.
  - Each function in the footprint counts 1 if the run edited it, 0.75 if the run edited a function that calls it or is called by it, and 0.5 for the same file.
  - The run takes its best footprint, so containing any known fix gives 100, and extra edits or combining approaches are never penalised.
  - Functions and the call graph come from the repository at the task's base commit (the snapshot in [`references/sources/`](references/sources/), made by `fetch_sources.py`).
  - Only reference runs are used, so no official solution is needed.
  - A run with no detected edit (or a task where no reference run made a detected edit) is scored on the reference match alone.

**Tiers:** each run gets one tier, from its quality score averaged over the draws. A passing run is **Ideal** at 77 and above and **Solid** from 68. Below 68 it is a **Different route** when it changed all the code one reference run changed (its best edit location over the draws is 100) on a task the entry passes in at least 80% of its runs, and **Lucky** otherwise. A failing run is an **Unlucky fail** at 77 and above (it went about the fix soundly and still failed), **Partial-fail** from 68 to 77, and **Off-track** otherwise.

**How the cutoffs are set:** each tier is as wide as the evidence allows: the widest band in which being in the tier is at least twice as likely for runs that have the tier's property as for runs that do not, with a 95% interval above 1 ([`v2/cutoffs.py`](v2/cutoffs.py)). Lucky's property is a patch that fails independent tests of the issue; Ideal's is a process that blind judges rate sound. The scoring page shows the evidence.

**Ranking:** the table is ordered by **clean pass rate**, the share of runs that pass and are not Lucky (a Different route counts as clean), shown with a 95% interval for re-running the same tasks.

**Every task counts equally.** Each task has weight 1 in every percentage, shared by its runs, and a task an entry has no runs on counts as one failed run. A run that uses up its step budget, or does not finish, is a failed run. Every entry on the 100-task table has 5 runs of every task, and a submission must have **exactly 5 runs of every task** (`submit.py run` makes 5 attempts by default, and `check`/`publish` refuse any other count).

[`CHANGELOG.md`](CHANGELOG.md) lists what each version changed. [`v2/README.md`](v2/README.md) describes how version 2.x is built.

## For maintainers

All scripts run from the repository root.

| Step | Command | Needs |
|---|---|---|
| Prepare the v2 runs from the platform's batch bundles, and the current version's run table | `python leaderboard/v2/prepare_runs.py <data>` | SDK |
| Score every v2 run against its references | `python leaderboard/v2/score_v2.py <data> --workers 8` | SDK |
| Check the cutoffs on the blind review's runs (again after the cutoffs) | `python leaderboard/v2/blind_review.py evaluate <data>` | standard library |
| Set the tier cutoffs and measure what the tiers mean | `python leaderboard/v2/cutoffs.py` and `python leaderboard/v2/tier_evidence.py` | standard library |
| Publish the references and build the reference pack (upload it as the release's asset) | `python leaderboard/v2/reference_pack.py publish <data> --archive` | standard library |
| Regenerate the donor lists of the earlier versions (1.x) | `python leaderboard/build_references.py` | standard library |
| Score the earlier versions' baseline runs under a version 1.x (a few minutes with 8 workers) | `python leaderboard/score.py --version v1.3 --workers 8` | SDK |
| Score the submissions on the leaderboard under a new version, from their archives | `python leaderboard/rescore_submissions.py --version v1.3` | SDK |
| Compare a new version with the previous one (length bias, pass/fail AUC, model order, share-matched tier cutoffs) | `python leaderboard/compare_versions.py v1.2 v1.3` | standard library |
| Summarise the reference graphs for the page | `python leaderboard/summarize_references.py` | SDK |
| Snapshot the edited source files at each task's base commit (once; needs network) | `python leaderboard/fetch_sources.py --runs <data>/runs.csv` | standard library |
| Rebuild the leaderboard page (every version, baselines and `submissions/`) | `python leaderboard/build.py` | standard library |
| Run the tests | `python -m unittest discover -s leaderboard/tests` | SDK |

**Code layout.** `submit.py` and `verify_submission.py` hold the commands. Each benchmark is a module in
[`benchmarks/`](benchmarks) (tasks and grading), and each harness is a module in [`harnesses/`](harnesses)
(reading its exports, its own checks, and the OpenHands runner). [`docs/EXTENDING.md`](../docs/EXTENDING.md)
lists the files to add for another harness or benchmark.

**Adding runs: a new version 2.x** (more tasks for a model, or new models). New runs change the references, so they make a new version, and the current one keeps its page:
1. Add an entry to the top of `versions.json` with `"board": "v2"` (e.g. `v2.2`), set `"current"` to it, and list its `changes`. Its files are named by its id (`v2/board.py`: `results/<id>_scores.csv`, `results/<id>_runs.csv`, `references/<id>.json` and so on).
2. Add the platform's batch bundles and their grades to the data folder, and prepare the runs: `python leaderboard/v2/prepare_runs.py <data>`. This writes the new version's run table.
3. Score every run: `python leaderboard/v2/score_v2.py <data> --workers 8`.
4. Check the cutoffs on the blind review's runs, set the cutoffs and measure the tiers: `blind_review.py evaluate <data> --cutoffs <the previous version's cutoffs>`, then `cutoffs.py` and `tier_evidence.py` (with `--validation` pointing to the differential tests and judge ratings), then `blind_review.py evaluate <data>` again.
5. Publish the references and build the pack: `python leaderboard/v2/reference_pack.py publish <data> --archive`. Upload the archive as the new release's asset, and set its URL in `references/<id>.json`.
6. Score the submissions on the table against the new references: `python leaderboard/rescore_submissions.py --version <id>`.
7. Run `build.py` and the tests, and add the version to `CHANGELOG.md`.

A model and harness appear on the table once they have 5 version 2 runs of every task.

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

A version with `"board": "v2"` in `versions.json` is built by [`v2/build_v2.py`](v2/build_v2.py) from the repository's files (the scores, cutoffs, evidence and run table in `results/`): its board and the scoring page. `build.py` builds every page from the templates in [`templates/`](templates), and writes the current version to `website/leaderboard.html` and each earlier version to `website/leaderboard-<id>.html`. Each earlier page shows its frozen table, its scoring method and the changes made since; the Versions panel links them all. New submissions are scored under the current version and record it as `leaderboard_version` in `metadata.json`.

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

Run `build.py` locally only if you want to commit updated pages for previews; the deployed pages are always rebuilt.

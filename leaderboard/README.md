# AgentLens-Bench leaderboard · Version 1.1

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
AgentLens leaderboard, Version 1.1 · 235 runs on 47 tasks · clean pass rate 55.7% · pass rate 61.7% · quality 67.2 · Lucky 9.8% · Unlucky fail 3.1%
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
- `trajectory.json`: OpenHands or ATIF format
- `patch.diff`: the patch, empty if none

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

**What CI does:** it downloads the archive, confirms the SHA-256, checks the runs, re-scores them, requires an exact match with your `scores.csv`, and comments with the result and a rank preview. After a maintainer merges, the leaderboard page updates automatically.

**What CI rejects:**
- a pull request that changes anything outside `leaderboard/submissions/<name>/`
- missing tasks
- any task without exactly 5 runs
- the same trajectory file listed twice
- copies of the reference runs
- scores that do not reproduce

**Pass/fail is self-reported.** Link your harness logs with `--logs-url`.

**Running CI's checks yourself** before opening the pull request:

```bash
python leaderboard/verify_submission.py verify leaderboard/submissions/my-agent --archive my-agent-trajectories.tar.gz
```

## How scores are computed

Each task's reference is a Prefix Tree Acceptor (PTA) merged from up to five passing runs of that task.
- **Which runs:** a baseline model is scored only against runs from other models (the first five of each draw's shuffled order that are not its own), so no model is compared against its own runs. The exception is the fallback rule: when fewer than 2 runs from other models pass a task, the run is scored against the other passing runs of that task, its own model's included (7 runs, on astropy-13236 and seaborn-3069; flagged in each model's details). A submitted run is scored against each baseline model's reference set with at least 2 runs, in turn, and the scores are averaged (`protocol.submission_references`); its sets are averaged within each draw, so every task still counts once. Submitters send only their own runs; they are never added to a reference.
- **Scoring time:** a full submission is scored against up to 8 references per task and draw, about 20 CPU-minutes for 235 runs (about 2 minutes on 10 cores, 5 on a 4-core machine; `score_submission.py` uses every core). CI re-scores in the same time.
- **Draws:** every run is scored under five fixed draws (seeds 42, 1, 2, 3, 4), and the leaderboard averages them.
- **Where the rules are:** the donor lists for every draw, task and model are in [`references/v1.json`](references/v1.json); `protocol.py` defines the rules.

**Version 1.1** ([`scoring.py`](scoring.py)): quality = 0.75 × reference match + 0.25 × edit location. Neither part includes the outcome.
- **Reference match:** the AgentLens score without its outcome term, against the consensus core of the reference PTA, i.e. the steps that at least two of the (up to five) reference runs take. A step counts only if the runs took semantically equivalent steps (AgentLens' state equivalence, ignoring shell prefixes such as `cd`), and paths end where at least two runs end (where no path does, where any reference run ends). The run is compared with one path through the core: among the paths through the most intent stages, the one it matches best.
- **Edit location** ([`edits.py`](edits.py)): how much of the closest **footprint** the run also changed, where a footprint is the set of functions one reference run changed.
  - Each function in the footprint counts 1 if the run edited it, 0.75 if the run edited a function that calls it or is called by it, and 0.5 for the same file.
  - The run takes its best footprint, so containing any known fix gives 100, and extra edits or combining approaches are never penalised.
  - Functions and the call graph come from the repository at the task's base commit (the snapshot in [`references/sources/`](references/sources/), made by `fetch_sources.py`).
  - Only reference runs are used, so no official solution is needed.
  - A run with no detected edit (or a task where no reference run made a detected edit) is scored on the reference match alone.

Tiers: a passing run is **Ideal** at 78 and above, **Lucky** below 58, and **Solid** otherwise. A failing run is an **Unlucky fail** at 78 and above (it went about the fix well and still failed), **Partial-fail** from 57 to 78, and **Off-track** otherwise. Each tier is counted per draw and averaged.

**Ranking:** the table is ordered by **clean pass rate**, the share of runs that pass and are not Lucky (per draw, averaged), shown with a 95% interval for re-running the same tasks.

**Every task counts equally.** Each task has weight 1 in every percentage, shared by its runs, and a task a model has no runs on counts as one failed run. The baseline models have 1 to 6 runs per task (GPT-4o and GPT-4.1 each have no runs on one task); a submission must have **exactly 5 runs of every task** (`submit.py run` makes 5 attempts by default, and `check`/`publish` refuse any other count).

[`CHANGELOG.md`](CHANGELOG.md) describes version 1, which pools all runs and is ordered by quality.

## For maintainers

All scripts run from the repository root.

| Step | Command | Needs |
|---|---|---|
| Regenerate donor lists | `python leaderboard/build_references.py` | standard library |
| Score the baseline runs under a version (about a minute with 8 workers) | `python leaderboard/score.py [--version v1.1] --workers 8` | SDK |
| Summarise the reference graphs for the page | `python leaderboard/summarize_references.py` | SDK |
| Snapshot the edited source files at each task's base commit (once; needs network) | `python leaderboard/fetch_sources.py` | standard library |
| Rebuild the leaderboard page (every version, baselines and `submissions/`) | `python leaderboard/build.py` | standard library |
| Run the tests | `python -m unittest discover -s leaderboard/tests` | SDK |

**Releasing a new version:**
1. Add its scoring rule to `scoring.py`.
2. Add an entry to the top of `versions.json`, and set `"current"` to it. The entry holds:
   - `id`, `label`, references, the scores file and tier thresholds
   - `default_sort` (`clean_pass` or `quality`), `unlucky_fail` (show the Unlucky fail tier and column) and `lede` (the page's subtitle)
   - `method`: the scoring sentence shown on its page
   - `changes`: what it changes, shown on earlier versions' pages
3. Score the baselines with `score.py --version <id>`.
4. Add its entry to `CHANGELOG.md`.
5. Run `build.py`.

`build.py` writes the current version to `website/leaderboard.html` and each earlier version to `website/leaderboard-<id>.html`. Each earlier page shows its frozen table, its scoring method and the changes made since; the Versions panel links them all. New submissions are scored under the current version and record it as `leaderboard_version` in `metadata.json`.

**Workflows**

| Workflow | When it runs | What it does |
|---|---|---|
| `leaderboard-verify.yml` | on pull requests that touch `leaderboard/submissions/` | verifies each submission with the base branch's scripts and uploads a report |
| `leaderboard-comment.yml` | after each verification run | posts the report on the pull request, without running code from the pull request |
| `pages.yml` | on pushes to `main` that touch `website/` or `leaderboard/` | runs `build.py` before deploying, so merged submissions appear without a manual rebuild |
| `leaderboard-tests.yml` | on changes to the leaderboard scripts or the SDK | runs the tests and a test build of the page |

**Reviewing a submission**
- Read the CI comment.
- Spot-check pass/fail against the linked harness logs.
- Merge.

Run `build.py` locally only if you want to commit an updated `website/leaderboard.html` for previews; the deployed page is always rebuilt.

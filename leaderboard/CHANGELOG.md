# AgentLens leaderboard changelog

The [leaderboard](https://agentlens-framework.github.io/agentlens/leaderboard.html) shows the current version. Each earlier version keeps its own page, linked from the leaderboard's Versions panel, which also lists the changes made since. Versions are listed in [`versions.json`](versions.json), and [`scoring.py`](scoring.py) defines how each one scores a run.

## Version 2.1 (current)

- **Four more entries.** Claude Opus 4.5, Claude Opus 4.6, GPT-4.1 and GPT-5.3-Codex on OpenHands join the table, each with 5 runs of every task in the same OpenHands setup as the other entries: the pinned harness, its prompt and a 100-step budget.
- **References from the table's setup** ([`v2/references.py`](v2/references.py), [`references/v2.1.json`](references/v2.1.json)). Reference runs come from the 8 models in the current setup, in both harnesses: 2,558 runs, with older and newer models taking turns on every task. A model is never scored against its own runs, under any name. The reference pack is a release asset, as before.
- **Tier cutoffs from the evidence on these references** ([`v2/cutoffs.py`](v2/cutoffs.py)): Lucky below 68, Ideal from 77 (the widest band that meets the rule on both blind reviews), Partial-fail from 68. The scoring page shows the evidence.
- **A run that uses up its step budget, or does not finish, is a failed run.**
- **The harness comparison shows each harness's runs on the table.**
- **Each version 2.x has its own files** (`results/<id>_*`, `references/<id>.json`) and reference pack ([`v2/board.py`](v2/board.py)); Version 2 keeps its page. Submissions go to the current version.
- **What stays the same.** The 100 tasks, the scoring rule, one tier per run with Different route, and the ranking by clean pass rate.

## Version 2

- **100 tasks and two harnesses.** 100 tasks from SWE-bench Verified, with five models run 5 times on every task in both OpenHands and GitHub Copilot CLI. Each entry is a model in a harness, the table has a filter by harness, and a section compares the harnesses on equal terms (each model that ran in both, on the tasks it ran in both).
- **References from every model and both harnesses** ([`v2/references.py`](v2/references.py)). A model is never scored against its own runs, in either harness. The five runs of a reference take one run per model before any model gives a second, older and newer models in turn, and the two harnesses in turn where both have passing runs from at least two models. A task no model passes has no reference: its runs are not scored, and count as a pass or a fail.
- **A blind retry is the same kind of action on the same target again,** in a separate call: the same search, file view or script, or the same tool on the same file ([#12](https://github.com/agentlens-framework/agentlens/pull/12) drafted counting only the same call again, as version 1.4 in `scoring.py`). Three different commands in a row are not a retry, and neither are the pieces of one chained command.
- **One tier per run,** from its quality score averaged over the five draws. **Different route** is a new tier: a pass below the Lucky cutoff that changed all the code one reference run changed, on a task the entry passes in at least 80% of its runs. It counts as a clean pass.
- **Each tier is as wide as the evidence allows** ([`v2/cutoffs.py`](v2/cutoffs.py)): the widest band in which being in the tier is at least twice as likely for runs that have the tier's property as for runs that do not. Lucky is below 65 (patches that fail differential tests of the issue, 848 patches), Ideal from 76 (processes that both judges of a blind review rate sound, on version 1 runs and on 301 version 2 runs), and Partial-fail from 65. The scoring page shows the evidence.
- **Edit location** finds functions on all 100 tasks (the source snapshot covers every file the runs edit).
- **Submissions** run all 100 tasks, 5 times each, in any harness; the harness is part of the entry. They are scored against the reference set of each model on the table, under the five draws, and the version 2 reference runs come in a reference pack ([`v2/reference_pack.py`](v2/reference_pack.py)). Submissions to version 1.x stay on their versions' pages.
- **What stays the same.** Runs are compared as in version 1.3: one step per terminal command, shell edits as edits, no verification before the first change, the consensus core of the reference, and edit location. The version 1.x pages are unchanged.

## Version 1.3

- **Edits made with shell commands are edits.** A terminal command that writes a repository source file (`sed -i`, `cat > file`, a redirect, a Python one-liner that writes the file) is an edit step of that file, for the scored run and the reference runs alike, so it matches an edit made with the editor. A simple `sed -i 's/old/new/'` keeps its old and new text, so the edit is located in its function like an editor edit. Files are found as edit location finds them (`edits.shell_writes`).
- **Verification means checking a change** (`scoring.restage`). Before a run's first change to the repository's source code, nothing counts as verification: a test run, a reproduction or a scratch script is exploration. A run whose code changes cannot be detected keeps its stages.
- **What stays the same.** Within a task the score does not depend on run length (rank correlation −0.02). Passing and failing runs separate slightly better (within-task AUC 0.81, against 0.79). The baseline models keep their order, and the tier cutoffs stay at Ideal 79, Lucky below 61 and Partial-fail 58. `compare_versions.py v1.2 v1.3` reproduces these numbers.
- **Submissions on the leaderboard are scored under version 1.3** from their published archives (`rescore_submissions.py`). New submissions record `leaderboard_version` 1.3.

## Version 1.2

- **Terminal steps compared action by action** ([`commands.py`](commands.py), `scoring.terminal_actions`). A terminal call that runs several commands, joined with `&&`, `;` or line breaks, counts as one step per command, for the scored run and the reference runs alike. How an agent groups its commands into tool calls does not change which steps match.
  - Each command keeps its part of the output where the agent printed a header between them; otherwise the output goes with the last command.
  - Changing directory, environment setup (`source`, `export`, `conda activate`, variable assignments) and printed headers are not steps.
  - A whole loop, `if` block, pipeline or heredoc is one step.
- **Commands compared by what they run.** An interpreter given by path or variable (`/opt/miniconda3/envs/testbed/bin/python`, `"$CONDA_PREFIX/bin/python"`) counts as `python`, and environment variables and wrappers such as `timeout` in front are ignored. A command that only shows one repository file (`cat`, `sed -n`, `head`, `tail`) is a file read, like the editor's view of it. The shell's working directory is followed, so a relative path names the right file.
- **Tier cutoffs** keep the baseline models' tier shares of version 1.1: Ideal at 79 and above, Lucky below 61, and Partial-fail from 58.
- **What stays the same.** Within a task the score does not depend on run length (rank correlation −0.06). Passing and failing runs separate as well as before (within-task AUC 0.79). The baseline models keep their order. Edit location is unchanged.
- **Submissions on the leaderboard are scored under version 1.2** from their published archives, after the same checks CI runs, with the pass/fail CI verified when they were merged ([`rescore_submissions.py`](rescore_submissions.py)). [`compare_versions.py`](compare_versions.py) reproduces the numbers above. New submissions record `leaderboard_version` 1.2.

## Version 1.1.3

Submission tools only; leaderboard scores, rankings and the scoring rule are those of version 1.1, and submissions record `leaderboard_version` 1.1.

- **Import runs you already have.** `submit.py import` reads exports from an evaluation platform (one zip per run; GitHub Copilot CLI or OpenHands), lists what is missing, and writes the runs layout. `submit.py start` asks whether you have logs or need to run your agent, and walks you through to the pull request.
- **CI evaluates every patch itself.** The archive carries each run's patch, and CI runs the official SWE-bench Verified harness on all of them (one job per task). Each run's pass/fail must match CI's result.
- **More integrity checks** ([`integrity.py`](integrity.py)): a patch must change only files the trajectory edits; the trajectories, OpenHands histories included, must name the declared model; an OpenHands run's step budget may not exceed the references' 100; no two runs, and no run and a reference run, may take the same steps; imported runs carry the platform's run id and start time, each platform run counts once, and attempts follow the order the runs started.
- **One approval, then automatic.** Once CI has verified a pull request's current commit and a maintainer has approved it, it merges by itself (`merge_gate.py`, `leaderboard-merge.yml`) and the page is rebuilt. A pull request may only add one new submission folder; deleting or changing an existing one is rejected.

## Version 1.1.2

Submission tools only; leaderboard scores, rankings and the scoring rule are those of version 1.1, and submissions record `leaderboard_version` 1.1.

- The OpenHands reader reads runs from the current OpenHands SWE-bench harness, which checks the repository out at `/workspace/<repo>/` and activates conda before running Python. File paths are made repository-relative, commands use `/testbed`, and the conda setup is left out, so a run's edits and steps are compared with the reference runs on the same terms.
- `submit.py run`, called again, retries the OpenHands runs of an attempt that did not finish (for example on rate limits).
- `submit.py evaluate` evaluates an attempt again when runs were added to it after its first evaluation.

## Version 1.1.1

Submission tools only; leaderboard scores, rankings and the scoring rule are those of version 1.1, and submissions record `leaderboard_version` 1.1.

- CI selects the submission folders of a pull request before it installs the SDK.
- `submit.py run --tasks` runs, evaluates and scores a few tasks only (for example `--tasks 2 --attempts 1`), to check a setup cheaply before the full run.
- `submit.py publish --repo` and `open-pr --repo` open the pull request on another repository, such as your own fork, to try the whole flow.

## Version 1.1

- **Length-robust reference match.** Runs are matched against the steps that at least two of a task's reference runs take. Steps are compared by what they do, ignoring shell prefixes such as `cd`, and paths end where at least two runs end where possible. A run is measured against what known-good runs share, not against one run's detours, and within a task the score does not depend on run length (rank correlation −0.01).
- **Edit location** ([`edits.py`](edits.py)). A quarter of the score asks whether the run contains a known fix: how much of the closest reference run's set of changed functions it also changed.
  - A function next to one of those in the call chain earns partial credit, as does one in the same file.
  - A run that contains any known fix gets full marks on this part, whatever else it changed, so combining approaches is never penalised.
  - Functions come from the repository at the task's base commit.
- **Outcome reported separately.** The score does not include the outcome; it is the pass rate.
- **Ranked by clean pass rate.** The table is ranked by the share of runs that pass and are not Lucky: a model ranks high by solving tasks, and by solving them soundly. Quality, the average over passing runs, is shown alongside.
- **Unlucky fails.** Failing runs that score in the Ideal band (78 and above) form their own tier: runs that went about the fix well and still failed, typically with a subtly wrong change in the right place. Each model's details list the tasks where this happens.
- **Submissions scored like the baseline models.** Each baseline model is compared with reference runs from the other models. A submitted run is compared with each baseline model's reference set in turn (7 or 8 per task) and the scores are averaged. Submitters send only their own runs, and they are never added to a reference. On two tasks that only one other model solved (astropy-13236, seaborn-3069), 7 baseline runs (4 of Opus 4.5, 3 of Sonnet 4.5) use a fallback reference that includes runs of their own model.
- **Every task counts equally.** Each task has the same weight in every percentage, shared by its runs, and a task a model has no runs on counts as failed (GPT-4o and GPT-4.1 each have one). Submissions have exactly 5 runs of every task. The clean pass rate shows a 95% interval for re-running the same tasks.
- **Tiers.** Set so that each tier's overall share across the reference models is as close as possible to version 1.

  | Tier | Version 1.1 cutoff | Version 1 cutoff |
  |---|---|---|
  | Ideal | 78 and above | 70 and above |
  | Lucky | below 58 | below 47 |
  | Unlucky fail | 78 and above | – |
  | Partial-fail | 57 to below 78 | 40 and above |

- **On the reference models,** compared with version 1's score without its outcome term:

  | Measure | Version 1.1 | Version 1 |
  |---|---|---|
  | Separation of passing from failing runs of the same task (AUC) | 0.78 | 0.74 |
  | Variation across reference draws (points) | 4.7 | 5.3 |
  | Gap between newer and older models (points) | 0.8 | 3.1 |

- Tasks, reference runs and draws are the same as in version 1.

## Version 1

- 47 tasks from **SWE-bench Verified**, scored with the AgentLens quality score: 0.25 coverage + 0.25 coherence + 0.18 stage completeness + 0.12 workflow similarity + 0.10 F1 + 0.10 outcome. Runs are matched against PTAs merged from up to five reference runs.
- Tiers: Ideal at 70 and above, Lucky below 47, Partial-fail at 40 and above.

# AgentLens-Bench version 2

Version 2 scores coding agents on 100 SWE-bench Verified tasks: the 47 tasks of version 1 and 53 more. Every model ran
each task 5 times in two harnesses, OpenHands and GitHub Copilot CLI. The reference runs come from all models and both
harnesses.

## Runs

| Runs | Models | Harness | Tasks |
|---|---|---|---|
| Version 1 (AgentLens-Bench) | Opus 4.5, Opus 4.6, Sonnet 4.5, GPT-5.2-Codex, GPT-5.3-Codex, GPT-4.1, GPT-4o, Gemini 2.5 Pro | OpenHands | 47 |
| Version 2 | Opus 5.5, Sonnet 5.5, GPT-6.2 Sol, GPT-6.3 Astra, GPT-5.3-Codex | OpenHands, Copilot CLI | 100 (GPT-5.3-Codex on OpenHands: the 53 new tasks; its version 1 runs cover the other 47) |

A model with version 1 runs is an *older* model; the others are *newer*. Pass/fail is the official SWE-bench grade.

## Pipeline

| Step | Script | Writes |
|---|---|---|
| Split the platform's batch bundles into one folder per run, check each run and keep its trace | `prepare_runs.py <data>` | `<data>/runs/…`, `<data>/runs.csv` |
| Load version 1 and version 2 runs as one pool | `pool.py` | |
| Choose each reference's donors | `references.py` | |
| Score every run under five draws | `score_v2.py <data>` | `results/v2_scores.csv` and its donor table |
| Tier cutoffs, fairness, validity, standings | `evaluate_v2.py <data>` | |
| Tier cutoffs from the evidence, and how firmly it fixes them | `cutoffs.py` | `results/v2_cutoffs.json` |
| What each tier means on the evidence | `tier_evidence.py` | `results/v2_tier_evidence.json` |
| The pages: `build.py` builds them (`build_v2.build_pages`); a private preview | `build_v2.py --out <dir>` | `website/`; `<dir>` |

The run logs stay outside the repository; only scores and donor tables are kept.

## References

A run is scored against up to 5 passing runs of the same task (`references.py`):

- **Never its own model**, in either harness.
- **Older and newer models alternate** where a task has both, starting with a randomly chosen era in each draw.
- **Both harnesses alternate** within an era when each harness has passing runs of at least two of the era's models.
  Otherwise the era is drawn as one group, so one model cannot take a harness's turn in every reference.
- **One run per model** before any model gives a second.
- **One shared order** per task and draw, so different models are scored against overlapping references.
- **Five draws**, averaged.
- **A fallback** with fewer than 2 passing runs of other models: the reference also uses the scored model's own runs,
  and the run is flagged.

## Scoring

Version 2 compares a run with its reference as version 1.3 does, with one more rule. A blind retry, which lowers
coherence, is the same kind of action on the same target again in a separate call: the same search, file view or
script, or the same tool on the same file. Three different commands in a row are not a retry, and neither are the
pieces of one chained command (`intent._same_action`).

## Tiers

Each run gets one tier, from whether it passed and from its quality score averaged over the five draws (for Different
route, its best edit location over the draws). One scale serves passes and fails: two cutoffs, Lucky (65) and Ideal
(76), with Partial-fail from the Lucky cutoff.

`cutoffs.py` makes each tier as wide as the evidence allows: the widest band whose membership is at least twice as
likely for runs with the tier's property as for runs without it (likelihood ratio of the band at least 2, 95% interval
over task resamples above 1). Lucky's property is an unsupported pass (the patch fails an issue test of either
differential test set; 848 version 1 patches): below 65. Ideal's is a sound process (both blind judges rate it at least
4 of 5), on the version 1 review (141 runs: 73) and the version 2 review (301 runs, `blind_review.py`: 76); Ideal must
meet the rule on both, so it starts at 76. Each cutoff is also fitted without each model. Only the Lucky cutoff affects
the ranking.

| Tier | Tests | Quality score |
|---|---|---|
| Ideal | pass | at or above the Ideal cutoff |
| Solid | pass | between the cutoffs |
| Different route | pass | below the Lucky cutoff, changed all the code one known-good run changed (edit location 100), on a task the agent passes in at least 80% of its runs |
| Lucky | pass | below the Lucky cutoff, otherwise |
| Unlucky fail | fail | at or above the Ideal cutoff |
| Partial-fail | fail | from the Partial-fail cutoff |
| Off-track | fail | below the Partial-fail cutoff |

A clean pass is a pass that is not Lucky, so a Different route counts as clean (`build.build_entry` with
`different_route=True`; `build.ROUTE_LOCATION_MIN`, `build.ROUTE_STEADY_MIN`).

`tier_evidence.py` measures what the tiers mean on the version 1 runs, which have evidence that does not depend on the
score: a blind process review (two judges, 141 runs) and differential tests written by two model families (848
patches). It reports the blind-review cutoff with its interval, each tier's judge rating and wrong-patch rate, each
tier's difference from Solid, and how well the score predicts each label. `build_v2.py` states these results on the
page and stops if the evidence no longer supports a statement it makes.

## Pages

`build.py` builds version 2's pages with `build_v2.build_pages`, from the repository's files alone (the scores, cutoffs,
evidence and run table in `results/`, and `references/v2.json`):

- **The board** (`website/leaderboard.html`): each model and harness with version 2 runs on all 100 tasks, and the
  version 2 submissions. Version 1 runs come from the version 1 setup and are not mixed into a version 2 entry, so
  GPT-5.3-Codex on OpenHands (53 tasks) appears only in the harness comparison.
- **47 version 1 tasks** (`website/leaderboard-v2-47.html`): every model, the older ones with their version 1 runs,
  marked as such.
- **The scoring page** (`website/scoring.html`, `explainer.py`).

The board has a filter by harness, and the harness section compares the harnesses on equal terms: each model that ran
in both, on the tasks it ran in both, with version 2 runs only, with 95% intervals over tasks.

## Submissions

`submit.py`, `score_submission.py`, `verify_submission.py` and `rescore_submissions.py` take `--leaderboard v2` (or read
it from a submission's `metadata.json`). `board.py` says what that means: the 100 tasks, `references/v2.json`, the v2
scoring rule, the cutoffs and the table rules (one tier per run, Different route).

| Step | Script |
|---|---|
| Publish the references and build the reference pack (maintainers) | `reference_pack.py publish <data> --archive` |
| Get the reference pack (submitters, CI) | `reference_pack.py fetch` |
| Check the pack | `reference_pack.py check` |

A submitted run is scored against each board model's reference set (drawn without that model's runs), as the entries on
the board are, under the five draws; its rows are labelled `<seed>/<model>`. On a task that no model passes there is no
reference: the run is not scored, and counts as a pass or a fail. The harness is part of the entry (`metadata.json`:
`harness`), and `build_v2.py` lists version 2 submissions on the 100-task table. The pack (the version 2 reference runs'
traces) is checked by SHA-256 against `references/v2.json`, and CI rejects runs that copy a reference run.


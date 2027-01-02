# AgentLens-Bench version 2

Version 2 scores coding agents on 100 SWE-bench Verified tasks. Every model ran each task 5 times, in OpenHands and,
for the newer models, GitHub Copilot CLI too. Each version 2.x (Version 2, 2.1, ...) is one leaderboard with its own
files; the newest is current, and the earlier ones keep their pages.

## Runs

| Runs | Models | Harness |
|---|---|---|
| Older models, current setup | Opus 4.5, Opus 4.6, GPT-4.1, GPT-5.3-Codex | OpenHands |
| Newer models | Opus 5.5, Sonnet 5.5, GPT-6.2 Sol, GPT-6.3 Astra, GPT-5.3-Codex | OpenHands, Copilot CLI |
| Older models, AgentLens-Bench | Opus 4.5, Opus 4.6, Sonnet 4.5, GPT-5.2-Codex, GPT-5.3-Codex, GPT-4.1, GPT-4o, Gemini 2.5 Pro | OpenHands (the version 1 setup) |

A model with runs in AgentLens-Bench is an *older* model; the others are *newer*. A model keeps one name across its
runs (`pool.SAME_MODEL`). Pass/fail is the official SWE-bench grade. Every OpenHands run of the current setup uses the
same pinned harness, prompt, agent configuration and step budget (100). A run that used up its step budget saved no
trajectory, and a run graded "no result" never finished; each is a failed run without a score. The AgentLens-Bench runs come from the version 1 setup: they are
scored, and the tier evidence is measured on them, but they are not references.

## Pipeline

| Step | Script | Writes |
|---|---|---|
| Split the platform's batch bundles into one folder per run, check each run and keep its trace | `prepare_runs.py <data>` | `<data>/runs/…`, `<data>/runs.csv` |
| Load every run as one pool | `pool.py` | |
| Choose each reference's donors | `references.py` | |
| Score every run under five draws | `score_v2.py <data>` | `results/<id>_scores.csv` and its donor table |
| Tier cutoffs, fairness, validity, standings | `evaluate_v2.py <data>` | |
| Check the cutoffs on the blind review of newer models' runs | `blind_review.py evaluate <data>` | `results/<id>_blind_review.json` |
| Tier cutoffs from the evidence, and how firmly it fixes them | `cutoffs.py` | `results/<id>_cutoffs.json` |
| What each tier means on the evidence | `tier_evidence.py` | `results/<id>_tier_evidence.json` |
| The pages: `build.py` builds them (`build_v2.build_pages`); a private preview | `build_v2.py --out <dir>` | `website/`; `<dir>` |

The run logs stay outside the repository; only scores and donor tables are kept. `<id>` is the version (`board.files`); the scripts write the current version's files.

## References

A run is scored against up to 5 passing runs of the same task (`references.py`). From version 2.1 on, these come from
the current setup only: the models on the table, in OpenHands and Copilot CLI (`score_v2.py --donors current`).

- **Never its own model**, in either harness.
- **Older and newer models alternate** where a task has both, starting with a randomly chosen era in each draw.
- **Both harnesses alternate** within an era when each harness has passing runs of at least two of the era's models.
  Otherwise the era is drawn as one group, so one model cannot take a harness's turn in every reference.
- **One run per model** before any model gives a second.
- **One shared order** per task and draw, so different models are scored against overlapping references.
- **Five draws**, averaged.
- **A fallback** with fewer than 2 passing runs of other models: the reference also uses the scored model's own runs,
  and the run is flagged.

`reference_pack.py publish` prints each model's share of the donor slots, and a test checks the published references
against these rules on the real runs.

## Scoring

A run is compared with its reference as the [leaderboard README](../README.md#how-scores-are-computed) describes. A
blind retry, which lowers coherence, is the same kind of action on the same target again in a separate call: the same
search, file view or script, or the same tool on the same file. Three different commands in a row are not a retry, and neither are the
pieces of one chained command (`intent._same_action`).

## Tiers

Each run gets one tier, from whether it passed and from its quality score averaged over the five draws (for Different
route, its best edit location over the draws). One scale serves passes and fails: two cutoffs, Lucky (68) and Ideal
(77), with Partial-fail from the Lucky cutoff.

`cutoffs.py` makes each tier as wide as the evidence allows: the widest band whose membership is at least twice as
likely for runs with the tier's property as for runs without it (likelihood ratio of the band at least 2, 95% interval
over task resamples above 1). Lucky's property is an unsupported pass (the patch fails an issue test of either
differential test set; 764 scored patches of older models): below 68. Ideal's is a sound process (both blind
judges rate it at least 4 of 5), on the review of older models' runs (117 scored runs: 71) and of newer models' runs
(301 runs, `blind_review.py`: 76). Ideal is the widest band that meets the rule on both (`cutoffs.ideal_on_both`):
from 77. Each cutoff is also fitted without each model. Only the Lucky cutoff affects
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

`tier_evidence.py` measures what the tiers mean on the older models' runs, which have evidence that does not depend on the
score: a blind process review (two judges, 117 scored runs) and differential tests written by two
state-of-the-art models (764 scored patches). It reports the blind-review cutoff with its interval, each tier's judge rating and wrong-patch rate, each
tier's difference from Solid, and how well the score predicts each label. `build_v2.py` states these results on the
page and stops if the evidence no longer supports a statement it makes.

## Pages

`build.py` builds each version 2.x's pages with `build_v2.build_pages`, from the repository's files alone (the version's
scores, cutoffs, evidence and run table in `results/`, and `references/<id>.json`):

- **The board** (`website/leaderboard.html` for the current version, `leaderboard-<id>.html` for earlier ones): each
  model and harness with 5 version 2 runs of every task, and the version's submissions.
- **The scoring page** (`website/scoring.html`, `explainer.py`), for the current version.

The board has a filter by harness. The harness section gives each harness's runs and models on the table, and compares
the harnesses on equal terms: only the models that ran in both, each on the tasks it ran in both, with version 2 runs
only, every model counting equally, with 95% intervals over tasks.

## Submissions

`submit.py`, `score_submission.py`, `verify_submission.py` and `rescore_submissions.py` take `--leaderboard <id>` (or
read it from a submission's `metadata.json`); submissions go to the current version. `board.py` says what a version
means: the 100 tasks, `references/<id>.json`, the v2 scoring rule, the cutoffs and the table rules (one tier per run,
Different route).

| Step | Script |
|---|---|
| Publish the references and build the reference pack (maintainers) | `reference_pack.py publish <data> --archive` |
| Get the reference pack (submitters, CI) | `reference_pack.py fetch` |
| Check the pack | `reference_pack.py check` |

A submitted run is scored against each board model's reference set (drawn without that model's runs), as the entries on
the board are, under the five draws; its rows are labelled `<seed>/<model>`. On a task that no model passes there is no
reference: the run is not scored, and counts as a pass or a fail. The harness is part of the entry (`metadata.json`:
`harness`), and `build_v2.py` lists the version's submissions on its table. The pack (the reference runs' traces)
is checked by SHA-256 against `references/<id>.json`, and CI rejects runs that copy a reference run.


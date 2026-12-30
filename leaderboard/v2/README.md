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

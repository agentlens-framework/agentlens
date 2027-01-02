# AgentLens

AgentLens evaluates *how* a coding agent solved a task, not only whether its patch passed the tests. It:

- Labels every agent action with an intent stage (Exploration, Implementation, Verification, Orchestration) using the trajectory's history, not just the tool name
- Merges several passing trajectories for the same task into a Prefix Tree Acceptor (PTA), a reference graph of known-good solution strategies
- Scores a new trajectory against that reference and reports a quality score and tier, the step where it diverged, and wasted steps in five categories

Scoring is deterministic and needs no LLM calls.

[[Leaderboard]](https://agentlens-framework.github.io/agentlens/leaderboard.html) [[How scores are computed]](https://agentlens-framework.github.io/agentlens/scoring.html) [[Paper]](https://arxiv.org/abs/2605.12925) [[Project Page]](https://agentlens-framework.github.io/agentlens/)

[![Latest release](https://img.shields.io/github/v/release/agentlens-framework/agentlens?label=latest%20release)](https://github.com/agentlens-framework/agentlens/releases/latest)

## Leaderboard

The [AgentLens leaderboard](https://agentlens-framework.github.io/agentlens/leaderboard.html) ranks coding agents on 100 tasks from SWE-bench Verified. Each entry is a model in a harness (OpenHands, GitHub Copilot CLI or your own), with 5 runs of every task, ranked by **clean pass rate**: how often the agent solves a task through a sound process. The table also shows each entry's pass rate, process quality, tier mix (Ideal, Solid, Different route, Lucky) and Unlucky fails, and the page compares the two harnesses. The [scoring page](https://agentlens-framework.github.io/agentlens/scoring.html) shows how a run is scored, step by step.

**Submit your agent:**

```bash
git clone https://github.com/agentlens-framework/agentlens.git
cd agentlens
pip install ./sdk
python leaderboard/v2/reference_pack.py fetch    # the reference runs
python leaderboard/submit.py start               # runs or imports your runs, scores them and opens the pull request
```

Your agent runs each task 5 times. CI checks the submission and evaluates every patch with the SWE-bench harness, and once a maintainer approves, the submission appears on the leaderboard. The [submission guide](leaderboard/README.md#submit-your-agent) covers each step, the options and what CI checks.

## Installation

Requires Python 3.9 or later.

```bash
git clone https://github.com/agentlens-framework/agentlens.git
cd agentlens/sdk
pip install -e .
```

Then:

- **Score trajectories with the SDK:** see the [SDK quick start](sdk/README.md#quick-start).
- **Submit an agent to the leaderboard:** see the [submission guide](leaderboard/README.md#submit-your-agent).
- **Load the paper's dataset or reproduce its experiments:** see [the paper section](#paper).

## AgentLens Webapp

AgentLens is also available as a web app for interactive analysis, profiling, and comparison of agent trajectories. See the [AgentLens User Guide](webapp/AGENTLENS_USER_GUIDE.md) for instructions on how to use it.

## Releases

Each version is a [GitHub release](https://github.com/agentlens-framework/agentlens/releases). The live leaderboard always shows the latest version, and earlier versions keep their own pages, linked from the leaderboard's Versions panel.

| Version | Contents |
|---|---|
| [v2.1](https://github.com/agentlens-framework/agentlens/releases/tag/v2.1) (latest) | Leaderboard version 2.1: Claude Opus 4.5, Claude Opus 4.6, GPT-4.1 and GPT-5.3-Codex on OpenHands join the table, references from the models in the table's setup, and tier cutoffs from the evidence on them |
| [v2](https://github.com/agentlens-framework/agentlens/releases/tag/v2) | Leaderboard version 2: 100 tasks, OpenHands and GitHub Copilot CLI runs, references from every model and both harnesses, one tier per run with the new Different route tier and cutoffs set from evidence, and submissions in any harness |
| [v1.3](https://github.com/agentlens-framework/agentlens/releases/tag/v1.3) | Leaderboard version 1.3: edits made with shell commands compared as edits, and verification counted only after a run's first code change; submissions on the leaderboard scored under it |
| [v1.2](https://github.com/agentlens-framework/agentlens/releases/tag/v1.2) | Leaderboard version 1.2: terminal steps compared action by action, however an agent groups its commands, and commands compared by what they run; submissions on the leaderboard scored under it |
| [v1.1.3](https://github.com/agentlens-framework/agentlens/releases/tag/v1.1.3) | Submission tools: importing runs you already have (Copilot CLI and OpenHands exports), CI evaluating every patch itself with stricter integrity checks, and submissions merging by themselves once a maintainer approves; scores are those of v1.1 |
| [v1.1.2](https://github.com/agentlens-framework/agentlens/releases/tag/v1.1.2) | Submission tools: runs from the current OpenHands harness, retrying runs that did not finish, and evaluating runs added later; scores are those of v1.1 |
| [v1.1.1](https://github.com/agentlens-framework/agentlens/releases/tag/v1.1.1) | Submission tools: a quick smoke test on a few tasks, testing the flow on your own fork, and CI checks; scores are those of v1.1 |
| [v1.1](https://github.com/agentlens-framework/agentlens/releases/tag/v1.1) | Leaderboard version 1.1: length-robust reference match with edit location, ranked by clean pass rate, automated submissions, and a step-by-step guide to the scoring |
| [v1.0](https://github.com/agentlens-framework/agentlens/releases/tag/v1.0) | The NeurIPS 2026 release: AgentLens SDK, AgentLens-Bench and leaderboard version 1 |

[`leaderboard/CHANGELOG.md`](leaderboard/CHANGELOG.md) lists what each leaderboard version changed.

## Paper

**[AgentLens: Revealing The Lucky Pass Problem in SWE-Agent Evaluation](https://arxiv.org/abs/2605.12925)** (NeurIPS 2026)

Priyam Sahoo, Gaurav Mittal, Xiaomin Li, Shengjie Ma, Benjamin Steenhoek, Pingping Lin, Yu Hu

[[Paper]](https://arxiv.org/abs/2605.12925) [[Project Page]](https://agentlens-framework.github.io/agentlens/) [[NeurIPS 2026 Poster]](https://neurips.cc/virtual/2026/loc/sydney/poster/138951)

The paper's results come from the AgentLens-Bench dataset below. The [v1.0 release](https://github.com/agentlens-framework/agentlens/releases/tag/v1.0) is the code as published with the paper, and [`experiments/README.md`](experiments/README.md) reproduces its experiments.

### AgentLens-Bench dataset

A dataset of **1,815 fully-annotated coding agent trajectories** across 47 SWE-bench Verified tasks and 8 frontier models, with quality assessments, waste detection, and ground-truth PTA graphs.

| Metric | Value |
|--------|-------|
| Tasks | 47 |
| Trajectories | 1,815 (1,136 pass / 679 fail) |
| Models | 8 (Claude, GPT, Gemini families) |
| Annotations | 40 columns per trajectory |
| Quality tiers | Ideal (20.2%), Solid (69.1%), Lucky (10.7%) |

See the [AgentLens-Bench quick start](agentlens-bench/README.md#quick-start) to load it (it needs only `pandas`, plus `pyarrow` for the Parquet files), and [`agentlens-bench/README.md`](agentlens-bench/README.md) for full documentation, column reference, and usage examples.

## Citation

If you use AgentLens in your research, including the SDK, the leaderboard or AgentLens-Bench, please cite:

```bibtex
@inproceedings{sahoo2026agentlens,
  title     = {AgentLens: Revealing The Lucky Pass Problem in SWE-Agent Evaluation},
  author    = {Sahoo, Priyam and Mittal, Gaurav and Li, Xiaomin and Ma, Shengjie and Steenhoek, Benjamin and Lin, Pingping and Hu, Yu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2605.12925}
}
```

## License

The code is released under the [MIT License](LICENSE). The AgentLens-Bench dataset is released under [CC-BY-4.0](agentlens-bench/LICENSE).

## Contributing

This project welcomes contributions and suggestions. Please open an issue or pull request. To add support
for another agent harness or benchmark, see [`docs/EXTENDING.md`](docs/EXTENDING.md).

"""Conventions of SWE-bench task containers that more than one harness reader relies on.

- ``CANONICAL_WORKSPACE``: SWE-bench images check the repository out at ``/testbed``. Readers write
  the repository directory as ``/testbed`` inside shell commands, so commands from different
  harnesses compare.
- ``WORKSPACE_LINK`` / ``WORKSPACE_LINK_IN_COMMAND``: the current OpenHands harness checks the
  repository out at ``/workspace/<repo>`` and its SWE-bench prompt names that path. Where a run in a
  ``/testbed`` container is given that prompt, ``/workspace/<repo>`` is a link to ``/testbed``.
- ``CONDA_SETUP``: SWE-bench prompts ask the agent to activate the task's environment first
  (``source .../conda.sh; conda activate testbed``). Readers remove that setup from commands, so a
  step is labelled by what it runs (``python``, not ``source``).

The OpenHands reader keeps its own, older path patterns (``openhands._OH_WORKSPACE_REPO*``) so that
its traces, and the leaderboard references built from them, do not change.
"""

from __future__ import annotations

import re

__all__ = ["CANONICAL_WORKSPACE", "CONDA_SETUP", "WORKSPACE_LINK", "WORKSPACE_LINK_IN_COMMAND"]

CANONICAL_WORKSPACE = "/testbed"

CONDA_SETUP = re.compile(r"(?:\bsource\s+\S*conda\.sh\s*(?:;|&&)\s*|\bconda\s+activate\s+[\w.-]+\s*(?:;|&&)\s*)")

# A path that starts with /workspace/<repo> (cleaned, absolute).
WORKSPACE_LINK = re.compile(r"^/workspace/[A-Za-z0-9_.-]+(?=/|$)")

# /workspace/<repo> as a whole path inside a command: not the tail of a longer path, not a prefix of a longer name.
WORKSPACE_LINK_IN_COMMAND = re.compile(r"(?<![\w.\-/\\~])/workspace/[A-Za-z0-9_.-]+(?=[/\\\s'\";&|)`:]|$)")

"""Small helpers that the leaderboard's scripts share: hashing, running commands, Docker and model names.

Standard library only, so every script (including CI's select step) can import it without the SDK.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    """The file's JSON, or None if it is missing or not JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run(cmd: list[str], dry_run: bool = False, capture: bool = False) -> str:
    """Run a command, echoing it first; exit with a readable message if it is missing or fails."""
    print("$ " + " ".join(cmd))
    if dry_run:
        return ""
    try:
        out = subprocess.run(cmd, check=True, text=True, capture_output=capture)
    except FileNotFoundError as e:
        raise SystemExit(f"{cmd[0]} is not installed") from e
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"command failed ({e.returncode}): {' '.join(cmd)}\n{e.stderr or ''}") from e
    return (out.stdout or "").strip()


def ensure_docker() -> None:
    if shutil.which("docker") is None:
        raise SystemExit("The SWE-bench harness runs each task's tests in Docker, which is not installed. "
                         "Install Docker, or evaluate in the cloud with --modal "
                         "(needs a Modal account: pip install modal && modal setup).")
    try:
        subprocess.run(["docker", "info"], check=True, capture_output=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise SystemExit("Docker is installed but not running; start it and try again.") from e


def norm_model(name: str | None) -> str:
    """A model name for comparing: no provider prefix, lowercase, only letters and digits."""
    name = (name or "").strip().lower().rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9]+", "", name)


def same_model(a: str | None, b: str | None) -> bool:
    """Whether two names refer to the same model, e.g. 'claude-opus-5.5' and 'opus-5.5', or 'openai/gpt-6.2-sol'."""
    x, y = norm_model(a), norm_model(b)
    return bool(x and y) and (x == y or x.endswith(y) or y.endswith(x))

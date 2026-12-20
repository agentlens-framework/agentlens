"""GitHub Copilot CLI (and Copilot SDK) sessions as traces.

Copilot writes every session to ``~/.copilot/session-state/<session id>/events.jsonl``
(``$COPILOT_HOME`` moves it): one JSON event per line, each with ``type``, ``data``, ``id``,
``timestamp`` and ``parentId``, plus ``agentId`` on events from a sub-agent. The same events
stream to stdout with ``copilot -p ... --output-format json``. This adapter reads either.

What it does with them
----------------------
* **Tool calls.** Each ``tool.execution_start`` is paired with its ``tool.execution_complete``
  by ``toolCallId`` and becomes one canonical step, in the order the calls started. A call
  that never completed (the session stopped) is kept with ``incomplete`` in its metadata and
  no result; an edit that never completed counts as a failed edit.
* **Tools.** Copilot's tools map to the SDK's canonical tools: ``view`` to ``read_file`` (or
  ``list_dir`` for a directory), ``create`` to ``create_file``, ``edit`` to
  ``replace_string_in_file``, ``bash``/``powershell`` and ``write_bash`` to
  ``run_in_terminal``, ``rg``/``grep``/``lexical_code_search`` to ``grep_search``, ``glob``
  to ``file_search``, ``semantic_code_search`` to ``semantic_search``, ``web_fetch`` to
  ``fetch_webpage``. Which of these a session has depends on the model: GPT models get
  ``apply_patch`` instead of ``edit``/``create``.
* **apply_patch.** A patch is split into one step per file operation: one
  ``replace_string_in_file`` per hunk (old and new text, so the edit can be located in the
  file), ``create_file`` for an added file, ``delete_file`` for a deleted one, and
  ``create_file`` + ``delete_file`` for a moved one. ``fileEdits`` on the completion, when
  present, says which files were actually written; a part whose file is not among them
  counts as failed.
* **Background shells.** ``bash`` with ``mode: "async"`` returns only "started in background
  with shellId N"; the output arrives through later ``read_bash`` calls. Those reads are folded
  into the step that started the command (its response and exit code), not counted as steps.
  ``write_bash`` (input typed into a running shell) is a step, like OpenHands' ``is_input``.
  ``stop_bash`` and ``list_bash`` are shell management and are skipped.
* **Sub-agents.** Sub-agent events are in the same journal, tagged with ``agentId``. Their tool
  calls are inlined where they happened (``inline_subagents=False`` leaves them out); the
  ``task``/``read_agent``/``write_agent`` calls that manage them are skipped. Each step's
  metadata says which agent took it.
* **Skipped.** Orchestration and bookkeeping tools (``report_intent``, ``sql``, ``skill``,
  ``ask_user``, ...), MCP tools, calls the user ran themselves, and unknown tools. Every
  skipped call is counted by name in ``trace.metadata["skipped_tools"]``.
* **Paths.** File paths become relative to the repository (the git root, else the working
  directory, as recorded in ``session.start``/``session.context_changed``/``session.resume``)
  with a leading ``/``, the convention of the other readers; paths outside it stay absolute.
  Other spellings of the repository count as the repository: a working directory that git
  resolved to it (a link), and, in a SWE-bench container (repository at ``/testbed``),
  ``/workspace/<repo>``, the path the OpenHands SWE-bench prompt names. As the OpenHands reader
  does, the repository directory inside shell commands is written as ``/testbed`` and the conda
  setup SWE-bench prompts ask for (``source .../conda.sh && conda activate testbed &&``) is
  removed, so commands from different harnesses compare; the command as run is kept in the
  entry's ``raw_data["command_verbatim"]``.
* **Journal details.** Records marked ``checkpoint`` (replay copies written when a journal is
  rotated) are skipped, a rotated journal is read from its first archive on through
  ``session.journal_link``, events are de-duplicated by ``id``, a rewind
  (``session.snapshot_rewind``, only in a live stream) removes the events it lists, other
  ephemeral (stream-only) events are ignored, and an unreadable line (for example a last line
  cut off by a crash) is skipped and counted.
* **Tokens.** Per-call usage comes from ``session.usage_record`` (journal) or
  ``assistant.usage`` (an SDK stream), joined to the assistant message through ``apiCallId``.
  A call's tokens go to the first step it produced, even when its response was split into
  several messages. ``copilot -p --output-format json`` has
  neither, so a stream from it only has each message's output tokens;
  ``trace.metadata["token_source"]`` says which source was used. Prefer the on-disk journal.

Not verified against real sessions: Claude-model sessions (``edit``/``create`` with
``old_str``/``new_str`` and ``file_text``), ``powershell``, rotated journals and live rewinds.
These follow the published event schema (Copilot SDK 2.0.15) and accept the usual argument
names; check a real session before relying on them.
"""

from __future__ import annotations

import json
import logging
import posixpath
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .._generator_openhands import _OH_CONDA_SETUP as _CONDA_SETUP
from ..models import LogEntry, Trace
from .base import Document, TrajectoryAdapter
from .builder import build_trace
from .patches import parse_patch

logger = logging.getLogger(__name__)

__all__ = ["CopilotAdapter", "read_events"]

CANONICAL_WORKSPACE = "/testbed"
_MAX_TEXT = 2000
_EVENT_NAMESPACES = (
    "session.",
    "user.",
    "assistant.",
    "tool.",
    "subagent.",
    "system.",
    "hook.",
    "permission.",
    "skill.",
    "abort",
    "model.",
    "instruction.",
)

_SHELL_RUN = {"bash", "powershell", "shell", "local_shell"}
_SHELL_WRITE = {"write_bash", "write_powershell"}
_SHELL_READ = {"read_bash", "read_powershell"}
_SHELL_MANAGE = {"stop_bash", "list_bash", "stop_powershell", "list_powershell"}
_SKIPPED = {
    # sub-agent management (the sub-agent's own calls are inlined separately)
    "task",
    "read_agent",
    "write_agent",
    "list_agents",
    "search_code_subagent",
    # orchestration, memory, user interaction, documentation, workflows
    "report_intent",
    "store_memory",
    "ask_user",
    "sql",
    "session_store_sql",
    "skill",
    "update_todo",
    "fetch_copilot_cli_documentation",
    "exit_plan_mode",
    "run_dynamic_workflow",
    "dynamic_workflows_manage",
    "web_search",
    "think",
}
_SHELL_ID_IN_TEXT = re.compile(r"shellId:\s*(\w+)")


# ═══════════════════════════════════════════════════════════════════════════
# Reading the events
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class _ReadInfo:
    files: List[str] = field(default_factory=list)
    invalid_lines: int = 0
    checkpoint_records: int = 0
    duplicate_events: int = 0
    rewound_events: int = 0
    incomplete: bool = False
    result: Optional[Dict[str, Any]] = None


def _parse_lines(path: Path, info: _ReadInfo) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                info.invalid_lines += 1
                logger.warning("%s:%d: not a JSON event; skipped", path, lineno)
                continue
            if isinstance(ev, dict) and isinstance(ev.get("type"), str):
                out.append(ev)
            else:
                info.invalid_lines += 1
    return out


def _read_chain(path: Path, info: _ReadInfo, seen: Set[Path]) -> List[Dict[str, Any]]:
    """The events of ``path``, preceded by those of the archives it links back to."""
    path = path.resolve()
    if path in seen:
        logger.warning("%s: journal link cycle; stopped", path)
        info.incomplete = True
        return []
    seen.add(path)
    events = _parse_lines(path, info)
    earlier: List[Dict[str, Any]] = []
    if events and events[0]["type"] == "session.journal_link":
        prev_name = (events[0].get("data") or {}).get("previousFile")
        prev = path.parent / prev_name if isinstance(prev_name, str) and prev_name else None
        if prev is not None and prev.is_file():
            earlier = _read_chain(prev, info, seen)
        else:
            logger.warning("%s: earlier journal %r is missing; history before it is not available", path, prev_name)
            info.incomplete = True
    info.files.append(path.name)
    return earlier + events


def read_events(path: Path) -> Tuple[List[Dict[str, Any]], _ReadInfo]:
    """The session's events in order, cleaned as described in the module docstring."""
    info = _ReadInfo()
    raw = _read_chain(path, info, set())
    kept: List[Dict[str, Any]] = []
    ids: Set[str] = set()
    for ev in raw:
        t = ev["type"]
        if t == "result" and "data" not in ev:  # the stream's closing summary
            info.result = ev
            continue
        if ev.get("checkpoint"):
            info.checkpoint_records += 1
            continue
        if t == "session.snapshot_rewind":
            _apply_rewind(kept, ids, ev.get("data") or {}, info)
            continue
        if ev.get("ephemeral") and t != "assistant.usage":
            continue
        eid = ev.get("id")
        if isinstance(eid, str):
            if eid in ids:
                info.duplicate_events += 1
                continue
            ids.add(eid)
        kept.append(ev)
    return kept, info


def _apply_rewind(kept: List[Dict[str, Any]], ids: Set[str], data: Dict[str, Any], info: _ReadInfo) -> None:
    listed = data.get("eventIds")
    if isinstance(listed, list) and listed:
        drop = set(listed)
        before = len(kept)
        kept[:] = [e for e in kept if e.get("id") not in drop]
        ids.difference_update(drop)
        info.rewound_events += before - len(kept)
        return
    up_to = data.get("upToEventId")
    for i, e in enumerate(kept):
        if e.get("id") == up_to:
            info.rewound_events += len(kept) - i
            ids.difference_update(x.get("id") for x in kept[i:])
            del kept[i:]
            return
    logger.warning("Rewind to event %r, which is not in the session; ignored", up_to)


# ═══════════════════════════════════════════════════════════════════════════
# Paths
# ═══════════════════════════════════════════════════════════════════════════

_DRIVE = re.compile(r"^[A-Za-z]:/")


def _clean(path: str) -> str:
    p = path.replace("\\", "/")
    drive = p[:2] if _DRIVE.match(p) else ""
    rest = posixpath.normpath(p[len(drive) :]) if p[len(drive) :] else p[len(drive) :]
    if rest.startswith("//"):
        rest = "/" + rest.lstrip("/")
    return drive + rest


def _within(path: str, root: str) -> Optional[str]:
    """The part of ``path`` below ``root`` ('' for the root itself), or None if it is outside.

    Both are cleaned paths; Windows paths (with a drive) compare without case.
    """
    r = root.rstrip("/")
    a, b = (path.lower(), r.lower()) if _DRIVE.match(path) else (path, r)
    if a == b:
        return ""
    if a.startswith(b + "/"):
        return path[len(r) + 1 :]
    return None


# SWE-bench harnesses: the repository is at /testbed, and the current OpenHands harness (whose prompt
# the runs share) names it /workspace/<repo>; where both exist, one links to the other. As the OpenHands
# reader does, /workspace/<repo> is read as the repository when the session's repository is /testbed.
_SWEBENCH_LINK = re.compile(r"^/workspace/[A-Za-z0-9_.-]+(?=/|$)")
_SWEBENCH_LINK_IN_COMMAND = re.compile(r"(?<![\w.\-/\\~])/workspace/[A-Za-z0-9_.-]+(?=[/\\\s'\";&|)`:]|$)")


@dataclass(frozen=True)
class _Workspace:
    """The repository root and working directory in effect for one tool call.

    ``links`` are other spellings of the root that the session itself shows to be links to it: a
    working directory outside the git root that git resolved to that root.
    """

    root: Optional[str] = None
    cwd: Optional[str] = None
    links: Tuple[str, ...] = ()

    def _aliases(self) -> List[str]:
        """Spellings of the repository root, longest first."""
        r = _clean(self.root).rstrip("/") if self.root else ""
        if not r:
            return []
        out = {r} | {_clean(x).rstrip("/") for x in self.links if x and _clean(x).rstrip("/")}
        # macOS: /tmp and /var are links into /private; a model may use either spelling.
        for x in list(out):
            if x.startswith(("/private/tmp/", "/private/var/")):
                out.add(x[len("/private") :])
            elif x.startswith(("/tmp/", "/var/")):
                out.add("/private" + x)
        return sorted(out, key=len, reverse=True)

    def _swebench(self) -> bool:
        return bool(self.root) and _clean(self.root).rstrip("/") == CANONICAL_WORKSPACE

    def rel(self, path: Any) -> Any:
        """``path`` relative to the repository, with a leading '/'; absolute if outside it."""
        if not isinstance(path, str) or not path.strip():
            return path
        p = path.strip().replace("\\", "/")
        if p.startswith("~"):
            return p  # relative to a home directory the session does not record
        if not (p.startswith("/") or _DRIVE.match(p)):
            base = self.cwd or self.root
            if not base:
                # No directory is known: read the path as relative to the repository.
                rest = _clean(p)
                if rest == ".":
                    return "/"
                return rest if rest == ".." or rest.startswith("../") else "/" + rest.lstrip("/")
            p = posixpath.join(_clean(base), p)
        p = _clean(p)
        if self._swebench():
            m = _SWEBENCH_LINK.match(p)
            if m:
                p = CANONICAL_WORKSPACE + p[m.end() :]
        for r in self._aliases():
            below = _within(p, r)
            if below is not None:
                return "/" + below
        return p

    def command(self, cmd: Any) -> Any:
        """``cmd`` with the repository directory written as /testbed, and conda setup removed.

        Only a whole path component is replaced: the root must not continue a longer path on the
        left (``/srv/repo`` is not ``/repo``) or on the right (``/repo2`` is not ``/repo``). The
        environment setup SWE-bench prompts ask for (``source .../conda.sh && conda activate testbed
        &&``) is removed, as the OpenHands reader does, so a step is labelled by what it runs.
        """
        if not isinstance(cmd, str):
            return cmd
        cmd = _CONDA_SETUP.sub("", cmd)
        if self._swebench():
            cmd = _SWEBENCH_LINK_IN_COMMAND.sub(CANONICAL_WORKSPACE, cmd)
        for r in self._aliases():
            if r == CANONICAL_WORKSPACE:
                continue
            windows = bool(_DRIVE.match(r))
            for spelling in [r, r.replace("/", "\\")] if windows else [r]:
                pattern = r"(?<![\w.\-/\\~])" + re.escape(spelling) + r"(?=[/\\\s'\";&|)`:]|$)"
                cmd = re.sub(pattern, CANONICAL_WORKSPACE, cmd, flags=re.IGNORECASE if windows else 0)
        return cmd


def _context_root(ctx: Dict[str, Any], previous: _Workspace) -> _Workspace:
    cwd = ctx.get("cwd") if isinstance(ctx.get("cwd"), str) else previous.cwd
    root = ctx.get("gitRoot") if isinstance(ctx.get("gitRoot"), str) else None
    if root is None:
        # Keep the previous repository root while the new directory is inside it (its git
        # context may follow in a second event); otherwise the directory is the root.
        old = previous.root
        root = old if old and cwd and _within(_clean(cwd), _clean(old)) is not None else cwd
    links = previous.links if root and previous.root and _clean(root) == _clean(previous.root) else ()
    if isinstance(ctx.get("gitRoot"), str) and cwd and _within(_clean(cwd), _clean(root)) is None:
        # git found this repository from a directory outside it: that directory links into it.
        links = tuple(dict.fromkeys(links + (_clean(cwd),)))
    return _Workspace(root=_clean(root) if root else None, cwd=_clean(cwd) if cwd else None, links=links)


# ═══════════════════════════════════════════════════════════════════════════
# Tool calls
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class _Call:
    ordinal: int
    call_id: str
    name: str
    arguments: Any
    agent: Optional[str]
    ws: _Workspace
    timestamp: str = ""
    model: str = ""
    turn_id: Optional[str] = None
    mcp: bool = False
    completed: bool = False
    success: Optional[bool] = None
    content: Optional[str] = None
    error: Optional[str] = None
    file_edits: Optional[List[Dict[str, Any]]] = None
    exit_code: Optional[int] = None
    shell_id: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)
    user_requested: bool = False


def _args(call: _Call) -> Dict[str, Any]:
    a = call.arguments
    if isinstance(a, dict):
        return a
    if isinstance(a, str):
        return {"input": a}
    return {}


def _first(d: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def _edit_response(ok: bool, call: _Call) -> str:
    if ok:
        return f"The file was edited successfully. {(call.content or '')[:200]}".rstrip()
    reason = call.error or ("the call did not finish" if not call.completed else "the change was not applied")
    return f"Failed: {reason}"


def _plain_response(call: _Call) -> Optional[str]:
    if call.content is not None and call.content != "":
        return call.content
    if call.error:
        return f"Error: {call.error}"
    return call.content


@dataclass
class _Step:
    tool: str
    args: Dict[str, Any]
    response: Any
    extra: Dict[str, Any] = field(default_factory=dict)


def _view(call: _Call, a: Dict[str, Any]) -> List[_Step]:
    path = call.ws.rel(_first(a, "path", "file_path", "filePath"))
    if str(call.telemetry.get("viewType", "")).lower() in ("directory", "dir"):
        return [_Step("list_dir", {"filePath": path}, _plain_response(call))]
    args: Dict[str, Any] = {"filePath": path}
    rng = a.get("view_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        start, end = rng
        if isinstance(start, int) and start != 0:
            args["startLine"] = start
        if isinstance(end, int) and end != -1:
            args["endLine"] = end
    return [_Step("read_file", args, _plain_response(call))]


def _create(call: _Call, a: Dict[str, Any]) -> List[_Step]:
    args = {"filePath": call.ws.rel(_first(a, "path", "file_path", "filePath"))}
    content = _first(a, "file_text", "content", "contents")
    if content is not None:
        args["content"] = content
    return [_Step("create_file", args, _edit_response(bool(call.success), call))]


def _edit(call: _Call, a: Dict[str, Any]) -> List[_Step]:
    sub = a.get("command")
    if sub == "view":
        return _view(call, a)
    if sub == "create":
        return _create(call, a)
    args: Dict[str, Any] = {"filePath": call.ws.rel(_first(a, "path", "file_path", "filePath"))}
    old = _first(a, "old_str", "old_string", "oldString")
    new = _first(a, "new_str", "new_string", "newString")
    if old is not None:
        args["oldString"] = old
    if new is not None:
        args["newString"] = new
    if a.get("insert_line") is not None:
        args["insert_line"] = a["insert_line"]
    return [_Step("replace_string_in_file", args, _edit_response(bool(call.success), call))]


def _apply_patch(call: _Call, a: Dict[str, Any]) -> List[_Step]:
    text = _first(a, "input", "patch")
    ops = parse_patch(text) if isinstance(text, str) else []
    written: Optional[Set[str]] = None
    if call.file_edits is not None:
        written = {call.ws.rel(fe.get("path")) for fe in call.file_edits if isinstance(fe, dict)}

    def ok(*paths: Any) -> bool:
        # fileEdits lists the files actually written; without it, the call's success decides.
        if written is not None:
            return any(p in written for p in paths if p)
        return bool(call.success)

    steps: List[_Step] = []
    for op in ops:
        path = call.ws.rel(op.path)
        if op.kind == "add":
            args = {"filePath": path, "content": op.content or ""}
            steps.append(_Step("create_file", args, _edit_response(ok(path), call)))
        elif op.kind == "delete":
            steps.append(_Step("delete_file", {"filePath": path}, _edit_response(ok(path), call)))
        else:
            target = call.ws.rel(op.move_to) if op.move_to else None
            for h in op.hunks:
                args = {"filePath": path, "oldString": h.old, "newString": h.new}
                steps.append(_Step("replace_string_in_file", args, _edit_response(ok(path, target), call)))
            if target:
                steps.append(_Step("create_file", {"filePath": target}, _edit_response(ok(target), call)))
                steps.append(_Step("delete_file", {"filePath": path}, _edit_response(ok(path), call)))
    if not steps:
        # Not a patch we can read: keep it as one apply_patch step so the action is not lost.
        return [
            _Step(
                "apply_patch",
                {"input": text if isinstance(text, str) else ""},
                _edit_response(bool(call.success), call),
            )
        ]
    for step in steps:
        step.extra["success"] = step.response.startswith("The file was edited successfully")
    if len(steps) > 1:
        for i, s in enumerate(steps, 1):
            s.extra["patch_part"] = f"{i}/{len(steps)}"
    return steps


def _search(call: _Call, a: Dict[str, Any], tool: str) -> List[_Step]:
    args: Dict[str, Any] = {"query": _first(a, "pattern", "query", "q") or ""}
    if a.get("glob"):
        args["includePattern"] = a["glob"]
    paths = _first(a, "paths", "path")  # a list, or one path as a string
    paths = (
        [paths]
        if isinstance(paths, str)
        else [p for p in paths if isinstance(p, str)]
        if isinstance(paths, list)
        else []
    )
    if paths:
        args["searchPaths"] = [call.ws.rel(p) for p in paths]
    response = _plain_response(call)
    found = call.telemetry.get("matches_found" if tool == "grep_search" else "files_found")
    if str(found).lower() == "false":
        response = "No matches found." if tool == "grep_search" else "No files found."
    return [_Step(tool, args, response)]


def _steps_for(call: _Call) -> Optional[List[_Step]]:
    """Canonical steps for a call; None if the call is skipped."""
    a = _args(call)
    name = call.name
    if name in ("view", "show_file", "read", "read_file"):
        return _view(call, a)
    if name in ("create", "write", "write_file", "create_file"):
        return _create(call, a)
    if name in ("edit", "str_replace", "str_replace_editor", "str_replace_based_edit_tool"):
        return _edit(call, a)
    if name == "apply_patch":
        return _apply_patch(call, a)
    if name in _SHELL_RUN:
        cmd = _first(a, "command", "cmd")
        return [
            _Step(
                "run_in_terminal",
                {"command": call.ws.command(cmd) if cmd is not None else ""},
                _plain_response(call),
                {"command_verbatim": cmd},
            )
        ]
    if name in _SHELL_WRITE:
        text = _first(a, "input", "command", "text")
        return [
            _Step(
                "run_in_terminal",
                {"command": call.ws.command(text) if text is not None else "", "is_input": True},
                _plain_response(call),
                {"command_verbatim": text},
            )
        ]
    if name in ("rg", "grep", "lexical_code_search"):
        return _search(call, a, "grep_search")
    if name == "glob":
        return _search(call, a, "file_search")
    if name == "semantic_code_search":
        return [_Step("semantic_search", {"query": _first(a, "query", "pattern") or ""}, _plain_response(call))]
    if name == "web_fetch":
        return [_Step("fetch_webpage", {"url": a.get("url", "")}, _plain_response(call))]
    return None


# ═══════════════════════════════════════════════════════════════════════════
# The adapter
# ═══════════════════════════════════════════════════════════════════════════


class CopilotAdapter(TrajectoryAdapter):
    name = "copilot"
    description = "a GitHub Copilot CLI / Copilot SDK session (events.jsonl, or the --output-format json stream)"
    filenames = ("events.jsonl",)
    accepts_directories = True

    def sniff(self, doc: Document) -> bool:
        if doc.path.is_dir():
            return (doc.path / "events.jsonl").is_file()
        head = doc.head.lstrip()
        whole_file = doc.path.stat().st_size <= Document.HEAD_BYTES  # a one-line file without a final newline
        if not head.startswith("{") or ("\n" not in head and not whole_file):
            return False
        try:
            first = json.loads(head.split("\n", 1)[0])
        except ValueError:
            return False
        t = first.get("type") if isinstance(first, dict) else None
        return isinstance(t, str) and isinstance(first.get("data"), dict) and t.startswith(_EVENT_NAMESPACES)

    def load(self, path: Path, *, inline_subagents: bool = True, **options: Any) -> Trace:
        if options:
            raise TypeError(f"format 'copilot' takes only inline_subagents (got {', '.join(sorted(options))})")
        path = Path(path)
        if path.is_dir():
            journal = path / "events.jsonl"
            if not journal.is_file():
                found = self.find(path)
                if len(found) != 1:
                    raise ValueError(f"{path}: expected one Copilot session (events.jsonl), found {len(found)}")
                journal = found[0]
            path = journal
        events, info = read_events(path)
        return _Session(events, info, path, inline_subagents).trace()


class _Session:
    """One pass over a session's events, collecting tool calls and session facts."""

    def __init__(self, events: List[Dict[str, Any]], info: _ReadInfo, path: Path, inline_subagents: bool) -> None:
        self.events = events
        self.info = info
        self.path = path
        self.inline_subagents = inline_subagents

        self.ws = _Workspace()
        self.start_ws: Optional[_Workspace] = None
        self.calls: List[_Call] = []
        self.by_id: Dict[str, _Call] = {}
        self.user_requested: Set[str] = set()
        self.call_message: Dict[str, str] = {}  # toolCallId -> messageId
        self.messages: Dict[str, Dict[str, Any]] = {}  # messageId -> {apiCallId, model, thought, output}
        self.usage: Dict[str, Tuple[int, int]] = {}  # apiCallId -> (input, output)
        self.usage_kind: Dict[str, str] = {}
        self.subagents: Dict[str, str] = {}  # agentId -> name
        self.counts: Counter = Counter()
        self.human_positions: List[int] = []  # tool-call ordinals at each human message
        self.human_steps: List[int] = []  # the same, counted in trace steps
        self.task = ""
        self.final_message = ""
        self.session: Dict[str, Any] = {}
        self.models_selected: List[str] = []
        self.out_of_order: int = 0

    # ── pass 1: events ────────────────────────────────────────────────────

    def _collect(self) -> None:
        for ev in self.events:
            t = ev["type"]
            d = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            agent = ev.get("agentId")
            if t in ("session.start", "session.resume"):
                if t == "session.start" and not self.session:
                    self.session = d
                else:
                    self.counts["resumes"] += t == "session.resume"
                if isinstance(d.get("context"), dict):
                    self.ws = _context_root(d["context"], self.ws)
                if d.get("selectedModel"):
                    self.models_selected.append(d["selectedModel"])
            elif t == "session.context_changed" and not agent:
                self.ws = _context_root(d, self.ws)
            elif t == "session.model_change" and not agent and d.get("newModel"):
                self.models_selected.append(d["newModel"])
            elif t == "session.auto_mode_resolved" and d.get("chosenModel"):
                self.models_selected.append(d["chosenModel"])
            elif t == "user.message":
                self._user_message(d, agent)
            elif t == "assistant.message":
                self._assistant_message(d, agent)
            elif t == "session.usage_record":
                self._usage(d.get("usage") if isinstance(d.get("usage"), dict) else {}, d, "session.usage_record")
            elif t == "assistant.usage":
                self._usage(d, d, "assistant.usage")
            elif t == "tool.user_requested" and d.get("toolCallId"):
                self.user_requested.add(d["toolCallId"])
            elif t == "tool.execution_start":
                self._start(ev, d, agent)
            elif t == "tool.execution_complete":
                self._complete(d)
            elif t == "subagent.started":
                self.counts["subagents"] += 1
                if agent:
                    self.subagents[agent] = d.get("agentName") or d.get("agentDisplayName") or ""
            elif t == "subagent.failed":
                self.counts["subagents_failed"] += 1
            elif t == "session.compaction_complete":
                self.counts["compactions"] += 1
            elif t == "session.truncation":
                self.counts["truncations"] += 1
            elif t == "abort":
                self.counts["aborts"] += 1
            elif t == "session.error":
                self.counts["errors"] += 1
            elif t == "session.shutdown":
                self.counts["shutdowns"] += 1
            if self.start_ws is None and self.ws.root:
                self.start_ws = self.ws

    def _user_message(self, d: Dict[str, Any], agent: Optional[str]) -> None:
        source = d.get("source") or ""
        if agent or d.get("isAutopilotContinuation") or source.startswith(("agent-", "skill-")):
            return
        self.human_positions.append(len(self.calls))
        if not self.task and isinstance(d.get("content"), str):
            self.task = d["content"]

    def _assistant_message(self, d: Dict[str, Any], agent: Optional[str]) -> None:
        mid = d.get("messageId") or f"_msg{len(self.messages)}"
        thought = d.get("content") or d.get("reasoningText") or ""
        self.messages[mid] = {
            "api": d.get("apiCallId"),
            "model": d.get("model") or "",
            "thought": thought if isinstance(thought, str) else "",
            "output": d.get("outputTokens"),
        }
        requests = d.get("toolRequests") or []
        for r in requests:
            if isinstance(r, dict) and r.get("toolCallId"):
                self.call_message[r["toolCallId"]] = mid
        if not agent and not requests and isinstance(d.get("content"), str) and d["content"].strip():
            self.final_message = d["content"]

    def _usage(self, u: Dict[str, Any], d: Dict[str, Any], kind: str) -> None:
        key = (u.get("accounting") or {}).get("usageId") if isinstance(u.get("accounting"), dict) else None
        key = key or u.get("apiCallId") or d.get("apiCallId")
        if not key or (key in self.usage and self.usage_kind.get(key) == "session.usage_record"):
            return
        self.usage[key] = (int(u.get("inputTokens") or 0), int(u.get("outputTokens") or 0))
        self.usage_kind[key] = kind

    def _start(self, ev: Dict[str, Any], d: Dict[str, Any], agent: Optional[str]) -> None:
        cid = d.get("toolCallId")
        if not cid or cid in self.by_id:
            self.counts["duplicate_starts"] += bool(cid)
            return
        call = _Call(
            ordinal=len(self.calls),
            call_id=cid,
            name=str(d.get("toolName") or ""),
            arguments=d.get("arguments"),
            agent=agent,
            ws=self.ws,
            timestamp=ev.get("timestamp", ""),
            model=d.get("model") or "",
            turn_id=d.get("turnId"),
            mcp=bool(d.get("mcpServerName") or d.get("mcpToolName")),
        )
        self.calls.append(call)
        self.by_id[cid] = call

    def _complete(self, d: Dict[str, Any]) -> None:
        call = self.by_id.get(d.get("toolCallId"))
        if call is None:
            self.out_of_order += 1
            return
        call.completed = True
        call.success = bool(d.get("success"))
        result = d.get("result") if isinstance(d.get("result"), dict) else {}
        call.content = result.get("content") if isinstance(result.get("content"), str) else None
        err = d.get("error")
        call.error = err.get("message") if isinstance(err, dict) else (err if isinstance(err, str) else None)
        if isinstance(d.get("fileEdits"), list):
            call.file_edits = d["fileEdits"]
        shell = d.get("shellExecution")
        if isinstance(shell, dict) and isinstance(shell.get("exitCode"), int):
            call.exit_code = shell["exitCode"]
        sc = result.get("structuredContent")
        if isinstance(sc, dict) and sc.get("shellId") is not None:
            call.shell_id = str(sc["shellId"])
        elif call.content:
            m = _SHELL_ID_IN_TEXT.search(call.content)
            call.shell_id = m.group(1) if m else None
        tele = d.get("toolTelemetry")
        if isinstance(tele, dict) and isinstance(tele.get("properties"), dict):
            call.telemetry = tele["properties"]
        call.model = call.model or d.get("model") or ""
        call.user_requested = bool(d.get("isUserRequested"))

    # ── pass 2: canonical entries ─────────────────────────────────────────

    def trace(self) -> Trace:
        self._collect()
        entries: List[LogEntry] = []
        skipped: Counter = Counter()
        shells: Dict[Tuple[Optional[str], str], LogEntry] = {}
        given_tokens: Set[str] = set()  # API calls (or messages) whose tokens a step already has
        folded = 0

        for call in self.calls:
            if call.agent and not self.inline_subagents:
                skipped["(sub-agent calls)"] += 1
                continue
            if call.user_requested or call.call_id in self.user_requested:
                skipped["(run by the user)"] += 1
                continue
            if call.mcp:
                skipped[call.name] += 1
                continue
            if call.name in _SHELL_READ:
                target = shells.get((call.agent, str(_first(_args(call), "shellId", "shell_id"))))
                if target is None:
                    skipped[call.name] += 1
                    continue
                if call.content:
                    target.response = f"{target.response or ''}\n{call.content}".lstrip("\n")
                if call.exit_code is not None:
                    target.raw_data["exit_code"] = call.exit_code
                folded += 1
                continue
            if call.name in _SHELL_MANAGE or call.name in _SKIPPED:
                skipped[call.name] += 1
                continue
            steps = _steps_for(call)
            if steps is None:
                logger.warning("Unknown Copilot tool %r; skipped", call.name)
                skipped[call.name] += 1
                continue

            mid = self.call_message.get(call.call_id)
            msg = self.messages.get(mid, {}) if mid else {}
            for i, step in enumerate(steps):
                entry_id = call.call_id if len(steps) == 1 else f"{call.call_id}#{i + 1}"
                raw: Dict[str, Any] = {
                    "copilot_tool": call.name,
                    "tool_call_id": call.call_id,
                    "timestamp": call.timestamp,
                    "model": call.model or msg.get("model", ""),
                    "agent_id": call.agent or "",
                    "agent_name": self.subagents.get(call.agent, "") if call.agent else "",
                    "turn_id": call.turn_id,
                    "success": call.success,
                    "incomplete": not call.completed,
                    "exit_code": call.exit_code,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thought": "",
                }
                raw.update(step.extra)
                api = msg.get("api")
                token_key = f"api:{api}" if api in self.usage else (f"msg:{mid}" if mid else None)
                if token_key and token_key not in given_tokens:
                    given_tokens.add(token_key)
                    inp, out = self.usage[api] if api in self.usage else (0, msg.get("output") or 0)
                    raw["input_tokens"], raw["output_tokens"] = inp, int(out or 0)
                if mid and f"thought:{mid}" not in given_tokens:
                    given_tokens.add(f"thought:{mid}")
                    raw["thought"] = (msg.get("thought") or "")[:_MAX_TEXT]
                entry = LogEntry(
                    id=entry_id,
                    kind="toolCall",
                    raw_data=raw,
                    index=call.ordinal,
                    tool=step.tool,
                    args=step.args,
                    response=step.response,
                    model=raw["model"],
                )
                entries.append(entry)
            if call.name in _SHELL_RUN | _SHELL_WRITE:
                # The shell a command ran in: from its result, or (for input typed into a running
                # shell) from its arguments. Later read_bash output belongs to this latest step.
                shell = call.shell_id
                if shell is None and call.name in _SHELL_WRITE:
                    shell = _first(_args(call), "shellId", "shell_id")
                if shell is not None:
                    shells[(call.agent, str(shell))] = entries[-1]

        # A human message's position: how many steps the agent had taken before it.
        self.human_steps = [sum(1 for e in entries if e.index < pos) for pos in self.human_positions]
        return build_trace(entries, self._metadata(entries, skipped, folded), _state_metadata)

    def _metadata(self, entries: List[LogEntry], skipped: Counter, folded: int) -> Dict[str, Any]:
        models = Counter(e.raw_data.get("model") for e in entries if e.raw_data.get("model"))
        model = (
            models.most_common(1)[0][0]
            if models
            else next((m for m in reversed(self.models_selected) if m and m != "auto"), "")
        )
        if self.usage:
            prompt = sum(i for i, _ in self.usage.values())
            completion = sum(o for _, o in self.usage.values())
            source = Counter(self.usage_kind.values()).most_common(1)[0][0]
        else:
            prompt = 0
            completion = sum(int(m.get("output") or 0) for m in self.messages.values())
            source = "assistant.message outputTokens (no input tokens)" if completion else "none"
        ws = self.start_ws or self.ws
        result = self.info.result or {}
        meta: Dict[str, Any] = {
            "source_file": self.path.name,
            "source_path": str(self.path),
            "source_format": "copilot",
            "generator": "swe_trace_sdk.copilot",
            "agent_name": self.session.get("producer") or "copilot-agent",
            "agent_version": self.session.get("copilotVersion", ""),
            "session_id": self.session.get("sessionId") or result.get("sessionId", ""),
            "model": model,
            "models": sorted(models),
            "workspace_root": ws.root or "",
            "task_description": self.task[:_MAX_TEXT],
            "final_message": self.final_message[:_MAX_TEXT],
            "tool_calls": len(self.calls),
            "skipped_tools": dict(sorted(skipped.items())),
            "shell_reads_folded": folded,
            "incomplete_tool_calls": sum(1 for c in self.calls if not c.completed),
            "human_input_count": len(self.human_positions),
            "human_input_positions": self.human_steps,
            "subagent_count": self.counts["subagents"],
            "subagents_failed": self.counts["subagents_failed"],
            "subagent_steps": sum(1 for e in entries if e.raw_data.get("agent_id")),
            "compaction_count": self.counts["compactions"],
            "truncation_count": self.counts["truncations"],
            "abort_count": self.counts["aborts"],
            "error_count": self.counts["errors"],
            "resume_count": self.counts["resumes"],
            "total_prompt_tokens": prompt,
            "total_completion_tokens": completion,
            "token_source": source,
            "journal_files": self.info.files,
            "journal_incomplete": self.info.incomplete,
            "invalid_lines": self.info.invalid_lines,
            "duplicate_events": self.info.duplicate_events,
            "unmatched_completions": self.out_of_order,
            "checkpoint_records_skipped": self.info.checkpoint_records,
            "rewound_events": self.info.rewound_events,
        }
        if self.info.result is not None:
            meta["exit_code"] = result.get("exitCode")
        return meta


def _state_metadata(entry: LogEntry) -> Dict[str, Any]:
    keep = (
        "timestamp",
        "model",
        "input_tokens",
        "output_tokens",
        "thought",
        "copilot_tool",
        "tool_call_id",
        "agent_id",
        "agent_name",
        "turn_id",
        "success",
        "incomplete",
        "exit_code",
        "patch_part",
    )
    return {k: entry.raw_data[k] for k in keep if k in entry.raw_data}

"""VS Code Copilot Chat exports (``chat-export-logs.json``) as traces.

The export is ``{"prompts": [{"logs": [...]}, ...]}``; each log entry is a ``request`` (a model call)
or a ``toolCall`` whose tool names and argument keys are already canonical, so entries are read as
they are. By default only tool calls become states (``include_requests=False``), with the first and
last log entry always kept.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..intent import label_trace_intents
from ..models import LogEntry, State, Trace, Transition
from .base import Document, TrajectoryAdapter
from .canonical import (
    _build_observation,
    _compute_content_description,
    _compute_content_hash,
    _compute_resulting_state,
    _extract_files_touched,
    _extract_location_info,
)

logger = logging.getLogger(__name__)

__all__ = ["TraceGenerator", "ChatlogAdapter"]


class TraceGenerator:
    """Build a :class:`Trace` from a evaluation platform ``chat-export-logs.json`` file.

    Parameters
    ----------
    include_requests : bool
        If *True*, LLM request/response entries are included as states.
        Default is *False* (only tool calls).
    """

    def __init__(self, include_requests: bool = False) -> None:
        self.include_requests = include_requests
        self._state_counter = 0
        self._transition_counter = 0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def generate(self, trajectory_file: str) -> Trace:
        """Generate a :class:`Trace` from *trajectory_file*.

        Parameters
        ----------
        trajectory_file : str
            Path to a evaluation platform ``chat-export-logs.json``.

        Returns
        -------
        Trace
        """
        logger.info("Generating Trace from: %s", trajectory_file)

        with open(trajectory_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        entries = self._extract_log_entries(data)
        if not entries:
            raise ValueError(
                f"No log entries found in {trajectory_file}. "
                "The file may be empty or corrupted."
            )
        logger.info("Extracted %d relevant log entries", len(entries))

        trace = self._build_trace(entries, trajectory_file)
        return trace

    # ------------------------------------------------------------------
    # Log extraction
    # ------------------------------------------------------------------

    def _extract_log_entries(self, data: Dict[str, Any]) -> List[LogEntry]:
        entries: List[LogEntry] = []
        prompts = data.get("prompts", [])
        if not prompts:
            logger.warning("No prompts found in trajectory")
            return entries

        all_logs: List[Dict[str, Any]] = []
        for prompt in prompts:
            all_logs.extend(prompt.get("logs", []))

        if not all_logs:
            logger.warning("No logs found in any prompt")
            return entries

        for idx, log in enumerate(all_logs):
            kind = log.get("kind", "")
            if idx == 0 or idx == len(all_logs) - 1:
                entries.append(LogEntry.from_log(log, idx))
                continue
            if kind == "toolCall":
                entries.append(LogEntry.from_log(log, idx))
                continue
            if self.include_requests and kind == "request":
                entries.append(LogEntry.from_log(log, idx))

        return entries

    # ------------------------------------------------------------------
    # Trace construction
    # ------------------------------------------------------------------

    def _build_trace(self, entries: List[LogEntry], source_file: str) -> Trace:
        trace = Trace()
        trace.metadata = {
            "source_file": Path(source_file).name,
            "source_path": str(source_file),
            "num_entries": len(entries),
            "generator": "swe_trace_sdk",
        }

        if not entries:
            return trace

        prev = self._make_initial_state()
        trace.add_state(prev)

        for idx, entry in enumerate(entries):
            is_last = idx == len(entries) - 1
            new_state = self._state_from_entry(entry, prev, is_last)
            trace.add_state(new_state)
            trace.add_transition(self._make_transition(prev, new_state, entry))
            prev = new_state

        if prev:
            prev.metadata["is_terminal"] = True

        # Intent-stage label every state (exploration / implementation / verification / orchestration)
        label_trace_intents(trace)

        return trace

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _make_initial_state(self) -> State:
        sid = f"state_{self._state_counter}"
        self._state_counter += 1
        return State(
            state_id=sid,
            step=0,
            observation="<initial>",
            resulting_state="initial",
            metadata={"is_initial": True},
        )

    def _state_from_entry(
        self,
        entry: LogEntry,
        prev: Optional[State],
        is_terminal: bool,
    ) -> State:
        sid = f"state_{self._state_counter}"
        self._state_counter += 1
        loc = _extract_location_info(entry)
        return State(
            state_id=sid,
            step=self._state_counter,
            log_entry=entry,
            observation=_build_observation(entry),
            resulting_state=_compute_resulting_state(entry, prev, is_terminal),
            content_hash=_compute_content_hash(entry),
            content_description=_compute_content_description(entry),
            files_touched=_extract_files_touched(entry),
            tool_used=entry.tool if entry.kind == "toolCall" else None,
            file_path=loc["file_path"],
            line_range=loc["line_range"],
            relative_position=loc["relative_position"],
            operation_type=loc["operation_type"],
            edit_type=loc["edit_type"],
            function_name=loc["function_name"],
            class_name=loc["class_name"],
            scope_path=loc["scope_path"],
            metadata={
                "entry_id": entry.id,
                "entry_kind": entry.kind,
                "entry_index": entry.index,
            },
        )

    def _make_transition(self, from_s: State, to_s: State, entry: LogEntry) -> Transition:
        tid = f"trans_{self._transition_counter}"
        self._transition_counter += 1
        action_type = entry.tool or "unknown_tool" if entry.kind == "toolCall" else "request"
        action_data: Dict[str, Any] = {}
        if entry.kind == "toolCall" and entry.args:
            for key in ("filePath", "path", "query"):
                if key in entry.args:
                    action_data[key] = entry.args[key]
        return Transition(
            transition_id=tid,
            from_state=from_s.state_id,
            to_state=to_s.state_id,
            action_type=action_type,
            action_data=action_data,
            step=to_s.step,
            metadata={"entry_id": entry.id, "signature": entry.get_signature()},
        )


class ChatlogAdapter(TrajectoryAdapter):
    name = "chatlog"
    description = "a VS Code Copilot Chat export (chat-export-logs.json)"
    filenames = ("chat-export-logs.json",)

    def sniff(self, doc: Document) -> bool:
        data = doc.json_or_none()
        return isinstance(data, dict) and isinstance(data.get("prompts"), list)

    def load(self, path: Path, **options: Any) -> Trace:
        if options:
            raise TypeError(f"format {self.name!r} takes no options (got {', '.join(sorted(options))})")
        return TraceGenerator().generate(str(path))

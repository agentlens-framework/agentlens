"""Turn canonical log entries into a Trace: the one step every adapter shares.

An adapter's job ends at a list of :class:`~swe_trace_sdk.models.LogEntry` objects in
canonical form: ``kind="toolCall"``, ``tool`` a canonical tool name (``read_file``,
``replace_string_in_file``, ``create_file``, ``delete_file``, ``run_in_terminal``,
``grep_search``, ``file_search``, ``list_dir``, ...), and ``args`` with canonical keys
(``filePath``, ``oldString``, ``newString``, ``content``, ``command``, ``query``,
``startLine``, ``endLine``). :func:`build_trace` then derives every state the same way the
OpenHands and ATIF readers do, from the same helpers, so traces from different harnesses
compare like for like.

State ``state_0`` is the initial state (step 0); entry *k* (from 1) becomes ``state_k`` with
step *k*, and the last state is marked terminal. Intent stages are labelled at the end.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional

from ..intent import label_trace_intents
from ..models import LogEntry, State, Trace, Transition
from .canonical import (
    _build_observation,
    _compute_content_description,
    _compute_content_hash,
    _compute_resulting_state,
    _extract_files_touched,
    _extract_location_info,
)

__all__ = ["build_trace"]

_ACTION_DATA_KEYS = ("filePath", "path", "query", "command")


def build_trace(
    entries: List[LogEntry],
    metadata: Mapping[str, Any],
    state_metadata: Optional[Callable[[LogEntry], Dict[str, Any]]] = None,
) -> Trace:
    """Build a Trace from canonical ``entries``.

    Parameters
    ----------
    entries
        Canonical log entries, in the order the agent took them.
    metadata
        Trace-level metadata (``source_format``, ``model``, ...). Copied into ``trace.metadata``,
        with ``num_entries`` set to ``len(entries)``.
    state_metadata
        Optional function giving extra metadata for each entry's state (timestamps, tokens,
        model, ...). It is merged over the standard keys ``entry_id``, ``entry_kind`` and
        ``entry_index``.
    """
    trace = Trace()
    trace.metadata = dict(metadata)
    trace.metadata["num_entries"] = len(entries)
    if not entries:
        return trace

    initial = State(
        state_id="state_0",
        step=0,
        observation="<initial>",
        resulting_state="initial",
        metadata={"is_initial": True},
    )
    trace.add_state(initial)

    prev = initial
    last = len(entries) - 1
    for k, entry in enumerate(entries, start=1):
        state = _state_from_entry(entry, k, prev, k - 1 == last, state_metadata)
        trace.add_state(state)
        trace.add_transition(_transition(prev, state, entry, k - 1))
        prev = state

    prev.metadata["is_terminal"] = True
    label_trace_intents(trace)
    return trace


def _state_from_entry(
    entry: LogEntry,
    step: int,
    prev: State,
    is_terminal: bool,
    state_metadata: Optional[Callable[[LogEntry], Dict[str, Any]]],
) -> State:
    loc = _extract_location_info(entry)
    meta: Dict[str, Any] = {"entry_id": entry.id, "entry_kind": entry.kind, "entry_index": entry.index}
    if state_metadata is not None:
        meta.update(state_metadata(entry))
    return State(
        state_id=f"state_{step}",
        step=step,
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
        metadata=meta,
    )


def _transition(from_s: State, to_s: State, entry: LogEntry, index: int) -> Transition:
    action_type = (entry.tool or "unknown_tool") if entry.kind == "toolCall" else "request"
    action_data: Dict[str, Any] = {}
    if entry.kind == "toolCall" and entry.args:
        for key in _ACTION_DATA_KEYS:
            if key in entry.args:
                action_data[key] = entry.args[key]
    return Transition(
        transition_id=f"trans_{index}",
        from_state=from_s.state_id,
        to_state=to_s.state_id,
        action_type=action_type,
        action_data=action_data,
        step=to_s.step,
        metadata={"entry_id": entry.id, "signature": entry.get_signature()},
    )

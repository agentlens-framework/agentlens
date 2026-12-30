"""Trajectory adapters: one per harness, each turning that harness's logs into a Trace.

>>> from swe_trace_sdk import adapters, trace
>>> adapters.names()
['trace', 'atif', 'chatlog', 'openhands', 'copilot']
>>> adapters.detect("runs/task-1/events.jsonl")
'copilot'
>>> t = trace.load("runs/task-1/events.jsonl", format="auto")

Layout of this package:

- ``base``: the :class:`TrajectoryAdapter` contract and the registry (built-ins, then entry points).
- ``builder``: :func:`build_trace`, which turns canonical log entries into a trace.
- ``canonical``: the state, observation and location helpers that every reader shares.
- ``conventions``: SWE-bench container conventions (``/testbed``, conda setup) shared by readers.
- ``patches``: parsing of unified and V4A patches into per-file edits.
- One module per format: ``saved`` (trace JSON), ``atif``, ``chatlog``, ``openhands``, ``copilot``.

To support a new harness, add a module here that subclasses :class:`TrajectoryAdapter` and list
it in ``base.BUILTIN_MODULES``, or register it from your own package with :func:`register` or the
``swe_trace_sdk.adapters`` entry-point group. The rest of the SDK works on the resulting traces
and needs no change. ``README.md`` in this directory walks through adding a reader.
"""

from .base import (
    ENTRY_POINT_GROUP,
    Document,
    TrajectoryAdapter,
    adapters,
    detect,
    find_trajectories,
    get,
    names,
    register,
    unregister,
)
from .builder import build_trace

__all__ = [
    "ENTRY_POINT_GROUP",
    "Document",
    "TrajectoryAdapter",
    "adapters",
    "build_trace",
    "detect",
    "find_trajectories",
    "get",
    "names",
    "register",
    "unregister",
]

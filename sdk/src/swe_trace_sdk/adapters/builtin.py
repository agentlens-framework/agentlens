"""The built-in adapters, under the names they had before each moved to its own module.

Each harness now has one module in this package (``saved``, ``atif``, ``chatlog``, ``openhands``,
``copilot``); ``base.BUILTIN_MODULES`` lists them in detection order.
"""

from __future__ import annotations

from typing import List

from .atif import ATIFAdapter
from .base import TrajectoryAdapter
from .chatlog import ChatlogAdapter
from .openhands import OpenHandsAdapter
from .saved import SavedTraceAdapter

__all__ = ["SavedTraceAdapter", "ATIFAdapter", "ChatlogAdapter", "OpenHandsAdapter", "builtin_adapters"]


def builtin_adapters() -> List[TrajectoryAdapter]:
    """The built-in JSON-file adapters, in detection order (Copilot's is in ``copilot``)."""
    return [SavedTraceAdapter(), ATIFAdapter(), ChatlogAdapter(), OpenHandsAdapter()]

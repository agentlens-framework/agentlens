"""Moved to :mod:`swe_trace_sdk.adapters.openhands`. This name is the same module, kept for old imports."""

import sys

from .adapters import openhands as _module

sys.modules[__name__] = _module

"""Moved to :mod:`swe_trace_sdk.adapters.atif`. This name is the same module, kept for old imports."""

import sys

from .adapters import atif as _module

sys.modules[__name__] = _module

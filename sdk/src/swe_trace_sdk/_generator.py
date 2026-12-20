"""Moved: the chat-log reader to :mod:`swe_trace_sdk.adapters.chatlog`, and the rules that turn a canonical
log entry into a state to :mod:`swe_trace_sdk.adapters.canonical`. Kept for old imports."""

from .adapters import canonical as _canonical
from .adapters.chatlog import TraceGenerator

globals().update({k: v for k, v in vars(_canonical).items() if not k.startswith("__")})

__all__ = ["TraceGenerator"]

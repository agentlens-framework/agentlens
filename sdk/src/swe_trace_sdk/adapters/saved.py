"""Traces saved by the SDK (``Trace.save``) read back as they are."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

from ..models import Trace
from .base import Document, TrajectoryAdapter

__all__ = ["SavedTraceAdapter"]


class SavedTraceAdapter(TrajectoryAdapter):
    name = "trace"
    description = "a Trace JSON saved by the SDK (Trace.save)"
    filenames = ()

    def sniff(self, doc: Document) -> bool:
        data = doc.json_or_none()
        return isinstance(data, dict) and "states" in data and "transitions" in data

    def load(self, path: Path, **options: Any) -> Trace:
        if options:
            raise TypeError(f"format {self.name!r} takes no options (got {', '.join(sorted(options))})")
        from ..io import load_saved_trace

        return load_saved_trace(path)

    def find(self, directory: Path) -> List[Path]:
        return []  # saved traces have no fixed file name; load them by path

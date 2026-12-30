"""The trajectory-adapter interface and the registry of adapters.

An adapter turns one harness's trajectory files into a :class:`~swe_trace_sdk.models.Trace`.
Everything after that point (intent labelling, merging, matching, scoring) works on
traces and never needs to know which harness produced them. Supporting a new harness
therefore means writing one adapter and registering it; nothing else in the SDK changes.

An adapter declares:

- ``name``: the format name, as passed to ``trace.load(path, format=name)``;
- ``filenames``: the file names it reads, so a run folder can be searched;
- ``sniff(doc)``: whether a file is in its format (used by ``format="auto"``);
- ``load(path, **options)``: the file (or folder) as a ``Trace``.

Adapters are registered in order. Detection asks each adapter in that order and takes the
first that accepts the file, so the built-in formats are written to accept disjoint inputs.
Third-party packages can add adapters without touching this package, through the entry-point
group ``swe_trace_sdk.adapters`` (each entry point names an adapter instance, an adapter class,
or a function that returns one), or by calling :func:`register`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

from ..models import Trace

logger = logging.getLogger(__name__)

__all__ = [
    "TrajectoryAdapter",
    "Document",
    "register",
    "unregister",
    "get",
    "names",
    "adapters",
    "detect",
    "find_trajectories",
    "ENTRY_POINT_GROUP",
]

ENTRY_POINT_GROUP = "swe_trace_sdk.adapters"

PathLike = Union[str, Path]


class Document:
    """A candidate trajectory file, read lazily so detection stays cheap.

    ``head`` is the first ``HEAD_BYTES`` of the file as text. ``first_json_line()`` is the
    first non-blank line parsed as JSON (for JSON-Lines formats). ``json()`` is the whole
    file parsed as JSON; it is parsed at most once and shared by every adapter's ``sniff``.
    """

    HEAD_BYTES = 65536
    _UNSET = object()

    def __init__(self, path: PathLike) -> None:
        self.path = Path(path)
        self._head: Optional[str] = None
        self._json: Any = Document._UNSET
        self._json_error: Optional[Exception] = None
        self._first_line: Any = Document._UNSET

    @property
    def head(self) -> str:
        if self._head is None:
            with open(self.path, "rb") as fh:
                self._head = fh.read(self.HEAD_BYTES).decode("utf-8", errors="replace")
        return self._head

    def first_json_line(self) -> Any:
        """The first non-blank line parsed as JSON, or None if it is not JSON."""
        if self._first_line is Document._UNSET:
            self._first_line = None
            with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.strip():
                        try:
                            self._first_line = json.loads(line)
                        except ValueError:
                            pass
                        break
        return self._first_line

    def json(self) -> Any:
        """The whole file parsed as JSON. Raises ValueError if it is not one JSON document."""
        if self._json is Document._UNSET:
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    self._json = json.load(fh)
            except (ValueError, UnicodeDecodeError) as exc:
                self._json = None
                self._json_error = exc
        if self._json_error is not None:
            raise ValueError(f"{self.path}: not a JSON document ({self._json_error})")
        return self._json

    def json_or_none(self) -> Any:
        try:
            return self.json()
        except ValueError:
            return None


class TrajectoryAdapter:
    """Base class for trajectory adapters. Subclasses set ``name`` and implement ``sniff`` and ``load``."""

    #: Format name, as passed to ``trace.load(path, format=name)``.
    name: str = ""
    #: One-line description, shown in error messages and documentation.
    description: str = ""
    #: File names this format uses, most specific first (used to search a run folder).
    filenames: Tuple[str, ...] = ()
    #: Whether ``load`` also accepts a folder (for example a session folder).
    accepts_directories: bool = False

    def sniff(self, doc: Document) -> bool:
        """True if ``doc`` is a trajectory in this adapter's format."""
        raise NotImplementedError

    def load(self, path: Path, **options: Any) -> Trace:
        """Build a ``Trace`` from ``path``. Unknown ``options`` raise TypeError."""
        raise NotImplementedError

    def find(self, directory: Path) -> List[Path]:
        """Trajectory files of this format inside ``directory`` (sorted, verified with ``sniff``)."""
        found: List[Path] = []
        seen = set()
        for name in self.filenames:
            for p in [directory / name] + sorted(directory.rglob(name)):
                if p in seen or not p.is_file():
                    continue
                seen.add(p)
                try:
                    if self.sniff(Document(p)):
                        found.append(p)
                except OSError:
                    continue
        return found

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# The built-in adapters, one module each in this package, in detection order: the JSON-object formats
# with a distinguishing key first, then OpenHands (a JSON array), then Copilot (JSON lines). To add a
# harness to the SDK itself, add its module here; a separate package uses the entry-point group instead.
BUILTIN_MODULES: Tuple[Tuple[str, str], ...] = (
    ("saved", "SavedTraceAdapter"),
    ("atif", "ATIFAdapter"),
    ("chatlog", "ChatlogAdapter"),
    ("openhands", "OpenHandsAdapter"),
    ("copilot", "CopilotAdapter"),
)

_REGISTRY: Dict[str, TrajectoryAdapter] = {}
_LOADED = False


def _instantiate(obj: Any) -> TrajectoryAdapter:
    if isinstance(obj, TrajectoryAdapter):
        return obj
    if isinstance(obj, type) and issubclass(obj, TrajectoryAdapter):
        return obj()
    if callable(obj):
        made = obj()
        if isinstance(made, TrajectoryAdapter):
            return made
    raise TypeError(f"{obj!r} is not a TrajectoryAdapter, an adapter class, or a function returning one")


def _entry_points() -> Iterable[Any]:
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover - Python < 3.8
        return []
    eps = entry_points()
    if hasattr(eps, "select"):  # Python 3.10+
        return eps.select(group=ENTRY_POINT_GROUP)
    return eps.get(ENTRY_POINT_GROUP, [])  # Python 3.9


def _ensure_loaded() -> None:
    """Register the built-in adapters, then any installed through entry points (once)."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import importlib

    # Built-ins go first, in a fixed order, whatever was registered or imported before.
    earlier = dict(_REGISTRY)
    _REGISTRY.clear()
    for module, cls in BUILTIN_MODULES:
        adapter = getattr(importlib.import_module(f"{__package__}.{module}"), cls)()
        _REGISTRY[adapter.name] = adapter
    for name, adapter in earlier.items():
        if name in _REGISTRY:
            logger.warning("Adapter %r has the name of a built-in format; the built-in is kept", name)
        else:
            _REGISTRY[name] = adapter
    _load_entry_points()


def _load_entry_points() -> None:
    """Register adapters that installed packages declare in the ``swe_trace_sdk.adapters`` group."""
    for ep in _entry_points():
        try:
            adapter = _instantiate(ep.load())
            if adapter.name in _REGISTRY:
                logger.warning("Adapter %r from entry point %r is already registered; skipped", adapter.name, ep.name)
                continue
            _REGISTRY[adapter.name] = adapter
        except Exception as exc:  # a broken plug-in must not break the SDK
            logger.warning("Could not load trajectory adapter from entry point %r: %s", getattr(ep, "name", ep), exc)


def register(
    adapter: Union[TrajectoryAdapter, type, Callable[[], TrajectoryAdapter]], *, replace: bool = False
) -> TrajectoryAdapter:
    """Add an adapter to the registry and return it. Raises ValueError if the name is taken (unless ``replace``).

    The built-in adapters are registered first, so they keep detection priority over later additions.
    """
    _ensure_loaded()
    inst = _instantiate(adapter)
    if not inst.name:
        raise ValueError(f"{inst!r} has no name")
    if inst.name in _REGISTRY and not replace:
        raise ValueError(f"A trajectory adapter named {inst.name!r} is already registered")
    _REGISTRY[inst.name] = inst
    return inst


def unregister(name: str) -> None:
    """Remove an adapter (mainly for tests)."""
    _ensure_loaded()
    _REGISTRY.pop(name, None)


def get(name: str) -> TrajectoryAdapter:
    """The adapter for format ``name``. Raises ValueError listing the supported formats."""
    _ensure_loaded()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unsupported trajectory format: {name!r}. Supported formats: {', '.join(sorted(_REGISTRY))}"
        ) from None


def names() -> List[str]:
    """Registered format names, in detection order."""
    _ensure_loaded()
    return list(_REGISTRY)


def adapters() -> List[TrajectoryAdapter]:
    """Registered adapters, in detection order."""
    _ensure_loaded()
    return list(_REGISTRY.values())


def detect(path: PathLike) -> str:
    """The format of the trajectory at ``path`` (a file, or a folder some adapter accepts).

    Raises ValueError if no registered adapter recognises it, or if a folder holds
    trajectories of more than one format.
    """
    _ensure_loaded()
    p = Path(path)
    if p.is_dir():
        kinds = sorted({name for _, name in find_trajectories(p)})
        if len(kinds) == 1:
            return kinds[0]
        if not kinds:
            raise ValueError(f"{p}: no trajectory found (formats: {', '.join(_REGISTRY)})")
        raise ValueError(f"{p}: holds trajectories of several formats ({', '.join(kinds)}); pass a file")
    doc = Document(p)
    for adapter in _REGISTRY.values():
        try:
            if adapter.sniff(doc):
                return adapter.name
        except (OSError, UnicodeDecodeError):
            raise
        except Exception as exc:  # a sniffer must never crash detection
            logger.debug("Adapter %r could not sniff %s: %s", adapter.name, p, exc)
    raise ValueError(f"{p}: not a trajectory in any supported format ({', '.join(_REGISTRY)})")


def find_trajectories(directory: PathLike) -> List[Tuple[Path, str]]:
    """Every trajectory file under ``directory``, with its format, in adapter order then path order.

    A file is reported once, under the first adapter (in detection order) that recognises it.
    """
    _ensure_loaded()
    d = Path(directory)
    out: List[Tuple[Path, str]] = []
    claimed = set()
    for adapter in _REGISTRY.values():
        for f in adapter.find(d):
            if f not in claimed:
                claimed.add(f)
                out.append((f, adapter.name))
    return out

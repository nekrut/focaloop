"""Engine and backend registries (RFC §4.5.5).

Built-in engines/backends register at import time from ``focaloop.engines`` /
``focaloop.backends``. Third-party packages register via
``importlib.metadata`` entry points in the groups ``focaloop.engines`` and
``focaloop.backends.<category>``.

Name resolution covers aliases: ``resolve_engine("panexpr")`` returns the
registered ``expressionloop`` engine (RFC §10 decision 1).
"""

from __future__ import annotations

from importlib import metadata as importlib_metadata
import sys
from typing import Any, Callable, Iterable

from .engine import Engine
from .errors import UnknownBackendError, UnknownEngineError

# category -> name -> factory
_BACKENDS: dict[str, dict[str, Callable[[], object]]] = {}
_ENGINES: dict[str, Callable[[], Engine]] = {}
_ENGINE_ALIASES: dict[str, str] = {}

_ENTRY_POINT_GROUPS = ("focaloop.engines",)
_BACKEND_ENTRY_POINT_PREFIX = "focaloop.backends."
_ep_loaded = False


def register_engine(name: str, factory: Callable[[], Engine], *, aliases: Iterable[str] = ()) -> None:
    _ENGINES[name] = factory
    for a in aliases:
        _ENGINE_ALIASES[str(a)] = name


def register_backend(category: str, name: str, factory: Callable[[], object]) -> None:
    _BACKENDS.setdefault(category, {})[name] = factory


def _ensure_loaded() -> None:
    global _ep_loaded
    if _ep_loaded:
        return
    # Built-ins first so entry points can override/extend intentionally.
    import focaloop.backends  # noqa: F401
    import focaloop.engines  # noqa: F401
    load_entry_points()
    _ep_loaded = True


def _entry_point_factory(ep: importlib_metadata.EntryPoint) -> Callable[[], Any]:
    """Wrap an entry point as a registry factory.

    ``ep.load()`` returns the advertised object — typically a class or a
    factory function. Registering ``ep.load`` directly would make
    ``resolve_*`` return the *class*, not an instance; wrap so resolution
    produces an instantiated object. Loading is deferred to resolve time so
    one broken plugin only fails when its own name is resolved, not during
    registry initialization.
    """

    def factory() -> object:
        loaded = ep.load()
        return loaded() if callable(loaded) else loaded

    return factory


def load_entry_points(eps: importlib_metadata.EntryPoints | None = None) -> None:
    """Load third-party engines/backends from entry points.

    ``eps`` is injectable for tests: pass a synthetic ``EntryPoints`` object to
    exercise the loader without installing a package.
    """
    if eps is None:
        eps = importlib_metadata.entry_points()
        # py3.10's transitional SelectableGroups is dict-like (iterating
        # yields group names, not EntryPoints); select() exists on both
        # API shapes and returns a flat iterable of EntryPoint objects.
        eps = eps.select() if hasattr(eps, "select") else eps
    for ep in eps:
        if ep.group in _ENTRY_POINT_GROUPS:
            register_engine(ep.name, _entry_point_factory(ep))
        elif ep.group.startswith(_BACKEND_ENTRY_POINT_PREFIX):
            category = ep.group[len(_BACKEND_ENTRY_POINT_PREFIX):]
            if category:
                register_backend(category, ep.name, _entry_point_factory(ep))


def canonical_engine_name(name: str) -> str:
    """Resolve an engine name or alias to its canonical registry name."""
    _ensure_loaded()
    if name in _ENGINES:
        return name
    if name in _ENGINE_ALIASES:
        return _ENGINE_ALIASES[name]
    raise UnknownEngineError(
        f"Unknown engine {name!r}; registered: {sorted(_ENGINES)} "
        f"(aliases: {sorted(_ENGINE_ALIASES)})"
    )


def resolve_engine(name: str) -> Engine:
    canonical = canonical_engine_name(name)
    return _ENGINES[canonical]()


def resolve_backend(category: str, name: str) -> object:
    _ensure_loaded()
    impls = _BACKENDS.get(category, {})
    if name not in impls:
        raise UnknownBackendError(
            f"Unknown backend {name!r} for category {category!r}; "
            f"registered: {sorted(impls)}"
        )
    return impls[name]()


def engines() -> dict[str, Callable[[], Engine]]:
    """Registered engines as ``name -> factory`` (factories, not instances)."""
    _ensure_loaded()
    return dict(_ENGINES)


def engine_aliases() -> dict[str, str]:
    """Alias -> canonical engine name mapping."""
    _ensure_loaded()
    return dict(_ENGINE_ALIASES)


def backends(category: str | None = None) -> dict:
    """Registered backends as ``name -> factory``, optionally one category."""
    _ensure_loaded()
    if category is not None:
        return dict(_BACKENDS.get(category, {}))
    return {cat: dict(impls) for cat, impls in _BACKENDS.items()}


def _reset_for_tests() -> None:
    """Clear registries and loaded flag. Test-only; not part of the public API.

    Also evicts the builtin engine/backend packages from ``sys.modules`` so the
    next ``_ensure_loaded`` re-executes their import-time registrations — a plain
    ``import`` would otherwise be a cached no-op and the built-ins would stay
    unregistered after reset.
    """
    global _ep_loaded
    _BACKENDS.clear()
    _ENGINES.clear()
    _ENGINE_ALIASES.clear()
    _ep_loaded = False
    for mod in [
        m
        for m in sys.modules
        if m == "focaloop.engines"
        or m.startswith("focaloop.engines.")
        or m == "focaloop.backends"
        or m.startswith("focaloop.backends.")
    ]:
        del sys.modules[mod]

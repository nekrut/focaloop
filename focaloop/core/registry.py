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
import logging
import sys
import threading
from typing import Any, Callable, Iterable

from .engine import Engine
from .errors import UnknownBackendError, UnknownEngineError

_LOG = logging.getLogger("focaloop.core.registry")
_LOCK = threading.RLock()

# category -> name -> factory
_BACKENDS: dict[str, dict[str, Callable[[], object]]] = {}
_ENGINES: dict[str, Callable[[], Engine]] = {}
_ENGINE_ALIASES: dict[str, str] = {}

_ENTRY_POINT_GROUPS = ("focaloop.engines",)
_BACKEND_ENTRY_POINT_PREFIX = "focaloop.backends."
_ep_loaded = False


def _validate_non_empty(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value


def register_engine(
    name: str,
    factory: Callable[[], Engine],
    *,
    aliases: Iterable[str] = (),
    overwrite: bool = True,
) -> None:
    """Register an engine factory under ``name`` and optional CLI ``aliases``.

    Set ``overwrite=False`` for built-in defaults so programmatic registrations
    made before lazy initialization are never silently clobbered.
    """
    _validate_non_empty(name, "Engine name")
    validated_aliases: list[str] = []
    for raw_alias in aliases:
        alias = _validate_non_empty(raw_alias, f"Engine alias for {name!r}")
        if alias == name:
            raise ValueError(f"Engine {name!r} cannot declare itself as an alias")
        validated_aliases.append(alias)

    with _LOCK:
        if overwrite or name not in _ENGINES:
            _ENGINES[name] = factory
            # Canonical engine registration supersedes any stale alias under the same name.
            _ENGINE_ALIASES.pop(name, None)
        for alias in validated_aliases:
            if alias in _ENGINES:
                continue
            if overwrite or alias not in _ENGINE_ALIASES:
                _ENGINE_ALIASES[alias] = name


def register_backend(
    category: str,
    name: str,
    factory: Callable[[], object],
    *,
    overwrite: bool = True,
) -> None:
    """Register a backend factory under ``(category, name)``."""
    _validate_non_empty(category, "Backend category")
    _validate_non_empty(name, "Backend name")
    with _LOCK:
        bucket = _BACKENDS.setdefault(category, {})
        if overwrite or name not in bucket:
            bucket[name] = factory


def _ensure_loaded() -> None:
    global _ep_loaded
    with _LOCK:
        if _ep_loaded:
            return
        # Snapshot programmatic registrations made prior to lazy init so neither
        # built-in defaults nor external entry points silently clobber them.
        preexisting_engines = set(_ENGINES)
        preexisting_aliases = set(_ENGINE_ALIASES)
        preexisting_backends = {
            (cat, nm) for cat, impls in _BACKENDS.items() for nm in impls
        }
        _ep_loaded = True
        try:
            # Built-ins first (with overwrite=False) so programmatic registrations
            # win and entry points can intentionally override built-in defaults.
            import focaloop.backends  # noqa: F401
            import focaloop.engines  # noqa: F401
            load_entry_points(
                _skip_engines=preexisting_engines,
                _skip_aliases=preexisting_aliases,
                _skip_backends=preexisting_backends,
            )
        except Exception:
            _ep_loaded = False
            raise


def _entry_point_factory(ep: importlib_metadata.EntryPoint) -> Callable[[], Any]:
    """Wrap an entry point as a lazy registry factory.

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


def _loaded_object_factory(loaded: Any) -> Callable[[], Any]:
    def factory() -> object:
        return loaded() if callable(loaded) else loaded

    return factory


def load_entry_points(
    eps: importlib_metadata.EntryPoints | None = None,
    *,
    _skip_engines: set[str] | frozenset[str] = frozenset(),
    _skip_aliases: set[str] | frozenset[str] = frozenset(),
    _skip_backends: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
) -> None:
    """Load third-party engines/backends from entry points.

    ``eps`` is injectable for tests: pass a synthetic ``EntryPoints`` object to
    exercise the loader without installing a package. External engine classes
    declaring ``manifest.aliases`` have those aliases registered automatically
    while broken plugins remain isolated until their own name is resolved.
    """
    if eps is None:
        eps = importlib_metadata.entry_points()
        # py3.10's transitional SelectableGroups is dict-like (iterating
        # yields group names, not EntryPoints); select() exists on both
        # API shapes and returns a flat iterable of EntryPoint objects.
        eps = eps.select() if hasattr(eps, "select") else eps
    with _LOCK:
        for ep in eps:
            if ep.group in _ENTRY_POINT_GROUPS:
                if not isinstance(ep.name, str) or not ep.name.strip():
                    continue
                if ep.name in _skip_engines:
                    continue
                ep_aliases: tuple[str, ...] = ()
                factory: Callable[[], Any]
                try:
                    loaded = ep.load()
                    manifest = getattr(loaded, "manifest", None)
                    raw_aliases = getattr(manifest, "aliases", ()) if manifest is not None else ()
                    ep_aliases = tuple(
                        a
                        for a in raw_aliases
                        if isinstance(a, str)
                        and a.strip()
                        and a != ep.name
                        and a not in _skip_aliases
                        and a not in _ENGINES
                    )
                except Exception as exc:
                    # Keep broken third-party plugins isolated until resolved by name.
                    _LOG.debug(
                        "Deferring broken engine entry point %r during discovery: %s",
                        ep.name,
                        exc,
                    )
                    factory = _entry_point_factory(ep)
                    ep_aliases = ()
                else:
                    factory = _loaded_object_factory(loaded)
                register_engine(ep.name, factory, aliases=ep_aliases)
            elif ep.group.startswith(_BACKEND_ENTRY_POINT_PREFIX):
                category = ep.group[len(_BACKEND_ENTRY_POINT_PREFIX):]
                if not category or not isinstance(ep.name, str) or not ep.name.strip():
                    continue
                if (category, ep.name) in _skip_backends:
                    continue
                register_backend(category, ep.name, _entry_point_factory(ep))


def canonical_engine_name(name: str) -> str:
    """Resolve an engine name or alias to its canonical registry name."""
    with _LOCK:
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
    with _LOCK:
        canonical = canonical_engine_name(name)
        factory = _ENGINES[canonical]
    return factory()


def resolve_backend(category: str, name: str) -> object:
    with _LOCK:
        _ensure_loaded()
        impls = _BACKENDS.get(category, {})
        if name not in impls:
            raise UnknownBackendError(
                f"Unknown backend {name!r} for category {category!r}; "
                f"registered: {sorted(impls)}"
            )
        factory = impls[name]
    return factory()


def engines() -> dict[str, Callable[[], Engine]]:
    """Registered engines as ``name -> factory`` (factories, not instances)."""
    with _LOCK:
        _ensure_loaded()
        return dict(_ENGINES)


def engine_aliases() -> dict[str, str]:
    """Alias -> canonical engine name mapping."""
    with _LOCK:
        _ensure_loaded()
        return dict(_ENGINE_ALIASES)


def backends(category: str | None = None) -> dict:
    """Registered backends as ``name -> factory``, optionally one category."""
    with _LOCK:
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
    with _LOCK:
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

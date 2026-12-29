"""Declarative engine and backend manifest types (RFC §4.2).

Manifests are pure data declarations. In Phase 0 they carry everything the
capability-driven dispatch work (archive validation, query routing) needs:
``state_requirements`` and ``query_modes`` are keyed by **archive engine
name** — the ``engine`` string recorded in ``focaloop_state.json`` — because
that is what ``archive.py``/``ops.py`` dispatch on, and legacy names
(``panexpr``, ``malariavar``) carry different requirements and mode sets than
their canonical engines.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

ParamType = Literal["str", "int", "float", "bool", "path", "enum", "list[str]"]


@dataclass(frozen=True)
class ParamSpec:
    """One user-facing CLI parameter. Drives argparse construction only;
    Galaxy XML stays hand-authored (RFC §4.9)."""

    name: str                       # cli flag stem, e.g. "de-backend"
    type: ParamType
    required: bool = False
    default: Any = None
    choices: tuple[str, ...] = ()   # for enum
    help: str = ""


@dataclass(frozen=True)
class StateRequirement:
    """A member that must exist in a packed state archive for it to be valid."""

    member: str                     # path within state dir, e.g. "variants.parquet"
    kind: Literal["file", "parquet-table", "prefix"] = "file"
    # "prefix" = at least one member path must start with ``member``
    # (e.g. ExpressionLoop's "catalog/" directory requirement)
    schema: str | None = None       # registered schema name for parquet tables


@dataclass(frozen=True)
class ResourceRequirement:
    """Declares that an engine consumes one named reference data asset."""

    key: str                        # DATA_ASSETS key, e.g. "metaloop/silva_ssu_compact.tsv.gz"
    kind: str                       # e.g. "taxonomy-db", "marker-db", "model-weights", "panel"
    param: str                      # CLI override param, e.g. "resource-silva-ssu" (--resource-silva-ssu /path)
    default_release: str            # pinned default release/version string
    license: str                    # SPDX or LicenseRef string, surfaced in preflight + reports
    redistribution_restricted: bool = False  # NC/academic-only; informational today (all
                                   # registry assets are already external to the wheel)


@dataclass(frozen=True)
class BackendBinding:
    """Declares that an engine consumes one backend of a given category."""

    category: str                   # e.g. "de", "association"
    param: str                      # CLI param exposing the choice, e.g. "de-backend"
    default: str                    # registry name of default implementation


@dataclass(frozen=True)
class EngineManifest:
    name: str                       # canonical engine name, e.g. "expressionloop"
    version: str
    summary: str                    # one line, used in CLI help
    description: str                # long form for Galaxy help
    params: tuple[ParamSpec, ...] = ()
    # Keyed by archive engine name (meta["engine"]), not just ``name``:
    state_requirements: Mapping[str, tuple[StateRequirement, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    query_modes: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    native_deps: tuple[str, ...] = ()   # artifact keys matching prebuild_all_native_libs()
    backends: tuple[BackendBinding, ...] = ()
    resources: tuple[ResourceRequirement, ...] = ()
    aliases: tuple[str, ...] = ()   # CLI aliases, e.g. "panexpr" for expressionloop

    def __post_init__(self) -> None:
        sr_copy = {str(k): tuple(v) for k, v in self.state_requirements.items()}
        qm_copy = {str(k): tuple(v) for k, v in self.query_modes.items()}
        object.__setattr__(self, "state_requirements", MappingProxyType(sr_copy))
        object.__setattr__(self, "query_modes", MappingProxyType(qm_copy))

    def state_requirements_for(self, archive_engine: str) -> tuple[StateRequirement, ...]:
        return self.state_requirements.get(archive_engine, ())

    def query_modes_for(self, archive_engine: str) -> tuple[str, ...]:
        return self.query_modes.get(archive_engine, ())

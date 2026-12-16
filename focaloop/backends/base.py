"""Generic backend protocol (RFC §4.5.1).

Two implementation flavors share one protocol: in-process libraries (guarded
imports inside ``available()``) and external binaries/runtimes (subprocess via
``shutil.which``). ``extra_params()`` returns typed ``ParamSpec`` objects —
free-form key/value pass-throughs are explicitly rejected per maintainer
review (RFC §4.9).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from ..core.manifest import ParamSpec

if TYPE_CHECKING:  # pragma: no cover
    from ..core.context import RunContext


@dataclass(frozen=True)
class Availability:
    ok: bool
    detail: str = ""        # remediation hint when not ok


class Backend(Protocol):
    name: str               # registry key, e.g. "pydeseq2"
    version: str            # implementation version, recorded in state/audit

    def available(self, ctx: "RunContext") -> Availability:
        """Probe WITHOUT side effects: imports satisfiable / binary on PATH /
        runtime present? Mirrors focaloop/kernels.py external-kernel pattern."""
        ...

    def extra_params(self) -> tuple[ParamSpec, ...]:
        """Backend-specific tunables as TYPED ParamSpecs (merged into the CLI
        as --<category>-<param>). No free-form key=value pass-throughs."""
        ...

    def capabilities(self) -> dict[str, Any]:
        """Free-form capability flags (e.g. supports_paired, terminal_only).
        Documented per category; absence = unknown, never assumed."""
        ...


@dataclass
class UnavailableBackend:
    """Placeholder for a registered-but-unimplemented default backend.

    Exists so Phase-0 manifests referencing a default implementation name
    resolve through the registry before the real extraction lands.
    """

    category: str
    name: str
    version: str = "unimplemented"

    def available(self, ctx: "RunContext") -> Availability:
        return Availability(
            ok=False,
            detail=f"{self.name} backend for category {self.category!r} is a Phase-0 "
            "placeholder; implementation lands during engine migration.",
        )

    def extra_params(self) -> tuple[ParamSpec, ...]:
        return ()

    def capabilities(self) -> dict[str, Any]:
        return {}

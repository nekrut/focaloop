"""Built-in engine registry (RFC §4.5.5).

Imported lazily by ``focaloop.core.registry`` on first resolve — importing this
package registers all seven built-in engines with their aliases. Phase 0
engines are manifest-bearing shells (``UnmigratedEngine``), and runners migrate
per §8.
"""

from __future__ import annotations

from ..core.registry import register_engine
from .assemblyloop import AssemblyLoopEngine
from .backfillloop import BackfillLoopEngine
from .chromatinloop import ChromatinLoopEngine
from .expressionloop import ExpressionLoopEngine
from .geneloop import GeneLoopEngine
from .metaloop import MetaLoopEngine
from .variationloop import VariationLoopEngine

for _cls in (
    ExpressionLoopEngine,
    VariationLoopEngine,
    GeneLoopEngine,
    AssemblyLoopEngine,
    ChromatinLoopEngine,
    MetaLoopEngine,
    BackfillLoopEngine,
):
    register_engine(
        _cls.manifest.name,
        _cls,
        aliases=_cls.manifest.aliases,
        overwrite=False,
    )

__all__ = [
    "AssemblyLoopEngine",
    "BackfillLoopEngine",
    "ChromatinLoopEngine",
    "ExpressionLoopEngine",
    "GeneLoopEngine",
    "MetaLoopEngine",
    "VariationLoopEngine",
]

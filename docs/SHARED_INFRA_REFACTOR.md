# Shared Infrastructure Refactor: Design and Implementation Plan

**Status:** Design specification, revised 2026-12-14 after maintainer review of PR #1.
Phase 0 scaffolding (`focaloop/core`, `focaloop/engines`, `focaloop/backends`, and
`DataAssetResolver` in `focaloop/data_assets.py`) is implemented alongside this document,
while Phases 1-5 remain planned work. Review outcomes from the first round are recorded in
§10 — earlier open questions are answered there and are treated as binding.
**Audience:** Focaloop maintainers and contributors first; it is written to be self-contained
so that it can also serve as an implementation brief for whoever (human or agent) carries out
the work. It describes the current architecture, the target architecture, exact interfaces,
migration phases, and acceptance criteria. Where file paths are cited, verify against the
current source before editing — the repository evolves, and this document is a snapshot of
the 0.5.6-era layout (re-verified against `649d2da`, v0.5.6). In particular,
`focaloop/data_assets.py` (added in v0.5.4) already externalizes all third-party/NC
reference panels into a SHA-256-verified bundle; this revision builds the reference-data
design on that module rather than proposing a parallel resolver.

---

## 1. Purpose

Focaloop today is a suite of six specialized genomics engines (ExpressionLoop, VariationLoop,
GeneLoop, AssemblyLoop, ChromatinLoop, MetaLoop) plus auxiliary tools (ChromAlign, Query,
bait, steer, PanExpr, MalariaVar). They share a persistence/streaming substrate but **not** a
real execution architecture: each engine is a large hand-written runner function, methods
(e.g. PyDESeq2 for differential expression) are hard-coded imports inside those runners, and
cross-cutting dispatch (CLI wiring, query routing, archive validation) is done with string
switches over engine names scattered across several modules.

This document specifies a refactor that introduces genuine shared infrastructure with three
concrete goals:

1. **Adding a new engine** is a matter of implementing a documented interface and registering
   it — no edits to `cli.py`, `ops.py`, or `archive.py` dispatch logic.
2. **Substituting any component inside an engine** — a statistical method, an association
   model, an external runtime — is a configuration choice resolved through a plugin registry,
   not a code fork. The motivating example is edgeR instead of PyDESeq2 for differential
   expression, but the design is deliberately method-agnostic.
3. **Substituting reference data** — the external data assets engines resolve through
   `focaloop/data_assets.py` (MetaLoop compact panels, the AssemblyLoop hallmark sketch,
   and any future assets) plus references resolved ad hoc per engine (clade weight packs in
   GeneLoop, ortholog catalogs in ExpressionLoop, drug-resistance panels in MalariaVar) — is
   likewise a configuration choice, with provenance, licensing, and version identity tracked
   as first-class metadata.

The refactor must be **behavior-preserving** for existing engines: golden-output regression
tests gate every phase.

---

## 2. Current-state facts (verify before editing)

These are the load-bearing facts about the existing codebase. When a fact conflicts with the
source, the source wins — note the discrepancy in the implementation log.

### 2.1 Entry points and dispatch

- Single console script `focaloop = "focaloop.cli:main"` (`pyproject.toml`).
- `focaloop/cli.py` (~1500 lines) hand-writes one argparse subparser per command and dispatches
  to runner functions. Engine commands: `expressionloop`, `variationloop`, `geneloop`,
  `assemblyloop`, `chromatinloop`, `metaloop`, plus `chrom-align`, `query`, `bait`, `steer`,
  `fetch-data`, and the dedicated `panexpr` / `malariavar` commands — confirmed by upstream
  review as legacy aliases for `expressionloop`/`variationloop` (see §10). `validate`/`run`
  serve the frozen legacy blueprint path — do not touch them.
- `focaloop/cli.py` contains a `_call_supported` helper that filters kwargs against a runner's
  signature via `inspect.signature`. The helper exists because every runner currently exposes
  a different hand-written signature — there is no shared configuration contract for it to
  target.
- `focaloop/galaxy_runners.py` contains dedicated runners for PanExpr and MalariaVar that
  overlap heavily with `focaloop/runners_expression.py` and `focaloop/runners_variation.py`.

### 2.2 Runners

- `focaloop/runners_expression.py` (~2900 lines): ExpressionLoop. Imports implementation
  modules from `focaloop/panexpr/` (catalog, streamer, tournament, state). Hard-wires
  **PyDESeq2** for differential expression.
- `focaloop/runners_variation.py` (~4500 lines): VariationLoop with multiple modes
  (`auto`, `focused_cram`, `wgs_stream`, `diploid_wgs`, `logan_unitigs`). Its `pf3d7`
  surveillance path delegates into `focaloop/malariavar/` modules.
- `focaloop/runners_geneloop.py`, `focaloop/runners_assemblyloop.py`,
  `focaloop/chromatinloop/runner.py`, `focaloop/metaloop/runner.py`: each a specialized
  staged pipeline with its own input schema, mode resolution, outputs, and reporting.
- External-binary coupling keeps growing without a declaration mechanism: v0.5.6 reworked
  AssemblyLoop's Stage-4 gap closing (`focaloop/assemblyloop/zoom.py`) to shell out to
  `minimap2 -f 25 --secondary=no` and `seqkit`, probing via `shutil.which` — the same
  available()-probe pattern `focaloop preflight` (§4.10) exists to centralize.

### 2.3 Shared substrate that already exists (keep, do not rewrite)

- `focaloop/state.py` — `FocaloopStateStore`: typed Arrow/Parquet tables, schema registry,
  atomic writes.
- `focaloop/archive.py` — deterministic `.tar.zst` state bundles, SHA-256 manifests, safe
  extraction. **Problem:** engine-specific required-member validation is a hard-coded
  per-engine switch covering only some engines (`panexpr`/`expressionloop`, `variationloop`,
  `malariavar`, legacy blueprint layouts). New engines get no validation unless someone edits
  this function.
- `focaloop/ops.py` — `run_query` dispatches on the engine **string**: `assemblyloop` has a
  dedicated path; `panexpr`/`expressionloop`/`malariavar`/`variationloop`/`chromatinloop`/
  `metaloop` share `run_warm_engine_query`; `geneloop` is explicitly rejected. Adding an
  engine requires editing this switch.
- `focaloop/_native_cache.py` + `scripts/build_native.py` — native artifact compilation,
  cache keys, locking, verification. Keep as-is; the refactor only needs engines to *declare*
  their native dependencies.
- `focaloop/data_assets.py` (new in v0.5.4) + `focaloop fetch-data` — external reference data
  registry (`DATA_ASSETS` table of `DataAssetSpec(key, group, filename, size_bytes, sha256,
  license)`), layered resolution (`FOCALOOP_DATA_DIR` → XDG/cache dirs → sys.prefix/CVMFS →
  legacy in-package paths → verified GitHub-release download), and
  `list_data_assets_status()` reporting. **This is the reference-data substrate; the refactor
  extends it (user overrides with mandatory identity metadata, resolved-identity recording in
  state and the query ledger) rather than replacing it.**
- `focaloop/kernels.py` — built-in NumPy k-mer kernels plus external-aligner placeholders
  that are unavailable unless adapters/binaries exist. This is a proto-plugin pattern that
  the refactor generalizes.

### 2.4 Streaming duplication (the biggest hidden cost)

Multiple modules independently implement byte-budgeted / range-request / prefetch streaming:

- `focaloop/streamer.py` (generic blueprint path)
- `focaloop/panexpr/streamer.py` (~870 lines: local gzip, HTTP range requests, paired reads)
- `focaloop/malariavar/streamer.py` (~1290 lines: ODP xsra, staged ODP archives, ENA FASTQ,
  Sanger CRAM, prefetching, byte accounting)
- plus per-engine inline streaming logic in assembly/meta/chromatin runners.

These share concepts (byte budgets, range caching, source validation) but not code, so any
fix or hardening (e.g. SSRF validation, retry policy) has to be replicated across each copy.

### 2.5 Distribution surfaces that constrain the refactor

- `pyproject.toml`: dependencies, `engines` extra, console script, package data.
- `tools/focaloop/*.xml`: eight hand-written Galaxy XML wrappers with a shared macro
  (`macros.xml`) pinning version and container image.
- `packaging/bioconda/meta.yaml`, `container/Dockerfile`: heavy dependency stack.
- `.github/workflows/ci-release.yml`: tests + Galaxy XML validation gate releases.

### 2.6 Reference data is now externalized, but not yet declarative or substitutable

- v0.5.4 moved every third-party/NC reference panel (SILVA/UNITE/GTDB bridge, CARD-ARGNorm,
  VFDB, species markers, host-depletion sketches, the AssemblyLoop hallmark sketch) out of
  the package, wheel, and git tree into the external SHA-256-verified bundle
  `focaloop-data-v0.5.4.tar.zst`, resolved by `focaloop/data_assets.py` through
  `FOCALOOP_DATA_DIR` → cache → sys.prefix/CVMFS → legacy in-package → download. The earlier
  licensing-exposure concern is resolved upstream: package artifacts now carry zero non-MIT
  data files, and `DATA_LICENSES.md` documents every bundle member with hash, provenance,
  and license. A split per-engine Bioconda recipe accompanies the split.
- What remains unaddressed — this is the residual scope of the resource design (§4.5.4):
  - **No user-override path.** There is no supported way to substitute a different database
    release, custom panel, or institutionally approved version except staging a look-alike
    under `FOCALOOP_DATA_DIR`, which is invisible to the audit trail.
  - **Resolved identity is not recorded.** `focaloop_state.json` and the query ledger do not
    capture which asset key/release/hash satisfied a run, so a cohort analyzed against one
    database release and re-queried against another drifts silently.
  - **Engine consumption is still ad hoc.** GeneLoop clade weight packs, ExpressionLoop
    ortholog catalogs, and MalariaVar Pf3D7 panels resolve through per-engine paths
    (NCBI/CVMFS/download-on-first-use) rather than the shared `DATA_ASSETS` registry.

### 2.7 The frozen blueprint path

- Blueprint path (`focaloop/engine.py`, `focaloop/blueprint.py`) is a **frozen legacy
  prototype**. The refactor must not route production engines through it, and must not break
  `focaloop validate`/`focaloop run` for legacy users.

---

## 3. Goals and non-goals

### Goals

- **G1.** Engines are self-describing plugins discovered through a registry. Adding an engine
  requires zero edits outside the engine's own package and one registration line.
- **G2.** Substitutable components where a clean scientific seam exists — statistical
  methods (such as DE and association models) and external runtimes — are resolved through
  typed backend registries with a declared default per engine, selectable at the CLI/Galaxy
  layer. The framework is generic, and individual categories are added using one repeatable
  template (§4.5) rather than bespoke one-off plumbing per component type.
- **G2b.** Reference data resources (databases, panels, weight packs, catalogs) are declared
  dependencies resolved through an extended `focaloop/data_assets.py` — user override →
  staged/mounted data → verified download — and their identity, version, license, and hash
  are recorded in state and the audit ledger exactly like method backends.
- **G3.** Streaming sources are unified into one package with shared byte accounting, retries,
  caching, and validation; engines declare which sources they accept.
- **G4.** State archive validation and query dispatch become capability-driven: each engine
  declares its required state members and query handlers; `archive.py` and `ops.py` contain
  no per-engine conditionals.
- **G5.** CLI parser construction is generated from engine manifests; hand-written argparse
  per engine disappears.
- **G6.** Behavior preservation: byte-identical outputs for canonical fixtures of existing
  engines (modulo documented metadata additions).
- **G7.** Third-party plugins: the registry supports `importlib.metadata` entry points so
  external packages can add engines/backends without forking focaloop.

### Non-goals

- Rewriting engine science. The refactor moves orchestration, not algorithms.
- Reviving the blueprint path as a production API. It stays frozen.
- A workflow-composition system (no .ga/CWL/Nextflow generation). Engines remain monolithic
  units; composition stays a Galaxy-level concern.
- Perfect deduplication. Where two engines genuinely differ, duplication is acceptable; the
  refactor targets the *accidental* duplication and the missing seams.

---

## 4. Target architecture

### 4.1 Layer overview

```
┌─────────────────────────────────────────────────────────────┐
│ Surfaces: CLI (generated) · Galaxy XML (hand-authored)      │
├─────────────────────────────────────────────────────────────┤
│ focaloop.core.registry — engine/backend discovery            │
├─────────────────────────────────────────────────────────────┤
│ focaloop.core.engine — Engine protocol, lifecycle template   │
│ focaloop.core.manifest — EngineManifest, ParamSpec           │
│ focaloop.core.context — RunContext (services bundle)         │
├─────────────────────────────────────────────────────────────┤
│ Shared services (existing, lightly extended):                │
│   state.py · archive.py · reporting · holdouts · references  │
│   _native_cache.py · ops.py (query core)                     │
├─────────────────────────────────────────────────────────────┤
│ focaloop.streaming — unified read sources + byte accounting  │
├─────────────────────────────────────────────────────────────┤
│ focaloop.backends — substitutable component plugins          │
│   de/ · association/ · external tools                        │
│ focaloop.data_assets — external reference data registry      │
│   (existing; extended with user overrides + identity capture)│
├─────────────────────────────────────────────────────────────┤
│ focaloop.engines.<name> — thin per-engine orchestration      │
│   (existing domain logic moved here unchanged)               │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Core types (`focaloop/core/manifest.py`)

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal

ParamType = Literal["str", "int", "float", "bool", "path", "enum", "list[str]"]

@dataclass(frozen=True)
class ParamSpec:
    """One user-facing CLI parameter. Drives argparse construction only;
    Galaxy XML stays hand-authored (see §4.9)."""
    name: str                      # cli flag stem, e.g. "de-backend"
    type: ParamType
    required: bool = False
    default: Any = None
    choices: tuple[str, ...] = ()  # for enum
    help: str = ""

@dataclass(frozen=True)
class StateRequirement:
    """A member that must exist in a packed state archive for it to be valid."""
    member: str                    # path within state dir, e.g. "focaloop_state.json"
    kind: Literal["file", "parquet-table"] = "file"
    schema: str | None = None      # registered schema name for parquet tables

@dataclass(frozen=True)
class EngineManifest:
    name: str                      # canonical engine id, e.g. "expressionloop"
    version: str
    summary: str                   # one line, used in CLI help + Galaxy description
    description: str               # long form for Galaxy help
    params: tuple[ParamSpec, ...]
    state_requirements: tuple[StateRequirement, ...]
    query_modes: tuple[str, ...] = ()   # e.g. ("contrast", "population"); empty = not queryable
    native_deps: tuple[str, ...] = ()   # artifact names for scripts/build_native.py
    backends: tuple[BackendBinding, ...] = ()  # see 4.5
    resources: tuple[ResourceRequirement, ...] = ()  # see 4.5.4
    aliases: tuple[str, ...] = ()  # confirmed aliases: expressionloop ⊃ "panexpr",
                                   # variationloop ⊃ "malariavar" (see §10)

@dataclass(frozen=True)
class ResourceRequirement:
    """Declares that an engine consumes one named reference data asset."""
    key: str                       # DATA_ASSETS key, e.g. "metaloop/silva_ssu_compact.tsv.gz"
    kind: str                      # e.g. "taxonomy-db", "marker-db", "model-weights", "panel"
    param: str                     # CLI override param, e.g. "resource-card" (--resource-card /path)
    default_release: str           # pinned default release/version string
    license: str                   # SPDX or LicenseRef string, surfaced in preflight + reports
    redistribution_restricted: bool = False  # NC/academic-only; informational today (all
                                   # registry assets are already external to the wheel)

@dataclass(frozen=True)
class BackendBinding:
    """Declares that an engine consumes one backend of a given category."""
    category: str                  # e.g. "de", "association"
    param: str                     # CLI param exposing the choice, e.g. "de-backend"
    default: str                   # registry name of default implementation
```

### 4.3 Engine protocol and lifecycle (`focaloop/core/engine.py`)

```python
from typing import Protocol, Mapping, Callable

class Engine(Protocol):
    manifest: EngineManifest

    def validate_inputs(self, config: "EngineConfig", ctx: "RunContext") -> None:
        """Raise ConfigError with actionable message on bad input combinations."""

    def run(self, config: "EngineConfig", ctx: "RunContext") -> "RunResult":
        """Execute the full pipeline. MUST NOT parse argv or exit the process."""

    def query(self, mode: str, state_dir: Path, ctx: "RunContext", **kw) -> "QueryResult":
        """Handle one warm-state query mode. Only called for manifest.query_modes."""

    def preflight(self, ctx: "RunContext") -> list[str]:
        """Return list of missing native deps / external tools / reference data."""
```

`EngineConfig` is a typed namespace produced by the CLI layer from the manifest — a simple
`types.SimpleNamespace` subclass with `__getitem__` access, so engines migrated from argparse
keep working with minimal edits.

`RunResult` carries: output paths (typed roles: `de_table`, `report_html`, `state_archive`,
etc.), state directory path, telemetry summary, and the resolved backend identities actually
used (see §4.5 — critical for the audit chain).

### 4.4 RunContext (`focaloop/core/context.py`)

A services bundle constructed once per invocation:

```python
@dataclass
class RunContext:
    workdir: Path
    state_store: FocaloopStateStore        # existing focaloop/state.py
    native: NativeCache                    # existing _native_cache.py wrapper
    holdouts: HoldoutPlanner               # extracted shared holdout partitioning logic
    references: ReferenceResolver          # existing NCBI/CVMFS resolution, unified
    telemetry: TelemetryWriter             # wraps existing telemetry table helpers
    report: ReportBuilder                  # wraps existing HTML report helpers
    byte_budget: ByteBudget                # from streaming layer, §4.6
    data_assets: DataAssetResolver         # extended data_assets.py resolver, §4.5.4
    threads: int
    log: logging.Logger
```

The point is **constructor injection**: engines receive services rather than importing
singletons, which is what makes backend substitution and testing possible.

### 4.5 The substitution framework: components and reference data

This section is the heart of the design. It is deliberately **generic**: the edgeR/PyDESeq2
case is one instance, not the shape of the system. Two families of things get substituted —
*component backends* (methods and tools) and *reference data resources* (databases, panels,
weights) — and they share most machinery: a registry, an availability/probe protocol,
declared defaults, user override at the surface layer, and mandatory provenance recording.

#### 4.5.1 Generic backend protocol (`focaloop/backends/base.py`)

Every substitutable component, whatever its category, implements:

```python
class Backend(Protocol):
    name: str                       # registry key, e.g. "pydeseq2", "edger", "maaslin3", "ancombc"
    version: str                    # implementation version, recorded in state/audit

    def available(self, ctx: RunContext) -> "Availability":
        """Probe WITHOUT side effects: are imports satisfiable / is the binary on PATH /
        is the runtime (Rscript, java) present? Returns ok: bool + detail: str (remediation
        hint when not ok). Mirrors the existing external-kernel available() pattern in
        focaloop/kernels.py, generalized."""

    def extra_params(self) -> tuple[ParamSpec, ...]:
        """Backend-specific tunables as TYPED ParamSpecs, merged into the CLI
        namespace as --<category>-<param> flags. Free-form key=value pass-throughs
        (--<category>-backend-opt) are explicitly rejected: the Galaxy surface can
        only express typed parameters (see §4.9)."""

    def capabilities(self) -> dict:
        """Free-form capability flags the engine may inspect (e.g. supports_paired=True,
        produces_vcf=True). Documented per category; absence = unknown, never assumed."""
```

Two implementation flavors, one protocol:

- **In-process libraries** (PyDESeq2, statsmodels): import guarded inside `available()` so
  missing optional deps degrade to "unavailable" rather than ImportError at startup.
- **External executables** (Rscript+edgeR, Rscript+ANCOM-BC, external runtimes): thin subprocess
  adapters in `focaloop/backends/ext/` sharing one `SubprocessRunner` — command construction,
  streaming stdout/stderr to telemetry, timeout, version capture via `--version` probe,
  resource limits. Currently these invocations are inline strings scattered through runners;
  the adapter is where they become inspectable, versioned, and swappable.

#### 4.5.2 Category contracts — the repeatable template

A *category* is a seam in the science: a point where an engine delegates a well-defined
transformation. Defining a category is always the same four artifacts:

1. **A typed input contract** — what the engine hands over (dataframes, file paths, stream
   handles), in a form independent of any implementation.
2. **A typed output contract** — the mandatory schema every implementation must produce.
   This is what keeps downstream reporting, holdout concordance, and the query ledger
   backend-agnostic. Backend-specific richness goes into a free-form metadata dict, never
   into the contract columns.
3. **A default implementation** — extracted verbatim from whatever the engine does today
   (behavior preservation is measured against it).
4. **A conformance test harness** — synthetic fixture + schema validation that every
   registered implementation must pass, plus semantic-tolerance guidance (methods
   legitimately differ; contract tests assert schema and sanity, not numerical equality).

Initial categories to define in this refactor — chosen because the seam already exists in
the code, not by speculation, and narrowed by maintainer review:

| category      | engines using it            | default (extracted as-is)      | plausible substitutions users will ask for      |
|---------------|-----------------------------|--------------------------------|-------------------------------------------------|
| `de`          | expressionloop, chromatinloop | PyDESeq2                     | edgeR, limma-voom                               |
| `association` | metaloop                    | MaAsLin-style statsmodels      | ANCOM-BC, ALDEx2                                |

Two categories considered in the first draft were dropped or reframed by review:

- **`peak-caller` — dropped entirely.** ChromatinLoop's internal caller operates zero-BAM
  on streamed intervals, whereas MACS3 requires materializing full BAM/BED files; the
  contract cannot capture that difference and the internal caller is part of the engine's
  scientific identity. No category is created.
- **`aligner` — not a user-facing flag.** ExpressionLoop's aligner is selected empirically
  per cohort by the Stage-1 tournament, not statically configured. If an aligner category
  is ever created, it registers tournament *candidates* the engine scores and selects
  among — it does not expose a `--aligner-backend` override. Deferred until a real
  substitution demand exists.

**Anti-abstraction rule (binding):** no other categories in the first pass. A new category
is created only when a real substitution demand exists for a real user, and it must be
proposed using the four-artifact template above. Abstracting every component speculatively,
ahead of demonstrated demand, is a common failure mode of extensibility refactors — the
framework should earn each seam.

#### 4.5.3 The DE category, fully specified (worked example)

The `de` category is defined here in full because it is the proof-of-substitution target;
other categories follow the template without needing this much prose.

**Critical correction from review — DE is not a fit-once-at-the-end seam.** ExpressionLoop
uses per-gene dispersion and boundary uncertainty *inside* the adaptive loop (wave stopping
depends on them), and Stage-5 Zoom (`refit_genes_with_depth_offsets` in
`focaloop/panexpr/solver.py`) refits zoomed genes using Pass-1 dispersions, per-gene
`log(zoom_depth / global_depth)` offsets, and Cook's outlier replacement parity. (Zoom is
opt-in since v0.5.5 — `--zoom` flag, off by default — but remains fully supported when
enabled.) A plain `fit(counts, design) -> table` contract would silently strip all of that.
The category therefore has two capability tiers:

- **Tier A — full integration.** The backend supplies dispersions and Cook's distances for
  in-loop wave decisions, and implements offset-aware zoom refitting (Pass-1 dispersions +
  per-gene depth offsets). Only this tier preserves all engine behavior.
- **Tier B — terminal-only fit.** The backend declares `capabilities() = {"terminal_only":
  True}`. When a Tier-B backend is selected, the engine enforces full-depth mode
  (`adaptive_stop=False`, no Stage-5 zoom) *at CLI validation time* — the user is told
  up-front that a non-native DE backend forfeits the adaptive budget, not after hours of
  streaming.

```python
class DEBackend(Backend, Protocol):
    def fit(self,
            counts: "pd.DataFrame",      # genes x samples integer counts
            design: "DesignSpec",        # typed design: column, contrast, covariates
            ctx: RunContext) -> "DEResult": ...

    # Tier-A only (not required for terminal-only backends):
    def dispersions(self, ctx: RunContext) -> "pd.Series":
        """Per-gene dispersion estimates used by wave stopping."""
    def refit_with_depth_offsets(self,
            genes: list[str], offsets: "pd.Series",
            ctx: RunContext) -> "DEResult":
        """Zoom refit: Pass-1 dispersions + per-gene log(zoom/global depth) offsets
        + Cook's outlier replacement parity."""

@dataclass
class DEResult:
    table: "pd.DataFrame"           # REQUIRED columns: gene, log2fc, lfc_se, stat, pvalue, padj
    backend_metadata: dict          # free-form: dispersion method, fit type, R/pkg versions
```

Reference implementations to ship:

- `pydeseq2` — thin extraction of the existing inline PyDESeq2 calls in
  `runners_expression.py`. Tier A; default; behavior-preservation is measured against it.
- `edger` — proof-of-substitution implementation, **Tier B first**: subprocess Rscript with
  a small bundled R script, NOT rpy2; `available()` reports missing Rscript/edgeR with a
  remediation hint; selecting it forces full-depth mode per the Tier-B rule. Promoting it
  to Tier A later means implementing dispersion hand-off and offset-aware refitting, which
  is possible but not assumed. edgeR's quasi-likelihood pipeline (`glmQLFit`) is the
  sensible default mode; `edger-mode = qlf|lrt` is exposed as a typed extra param
  (`--de-edger-mode`).

**R dependency policy (decided by review, binding):** `r-base` + `bioconductor-edger` stay
strictly opt-in/external — never added to the default Bioconda recipe, container image, or
`engines` extra. The `edger` backend ships code only and reports itself unavailable until
the user provides an Rscript+edgeR environment.

#### 4.5.4 Reference data assets (`focaloop/data_assets.py`, extended)

v0.5.4 already solved the *distribution* problem this section originally targeted: all
third-party/NC panels live in the external SHA-256-verified bundle resolved by
`focaloop/data_assets.py` (`DATA_ASSETS` spec table → `resolve_data_asset()` →
`FOCALOOP_DATA_DIR` → XDG/cache → sys.prefix/CVMFS → legacy in-package → verified
download). **The refactor does not introduce a parallel `focaloop/resources/` package.**
It extends `data_assets.py` with the two things it currently lacks — declared engine
consumption with user overrides, and resolved-identity recording — per maintainer review.

Engines declare `ResourceRequirement`s in their manifests (§4.2) and receive resolved
assets through `ctx.data_assets`, a thin facade over `data_assets.resolve_data_asset()`:

```python
class DataAssetResolver:
    """Facade over focaloop/data_assets.py adding per-run overrides and identity capture."""
    def resolve(self, key: str,
                override: "AssetOverride | None" = None) -> "ResolvedAsset": ...

@dataclass(frozen=True)
class AssetOverride:
    path: Path
    release: str                   # REQUIRED user-supplied version/release identity
    note: str = ""                 # free-form user annotation (e.g. internal ticket)

@dataclass(frozen=True)
class ResolvedAsset:
    key: str
    path: Path
    release: str                   # DataAssetSpec release/pin, or override-supplied identity
    sha256: str                    # spec hash for registry assets; file hash for overrides
    license: str                   # spec license, or "user-supplied" for overrides
    provenance: str                # "user-override" | "env-dir" | "cache" | "prefix/cvmfs"
                                 # | "legacy-package" | "download"
```

**Resolution chain** — the existing `data_assets.py` chain is preserved verbatim; the only
new tier sits in front of it:

1. **User override** — `--resource-<key> /path --resource-<key>-release <id>` per declared
   `ResourceRequirement`, plus a global `--resource-file overrides.yaml` for bulk
   substitution (institutional mirrors, custom panels). **Overrides MUST carry
   user-supplied release/identity metadata**; the resolver refuses anonymous overrides
   because unlabeled data silently corrupts the audit trail. The substituted file is
   SHA-256'd at resolve time and that hash — not a registry expectation — is what the
   audit ledger records.
2. **Existing `data_assets.py` chain unchanged:** `FOCALOOP_DATA_DIR` → user data/cache
   dirs → sys.prefix/container/CVMFS → legacy in-package → hash-verified download
   (`focaloop fetch-data`). Registry assets continue to be verified against
   `DataAssetSpec.sha256` at every tier.

**Provenance rules (uniform with backends):** the resolved identity of every asset —
key, release, hash, license, provenance — is written into `focaloop_state.json` and the
query ledger. Queries chaining across archives record asset-identity transitions, so a
cohort analyzed against CARD 3.2.x and re-queried against 3.3.y is explicit lineage, not
silent drift. This directly addresses the mutable-upstream problem the field knows well
(versionless database URLs causing silent rerun divergence).

**Registry:** `DATA_ASSETS` in `data_assets.py` remains the single machine-readable spec
table (key/group/filename/size/sha256/license per asset); engine-specific references not
yet in it (GeneLoop clade weight packs, ExpressionLoop ortholog catalogs, MalariaVar
panels) are added as `DataAssetSpec` entries during each engine's migration rather than
given a second registry. `DATA_LICENSES.md` stays the human document — a CI check enforces
that every `DATA_ASSETS` entry appears there with matching hash and license (they already
agree today; the check prevents drift).

#### 4.5.5 Registry core (`focaloop/core/registry.py`)

```python
# category → name → factory
_BACKENDS: dict[str, dict[str, Callable[[], object]]] = {}
_ENGINES: dict[str, Callable[[], Engine]] = {}

def register_backend(category: str, name: str, factory): ...
def register_engine(name: str, factory): ...
def resolve_engine(name: str) -> Engine: ...
def resolve_backend(category: str, name: str) -> object: ...

def load_entry_points() -> None:
    """importlib.metadata entry_points(group='focaloop.engines' / 'focaloop.backends.<cat>')"""
```

Built-in engines/backends register at import time from `focaloop/engines/__init__.py` and
`focaloop/backends/__init__.py`. Third-party ones come through entry points:

```toml
# in a third-party package's pyproject.toml
[project.entry-points."focaloop.engines"]
myengine = "mypkg.engine:MyEngine"

[project.entry-points."focaloop.backends.de"]
edger = "focaloop_edgeR.backend:EdgeRBackend"
```

**Audit-chain rule (applies to ALL substitutions — backends and resources alike):** the
resolved identity of every substituted component — backend `name`/`version`/metadata-hash,
resource key/release/hash/provenance — MUST be written into `focaloop_state.json` and the
hypothesis/query ledger. Queries that chain across archives must record identity
transitions, so a user who re-runs discovery with edgeR after PyDESeq2, or re-queries a
cohort built against a different database release, gets an explicit lineage entry rather
than silent method or data mixing. Implement this in the query core (`ops.py`), not
per-engine.

### 4.6 Unified streaming (`focaloop/streaming/`)

Consolidate the four+ existing streamers behind one interface:

```python
class ReadSource(Protocol):
    """A byte-budgeted read provider. All implementations share accounting/validation."""
    def open(self) -> None: ...
    def read_batch(self, max_bytes: int) -> ReadBatch: ...   # reads + consumed byte count
    def bytes_consumed(self) -> int: ...
    def exhausted(self) -> bool: ...
    def close(self) -> None: ...

class ReadBatch(NamedTuple):
    records: list[ReadRecord]      # typed: name, seq, qual, mate info
    network_bytes: int             # NEW bytes fetched from network this batch
    local_bytes: int
```

Implementations (migrated, not rewritten — move existing logic into these classes):

- `LocalGzipSource` — from `panexpr/streamer.py` stateful gzip decoding.
- `HttpRangeSource` — from `panexpr/streamer.py` HTTP 206 range requests + cache.
- `XsraSource` / `OdpArchiveSource` / `EnaFastqSource` / `SangerCramSource` — from
  `malariavar/streamer.py`.
- `IndexedCramSource` — region-sliced CRAM.
- `LoganUnitigSource` — S3 unitig streaming where used.

Shared cross-cutting behavior lives in a `SourceBase` helper: retry/backoff policy, byte
accounting, URL safety validation (the SSRF checks currently in `streamer.py`), prefetch
windows. Engines declare accepted source kinds in their manifest params; the CLI/config
layer constructs sources through a `build_source(uri, hints) -> ReadSource` factory, so a
new transport (e.g. a future cloud-native format) is added once and becomes available to
every engine.

**Migration caveat:** the engine streamers have subtly different record semantics (paired-end
interleaving in panexpr, per-sample cohort accounting in malariavar). Do not force semantic
unification — unify the *transport and accounting* layer, and let each engine keep a thin
adapter from `ReadRecord` to its internal representation. Semantic unification is a separate
research decision, explicitly out of scope.

### 4.7 Capability-driven archive validation and query dispatch

Replace the per-engine switches:

- `archive.py` gains a lookup: `requirements = resolve_engine(engine_name).manifest.state_requirements`.
  The existing hard-coded per-engine checks move into the respective engine manifests verbatim
  (behavior preservation). Engines unknown to the registry fall back to the current generic
  behavior (manifest + state json present) — do not tighten this silently.
- `ops.py` `run_query` becomes:

```python
engine = resolve_engine(eng)                    # registry, incl. aliases
if mode not in engine.manifest.query_modes:
    raise QueryUnsupported(f"{eng} does not support query mode {mode!r}; "
                           f"supported: {engine.manifest.query_modes or 'none'}")
return engine.query(mode, state_dir, ctx, **kw)
```

AssemblyLoop's specialized curation path becomes its `query()` implementation; the shared
warm-engine logic moves to a reusable `WarmQueryHelper` in `focaloop/core/warmquery.py` that
expression/variation/chromatin/meta engines call from their own `query()` methods with their
engine-specific parameters. The geneloop rejection becomes declarative: empty `query_modes`.

### 4.8 Generated CLI (`focaloop/cli.py` rewrite)

```python
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="focaloop")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, factory in sorted(registry.engines().items()):
        engine = factory()
        m = engine.manifest
        p = sub.add_parser(name, help=m.summary)
        for spec in m.params:
            add_argument_from_spec(p, spec)     # type/choices/default mapping table
        p.set_defaults(_engine=engine)
    # static commands kept verbatim: validate, run, query, bait, steer, fetch-data, version
```

Dispatch: `engine.validate_inputs(cfg, ctx)` → `engine.run(cfg, ctx)` → write outputs/state.
The `_call_supported` signature-filtering shim is no longer needed; config construction is
manifest-driven.

The dedicated `panexpr`/`malariavar` commands are **confirmed legacy aliases** (review
point 1, §10): they are registered as aliases on the `expressionloop`/`variationloop`
manifests, so `focaloop panexpr …` and `focaloop malariavar …` keep working and produce
identical parses without duplicated argparse blocks.

### 4.9 Galaxy wrappers

The eight existing wrappers stay **hand-authored, permanently** — this is a review decision,
not a phase-1 limitation. Flat `ParamSpec`s cannot represent the wrappers' nested
`<conditional>` radio trees, collection types, and data-table selectors, and free-form
`--<category>-backend-opt key=value` pass-throughs are rejected on the Galaxy surface
altogether. Consequences for the rest of the design:

- `ParamSpec` carries no Galaxy-specific metadata (dropped `galaxy_label`/`advanced` fields).
- Backend-specific tunables (`extra_params()`) are typed `ParamSpec`s only; whichever of them
  are worth exposing in Galaxy are added to the relevant XML by hand as real typed params.
- New user-facing params (e.g. `--de-backend`, `--resource-<key>` overrides) appear in Galaxy
  only when someone hand-authors them into the XML — a deliberate gate, so the XML author
  decides placement inside the conditional structure. The existing XML-validation CI
  remains the enforcement point; a manifest↔XML consistency linter is optional follow-on
  tooling, not part of this refactor.

### 4.10 Native dependencies

Engines declare `native_deps` in their manifests. Two uses:

- `focaloop preflight` (new static command) iterates registered engines (or `--engine X`) and
  reports missing native artifacts/external tools using each engine's `preflight()`.
- `scripts/build_native.py` gains `--engine` filtering so container/conda builds can compile
  only what a distribution needs. Default remains building everything.

---

## 5. Reference migration: ExpressionLoop (pilot engine)

ExpressionLoop is the pilot because it already demonstrates both target problems: it reuses
PanExpr modules (code-sharing works informally) and hard-wires PyDESeq2 (the substitution
motivator).

Step-by-step:

1. Create `focaloop/engines/expressionloop/__init__.py` with class `ExpressionLoopEngine`
   implementing the §4.3 protocol.
2. Move `run_expressionloop_galaxy` and its private helpers from `runners_expression.py` into
   `focaloop/engines/expressionloop/runner.py` **unchanged** — pure code motion, no logic edits.
   Leave a thin shim in `runners_expression.py` re-exporting for backward compatibility
   (deprecated, removal in a later major).
3. Write the manifest: port every CLI argument of the existing `expressionloop` subparser in
   `cli.py` to a `ParamSpec` verbatim (names, defaults, choices, help). This is a mechanical
   transcription — diff the generated parser's `--help` against the original.
4. Extract the PyDESeq2 call sites into `focaloop/backends/de/pydeseq2_backend.py`. The seam
   is at the point where a counts matrix + design exist. Preserve exact call parameters and
   result post-processing; DEResult.table must be byte-identical to current output columns.
5. Wire the backend binding: `BackendBinding(category="de", param="de-backend", default="pydeseq2")`.
   In the runner, replace the direct import with `backend = resolve_backend("de", config.de_backend)`.
6. Port state validation: move the panexpr/expressionloop required-member list from
   `archive.py` into the manifest's `state_requirements`.
7. Port query: ExpressionLoop's `query()` delegates to `WarmQueryHelper` with the same
   parameters the shared dispatch currently uses for `expressionloop`.
8. Port reference data: ExpressionLoop's ortholog catalogs and transcript references become
   `DataAssetSpec` entries in `data_assets.DATA_ASSETS` (with matching `DATA_LICENSES.md`
   rows) plus `ResourceRequirement`s in the manifest, resolved through `ctx.data_assets`;
   the current resolution behavior is preserved when no override is given.
9. Golden test: run the engine fixture before/after migration; outputs must be identical
   except `focaloop_state.json` gaining the `de_backend` identity block and the resource
   provenance block.

## 6. Adding a new engine: the end-state checklist

After the refactor completes, a new engine requires exactly:

1. `focaloop/engines/<name>/` implementing the `Engine` protocol (run/query/preflight).
2. One registration line (or entry point in an external package).
3. A Galaxy XML wrapper (hand-authored, per §4.9).
4. Tests: input-validation unit tests + one golden fixture run.

Explicitly **not** required: edits to `cli.py`, `ops.py`, `archive.py`, or `build_native.py`
dispatch logic. This checklist is the acceptance test for G1.

## 7. Adding a substitution: the end-state checklists

### 7a. A new backend implementation in an existing category (canonical example: edgeR)

1. Implement the category protocol (for edgeR: subprocess Rscript + bundled `run_edger.R`;
   column-mapping to the DEResult contract; `available()` probing for Rscript/edgeR).
2. Register under the category as `edger` (built-in) or entry point (external).
3. Pass the category conformance harness: synthetic counts fixture, `--de-backend edger` vs
   `pydeseq2` on a dataset with known effect sizes; assert schema conformance and sane
   overlap — NOT numerical equality (methods legitimately differ; document expected divergence).
4. Confirm state metadata records the backend identity and the query ledger carries it.

No engine code changes. That is the acceptance test for G2.

### 7b. A new backend category (when a real substitution demand appears)

1. Write the four artifacts of §4.5.2: input contract, output contract, default extracted
   implementation, conformance harness.
2. Migrate exactly one engine binding to it and prove substitution with one alternative
   implementation before any other engine adopts it.
3. Record the category in the registry docs with its contract rationale.

### 7c. Swapping reference data as a user (no code at all)

1. Pass `--resource-<key> /path/to/panel --resource-<key>-release <id>` or
   `--resource-file overrides.yaml` with release metadata. The engine behaves identically
   in structure; state and ledger record the substituted identity (user-declared release +
   file SHA-256).

### 7d. Adding a new asset to the registry (as a developer)

1. `DataAssetSpec` entry in `data_assets.DATA_ASSETS`: key, group, filename, size, SHA-256,
   license (plus bundle membership if distributed via `focaloop-data-*.tar.zst`).
2. Matching row in `DATA_LICENSES.md` — enforced by the consistency CI check.
3. Declare a `ResourceRequirement` in the consuming engine's manifest.

No dispatch or resolution-logic changes. That is the acceptance test for G2b.

---

## 8. Migration phases

Strict ordering; each phase is independently mergeable and behavior-preserving.

### Phase 0 — Scaffolding (no behavior change)
- Create `focaloop/core/` (manifest, engine protocol, context, registry, warmquery helper
  skeleton) and `focaloop/engines/` + `focaloop/backends/` package skeletons. Write
  manifests for all six engines now as **data declarations** (`state_requirements`,
  `query_modes`, `native_deps`, `resources`, `aliases`) — needed for the Phase-1 dispatch
  work below — even though their runners are still unmigrated.
- Extend `focaloop/data_assets.py` with the `DataAssetResolver`/`AssetOverride`/`ResolvedAsset`
  layer from §4.5.4 (override tier, anonymous-override refusal, identity capture) — no
  parallel `focaloop/resources/` package.
- Registry unit tests; entry-point loading test with a toy external package fixture;
  asset-resolution tests (override → env/cache/prefix/legacy → download ordering, hash
  verification, anonymous-override refusal).
- **Acceptance:** all existing tests pass; `focaloop --help` output unchanged.

### Phase 1 — Unified streaming transport + capability-driven dispatch
This phase is the maintainer-endorsed first implementation chunk (review point 1).
- Create `focaloop/streaming/` with `ReadSource` protocol + `SourceBase` (retries, byte
  accounting, URL validation — extracted from existing implementations).
- Migrate `panexpr/streamer.py` transports first (smallest, best tested); keep its public
  API as a deprecated shim delegating to the new layer.
- Then malariavar transports (xsra/ENA/CRAM).
- Move `archive.py`'s hard-coded per-engine required-member checks into the Phase-0
  manifests verbatim and make validation consult `resolve_engine().manifest`; unknown
  engines keep today's generic fallback.
- Move `ops.py`'s per-engine query switch behind the declared `query_modes` + per-engine
  `query()` handlers (shared logic via `WarmQueryHelper`), landing the registry path
  **alongside** the legacy switch for unmigrated engines.
- **Acceptance:** existing streaming tests pass against the shim; byte accounting numbers in
  golden fixtures unchanged; archive validation and query dispatch produce identical
  outcomes for every engine; no engine runner edits yet.

### Phase 2 — Pilot engine: ExpressionLoop end-to-end
- Follow §5 exactly, including the PyDESeq2 backend extraction.
- CLI: expressionloop parser now generated from manifest. Keep the static legacy commands.
- Archive validation and query dispatch gain the registry path **alongside** the legacy
  switch (legacy switch still handles unmigrated engines).
- **Acceptance:** golden-output diff empty (except documented state metadata addition);
  `--de-backend pydeseq2` is the default and identical to prior behavior; generated `--help`
  covers every parameter of the old parser.

### Phase 3 — Proof of substitution: edgeR backend
- Implement per §7. This phase exists to falsify the design early — if substituting one
  statistical backend is not clean, the interfaces are wrong and must be fixed before
  migrating five more engines.
- **Acceptance:** checklist in §7 passes; documentation note on method divergence added to
  the engine help/report.

### Phase 4 — Remaining engines, one per PR
Order by increasing entanglement: chromatinloop → metaloop → geneloop → assemblyloop →
variationloop (largest; its pf3d7 path keeps delegating to malariavar modules, and
`malariavar` registers as an alias on the variationloop manifest per §10).
Each migration repeats the §5 steps. MetaLoop is the asset-heavy migration: every external
panel it consumes becomes a declared `ResourceRequirement` (most already exist in
`DATA_ASSETS`), and the `association` category is defined here. Delete
the legacy switches in `archive.py`/`ops.py` only when the last engine migrates.
- **Acceptance per engine:** same as Phase 2. Additional MetaLoop acceptance: every dataset
  path in the runner traces to `ctx.data_assets`; `focaloop preflight metaloop` reports
  license/redistribution status per asset. Final acceptance: G1 checklist (§6) executed
  with a toy engine in a test.

### Phase 5 — Surfaces
- `focaloop preflight` command (includes per-asset license/redistribution status and
  resolution provenance, so users and deployers can audit data governance non-interactively).
- Hand-author resource-override params into the relevant Galaxy XMLs where wanted (§4.9) —
  resource substitution for the primary user base is a hand-authored addition, same as any
  other new param.
- `build_native.py --engine` filtering.
- **Acceptance:** CI green; Galaxy XML validation workflow passes; `DATA_ASSETS` ↔
  `DATA_LICENSES.md` consistency check enforced.

---

## 9. Testing strategy

- **Golden fixtures:** before touching any engine, capture canonical fixture outputs (the
  repo has extensive tests already — identify the smallest end-to-end fixture per engine and
  snapshot outputs: tables, report HTML structure, state archive member list). Store as
  regression baselines. Tolerances: exact for tables/metadata, structural diff for HTML.
- **Contract tests:** property-style tests over the registry — every registered engine's
  manifest is internally consistent (backend defaults exist in the backend registry, query
  modes have handlers, param names are unique); every registered DE backend satisfies the
  DEResult column contract on a synthetic counts fixture.
- **Substitution tests:** the §7 edgeR integration test pattern generalizes to any backend
  category added later.
- **Negative tests:** unregistered backend name → error message lists available backends;
  missing Rscript → edgeR backend reports unavailable with remediation hint, and CLI rejects
  `--de-backend edger` before any data is streamed (fail fast, not after 3 hours of streaming).
- **Asset tests:** override resolution ordering (override beats the data_assets chain,
  which itself keeps its existing tier order); hash mismatch on a registry asset → hard
  failure, never silent use; anonymous override (no release metadata) → refusal with
  remediation; substituted asset identity (user-declared release + file SHA-256) present
  in state and query ledger.

---

## 10. Review decisions (binding) and remaining open questions

The following were open questions in the first draft and are now **decided by maintainer
review** (nekrut, PR #1, 2026-12-10). They are recorded here so the implementation log
traces them:

1. **PanExpr/MalariaVar — legacy aliases.** `panexpr` and `malariavar` are treated as
   legacy aliases for `expressionloop`/`variationloop`; implemented as manifest
   `aliases` (§4.2, §4.8).
2. **R dependency policy — strictly opt-in.** `r-base` + `bioconductor-edger` are never
   added to the default Bioconda recipe, container image, or `engines` extra; the edgeR
   backend reports unavailable until the user supplies an R environment (§4.5.3).
3. **Initial category list — `de` + `association` only.** `peak-caller` is dropped
   (zero-BAM streamed intervals vs MACS3's materialized-BAM requirement are incompatible
   contracts); `aligner` is not a static flag — ExpressionLoop's aligner is chosen
   empirically per cohort by the Stage-1 tournament (§4.5.2).
4. **Reference-data distribution policy — already decided upstream.** v0.5.4 implemented
   the restricted-data-external variant: all third-party/NC panels moved out of the
   package/wheel/git tree into the SHA-256-verified `focaloop-data-v0.5.4.tar.zst` bundle
   with the `FOCALOOP_DATA_DIR` → cache → prefix/CVMFS → download chain. The refactor
   extends `data_assets.py`; it does not create `focaloop/resources/` (§4.5.4).
5. **Galaxy XML — hand-authored permanently.** No manifest→XML generation; flat ParamSpecs
   can't represent nested `<conditional>` radio trees, collections, or data-table
   selectors. No free-form `--<category>-backend-opt key=value` pass-throughs on the
   Galaxy surface (§4.9).

Remaining open questions:

6. **Override granularity.** Per-engine `--resource-<key>` flags and a global per-run
   override file are specified. Whether per-sample or per-cohort asset pinning is needed
   (relevant to MalariaVar cohort panels) is still open — the design currently assumes
   run-level granularity.
7. **Semantic streaming unification.** Out of scope (see §4.6 caveat). If upstream wants
   paired-end semantics unified across engines, that's a separate design doc.

---

## 11. Risks and mitigations

- **Risk: golden-output drift during code motion.** Mitigation: pure-move-first discipline;
  no logic edits in the same commit as a move; snapshot tests gate every phase.
- **Risk: interface mismatch discovered at engine 3.** Mitigation: edgeR proof-of-substitution
  in Phase 3 exists specifically to stress interfaces before mass migration; expect one
  interface revision, budget for it.
- **Risk: subtle semantic differences between engine streamers get flattened.** Mitigation:
  §4.6 transport-only unification; per-engine adapters; byte-accounting golden numbers.
- **Risk: registry indirection obscures failures for users.** Mitigation: fail-fast validation
  at CLI construction time; error messages must name the registry, the missing key, and
  available options.
- **Risk: Galaxy/conda/container surfaces drift from CLI.** Mitigation: manifest is the
  single source of truth for the CLI from Phase 2 onward; the XML-validation CI plus
  hand-authored additions per §4.9 keep Galaxy in step deliberately.
- **Risk: scope creep into engine science.** Mitigation: non-goals §3 are binding; any
  algorithm change is a separate PR.
- **Risk: speculative abstraction explosion.** Every seam in every engine starts looking like
  a category. Mitigation: the anti-abstraction rule in §4.5.2 is binding — two categories
  (`de`, `association`) in this refactor; new categories require a documented real-user
  demand and the §7b template.
- **Risk: resource substitution silently changing scientific results.** A user swapping a
  marker database gets different classifications and may not notice. Mitigation: provenance
  recording is mandatory and surfaced in the HTML report header, not just buried in state;
  query-chain transitions across resource identities are explicit ledger entries.

---

## 12. Implementation-log requirements

The implementing agent must maintain a log (append to `docs/SHARED_INFRA_REFACTOR_LOG.md`)
recording: phase PRs, deviations from this document with justification, discrepancies found
between §2 claims and actual source, answers to §10 open questions, and golden-test results
per phase. This document is the contract; deviations without logged justification are defects.

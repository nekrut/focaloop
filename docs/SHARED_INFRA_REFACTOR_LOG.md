# Shared Infrastructure Refactor — Implementation Log

Per RFC §12: phase PRs, deviations with justification, discrepancies between
RFC claims and actual source, and golden-test results are recorded here.

## Phase 0 — Scaffolding (branch `phase-0`, base `649d2da` / v0.5.6)

### Delivered

- `focaloop/core/`: `errors.py` (ConfigError, QueryUnsupported, UnknownEngineError,
  UnknownBackendError), `manifest.py` (ParamSpec, StateRequirement, ResourceRequirement,
  BackendBinding, EngineManifest), `engine.py` (Engine protocol, EngineConfig,
  RunResult, QueryResult), `context.py` (RunContext), `registry.py` (engine/backend
  registries, aliases, injectable entry-point loader), `warmquery.py` (skeleton).
- `focaloop/engines/`: six `UnmigratedEngine` shells with manifests declared as
  data (state_requirements, query_modes, native_deps, backends, resources, aliases).
- `focaloop/backends/`: Backend protocol, Availability, UnavailableBackend
  placeholder, `de/` contract (DEBackend, DEResult, DesignSpec,
  DERESULT_REQUIRED_COLUMNS). Placeholder registrations for `de/pydeseq2` and
  `association/maaslin3` so manifests resolve.
- `focaloop/data_assets.py`: `candidate_data_dirs` refactored onto a tier-labeled
  root iterator (behavior preserved); appended `AssetOverride`, `ResolvedAsset`,
  `DataAssetOverrideError`, `DataAssetResolver` (user-override tier with mandatory
  release identity + per-file SHA-256, provenance labels, `identity_record()`).
- `pyproject.toml`: new packages added to the explicit setuptools list.
- Tests: `tests/test_core_registry.py`; resolver coverage appended to
  `tests/test_data_assets.py`.

### Deviations from the RFC (justified)

- **`state_requirements` and `query_modes` are keyed by archive engine name**
  (`dict[str, tuple[...]]`), not flat tuples. Reason: `archive.py`/`ops.py`
  dispatch on `focaloop_state.json`'s `engine` string, and the legacy names carry
  *different* contracts — `malariavar` archives require
  `cohort/warm/samples.parquet`+`cohort/warm/wsaf_u8.npy` (vs `variants.parquet`
  for `variationloop`), and `panexpr`/`malariavar` accept the same query modes as
  their canonical engines. Keying by archive name preserves behavior exactly and
  keeps `aliases` strictly a CLI concern.
- **`StateRequirement.kind` gained `"prefix"`** for ExpressionLoop's
  `catalog/` requirement (the current check is `any(r.startswith("catalog/"))`,
  not a fixed member).
- **RunContext future-service slots are `Any`-typed** (native, holdouts,
  references, telemetry, report, byte_budget) since those types do not exist
  yet; they get concrete types as their phases land.
- **`ResolvedAsset.release` for registry assets = `DATA_BUNDLE_VERSION`** —
  `DataAssetSpec` has no per-asset release field; the bundle version is the
  registry identity today. `sha256` records the *actual file hash* (equal to the
  spec hash whenever verification ran) so unverified/staged paths remain honest.

### Source-vs-RFC discrepancies found

- RFC §5/§4.5.2 implied the de backend binding belongs to "expressionloop,
  chromatinloop" — confirmed: chromatinloop declares the `de` binding too.
- `focaloop/metaloop/resources.py` already exists (cgroup memory budgeting) —
  unrelated name; `ctx.data_assets` naming avoids collision.

### Test results

Environment: `focaloop-dev` conda env (python 3.12, conda-forge pyarrow/pandas/
scipy + pip `statsmodels`, `mappy`, `pysam`, `pybigwig`, `pyrodigal`, `pyhmmer`,
`rdata`, `biom-format`, `scikit-learn`, `pydeseq2`, `galaxy-tool-util`,
`edam-ontology`); `~/miniconda3/envs/hpi/bin` prepended to `PATH` for
`minimap2`/`seqkit`.

- **New tests: 19/19 pass** (`test_core_registry.py` 15 + `test_data_assets.py`
  resolver tests 4): built-in registration + aliases, backend lookup, injected
  entry points, manifest-vs-`archive.py`/`ops.py` contract checks,
  unmigrated-stub + `EngineConfig` checks; resolver override precedence,
  anonymous-override refusal, tier provenance, checksum failure, offline-miss.
- **Full suite: 359 passed, 9 failed, 23 skipped** (out of the 411 that ran;
  no `-x`). The same 9 fail identically on a clean v0.5.6 worktree
  (`/tmp/focaloop-base` @ 649d2da, same env/PATH) — they are environment gaps
  (no `strobealign`/`bwa-mem2`/etc. on this machine; CI supplies them via
  `container/environment.yml`), **not Phase-0 regressions**:
  `test_review_041_integration::test_clean_git_archive_wheel_and_validate_blueprint`,
  `test_review_041_variation::test_corrupt_empty_html_and_truncated_inputs_rejected`,
  `test_ultrareview_ws3a_variation` (4),
  `test_ultrareview_ws3c_geneloop::test_10_r2_..._versions`,
  `test_ultrareview_ws4a_assembly` (2).
- **`focaloop --help` unchanged**: same subcommand set
  `{validate, run, panexpr, malariavar, expressionloop, variationloop, geneloop,
  assemblyloop, chrom-align, chromatinloop, metaloop, query, bait, steer,
  fetch-data}`.
- **Bug found by the new tests**: `registry._reset_for_tests` left built-ins
  unregistered (module import is a no-op once cached in `sys.modules`); fixed by
  evicting `focaloop.engines`/`focaloop.backends` modules on reset.

## Phase 0 — Self-review pass (vs `SHARED_INFRA_REFACTOR.md`)

Findings and fixes applied after a line-by-line check against the RFC:

- **Engine layout → packages.** RFC's Phase-1 layout
  (`focaloop/engines/<name>/`) is a package per engine; Phase 0 had flat
  modules. Moved all six declarations into `focaloop/engines/<name>/__init__.py`
  (import depth `..`→`...` for `focaloop`-level imports) and extended the
  `pyproject.toml` package list. Future engine code drops in beside the
  manifest instead of a file→package rename mid-migration.
- **Resolver duplication → delegation.** `DataAssetResolver._resolve_registry`
  had reimplemented the local-tier scan; it now calls
  `find_local_data_asset` (the existing single source of truth for the
  env→cache→prefix/cvmfs→legacy chain) and labels provenance via
  `_provenance_for` containment over `_iter_candidate_roots`.
- **Entry points now return instances.** `load_entry_points` registered
  `ep.load` directly, so `resolve_*` returned the advertised *class*, not an
  instance — silent protocol violation caught by the new dist-info fixture
  test. `_entry_point_factory` wraps each EP so the loaded class/factory is
  *called* at resolve time (lazy: a broken plugin fails on its own name only).
- **Typing tightened.** `Backend.available(ctx)` uses `RunContext` via
  `TYPE_CHECKING`; `UnmigratedEngine.query(state_dir)` is `Path`-typed.
- **Test upgrades.**
  `test_entry_point_loading_via_dist_info` builds a real
  `toyext-0.0.0.dist-info` (METADATA + `entry_points.txt`) on `sys.path` and
  exercises `importlib.metadata` discovery end-to-end (RFC's "toy external
  package fixture"); the synthetic-injection test remains.
  `test_resolver_prefix_legacy_and_download_tiers` covers the full ordering
  env → cache → prefix/cvmfs → legacy-package → download; the resolver-root
  fixture now patches both seams (`candidate_data_dirs` for the search,
  `_iter_candidate_roots` for provenance labels).

Focused tests: 21/21 pass. Full-suite re-verification in progress.

Self-review verification (same env as Phase-0 baseline, `hpi/bin` on PATH):

- **Focused: 21/21 pass** — `test_core_registry.py` (16) + resolver tests in
  `test_data_assets.py` (5).
- **Full suite: 406 passed, 6 failed, 6 skipped.** All 6 failures are subsets
  of the same baseline env-failure list recorded above (missing
  `strobealign`/`bwa-mem2`/etc.): `test_review_041_integration` (1),
  `test_ultrareview_ws3a_variation` (3), `test_ultrareview_ws3c_geneloop` (1),
  `test_ultrareview_ws4a_assembly` (1). **No new failures; none touch
  `focaloop.core`/`engines`/`backends`.**
- **Packaging:** `pyproject.toml` declared engine packages == on-disk
  directories (6); all 10 Phase-0 packages import cleanly.
- **`focaloop --help` subcommand set unchanged.**

## Phase 0 — Review pass 2 (contract + code health)

Second line-by-line pass over the Phase-0 surface against the RFC (manifest
fields, `RunContext` slots, registry/entry-point semantics, resolver tiers)
plus a general code-health sweep. Findings, all fixed in place:

- **Stray `Mapping` re-export.** `core/engine.py` imported `typing.Mapping`
  and listed it in `__all__` without using it — would have leaked
  `focaloop.core.engine.Mapping` as a pseudo-public symbol. Removed.
- **`RunContext` re-export moved to a normal top-level import.** It sat at
  the bottom of `engine.py` under a `# noqa: E402`; `context.py` does not
  import `engine.py`, so there is no circularity to dodge.
- **`DEBackend` now extends `Backend`.** It had redeclared `name`,
  `version`, `available` (as `-> Any`) and `capabilities`, missing
  `extra_params` — a drift hazard vs the shared protocol. It now inherits
  the base protocol (`available() -> Availability`) and adds only the
  DE-specific `fit`/`dispersions`/`refit_with_depth_offsets` surface;
  the Tier-A/B contract is unchanged.
- **`UnavailableBackend.available` typed `ctx: RunContext`** to match the
  `Backend` protocol (was `Any`).
- **Duplicated download gating extracted.** The `FOCALOOP_OFFLINE` /
  `FOCALOOP_DATA_AUTO_DOWNLOAD` / per-call-flag expression was copy-pasted in
  `resolve_data_asset` and `DataAssetResolver._resolve_registry`; both now
  call `_auto_download_allowed(auto_download)` — same semantics, single
  source of truth.
- **`_entry_point_factory` return type** relaxed to `Callable[[], Any]` so
  it is assignable to both the engine and backend factory signatures.

Checked and left as-is: alias semantics, entry-point override ordering
(built-ins register first so a plugin can shadow intentionally), resolver
provenance labeling (`_provenance_for` first-match over
`_iter_candidate_roots`, consistent with `find_local_data_asset` hit
order), anonymous-override refusal requiring a release identity, per-engine
`state_requirements`/`query_modes` keyed by archive-engine name
(malariavar/panexpr distinct contracts preserved), `QueryUnsupported` kept
exported for the Phase-1 dispatch path, and the documented double-hash on
resolver hits (verification hash is not cached by `find_local_data_asset`,
so `sha256_file` recomputes for the identity record — honest, noted in the
code comment).

Verification:

- **Focused: 21/21 pass** — `test_core_registry.py` (16) + resolver tests
  in `test_data_assets.py` (5).
- **Full suite: 406 passed, 6 failed, 6 skipped** (`hpi/bin` on PATH,
  741 s). All 6 failures are the identical baseline env/toolchain set
  recorded above — `test_review_041_integration` (1),
  `test_ultrareview_ws3a_variation` (3), `test_ultrareview_ws3c_geneloop`
  (1), `test_ultrareview_ws4a_assembly` (1). **No new failures; none touch
  `focaloop.core`/`engines`/`backends`.**
- **All 10 Phase-0 packages + `backends.de.contract` import cleanly**;
  `python -m compileall` clean.
- **`focaloop --help` subcommand set unchanged.**

## Phase 0 — Review pass 3 (RFC §11 error contract, EP compat, config backing)

Third pass focused on the RFC §11 actionable-error contract, plugin
entry-point portability, `EngineConfig` semantics, asset-identity docs, and
residual duplication. Findings, all fixed in place:

- **`EngineConfig` is now `SimpleNamespace`-backed** (RFC §4.3 literally
  specifies `types.SimpleNamespace` + `__getitem__`). The interim `dict`
  subclass would have let a CLI param named `items`/`keys`/`get` be shadowed
  by the dict method — silently returning a bound method instead of the param
  to any migrated runner doing attribute access. `config["x"]`, `in`, and
  `del` semantics are preserved; constructor accepts a positional mapping
  plus kwargs.
- **`load_entry_points` normalizes the `entry_points()` return** via
  `select()` when available: Python 3.10's transitional `SelectableGroups`
  is dict-like — iterating it yields group names, not `EntryPoint`s, which
  would have crashed plugin discovery on early 3.10 patch releases.
- **`get_asset_spec` `KeyError` now lists registered keys** — the one
  raise site that violated the §11 'name the missing key + available
  options' rule its own `errors.py` docstring prescribes.
- **Missing-asset remediation message extracted** to
  `_missing_asset_error(spec)` — it was copy-pasted verbatim in
  `resolve_data_asset` and `DataAssetResolver._resolve_registry`.
- **`ResolvedAsset.provenance` comment** now documents the `"local"`
  fallback label `_provenance_for` emits for unlabeled roots.
- **`errors.py` module docstring** reworded — raise sites name the
  registry/key/options; nothing is 'constructed here'.
- **`warmquery.py`** — `RunContext` moved under `TYPE_CHECKING`
  (annotations are lazily evaluated; no runtime import needed).
- **Registry introspection helpers** (`engines()`, `engine_aliases()`,
  `backends()`) gained docstrings clarifying they return factories.

Checked and left as-is: `register_engine` alias shadowing (engine takes
precedence over alias, intentional for plugin-vs-alias collisions);
`backends/de` package export surface; `--resource-<stem>-release` override
flag naming matches the RFC's `<key>` examples (e.g. `resource-card`);
anonymous-override refusal and per-file SHA-256 provenance re-verified;
no entry-point groups needed in `pyproject.toml` for built-ins (registered
by package import).

Verification:

- **Focused: 22/22 pass** — `test_core_registry.py` (16, incl. extended
  `test_engineconfig_namespace` covering `in`/`del`/`KeyError` and the
  dict-method-collision regression) + `test_data_assets.py` (6, incl. new
  `test_auto_download_allowed_precedence` pinning OFFLINE > flag > env > on).
- **`python -m compileall` clean**; import smoke covers `core.engine`,
  `core.registry`, `engines`, `backends`, `backends.de.contract`,
  `core.warmquery`, `data_assets`, plus an end-to-end `EngineConfig` and
  EP-normalization exercise.

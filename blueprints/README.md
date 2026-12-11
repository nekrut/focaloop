# Legacy Blueprints and UDT Prototypes (Frozen Reference)

This directory archives the `0.1`–`0.3` declarative `.focaloop.yml` blueprints, `GalaxyUserTool` (`galaxy_udt.yml`) definitions, and prototype `galaxy_tool.xml` wrappers retained for backward-compatible schema tests and historical reference. All container pins point to `ghcr.io/nekrut/focaloop:0.5.5`. Do **not** deploy these legacy `blueprints/*/galaxy_tool.xml` prototypes on multi-user Galaxy servers (for example `focaloop_malariavar` predates the `0.5.x` strict manifest URI allowlist and local-path sandboxing enforced by `tools/focaloop/*.xml`).

In Focaloop `0.5.5`, the maintained production Galaxy tool suite lives under [`tools/focaloop/`](../tools/focaloop/) (`0.5.5+galaxy0`, profile `25.0`):

- `tools/focaloop/expressionloop.xml` (`focaloop_expressionloop`)
- `tools/focaloop/variationloop.xml` (`focaloop_variationloop`)
- `tools/focaloop/geneloop.xml` (`focaloop_geneloop`)
- `tools/focaloop/assemblyloop.xml` (`focaloop_assemblyloop`)
- `tools/focaloop/chrom_align.xml` (`focaloop_chrom_align`)
- `tools/focaloop/chromatinloop.xml` (`focaloop_chromatinloop`)
- `tools/focaloop/metaloop.xml` (`focaloop_metaloop`)
- `tools/focaloop/focaloop_query.xml` (`focaloop_query`)
- `tools/focaloop/macros.xml` and `tools/focaloop/.shed.yml`

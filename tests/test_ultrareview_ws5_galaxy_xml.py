"""WS5 Ultrareview verification suite for Galaxy XML wrappers, macros, citations, XSD, and linting."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import pytest
import yaml

from focaloop import cli
from focaloop.runners_expression import resolve_expression_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "focaloop"
TEST_DATA_DIR = TOOLS_DIR / "test-data"
def _discover_xsd_candidates() -> tuple[Path, ...]:
    cands: list[Path] = []
    env_xsd = os.environ.get("GALAXY_XSD_PATH")
    if env_xsd:
        cands.append(Path(env_xsd))
    try:
        import galaxy.tool_util  # type: ignore[import-not-found]
        cands.append(Path(galaxy.tool_util.__file__).resolve().parent / "xsd" / "galaxy.xsd")
    except Exception:
        pass
    return tuple(cands)


XSD_CANDIDATES = _discover_xsd_candidates()

WRAPPER_FILES = (
    "expressionloop.xml",
    "variationloop.xml",
    "geneloop.xml",
    "assemblyloop.xml",
    "chrom_align.xml",
    "chromatinloop.xml",
    "metaloop.xml",
    "focaloop_query.xml",
)


def _ensure_writable_xdg_cache() -> None:
    if not os.access(os.path.expanduser("~"), os.W_OK):
        os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())


def test_macros_conda_pins_external_requirements_and_decision_a4() -> None:
    """Verify 0.5.3 version, xsra removal, 100% version parity with container/environment.yml, external binaries, and Decision A4."""
    macros_path = TOOLS_DIR / "macros.xml"
    raw = macros_path.read_text(encoding="utf-8")
    root = ET.parse(macros_path).getroot()

    tokens = {t.attrib.get("name"): (t.text or "").strip() for t in root.findall("./token")}
    assert tokens.get("@TOOL_VERSION@") == "0.5.5"
    assert tokens.get("@VERSION_SUFFIX@") == "0"

    # 1. Nonexistent xsra package and stale pins eliminated across macros.xml and all 8 wrappers
    for xml_file in ("macros.xml", *WRAPPER_FILES):
        xroot = ET.parse(TOOLS_DIR / xml_file).getroot()
        req_names = {(r.text or "").strip() for r in xroot.findall(".//requirement")}
        assert "xsra" not in req_names, f"Nonexistent Bioconda package 'xsra' still present in {xml_file}"

    assert 'version="0.1.0">fastga<' not in raw
    assert 'version="472">ucsc-bigwigtowig<' not in raw
    assert 'version="3.11.0">h5py<' not in raw

    # 2. Enforce 100% version equality between tools/focaloop/*.xml + macros.xml and container/environment.yml
    env_doc = yaml.safe_load((REPO_ROOT / "container" / "environment.yml").read_text(encoding="utf-8"))
    env_pins: dict[str, str] = {}
    for spec in env_doc["dependencies"]:
        pkg, ver = str(spec).split("=", 1)
        env_pins[pkg.strip()] = ver.strip()

    # Container-built packages whose Bioconda release versions are pinned explicitly
    container_built_bioconda_pins = {
        "focaloop": "0.5.5",
        "hifiasm": "0.25.0",
        "compleasm": "0.2.10",
        "kallisto": "0.51.1",
    }

    checked_pkgs: set[str] = set()
    for xml_file in ("macros.xml", *WRAPPER_FILES):
        xroot = ET.parse(TOOLS_DIR / xml_file).getroot()
        for req in xroot.findall(".//requirement[@type='package']"):
            pkg_name = (req.text or "").strip()
            raw_ver = (req.attrib.get("version") or "").strip()
            ver = raw_ver.replace("@TOOL_VERSION@", tokens["@TOOL_VERSION@"])
            assert pkg_name and ver, f"Unversioned requirement {pkg_name!r} in {xml_file}"
            if pkg_name in container_built_bioconda_pins:
                expected = container_built_bioconda_pins[pkg_name]
                assert ver == expected, f"{xml_file} pins {pkg_name}={ver}, expected {expected}"
            else:
                assert pkg_name in env_pins, f"{xml_file} requires {pkg_name}, which is missing from container/environment.yml"
                assert ver == env_pins[pkg_name], (
                    f"Version drift for {pkg_name} in {xml_file}: wrapper has {ver}, container/environment.yml has {env_pins[pkg_name]}"
                )
            checked_pkgs.add(pkg_name)

    assert len(checked_pkgs) >= 35

    # Explicit external requirement macros declared for ExpressionLoop, VariationLoop, and GeneLoop (without xsra)
    macro_pkgs: dict[str, set[str]] = {}
    for xml_macro in root.findall("./xml"):
        mname = xml_macro.attrib.get("name", "")
        macro_pkgs[mname] = {
            (req.text or "").strip()
            for req in xml_macro.findall(".//requirement")
            if (req.text or "").strip()
        }

    assert {
        "pydeseq2",
        "salmon",
        "kallisto",
        "piscem",
        "minimap2",
        "strobealign",
        "bwa-mem2",
        "bwa",
        "bowtie2",
        "samtools",
        "htslib",
    }.issubset(macro_pkgs["expressionloop_requirements"])

    assert {
        "samtools",
        "bcftools",
        "htslib",
        "minimap2",
        "strobealign",
        "bwa-mem2",
        "bwa",
    }.issubset(macro_pkgs["variationloop_requirements"])

    assert {
        "miniprot",
        "diamond",
        "tantan",
        "hisat2",
        "minimap2",
        "stringtie",
        "samtools",
        "htslib",
        "trnascan-se",
        "infernal",
        "barrnap",
        "hmmer",
    }.issubset(macro_pkgs["geneloop_requirements"])

    # Decision A4: explicit container tag preserved
    containers = [c.text.strip() for c in root.findall(".//container") if c.text]
    assert "ghcr.io/nekrut/focaloop:@TOOL_VERSION@" in containers


def test_citations_fixed_and_all_required_dois_present() -> None:
    """Verify wrong Vistla/RagTag/aPEAR DOIs are removed and true Strobealign, compleasm, FastGA, and BWA DOIs are present."""
    macros_raw = (TOOLS_DIR / "macros.xml").read_text(encoding="utf-8")
    assert "Nekrutenko, Anton and Galaxy Project" not in macros_raw
    assert "author = {Nekrutenko, Anton}" in macros_raw

    all_xml_text = "\n".join(
        (TOOLS_DIR / name).read_text(encoding="utf-8")
        for name in ("macros.xml", *WRAPPER_FILES)
    )
    # Wrong DOIs must be completely absent
    assert "10.1093/bioinformatics/btaf036" not in all_xml_text   # Vistla (not minimap2)
    assert "btaf036" not in all_xml_text
    assert "10.1186/s13059-022-02823-7" not in all_xml_text       # RagTag (not strobealign)
    assert "10.1093/bioinformatics/btad672" not in all_xml_text   # aPEAR (not compleasm)

    required_dois = {
        "10.1101/2024.07.30.605881",          # Logan
        "10.1111/j.1467-9868.2007.00643.x",   # Foster & Stine alpha-investing
        "10.1093/bioinformatics/btad547",     # PyDESeq2
        "10.1109/IPDPS.2019.00041",           # bwa-mem2
        "10.1093/bioinformatics/btp324",      # BWA
        "10.1186/s13059-022-02831-7",         # Strobealign (Sahlin 2022)
        "10.1093/bioinformatics/btad595",     # compleasm (Huang & Li 2023)
        "10.1093/bioadv/vbaf238",             # FastGA (Myers 2025)
        "10.1093/bioinformatics/btae685",     # Tiberius
        "10.1186/s13059-019-1891-0",         # Kraken2
        "10.1093/bioinformatics/btv033",      # MEGAHIT
        "10.7717/peerj.7359",                 # MetaBAT2
        "10.1038/nbt.3988",                   # MMseqs2
        "10.1371/journal.pone.0009490",       # FastTree
        "10.1038/s41592-021-01101-x",         # DIAMOND
        "10.1371/journal.pcbi.1002195",       # HMMER
        "10.1007/978-3-031-29119-7_2",        # Piscem
        "10.21105/joss.04296",                # Pyrodigal
        "10.1093/bioinformatics/btad214",     # PyHMMER
    }
    wrapper_dois: dict[str, set[str]] = {}
    found_dois: set[str] = set()
    for fname in WRAPPER_FILES:
        root = ET.parse(TOOLS_DIR / fname).getroot()
        wset = {
            cit.text.strip()
            for cit in root.findall(".//citation[@type='doi']")
            if cit.text
        }
        wrapper_dois[fname] = wset
        found_dois.update(wset)

    missing = required_dois - found_dois
    assert not missing, f"Missing required citation DOIs: {sorted(missing)}"

    for w_strobe in ("assemblyloop.xml", "chromatinloop.xml", "expressionloop.xml", "variationloop.xml"):
        assert "10.1186/s13059-022-02831-7" in wrapper_dois[w_strobe], f"Missing Strobealign DOI in {w_strobe}"
    assert "10.1093/bioinformatics/btad595" in wrapper_dois["assemblyloop.xml"]
    for w_fga in ("assemblyloop.xml", "chrom_align.xml"):
        assert "10.1093/bioadv/vbaf238" in wrapper_dois[w_fga], f"Missing FastGA DOI in {w_fga}"
    for w_bwa in ("expressionloop.xml", "variationloop.xml"):
        assert "10.1093/bioinformatics/btp324" in wrapper_dois[w_bwa], f"Missing BWA DOI in {w_bwa}"
    assert "10.1093/bioinformatics/btae685" in wrapper_dois["geneloop.xml"]


@pytest.mark.parametrize("wrapper_name", WRAPPER_FILES)
def test_all_wrappers_use_detect_errors_exit_code_and_zero_sieve_or_prose_semicolons(wrapper_name: str) -> None:
    """Verify detect_errors='exit_code', zero 'sieve'/'sieving', and zero prose semicolons across all 8 wrappers."""
    xml_path = TOOLS_DIR / wrapper_name
    raw = xml_path.read_text(encoding="utf-8")
    assert "sieve" not in raw.lower()
    assert "sieving" not in raw.lower()

    root = ET.parse(xml_path).getroot()
    cmd = root.find("command")
    assert cmd is not None
    assert cmd.attrib.get("detect_errors") == "exit_code", (
        f"{wrapper_name}: expected detect_errors='exit_code', got {cmd.attrib.get('detect_errors')!r}"
    )

    for el in root.iter():
        for attr in ("label", "help", "title", "message"):
            val = el.attrib.get(attr, "")
            assert ";" not in val, f"{wrapper_name} {el.tag}@{attr} contains semicolon: {val!r}"
        if el.tag in ("description", "option", "help") and el.text:
            assert ";" not in el.text, f"{wrapper_name} <{el.tag}> contains semicolon"


def test_expressionloop_disallow_local_manifest_and_duplicate_collection_id_prefixing(tmp_path: Path) -> None:
    """Verify expressionloop.xml passes --disallow-local-manifest-paths and prefixes duplicate collection IDs identically."""
    expr_path = TOOLS_DIR / "expressionloop.xml"
    root = ET.parse(expr_path).getroot()
    cmd_text = root.find("command").text or ""
    assert "--disallow-local-manifest-paths" in cmd_text

    desc_text = (root.findtext("description") or "").strip()
    assert "adaptive differential gene expression and isoform abundance" in desc_text
    bh_param = root.find(".//param[@argument='--enable-bio-holdout']")
    assert bh_param is not None and bh_param.attrib.get("checked") == "false"
    assert bh_param.attrib.get("falsevalue") == "--no-bio-holdout"
    assert "$advanced_options.enable_bio_holdout" in cmd_text

    help_text = root.findtext("help") or ""
    assert "n >= 6" in help_text
    assert "100% of samples" in help_text
    assert "--enable-bio-holdout" in help_text
    assert "technical_concordant" in help_text
    for new_col in ("se_source", "present_in_all_strains", "stop_reason", "converged"):
        assert new_col in help_text, f"Missing DE column {new_col} in expressionloop.xml <help>"

    # Verify Cheetah template uses identical ${ga_id}__${el_id} and ${gb_id}__${el_id} in --read-ids and configfile
    cf_el = root.find("./configfiles/configfile[@name='auto_collection_manifest_tsv']")
    assert cf_el is not None and cf_el.text
    for snippet in ("${ga_id}__${el_id}", "${gb_id}__${el_id}"):
        assert cmd_text.count(snippet) == 1
        assert cf_el.text.count(snippet) == 1

    # Verify native Galaxy sample_sheet collection configfile is wired cleanly
    ss_cf = root.find("./configfiles/configfile[@name='attached_sample_sheet_tsv']")
    assert ss_cf is not None and ss_cf.text and "sample_sheet_row" in ss_cf.text
    assert "$attached_sample_sheet_tsv" in cmd_text

    # Decision A4: default cached + --auto-ref-gtf preserved
    ref_sel = root.find(".//conditional[@name='ref_source']/param[@name='source']/option[@selected='true']")
    assert ref_sel is not None and ref_sel.attrib.get("value") == "cached"
    assert "--auto-ref-gtf" in cmd_text

    # Verify Test 4 exercises two_conditions with shared rep1/rep2/rep3 identifiers
    coll_tests = [
        t for t in root.findall("./tests/test")
        if t.find("./conditional[@name='input_source']/param[@name='source_type'][@value='two_conditions']") is not None
    ]
    assert len(coll_tests) >= 1
    ga_elems = [e.attrib["name"] for e in coll_tests[0].findall(".//param[@name='group_a_reads']/collection/element")]
    gb_elems = [e.attrib["name"] for e in coll_tests[0].findall(".//param[@name='group_b_reads']/collection/element")]
    assert ga_elems == ["rep1", "rep2", "rep3"]
    assert gb_elems == ["rep1", "rep2", "rep3"]

    # Simulate exact prefixed IDs with resolve_expression_manifest to confirm zero collision
    man_tsv = tmp_path / "auto_col.tsv"
    man_tsv.write_text(
        "sample_id\tcondition\n"
        "treated__rep1\ttreated\n"
        "treated__rep2\ttreated\n"
        "control__rep1\tcontrol\n"
        "control__rep2\tcontrol\n",
        encoding="utf-8",
    )
    td_expr = TEST_DATA_DIR / "expressionloop"
    study, mdf, all_local = resolve_expression_manifest(
        man_tsv,
        reads_r1=[
            str(td_expr / "pe_trt1_R1.fastq.gz"),
            str(td_expr / "pe_trt2_R1.fastq.gz"),
            str(td_expr / "pe_ctrl1_R1.fastq.gz"),
            str(td_expr / "pe_ctrl2_R1.fastq.gz"),
        ],
        reads_r2=[
            str(td_expr / "pe_trt1_R2.fastq.gz"),
            str(td_expr / "pe_trt2_R2.fastq.gz"),
            str(td_expr / "pe_ctrl1_R2.fastq.gz"),
            str(td_expr / "pe_ctrl2_R2.fastq.gz"),
        ],
        read_ids=["treated__rep1", "treated__rep2", "control__rep1", "control__rep2"],
    )
    assert all_local is True
    assert [r.sample for r in study.runs] == ["treated__rep1", "treated__rep2", "control__rep1", "control__rep2"]
    assert list(mdf["condition"]) == ["treated", "treated", "control", "control"]


def test_assemblyloop_memory_max_gib_from_galaxy_memory_mb_and_gap_closing_toggle() -> None:
    """Verify assemblyloop.xml computes --memory-max-gib from GALAXY_MEMORY_MB, drops hardcoded 220 GiB label, and exposes --enable-gap-closing."""
    asm_path = TOOLS_DIR / "assemblyloop.xml"
    raw = asm_path.read_text(encoding="utf-8")
    root = ET.parse(asm_path).getroot()
    cmd_text = root.find("command").text or ""

    assert "within 220 GiB RAM budget" not in raw
    assert "GALAXY_MEMORY_MB" in cmd_text
    assert '--memory-max-gib "\\$MEM_GIB"' in cmd_text

    gap_param = root.find(".//section[@name='advanced_options']/param[@argument='--enable-gap-closing']")
    assert gap_param is not None
    assert gap_param.attrib.get("checked") == "false"
    assert "$advanced_options.enable_gap_closing" in cmd_text

    # Unescape Cheetah \$ -> $ and verify the exact bash memory computation for set, unset, and zero GALAXY_MEMORY_MB
    bash_calc = (
        'if [ -n "$GALAXY_MEMORY_MB" ] && [ "$GALAXY_MEMORY_MB" -gt 0 ]\n'
        'then\n'
        '    MEM_GIB=$(awk "BEGIN {printf \\"%.1f\\", $GALAXY_MEMORY_MB / 1024.0}")\n'
        'else\n'
        '    MEM_GIB=220\n'
        'fi\n'
        'printf "%s" "$MEM_GIB"'
    )
    out_64 = subprocess.check_output(["bash", "-c", bash_calc], env={**os.environ, "GALAXY_MEMORY_MB": "65536"}, text=True)
    assert out_64 == "64.0"
    env_unset = {k: v for k, v in os.environ.items() if k != "GALAXY_MEMORY_MB"}
    out_def = subprocess.check_output(["bash", "-c", bash_calc], env=env_unset, text=True)
    assert out_def == "220"
    out_zero = subprocess.check_output(["bash", "-c", bash_calc], env={**os.environ, "GALAXY_MEMORY_MB": "0"}, text=True)
    assert out_zero == "220"


def test_metaloop_host_depleted_regex_exposed_params_and_data_tables() -> None:
    """Verify metaloop.xml host_depleted_reads uses fastqsanger.gz regex, exposes statistical/streaming params, and wires all data tables."""
    meta_path = TOOLS_DIR / "metaloop.xml"
    root = ET.parse(meta_path).getroot()
    cmd_text = root.find("command").text or ""

    hd_disc = root.find("./outputs/collection[@name='host_depleted_reads']/discover_datasets")
    assert hd_disc is not None
    assert hd_disc.attrib.get("ext") == "fastqsanger.gz"
    pat = hd_disc.attrib.get("pattern", "")
    assert pat == r"(?P<designation>.+)\.fastqsanger\.gz$"

    rx = re.compile(pat)
    m_pe = rx.match("donor_stool_R1.fastqsanger.gz")
    assert m_pe is not None and m_pe.group("designation") == "donor_stool_R1"
    m_se = rx.match("donor_stool.fastqsanger.gz")
    assert m_se is not None and m_se.group("designation") == "donor_stool"
    assert rx.match("other.txt") is None

    # Verify newly exposed parameters in <inputs> and <command> (without vacuous 'or' fallback)
    for arg_flag in (
        "--sampling-depth",
        "--subject-col",
        "--enable-bio-holdout",
        "--max-qval",
        "--decontam-threshold",
        "--pos-control-col",
        "--max-byte-fraction",
    ):
        param_el = root.find(f".//inputs//param[@argument='{arg_flag}']")
        assert param_el is not None, f"Missing {arg_flag} in metaloop.xml"
        if arg_flag == "--enable-bio-holdout":
            assert param_el.attrib.get("truevalue") == "--enable-bio-holdout"
            assert "$advanced_options.enable_bio_holdout" in cmd_text
        else:
            assert arg_flag in cmd_text, f"Missing {arg_flag} in metaloop.xml <command>"

    mbh_p = root.find(".//inputs//param[@argument='--enable-bio-holdout']")
    assert mbh_p is not None and mbh_p.attrib.get("checked") == "false"
    sdepth_p = root.find(".//inputs//param[@argument='--sampling-depth']")
    assert sdepth_p is not None and ">= 1000" in (sdepth_p.attrib.get("help") or "")

    # Verify all 5 tables in tool_data_table_conf.xml.sample match IUC / BGruening schemas and ship valid .loc.sample files
    dt_root = ET.parse(TOOLS_DIR / "tool_data_table_conf.xml.sample").getroot()
    table_cols = {
        t.attrib["name"]: [c.strip() for c in (t.findtext("columns") or "").split(",")]
        for t in dt_root.findall("./table")
    }
    assert table_cols == {
        "all_fasta": ["value", "dbkey", "name", "path"],
        "kraken2_databases": ["value", "name", "path"],
        "sylph_databases": ["value", "name", "path", "clade", "sylph_tax_identifier", "version"],
        "dada2_taxonomy": ["value", "name", "path", "taxlevels"],
        "amrfinderplus_versioned_database": ["value", "name", "db_version", "path"],
    }
    used_tables = {
        opt.attrib["from_data_table"]
        for fname in WRAPPER_FILES
        for opt in ET.parse(TOOLS_DIR / fname).findall(".//options[@from_data_table]")
    }
    assert set(table_cols.keys()) == used_tables

    expected_loc_samples: set[str] = set()
    for t_el in dt_root.findall("./table"):
        tname = t_el.attrib["name"]
        file_el = t_el.find("file")
        assert file_el is not None
        rel_loc = file_el.attrib["path"]
        assert rel_loc.startswith("tool-data/") and rel_loc.endswith(".loc"), (
            f"{tname}: <file path=...> must point to tool-data/<stem>.loc, got {rel_loc!r}"
        )
        sample_p = TOOLS_DIR / f"{rel_loc}.sample"
        assert sample_p.is_file(), f"{tname}: missing shipped sample file {sample_p}"
        expected_loc_samples.add(sample_p.name)

    actual_loc_samples = {p.name for p in (TOOLS_DIR / "tool-data").glob("*.loc.sample")}
    assert actual_loc_samples == expected_loc_samples, (
        f"Stale or unexpected .loc.sample files in tools/focaloop/tool-data: {sorted(actual_loc_samples ^ expected_loc_samples)}"
    )
    assert (TOOLS_DIR / "tool_data_table_conf.xml.test").is_file()
    for t_el in dt_root.findall("./table"):
        tname = t_el.attrib["name"]
        ncols = len(table_cols[tname])
        rel_loc = t_el.find("file").attrib["path"]
        sample_lines = (TOOLS_DIR / f"{rel_loc}.sample").read_text(encoding="utf-8").splitlines()
        sample_rows = [
            ln[1:]
            for ln in sample_lines
            if ln.startswith("#")
            and "\t" in ln
            and len(ln[1:].split("\t")) == ncols
            and ln[1:].split("\t")[0].strip() != "value"
            and not ln[1:].split("\t")[0].strip().startswith("<")
        ]
        assert sample_rows, f"{rel_loc}.sample has no valid {ncols}-column example row"

    # Decision A4: taxonomy_source=auto remains default
    tax_def = root.find(".//conditional[@name='taxonomy_source']/param[@name='source']/option[@selected='true']")
    assert tax_def is not None and tax_def.attrib.get("value") == "auto"

    # Accurate algorithm and bundled-catalog descriptions (no DADA2/RDP overclaims)
    raw_meta = meta_path.read_text(encoding="utf-8")
    assert "8-mer Naive Bayes" not in raw_meta
    assert "exact division-partitioning" not in raw_meta
    assert "falling back transparently" not in raw_meta and "falls back transparently" not in raw_meta
    help_text = root.findtext("help") or ""
    assert "weighted k-NN bootstrap" in help_text
    assert "error-model-guided" in help_text
    assert "4,052" in help_text
    assert "MaAsLin3-like" in help_text
    assert "NCBI RefSeq" in help_text
    assert "marker-gene category counts" in help_text

    # Verify Galaxy ToolDataTableManager loads the REAL uncommented repo .loc.sample rows AND merges cleanly with IUC/BGruening schemas
    gx_data = pytest.importorskip("galaxy.tool_util.data")
    ToolDataTableManager = gx_data.ToolDataTableManager

    with tempfile.TemporaryDirectory() as td_dt:
        td_p = Path(td_dt)
        loc_dir = td_p / "tool-data"
        loc_dir.mkdir()
        for t_el in dt_root.findall("./table"):
            tname = t_el.attrib["name"]
            ncols = len(table_cols[tname])
            rel_loc = t_el.find("file").attrib["path"]
            sample_lines = (TOOLS_DIR / f"{rel_loc}.sample").read_text(encoding="utf-8").splitlines()
            uncommented_rows: list[str] = []
            for ln in sample_lines:
                if ln.startswith("#") and "\t" in ln:
                    candidate = ln[1:]
                    parts = candidate.split("\t")
                    if len(parts) == ncols and parts[0].strip() != "value" and not parts[0].strip().startswith("<"):
                        uncommented_rows.append(candidate)
            assert uncommented_rows, f"{rel_loc}.sample has no valid {ncols}-column example row"
            (td_p / rel_loc).write_text("\n".join(uncommented_rows) + "\n", encoding="utf-8")

        local_conf = td_p / "tool_data_table_conf.xml"
        local_conf.write_text((TOOLS_DIR / "tool_data_table_conf.xml.sample").read_text(encoding="utf-8"), encoding="utf-8")

        iuc_conf = td_p / "iuc_tables.xml"
        iuc_conf.write_text(
            "<tables>"
            "<table name='dada2_taxonomy' comment_char='#'><columns>value, name, path, taxlevels</columns><file path='tool-data/dada2_taxonomy.loc'/></table>"
            "<table name='amrfinderplus_versioned_database' comment_char='#'><columns>value, name, db_version, path</columns><file path='tool-data/amrfinderplus_versioned.loc'/></table>"
            "<table name='sylph_databases' comment_char='#'><columns>value, name, path, clade, sylph_tax_identifier, version</columns><file path='tool-data/sylph_databases.loc'/></table>"
            "</tables>",
            encoding="utf-8",
        )
        tdm = ToolDataTableManager(str(loc_dir), config_filename=str(iuc_conf))
        tdm.load_from_config_file(str(local_conf), str(loc_dir), from_shed_config=False)
        for tname, expected_cols in table_cols.items():
            dt_obj = tdm.data_tables[tname]
            assert list(dt_obj.get_column_name_list()) == expected_cols
            assert len(dt_obj.data) >= 1, f"{tname}: sample row from repo .loc.sample was rejected by ToolDataTableManager"
            assert len(dt_obj.data[0]) == len(expected_cols)

        tdm_test = ToolDataTableManager(
            str(TOOLS_DIR / "test-data" / "tool-data"),
            config_filename=str(TOOLS_DIR / "tool_data_table_conf.xml.test"),
        )
        for tname in table_cols:
            assert len(tdm_test.data_tables[tname].data) >= 1, f"{tname}: test .loc fixture failed to load"


def test_variation_geneloop_chromalign_chromatin_and_query_targeted_fixes() -> None:
    """Verify targeted fixes across variationloop, geneloop, chrom_align, chromatinloop, and focaloop_query."""
    # VariationLoop: multi-BAM --crai override + --max-byte-fraction + distinct cohort test inputs
    vl_root = ET.parse(TOOLS_DIR / "variationloop.xml").getroot()
    vl_cmd = vl_root.findtext("command") or ""
    crai_p = vl_root.find(".//param[@argument='--crai']")
    assert crai_p is not None and crai_p.attrib.get("multiple") == "true"
    assert "$crai_overrides[$idx]" in vl_cmd
    mbf_p = vl_root.find(".//param[@argument='--max-byte-fraction']")
    assert mbf_p is not None and "1.0 = full budget" not in (mbf_p.attrib.get("label") or "")
    assert "--max-byte-fraction" in vl_cmd
    vl_as = vl_root.find(".//param[@argument='--adaptive-stop']")
    assert vl_as is not None and vl_as.attrib.get("checked") == "true" and vl_as.attrib.get("falsevalue") == "--no-adaptive-stop"
    assert "$advanced_options.adaptive_stop" in vl_cmd
    t1_vals = [
        el.attrib.get("value")
        for el in vl_root.findall("./tests/test[1]//collection[@type='paired']/element[@name='forward']")
    ]
    assert len(t1_vals) == 2 and t1_vals[0] != t1_vals[1]

    # GeneLoop: --orphan-orf-scout + per-library and pooled max_frac_spots + protein_source=ncbi default
    gl_root = ET.parse(TOOLS_DIR / "geneloop.xml").getroot()
    gl_cmd = gl_root.findtext("command") or ""
    orf_p = gl_root.find(".//param[@argument='--orphan-orf-scout']")
    assert orf_p is not None and "Evidence-only mode" in (orf_p.attrib.get("help") or "")
    assert "fast_evidence" in (gl_root.findtext("help") or "")
    assert "$advanced_options.orphan_orf_scout" in gl_cmd
    mfs_p = gl_root.find(".//param[@argument='--max-frac-spots']")
    assert mfs_p is not None and "pooled" in (mfs_p.attrib.get("help") or "").lower()
    prot_def = gl_root.find(".//conditional[@name='protein_source']/param[@name='source_type']/option[@selected='true']")
    assert prot_def is not None and prot_def.attrib.get("value") == "ncbi"

    # ChromAlign: Reference alignment identity (QV-scale) wording + non-self test
    ca_root = ET.parse(TOOLS_DIR / "chrom_align.xml").getroot()
    assert "reference alignment identity (qv-scale)" in (ca_root.findtext("description") or "").lower()
    ca_t1 = ca_root.find("./tests/test[1]")
    assert ca_t1 is not None
    asm_v = ca_t1.find("./param[@name='asm_fasta']").attrib["value"]
    ref_v = ca_t1.find("./conditional[@name='ref_source']/param[@name='ref_fasta']").attrib["value"]
    assert asm_v != ref_v

    # ChromatinLoop: 4dn_pairs.gz output, precomputed_pairs -> --assay 'hic', --adaptive-stop, --enable-bio-holdout, 25/50/75/100% waves
    cl_raw = (TOOLS_DIR / "chromatinloop.xml").read_text(encoding="utf-8")
    assert ";" not in cl_raw
    cl_root = ET.parse(TOOLS_DIR / "chromatinloop.xml").getroot()
    cl_cmd = cl_root.findtext("command") or ""
    assert "--assay 'hic'" in cl_cmd and "precomputed_pairs" in cl_cmd
    cl_as = cl_root.find(".//param[@argument='--adaptive-stop']")
    assert cl_as is not None and cl_as.attrib.get("checked") == "true" and cl_as.attrib.get("falsevalue") == "--no-adaptive-stop"
    cl_bh = cl_root.find(".//param[@argument='--enable-bio-holdout']")
    assert cl_bh is not None and cl_bh.attrib.get("checked") == "false" and cl_bh.attrib.get("falsevalue") == "--no-bio-holdout"
    assert "$advanced_options.adaptive_stop" in cl_cmd and "$advanced_options.enable_bio_holdout" in cl_cmd
    pairs_out = cl_root.find("./outputs/data[@name='hic_pairs']")
    assert pairs_out is not None and pairs_out.attrib.get("format") == "4dn_pairs.gz"
    assert "precomputed_pairs" in (pairs_out.findtext("filter") or "")
    peaks_out = cl_root.find("./outputs/data[@name='consensus_peaks']")
    assert peaks_out is not None and "precomputed_pairs" in (peaks_out.findtext("filter") or "")
    cl_help = cl_root.findtext("help") or ""
    assert "12.5%" not in cl_help
    assert "25%" in cl_help and "50%" in cl_help and "75%" in cl_help and "100%" in cl_help
    assert "~C(batch) + condition" in cl_help
    assert "continuous covariates" not in cl_help.lower()
    assert "never independent biological confirmation" in cl_help

    # Focaloop Query: --subject-col, chained --out-state-archive lineage, biological n>=6 opt-in vs technical_concordant, AssemblyLoop confirmed=null
    q_root = ET.parse(TOOLS_DIR / "focaloop_query.xml").getroot()
    q_cmd = q_root.findtext("command") or ""
    assert q_root.find(".//param[@argument='--subject-col']") is not None
    assert "--subject-col" in q_cmd
    q_help = q_root.findtext("help") or ""
    assert "--out-state-archive" in q_help
    assert "n >= 6" in q_help and "--enable-bio-holdout" in q_help
    assert "technical_concordant" in q_help
    assert "confirmed=null" in q_help


@pytest.mark.parametrize("wrapper_name", WRAPPER_FILES)
def test_all_wrappers_pass_galaxy_xsd_and_tool_util_lint_zero_warnings(wrapper_name: str) -> None:
    """Validate every wrapper against galaxy.xsd and galaxy.tool_util.lint with 0 errors and 0 warnings, plus CLI flag parity."""
    _ensure_writable_xdg_cache()
    xml_path = TOOLS_DIR / wrapper_name
    raw_tree = ET.parse(xml_path)

    # 1. Every test-data file referenced in <tests> exists and is < 1 MB (runs even without galaxy-tool-util)
    for t_el in raw_tree.findall("./tests/test"):
        assert t_el.get("expect_num_outputs") is not None
        for p_el in t_el.iter("param"):
            val = p_el.get("value") or ""
            if "/" in val or val.endswith((".zst", ".fa", ".fasta", ".gtf", ".gz", ".tsv", ".bed", ".cram", ".crai", ".fastq")):
                for item in val.split(","):
                    item_s = item.strip()
                    if (TEST_DATA_DIR / item_s).exists() or "/" in item_s or item_s.endswith(".zst"):
                        td_p = TEST_DATA_DIR / item_s
                        assert td_p.is_file(), f"{wrapper_name}: missing test-data {td_p}"
                        assert td_p.stat().st_size < 1_000_000, f"{wrapper_name}: test-data {td_p} >= 1 MB"

    # 2. Every CLI long flag emitted to `focaloop <subcommand>` exists in cli.build_parser() (runs even without galaxy-tool-util)
    parser = cli.build_parser()
    subparsers_action = next(a for a in parser._actions if isinstance(a, cli.argparse._SubParsersAction))
    raw_cmd_text = raw_tree.findtext("command") or ""
    m_sub = re.search(r"\bfocaloop\s+([a-z0-9-]+)", raw_cmd_text)
    assert m_sub is not None
    sub_name = m_sub.group(1)
    sub_parser = subparsers_action.choices[sub_name]
    valid_flags = set(sub_parser._option_string_actions.keys())
    after_sub = raw_cmd_text[m_sub.end():]
    emitted_flags = set(re.findall(r"(?<!\w)(--[a-z0-9][a-z0-9-]*)", after_sub))
    for p_bool in raw_tree.findall(".//inputs//param[@type='boolean']"):
        for bv_attr in ("truevalue", "falsevalue"):
            bv = (p_bool.get(bv_attr) or "").strip()
            if bv.startswith("--"):
                emitted_flags.add(bv)
    unknown_flags = emitted_flags - valid_flags
    assert not unknown_flags, f"{wrapper_name}: unknown CLI flags for `focaloop {sub_name}`: {sorted(unknown_flags)}"

    # 3. Official galaxy.tool_util.lint (0 errors, 0 warnings) + galaxy.xsd validation
    etree = pytest.importorskip("lxml.etree")
    gx_lint = pytest.importorskip("galaxy.tool_util.lint")
    gx_parser = pytest.importorskip("galaxy.tool_util.parser")

    ts = gx_parser.get_tool_source(str(xml_path))
    ctx = gx_lint.LintContext("all")
    gx_lint.lint_tool_source_with(ctx, ts)
    assert not ctx.error_messages, f"{wrapper_name} lint errors: {ctx.error_messages}"
    assert not ctx.warn_messages, f"{wrapper_name} lint warnings: {ctx.warn_messages}"

    xsd_path = next((p for p in XSD_CANDIDATES if p.is_file()), None)
    assert xsd_path is not None, "galaxy.xsd not found at expected path"
    schema = etree.XMLSchema(etree.parse(str(xsd_path)))
    assert schema.validate(ts.xml_tree), f"{wrapper_name} failed galaxy.xsd: {schema.error_log}"


@pytest.mark.parametrize("wrapper_name", WRAPPER_FILES)
def test_all_8_wrappers_share_consumer_grade_single_advanced_accordion_silhouette(wrapper_name: str) -> None:
    """Enforce consumer-grade UI silhouette across all 8 tools: 1 collapsed Advanced options section, radio top steps, 0 orphaned params."""
    xml_path = TOOLS_DIR / wrapper_name
    root = ET.parse(xml_path).getroot()
    inputs_el = root.find("inputs")
    assert inputs_el is not None

    # Exactly ONE <section> across the entire <inputs> tree: name='advanced_options', expanded='false'
    all_sections = root.findall(".//inputs//section")
    assert len(all_sections) == 1, (
        f"{wrapper_name}: expected exactly 1 <section> ('advanced_options'), found {[s.get('name') for s in all_sections]}"
    )
    sec = all_sections[0]
    assert sec.get("name") == "advanced_options"
    assert sec.get("expanded") == "false"

    # Top-level select / conditional selectors use display='radio'
    top_selects = []
    for child in inputs_el:
        if child.tag == "param" and child.get("type") == "select":
            top_selects.append(child)
        elif child.tag == "conditional":
            tp = child.find("param")
            if tp is not None and tp.get("type") == "select":
                top_selects.append(tp)
    assert top_selects, f"{wrapper_name}: expected at least one top-level radio choice"
    for ts_el in top_selects:
        assert ts_el.get("display") == "radio", (
            f"{wrapper_name}: top-level selector {ts_el.get('name') or ts_el.get('argument')} must use display='radio'"
        )

    # Zero orphaned <param> elements across command + configfiles
    cmd_text = root.findtext("command") or ""
    cf_text = "\n".join(cf.text or "" for cf in root.findall("configfiles/configfile"))
    template_text = cmd_text + "\n" + cf_text
    for p_el in inputs_el.iter("param"):
        pname = p_el.get("name") or (p_el.get("argument") or "").lstrip("-").replace("-", "_")
        assert pname, f"{wrapper_name}: <param> missing name and argument"
        assert re.search(r"\b" + re.escape(pname) + r"\b", template_text), (
            f"{wrapper_name}: orphaned param {pname!r} not referenced in <command> or <configfiles>"
        )

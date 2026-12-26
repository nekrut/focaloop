"""Standalone reproducibility, provenance, and hygiene gate for benchmarks/ and figure builders."""
from __future__ import annotations

import ast
import json
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
IWC_HARNESSES = [
    REPO_ROOT / "scripts" / "iwc_epigenetics_harness.py",
    REPO_ROOT / "scripts" / "iwc_microbiome_harness.py",
]


def _is_numeric_ast_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and _is_numeric_ast_expr(node.operand):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and len(node.args) >= 2
        and _is_numeric_ast_expr(node.args[1])
    ):
        return True
    return False


def test_benchmarks_have_no_personal_paths() -> None:
    personal_re = re.compile(r"/(?:media|home|Users)/[^/\s\"',;:)>\]]+|/dev/shm/[A-Za-z0-9_.-]+")
    offenders: list[str] = []
    scan_paths = [p for p in sorted(BENCH_DIR.rglob("*")) if p.is_file()] + IWC_HARNESSES + [Path(__file__).resolve()]
    for p in scan_paths:
        if "__pycache__" in p.parts:
            continue
        if p.suffix.lower() not in {".py", ".json", ".tsv", ".txt", ".md", ".svg", ".bed"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        # Skip regex definitions that themselves define the sanitizer pattern
        for line_no, line in enumerate(txt.splitlines(), 1):
            if "(?:media|home|Users)" in line or "[A-Za-z0-9_.-]+" in line:
                continue
            m = personal_re.search(line)
            if m:
                offenders.append(f"{p.relative_to(REPO_ROOT)}:{line_no}: {m.group(0)}")
    assert not offenders, f"Personal host or scratch paths leaked into benchmarks/ or harnesses: {offenders[:10]}"


def test_benchmark_docs_hygiene_and_strict_json() -> None:
    readme = BENCH_DIR / "README.md"
    prov = BENCH_DIR / "historical_pre051" / "PROVENANCE.md"
    assert readme.is_file(), "Missing benchmarks/README.md"
    assert prov.is_file(), "Missing benchmarks/historical_pre051/PROVENANCE.md"

    for doc in (readme, prov):
        txt = doc.read_text(encoding="utf-8")
        assert ";" not in txt, f"Forbidden semicolon in {doc.relative_to(REPO_ROOT)}"
        assert not re.search(r"\bsiev(e|ing)\b", txt, flags=re.IGNORECASE), (
            f"Forbidden sieve/sieving wording in {doc.relative_to(REPO_ROOT)}"
        )

    stale_duplicates = {
        "manuscript_verified_facts.json",
        "public_cohorts_32g_benchmarks.json",
        "metaloop_public_cohorts_32g_benchmarks.json",
        "j6b_d6300_mags_vs_refs.json",
    }
    for dup in stale_duplicates:
        assert not (BENCH_DIR / "results" / dup).exists(), f"Conflicting duplicate remained in benchmarks/results/{dup}"

    def _reject_nonstandard_json_constant(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 JSON token: {token}")

    result_jsons = sorted((BENCH_DIR / "results").glob("*.json"))
    assert len(result_jsons) == 15
    for rj in result_jsons:
        rdoc = json.loads(rj.read_text(encoding="utf-8"))
        prov_blk = rdoc["provenance"]
        assert prov_blk["git_dirty"] is False, f"Dirty git provenance in {rj.name}: {prov_blk}"
        assert rdoc.get("focaloop_version", prov_blk["focaloop_version"]) in {"0.5.1", "0.5.2", "0.5.3", "0.5.4", "0.5.5", "0.5.6", "0.5.7", "0.5.8"}, (
            f"Unexpected benchmark version in {rj.name}"
        )

    json_files = sorted((BENCH_DIR / "results").rglob("*.json")) + sorted(
        (BENCH_DIR / "historical_pre051").rglob("*.json")
    ) + sorted((BENCH_DIR / "manifests").rglob("*.json"))
    assert len(json_files) >= 35
    for jf in json_files:
        raw = jf.read_text(encoding="utf-8")
        json.loads(raw, parse_constant=_reject_nonstandard_json_constant)


def test_benchmark_scripts_compile_and_expose_clean_git_flag(tmp_path: Path) -> None:
    scripts_dir = BENCH_DIR / "scripts"
    figures_dir = BENCH_DIR / "figures"
    campaign_dir = BENCH_DIR / "historical_pre051" / "campaign_scripts"
    assert (scripts_dir / "query_insdc_archive_census.py").is_file()
    assert (scripts_dir / "classify_iwc_workflows.py").is_file()
    assert (scripts_dir / "_provenance.py").is_file()

    py_files = (
        sorted(scripts_dir.glob("*.py"))
        + sorted(figures_dir.glob("*.py"))
        + sorted(campaign_dir.glob("*.py"))
        + IWC_HARNESSES
    )
    assert len(py_files) >= 24

    for idx, pf in enumerate(py_files):
        assert pf.is_file(), f"Missing expected script: {pf}"
        cfile = tmp_path / f"compiled_{idx}_{pf.stem}.pyc"
        py_compile.compile(str(pf), cfile=str(cfile), doraise=True)

    driver_files = [p for p in sorted(scripts_dir.glob("*.py")) if not p.name.startswith("_")] + IWC_HARNESSES
    for drv in driver_files:
        proc = subprocess.run(
            [sys.executable, "-B", str(drv), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{drv.name} --help failed:\n{proc.stderr}"
        assert "--require-clean-git" in proc.stdout, f"{drv.name} missing --require-clean-git flag in --help"


def test_figure_builders_have_no_numeric_get_fallbacks() -> None:
    fig_scripts = sorted((BENCH_DIR / "figures").glob("build_fig*.py"))
    assert len(fig_scripts) == 9
    offenders: list[str] = []
    for script in fig_scripts:
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and len(node.args) >= 2
                and _is_numeric_ast_expr(node.args[1])
            ):
                offenders.append(f"{script.name}:{node.lineno}: {ast.unparse(node)}")
    assert not offenders, f"Numeric literal .get() fallback forbidden in figure builders: {offenders}"


def test_all_9_figure_scripts_execute_standalone_from_committed_results(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    iso_bench = tmp_path / "benchmarks"
    shutil.copytree(BENCH_DIR / "figures", iso_bench / "figures", symlinks=False)
    shutil.copytree(BENCH_DIR / "results", iso_bench / "results", symlinks=False)
    shutil.copytree(BENCH_DIR / "historical_pre051", iso_bench / "historical_pre051", symlinks=False)
    shutil.copytree(BENCH_DIR / "manifests", iso_bench / "manifests", symlinks=False)

    # Remove pre-existing figure outputs in isolated copy so we prove fresh generation
    for old_out in (iso_bench / "figures").glob("fig*.*"):
        old_out.unlink()

    fig_scripts = sorted((iso_bench / "figures").glob("build_fig*.py"))
    assert len(fig_scripts) == 9, f"Expected 9 figure builders, found {[f.name for f in fig_scripts]}"

    has_svg_raster = bool(shutil.which("rsvg-convert"))
    if not has_svg_raster:
        try:
            import cairosvg  # noqa: F401
            has_svg_raster = True
        except ImportError:
            has_svg_raster = False

    for script in fig_scripts:
        cmd = [sys.executable, "-B", str(script)]
        if script.name == "build_fig1_gdraw.py" and not has_svg_raster:
            cmd.append("--svg-only")
        proc = subprocess.run(cmd, cwd=str(iso_bench / "figures"), capture_output=True, text=True)
        assert proc.returncode == 0, f"{script.name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    svg1 = iso_bench / "figures" / "fig1_focal_loop_architecture.svg"
    assert svg1.is_file() and svg1.stat().st_size > 1000
    svg_txt = svg1.read_text(encoding="utf-8")
    assert "67 Directly Supported" in svg_txt
    assert "23 Partial / Needs Extension" in svg_txt
    assert "69.0% non-viral" in svg_txt
    assert "60.3%" in svg_txt

    expected_stems = [
        "fig2_expressionloop_hero",
        "fig3_variationloop_hero",
        "fig4_geneloop_hero",
        "fig5_assemblyloop_hero",
        "fig6_chromatinloop_hero",
        "fig7_metaloop_hero",
        "fig8_combinatorial_lego_hero",
        "figS1_logan_20papers",
    ]
    if has_svg_raster:
        expected_stems.insert(0, "fig1_focal_loop_architecture")
    for stem in expected_stems:
        pdf_p = iso_bench / "figures" / f"{stem}.pdf"
        png_p = iso_bench / "figures" / f"{stem}.png"
        assert pdf_p.is_file() and pdf_p.stat().st_size > 1000, f"Missing or empty {pdf_p.name}"
        assert png_p.is_file() and png_p.stat().st_size > 1000, f"Missing or empty {png_p.name}"

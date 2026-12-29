"""Ultrareview WS1 regression suite: G5 native cache security & 27/27 ASan/UBSan, G2/G9 container/Bioconda/CI/licenses, and G8 Galaxy 25 deployment."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import pytest
import yaml

from focaloop import _native_cache as nc
from focaloop.assemblyloop import native as asm_native
from focaloop.chromatinloop import native as chrom_native
from focaloop.malariavar.native import _loader as mv_loader
from focaloop.metaloop import native as meta_native
from focaloop.panexpr import _medvedev_compile as pan_compile


REPO_ROOT = Path(__file__).resolve().parent.parent


def _san_env(*, preload_asan: str = "") -> dict[str, str]:
    env = {
        **os.environ,
        "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:abort_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }
    if preload_asan:
        prev = env.get("LD_PRELOAD", "").strip()
        env["LD_PRELOAD"] = f"{preload_asan}:{prev}" if prev else preload_asan
    return env


def _find_libasan(cc: str) -> str:
    for lib_name in ("libasan.so", "libclang_rt.asan-x86_64.so"):
        res = subprocess.run([cc, f"-print-file-name={lib_name}"], capture_output=True, text=True)
        cand = res.stdout.strip()
        if res.returncode == 0 and cand and cand != lib_name and Path(cand).is_file():
            return cand
    return ""


def test_g5_tmp_0777_planted_binary_rejected_in_assemblyloop_and_native_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1. Verify world-writable (`0777`) planted `/tmp` directories and `$PATH` shadowing are rejected."""
    evil_tmp = tmp_path / "shared_tmp"
    evil_tmp.mkdir(mode=0o755)

    fake_prefix = tmp_path / "empty_prefix"
    fake_prefix.mkdir(mode=0o755)
    monkeypatch.setattr(sys, "prefix", str(fake_prefix))
    monkeypatch.setattr(nc, "_CONTAINER_CACHE_ROOTS", (tmp_path / "no_container_root",))
    monkeypatch.setenv("TMPDIR", str(evil_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(evil_tmp))
    for ev in (
        "XDG_CACHE_HOME",
        "FOCALOOP_BUILD_NATIVE_DIR",
        "FOCALOOP_NATIVE_CACHE",
        "FOCALOOP_NATIVE_DIR",
        "FOCALOOP_BIN_CACHE",
    ):
        monkeypatch.delenv(ev, raising=False)

    uid = os.getuid()

    # Case A: Planted legacy `$TMPDIR/focaloop_asm_native_<uid>` (`0777`) with fake script + `.sha256` stamp
    legacy_planted = evil_tmp / f"focaloop_asm_native_{uid}"
    legacy_planted.mkdir(mode=0o700)
    os.chmod(legacy_planted, 0o777)
    for bname in asm_native.ASM_BINS:
        f_script = legacy_planted / bname
        f_script.write_text("#!/bin/sh\necho PLANTED\nexit 0\n", encoding="ascii")
        os.chmod(f_script, 0o755)
        src = asm_native.CSRC_DIR / f"{bname}.c"
        digest = asm_native._source_digest(src, ["-O3", "-std=c99", "-msse4.2", "-mpopcnt"], bname)
        (legacy_planted / f".{bname}.sha256").write_text(f"{digest}\n", encoding="ascii")

    bins = asm_native.ensure_asm_native_bins()
    for bname, exe in bins.items():
        assert legacy_planted not in exe.parents, f"{bname} resolved inside 0777 planted dir!"
        assert (exe.parent.lstat().st_mode & 0o777) == 0o700
        assert (exe.lstat().st_mode & 0o077) == 0
    probe = subprocess.run([str(bins["asm_trim_core"]), "--help"], capture_output=True, text=True)
    assert "PLANTED" not in (probe.stdout + probe.stderr)

    # Case B: Pre-existing `0777` `$TMPDIR/focaloop_native_<uid>` MUST raise PermissionError immediately
    evil_tmp2 = tmp_path / "shared_tmp2"
    evil_tmp2.mkdir(mode=0o755)
    planted_root = evil_tmp2 / f"focaloop_native_{os.geteuid()}"
    planted_root.mkdir(mode=0o700)
    os.chmod(planted_root, 0o777)
    monkeypatch.setenv("TMPDIR", str(evil_tmp2))
    monkeypatch.setattr(tempfile, "tempdir", str(evil_tmp2))

    with pytest.raises(PermissionError, match="world-writable"):
        nc.resolve_user_cache_dir("asm_native")
    with pytest.raises(PermissionError, match="world-writable"):
        asm_native.ensure_asm_native_bins(force=True)

    # Case C: Explicit `0777` cache_dir with planted scripts + stamps MUST raise PermissionError
    with pytest.raises(PermissionError, match="world-writable"):
        asm_native.ensure_asm_native_bins(cache_dir=legacy_planted)

    # Case D: `FOCALOOP_NATIVE_CACHE` pointing at a `0777` directory is rejected by `verify_safe_artifact`
    clean_tmp = tmp_path / "clean_tmp"
    clean_tmp.mkdir(mode=0o700)
    monkeypatch.setenv("TMPDIR", str(clean_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(clean_tmp))
    monkeypatch.setenv("FOCALOOP_NATIVE_CACHE", str(legacy_planted))
    with pytest.raises(PermissionError):
        nc.verify_safe_artifact(legacy_planted / "asm_trim_core", require_per_user_mode=False, require_exec=True)
    assert nc.find_prebuilt_artifact(["asm_trim_core"], require_exec=True) is None

    # Case E: Dummy `.so` in prebuilt dir is rejected by symbol verification; fake `chrom_core` on $PATH is ignored
    good_pre = tmp_path / "fake_prebuilt"
    good_pre.mkdir(mode=0o755)
    os.chmod(good_pre, 0o755)
    plat_arch = f"{sys.platform}_{os.uname().machine.lower()}"
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    dummy_c = tmp_path / "dummy.c"
    dummy_c.write_text("int unrelated_symbol(void) { return 0; }\n", encoding="ascii")
    dummy_so = good_pre / f"libust_{plat_arch}{ext}"
    cc = nc.pick_c_compiler()[0]
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(dummy_c), "-o", str(dummy_so)], check=True)
    os.chmod(dummy_so, 0o755)
    monkeypatch.setenv("FOCALOOP_NATIVE_CACHE", str(good_pre))
    real_ust = mv_loader.ensure_shared_lib("libust", ["ust_kernel.c"], use_openmp=False)
    assert real_ust != dummy_so

    path_trap = tmp_path / "evil_path_bin"
    path_trap.mkdir(mode=0o755)
    fake_chrom = path_trap / "chrom_core"
    fake_chrom.write_text("#!/bin/sh\necho 'Usage: chrom_core fake'\nexit 0\n", encoding="ascii")
    os.chmod(fake_chrom, 0o755)
    monkeypatch.setenv("PATH", f"{path_trap}:{os.environ.get('PATH', '')}")
    c_bin = chrom_native.ensure_chrom_bin("chrom_core", use_openmp=False)
    assert c_bin.resolve() != fake_chrom.resolve()

    # Case F: MetaLoop fallback dirs never write into `site-packages/.native_cache`
    pkg_dir = Path(meta_native.__file__).resolve().parent
    for fb in meta_native._fallback_exec_dirs():
        assert pkg_dir not in fb.resolve().parents and fb.resolve() != (pkg_dir / ".native_cache").resolve()


def test_g5_readonly_container_cache_and_unreadable_dir_no_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2. Verify read-only container caches load cleanly and unreadable cache dirs never raise PermissionError."""
    ro_root = tmp_path / "opt_sim" / "focaloop"
    ro_cache = ro_root / "native_cache"
    ro_cache.mkdir(parents=True, mode=0o755)
    unreadable_dir = tmp_path / "unreadable_cache"
    unreadable_dir.mkdir(mode=0o700)

    # Precompile a tiny shared library and an AssemblyLoop binary into `ro_cache`, then freeze `0555`
    cc = nc.pick_c_compiler()[0]
    ext = nc.lib_ext()
    c_src = tmp_path / "ro_kern.c"
    c_src.write_text("int ro_answer(void) { return 77; }\n", encoding="ascii")
    ro_so = ro_cache / f"libro_kern{ext}"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(c_src), "-o", str(ro_so)], check=True)
    os.chmod(ro_so, 0o555)
    nc.write_artifact_stamp(ro_so, "deadbeefcafebabe1234", per_user_only=False)
    os.chmod(ro_cache / f".{ro_so.name}.sha256", 0o444)

    asm_trim_ro = ro_cache / "asm_trim_core"
    subprocess.run(
        [cc, "-O2", "-std=c99", str(asm_native.CSRC_DIR / "asm_trim_core.c"), "-lm", "-o", str(asm_trim_ro)],
        check=True,
    )
    os.chmod(asm_trim_ro, 0o555)

    try:
        os.chmod(unreadable_dir, 0o000)
        os.chmod(ro_cache, 0o555)
        os.chmod(ro_root, 0o555)
        os.chmod(ro_root.parent, 0o555)

        monkeypatch.setattr(nc, "_CONTAINER_CACHE_ROOTS", (ro_root,))
        monkeypatch.setenv("FOCALOOP_NATIVE_CACHE", str(unreadable_dir))
        monkeypatch.delenv("FOCALOOP_BUILD_NATIVE_DIR", raising=False)

        # Unreadable FOCALOOP_NATIVE_CACHE must NOT raise PermissionError; falls through to `extra_dirs=[ro_cache]`!
        found = nc.find_prebuilt_artifact(
            [ro_so.name],
            extra_dirs=(ro_cache,),
            expected_sha256="deadbeefcafebabe",
        )
        assert found == ro_so
        lib = nc.load_verified_cdll(found, require_per_user_mode=False, expected_sha256="deadbeefcafebabe")
        assert lib.ro_answer() == 77

        # Mismatched SHA-256 sidecar stamp must be rejected cleanly
        assert (
            nc.find_prebuilt_artifact(
                [ro_so.name],
                extra_dirs=(ro_cache,),
                expected_sha256="0000000000000000",
            )
            is None
        )

        # Simulate Singularity/Apptainer non-owner `mambauser` UID (57439) on read-only `/opt/focaloop/native_cache`
        real_stat = Path.stat
        euid = os.geteuid()

        class _FakeStat:
            def __init__(self, st: os.stat_result, uid_override: int) -> None:
                self._st = st
                self.st_uid = uid_override
                self.st_gid = st.st_gid
                self.st_mode = st.st_mode
                self.st_mtime = st.st_mtime
                self.st_nlink = st.st_nlink

        def _patched_stat(self_p: Path, *args, **kwargs):
            st = real_stat(self_p, *args, **kwargs)
            s = str(self_p)
            if s.startswith(str(ro_root)):
                return _FakeStat(st, 57439)
            if s == str(ro_root.parent):
                return _FakeStat(st, euid)
            return st

        monkeypatch.setattr(Path, "stat", _patched_stat)
        verified_bin = nc.verify_safe_artifact(asm_trim_ro, require_per_user_mode=False, require_exec=True)
        assert verified_bin == asm_trim_ro
    finally:
        for p in (ro_root.parent, ro_root, ro_cache, unreadable_dir):
            if p.exists():
                os.chmod(p, 0o700)


def test_g5_all_27_c_sources_compile_and_run_under_asan_ubsan(tmp_path: Path) -> None:
    """3. Compile ALL 27 `.c` sources under `-fsanitize=address,undefined` and exercise the 3 uncovered kernels."""
    all_c = sorted((REPO_ROOT / "focaloop").rglob("*.c"))
    assert len(all_c) == 27, f"Expected 27 .c files, found {len(all_c)}: {[p.name for p in all_c]}"

    cc = nc.pick_c_compiler()[0]
    san_flags = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    libasan = _find_libasan(cc)
    out_dir = tmp_path / "asan_all27"
    out_dir.mkdir(mode=0o700)
    compiled_c: set[Path] = set()

    def _build_target(
        name: str,
        srcs: list[Path],
        *,
        shared: bool,
        c99: bool = True,
        inc_dirs: list[Path] | None = None,
        libs: list[str] | None = None,
    ) -> Path:
        ext = nc.lib_ext() if shared else ""
        out_p = out_dir / f"{name}{ext}"
        cmd = [
            cc,
            *(["-std=c99", "-D_POSIX_C_SOURCE=200809L", "-D_DEFAULT_SOURCE"] if c99 else []),
            *san_flags,
            *(["-shared", "-fPIC"] if shared else []),
            *[f"-I{d}" for d in (inc_dirs or [])],
            *[str(s) for s in srcs],
            *(libs or ["-lm"]),
            "-o",
            str(out_p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, f"ASan/UBSan compile failed for {name}: {res.stderr}"
        for s in srcs:
            compiled_c.add(s.resolve())
        return out_p

    # --- A. Build & exercise the 3 previously uncovered C sources ---
    # A1. `asm_logan_yak_core.c`
    yak_bin = _build_target(
        "asm_logan_yak_core_asan",
        [REPO_ROOT / "focaloop/assemblyloop/csrc/asm_logan_yak_core.c"],
        shared=False,
    )
    long_seq = "ACGTACGTACGTACGTACGTACGTACGTACG" * 2400  # >74 kb -> exercises `realloc` growth loop
    yak_in = (
        ">0 ka:f:1.1\n" + ("ACGT" * 20) + "\n"
        ">1 ka:f:3.8\n" + ("TGCA" * 16) + "\n"
        ">2_untagged\n" + long_seq[:64] + "\n" + long_seq[64:] + "\n"
    )
    r_yak = subprocess.run(
        [str(yak_bin), "--min-ka", "2.0", "--max-mult", "15", "--k", "31"],
        input=yak_in,
        capture_output=True,
        text=True,
        env=_san_env(),
        timeout=30,
    )
    assert r_yak.returncode == 0, r_yak.stderr
    emitted_hdrs = [ln for ln in r_yak.stdout.splitlines() if ln == ">u"]
    # record 0 filtered (ka=1.1 < 2.0), record 1 emitted round(3.8)=4x, record 2 untagged emitted 12x -> 16 total
    assert len(emitted_hdrs) == 16

    # A2. `prep_expr_unitigs.c`
    prep_expr_bin = _build_target(
        "prep_expr_unitigs_asan",
        [REPO_ROOT / "focaloop/panexpr/csrc/prep_expr_unitigs.c"],
        shared=False,
    )
    tiled_seq = "ACGT" * 1700  # 6,800 bp > MAX_UNITIG_TILE (2500) -> exercises multi-tile overlap emitter
    prep_in = (
        ">0 ka:f:0.8\n" + ("ACGT" * 25) + "\n"
        ">1 ka:f:14.25\n" + ("ACGT" * 50) + "\n"
        ">2 ka:f:9.50\n" + tiled_seq + "\n"
    )
    r_prep = subprocess.run(
        [str(prep_expr_bin), "1.5"],
        input=prep_in,
        capture_output=True,
        text=True,
        env=_san_env(),
        timeout=30,
    )
    assert r_prep.returncode == 0, r_prep.stderr
    prep_stats = json.loads(r_prep.stderr.strip().splitlines()[-1])
    assert prep_stats["n_unitigs"] == 3 and prep_stats["kept_unitigs"] >= 4
    assert ">2c0_950" in r_prep.stdout and ">1_1425" in r_prep.stdout

    # A3. `sam_unordered_core.c`
    sam_so = _build_target(
        "libsam_unordered_asan",
        [REPO_ROOT / "focaloop/panexpr/sam_unordered_core.c"],
        shared=True,
    )
    sam_file = tmp_path / "mini.sam"
    sam_file.write_text(
        "@HD\tVN:1.6\tSO:unsorted\n"
        "@SQ\tSN:txA\tLN:500\n"
        "@SQ\tSN:txB\tLN:500\n"
        "s0|r0/1\t99\ttxA\t10\t60\t50M\t=\t120\t160\t" + ("A" * 50) + "\t" + ("I" * 50) + "\tAS:i:95\n"
        "s0|r0/2\t147\ttxA\t120\t60\t50M\t=\t10\t-160\t" + ("T" * 50) + "\t" + ("I" * 50) + "\tAS:i:92\n"
        "s0|r0/1\t355\ttxB\t10\t10\t50M\t=\t120\t160\t" + ("A" * 50) + "\t" + ("I" * 50) + "\tAS:i:80\n"
        "s0|r1\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\tIIII\n",
        encoding="ascii",
    )
    if libasan:
        py_driver = (
            "import ctypes, os, sys\n"
            "class Res(ctypes.Structure):\n"
            "    _fields_ = [('n_reads', ctypes.c_uint64), ('n_refs', ctypes.c_uint32),\n"
            "                ('ref_names_len', ctypes.c_uint32), ('ref_names_buf', ctypes.c_void_p),\n"
            "                ('n_mapped_queries', ctypes.c_uint64), ('records_len', ctypes.c_uint64),\n"
            "                ('records_buf', ctypes.c_void_p)]\n"
            "lib = ctypes.CDLL(sys.argv[1])\n"
            "lib.sam_parse_fd.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_double]\n"
            "lib.sam_parse_fd.restype = ctypes.POINTER(Res)\n"
            "lib.sam_free_result.argtypes = [ctypes.POINTER(Res)]\n"
            "fd = os.open(sys.argv[2], os.O_RDONLY)\n"
            "ptr = lib.sam_parse_fd(fd, 1, b'AS:i:', 5, 1.0)\n"
            "os.close(fd)\n"
            "assert bool(ptr) and ptr.contents.n_reads == 2 and ptr.contents.n_mapped_queries == 1 and ptr.contents.n_refs == 2\n"
            "lib.sam_free_result(ptr)\n"
        )
        r_sam = subprocess.run(
            [sys.executable, "-c", py_driver, str(sam_so), str(sam_file)],
            capture_output=True,
            text=True,
            env=_san_env(preload_asan=libasan),
            timeout=30,
        )
        assert r_sam.returncode == 0, r_sam.stderr

    # --- B. Compile & smoke-exercise the remaining 24 `.c` sources so 27/27 are verified under ASan/UBSan ---
    standalone_exes = [
        ("asm_decon_asan", [REPO_ROOT / "focaloop/assemblyloop/csrc/asm_decon_core.c"], ["-lm"], ["--help"], (0, 1, 2)),
        ("asm_hic_asm_asan", [REPO_ROOT / "focaloop/assemblyloop/csrc/asm_hic_core.c"], ["-lpthread", "-lm"], ["--help"], (0,)),
        ("asm_trim_asan", [REPO_ROOT / "focaloop/assemblyloop/csrc/asm_trim_core.c"], ["-lm"], ["--help"], (0, 1, 2)),
        ("chrom_hic_asan", [REPO_ROOT / "focaloop/chromatinloop/csrc/asm_hic_core.c"], ["-lpthread", "-lm"], ["--help"], (0,)),
        ("chrom_core_asan", [REPO_ROOT / "focaloop/chromatinloop/csrc/chrom_core.c"], ["-lpthread", "-lm"], ["--help"], (0,)),
        ("glcore_asan", [REPO_ROOT / "focaloop/geneloop/glcore/glcore.c"], ["-lpthread", "-lm"], ["--help"], (0, 1, 2)),
        ("logan_var_pileup_asan", [REPO_ROOT / "focaloop/malariavar/native/logan_var_pileup.c"], ["-lm"], [], (0, 1, 2)),
        ("prep_unitigs_mv_asan", [REPO_ROOT / "focaloop/malariavar/native/prep_unitigs_filt_adapt.c"], ["-lm"], [], (0, 1, 2)),
        ("expr_sam_ec_v2_asan", [REPO_ROOT / "focaloop/panexpr/csrc/expr_sam_ec_v2.c"], ["-lm"], [], (0, 1, 2)),
        (
            "meta_depth_stream_asan",
            [
                REPO_ROOT / "focaloop/metaloop/csrc/meta_depth_core.c",
                REPO_ROOT / "focaloop/metaloop/csrc/meta_amr_strain_core.c",
                REPO_ROOT / "focaloop/metaloop/csrc/meta_depth_stream_main.c",
            ],
            ["-lm"],
            [],
            (0, 2),
        ),
    ]
    for tname, srcs, libs, args, ok_rcs in standalone_exes:
        inc = [srcs[0].parent]
        exe_p = _build_target(tname, srcs, shared=False, inc_dirs=inc, libs=libs)
        r_exe = subprocess.run([str(exe_p), *args], input="", capture_output=True, text=True, env=_san_env(), timeout=20)
        assert r_exe.returncode in ok_rcs, f"{tname} crashed under ASan/UBSan (rc={r_exe.returncode}): {r_exe.stderr}"

    mv_dir = REPO_ROOT / "focaloop/malariavar/native"
    pan_dir = REPO_ROOT / "focaloop/panexpr"
    meta_dir = REPO_ROOT / "focaloop/metaloop/csrc"
    shared_targets = [
        ("liborf_scout_asan", [REPO_ROOT / "focaloop/geneloop/csrc/orf_scout.c"], [], ["-lm"]),
        ("mv_dothash_asan", [mv_dir / "dothash_sketch.c"], [mv_dir], ["-lpthread", "-lm"]),
        ("mv_island_pc_asan", [mv_dir / "island_pc_core.c"], [mv_dir], ["-lpthread", "-lm"]),
        ("mv_pla_sieve_asan", [mv_dir / "pla_sieve.c"], [mv_dir], ["-lpthread", "-lm"]),
        ("mv_ust_asan", [mv_dir / "ust_kernel.c"], [mv_dir], ["-lpthread", "-lm"]),
        ("mv_varloop_asan", [mv_dir / "varloop_core.c"], [mv_dir], ["-lpthread", "-lm"]),
        ("pan_dothash_asan", [pan_dir / "dothash_sketch.c"], [pan_dir], ["-lm"]),
        ("pan_island_pc_asan", [pan_dir / "island_pc_core.c"], [pan_dir], ["-lm"]),
        ("pan_ust_asan", [pan_dir / "ust_kernel.c"], [pan_dir], ["-lm"]),
        (
            "meta_core_asan",
            [
                meta_dir / "meta_sensor_core.c",
                meta_dir / "meta_asv_core.c",
                meta_dir / "meta_host_core.c",
                meta_dir / "meta_amr_strain_core.c",
                meta_dir / "meta_depth_core.c",
            ],
            [meta_dir],
            ["-lm"],
        ),
    ]
    built_sos: list[Path] = []
    for sname, srcs, inc, libs in shared_targets:
        built_sos.append(_build_target(sname, srcs, shared=True, inc_dirs=inc, libs=libs))

    if libasan:
        dlopen_check = (
            "import ctypes, sys\n"
            "for p in sys.argv[1:]:\n"
            "    ctypes.CDLL(p)\n"
        )
        r_dl = subprocess.run(
            [sys.executable, "-c", dlopen_check, *(str(p) for p in built_sos)],
            capture_output=True,
            text=True,
            env=_san_env(preload_asan=libasan),
            timeout=30,
        )
        assert r_dl.returncode == 0, r_dl.stderr

    expected_all = {p.resolve() for p in all_c}
    assert compiled_c == expected_all, f"Uncovered C sources: {expected_all - compiled_c}"


def test_g8_galaxy25_config_upload_routing_setup_and_legacy_blueprints(tmp_path: Path) -> None:
    """4. Verify `galaxy_25_focaloop.yml` upload/assembly destinations, SQLite single-worker safety, CVMFS bind, and 0.5.3 metadata."""
    gx_cfg = yaml.safe_load((REPO_ROOT / "galaxy" / "galaxy_25_focaloop.yml").read_text(encoding="utf-8"))
    gx = gx_cfg["galaxy"]

    # Invalid `max_upload_size` removed; SQLite single-process Gravity defaults enforced
    assert "max_upload_size" not in gx
    assert gx_cfg["gravity"]["gunicorn"]["workers"] == 1
    assert gx_cfg["gravity"]["handlers"]["handler"]["processes"] == 1

    # Container resolvers use cached_explicit_singularity pointing at __GALAXY_ROOT__/images
    resolvers = gx["container_resolvers"]
    assert resolvers[0]["type"] == "cached_explicit_singularity"
    assert resolvers[0]["cache_directory"] == "__GALAXY_ROOT__/images"

    # Execution environments define non-container `local_env`, standard `apptainer_local`, and high-RAM `apptainer_assembly`
    envs = gx["job_config"]["execution"]["environments"]
    assert "local_env" in envs
    assert envs["local_env"]["singularity_enabled"] is False
    assert envs["local_env"]["require_container"] is False
    assert envs["apptainer_local"]["require_container"] is True
    assert envs["apptainer_local"]["singularity_volumes"] == "__SINGULARITY_VOLUMES__"
    assert envs["apptainer_assembly"]["require_container"] is True
    asm_env_map = {e["name"]: e["value"] for e in envs["apptainer_assembly"]["env"]}
    assert asm_env_map["GALAXY_MEMORY_MB"] == "__ASSEMBLY_MEMORY_MB__"

    tool_routes = {entry["id"]: entry["environment"] for entry in gx["job_config"]["tools"]}
    assert tool_routes.get("__DATA_FETCH__") == "local_env"
    assert tool_routes.get("upload1") == "local_env"
    assert tool_routes.get("focaloop_assemblyloop") == "apptainer_assembly"
    assert gx["admin_users"] == "__ADMIN_EMAIL__"
    assert gx["tool_data_table_config_path"] == "__GALAXY_ROOT__/config/tool_data_table_conf.xml"

    # Setup script checks: prebuilt client enabled, automatic /cvmfs:/cvmfs:ro bind, data-table config + high-RAM assembly parameter
    setup_txt = (REPO_ROOT / "galaxy" / "setup_galaxy25.sh").read_text(encoding="utf-8")
    assert "--skip-client-build" not in setup_txt
    assert "GALAXY_INSTALL_PREBUILT_CLIENT=1" in setup_txt
    assert "${GALAXY_ADMIN_EMAIL:-admin@example.org}" in setup_txt
    assert "/cvmfs:/cvmfs:ro" in setup_txt
    assert "config/tool_data_table_conf.xml" in setup_txt
    assert "GALAXY_ASSEMBLY_MEMORY_MB" in setup_txt
    assert "0.5.6" in setup_txt and "0.5.0" not in setup_txt

    # Deploy README checks: accurate 0.5.6 docs, no galaxyproject:0.3.0, no Galaxy 27.0 claims, no max_upload_size
    deploy_md = (REPO_ROOT / "galaxy" / "README_galaxy25_deploy.md").read_text(encoding="utf-8")
    assert "ghcr.io/nekrut/focaloop:0.5.6" in deploy_md
    assert "galaxyproject/focaloop" not in deploy_md
    assert "Galaxy 27.0" not in deploy_md
    assert "max_upload_size" not in deploy_md

    # Legacy geneloop XML & UDT do NOT offer `force`; bait UDT passes `--run-ids`
    gl_xml = ET.parse(REPO_ROOT / "blueprints" / "geneloop" / "galaxy_tool.xml").getroot()
    gl_logan_vals = [
        o.attrib["value"]
        for o in gl_xml.findall(".//param[@name='logan_mode']/option")
    ]
    assert "force" not in gl_logan_vals
    assert "logan_only" in gl_logan_vals

    gl_udt = yaml.safe_load((REPO_ROOT / "blueprints" / "geneloop" / "galaxy_udt.yml").read_text(encoding="utf-8"))
    udt_logan = next(p for p in gl_udt["inputs"] if p["name"] == "logan_mode")
    assert all(o["value"] != "force" for o in udt_logan["options"])

    bait_udt = yaml.safe_load((REPO_ROOT / "blueprints" / "focaloop_bait" / "galaxy_udt.yml").read_text(encoding="utf-8"))
    assert "--run-ids" in bait_udt["shell_command"]

    # pyproject.toml + MANIFEST.in ship pure-MIT Python package (zero bundled non-MIT data) with DATA_LICENSES.md provenance doc
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["version"] == "0.5.6"
    assert pyproj["project"]["license"] == "MIT"
    assert set(pyproj["project"]["license-files"]) >= {"LICENSE", "DATA_LICENSES.md"}
    assert "focaloop.metaloop.data" not in pyproj["tool"]["setuptools"]["packages"]
    assert "focaloop.assemblyloop.data" not in pyproj["tool"]["setuptools"]["packages"]
    assert "pydeseq2>=0.7.0" in pyproj["project"]["optional-dependencies"]["engines"]
    assert "h5py>=3.12.1" in pyproj["project"]["dependencies"]

    manifest_in = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "DATA_LICENSES.md" in manifest_in
    assert "tools/focaloop/test-data" in manifest_in


def test_g2_g9_ci_container_bioconda_and_data_licenses() -> None:
    """5. Verify `ci-release.yml` strict tag guard, `environment.yml`==`macros.xml` parity, `DATA_LICENSES.md` SHA-256s, and `meta.yaml`."""
    # A. ci-release.yml: dynamic pyproject version, strict tag-only :0.5.3 publish guard, HIFIASM_STREAM_BIN + HIFIASM_VANILLA_BIN, full pytest suite, Galaxy XSD/lint WARN
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci-release.yml"
    ci_raw = ci_path.read_text(encoding="utf-8")
    assert "0.4.1" not in ci_raw and "0.5.0" not in ci_raw
    assert "pyproject.toml" in ci_raw
    assert "steps.pkg_ver.outputs.version" in ci_raw
    assert "docker manifest inspect" in ci_raw
    assert "steps.tag_guard.outputs.push_pkg_ver" in ci_raw
    assert "refs/heads/main" in ci_raw
    assert "refusing to overwrite existing tag" in ci_raw
    assert "HIFIASM_STREAM_BIN" in ci_raw and "HIFIASM_VANILLA_BIN" in ci_raw
    assert 'fail_level="WARN"' in ci_raw
    assert "galaxy.xsd" in ci_raw and "lint_tool_source" in ci_raw
    ci_doc = yaml.safe_load(ci_raw)
    assert "concurrency" in ci_doc["jobs"]["container"]
    test_steps_txt = "\n".join(str(s.get("run", "")) for s in ci_doc["jobs"]["test"]["steps"])
    assert "pytest -q tests" in test_steps_txt

    # B. container/environment.yml: exact `=` pins, kallisto=0.51.1, pydeseq2=0.7.0, kraken2, fastga>=1.5, and 100% parity with macros.xml
    env_doc = yaml.safe_load((REPO_ROOT / "container" / "environment.yml").read_text(encoding="utf-8"))
    deps = env_doc["dependencies"]
    assert isinstance(deps, list) and len(deps) >= 55
    dep_map: dict[str, str] = {}
    for spec in deps:
        assert isinstance(spec, str)
        assert ">=" not in spec and "<" not in spec, f"Unpinned range spec in container/environment.yml: {spec}"
        assert "=" in spec, f"Bare unpinned spec in container/environment.yml: {spec}"
        pkg, ver = spec.split("=", 1)
        dep_map[pkg.strip()] = ver.strip()

    assert "kallisto" not in dep_map
    assert dep_map["pydeseq2"] == "0.7.0"
    assert "kraken2" in dep_map
    assert "fastga" in dep_map and tuple(int(x) for x in dep_map["fastga"].split(".")[:2]) >= (1, 5)

    macros_root = ET.parse(REPO_ROOT / "tools" / "focaloop" / "macros.xml").getroot()
    container_only = {"focaloop": "0.5.6", "hifiasm": "0.25.0", "compleasm": "0.2.10", "kallisto": "0.51.1"}
    for req_el in macros_root.findall(".//requirement[@type='package']"):
        rpkg = (req_el.text or "").strip()
        rver = (req_el.attrib.get("version") or "").strip().replace("@TOOL_VERSION@", "0.5.6")
        assert rpkg != "xsra", "Nonexistent Bioconda package 'xsra' must not appear in macros.xml"
        if rpkg in container_only:
            assert rver == container_only[rpkg]
        else:
            assert dep_map.get(rpkg) == rver, f"macros.xml {rpkg}={rver} != environment.yml {dep_map.get(rpkg)}"

    # C. Dockerfile & Apptainer.def: kraken2 + FastGA + SQUINT smoke tests, pinned 40-char commit SHAs, stamp_prebuilt_directory, LicenseRef-Mixed-MIT-GPL-CCBY-NC
    for cfile in (REPO_ROOT / "container" / "Dockerfile", REPO_ROOT / "container" / "Apptainer.def"):
        ctxt = cfile.read_text(encoding="utf-8")
        assert "kraken2 --version" in ctxt
        assert "FastGA" in ctxt
        assert "8b79304b0b881c364ab3d8388a1a8701aed39289" in ctxt
        assert "squint -V" in ctxt
        assert "focaloop backfillloop --help" in ctxt
        assert "LicenseRef-Mixed-MIT-GPL-CCBY-NC" in ctxt
        assert "DATA_LICENSES.md" in ctxt
        assert "stamp_prebuilt_directory" in ctxt
        assert re.search(r"\b[0-9a-f]{40}\b", ctxt), f"Missing 40-hex commit SHA pin in {cfile.name}"

    # D. DATA_LICENSES.md: zero bundled non-MIT files in focaloop/, documents euk_rrna_core.fa + external data_assets manifest SHA-256s; obeys prose rules
    from focaloop.data_assets import DATA_ASSETS, DATA_BUNDLE_SHA256

    dl_path = REPO_ROOT / "DATA_LICENSES.md"
    assert dl_path.is_file()
    dl_txt = dl_path.read_text(encoding="utf-8")
    assert ";" not in dl_txt
    assert not re.search(r"\bsiev", dl_txt, re.IGNORECASE)
    assert DATA_BUNDLE_SHA256 in dl_txt
    in_tree_data = [
        data_file
        for data_file in sorted((REPO_ROOT / "focaloop").rglob("*"))
        if data_file.is_file() and "data" in data_file.parts and data_file.suffix not in (".py", ".pyc")
    ]
    assert [str(p.relative_to(REPO_ROOT)) for p in in_tree_data] == ["focaloop/geneloop/data/euk_rrna_core.fa"]
    for data_file in in_tree_data:
        rel_p = str(data_file.relative_to(REPO_ROOT))
        actual_sha = hashlib.sha256(data_file.read_bytes()).hexdigest()
        assert rel_p in dl_txt, f"Bundled data file {rel_p} undocumented in DATA_LICENSES.md"
        assert actual_sha in dl_txt, f"SHA-256 mismatch or missing hash for {rel_p} in DATA_LICENSES.md"
    for spec in DATA_ASSETS.values():
        assert spec.key in dl_txt, f"External data asset {spec.key} undocumented in DATA_LICENSES.md"
        assert spec.sha256 in dl_txt, f"External data asset SHA-256 missing for {spec.key} in DATA_LICENSES.md"
    for ext_asset in ("Tiberius", "hifiasm", "xsra", "SQUINT", "8b79304b0b881c364ab3d8388a1a8701aed39289", "Themisto", "MetaPhlAn 4", "ChocoPhlAn", "BUSCO", "OrthoDB"):
        assert ext_asset in dl_txt

    # E. packaging/bioconda/meta.yaml + build.sh multi-output split validity, MIT license, stdlib('c'), headerpad, no xsra
    meta_path = REPO_ROOT / "packaging" / "bioconda" / "meta.yaml"
    build_sh_path = REPO_ROOT / "packaging" / "bioconda" / "build.sh"
    assert meta_path.is_file() and build_sh_path.is_file()
    meta_raw = meta_path.read_text(encoding="utf-8")
    assert '{% set version = "0.5.6" %}' in meta_raw
    assert "stdlib('c')" in meta_raw
    rendered = re.sub(r"\{%.*?%\}", "", meta_raw)
    rendered = rendered.replace("{{ name|lower }}", "focaloop").replace("{{ version }}", "0.5.6")
    rendered = re.sub(r"\{\{.*?\}\}", "conda_macro", rendered)
    meta_doc = yaml.safe_load(rendered)
    assert meta_doc["package"]["name"] == "focaloop-suite"
    assert meta_doc["package"]["version"] == "0.5.6"
    assert meta_doc["about"]["license"] == "MIT"

    outputs = meta_doc["outputs"]
    out_names = [o["name"] for o in outputs]
    assert out_names == [
        "focaloop-core",
        "focaloop-expression",
        "focaloop-variation",
        "focaloop-gene",
        "focaloop-assembly",
        "focaloop-chromatin",
        "focaloop-meta",
        "focaloop",
    ]
    run_pkgs: set[str] = set()
    for out in outputs:
        assert out["about"]["license"] == "MIT"
        for item in out.get("requirements", {}).get("run", []):
            tok = str(item).split()[0].strip()
            if tok != "conda_macro":
                run_pkgs.add(tok)
    assert "xsra" not in run_pkgs
    assert "kallisto" not in run_pkgs
    required_bins = {
        "samtools",
        "bcftools",
        "htslib",
        "minimap2",
        "strobealign",
        "bwa",
        "bwa-mem2",
        "hisat2",
        "stringtie",
        "miniprot",
        "trnascan-se",
        "infernal",
        "salmon",
        "piscem",
        "kraken2",
        "megahit",
        "metabat2",
        "fastga",
        "yahs",
        "hifiasm",
        "compleasm",
        "cooler",
        "h5py",
        "pydeseq2",
        "zstd",
    }
    missing_bins = required_bins - run_pkgs
    assert not missing_bins, f"Missing required runtime deps in Bioconda meta.yaml: {sorted(missing_bins)}"

    build_sh = build_sh_path.read_text(encoding="utf-8")
    assert "scripts/build_native.py" in build_sh and "--no-deps" in build_sh
    assert "-Wl,-headerpad_max_install_names" in build_sh
    assert "-Wl,-headerpad_max_install_names" in (REPO_ROOT / "scripts" / "build_native.py").read_text(encoding="utf-8")


def test_pretag_audit_logan_geneloop_native_ssrf_and_chromatin_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify G5 in logan_var/logan_expr/orf_scout/sieve_syncmer, G7 archive allowlist across runners, and ChromatinLoop XML default."""
    from focaloop import galaxy_runners, runners_expression, runners_variation
    from focaloop.geneloop import orf_scout, sieve_syncmer
    from focaloop.malariavar import logan_var
    from focaloop.panexpr import logan_expr

    # 1. G5: `$PATH` shadowing and `0777` cache directories rejected in logan_var, logan_expr, orf_scout, and sieve_syncmer
    evil_path = tmp_path / "evil_path"
    evil_path.mkdir(mode=0o755)
    for bname in ("prep_unitigs_filt_adapt", "logan_var_pileup", "prep_expr_unitigs", "expr_sam_ec_v2", "glcore"):
        fp = evil_path / bname
        fp.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
        os.chmod(fp, 0o755)
    monkeypatch.setenv("PATH", f"{evil_path}:{os.environ.get('PATH', '')}")

    evil_cache = tmp_path / "evil_cache"
    evil_cache.mkdir(mode=0o777)
    planted_prep = evil_cache / "prep_unitigs_filt_adapt"
    planted_prep.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
    os.chmod(planted_prep, 0o755)
    os.chmod(evil_cache, 0o777)

    clean_cache = tmp_path / "clean_cache"
    clean_cache.mkdir(mode=0o700)
    monkeypatch.setenv("FOCALOOP_NATIVE_CACHE", str(evil_cache))
    monkeypatch.setenv("FOCALOOP_BIN_CACHE", str(clean_cache))
    # Prebuilt lookup rejects `0777` `evil_cache` and never returns `planted_prep`, compiling into `clean_cache` if unbuilt
    prep_pre, pile_pre = logan_var.ensure_var_logan_bins()
    assert prep_pre.resolve() != planted_prep.resolve()
    assert prep_pre.resolve() != (evil_path / "prep_unitigs_filt_adapt").resolve()
    assert pile_pre.resolve() != (evil_path / "logan_var_pileup").resolve()
    assert (prep_pre.stat().st_mode & 0o022) == 0

    # Forced compilation into a `0777` `FOCALOOP_BIN_CACHE` raises PermissionError immediately
    nat_dir = Path(logan_var.__file__).resolve().parent / "native"
    monkeypatch.setenv("FOCALOOP_BIN_CACHE", str(evil_cache))
    with pytest.raises(PermissionError, match="world-writable"):
        logan_var._ensure_c_binary("prep_unitigs_filt_adapt", nat_dir / "prep_unitigs_filt_adapt.c", force=True)

    monkeypatch.setenv("FOCALOOP_BIN_CACHE", str(clean_cache))
    monkeypatch.delenv("FOCALOOP_NATIVE_CACHE", raising=False)
    compiled_b = logan_var._ensure_c_binary("prep_unitigs_filt_adapt", nat_dir / "prep_unitigs_filt_adapt.c", force=True)
    assert (compiled_b.stat().st_mode & 0o077) == 0

    # Verify logan_expr also ignores `$PATH` shadowing and compiles/discovers verified artifacts
    expr_prep_b, expr_ec_b = logan_expr.ensure_expr_logan_bins()
    assert expr_prep_b.resolve() != (evil_path / "prep_expr_unitigs").resolve()
    assert expr_ec_b.resolve() != (evil_path / "expr_sam_ec_v2").resolve()
    assert (expr_prep_b.stat().st_mode & 0o022) == 0
    assert (expr_ec_b.stat().st_mode & 0o022) == 0

    gl_b = sieve_syncmer.build_glcore()
    assert gl_b.resolve() != (evil_path / "glcore").resolve()
    orf_b = orf_scout.build_orf_scout()
    assert orf_b.is_file()

    # 2. G7: Non-archive domains and metadata/private URLs rejected across runners_expression, galaxy_runners, and runners_variation
    for bad_url in (
        "http://intranet.corp/secret.fastq.gz",
        "http://169.254.169.254/latest/meta-data/",
        "https://evil-exfil.example.org/reads.fq.gz",
        "file:///etc/passwd",
    ):
        with pytest.raises(ValueError):
            runners_expression._assert_manifest_uri_allowed(
                bad_url, "s1", "run_or_url", disallow_local=True, allow_local=False
            )
        with pytest.raises(ValueError):
            galaxy_runners._assert_manifest_uri_allowed(bad_url, "s1", "run_or_url", allow_local=False)
        with pytest.raises(ValueError):
            runners_variation._assert_manifest_uri_allowed(bad_url, "s1", "run_or_url", allow_local=False)

    # Public ENA / AWS SRA ODP domains pass cleanly
    runners_expression._assert_manifest_uri_allowed(
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/SRR000001/SRR000001.fastq.gz",
        "s1",
        "run_or_url",
        disallow_local=True,
        allow_local=False,
    )

    # 3. ChromatinLoop Galaxy XML defaults `assay` to explicit 1D `atac` (no empty 3D Cooler slots by default)
    cl_xml = ET.parse(REPO_ROOT / "tools" / "focaloop" / "chromatinloop.xml").getroot()
    assay_opts = cl_xml.findall(".//param[@argument='--assay']/option")
    selected_vals = [o.attrib["value"] for o in assay_opts if o.attrib.get("selected") == "true"]
    assert selected_vals == ["atac"]


def test_r2_ws1_native_cache_stat_build_dir_stamp_and_numba_0700(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify R2-WS1 fixes: missing `import stat`, `FOCALOOP_BUILD_NATIVE_DIR` 0755 vs user 0700, sys.prefix SHA/mtime checks, and NUMBA 0700."""
    import focaloop.chromatinloop as cl_pkg
    import focaloop.malariavar as mv_pkg
    from focaloop.panexpr import _fast_c as fast_c

    fake_prefix = tmp_path / "prefix_test"
    (fake_prefix / "share" / "focaloop" / "native_cache").mkdir(parents=True, mode=0o755)
    (fake_prefix / "share" / "focaloop" / "native").mkdir(parents=True, mode=0o755)
    monkeypatch.setattr(sys, "prefix", str(fake_prefix))
    monkeypatch.setattr(nc, "_CONTAINER_CACHE_ROOTS", (tmp_path / "no_ro_container",))
    for ev in ("FOCALOOP_NATIVE_CACHE", "FOCALOOP_NATIVE_DIR", "FOCALOOP_BIN_CACHE", "FOCALOOP_BUILD_NATIVE_DIR"):
        monkeypatch.delenv(ev, raising=False)

    user_xdg = tmp_path / "user_xdg"
    user_xdg.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_CACHE_HOME", str(user_xdg))

    # 1. `FOCALOOP_BUILD_NATIVE_DIR` with `0755` permissions succeeds for `_medvedev_compile`, `_fast_c`, and `ensure_compiled_artifact`
    build_0755 = tmp_path / "conda_build_0755"
    build_0755.mkdir(mode=0o755)
    os.chmod(build_0755, 0o755)
    monkeypatch.setenv("FOCALOOP_BUILD_NATIVE_DIR", str(build_0755))
    monkeypatch.setattr(fast_c, "_TRIED", False)
    monkeypatch.setattr(fast_c, "_LIB", None)
    monkeypatch.setattr(pan_compile, "_LOADED", {})

    lib_fc = fast_c.get_fast_lib()
    assert lib_fc is not None
    lib_ust = pan_compile.compile_c_lib("ust_kernel", REPO_ROOT / "focaloop" / "panexpr" / "ust_kernel.c")
    assert lib_ust is not None
    assert (build_0755.stat().st_mode & 0o777) == 0o755
    built_sos = [p for p in build_0755.iterdir() if p.suffix in (".so", ".dylib")]
    assert len(built_sos) >= 2
    for so_p in built_sos:
        assert (build_0755 / f".{so_p.name}.sha256").is_file()

    # 2. Corrupted `.sha256` stamp in user `0700` cache triggers `stat.S_ISLNK`/`stat.S_ISREG` unlink + recompile in `_fast_c` and `_medvedev_compile`
    monkeypatch.delenv("FOCALOOP_BUILD_NATIVE_DIR", raising=False)
    monkeypatch.setattr(fast_c, "_TRIED", False)
    monkeypatch.setattr(fast_c, "_LIB", None)
    monkeypatch.setattr(pan_compile, "_LOADED", {})

    assert fast_c.get_fast_lib() is not None
    user_pan_cache = user_xdg / f"panexpr_c_v24_{os.getuid()}"
    assert (user_pan_cache.stat().st_mode & 0o777) == 0o700
    fc_stamps = list(user_pan_cache.glob(".*.sha256"))
    assert fc_stamps
    for st_p in fc_stamps:
        st_p.write_text("0000000000000000\n", encoding="ascii")
    monkeypatch.setattr(fast_c, "_TRIED", False)
    monkeypatch.setattr(fast_c, "_LIB", None)
    assert fast_c.get_fast_lib() is not None

    pan_ust_cache = user_xdg / f"panexpr_medvedev_{os.getuid()}"
    assert pan_compile.compile_c_lib("ust_kernel", REPO_ROOT / "focaloop" / "panexpr" / "ust_kernel.c") is not None
    assert (pan_ust_cache.stat().st_mode & 0o777) == 0o700
    ust_stamps = list(pan_ust_cache.glob(".*.sha256"))
    assert ust_stamps
    for st_p in ust_stamps:
        st_p.write_text("0000000000000000\n", encoding="ascii")
    monkeypatch.setattr(pan_compile, "_LOADED", {})
    assert pan_compile.compile_c_lib("ust_kernel", REPO_ROOT / "focaloop" / "panexpr" / "ust_kernel.c") is not None

    # User runtime cache tightens empty `0755` dir to `0700`, and `verify_safe_artifact(require_per_user_mode=True)` rejects `0755` outside `FOCALOOP_BUILD_NATIVE_DIR`
    bad_user_0755 = tmp_path / "bad_user_0755"
    bad_user_0755.mkdir(mode=0o755)
    os.chmod(bad_user_0755, 0o755)
    tightened = nc._ensure_private_dir(bad_user_0755)
    assert (tightened.lstat().st_mode & 0o777) == 0o700

    with pytest.raises(PermissionError, match="mode 0o755|permissions"):
        nc.verify_safe_artifact(built_sos[0], require_per_user_mode=True)
    monkeypatch.setenv("FOCALOOP_BUILD_NATIVE_DIR", str(build_0755))
    assert nc.verify_safe_artifact(built_sos[0], require_per_user_mode=True) == built_sos[0]
    monkeypatch.delenv("FOCALOOP_BUILD_NATIVE_DIR", raising=False)

    # 3. `sys.prefix/share/focaloop/native` & `native_cache` honor SHA-256 stamps AND unhashed `min_mtime`
    cc = nc.pick_c_compiler()[0]
    ext = nc.lib_ext()
    tiny_c = tmp_path / "tiny_pre.c"
    tiny_c.write_text("int tiny_fn(void) { return 11; }\n", encoding="ascii")
    pre_native = fake_prefix / "share" / "focaloop" / "native" / f"libtiny_pre{ext}"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(tiny_c), "-o", str(pre_native)], check=True)
    os.chmod(pre_native, 0o755)
    real_prefix = hashlib.sha256(pre_native.read_bytes()).hexdigest()[:16]
    nc.write_artifact_stamp(pre_native, real_prefix, per_user_only=False)
    nc.stamp_prebuilt_directory(pre_native.parent)
    assert nc.find_prebuilt_artifact([pre_native.name], expected_sha256=real_prefix) == pre_native
    assert nc.find_prebuilt_artifact([pre_native.name], expected_sha256="ffffffffffffffff") is None

    # Unhashed artifact in editable `sys.prefix` older than `min_mtime` is skipped so modified C source triggers recompile
    unhashed_bin = fake_prefix / "share" / "focaloop" / "native_cache" / "unhashed_helper"
    unhashed_c = tmp_path / "unhashed_helper.c"
    unhashed_c.write_text("int main(void) { return 0; }\n", encoding="ascii")
    subprocess.run([cc, "-O2", str(unhashed_c), "-o", str(unhashed_bin)], check=True)
    os.chmod(unhashed_bin, 0o755)
    os.utime(unhashed_bin, (1_500_000_000, 1_500_000_000))
    assert nc.find_prebuilt_artifact(["unhashed_helper"], require_exec=True, min_mtime=1_600_000_000.0) is None
    assert nc.find_prebuilt_artifact(["unhashed_helper"], require_exec=True, min_mtime=1_400_000_000.0) == unhashed_bin

    # 4. `NUMBA_CACHE_DIR` helper in `malariavar` and `chromatinloop` creates `0700` and rejects planted `0777`
    for mod in (mv_pkg, cl_pkg):
        ok_numba = tmp_path / f"numba_ok_{mod.__name__.split('.')[-1]}"
        res_dir = mod._ensure_private_dir(ok_numba)
        assert res_dir == ok_numba
        assert (res_dir.lstat().st_mode & 0o777) == 0o700

        evil_numba = tmp_path / f"numba_evil_{mod.__name__.split('.')[-1]}"
        evil_numba.mkdir(mode=0o777)
        os.chmod(evil_numba, 0o777)
        with pytest.raises(PermissionError, match="world-writable|group/world"):
            mod._ensure_private_dir(evil_numba)

    # 5. Process-safe `locked_cache_file` (`fcntl.flock`) and `stamp_prebuilt_directory` byte-equality guard
    lock_file = tmp_path / "cache_locks" / ".test.lock"
    with nc.locked_cache_file(lock_file):
        assert lock_file.is_file()

    src_stamp_dir = tmp_path / "src_stamps"
    dst_stamp_dir = tmp_path / "dst_stamps"
    src_stamp_dir.mkdir(mode=0o755)
    dst_stamp_dir.mkdir(mode=0o755)
    (src_stamp_dir / "glcore").write_bytes(b"BINARY_V2")
    (src_stamp_dir / ".glcore.sha256").write_text("aaaaaaaaaaaaaaaa\n", encoding="ascii")
    (dst_stamp_dir / "glcore").write_bytes(b"STALE_BINARY_V1")
    # Mismatched bytes must NOT receive the stamp from src_stamp_dir
    assert nc.stamp_prebuilt_directory(dst_stamp_dir, src_stamp_dir) == 0
    assert not nc.has_artifact_stamp(dst_stamp_dir / "glcore")
    # Byte-identical artifact receives the verified stamp
    (dst_stamp_dir / "glcore").write_bytes(b"BINARY_V2")
    assert nc.stamp_prebuilt_directory(dst_stamp_dir, src_stamp_dir) == 1
    assert nc.verify_artifact_stamp(dst_stamp_dir / "glcore", "aaaaaaaaaaaaaaaa")


def test_bioconda_prebuilt_prefix_loads_all_23_native_libs_without_c_compiler(tmp_path: Path) -> None:
    """Verify `scripts/build_native.py --prefix` satisfies all 23 `prebuild_all_native_libs` lookups with zero C compiler on PATH."""
    conda_prefix = tmp_path / "conda_test_env"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_native.py"), "--prefix", str(conda_prefix)],
        check=True,
    )

    no_cc_bin = tmp_path / "no_cc_bin"
    no_cc_bin.mkdir(mode=0o755)
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "CC",
            "CFLAGS",
            "LDFLAGS",
            "FOCALOOP_NATIVE_CACHE",
            "FOCALOOP_NATIVE_DIR",
            "FOCALOOP_BIN_CACHE",
            "FOCALOOP_BUILD_NATIVE_DIR",
        )
    }
    clean_env["PATH"] = str(no_cc_bin)
    clean_env["FOCALOOP_PORTABLE_ISA"] = "1"
    clean_env["XDG_CACHE_HOME"] = str(tmp_path / "isolated_xdg")

    probe_code = (
        "import sys; from pathlib import Path; import focaloop._native_cache as nc; "
        f"pref = Path({str(conda_prefix)!r}).resolve(); "
        "sys.prefix = str(pref); "
        f"nc._CONTAINER_CACHE_ROOTS = (Path({str(tmp_path / 'no_container')!r}),); "
        "from focaloop.galaxy_runners import prebuild_all_native_libs; "
        "built = prebuild_all_native_libs(); "
        "assert len(built) == 23, built; "
        "outside = {k: v for k, v in built.items() if pref not in Path(v).resolve().parents}; "
        "assert not outside, f'Artifacts missed prebuilt prefix: {outside}'"
    )

    # 1. Standard mtimes (artifacts newer than installed C sources)
    subprocess.run([sys.executable, "-c", probe_code], env=clean_env, check=True)

    # 2. Skewed mtimes (e.g. conda/pip unpacking C sources with mtime newer than prebuilt .so/binaries)
    for art in (conda_prefix / "share" / "focaloop" / "native_cache").iterdir():
        if art.is_file():
            os.utime(art, (1_500_000_000, 1_500_000_000))
    for art in (conda_prefix / "bin").iterdir():
        if art.is_file():
            os.utime(art, (1_500_000_000, 1_500_000_000))
    subprocess.run([sys.executable, "-c", probe_code], env=clean_env, check=True)




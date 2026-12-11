"""Production CLI & Galaxy orchestrator for `focaloop assemblyloop` (`AsmLoop`).

Implements the 5-stage `<=220 GiB` closed-loop genome assembly pipeline:
  - Stage 0 (`Wave-0`): SMRTbell chimera & restriction-motif scout + Logan/k-mer
    genome-size estimation + parental Logan/raw Trio `yak` fast-path.
  - Stage 1 (`Contig`): Streaming C99 `asm_trim_core` adapter filter + shared
    multi-file `45x` uniform-hash cap -> single-pass `hifiasm 0.25+` ->
    `Compleasm` `D%` haplotig purge gate.
  - Stage 2 (`Decon`): 4-signal microchromosome-safe decontamination gate
    (`asm_decon_core` + lifted *trans*-Hi-C nuclear contacts + lifted Compleasm)
    -> clean nuclear scaffolds, circularized `organelle.fa`, `cobionts.fa`, `decon_audit.tsv`.
  - Stage 3 (`Wave Hi-C`): Streaming `asm_hic_core` `O(1)` dedup `.pa5` emitter +
    `25M`-pair progressive `YaHS` stopping gate (`|ΔauN|/auN < 0.2%`) +
    scaffold-projected `.pairs` -> `PretextMap`.
  - Stage 4 (`Residual Zoom & Warm State`): `k=31` `BaitPrefilter` over gap flanks
    for UL-ONT/reserve-HiFi gap closing + multi-haplotype `--resume-state` +
    stateful `.focaloop.tar.zst` warm state for `focaloop query` & `GeneLoop`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import IO, Any, Sequence

from . import __version__ as _FOCALOOP_VERSION
from .archive import materialize_state, pack_state
from .assemblyloop.chrom_align import run_chrom_to_chrom_alignability
from .assemblyloop.contig import (
    _terminate_proc_group,
    allow_toy_fallback,
    fasta_contiguity_stats,
    parse_gfa_segment_depths,
    probe_hifiasm_streaming,
    purge_redundant_haplotigs,
    run_contig_assembly,
    should_skip_purge_dups,
)
from .assemblyloop.decon import run_kraken2_microbial_screen, run_sensor_and_partition_fasta
from .assemblyloop.hic_loop import (
    WaveStopController,
    choose_hic_execution_plan,
    parse_agp_metrics,
    resolve_effective_memory_max_gib,
)
from .assemblyloop.native import ensure_asm_native_bins
from .assemblyloop.scout import (
    HIC_ENZYME_PRESETS,
    build_magic_stream_shell_cmd,
    build_yak_from_logan_unitigs,
    build_yak_from_reads,
    compute_auto_keep_frac,
    compute_kmer_qv_and_completeness,
    detect_hic_enzyme_preset,
    estimate_genome_from_kmer_hist,
    estimate_genome_size_from_reads,
    is_stream_only_input,
    sample_fastq_sequences,
)
from .assemblyloop.state_ops import (
    _safe_state_member_path,
    _validate_state_meta_paths,
    lift_compleasm_table_to_scaffolds,
    lift_contig_bed_to_scaffolds,
    lift_contig_contacts_to_scaffolds,
    lift_contig_counts_to_scaffolds,
    parse_agp_rows,
    project_pairs_to_scaffolds,
    rebuild_fasta_from_agp,
    write_agp_rows,
)
from .assemblyloop.zoom import close_gaps_with_long_reads, extract_residual_targets
from .engine import STATE_META, write_json
from .reports import _BASE_CSS
from .state import FocaloopStateStore
from .streamer import ACC_RE, ena_fastq_urls, read_fasta


def _esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _probe_one_tool_version(cmd: list[str]) -> str:
    exe = shutil.which(cmd[0]) if not Path(cmd[0]).is_file() else str(cmd[0])
    if not exe:
        return "unavailable"
    try:
        res = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=3)
        combined = f"{res.stdout or ''}\n{res.stderr or ''}".strip()
        for ln in combined.splitlines():
            s = ln.strip()
            if s:
                return s[:120]
        return f"installed ({Path(exe).name})"
    except Exception:
        return f"installed ({Path(exe).name})"


def _collect_tool_versions() -> dict[str, str]:
    from .assemblyloop.chrom_align import _find_fastga_binary

    versions: dict[str, str] = {}
    hifi_v = _probe_one_tool_version(["hifiasm", "--version"])
    if hifi_v != "unavailable":
        hifi_v = f"{hifi_v} ({'streaming-fork' if probe_hifiasm_streaming() else 'standard'})"
    versions["hifiasm"] = hifi_v
    versions["yahs"] = _probe_one_tool_version(["yahs", "--version"])
    versions["minimap2"] = _probe_one_tool_version(["minimap2", "--version"])
    versions["bwa-mem2"] = _probe_one_tool_version(["bwa-mem2", "version"])
    versions["strobealign"] = _probe_one_tool_version(["strobealign", "--version"])
    versions["compleasm"] = _probe_one_tool_version(["compleasm", "--version"])
    versions["yak"] = _probe_one_tool_version(["yak", "version"])
    versions["kraken2"] = _probe_one_tool_version(["kraken2", "--version"])
    fga = _find_fastga_binary()
    versions["FastGA"] = f"installed ({fga})" if fga is not None else "unavailable"
    return versions


def _fast_file_digest(path: Path) -> str:
    if is_stream_only_input(path) or not path.is_file():
        return f"stream:{path}"
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:".encode("ascii"))
    chunk = 65536
    with open(path, "rb") as fh:
        if st.st_size <= chunk * 2:
            h.update(fh.read())
        else:
            h.update(fh.read(chunk))
            fh.seek(max(0, st.st_size - chunk))
            h.update(fh.read(chunk))
    return f"{st.st_size}:{h.hexdigest()[:24]}"


def _compute_assembly_input_fingerprint(
    *,
    lr_list: Sequence[Path],
    hic_r1: Sequence[str | Path] | None,
    hic_r2: Sequence[str | Path] | None,
    paternal_reads: Sequence[str | Path] | None,
    maternal_reads: Sequence[str | Path] | None,
    ul_reads: Sequence[str | Path] | None,
    sra_accessions: str | None,
    paternal_sra: str | None,
    maternal_sra: str | None,
    tech: str,
    eff_mode: str,
    genome_size_bp: int,
    budget: str,
    max_long_cov: float,
    ul_min_len: int,
    max_ul_cov: float,
    ul_rate: float,
    ul_tip: int,
    sample_name: str,
) -> dict[str, Any]:
    return {
        "sample_name": sample_name,
        "tech": tech,
        "eff_mode": eff_mode,
        "genome_size_bp": int(genome_size_bp),
        "budget": budget,
        "max_long_cov": float(max_long_cov),
        "ul_min_len": int(ul_min_len),
        "max_ul_cov": float(max_ul_cov),
        "ul_rate": float(ul_rate),
        "ul_tip": int(ul_tip),
        "sra_accessions": (sra_accessions or "").strip(),
        "paternal_sra": (paternal_sra or "").strip(),
        "maternal_sra": (maternal_sra or "").strip(),
        "long_reads": [_fast_file_digest(Path(p)) for p in lr_list],
        "hic_r1": [_fast_file_digest(Path(p)) for p in (hic_r1 or [])],
        "hic_r2": [_fast_file_digest(Path(p)) for p in (hic_r2 or [])],
        "paternal_reads": [_fast_file_digest(Path(p)) for p in (paternal_reads or [])],
        "maternal_reads": [_fast_file_digest(Path(p)) for p in (maternal_reads or [])],
        "ul_reads": [_fast_file_digest(Path(p)) for p in (ul_reads or [])],
    }


def _parse_acc_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip().upper() for tok in raw.replace(",", " ").split() if tok.strip()]


def _stage_sra_long_reads(sra_accessions: str | None, work_dir: Path) -> list[Path]:
    """Fetch public SRA/ENA long-read FASTQ runs when `--sra-accessions` is supplied."""
    accs = _parse_acc_list(sra_accessions)
    if not accs:
        return []
    out_files: list[Path] = []
    stage_dir = work_dir / "sra_long_reads"
    stage_dir.mkdir(parents=True, exist_ok=True)
    xsra_bin = shutil.which("xsra")
    curl_bin = shutil.which("curl")

    for acc in accs:
        if not ACC_RE.match(acc):
            raise ValueError(f"Invalid INSDC SRA/ENA run accession {acc!r} in --sra-accessions")
        if xsra_bin:
            dst_fq = stage_dir / f"{acc}.fastq"
            with open(dst_fq, "wb") as fo:
                res = subprocess.run([xsra_bin, "dump", "-Q", "-P", "https", acc], stdout=fo, stderr=subprocess.PIPE)
            if res.returncode == 0 and dst_fq.is_file() and dst_fq.stat().st_size > 0:
                out_files.append(dst_fq)
                continue
            dst_fq.unlink(missing_ok=True)

        if not curl_bin:
            raise RuntimeError(f"Cannot fetch {acc}: neither xsra nor curl is available on PATH")
        urls = ena_fastq_urls(acc, layout="SE")
        dst_gz = stage_dir / f"{acc}.fastq.gz"
        res = subprocess.run(
            [curl_bin, "-4", "-sSL", "--fail", "--retry", "4", "-o", str(dst_gz), urls[0]],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not dst_gz.is_file() or dst_gz.stat().st_size == 0:
            dst_gz.unlink(missing_ok=True)
            raise RuntimeError(f"Failed downloading long-read SRA accession {acc} from {urls[0]}: {res.stderr.strip()}")
        out_files.append(dst_gz)
    return out_files


def _resolve_compleasm_lineage(requested: str, db_dir: Path, genome_size_bp: int) -> str:
    req = (requested or "").strip()
    if not req or req.lower() == "none":
        return ""
    roots = [db_dir, db_dir / "lineages"]
    installed: list[str] = []
    for r in roots:
        if r.is_dir():
            for child in sorted(r.iterdir()):
                if child.is_dir() and ("_odb" in child.name):
                    installed.append(child.name)
    if req.lower() != "auto":
        if req in installed:
            return req
        for cand in installed:
            if cand.startswith(f"{req}_odb"):
                return cand
        return req

    # Auto-pick best installed lineage from genome scale + universal fallbacks
    prefs = (
        ("fungi_odb12", "fungi_odb10", "eukaryota_odb12", "eukaryota_odb10")
        if 0 < genome_size_bp < 80_000_000
        else ("eukaryota_odb12", "eukaryota_odb10", "metazoa_odb12", "metazoa_odb10", "vertebrata_odb12", "aves_odb12")
    )
    for p in prefs:
        if p in installed:
            return p
    return installed[0] if installed else ""


def _parse_compleasm_dir(out_d: Path) -> tuple[dict[str, float | int | str] | None, dict[str, int], Path | None]:
    if not out_d.is_dir():
        return None, {}, None
    summary_txt = next(out_d.glob("summary.txt"), None)
    stats: dict[str, float | int | str] = {}
    if summary_txt and summary_txt.is_file():
        for ln in summary_txt.read_text(encoding="utf-8", errors="replace").splitlines():
            for key in ("S", "D", "F", "I", "M"):
                if ln.startswith(f"{key}:"):
                    rhs = ln.split(":", 1)[1]
                    parts_pct = rhs.split("%", 1)
                    try:
                        stats[key] = float(parts_pct[0].strip())
                    except ValueError:
                        pass
                    if len(parts_pct) > 1:
                        cnt_tok = parts_pct[1].lstrip(", \t").split()
                        if cnt_tok and cnt_tok[0].isdigit():
                            stats[f"{key}_count"] = int(cnt_tok[0])
            if ln.startswith("N:"):
                try:
                    stats["N"] = int(ln.split(":", 1)[1].strip())
                except ValueError:
                    pass
        if "S" in stats and "D" in stats:
            stats["C"] = round(float(stats["S"]) + float(stats["D"]), 2)
        if "N" in stats and int(stats["N"]) > 0:
            n_tot = int(stats["N"])
            for key in ("S", "D", "F", "M"):
                if key in stats and f"{key}_count" not in stats:
                    stats[f"{key}_count"] = int(round(float(stats[key]) * n_tot / 100.0))
    per_ctg: dict[str, int] = {}
    dup_loci: set[str] = set()
    ft = next(out_d.rglob("full_table.tsv"), None)
    if ft and ft.is_file():
        for ln in ft.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            p = ln.split("\t")
            if len(p) >= 3 and p[1] in ("Single", "Duplicated"):
                per_ctg[p[2]] = per_ctg.get(p[2], 0) + 1
                if p[1] == "Duplicated":
                    dup_loci.add(p[0])
        if dup_loci and "D_count" not in stats:
            stats["D_count"] = len(dup_loci)
    return stats or None, per_ctg, ft


def _run_compleasm_if_available(
    fasta_path: Path,
    lineage: str,
    threads: int,
    work_dir: Path,
    genome_size_bp: int = 0,
) -> tuple[dict[str, float | int | str] | None, dict[str, int], Path | None, str]:
    if not lineage or lineage.lower() == "none":
        return None, {}, None, "SKIP_COMPLEASM_DISABLED"
    compleasm = shutil.which("compleasm")
    if not compleasm:
        return None, {}, None, "SKIP_NO_COMPLEASM_BIN"

    cand_dbs: list[Path] = []
    for env_k in ("FOCALOOP_COMPLEASM_DB", "COMPLEASM_DB_DIR"):
        raw = os.environ.get(env_k, "").strip()
        if raw:
            cand_dbs.append(Path(raw))
    cand_dbs.extend([
        Path("/opt/focaloop/compleasm_db"),
        Path("/cvmfs/data.galaxyproject.org/byhand/compleasm"),
    ])
    db_dir = next((d for d in cand_dbs if d.is_dir()), None)
    if db_dir is None:
        return None, {}, None, "SKIP_NO_COMPLEASM_DB"

    eff_lineage = _resolve_compleasm_lineage(lineage, db_dir, genome_size_bp)
    if not eff_lineage:
        return None, {}, None, "SKIP_NO_COMPLEASM_DB"
    # Verify lineage directory actually exists so offline runs without the requested lineage report NO_COMPLEASM_DB cleanly
    if not (db_dir / eff_lineage).is_dir() and not (db_dir / "lineages" / eff_lineage).is_dir():
        return None, {}, None, "SKIP_NO_COMPLEASM_DB"

    # Compleasm opens <db_dir>/file_versions.tsv.hash for write even when the lineage is pre-cached.
    # On read-only CVMFS or read-only container bind-mounts, stage a lightweight writable symlink directory.
    eff_db_dir = db_dir
    hash_p = db_dir / "file_versions.tsv.hash"
    needs_rw_overlay = (not os.access(db_dir, os.W_OK)) or (hash_p.exists() and not os.access(hash_p, os.W_OK))
    if needs_rw_overlay:
        rw_db = work_dir / "compleasm_db_rw"
        shutil.rmtree(rw_db, ignore_errors=True)
        rw_db.mkdir(parents=True, exist_ok=True)
        for entry in db_dir.iterdir():
            dst_e = rw_db / entry.name
            if entry.is_dir():
                os.symlink(entry.resolve(), dst_e)
            elif entry.is_file() and entry.stat().st_size <= 16 * 1024 * 1024:
                shutil.copy2(entry, dst_e)
                try:
                    dst_e.chmod(0o644)
                except OSError:
                    pass
            else:
                os.symlink(entry.resolve(), dst_e)
        eff_db_dir = rw_db

    out_d = work_dir / f"compleasm_{fasta_path.stem}"
    shutil.rmtree(out_d, ignore_errors=True)
    cmd = [compleasm, "run", "-a", str(fasta_path), "-o", str(out_d), "-t", str(threads), "-l", eff_lineage, "-L", str(eff_db_dir)]
    mp_bin = shutil.which("miniprot")
    hmm_bin = shutil.which("hmmsearch")
    if mp_bin:
        cmd.extend(["--miniprot_execute_path", mp_bin])
    if hmm_bin:
        cmd.extend(["--hmmsearch_execute_path", hmm_bin])
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(work_dir))
    if res.returncode != 0:
        err_snip = (res.stderr or res.stdout or "").strip().splitlines()
        msg = err_snip[-1][:160] if err_snip else "non-zero exit"
        print(f"[focaloop-assemblyloop] warning: compleasm failed with rc={res.returncode} ({msg})", file=sys.stderr)
        return None, {}, None, f"COMPLEASM_FAILED_RC_{res.returncode}"
    stats, per_ctg, ft = _parse_compleasm_dir(out_d)
    if stats is None:
        return None, {}, None, "COMPLEASM_FAILED_EMPTY_SUMMARY"
    stats["lineage"] = eff_lineage
    return stats, per_ctg, ft, f"OK({eff_lineage})"


def _load_reused_scaf_dir(
    scaf_dir: Path,
    label: str,
    genome_size_bp: int,
    wave_pairs: int,
    rel_aun_tol: float,
    exhaustive: bool,
) -> dict[str, Any]:
    final_fa = scaf_dir / f"{label}_scaffolds_final.fa"
    final_agp = scaf_dir / f"{label}_scaffolds_final.agp"
    pretext_p = scaf_dir / f"{label}.pretext"
    scaf_contacts_tsv = scaf_dir / f"{label}_scaffolds_contacts.tsv"
    ctg_contacts_tsv = scaf_dir / f"{label}_contacts.tsv"
    hic_stats_p = scaf_dir / f"{label}_hic_stats.json"
    waves_json_p = scaf_dir / f"{label}_waves.json"

    contacts_map: dict[str, float] = {}
    if scaf_contacts_tsv.is_file():
        for row in csv.DictReader(scaf_contacts_tsv.read_text(encoding="utf-8").splitlines(), delimiter="\t"):
            contacts_map[row["contig"]] = float(row.get("trans_macro_per_kb") or 0.0)
    elif ctg_contacts_tsv.is_file():
        contacts_map = lift_contig_contacts_to_scaffolds(ctg_contacts_tsv, final_agp)

    if waves_json_p.is_file():
        saved_w = json.loads(waves_json_p.read_text(encoding="utf-8"))
        return {
            "scaffolds_fa": final_fa,
            "scaffolds_agp": final_agp,
            "pretext_file": pretext_p if pretext_p.is_file() else None,
            "contacts_map": contacts_map,
            "waves": saved_w["waves"],
            "stop_reason": saved_w["stop_reason"],
        }

    dedup_tot = 0
    total_in_pairs = 0
    if hic_stats_p.is_file():
        try:
            st_doc = json.loads(hic_stats_p.read_text(encoding="utf-8"))
            dedup_tot = int(st_doc.get("dedup_pa5_emitted") or st_doc.get("dedup_pa5_pairs") or 0)
            total_in_pairs = int(st_doc.get("total_pairs") or 0)
        except Exception:
            pass

    w_agps = sorted(scaf_dir.glob(f"{label}_w*_scaffolds_final.agp"))
    if not w_agps:
        w_agps = [final_agp]
    eff_min_waves = min(3, max(1, len(w_agps)))
    ctrl = WaveStopController(rel_aun_tol=rel_aun_tol, consec_waves=2, min_waves=eff_min_waves, exhaustive=exhaustive)
    for idx, wagp in enumerate(w_agps, 1):
        est_in = int(round(total_in_pairs * idx / float(max(len(w_agps), 1)))) if total_in_pairs > 0 else idx * wave_pairs
        est_pa5 = int(round(dedup_tot * idx / float(max(len(w_agps), 1)))) if dedup_tot > 0 else 0
        ctrl.record_wave(idx, est_in, est_pa5, parse_agp_metrics(wagp, genome_size_bp))

    stop_reason = (
        f"WAVE_AUN_CONVERGED(wave={ctrl.history[-1].wave})"
        if ctrl.history and ctrl.history[-1].converged
        else f"ALL_WAVES_CONSUMED(waves={len(ctrl.history)})"
    )
    return {
        "scaffolds_fa": final_fa,
        "scaffolds_agp": final_agp,
        "pretext_file": pretext_p if pretext_p.is_file() else None,
        "contacts_map": contacts_map,
        "waves": [w.to_dict() for w in ctrl.history],
        "stop_reason": stop_reason,
    }


def _wrap_contigs_as_scaffolds(
    contigs_fa: Path,
    work_dir: Path,
    label: str,
    genome_size_bp: int,
    *,
    stop_reason: str,
    emit_stub_pretext: bool,
) -> dict[str, Any]:
    out_fa = work_dir / f"{label}_scaffolds_final.fa"
    out_agp = work_dir / f"{label}_scaffolds_final.agp"
    agp_rows = []
    for idx, (cid, seq, _) in enumerate(read_fasta(contigs_fa), 1):
        agp_rows.append({
            "object": f"scaffold_{idx}",
            "object_beg": 1,
            "object_end": len(seq),
            "part_number": 1,
            "part_type": "W",
            "component_id": cid,
            "component_beg": 1,
            "component_end": len(seq),
            "orientation": "+",
        })
    write_agp_rows(agp_rows, out_agp)
    rebuild_fasta_from_agp(contigs_fa, out_agp, out_fa)
    m = parse_agp_metrics(out_agp, genome_size_bp)
    pretext_p: Path | None = None
    if emit_stub_pretext:
        pretext_p = work_dir / f"{label}.pretext"
        pretext_p.write_bytes(b"PRETEXT_STUB\n")
    return {
        "scaffolds_fa": out_fa,
        "scaffolds_agp": out_agp,
        "pretext_file": pretext_p,
        "contacts_map": {},
        "waves": [
            {
                "wave": 1,
                "input_pairs_cum": 0,
                "dedup_pa5_pairs_cum": 0,
                **m,
                "rel_delta_aun": None,
                "converged": True,
            }
        ],
        "stop_reason": stop_reason,
    }


def _read_one_fastq_record_bytes(stream: IO[bytes], label: str) -> bytes | None:
    """Read and validate one 4-line FASTQ record from ``stream``, returning ``None`` on clean EOF."""
    while True:
        h = stream.readline()
        if not h:
            return None
        if h in (b"\n", b"\r\n"):
            continue
        break
    s = stream.readline()
    p = stream.readline()
    q = stream.readline()
    if not h.startswith(b"@") or not s or not p.startswith(b"+") or not q:
        raise RuntimeError(f"Truncated or malformed Hi-C FASTQ record on {label}")
    if len(s.rstrip(b"\r\n")) != len(q.rstrip(b"\r\n")):
        raise RuntimeError(f"Hi-C FASTQ sequence/quality length mismatch on {label}")
    return h + s + p + q


def _pump_paired_wave_fifos(
    r1_stream: IO[bytes],
    r2_stream: IO[bytes],
    first_r1: bytes,
    first_r2: bytes,
    max_pairs: int,
    fifo_r1: Path,
    fifo_r2: Path,
    result_box: dict[str, Any],
) -> None:
    """Stream up to ``max_pairs`` validated FASTQ pairs into ``fifo_r1`` and ``fifo_r2`` for one alignment wave.

    Uses two independent writer threads (one per FIFO) so waves larger than OS pipe capacity
    never deadlock when downstream aligners (e.g. ``bwa-mem2 mem``) drain R1 and R2 asynchronously.
    """
    state: dict[str, dict[str, Any]] = {
        "r1": {"sent": 0, "hit_eof": False, "error": None},
        "r2": {"sent": 0, "hit_eof": False, "error": None},
    }

    def _pump_one(
        key: str,
        in_stream: IO[bytes],
        first_rec: bytes,
        fifo_path: Path,
        label: str,
    ) -> None:
        fh: IO[bytes] | None = None
        sent = 0
        hit_eof = False
        try:
            fh = open(fifo_path, "wb", buffering=1 << 16)
            fh.write(first_rec)
            sent = 1
            while sent < max_pairs:
                rec = _read_one_fastq_record_bytes(in_stream, label)
                if rec is None:
                    hit_eof = True
                    break
                fh.write(rec)
                sent += 1
        except Exception as exc:
            state[key]["error"] = exc
        finally:
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
            state[key]["sent"] = sent
            state[key]["hit_eof"] = hit_eof

    t1 = threading.Thread(target=_pump_one, args=("r1", r1_stream, first_r1, fifo_r1, "Hi-C R1"), daemon=True)
    t2 = threading.Thread(target=_pump_one, args=("r2", r2_stream, first_r2, fifo_r2, "Hi-C R2"), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    err1 = state["r1"]["error"]
    err2 = state["r2"]["error"]
    sent1 = int(state["r1"]["sent"])
    sent2 = int(state["r2"]["sent"])
    if err1 is not None:
        result_box["error"] = err1
    elif err2 is not None:
        result_box["error"] = err2
    elif sent1 != sent2:
        result_box["error"] = RuntimeError("Paired Hi-C R1 and R2 streams have mismatched read counts")

    result_box["pairs_sent"] = min(sent1, sent2)
    result_box["hit_eof"] = bool(state["r1"]["hit_eof"] or state["r2"]["hit_eof"])


def _scaffold_one_haplotype_waves(
    contigs_fa: Path,
    hic_r1: Sequence[str | Path],
    hic_r2: Sequence[str | Path],
    work_dir: Path,
    label: str,
    *,
    aligner: str,
    yahs_enzymes: str,
    junction_motifs: str,
    genome_size_bp: int,
    threads: int,
    dedup_bits: int,
    wave_pairs: int,
    rel_aun_tol: float,
    exhaustive: bool,
    asm_hic_bin: Path,
) -> dict[str, Any]:
    """Stream and align Hi-C pairs wave-by-wave (`wave_pairs` per wave) so early YaHS convergence stops alignment upstream."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if not hic_r1 or not hic_r2:
        return _wrap_contigs_as_scaffolds(
            contigs_fa,
            work_dir,
            label,
            genome_size_bp,
            stop_reason="CONTIG_ONLY_NO_HIC",
            emit_stub_pretext=allow_toy_fallback(),
        )

    yahs = shutil.which("yahs")
    bwa = shutil.which("bwa-mem2")
    strobe = shutil.which("strobealign")
    samtools = shutil.which("samtools")
    pretext = shutil.which("PretextMap")
    total_hic_bytes = sum(Path(p).stat().st_size for p in hic_r1 if Path(p).is_file())

    missing_tools = []
    if not yahs:
        missing_tools.append("yahs")
    if not samtools:
        missing_tools.append("samtools")
    if not (bwa or strobe):
        missing_tools.append("bwa-mem2/strobealign")

    if missing_tools:
        if allow_toy_fallback():
            return _wrap_contigs_as_scaffolds(
                contigs_fa,
                work_dir,
                label,
                genome_size_bp,
                stop_reason="CONTIG_PASSTHROUGH_FIXTURE",
                emit_stub_pretext=True,
            )
        raise RuntimeError(
            f"Hi-C scaffolding requires {', '.join(missing_tools)} on PATH "
            f"(set FOCALOOP_ALLOW_TOY_FALLBACK=1 only in unit tests)"
        )

    if allow_toy_fallback() and total_hic_bytes < 50_000:
        return _wrap_contigs_as_scaffolds(
            contigs_fa,
            work_dir,
            label,
            genome_size_bp,
            stop_reason="CONTIG_PASSTHROUGH_FIXTURE",
            emit_stub_pretext=True,
        )

    local_fa = work_dir / f"{label}_contigs.fa"
    if not local_fa.exists():
        local_fa.symlink_to(contigs_fa.resolve())
    subprocess.run([samtools, "faidx", str(local_fa)], check=True)

    use_bwa = (aligner == "bwa_mem2_5sp" and bwa is not None) or strobe is None
    if use_bwa and bwa is not None:
        subprocess.run([bwa, "index", str(local_fa)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    contacts_tsv = work_dir / f"{label}_contacts.tsv"
    stats_json = work_dir / f"{label}_hic_stats.json"
    pairs_mq10 = work_dir / f"{label}_mq10.pairs"
    pairs_mq10.unlink(missing_ok=True)
    hic_state_p = work_dir / f"{label}_hic_state.bin"
    hic_state_p.unlink(missing_ok=True)
    cum_pa5 = work_dir / "cumulative.pa5"
    cum_pa5.write_text("", encoding="ascii")

    r1_stream_cmd = f"set -eo pipefail && {build_magic_stream_shell_cmd(hic_r1, threads=2)}"
    r2_stream_cmd = f"set -eo pipefail && {build_magic_stream_shell_cmd(hic_r2, threads=2)}"
    enz_arg = f"-e {shlex.quote(yahs_enzymes)}" if yahs_enzymes and yahs_enzymes != "none" else ""
    q_hic = shlex.quote(str(asm_hic_bin))
    q_fa = shlex.quote(str(local_fa))
    eff_wave_pairs = max(1, int(wave_pairs))

    ctrl = WaveStopController(rel_aun_tol=rel_aun_tol, consec_waves=2, min_waves=3, exhaustive=exhaustive)
    chosen_agp: Path | None = None
    chosen_fa: Path | None = None
    cum_pa5_count = 0
    measured_input_pairs_cum = 0

    r1_err_f = tempfile.TemporaryFile(dir=str(work_dir))
    r2_err_f = tempfile.TemporaryFile(dir=str(work_dir))
    r1_proc: subprocess.Popen[bytes] | None = None
    r2_proc: subprocess.Popen[bytes] | None = None

    try:
        r1_proc = subprocess.Popen(
            ["bash", "-c", r1_stream_cmd], stdout=subprocess.PIPE, stderr=r1_err_f, start_new_session=True
        )
        r2_proc = subprocess.Popen(
            ["bash", "-c", r2_stream_cmd], stdout=subprocess.PIPE, stderr=r2_err_f, start_new_session=True
        )
        assert r1_proc.stdout is not None and r2_proc.stdout is not None

        wave_idx = 0
        stopped_early = False
        while True:
            first_r1 = _read_one_fastq_record_bytes(r1_proc.stdout, "Hi-C R1")
            first_r2 = _read_one_fastq_record_bytes(r2_proc.stdout, "Hi-C R2")
            if first_r1 is None and first_r2 is None:
                break
            if (first_r1 is None) != (first_r2 is None):
                raise RuntimeError("Paired Hi-C R1 and R2 streams have mismatched read counts")
            assert first_r1 is not None and first_r2 is not None

            wave_idx += 1
            fifo_dir = Path(tempfile.mkdtemp(prefix=f"w{wave_idx:03d}_fifo_", dir=str(work_dir)))
            fifo_r1 = fifo_dir / "r1.fifo"
            fifo_r2 = fifo_dir / "r2.fifo"
            os.mkfifo(fifo_r1)
            os.mkfifo(fifo_r2)

            wave_pa5 = work_dir / f"wave_{wave_idx:03d}.pa5"
            wave_pairs_f = work_dir / f"wave_{wave_idx:03d}.pairs"
            err_w1 = fifo_dir / "w_r1.err"
            err_w2 = fifo_dir / "w_r2.err"
            q_fr1 = shlex.quote(str(fifo_r1))
            q_fr2 = shlex.quote(str(fifo_r2))
            q_ew1 = shlex.quote(str(err_w1))
            q_ew2 = shlex.quote(str(err_w2))

            if use_bwa and bwa is not None:
                aln_part = (
                    f"{shlex.quote(bwa)} mem -5SP -t {max(1, threads - 2)} {q_fa} "
                    f"<(set -eo pipefail; {q_hic} --trim-junctions-fq --clip5 5 --motifs none < {q_fr1} || {{ echo 1 > {q_ew1}; exit 2; }}) "
                    f"<(set -eo pipefail; {q_hic} --trim-junctions-fq --clip5 5 --motifs none < {q_fr2} || {{ echo 1 > {q_ew2}; exit 2; }})"
                )
            else:
                assert strobe is not None
                aln_part = (
                    f"{shlex.quote(strobe)} -r 145 --no-progress -t {max(1, threads - 2)} {q_fa} "
                    f"<(set -eo pipefail; {q_hic} --trim-junctions-fq --clip5 5 --motifs {shlex.quote(junction_motifs)} "
                    f"--interleave {q_fr1} {q_fr2} || {{ echo 1 > {q_ew1}; exit 2; }})"
                )

            in_state_arg = f"--in-state {shlex.quote(str(hic_state_p))}" if hic_state_p.is_file() else ""
            next_state_p = work_dir / f"{label}_hic_state.next.bin"
            wave_cmd = (
                f"set -eo pipefail && {aln_part} | {q_hic} --dedup-bits {dedup_bits} --min-mapq 10 "
                f"{in_state_arg} --out-state {shlex.quote(str(next_state_p))} "
                f"--out-pa5 {shlex.quote(str(wave_pa5))} "
                f"--out-contacts {shlex.quote(str(contacts_tsv))} "
                f"--out-stats {shlex.quote(str(stats_json))} "
                f"--out-pairs-mq10 {shlex.quote(str(wave_pairs_f))}"
            )

            pump_box: dict[str, Any] = {}
            pump_thr = threading.Thread(
                target=_pump_paired_wave_fifos,
                args=(r1_proc.stdout, r2_proc.stdout, first_r1, first_r2, eff_wave_pairs, fifo_r1, fifo_r2, pump_box),
                daemon=True,
            )
            pump_thr.start()
            try:
                subprocess.run(["bash", "-c", wave_cmd], check=True)
            finally:
                if pump_thr.is_alive():
                    for fp in (fifo_r1, fifo_r2):
                        try:
                            fd = os.open(fp, os.O_RDONLY | os.O_NONBLOCK)
                            os.close(fd)
                        except OSError:
                            pass
                pump_thr.join(timeout=30)
                err_flag = err_w1.is_file() or err_w2.is_file()
                shutil.rmtree(fifo_dir, ignore_errors=True)

            if "error" in pump_box:
                raise pump_box["error"]
            if err_flag:
                raise RuntimeError("Corrupt or truncated Hi-C FASTQ stream detected during wave alignment")
            next_state_p.replace(hic_state_p)

            measured_input_pairs_cum += int(pump_box.get("pairs_sent", 0))
            if stats_json.is_file():
                try:
                    st_d = json.loads(stats_json.read_text(encoding="utf-8"))
                    measured_input_pairs_cum = int(st_d.get("total_pairs") or measured_input_pairs_cum)
                except Exception:
                    pass

            with open(wave_pa5, "rb") as fi, open(cum_pa5, "ab") as fo:
                shutil.copyfileobj(fi, fo)
            with open(wave_pa5, "rb") as fcnt:
                wf_lines = sum(1 for _ in fcnt)
            cum_pa5_count += wf_lines
            wave_pa5.unlink(missing_ok=True)

            if wave_pairs_f.is_file():
                if not pairs_mq10.is_file():
                    wave_pairs_f.replace(pairs_mq10)
                else:
                    with open(wave_pairs_f, "r", encoding="ascii", errors="replace") as fpi, open(
                        pairs_mq10, "a", encoding="ascii"
                    ) as fpo:
                        for pln in fpi:
                            if not pln.startswith("#"):
                                fpo.write(pln)
                    wave_pairs_f.unlink(missing_ok=True)

            w_prefix = work_dir / f"{label}_w{wave_idx:02d}"
            subprocess.run(
                f"{shlex.quote(yahs)} --file-type PA5 --no-mem-check {enz_arg} -q 10 --no-contig-ec -o {shlex.quote(str(w_prefix))} {q_fa} {shlex.quote(str(cum_pa5))}",
                shell=True,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for bf in work_dir.glob(f"{label}_w{wave_idx:02d}*.bin"):
                bf.unlink(missing_ok=True)
            w_agp = Path(f"{w_prefix}_scaffolds_final.agp")
            w_fa = Path(f"{w_prefix}_scaffolds_final.fa")
            wm = ctrl.record_wave(
                wave_idx, measured_input_pairs_cum, cum_pa5_count, parse_agp_metrics(w_agp, genome_size_bp)
            )
            if chosen_fa is not None and chosen_fa != w_fa:
                chosen_fa.unlink(missing_ok=True)
            chosen_agp = w_agp
            chosen_fa = w_fa

            if wm.converged:
                stopped_early = True
                break
            if pump_box.get("hit_eof"):
                break

        if not stopped_early:
            r1_proc.wait(timeout=30)
            r2_proc.wait(timeout=30)
            if r1_proc.returncode != 0 or r2_proc.returncode != 0:
                raise RuntimeError("Corrupt or truncated Hi-C input FASTQ archive detected at stream end")
    finally:
        _terminate_proc_group(r1_proc)
        _terminate_proc_group(r2_proc)
        for ef in (r1_err_f, r2_err_f):
            try:
                ef.close()
            except Exception:
                pass
        hic_state_p.unlink(missing_ok=True)
        cum_pa5.unlink(missing_ok=True)
        for ext in ("0123", "amb", "ann", "bwt.2bit.64", "pac"):
            Path(f"{local_fa}.{ext}").unlink(missing_ok=True)

    if chosen_agp is None or chosen_fa is None or not ctrl.history:
        raise RuntimeError("Hi-C stream yielded zero read pairs")

    final_fa = work_dir / f"{label}_scaffolds_final.fa"
    final_agp = work_dir / f"{label}_scaffolds_final.agp"
    chosen_fa.replace(final_fa)
    chosen_agp.replace(final_agp)

    # Project contig `.pairs` AND `contacts_map` onto final `scaffold_N` coordinates BEFORE PretextMap & decon!
    scaf_pairs_mq10 = work_dir / f"{label}_scaffolds_mq10.pairs"
    scaf_contacts_tsv = work_dir / f"{label}_scaffolds_contacts.tsv"
    if pairs_mq10.is_file() and pairs_mq10.stat().st_size > 0:
        contacts_map = project_pairs_to_scaffolds(
            pairs_mq10,
            final_agp,
            scaf_pairs_mq10,
            out_scaf_contacts=scaf_contacts_tsv,
        )
        pairs_mq10.unlink(missing_ok=True)
    else:
        contacts_map = lift_contig_contacts_to_scaffolds(contacts_tsv, final_agp)

    pretext_out: Path | None = work_dir / f"{label}.pretext"
    if pretext and scaf_pairs_mq10.is_file() and scaf_pairs_mq10.stat().st_size > 0:
        assert pretext_out is not None
        res_pt = subprocess.run(
            f"{shlex.quote(pretext)} -o {shlex.quote(str(pretext_out))} --sortby length --sortorder descend --mapq 10 < {shlex.quote(str(scaf_pairs_mq10))}",
            shell=True,
            capture_output=True,
            text=True,
        )
        if res_pt.returncode != 0 and not allow_toy_fallback():
            raise RuntimeError(f"PretextMap failed (rc={res_pt.returncode}): {res_pt.stderr[-500:]}")
    elif not pretext and not allow_toy_fallback():
        pretext_out = None
    if pretext_out is not None and not pretext_out.is_file():
        if allow_toy_fallback():
            pretext_out.write_bytes(b"PRETEXT_STUB\n")
        else:
            pretext_out = None
    scaf_pairs_mq10.unlink(missing_ok=True)

    stop_reason = (
        f"WAVE_AUN_CONVERGED(wave={ctrl.history[-1].wave})"
        if ctrl.history and ctrl.history[-1].converged
        else f"ALL_WAVES_CONSUMED(waves={len(ctrl.history)})"
    )
    waves_list = [w.to_dict() for w in ctrl.history]
    write_json(work_dir / f"{label}_waves.json", {"waves": waves_list, "stop_reason": stop_reason})
    return {
        "scaffolds_fa": final_fa,
        "scaffolds_agp": final_agp,
        "pretext_file": pretext_out,
        "contacts_map": contacts_map,
        "waves": waves_list,
        "stop_reason": stop_reason,
    }


def _maybe_run_ref_alignability(
    *,
    asm_fasta: str | Path,
    state_root: Path,
    work_dir: Path,
    sample_name: str,
    threads: int,
    ref_fasta: str | Path | None = None,
    ref_ncbi_accession: str | None = None,
    ref_dbkey: str = "",
    ref_name: str = "",
    ref_aligner: str = "auto",
    out_chrom_align: str | Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run optional chromosome-to-chromosome reference alignability and persist state artifacts."""
    resolved_ref: Path | None = None
    eff_ref_label = (ref_name or ref_dbkey or "").strip()
    ncbi_acc = (ref_ncbi_accession or "").strip()

    if ref_fasta and str(ref_fasta).strip():
        resolved_ref = Path(ref_fasta)
        if not eff_ref_label:
            eff_ref_label = resolved_ref.stem or "reference"
    elif ncbi_acc:
        from .ncbi_ref import fetch_ncbi_assembly

        fetched = fetch_ncbi_assembly(ncbi_acc, work_dir / "ncbi_ref", need_annotation=False)
        resolved_ref = Path(fetched["fasta"])
        if not eff_ref_label:
            eff_ref_label = str(fetched.get("accession") or ncbi_acc)

    if resolved_ref is None:
        return None, None

    state_tsv = state_root / "chrom_alignability.tsv"
    state_json = state_root / "chrom_alignability.json"
    state_svg = state_root / "chrom_synteny.svg"
    align_res = run_chrom_to_chrom_alignability(
        asm_fasta=asm_fasta,
        ref_fasta=resolved_ref,
        out_tsv=state_tsv,
        out_json=state_json,
        out_svg=state_svg,
        aligner=ref_aligner,
        threads=threads,
        sample_label=sample_name,
        ref_label=eff_ref_label or "reference",
    )
    if out_chrom_align is not None and str(out_chrom_align).strip():
        out_ca = Path(out_chrom_align)
        out_ca.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(state_tsv, out_ca)

    svg_str = str(align_res.pop("synteny_svg", ""))
    return align_res, svg_str


def render_assemblyloop_report(out_html: str | Path, meta: dict[str, Any], *, synteny_svg: str | None = None) -> Path:
    """Render self-contained HTML report summarizing contiguity, waves, Compleasm, decontamination, and synteny."""
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prim = meta["primary_stats"]
    waves = meta.get("hap1_waves") or []
    decon = meta.get("decon_counts") or {}
    calign = meta.get("chrom_alignability")
    comp = meta.get("compleasm")
    comp_status = meta.get("compleasm_status") or ("OK" if comp else "SKIP_NO_COMPLEASM_DB")
    kmer_qc = meta.get("kmer_qc")
    org_count = int(decon.get("ORGANELLE_MITO", 0)) + int(decon.get("ORGANELLE_PLASTID", 0))
    org_warn = meta.get("organelle_warning") or ""

    def _fmt_rel(val: Any) -> str:
        return "-" if val is None else f"{float(val) * 100:.3f}%"

    wave_rows_html = "".join(
        f"<tr><td>{w['wave']}</td><td>{w['input_pairs_cum']:,}</td><td>{w['dedup_pa5_pairs_cum']:,}</td>"
        f"<td>{w['n_scaffolds']:,}</td><td>{w['n50']:,}</td><td>{w['aun']:,.0f}</td><td>{w['l50']}</td>"
        f"<td>{_fmt_rel(w['rel_delta_aun'])}</td>"
        f"<td>{'CONVERGED' if w['converged'] else 'open'}</td></tr>"
        for w in waves
    ) or "<tr><td colspan='9'>Contig-only or resume mode (0 Hi-C waves run)</td></tr>"

    org_banner_html = ""
    if org_count == 0 and org_warn:
        org_banner_html = (
            f"<p class='subtitle'><b>Organelle Note:</b> {_esc(org_warn)}</p>"
        )
    phasing_note_txt = str(meta.get("resume_hic_phasing_note") or "").strip()
    if phasing_note_txt:
        org_banner_html += (
            f"<p class='subtitle'><b>Resume Hi-C Phasing Note:</b> {_esc(phasing_note_txt)}</p>"
        )

    qc_section_html = ""
    if comp or kmer_qc:
        qc_rows = []
        if comp:
            qc_rows.append(
                f"<tr><td>Compleasm BUSCO ({_esc(comp.get('lineage', 'auto'))})</td>"
                f"<td>C: {float(comp.get('C', 0.0)):.2f}% (S: {float(comp.get('S', 0.0)):.2f}%, "
                f"D: {float(comp.get('D', 0.0)):.2f}%, F: {float(comp.get('F', 0.0)):.2f}%, "
                f"M: {float(comp.get('M', 0.0)):.2f}%, N={int(comp.get('N', 0))})</td></tr>"
            )
        else:
            qc_rows.append(f"<tr><td>Compleasm BUSCO</td><td>{_esc(comp_status)}</td></tr>")
        if kmer_qc:
            comp_str = (
                f"{float(kmer_qc['kmer_completeness_pct']):.2f}%"
                if kmer_qc.get("kmer_completeness_pct") is not None
                else "n/a"
            )
            qc_rows.append(
                f"<tr><td>Read k-mer Consensus QV ({_esc(kmer_qc.get('method', 'kmer'))})</td>"
                f"<td>QV {float(kmer_qc['kmer_qv']):.2f} | Solid k-mer completeness: {comp_str}</td></tr>"
            )
        qc_section_html = (
            "<h2>Completeness &amp; Read k-mer Quality</h2>"
            "<table><thead><tr><th>Metric</th><th>Result</th></tr></thead>"
            f"<tbody>{''.join(qc_rows)}</tbody></table>"
        )

    ref_section_html = ""
    if calign:
        tiers = calign.get("tier_counts") or {}
        preset_used = calign.get("minimap2_preset")
        aligner_disp = (
            f"{calign['aligner_used']}/{preset_used}"
            if preset_used and preset_used != "none"
            else str(calign["aligner_used"])
        )
        ref_id_qv = float(calign.get("ref_alignment_identity_qv", calign["empirical_alignment_qv"]))
        chim_fusion = int(calign.get("interchrom_chimera_or_fusion_count", calign["interchrom_chimera_count"]))
        chr_rows_html = "".join(
            f"<tr>"
            f"<td>{_esc(r['ref_chrom'])}</td>"
            f"<td>{int(r['ref_length_bp']):,}</td>"
            f"<td>{_esc(r['primary_asm_scaffold'])} ({_esc(r['dominant_strand'])})</td>"
            f"<td>{float(r['ref_aligned_pct']):.2f}%</td>"
            f"<td>{float(r['primary_scaffold_ref_pct']):.2f}%</td>"
            f"<td>{float(r['gap_compressed_identity_pct']):.3f}%</td>"
            f"<td>{int(r['chr_nga50_bp']):,}</td>"
            f"<td>{float(r['collinearity_spearman_rho']):.3f}</td>"
            f"<td>{int(r['inversions_ge10kb'])} ({int(r['inverted_bp']):,} bp)</td>"
            f"<td><b>{_esc(r['reliability_tier'])}</b></td>"
            f"</tr>"
            for r in (calign.get("chromosomes") or [])
        )
        svg_block = f"<div style='margin:16px 0'>{synteny_svg}</div>" if synteny_svg else ""
        ref_section_html = f"""
  <h2>Chromosome-to-Chromosome Reference Alignability ({_esc(calign.get('ref_label', 'reference'))})</h2>
  <div class="cards" style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0">
    <div class="card"><h3>Reference Aligned</h3><div class="big">{float(calign['ref_aligned_pct']):.2f}%</div><div>{int(calign['ref_aligned_bp']):,} / {int(calign['ref_eval_bp']):,} bp ({_esc(aligner_disp)})</div></div>
    <div class="card"><h3>NGA50 / LGA50</h3><div class="big">{int(calign['nga50_bp']):,} bp</div><div>NGA90: {int(calign['nga90_bp']):,} bp (LGA50={int(calign['lga50'])})</div></div>
    <div class="card"><h3>Gap-Compressed Identity</h3><div class="big">{float(calign['gap_compressed_identity_pct']):.3f}%</div><div>Ref Alignment Identity (QV-scale): {ref_id_qv:.1f} (BLAST: {float(calign['blast_identity_pct']):.3f}%)</div></div>
    <div class="card"><h3>1:1 Chromosomes / Purity</h3><div class="big">{tiers.get('1to1_complete', 0)} 1:1</div><div>Chr-scale: {tiers.get('chromosome_scale', 0)} | Purity: {float(calign['scaffold_chr_purity_pct']):.2f}% | Multi-chr chimera/fusion: {chim_fusion}</div></div>
  </div>
  <p class="subtitle">Caveat: Ref Alignment Identity (QV-scale) equals -10*log10(1 - gap_compressed_identity) and reflects both biological divergence from the reference genome and assembly consensus error. Multi-chromosome spans (interchrom_chimera_or_fusion_count) reflect either scaffolding chimeras or genuine karyotype fusions relative to the reference.</p>
  {svg_block}
  <table>
    <thead><tr><th>Reference Chrom</th><th>Length (bp)</th><th>Primary Scaffold</th><th>Ref Covered</th><th>Primary Covered</th><th>Gap-Comp ID</th><th>Chr NGA50 (bp)</th><th>Collinearity rho</th><th>Inversions (10 kb+)</th><th>Tier</th></tr></thead>
    <tbody>{chr_rows_html}</tbody>
  </table>
"""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Focaloop AssemblyLoop Report — {_esc(meta.get('sample_name', 'assembly'))}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <h1>Focaloop AssemblyLoop Report</h1>
  <p class="subtitle">Mode: <b>{_esc(meta['effective_mode'])}</b> | Tech: <b>{_esc(meta['tech'])}</b> |
  Hi-C Preset: <b>{_esc(meta['hic_preset'])}</b> | Stop: <b>{_esc(meta['stop_reason'])}</b> |
  Wall: <b>{meta['wall_seconds']:.1f}s</b></p>
  {org_banner_html}
  <div class="cards" style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0">
    <div class="card"><h3>Primary Total</h3><div class="big">{prim['total_bp']:,} bp</div><div>{prim['n_seqs']:,} scaffolds</div></div>
    <div class="card"><h3>Scaffold N50 / auN</h3><div class="big">{prim['n50']:,} bp</div><div>auN: {prim['aun']:,.0f} bp (L50={prim['l50']})</div></div>
    <div class="card"><h3>Haplotig Purge Gate</h3><div class="big">{_esc(meta['purge_gate'])}</div><div>Residual gaps: {prim['n_gaps']:,}</div></div>
    <div class="card"><h3>Decontamination Gate</h3><div class="big">{decon.get('HOST_RESCUED', 0)} rescued</div><div>Cobionts removed: {decon.get('CONFIRMED_COBIONT', 0)} | Organelles: {org_count}</div></div>
  </div>
  {qc_section_html}
  <h2>Progressive Hi-C Scaffolding Waves</h2>
  <table>
    <thead><tr><th>Wave</th><th>Input Pairs</th><th>Dedup PA5 Pairs</th><th>Scaffolds</th><th>N50 (bp)</th><th>auN (bp)</th><th>L50</th><th>|ΔauN|/auN</th><th>Gate</th></tr></thead>
    <tbody>{wave_rows_html}</tbody>
  </table>{ref_section_html}
</div>
</body>
</html>
"""
    out_p.write_text(doc, encoding="utf-8")
    return out_p


def _assert_no_symlinks_in_tree(root_dir: Path) -> None:
    if root_dir.is_symlink():
        raise ValueError(f"Symbolic links are forbidden in state bundle root: {root_dir}")
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dp = Path(dirpath)
        for name in (*dirnames, *filenames):
            cand = dp / name
            if cand.is_symlink():
                raise ValueError(f"Symbolic link forbidden inside state bundle: {cand.name!r}")


def _copy_tree_contents(src_dir: Path, dst_dir: Path) -> None:
    _assert_no_symlinks_in_tree(src_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_symlink():
            raise ValueError(f"Symbolic link forbidden inside state bundle: {item.name!r}")
        dst = dst_dir / item.name
        if item.resolve() == dst.resolve():
            continue
        if item.is_dir():
            shutil.copytree(item, dst, symlinks=False, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, dst)


def run_assemblyloop_galaxy(
    *,
    out_primary: str | Path,
    out_haplotypes_dir: str | Path,
    out_organelle: str | Path,
    out_pretext_dir: str | Path,
    out_summary: str | Path,
    out_report: str | Path,
    state_dir: str | Path,
    state_archive: str | Path | None = None,
    long_reads: Sequence[str | Path] | None = None,
    sra_accessions: str | None = None,
    tech: str = "hifi",
    mode: str = "auto",
    genome_size_bp: int = 0,
    hic_r1: Sequence[str | Path] | None = None,
    hic_r2: Sequence[str | Path] | None = None,
    hic_preset: str = "auto",
    paternal_reads: Sequence[str | Path] | None = None,
    maternal_reads: Sequence[str | Path] | None = None,
    paternal_sra: str | None = None,
    maternal_sra: str | None = None,
    ul_reads: Sequence[str | Path] | None = None,
    ul_min_len: int = 50_000,
    max_ul_cov: float = 35.0,
    ul_rate: float = 0.2,
    ul_tip: int = 6,
    resume_state: str | Path | None = None,
    compleasm_lineage: str = "auto",
    budget: str = "auto",
    max_long_cov: float = 45.0,
    wave_pairs: int = 25_000_000,
    aun_stop_tol: float = 0.002,
    memory_max_gib: float = 220.0,
    aligner: str = "auto",
    sample_name: str = "assembly",
    threads: int = 16,
    reuse_work_dir: str | Path | None = None,
    ref_fasta: str | Path | None = None,
    ref_ncbi_accession: str | None = None,
    ref_dbkey: str = "",
    ref_name: str = "",
    ref_aligner: str = "auto",
    out_chrom_align: str | Path | None = None,
    out_cobionts: str | Path | None = None,
    enable_gap_closing: bool = False,
) -> dict[str, Any]:
    """Execute full `focaloop assemblyloop` or multi-haplotype `--resume-state` incremental upgrade."""
    t_start = time.time()
    bins = ensure_asm_native_bins()
    state_root = Path(state_dir).resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    store = FocaloopStateStore(state_root)
    eff_memory_max_gib = resolve_effective_memory_max_gib(
        memory_max_gib, include_host_memtotal=(float(memory_max_gib or 220.0) >= 220.0)
    )
    tool_versions = _collect_tool_versions()

    hap_dir = Path(out_haplotypes_dir)
    pre_dir = Path(out_pretext_dir)
    hap_dir.mkdir(parents=True, exist_ok=True)
    pre_dir.mkdir(parents=True, exist_ok=True)

    eff_reuse = str(reuse_work_dir or os.environ.get("FOCALOOP_REUSE_WORK_DIR") or "").strip()
    if eff_reuse and Path(eff_reuse).is_dir():
        work_tmp = None
        work = Path(eff_reuse).resolve()
    else:
        work_tmp = tempfile.TemporaryDirectory(prefix="focaloop_asmloop_")
        work = Path(work_tmp.name)

    try:
        if bool(hic_r1) != bool(hic_r2):
            raise ValueError("Provide both --hic-r1 and --hic-r2 for paired-end Hi-C")

        # Handle `--resume-state`: validate all meta-derived paths strictly inside state_root BEFORE any read/write!
        if resume_state:
            prev_dir, prev_tmp = materialize_state(resume_state)
            try:
                _assert_no_symlinks_in_tree(prev_dir)
                prev_meta_file = _safe_state_member_path(prev_dir, STATE_META, STATE_META)
                prev_meta = json.loads(prev_meta_file.read_text(encoding="utf-8"))
                _validate_state_meta_paths(prev_dir, prev_meta)
                _copy_tree_contents(prev_dir, state_root)
                validated = _validate_state_meta_paths(state_root, prev_meta)

                gsize = genome_size_bp or int(prev_meta.get("genome_size_bp") or 0)
                supp_reads = list(ul_reads or []) or (list(long_reads or []) if enable_gap_closing else [])
                read_preset = "map-ont" if (ul_reads or tech == "ont") else "map-hifi"
                has_resume_hic = bool(hic_r1 and hic_r2)

                base_fa1 = validated["primary_fasta_in_state"]
                agp1 = validated["primary_agp"]
                ctg1 = _safe_state_member_path(state_root, "hap1_contigs.fa", "hap1_contigs.fa")
                lowq1 = _safe_state_member_path(state_root, "hap1_scaffolds.lowQ.bed", "hap1_scaffolds.lowQ.bed")
                base_fa2 = validated["hap2_fasta_in_state"]
                agp2 = validated["hap2_agp"]
                ctg2 = _safe_state_member_path(state_root, "hap2_contigs.fa", "hap2_contigs.fa")
                lowq2 = _safe_state_member_path(state_root, "hap2_scaffolds.lowQ.bed", "hap2_scaffolds.lowQ.bed")
                is_dip_resume = bool(prev_meta.get("is_diploid")) and (base_fa2.is_file() or ctg2.is_file())
                alt_state = validated["alternate_fasta_in_state"]
                org_state = validated["organelle_fasta_in_state"]
                prev_org_bytes = org_state.read_bytes() if (org_state.is_file() and org_state.stat().st_size > 0) else b""

                if has_resume_hic:
                    assert hic_r1 is not None and hic_r2 is not None
                    if hic_preset == "auto" and not is_stream_only_input(hic_r1[0]):
                        sample_seqs = sample_fastq_sequences(hic_r1[0], max_reads=10_000)
                        det_preset_r, yahs_enz_r, junc_motifs_r = detect_hic_enzyme_preset(sample_seqs)
                    else:
                        cand_p = hic_preset if hic_preset in HIC_ENZYME_PRESETS else str(prev_meta.get("hic_preset") or "arima_v2")
                        det_preset_r = cand_p if cand_p in HIC_ENZYME_PRESETS else "arima_v2"
                        yahs_enz_r = HIC_ENZYME_PRESETS[det_preset_r]["yahs_enzymes"]
                        junc_motifs_r = HIC_ENZYME_PRESETS[det_preset_r]["junctions"]

                    has_manual_curation = bool(prev_meta.get("curation_history"))
                    scaf_in_1 = base_fa1 if (has_manual_curation or not (ctg1.is_file() and ctg1.stat().st_size > 0)) else ctg1
                    scaf_in_2 = base_fa2 if (has_manual_curation or not (ctg2.is_file() and ctg2.stat().st_size > 0)) else ctg2

                    def _unlift_bed_if_1to1(bed_p: Path, agp_p: Path, out_bed: Path) -> Path | None:
                        if not (bed_p.is_file() and bed_p.stat().st_size > 0):
                            return None
                        if not agp_p.is_file():
                            return bed_p
                        rows_a = [r for r in parse_agp_rows(agp_p) if r["part_type"] == "W"]
                        counts_obj: dict[str, int] = {}
                        for r in rows_a:
                            counts_obj[str(r["object"])] = counts_obj.get(str(r["object"]), 0) + 1
                        map_1to1 = {
                            str(r["object"]): str(r["component_id"])
                            for r in rows_a
                            if counts_obj.get(str(r["object"]), 0) == 1 and int(r["object_beg"]) == 1 and int(r["component_beg"]) == 1 and str(r.get("orientation", "+")) != "-"
                        }
                        if not map_1to1:
                            return None
                        lines_out: list[str] = []
                        for ln in bed_p.read_text(encoding="utf-8").splitlines():
                            if not ln.strip() or ln.startswith("#"):
                                continue
                            cols = ln.split("\t")
                            if cols[0] in map_1to1:
                                cols[0] = map_1to1[cols[0]]
                                lines_out.append("\t".join(cols))
                        if not lines_out:
                            return None
                        out_bed.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
                        return out_bed

                    raw_lowq_map: dict[str, Path | None] = {
                        "hap1": (_unlift_bed_if_1to1(lowq1, agp1, work / "hap1_unlift.lowQ.bed") if scaf_in_1 == ctg1 else (lowq1 if lowq1.is_file() else None)),
                        "hap2": (_unlift_bed_if_1to1(lowq2, agp2, work / "hap2_unlift.lowQ.bed") if (is_dip_resume and scaf_in_2 == ctg2) else (lowq2 if (is_dip_resume and lowq2.is_file()) else None)),
                    }
                    scaf_inputs: dict[str, Path] = {"hap1": scaf_in_1}
                    if is_dip_resume and scaf_in_2.is_file() and scaf_in_2.stat().st_size > 0:
                        scaf_inputs["hap2"] = scaf_in_2
                    else:
                        is_dip_resume = False

                    eff_gsize_r = int(gsize or fasta_contiguity_stats(scaf_in_1)["total_bp"])
                    comp_stats_r, comp_per_ctg1_r, comp_ft1_r, comp_status_r = _run_compleasm_if_available(
                        scaf_in_1, compleasm_lineage, threads, work, genome_size_bp=eff_gsize_r
                    )
                    if comp_stats_r is None and prev_meta.get("compleasm"):
                        comp_stats_r = prev_meta.get("compleasm")
                        comp_status_r = str(prev_meta.get("compleasm_status") or comp_status_r)
                    comp_per_ctg2_r: dict[str, int] = {}
                    comp_ft2_r: Path | None = None
                    if is_dip_resume:
                        _, comp_per_ctg2_r, comp_ft2_r, _ = _run_compleasm_if_available(
                            scaf_inputs["hap2"], compleasm_lineage, threads, work, genome_size_bp=eff_gsize_r
                        )

                    eff_sn_r = str(prev_meta.get("sample_name") or sample_name or "assembly")
                    plan_r = choose_hic_execution_plan(
                        eff_gsize_r, is_diploid=is_dip_resume, memory_max_gib=eff_memory_max_gib, threads=threads, preferred_aligner=aligner
                    )

                    def _run_resume_hap(hkey: str) -> dict[str, Any]:
                        return _scaffold_one_haplotype_waves(
                            scaf_inputs[hkey],
                            hic_r1,
                            hic_r2,
                            work / f"resume_scaf_{hkey}",
                            f"{eff_sn_r}_{hkey}",
                            aligner=plan_r.aligner,
                            yahs_enzymes=yahs_enz_r,
                            junction_motifs=junc_motifs_r,
                            genome_size_bp=eff_gsize_r,
                            threads=plan_r.threads_per_index,
                            dedup_bits=plan_r.dedup_bits,
                            wave_pairs=wave_pairs,
                            rel_aun_tol=aun_stop_tol,
                            exhaustive=(budget == "exhaustive"),
                            asm_hic_bin=bins["asm_hic_core"],
                        )

                    hap_res_r: dict[str, dict[str, Any]] = {}
                    if is_dip_resume and plan_r.topology == "dual_concurrent":
                        with ThreadPoolExecutor(max_workers=2) as pool_r:
                            futs_r = {hk: pool_r.submit(_run_resume_hap, hk) for hk in scaf_inputs}
                            for hk, fr in futs_r.items():
                                hap_res_r[hk] = fr.result()
                    else:
                        for hk in scaf_inputs:
                            hap_res_r[hk] = _run_resume_hap(hk)

                    from .data_assets import resolve_data_asset

                    sketch_def_r = resolve_data_asset("assemblyloop/hallmark_microbial_organelle.syncmers.bin", required=False)
                    decon_counts_r: dict[str, int] = {}
                    final_fastas_r: dict[str, Path] = {}
                    zoom_sums_r: dict[str, dict[str, Any]] = {}
                    org_coll_r = work / "resume_organelles.fa"
                    org_coll_r.write_text("", encoding="utf-8")
                    saved_pre_dir = _safe_state_member_path(state_root, "pretext", "pretext")
                    saved_pre_dir.mkdir(parents=True, exist_ok=True)
                    kraken2_st_r = str(prev_meta.get("kraken2_status") or "SKIP_NO_KRAKEN2_DB")

                    st4_by_hap: dict[str, tuple[Path, Path, Path, Path | None]] = {}
                    for hk, hres in hap_res_r.items():
                        scaf_agp_r: Path = hres["scaffolds_agp"]
                        state_ctg_p = _safe_state_member_path(state_root, f"{hk}_contigs.fa", f"{hk}_contigs.fa")
                        if not state_ctg_p.is_file():
                            shutil.copy2(scaf_inputs[hk], state_ctg_p)
                        shutil.copy2(scaf_agp_r, _safe_state_member_path(state_root, f"{hk}_all.agp", f"{hk}_all.agp"))

                        ft_cur = comp_ft1_r if hk == "hap1" else comp_ft2_r
                        cnt_cur = comp_per_ctg1_r if hk == "hap1" else comp_per_ctg2_r
                        scaf_comp_r = (
                            lift_compleasm_table_to_scaffolds(ft_cur, scaf_agp_r)
                            if (ft_cur and ft_cur.is_file())
                            else lift_contig_counts_to_scaffolds(cnt_cur, scaf_agp_r)
                        )
                        lifted_lq: Path | None = None
                        rlq = raw_lowq_map.get(hk)
                        if rlq and rlq.is_file():
                            lifted_lq = _safe_state_member_path(state_root, f"{hk}_scaffolds.lowQ.bed", f"{hk}_scaffolds.lowQ.bed")
                            lift_contig_bed_to_scaffolds(rlq, scaf_agp_r, lifted_lq)

                        krak_h, k2_s = run_kraken2_microbial_screen(
                            hres["scaffolds_fa"], threads=threads, work_dir=work / f"resume_kraken2_{hk}"
                        )
                        if hk == "hap1":
                            kraken2_st_r = k2_s

                        nuc_fa_r = work / f"resume_{hk}_nuclear.fa"
                        org_fa_r = work / f"resume_{hk}_organelle.fa"
                        cob_fa_r = _safe_state_member_path(state_root, f"{hk}_cobionts.fa", f"{hk}_cobionts.fa")
                        prev_cob_txt = cob_fa_r.read_text(encoding="utf-8") if (scaf_inputs[hk] != state_ctg_p and cob_fa_r.is_file()) else ""
                        aud_name = "decon_audit.tsv" if hk == "hap1" else f"{hk}_decon_audit.tsv"
                        aud_tsv_r = _safe_state_member_path(state_root, aud_name, aud_name)
                        adap_tsv_r = _safe_state_member_path(state_root, f"{hk}_adapters.tsv", f"{hk}_adapters.tsv")
                        nuc_agp_r = _safe_state_member_path(state_root, f"{hk}.agp", f"{hk}.agp")

                        decs_r = run_sensor_and_partition_fasta(
                            hres["scaffolds_fa"],
                            nuc_fa_r,
                            org_fa_r,
                            cob_fa_r,
                            aud_tsv_r,
                            sketch_bin=sketch_def_r if (sketch_def_r is not None and sketch_def_r.is_file()) else None,
                            trans_macro_per_kb_map=hres["contacts_map"],
                            compleasm_map=scaf_comp_r,
                            kraken2_microbial_set=krak_h,
                            out_adaptor_tsv=adap_tsv_r,
                            in_agp=scaf_agp_r,
                            out_agp=nuc_agp_r,
                        )
                        if prev_cob_txt:
                            with open(cob_fa_r, "a", encoding="utf-8") as fc_app:
                                fc_app.write(prev_cob_txt)
                        if hk == "hap1":
                            for d in decs_r:
                                decon_counts_r[d.verdict] = decon_counts_r.get(d.verdict, 0) + 1
                        if org_fa_r.is_file() and org_fa_r.stat().st_size > 0 and org_coll_r.stat().st_size == 0:
                            shutil.copy2(org_fa_r, org_coll_r)
                        st4_by_hap[hk] = (nuc_fa_r, nuc_agp_r, state_ctg_p, lifted_lq)

                    if org_coll_r.stat().st_size == 0 and prev_org_bytes:
                        org_coll_r.write_bytes(prev_org_bytes)
                        if int(decon_counts_r.get("ORGANELLE_MITO", 0)) + int(decon_counts_r.get("ORGANELLE_PLASTID", 0)) == 0:
                            prev_dc = prev_meta.get("decon_counts") or {}
                            for ok_k in ("ORGANELLE_MITO", "ORGANELLE_PLASTID"):
                                if int(prev_dc.get(ok_k, 0)) > 0:
                                    decon_counts_r[ok_k] = int(prev_dc[ok_k])

                    for hk, hres in hap_res_r.items():
                        nuc_fa_r, nuc_agp_r, state_ctg_p, lifted_lq = st4_by_hap[hk]
                        sib_nuc = work / ("resume_hap2_nuclear.fa" if hk == "hap1" else "resume_hap1_nuclear.fa")
                        extra_r = [
                            p for p in (sib_nuc if sib_nuc in [v[0] for v in st4_by_hap.values()] else None, alt_state, org_coll_r)
                            if p is not None and Path(p).is_file() and Path(p).stat().st_size > 0
                        ]
                        has_gaps_r = any(r["part_type"] in ("N", "U") for r in parse_agp_rows(nuc_agp_r))
                        if supp_reads and has_gaps_r:
                            zoomed_r = work / f"resume_{hk}_zoomed.fa"
                            zoom_sums_r[hk] = close_gaps_with_long_reads(
                                nuc_fa_r,
                                supp_reads,
                                zoomed_r,
                                agp_path=nuc_agp_r,
                                out_agp=nuc_agp_r,
                                contigs_fasta_append=state_ctg_p if state_ctg_p.is_file() else None,
                                lowq_bed=lifted_lq,
                                read_preset=read_preset,
                                threads=threads,
                                store=store if hk == "hap1" else None,
                                assembly_label=hk,
                                extra_ref_fastas=extra_r or None,
                            )
                            final_fastas_r[hk] = zoomed_r
                        else:
                            extract_residual_targets(
                                nuc_fa_r,
                                agp_path=nuc_agp_r,
                                lowq_bed=lifted_lq,
                                store=store if hk == "hap1" else None,
                                assembly_label=hk,
                            )
                            zoom_sums_r[hk] = {"n_gaps_total": 0, "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}
                            final_fastas_r[hk] = nuc_fa_r

                        shutil.copy2(final_fastas_r[hk], _safe_state_member_path(state_root, f"{hk}_nuclear.fa", f"{hk}_nuclear.fa"))
                        if hres["pretext_file"] is not None and Path(hres["pretext_file"]).is_file():
                            shutil.copy2(hres["pretext_file"], pre_dir / f"{hk}.pretext")
                            shutil.copy2(hres["pretext_file"], saved_pre_dir / f"{hk}.pretext")

                    shutil.copy2(final_fastas_r["hap1"], out_primary)
                    if is_dip_resume and "hap2" in final_fastas_r:
                        shutil.copy2(final_fastas_r["hap1"], hap_dir / "hap1.fasta")
                        shutil.copy2(final_fastas_r["hap2"], hap_dir / "hap2.fasta")
                    else:
                        shutil.copy2(final_fastas_r["hap1"], hap_dir / "primary.fasta")

                    if alt_state.is_file() and alt_state.stat().st_size > 0:
                        shutil.copy2(alt_state, hap_dir / "alternate.fasta")
                    purged_st_r = validated["purged_haplotigs_in_state"]
                    if purged_st_r.is_file() and purged_st_r.stat().st_size > 0:
                        shutil.copy2(purged_st_r, hap_dir / "purged_haplotigs.fasta")

                    shutil.copy2(org_coll_r, out_organelle)
                    shutil.copy2(org_coll_r, org_state)
                    n_org_r = int(decon_counts_r.get("ORGANELLE_MITO", 0)) + int(decon_counts_r.get("ORGANELLE_PLASTID", 0))
                    if n_org_r == 0 and org_coll_r.stat().st_size > 0:
                        n_org_r = 1
                    org_status_r = f"FOUND({n_org_r})" if n_org_r > 0 else "WARN_NO_ORGANELLE_FOUND"
                    org_warn_r = "" if n_org_r > 0 else "Zero mitochondrial or plastid contigs were detected in the assembly (organelle.fa is empty)"

                    if out_cobionts:
                        out_cob_p = Path(out_cobionts)
                        out_cob_p.parent.mkdir(parents=True, exist_ok=True)
                        with open(out_cob_p, "w", encoding="utf-8") as fcob:
                            for cname in ("hap1_cobionts.fa", "hap2_cobionts.fa"):
                                csrc = _safe_state_member_path(state_root, cname, cname)
                                if csrc.is_file():
                                    fcob.write(csrc.read_text(encoding="utf-8"))

                    prim_stats_r = fasta_contiguity_stats(out_primary, eff_gsize_r)
                    hap2_stats_r = fasta_contiguity_stats(final_fastas_r["hap2"], eff_gsize_r) if "hap2" in final_fastas_r else None
                    calign_res_r, calign_svg_r = _maybe_run_ref_alignability(
                        asm_fasta=out_primary,
                        state_root=state_root,
                        work_dir=work,
                        sample_name=eff_sn_r,
                        threads=threads,
                        ref_fasta=ref_fasta,
                        ref_ncbi_accession=ref_ncbi_accession,
                        ref_dbkey=ref_dbkey,
                        ref_name=ref_name,
                        ref_aligner=ref_aligner,
                        out_chrom_align=out_chrom_align,
                    )
                    prev_kmer_qc_r = prev_meta.get("kmer_qc")
                    if long_reads:
                        new_kqc_r = compute_kmer_qv_and_completeness(
                            out_primary,
                            list(long_reads),
                            hap2_fasta=final_fastas_r.get("hap2"),
                            threads=threads,
                        )
                        kmer_qc_r = new_kqc_r or prev_kmer_qc_r
                    else:
                        kmer_qc_r = prev_kmer_qc_r

                    ul_stage1_prev = bool((prev_meta.get("ul_stage1") or {}).get("enabled", False))
                    stop_r = str(hap_res_r["hap1"]["stop_reason"])
                    closed_r = int(zoom_sums_r["hap1"]["n_gaps_closed"]) + int((zoom_sums_r.get("hap2") or {}).get("n_gaps_closed", 0))
                    gaps_r = int(zoom_sums_r["hap1"]["n_gaps_total"]) + int((zoom_sums_r.get("hap2") or {}).get("n_gaps_total", 0))
                    if supp_reads and gaps_r > 0:
                        stop_r = f"{stop_r}+RESIDUAL_ZOOM_CLOSED({closed_r}/{gaps_r})"

                    phasing_note = (
                        ""
                        if is_dip_resume
                        else "Resumed from unphased primary/alt contigs: Hi-C scaffolded primary contigs to chromosome scale with YaHS --no-contig-ec (full diploid hap1/hap2 unitig graph phasing requires Stage-1 hifiasm --h1/--h2 from long reads + Hi-C)."
                    )
                    meta = {
                        **prev_meta,
                        "version": _FOCALOOP_VERSION,
                        "effective_mode": "resume_hic_diploid" if is_dip_resume else "resume_hic_primary_alt",
                        "is_diploid": bool(is_dip_resume and "hap2" in final_fastas_r),
                        "hic_preset": det_preset_r,
                        "memory_max_gib": eff_memory_max_gib,
                        "hic_plan": {
                            "aligner": plan_r.aligner,
                            "topology": plan_r.topology,
                            "est_peak_ram_gib": plan_r.est_peak_ram_gib,
                            "memory_max_gib": plan_r.memory_max_gib,
                            "threads_per_index": plan_r.threads_per_index,
                        },
                        "yahs_no_contig_ec": True,
                        "ul_stage1_preserved": ul_stage1_prev,
                        "resume_hic_phasing_note": phasing_note,
                        "compleasm_status": comp_status_r,
                        "compleasm": comp_stats_r,
                        "kraken2_status": kraken2_st_r,
                        "organelle_status": org_status_r,
                        "organelle_warning": org_warn_r,
                        "stop_reason": stop_r,
                        "decon_counts": decon_counts_r,
                        "primary_stats": prim_stats_r,
                        "hap2_stats": hap2_stats_r,
                        "hap1_waves": hap_res_r["hap1"]["waves"],
                        "hap2_waves": hap_res_r["hap2"]["waves"] if "hap2" in hap_res_r else None,
                        "zoom_summary": zoom_sums_r["hap1"],
                        "hap2_zoom_summary": zoom_sums_r.get("hap2"),
                        "kmer_qc": kmer_qc_r,
                        "tool_versions": tool_versions,
                        "wall_seconds": round(time.time() - t_start, 2),
                    }
                    if calign_res_r is not None:
                        meta["chrom_alignability"] = calign_res_r
                    write_json(state_root / STATE_META, meta)
                    _write_summary_tsv(out_summary, meta)
                    render_assemblyloop_report(out_report, meta, synteny_svg=calign_svg_r)
                    if state_archive:
                        pack_state(state_root, state_archive)
                    return meta

                orig_fa1_snap = work / "hap1_pre_zoom_snap.fa"
                if base_fa1.is_file():
                    shutil.copy2(base_fa1, orig_fa1_snap)

                extra_refs_1 = [
                    p for p in (base_fa2 if is_dip_resume else None, alt_state, org_state)
                    if p is not None and p.is_file() and p.stat().st_size > 0
                ]
                if supp_reads:
                    zoom1 = close_gaps_with_long_reads(
                        base_fa1,
                        supp_reads,
                        out_primary,
                        agp_path=agp1 if agp1.is_file() else None,
                        out_agp=agp1 if agp1.is_file() else None,
                        contigs_fasta_append=ctg1 if ctg1.is_file() else None,
                        lowq_bed=lowq1 if lowq1.is_file() else None,
                        read_preset=read_preset,
                        threads=threads,
                        store=store,
                        assembly_label="hap1",
                        extra_ref_fastas=extra_refs_1 or None,
                    )
                    shutil.copy2(out_primary, base_fa1)
                else:
                    shutil.copy2(base_fa1, out_primary)
                    zoom1 = {"n_gaps_total": 0, "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}

                zoom2: dict[str, Any] | None = None
                hap2_stats = prev_meta.get("hap2_stats")

                if is_dip_resume:
                    tmp_hap2_out = work / "hap2_resumed.fa"
                    extra_refs_2 = [
                        p for p in (orig_fa1_snap if orig_fa1_snap.is_file() else base_fa1, alt_state, org_state)
                        if p is not None and p.is_file() and p.stat().st_size > 0
                    ]
                    if supp_reads:
                        zoom2 = close_gaps_with_long_reads(
                            base_fa2,
                            supp_reads,
                            tmp_hap2_out,
                            agp_path=agp2 if agp2.is_file() else None,
                            out_agp=agp2 if agp2.is_file() else None,
                            contigs_fasta_append=ctg2 if ctg2.is_file() else None,
                            lowq_bed=lowq2 if lowq2.is_file() else None,
                            read_preset=read_preset,
                            threads=threads,
                            store=None,
                            assembly_label="hap2",
                            extra_ref_fastas=extra_refs_2 or None,
                        )
                        shutil.copy2(tmp_hap2_out, base_fa2)
                    else:
                        shutil.copy2(base_fa2, tmp_hap2_out)
                        zoom2 = {"n_gaps_total": 0, "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}
                    shutil.copy2(out_primary, hap_dir / "hap1.fasta")
                    shutil.copy2(tmp_hap2_out, hap_dir / "hap2.fasta")
                    hap2_stats = fasta_contiguity_stats(base_fa2, gsize)
                else:
                    shutil.copy2(out_primary, hap_dir / "primary.fasta")

                if alt_state.is_file() and alt_state.stat().st_size > 0:
                    shutil.copy2(alt_state, hap_dir / "alternate.fasta")
                purged_state = validated["purged_haplotigs_in_state"]
                if purged_state.is_file() and purged_state.stat().st_size > 0:
                    shutil.copy2(purged_state, hap_dir / "purged_haplotigs.fasta")

                if org_state.is_file():
                    shutil.copy2(org_state, out_organelle)
                else:
                    Path(out_organelle).write_text("", encoding="utf-8")

                if out_cobionts:
                    out_cob_p = Path(out_cobionts)
                    out_cob_p.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_cob_p, "w", encoding="utf-8") as fcob:
                        for cname in ("hap1_cobionts.fa", "hap2_cobionts.fa"):
                            csrc = _safe_state_member_path(state_root, cname, cname)
                            if csrc.is_file():
                                fcob.write(csrc.read_text(encoding="utf-8"))

                saved_pre_dir = _safe_state_member_path(state_root, "pretext", "pretext")
                if saved_pre_dir.is_dir():
                    for pf in saved_pre_dir.glob("*.pretext"):
                        if not pf.is_symlink():
                            shutil.copy2(pf, pre_dir / pf.name)
                elif allow_toy_fallback():
                    (pre_dir / "hap1.pretext").write_bytes(b"PRETEXT_STUB\n")

                prim_stats = fasta_contiguity_stats(out_primary, gsize)
                calign_res, calign_svg = _maybe_run_ref_alignability(
                    asm_fasta=out_primary,
                    state_root=state_root,
                    work_dir=work,
                    sample_name=sample_name,
                    threads=threads,
                    ref_fasta=ref_fasta,
                    ref_ncbi_accession=ref_ncbi_accession,
                    ref_dbkey=ref_dbkey,
                    ref_name=ref_name,
                    ref_aligner=ref_aligner,
                    out_chrom_align=out_chrom_align,
                )
                prev_kmer_qc = prev_meta.get("kmer_qc")
                if prev_kmer_qc and prev_meta.get("tech") == "hifi" and ul_reads and not long_reads:
                    # Preserve HiFi k-mer QV rather than overwriting with noisy UL-ONT k-mer error rates
                    kmer_qc_res = prev_kmer_qc
                else:
                    new_kqc = compute_kmer_qv_and_completeness(
                        out_primary,
                        supp_reads,
                        hap2_fasta=base_fa2 if is_dip_resume else None,
                        threads=threads,
                    )
                    if prev_kmer_qc and new_kqc and float(new_kqc.get("kmer_qv", 0.0)) + 5.0 < float(prev_kmer_qc.get("kmer_qv", 0.0)):
                        kmer_qc_res = prev_kmer_qc
                    else:
                        kmer_qc_res = new_kqc or prev_kmer_qc
                closed_tot = int(zoom1["n_gaps_closed"]) + (int(zoom2["n_gaps_closed"]) if zoom2 else 0)
                gaps_tot = int(zoom1["n_gaps_total"]) + (int(zoom2["n_gaps_total"]) if zoom2 else 0)
                meta = {
                    **prev_meta,
                    "version": _FOCALOOP_VERSION,
                    "effective_mode": "resume_gapfill",
                    "memory_max_gib": eff_memory_max_gib,
                    "stop_reason": f"RESIDUAL_ZOOM_CLOSED({closed_tot}/{gaps_tot})",
                    "primary_stats": prim_stats,
                    "hap2_stats": hap2_stats,
                    "zoom_summary": zoom1,
                    "hap2_zoom_summary": zoom2,
                    "kmer_qc": kmer_qc_res,
                    "tool_versions": tool_versions,
                    "wall_seconds": round(time.time() - t_start, 2),
                }
                if calign_res is not None:
                    meta["chrom_alignability"] = calign_res
                write_json(state_root / STATE_META, meta)
                _write_summary_tsv(out_summary, meta)
                render_assemblyloop_report(out_report, meta, synteny_svg=calign_svg)
                if state_archive:
                    pack_state(state_root, state_archive)
                return meta
            finally:
                if prev_tmp is not None:
                    prev_tmp.cleanup()

        lr_list = [Path(p) for p in (long_reads or [])]
        if sra_accessions:
            lr_list.extend(_stage_sra_long_reads(sra_accessions, work))
        if not lr_list:
            raise ValueError("Provide --long-reads or --sra-accessions (or --resume-state with --ul-reads)")

        # Stage 0: Trio parental yak construction (Logan fast-path or 2-pass raw FASTQs, fail-closed!)
        pat_accs = _parse_acc_list(paternal_sra)
        mat_accs = _parse_acc_list(maternal_sra)
        has_parental_sra = bool(pat_accs or mat_accs)
        has_parental_reads = bool(paternal_reads or maternal_reads)
        trio_requested = (mode == "trio_diploid") or has_parental_sra or has_parental_reads

        pat_yak_path: Path | None = None
        mat_yak_path: Path | None = None
        if trio_requested:
            py_cand = work / "pat.yak"
            my_cand = work / "mat.yak"
            if has_parental_sra:
                if not (pat_accs and mat_accs):
                    raise ValueError("Both --paternal-sra and --maternal-sra are required for Logan Trio phasing")
                ok_p = build_yak_from_logan_unitigs(pat_accs, py_cand, threads=threads)
                ok_m = build_yak_from_logan_unitigs(mat_accs, my_cand, threads=threads) if ok_p else False
                if ok_p and ok_m:
                    pat_yak_path, mat_yak_path = py_cand, my_cand
                elif paternal_reads and maternal_reads:
                    pat_yak_path = build_yak_from_reads(paternal_reads, py_cand, threads=threads)
                    mat_yak_path = build_yak_from_reads(maternal_reads, my_cand, threads=threads)
                else:
                    raise RuntimeError(
                        f"Failed building parental yak databases from Logan SRA unitigs "
                        f"(paternal={pat_accs}, maternal={mat_accs}) and no fallback parental FASTQs were supplied"
                    )
            elif has_parental_reads:
                if not (paternal_reads and maternal_reads):
                    raise ValueError("Both --paternal-reads and --maternal-reads are required for Trio phasing")
                pat_yak_path = build_yak_from_reads(paternal_reads, py_cand, threads=threads)
                mat_yak_path = build_yak_from_reads(maternal_reads, my_cand, threads=threads)
            else:
                raise ValueError("trio_diploid mode requires (--paternal-sra & --maternal-sra) or (--paternal-reads & --maternal-reads)")

        has_hic = bool(hic_r1 and hic_r2)
        if bool(hic_r1) != bool(hic_r2):
            raise ValueError("Provide both --hic-r1 and --hic-r2 for paired-end Hi-C")
        has_trio = bool(pat_yak_path and mat_yak_path)

        if mode == "auto":
            if has_trio:
                eff_mode = "trio_diploid"
            elif has_hic:
                eff_mode = "hic_diploid"
            else:
                eff_mode = "primary_alt"
        else:
            eff_mode = mode
            if eff_mode == "trio_diploid" and not has_trio:
                raise RuntimeError("trio_diploid mode requires valid paternal and maternal yak k-mer databases")

        if hic_preset == "auto" and has_hic and hic_r1 and not is_stream_only_input(hic_r1[0]):
            sample_seqs = sample_fastq_sequences(hic_r1[0], max_reads=10_000)
            det_preset, yahs_enz, junc_motifs = detect_hic_enzyme_preset(sample_seqs)
        else:
            det_preset = hic_preset if hic_preset in HIC_ENZYME_PRESETS else "arima_v2"
            yahs_enz = HIC_ENZYME_PRESETS[det_preset]["yahs_enzymes"]
            junc_motifs = HIC_ENZYME_PRESETS[det_preset]["junctions"]

        # Stage 1 + Stage 3 checkpoint reuse ONLY when `work` holds completed contigs/scaffolds AND matching input fingerprint!
        cur_fp = _compute_assembly_input_fingerprint(
            lr_list=lr_list,
            hic_r1=hic_r1,
            hic_r2=hic_r2,
            paternal_reads=paternal_reads,
            maternal_reads=maternal_reads,
            ul_reads=ul_reads,
            sra_accessions=sra_accessions,
            paternal_sra=paternal_sra,
            maternal_sra=maternal_sra,
            tech=tech,
            eff_mode=eff_mode,
            genome_size_bp=genome_size_bp,
            budget=budget,
            max_long_cov=max_long_cov,
            ul_min_len=ul_min_len,
            max_ul_cov=max_ul_cov,
            ul_rate=ul_rate,
            ul_tip=ul_tip,
            sample_name=sample_name,
        )
        fp_file = work / "input_fingerprint.json"
        fp_matches = False
        if work_tmp is None and fp_file.is_file():
            try:
                fp_matches = json.loads(fp_file.read_text(encoding="utf-8")) == cur_fp
            except Exception:
                fp_matches = False

        reused_ok = (
            work_tmp is None
            and fp_matches
            and (work / "contigs" / f"{sample_name}.hap1.p_ctg.fa").is_file()
            and (work / "scaf_hap1" / f"{sample_name}_hap1_scaffolds_final.fa").is_file()
            and (work / "scaf_hap1" / f"{sample_name}_hap1_scaffolds_final.agp").is_file()
        )
        if work_tmp is None and not reused_ok:
            for stale_sub in ("contigs", "scaf_hap1", "scaf_hap2"):
                shutil.rmtree(work / stale_sub, ignore_errors=True)

        purged_haplotigs_path: Path | None = None
        comp_status = "SKIP_NO_COMPLEASM_DB"
        ul_stage1_telemetry: dict[str, Any] = {
            "enabled": False,
            "raw_reads": 0,
            "raw_bp": 0,
            "short_discarded": 0,
            "kept_reads": 0,
            "kept_bp": 0,
            "min_len_bp": int(ul_min_len),
            "keep_frac": 1.0,
        }
        staged_ul_cleanup: list[Path] = []
        stage1_ul_files: list[str | Path] = []

        if reused_ok:
            if (work / "ul_stage1_telemetry.json").is_file():
                try:
                    ul_stage1_telemetry = json.loads((work / "ul_stage1_telemetry.json").read_text(encoding="utf-8"))
                except Exception:
                    pass
            used_hifiasm_streaming = probe_hifiasm_streaming()
            total_raw_bp = 0
            total_kept_bp = 0
            total_chimeras = 0
            for st_f in sorted(work.glob("trim_*.json")):
                st_d = json.loads(st_f.read_text(encoding="utf-8"))
                total_raw_bp += int(st_d["raw_bp"])
                total_kept_bp += int(st_d["kept_bp"])
                total_chimeras += int(st_d["chimera_discarded"])
            keep_frac = round(min(1.0, total_kept_bp / float(max(total_raw_bp, 1))), 6) if total_raw_bp > 0 else 1.0
            purged_cand = work / "contigs" / f"{sample_name}.hap1.purged.fa"
            hap1_fa_p = purged_cand if purged_cand.is_file() else (work / "contigs" / f"{sample_name}.hap1.p_ctg.fa")
            ctg_out: dict[str, Path] = {"hap1_fa": hap1_fa_p}
            alt_cand = work / "contigs" / f"{sample_name}.alt.a_ctg.fa"
            if alt_cand.is_file() and alt_cand.stat().st_size > 0:
                ctg_out["alt_fa"] = alt_cand
            purged_seqs_cand = work / "contigs" / f"{sample_name}.hap1.purged.purged_haplotigs.fa"
            if purged_seqs_cand.is_file() and purged_seqs_cand.stat().st_size > 0:
                purged_haplotigs_path = purged_seqs_cand
            for bed_c in sorted((work / "contigs").glob(f"{sample_name}*hap1*.lowQ.bed")) + sorted((work / "contigs").glob(f"{sample_name}*.p_ctg.lowQ.bed")):
                ctg_out["hap1_lowq_bed"] = bed_c
                break
            hap2_cand = work / "contigs" / f"{sample_name}.hap2.p_ctg.fa"
            if hap2_cand.is_file() and (work / "scaf_hap2" / f"{sample_name}_hap2_scaffolds_final.fa").is_file():
                ctg_out["hap2_fa"] = hap2_cand
                for bed_c2 in sorted((work / "contigs").glob(f"{sample_name}*hap2*.lowQ.bed")):
                    ctg_out["hap2_lowq_bed"] = bed_c2
                    break

            eff_gsize = int(genome_size_bp or fasta_contiguity_stats(ctg_out["hap1_fa"])["total_bp"])
            comp_stats, comp_per_ctg1, comp_ft1 = _parse_compleasm_dir(work / f"compleasm_{hap1_fa_p.stem}")
            if comp_stats is None:
                comp_stats, comp_per_ctg1, comp_ft1 = _parse_compleasm_dir(work / f"compleasm_{sample_name}.hap1.p_ctg")
            if comp_stats is not None:
                comp_status = f"OK({comp_stats.get('lineage', compleasm_lineage)})"
            skip_purge, purge_reason = should_skip_purge_dups(
                float(comp_stats["D"]) if comp_stats and "D" in comp_stats else None,
                compleasm_dup_count=int(comp_stats["D_count"]) if comp_stats and "D_count" in comp_stats else None,
                compleasm_total_loci=int(comp_stats["N"]) if comp_stats and "N" in comp_stats else None,
                compleasm_status=comp_status,
            )
            if purged_cand.is_file():
                purge_reason = f"{purge_reason}->PURGED"
            is_dip = "hap2_fa" in ctg_out
            comp_per_ctg2 = {}
            comp_ft2 = None
            if is_dip:
                _, comp_per_ctg2, comp_ft2 = _parse_compleasm_dir(work / f"compleasm_{ctg_out['hap2_fa'].stem}")
            plan = choose_hic_execution_plan(
                int(eff_gsize), is_diploid=is_dip, memory_max_gib=eff_memory_max_gib, threads=threads, preferred_aligner=aligner
            )
            hap_results = {
                "hap1": _load_reused_scaf_dir(
                    work / "scaf_hap1",
                    f"{sample_name}_hap1",
                    int(eff_gsize),
                    wave_pairs,
                    aun_stop_tol,
                    (budget == "exhaustive" or not has_hic),
                )
            }
            if is_dip:
                hap_results["hap2"] = _load_reused_scaf_dir(
                    work / "scaf_hap2",
                    f"{sample_name}_hap2",
                    int(eff_gsize),
                    wave_pairs,
                    aun_stop_tol,
                    (budget == "exhaustive" or not has_hic),
                )
        else:
            # Stage 1: Single-pass multi-file byte-budget + FracMinHash k=21 genome-size scout + SMRTbell filter
            trim_exe = bins["asm_trim_core"]
            smrt_flag = "" if tech == "hifi" else "--no-smrtbell"
            pre_gsize = int(genome_size_bp)
            has_stream_lr = any(is_stream_only_input(p) for p in lr_list)

            post_qc_bp_total = 0
            if budget == "auto" and not has_stream_lr:
                cnt_json = work / "count_all.json"
                sketch_flag = "--sketch-k21" if pre_gsize <= 0 else ""
                stream_all = build_magic_stream_shell_cmd(lr_list, threads=4)
                subprocess.run(
                    [
                        "bash",
                        "-c",
                        f"set -eo pipefail && {stream_all} | {shlex.quote(str(trim_exe))} --count-only {smrt_flag} {sketch_flag} --min-len 500 --out-stats {shlex.quote(str(cnt_json))} -",
                    ],
                    check=True,
                )
                cnt_d = json.loads(cnt_json.read_text(encoding="utf-8"))
                post_qc_bp_total = int(cnt_d["kept_bp"])
                if pre_gsize <= 0:
                    raw_h = cnt_d.get("kmer21_hist") or []
                    hist = [(int(pair[0]), int(pair[1])) for pair in raw_h if len(pair) == 2]
                    g_hat, peak_hom, _, _ = estimate_genome_from_kmer_hist(hist, k=21)
                    if peak_hom >= 4.0:
                        pre_gsize = g_hat
                cnt_json.unlink(missing_ok=True)
                keep_frac = (
                    compute_auto_keep_frac(
                        post_qc_bp_total,
                        pre_gsize,
                        target_cap_x=max_long_cov,
                        trigger_x=max(max_long_cov, max_long_cov * 1.05),
                    )
                    if pre_gsize > 0
                    else 1.0
                )
            else:
                keep_frac = 1.0

            stream_max_out_bp = (
                int(round(float(max_long_cov) * pre_gsize))
                if (budget == "auto" and has_stream_lr and pre_gsize > 0 and float(max_long_cov) > 0.0)
                else 0
            )

            # Stage-1 Ultra-Long ONT intake filter & depth capper (`hifiasm --ul`):
            # drops short (<50 kb) non-UL reads and caps UL coverage to max_ul_cov (default 35x) via asm_trim_core.
            if ul_reads and tech == "hifi":
                ul_list = [Path(u) for u in ul_reads]
                g_ref_ul = int(genome_size_bp or pre_gsize)
                if int(ul_min_len) <= 0:
                    eff_ul_min_len = 500
                elif 0 < g_ref_ul < 5_000_000 and int(ul_min_len) == 50_000:
                    eff_ul_min_len = min(50_000, max(500, g_ref_ul // 20))
                else:
                    eff_ul_min_len = int(ul_min_len)

                has_stream_ul = any(is_stream_only_input(p) for p in ul_list)
                comp_ul_cmd = "pigz -1 -p 4" if shutil.which("pigz") else "gzip -1"
                ul_stats_json = work / "ul_trim.json"

                if not has_stream_ul:
                    ul_cnt_json = work / "ul_count.json"
                    stream_ul_all = build_magic_stream_shell_cmd(ul_list, threads=4)
                    subprocess.run(
                        [
                            "bash",
                            "-c",
                            (
                                f"set -eo pipefail && {stream_ul_all} | {shlex.quote(str(trim_exe))} "
                                f"--count-only --no-smrtbell --min-len {eff_ul_min_len} "
                                f"--out-stats {shlex.quote(str(ul_cnt_json))} -"
                            ),
                        ],
                        check=True,
                    )
                    ul_cnt = json.loads(ul_cnt_json.read_text(encoding="utf-8"))
                    ul_cnt_json.unlink(missing_ok=True)
                    ul_post_bp = int(ul_cnt["kept_bp"])
                    ul_kept_n = int(ul_cnt["kept_reads"])
                    ul_short_disc = int(ul_cnt["short_discarded"])
                    ul_raw_n = int(ul_cnt["raw_reads"])
                    ul_raw_bp = int(ul_cnt["raw_bp"])
                    ul_keep_frac = (
                        compute_auto_keep_frac(
                            ul_post_bp,
                            g_ref_ul,
                            target_cap_x=max_ul_cov,
                            trigger_x=max(max_ul_cov, max_ul_cov * 1.05),
                        )
                        if (budget == "auto" and g_ref_ul > 0 and float(max_ul_cov) > 0.0)
                        else 1.0
                    )
                    if ul_kept_n == 0:
                        print(
                            f"[focaloop-assemblyloop] warning: 0 --ul-reads met >= {eff_ul_min_len} bp threshold "
                            f"(out of {ul_raw_n} raw UL reads); skipping Stage-1 hifiasm --ul",
                            file=sys.stderr,
                        )
                        ul_stage1_telemetry = {
                            "enabled": False,
                            "raw_reads": ul_raw_n,
                            "raw_bp": ul_raw_bp,
                            "short_discarded": ul_short_disc,
                            "kept_reads": 0,
                            "kept_bp": 0,
                            "min_len_bp": eff_ul_min_len,
                            "keep_frac": ul_keep_frac,
                        }
                    elif ul_short_disc == 0 and ul_keep_frac >= 1.0:
                        stage1_ul_files = [str(p) for p in ul_list]
                        ul_stage1_telemetry = {
                            "enabled": True,
                            "raw_reads": ul_raw_n,
                            "raw_bp": ul_raw_bp,
                            "short_discarded": 0,
                            "kept_reads": ul_kept_n,
                            "kept_bp": ul_post_bp,
                            "min_len_bp": eff_ul_min_len,
                            "keep_frac": 1.0,
                        }
                    else:
                        staged_ul_fq = work / "staged_stage1_ul.fastq.gz"
                        staged_ul_cleanup.append(staged_ul_fq)
                        ul_cap_arg = f"--keep-frac {ul_keep_frac}" if ul_keep_frac < 1.0 else ""
                        subprocess.run(
                            [
                                "bash",
                                "-c",
                                (
                                    f"set -eo pipefail && {stream_ul_all} | {shlex.quote(str(trim_exe))} "
                                    f"--no-smrtbell --min-len {eff_ul_min_len} {ul_cap_arg} "
                                    f"--out-stats {shlex.quote(str(ul_stats_json))} - | "
                                    f"{comp_ul_cmd} > {shlex.quote(str(staged_ul_fq))}"
                                ),
                            ],
                            check=True,
                        )
                        ul_st = json.loads(ul_stats_json.read_text(encoding="utf-8"))
                        if int(ul_st["kept_reads"]) > 0 and staged_ul_fq.is_file() and staged_ul_fq.stat().st_size > 0:
                            stage1_ul_files = [staged_ul_fq]
                        ul_stage1_telemetry = {
                            "enabled": bool(stage1_ul_files),
                            "raw_reads": int(ul_st["raw_reads"]),
                            "raw_bp": int(ul_st["raw_bp"]),
                            "short_discarded": int(ul_st["short_discarded"]),
                            "kept_reads": int(ul_st["kept_reads"]),
                            "kept_bp": int(ul_st["kept_bp"]),
                            "min_len_bp": eff_ul_min_len,
                            "keep_frac": ul_keep_frac,
                        }
                else:
                    staged_ul_fq = work / "staged_stage1_ul.fastq.gz"
                    staged_ul_cleanup.append(staged_ul_fq)
                    stream_ul_all = build_magic_stream_shell_cmd(ul_list, threads=4)
                    ul_max_bp = (
                        int(round(float(max_ul_cov) * g_ref_ul))
                        if (budget == "auto" and g_ref_ul > 0 and float(max_ul_cov) > 0.0)
                        else 0
                    )
                    ul_max_arg = f"--max-out-bp {ul_max_bp}" if ul_max_bp > 0 else ""
                    subprocess.run(
                        [
                            "bash",
                            "-c",
                            (
                                f"set -eo pipefail && {stream_ul_all} | {shlex.quote(str(trim_exe))} "
                                f"--no-smrtbell --min-len {eff_ul_min_len} {ul_max_arg} "
                                f"--out-stats {shlex.quote(str(ul_stats_json))} - | "
                                f"{comp_ul_cmd} > {shlex.quote(str(staged_ul_fq))}"
                            ),
                        ],
                        check=True,
                    )
                    ul_st = json.loads(ul_stats_json.read_text(encoding="utf-8"))
                    if int(ul_st["kept_reads"]) > 0 and staged_ul_fq.is_file() and staged_ul_fq.stat().st_size > 0:
                        stage1_ul_files = [staged_ul_fq]
                    ul_stage1_telemetry = {
                        "enabled": bool(stage1_ul_files),
                        "raw_reads": int(ul_st["raw_reads"]),
                        "raw_bp": int(ul_st["raw_bp"]),
                        "short_discarded": int(ul_st["short_discarded"]),
                        "kept_reads": int(ul_st["kept_reads"]),
                        "kept_bp": int(ul_st["kept_bp"]),
                        "min_len_bp": eff_ul_min_len,
                        "keep_frac": round(min(1.0, int(ul_st["kept_bp"]) / float(max(1, int(ul_st["raw_bp"])))), 6),
                    }
                (work / "ul_stage1_telemetry.json").write_text(json.dumps(ul_stage1_telemetry, indent=2) + "\n", encoding="utf-8")

            total_raw_bp = 0
            total_kept_bp = 0
            total_chimeras = 0
            raw_lr_bytes = sum(
                Path(f).stat().st_size for f in [*lr_list, *stage1_ul_files]
                if not is_stream_only_input(f) and Path(f).is_file()
            )
            hifiasm_bin = shutil.which("hifiasm")
            used_hifiasm_streaming = (
                bool(hifiasm_bin)
                and probe_hifiasm_streaming(hifiasm_bin)
                and (has_stream_lr or not (allow_toy_fallback() and raw_lr_bytes < 500_000))
            )

            if used_hifiasm_streaming:
                st_f = work / "trim_0.json"
                ctg_out = run_contig_assembly(
                    lr_list,
                    work / "contigs",
                    prefix=sample_name,
                    tech=tech,
                    mode=eff_mode,
                    genome_size_bp=genome_size_bp or pre_gsize,
                    hic_r1_files=hic_r1,
                    hic_r2_files=hic_r2,
                    pat_yak=pat_yak_path,
                    mat_yak=mat_yak_path,
                    ul_files=stage1_ul_files or None,
                    ul_rate=ul_rate,
                    ul_tip=ul_tip,
                    threads=threads,
                    stream_from_trim=True,
                    trim_exe=trim_exe,
                    keep_frac=keep_frac,
                    max_out_bp=stream_max_out_bp,
                    check_smrtbell=(tech == "hifi"),
                    min_read_len=500,
                    trim_stats_out=st_f,
                    stream_ram_gb=0.0,
                )
                st_d = json.loads(st_f.read_text(encoding="utf-8"))
                total_raw_bp = int(st_d["raw_bp"])
                total_kept_bp = int(st_d["kept_bp"])
                total_chimeras = int(st_d["chimera_discarded"])
            else:
                clean_lr: list[Path] = []
                comp_out_cmd = "pigz -1 -p 4" if shutil.which("pigz") else "gzip -1"

                for idx, lrf in enumerate(lr_list):
                    clean_f = work / f"clean_{idx}.fastq.gz"
                    st_f = work / f"trim_{idx}.json"
                    stream_one = build_magic_stream_shell_cmd([lrf], threads=4)
                    cap_parts_lr: list[str] = []
                    if keep_frac < 1.0:
                        cap_parts_lr.append(f"--keep-frac {keep_frac}")
                    if stream_max_out_bp > 0:
                        cap_parts_lr.append(f"--max-out-bp {stream_max_out_bp}")
                    cap_args = " ".join(cap_parts_lr)
                    subprocess.run(
                        [
                            "bash",
                            "-c",
                            f"set -eo pipefail && {stream_one} | {shlex.quote(str(trim_exe))} {smrt_flag} --min-len 500 {cap_args} --out-stats {shlex.quote(str(st_f))} - | {comp_out_cmd} > {shlex.quote(str(clean_f))}",
                        ],
                        check=True,
                    )
                    st_d = json.loads(st_f.read_text(encoding="utf-8"))
                    total_raw_bp += int(st_d["raw_bp"])
                    total_kept_bp += int(st_d["kept_bp"])
                    total_chimeras += int(st_d["chimera_discarded"])
                    if int(st_d["kept_reads"]) > 0 and clean_f.is_file() and clean_f.stat().st_size > 0:
                        clean_lr.append(clean_f)

                if not clean_lr:
                    raise RuntimeError("Zero long reads survived Stage-1 minimum-length and SMRTbell filtering")

                ctg_out = run_contig_assembly(
                    clean_lr,
                    work / "contigs",
                    prefix=sample_name,
                    tech=tech,
                    mode=eff_mode,
                    genome_size_bp=genome_size_bp or pre_gsize,
                    hic_r1_files=hic_r1,
                    hic_r2_files=hic_r2,
                    pat_yak=pat_yak_path,
                    mat_yak=mat_yak_path,
                    ul_files=stage1_ul_files or None,
                    ul_rate=ul_rate,
                    ul_tip=ul_tip,
                    threads=threads,
                )
                for cf in clean_lr:
                    cf.unlink(missing_ok=True)

            if not has_hic:
                for st_ul_p in staged_ul_cleanup:
                    st_ul_p.unlink(missing_ok=True)
                staged_ul_cleanup.clear()
            hlog_cand = work / "contigs" / f"{sample_name}.hifiasm.log"
            if hlog_cand.is_file() and hlog_cand.stat().st_size > 0:
                shutil.copy2(hlog_cand, state_root / "hifiasm.log")

            eff_gsize = int(genome_size_bp or pre_gsize or fasta_contiguity_stats(ctg_out["hap1_fa"])["total_bp"])
            comp_stats, comp_per_ctg1, comp_ft1, comp_status = _run_compleasm_if_available(
                ctg_out["hap1_fa"], compleasm_lineage, threads, work, genome_size_bp=eff_gsize
            )
            skip_purge, purge_reason = should_skip_purge_dups(
                float(comp_stats["D"]) if comp_stats and "D" in comp_stats else None,
                compleasm_dup_count=int(comp_stats["D_count"]) if comp_stats and "D_count" in comp_stats else None,
                compleasm_total_loci=int(comp_stats["N"]) if comp_stats and "N" in comp_stats else None,
                compleasm_status=comp_status,
            )
            if not skip_purge and eff_mode in ("primary_alt", "haploid", "hic_diploid", "trio_diploid"):
                purged_fa = work / "contigs" / f"{sample_name}.hap1.purged.fa"
                purge_res = purge_redundant_haplotigs(ctg_out["hap1_fa"], purged_fa, threads=threads)
                if int(purge_res["purged_contigs"]) > 0:
                    ctg_out["hap1_fa"] = purged_fa
                    p_fa_cand = Path(str(purge_res.get("purged_fasta") or purged_fa.with_suffix(".purged_haplotigs.fa")))
                    if p_fa_cand.is_file() and p_fa_cand.stat().st_size > 0:
                        purged_haplotigs_path = p_fa_cand
                    comp_stats, comp_per_ctg1, comp_ft1, comp_status = _run_compleasm_if_available(
                        ctg_out["hap1_fa"], compleasm_lineage, threads, work, genome_size_bp=eff_gsize
                    )
                purge_reason = f"{purge_reason}->PURGED({purge_res['purged_contigs']}_ctgs,{purge_res['purged_bp']}_bp)"

            is_dip = "hap2_fa" in ctg_out
            comp_per_ctg2 = {}
            comp_ft2 = None
            if is_dip:
                _, comp_per_ctg2, comp_ft2, _ = _run_compleasm_if_available(
                    ctg_out["hap2_fa"], compleasm_lineage, threads, work, genome_size_bp=eff_gsize
                )

            # Stage 3: Wave-stopped Hi-C scaffolding (respecting GALAXY_MEMORY_MB + dual_concurrent vs sequential topology)
            plan = choose_hic_execution_plan(
                int(eff_gsize), is_diploid=is_dip, memory_max_gib=eff_memory_max_gib, threads=threads, preferred_aligner=aligner
            )

            hap_jobs = [("hap1", "hap1_fa")] + ([("hap2", "hap2_fa")] if is_dip else [])

            def _run_one_hap(hkey: str, fa_key: str) -> dict[str, Any]:
                return _scaffold_one_haplotype_waves(
                    ctg_out[fa_key],
                    hic_r1 if (has_hic and hic_r1 and hic_r2) else [],
                    hic_r2 if (has_hic and hic_r1 and hic_r2) else [],
                    work / f"scaf_{hkey}",
                    f"{sample_name}_{hkey}",
                    aligner=plan.aligner,
                    yahs_enzymes=yahs_enz,
                    junction_motifs=junc_motifs,
                    genome_size_bp=int(eff_gsize),
                    threads=plan.threads_per_index,
                    dedup_bits=plan.dedup_bits,
                    wave_pairs=wave_pairs,
                    rel_aun_tol=aun_stop_tol,
                    exhaustive=(budget == "exhaustive" or not has_hic),
                    asm_hic_bin=bins["asm_hic_core"],
                )

            hap_results = {}
            if is_dip and has_hic and plan.topology == "dual_concurrent":
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = {hkey: pool.submit(_run_one_hap, hkey, fa_key) for hkey, fa_key in hap_jobs}
                    for hkey, fut in futs.items():
                        hap_results[hkey] = fut.result()
            else:
                for hkey, fa_key in hap_jobs:
                    hap_results[hkey] = _run_one_hap(hkey, fa_key)

            write_json(fp_file, cur_fp)

        # Stage 2: 4-signal decontamination & organelle routing (using scaffold-lifted contacts, Compleasm, & Kraken2!)
        from .data_assets import resolve_data_asset

        sketch_default = resolve_data_asset(
            "assemblyloop/hallmark_microbial_organelle.syncmers.bin",
            required=False,
        )
        decon_counts: dict[str, int] = {}
        final_hap_fastas: dict[str, Path] = {}
        zoom_summaries: dict[str, dict[str, Any]] = {}
        org_collected = work / "all_organelles.fa"
        org_collected.write_text("", encoding="utf-8")
        saved_pre_dir = state_root / "pretext"
        saved_pre_dir.mkdir(parents=True, exist_ok=True)
        kraken2_status = "SKIP_NO_KRAKEN2_DB"

        stage4_inputs_by_hap: dict[str, tuple[Path, Path, Path, Path | None]] = {}
        for hkey, hres in hap_results.items():
            fa_key = "hap1_fa" if hkey == "hap1" else "hap2_fa"
            scaf_agp: Path = hres["scaffolds_agp"]

            # Persist component contigs + full pre-decon AGP in warm state for lossless curation & rescue
            state_ctg_fa = state_root / f"{hkey}_contigs.fa"
            shutil.copy2(ctg_out[fa_key], state_ctg_fa)
            shutil.copy2(scaf_agp, state_root / f"{hkey}_all.agp")

            # Lift Compleasm counts & lowQ.bed from contigs -> scaffolds
            ft_h = comp_ft1 if hkey == "hap1" else comp_ft2
            ctg_cnt_h = comp_per_ctg1 if hkey == "hap1" else comp_per_ctg2
            if ft_h and ft_h.is_file():
                scaf_compleasm = lift_compleasm_table_to_scaffolds(ft_h, scaf_agp)
            else:
                scaf_compleasm = lift_contig_counts_to_scaffolds(ctg_cnt_h, scaf_agp)

            lifted_lowq: Path | None = None
            raw_lowq = ctg_out.get(f"{hkey}_lowq_bed")
            if raw_lowq and raw_lowq.is_file():
                lifted_lowq = state_root / f"{hkey}_scaffolds.lowQ.bed"
                lift_contig_bed_to_scaffolds(raw_lowq, scaf_agp, lifted_lowq)

            krak_hits, k2_st = run_kraken2_microbial_screen(
                hres["scaffolds_fa"], threads=threads, work_dir=work / f"kraken2_{hkey}"
            )
            if hkey == "hap1":
                kraken2_status = k2_st

            nuc_fa = work / f"{hkey}_nuclear.fa"
            org_fa = work / f"{hkey}_organelle.fa"
            cob_fa = state_root / f"{hkey}_cobionts.fa"
            aud_tsv = state_root / ("decon_audit.tsv" if hkey == "hap1" else f"{hkey}_decon_audit.tsv")
            adap_tsv = state_root / f"{hkey}_adapters.tsv"
            nuc_agp = state_root / f"{hkey}.agp"

            gfa_key_h = "hap1_gfa" if hkey == "hap1" else "hap2_gfa"
            scaf_depth_map: dict[str, float] = {}
            raw_gfa_h = ctg_out.get(gfa_key_h)
            if raw_gfa_h and Path(raw_gfa_h).is_file():
                ctg_depths_h = parse_gfa_segment_depths(raw_gfa_h)
                if ctg_depths_h:
                    scaf_w_sum: dict[str, float] = {}
                    scaf_bp_sum: dict[str, int] = {}
                    for arow in parse_agp_rows(scaf_agp):
                        if arow["part_type"] == "W":
                            cid_c = str(arow["component_id"])
                            if cid_c in ctg_depths_h:
                                s_obj = str(arow["object"])
                                span_c = max(1, int(arow["component_end"]) - int(arow["component_beg"]) + 1)
                                scaf_w_sum[s_obj] = scaf_w_sum.get(s_obj, 0.0) + ctg_depths_h[cid_c] * float(span_c)
                                scaf_bp_sum[s_obj] = scaf_bp_sum.get(s_obj, 0) + span_c
                    scaf_depth_map = {
                        s_obj: scaf_w_sum[s_obj] / float(max(1, scaf_bp_sum[s_obj]))
                        for s_obj in scaf_w_sum
                    }

            decs = run_sensor_and_partition_fasta(
                hres["scaffolds_fa"],
                nuc_fa,
                org_fa,
                cob_fa,
                aud_tsv,
                sketch_bin=sketch_default if (sketch_default is not None and sketch_default.is_file()) else None,
                trans_macro_per_kb_map=hres["contacts_map"],
                compleasm_map=scaf_compleasm,
                kraken2_microbial_set=krak_hits,
                depth_map=scaf_depth_map or None,
                out_adaptor_tsv=adap_tsv,
                in_agp=scaf_agp,
                out_agp=nuc_agp,
            )
            if hkey == "hap1":
                for d in decs:
                    decon_counts[d.verdict] = decon_counts.get(d.verdict, 0) + 1
            if org_fa.is_file() and org_fa.stat().st_size > 0 and org_collected.stat().st_size == 0:
                shutil.copy2(org_fa, org_collected)
                if hkey != "hap1":
                    for d in decs:
                        if d.verdict in ("ORGANELLE_MITO", "ORGANELLE_PLASTID"):
                            decon_counts[d.verdict] = decon_counts.get(d.verdict, 0) + 1
            stage4_inputs_by_hap[hkey] = (nuc_fa, nuc_agp, state_ctg_fa, lifted_lowq)

        alt_cand_fa = ctg_out.get("alt_fa")
        for hkey, hres in hap_results.items():
            nuc_fa, nuc_agp, state_ctg_fa, lifted_lowq = stage4_inputs_by_hap[hkey]
            sibling_nuc = work / ("hap2_nuclear.fa" if hkey == "hap1" else "hap1_nuclear.fa")
            extra_refs_h = [
                p for p in (sibling_nuc if sibling_nuc in [v[0] for v in stage4_inputs_by_hap.values()] else None, alt_cand_fa, org_collected)
                if p is not None and Path(p).is_file() and Path(p).stat().st_size > 0
            ]
            # Stage 4: Opt-in Whole-Assembly Consensus Gap Closer (runs when scaffold N-gaps exist and --enable-gap-closing or --ul-reads is supplied)
            has_agp_gaps = any(r["part_type"] in ("N", "U") for r in parse_agp_rows(nuc_agp))
            eff_ul_for_zoom = [str(p) for p in stage1_ul_files if Path(p).is_file()] or [
                str(p) for p in (ul_reads or []) if not is_stream_only_input(p) and Path(p).is_file()
            ]
            zoom_inputs = (eff_ul_for_zoom if has_agp_gaps else []) or (
                [str(p) for p in lr_list] if (enable_gap_closing and has_agp_gaps) else []
            )
            if zoom_inputs:
                zoomed_fa = work / f"{hkey}_zoomed.fa"
                zoom_summaries[hkey] = close_gaps_with_long_reads(
                    nuc_fa,
                    zoom_inputs,
                    zoomed_fa,
                    agp_path=nuc_agp,
                    out_agp=nuc_agp,
                    contigs_fasta_append=state_ctg_fa,
                    lowq_bed=lifted_lowq,
                    read_preset="map-ont" if (ul_reads or tech == "ont") else "map-hifi",
                    threads=threads,
                    store=store if hkey == "hap1" else None,
                    assembly_label=hkey,
                    extra_ref_fastas=extra_refs_h or None,
                )
                final_hap_fastas[hkey] = zoomed_fa
            else:
                extract_residual_targets(
                    nuc_fa,
                    agp_path=nuc_agp,
                    lowq_bed=lifted_lowq,
                    store=store if hkey == "hap1" else None,
                    assembly_label=hkey,
                )
                zoom_summaries[hkey] = {"n_gaps_total": 0, "n_baited_reads": 0, "n_gaps_closed": 0, "filled_bp": 0}
                final_hap_fastas[hkey] = nuc_fa

            shutil.copy2(final_hap_fastas[hkey], state_root / f"{hkey}_nuclear.fa")
            if hres["pretext_file"] is not None and Path(hres["pretext_file"]).is_file():
                shutil.copy2(hres["pretext_file"], pre_dir / f"{hkey}.pretext")
                shutil.copy2(hres["pretext_file"], saved_pre_dir / f"{hkey}.pretext")

        for st_ul_p in staged_ul_cleanup:
            st_ul_p.unlink(missing_ok=True)
        staged_ul_cleanup.clear()

        # Populate primary, diploid/alternate/purged haplotype deliverables, organelle, and cobiont FASTAs
        shutil.copy2(final_hap_fastas["hap1"], out_primary)
        if is_dip and "hap2" in final_hap_fastas:
            shutil.copy2(final_hap_fastas["hap1"], hap_dir / "hap1.fasta")
            shutil.copy2(final_hap_fastas["hap2"], hap_dir / "hap2.fasta")
        else:
            shutil.copy2(final_hap_fastas["hap1"], hap_dir / "primary.fasta")

        alt_in_state: str | None = None
        if "alt_fa" in ctg_out and ctg_out["alt_fa"].is_file() and ctg_out["alt_fa"].stat().st_size > 0:
            shutil.copy2(ctg_out["alt_fa"], hap_dir / "alternate.fasta")
            shutil.copy2(ctg_out["alt_fa"], state_root / "alternate.fa")
            alt_in_state = "alternate.fa"

        purged_in_state: str | None = None
        if purged_haplotigs_path is not None and purged_haplotigs_path.is_file() and purged_haplotigs_path.stat().st_size > 0:
            shutil.copy2(purged_haplotigs_path, hap_dir / "purged_haplotigs.fasta")
            shutil.copy2(purged_haplotigs_path, state_root / "purged_haplotigs.fa")
            purged_in_state = "purged_haplotigs.fa"

        shutil.copy2(org_collected, out_organelle)
        shutil.copy2(org_collected, state_root / "organelle.fa")
        n_organelles = int(decon_counts.get("ORGANELLE_MITO", 0)) + int(decon_counts.get("ORGANELLE_PLASTID", 0))
        organelle_status = f"FOUND({n_organelles})" if n_organelles > 0 else "WARN_NO_ORGANELLE_FOUND"
        organelle_warning = (
            ""
            if n_organelles > 0
            else "Zero mitochondrial or plastid contigs were detected in the assembly (organelle.fa is empty)"
        )

        if out_cobionts:
            out_cob_p = Path(out_cobionts)
            out_cob_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_cob_p, "w", encoding="utf-8") as fcob:
                for csrc in (state_root / "hap1_cobionts.fa", state_root / "hap2_cobionts.fa"):
                    if csrc.is_file():
                        fcob.write(csrc.read_text(encoding="utf-8"))

        prim_stats = fasta_contiguity_stats(out_primary, int(eff_gsize))
        hap2_stats = fasta_contiguity_stats(final_hap_fastas["hap2"], int(eff_gsize)) if "hap2" in final_hap_fastas else None
        kmer_qc_res = compute_kmer_qv_and_completeness(
            out_primary,
            lr_list,
            hap2_fasta=final_hap_fastas.get("hap2"),
            threads=threads,
        )
        calign_res, calign_svg = _maybe_run_ref_alignability(
            asm_fasta=out_primary,
            state_root=state_root,
            work_dir=work,
            sample_name=sample_name,
            threads=threads,
            ref_fasta=ref_fasta,
            ref_ncbi_accession=ref_ncbi_accession,
            ref_dbkey=ref_dbkey,
            ref_name=ref_name,
            ref_aligner=ref_aligner,
            out_chrom_align=out_chrom_align,
        )

        meta = {
            "engine": "assemblyloop",
            "version": _FOCALOOP_VERSION,
            "sample_name": sample_name,
            "tech": tech,
            "effective_mode": eff_mode,
            "is_diploid": bool(is_dip and "hap2" in final_hap_fastas),
            "hic_preset": det_preset,
            "memory_max_gib": eff_memory_max_gib,
            "hic_plan": {
                "aligner": plan.aligner,
                "topology": plan.topology,
                "est_peak_ram_gib": plan.est_peak_ram_gib,
                "memory_max_gib": plan.memory_max_gib,
                "threads_per_index": plan.threads_per_index,
            },
            "genome_size_bp": int(eff_gsize),
            "raw_long_bp": total_raw_bp,
            "kept_long_bp": total_kept_bp,
            "smrtbell_chimeras_discarded": total_chimeras,
            "keep_frac": keep_frac,
            "hifiasm_streaming": bool(used_hifiasm_streaming),
            "ul_stage1": ul_stage1_telemetry,
            "enable_gap_closing": bool(enable_gap_closing or bool(ul_reads)),
            "purge_skipped": skip_purge,
            "purge_gate": purge_reason,
            "compleasm_status": comp_status,
            "kraken2_status": kraken2_status,
            "organelle_status": organelle_status,
            "organelle_warning": organelle_warning,
            "stop_reason": hap_results["hap1"]["stop_reason"],
            "primary_agp": "hap1.agp",
            "primary_fasta_in_state": "hap1_nuclear.fa",
            "hap2_agp": "hap2.agp" if is_dip else None,
            "hap2_fasta_in_state": "hap2_nuclear.fa" if is_dip else None,
            "organelle_fasta_in_state": "organelle.fa",
            "alternate_fasta_in_state": alt_in_state,
            "purged_haplotigs_in_state": purged_in_state,
            "decon_audit": "decon_audit.tsv",
            "decon_counts": decon_counts,
            "primary_stats": prim_stats,
            "hap2_stats": hap2_stats,
            "hap1_waves": hap_results["hap1"]["waves"],
            "hap2_waves": hap_results["hap2"]["waves"] if "hap2" in hap_results else None,
            "compleasm": comp_stats,
            "kmer_qc": kmer_qc_res,
            "tool_versions": tool_versions,
            "zoom_summary": zoom_summaries["hap1"],
            "hap2_zoom_summary": zoom_summaries.get("hap2"),
            "chrom_alignability": calign_res,
            "wall_seconds": round(time.time() - t_start, 2),
        }
        write_json(state_root / STATE_META, meta)
        _write_summary_tsv(out_summary, meta)
        render_assemblyloop_report(out_report, meta, synteny_svg=calign_svg)
        if state_archive:
            pack_state(state_root, state_archive)
        return meta
    finally:
        if work_tmp is not None:
            work_tmp.cleanup()


def _write_summary_tsv(out_tsv: str | Path, meta: dict[str, Any]) -> Path:
    p = Path(out_tsv)
    p.parent.mkdir(parents=True, exist_ok=True)
    prim = meta["primary_stats"]
    decon = meta.get("decon_counts") or {}
    org_count = int(decon.get("ORGANELLE_MITO", 0)) + int(decon.get("ORGANELLE_PLASTID", 0))
    org_status = meta.get("organelle_status") or (f"FOUND({org_count})" if org_count > 0 else "WARN_NO_ORGANELLE_FOUND")
    rows: list[tuple[str, Any]] = [
        ("sample_name", meta.get("sample_name", "assembly")),
        ("effective_mode", meta["effective_mode"]),
        ("tech", meta["tech"]),
        ("hic_preset", meta["hic_preset"]),
        ("memory_max_gib", meta.get("memory_max_gib", 220.0)),
        ("stop_reason", meta["stop_reason"]),
        ("purge_gate", meta["purge_gate"]),
        ("compleasm_status", meta.get("compleasm_status", "SKIP_NO_COMPLEASM_DB")),
        ("organelle_status", org_status),
        ("primary_scaffolds", prim["n_seqs"]),
        ("primary_total_bp", prim["total_bp"]),
        ("primary_n50_bp", prim["n50"]),
        ("primary_ng50_bp", prim["ng50"]),
        ("primary_aun_bp", prim["aun"]),
        ("primary_l50", prim["l50"]),
        ("primary_max_bp", prim["max_bp"]),
        ("primary_gaps", prim["n_gaps"]),
        ("smrtbell_chimeras_discarded", meta.get("smrtbell_chimeras_discarded", 0)),
        ("ul_stage1_enabled", bool((meta.get("ul_stage1") or {}).get("enabled", False))),
        ("ul_stage1_kept_reads", int((meta.get("ul_stage1") or {}).get("kept_reads", 0))),
        ("ul_stage1_kept_bp", int((meta.get("ul_stage1") or {}).get("kept_bp", 0))),
        ("ul_stage1_short_discarded", int((meta.get("ul_stage1") or {}).get("short_discarded", 0))),
        ("decon_host_rescued", decon.get("HOST_RESCUED", 0)),
        ("decon_confirmed_cobionts", decon.get("CONFIRMED_COBIONT", 0)),
        ("decon_organelles", org_count),
        ("gaps_total", int((meta.get("zoom_summary") or {}).get("n_gaps_total", 0))),
        ("gaps_closed", int((meta.get("zoom_summary") or {}).get("n_gaps_closed", 0))),
        ("gaps_filled_bp", int((meta.get("zoom_summary") or {}).get("filled_bp", 0))),
        ("wall_seconds", meta["wall_seconds"]),
    ]
    comp = meta.get("compleasm")
    if comp:
        rows.extend([
            ("compleasm_lineage", comp.get("lineage", "auto")),
            ("compleasm_complete_pct", comp.get("C", 0.0)),
            ("compleasm_single_pct", comp.get("S", 0.0)),
            ("compleasm_duplicated_pct", comp.get("D", 0.0)),
            ("compleasm_fragmented_pct", comp.get("F", 0.0)),
            ("compleasm_missing_pct", comp.get("M", 0.0)),
            ("compleasm_total_loci", comp.get("N", 0)),
        ])
    kmer_qc = meta.get("kmer_qc")
    if kmer_qc:
        rows.extend([
            ("kmer_qv_method", kmer_qc.get("method", "kmer")),
            ("kmer_qv", kmer_qc.get("kmer_qv", 0.0)),
        ])
        if kmer_qc.get("kmer_completeness_pct") is not None:
            rows.append(("kmer_completeness_pct", kmer_qc["kmer_completeness_pct"]))
        if kmer_qc.get("kmer_dual_completeness_pct") is not None:
            rows.append(("kmer_dual_completeness_pct", kmer_qc["kmer_dual_completeness_pct"]))
    if meta.get("hap2_stats"):
        h2 = meta["hap2_stats"]
        rows.extend([
            ("hap2_scaffolds", h2["n_seqs"]),
            ("hap2_total_bp", h2["total_bp"]),
            ("hap2_n50_bp", h2["n50"]),
            ("hap2_aun_bp", h2["aun"]),
        ])
    calign = meta.get("chrom_alignability")
    if calign:
        tiers = calign.get("tier_counts") or {}
        rows.extend([
            ("ref_aligner_used", calign["aligner_used"]),
            ("ref_minimap2_preset", calign.get("minimap2_preset", "none")),
            ("ref_aligned_bp", calign["ref_aligned_bp"]),
            ("ref_aligned_pct", calign["ref_aligned_pct"]),
            ("asm_aligned_pct", calign["asm_aligned_pct"]),
            ("primary_nga50_bp", calign["nga50_bp"]),
            ("primary_nga90_bp", calign["nga90_bp"]),
            ("primary_lga50", calign["lga50"]),
            ("gap_compressed_identity_pct", calign["gap_compressed_identity_pct"]),
            ("blast_identity_pct", calign["blast_identity_pct"]),
            ("ref_alignment_identity_qv", calign.get("ref_alignment_identity_qv", calign["empirical_alignment_qv"])),
            ("empirical_alignment_qv", calign["empirical_alignment_qv"]),
            ("scaffold_chr_purity_pct", calign["scaffold_chr_purity_pct"]),
            ("interchrom_chimera_or_fusion_count", calign.get("interchrom_chimera_or_fusion_count", calign["interchrom_chimera_count"])),
            ("interchrom_chimera_count", calign["interchrom_chimera_count"]),
            ("chroms_1to1_complete", tiers.get("1to1_complete", 0)),
            ("chroms_chromosome_scale", tiers.get("chromosome_scale", 0)),
        ])
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["metric", "value"])
        for k, v in rows:
            w.writerow([k, v])
    return p

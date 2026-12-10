"""Stage-1 Contig Graph Assembly (`hifiasm 0.25+`), GFA Guard, and Executable Haplotig Purge Gate."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import tempfile
from typing import Any, Iterator, Sequence

from ..hooks import build_kmer_bait, encode_canonical_kmers
from ..streamer import read_fasta
from .native import ensure_asm_native_bins
from .scout import build_magic_stream_shell_cmd, is_stream_only_input

_HIFIASM_STREAM_PROBE_CACHE: dict[tuple[str, int, int], bool] = {}


def allow_toy_fallback() -> bool:
    """Return True ONLY when `FOCALOOP_ALLOW_TOY_FALLBACK=1` is explicitly set for lightweight CI/unit tests."""
    return os.environ.get("FOCALOOP_ALLOW_TOY_FALLBACK", "").strip() == "1"


def probe_hifiasm_streaming(hifiasm_bin: str | Path | None = None) -> bool:
    """Return True when `hifiasm` supports single-pass stdin/FIFO streaming (`--stream-ram-gb` and `--no-write-bin`)."""
    exe = str(hifiasm_bin) if hifiasm_bin else (shutil.which("hifiasm") or "")
    if not exe:
        return False
    try:
        rp = Path(exe).resolve()
        st = rp.stat()
        cache_key = (str(rp), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return False
    cached = _HIFIASM_STREAM_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        res = subprocess.run([str(rp), "-h"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        _HIFIASM_STREAM_PROBE_CACHE[cache_key] = False
        return False
    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    ok = ("--stream-ram-gb" in combined) and ("--no-write-bin" in combined)
    _HIFIASM_STREAM_PROBE_CACHE[cache_key] = ok
    return ok


def _terminate_proc_group(proc: subprocess.Popen[Any] | None) -> None:
    """Reap or terminate a helper pipeline process group without hanging on unopened FIFOs."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=3)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def iter_fastx_records(path: str | Path) -> Iterator[tuple[str, str]]:
    """Linear-time `O(N)` FASTA/FASTQ(`.gz`/`.dat`) generator sniffing `1f8b` magic bytes without `tell`/`seek`."""
    p = Path(path)
    with open(p, "rb") as fh:
        is_gz = fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    with opener(p, "rt", encoding="ascii", errors="replace") as f:
        pending_hdr: str | None = None
        while True:
            hdr = pending_hdr if pending_hdr is not None else f.readline()
            pending_hdr = None
            if not hdr:
                break
            if hdr in ("\n", "\r\n"):
                continue
            if hdr.startswith("@"):
                rid = hdr[1:].strip().split()[0] if hdr[1:].strip() else "read"
                seq = f.readline()
                plus = f.readline()
                qual = f.readline()
                if not seq or not plus or not qual or not plus.startswith("+"):
                    raise RuntimeError(f"Truncated or malformed FASTQ record near {rid!r} in {p}")
                s = seq.rstrip("\r\n")
                q = qual.rstrip("\r\n")
                if len(s) != len(q):
                    raise RuntimeError(f"FASTQ sequence/quality length mismatch for {rid!r} in {p}")
                if s:
                    yield rid, s
            elif hdr.startswith(">"):
                rid = hdr[1:].strip().split()[0] if hdr[1:].strip() else "seq"
                parts: list[str] = []
                while True:
                    nxt = f.readline()
                    if not nxt:
                        break
                    if nxt.startswith((">", "@")):
                        pending_hdr = nxt
                        break
                    piece = nxt.strip()
                    if piece:
                        parts.append(piece)
                s = "".join(parts)
                if s:
                    yield rid, s
            else:
                raise RuntimeError(f"Unexpected record start {hdr[:16]!r} in {p}")


def parse_gfa_segment_depths(in_gfa: str | Path) -> dict[str, float]:
    """Extract per-segment coverage/read-depth tags (`dp:f:`, `rd:i:`, or `kc:i:/len`) from a `hifiasm` GFA."""
    p = Path(in_gfa)
    if not p.is_file():
        return {}
    depths: dict[str, float] = {}
    with open(p, "r", encoding="ascii", errors="replace") as fh:
        for ln in fh:
            if not ln.startswith("S\t"):
                continue
            parts = ln.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            sid = parts[1]
            slen = max(1, len(parts[2]) if parts[2] != "*" else 1)
            dp_val: float | None = None
            rd_val: float | None = None
            kc_val: float | None = None
            for tag in parts[3:]:
                if tag.startswith(("dp:f:", "dp:i:")):
                    try:
                        dp_val = float(tag[5:])
                    except ValueError:
                        pass
                elif tag.startswith("rd:i:"):
                    try:
                        rd_val = float(tag[5:])
                    except ValueError:
                        pass
                elif tag.startswith("kc:i:"):
                    try:
                        kc_val = float(tag[5:]) / float(max(1, slen))
                    except ValueError:
                        pass
            chosen = dp_val if dp_val is not None else (kc_val if kc_val is not None else rd_val)
            if chosen is not None and chosen > 0.0:
                depths[sid] = chosen
    return depths


def gfa_to_fasta(in_gfa: str | Path, out_fasta: str | Path) -> dict[str, int]:
    """Convert `hifiasm` GFA `S`-segments directly to FASTA (avoiding `gfastats -o` 0-seq bug on `P`-less GFAs)."""
    in_p = Path(in_gfa)
    out_p = Path(out_fasta)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".partial")

    n_seqs = 0
    total_bp = 0
    max_bp = 0
    lens: list[int] = []

    with open(in_p, "r", encoding="ascii", errors="replace") as fi, open(tmp_p, "w", encoding="ascii") as fo:
        for ln in fi:
            if not ln.startswith("S\t"):
                continue
            parts = ln.rstrip("\r\n").split("\t")
            if len(parts) >= 3 and parts[2] != "*" and len(parts[2]) > 0:
                seq = parts[2]
                fo.write(f">{parts[1]}\n{seq}\n")
                slen = len(seq)
                n_seqs += 1
                total_bp += slen
                if slen > max_bp:
                    max_bp = slen
                lens.append(slen)

    if n_seqs == 0 or total_bp == 0:
        tmp_p.unlink(missing_ok=True)
        raise RuntimeError(f"GFA {in_p} yielded 0 non-empty S-segment sequences")

    tmp_p.replace(out_p)
    lens.sort(reverse=True)
    acc = 0
    n50 = 0
    for length in lens:
        acc += length
        if acc >= total_bp / 2.0:
            n50 = length
            break
    return {"n_contigs": n_seqs, "total_bp": total_bp, "contig_n50": n50, "max_contig_bp": max_bp}


def fasta_contiguity_stats(fasta_path: str | Path, genome_size_bp: int = 0) -> dict[str, int | float]:
    """Compute contiguity statistics (`n_seqs`, `total_bp`, `n50`, `ng50`, `aun`, `l50`, `max_bp`, `n_gaps`, `gap_bp`)."""
    lens: list[int] = []
    n_gaps = 0
    gap_bp = 0
    cur_len = 0
    in_n = False

    def _flush() -> None:
        nonlocal cur_len, in_n
        if cur_len > 0:
            lens.append(cur_len)
        cur_len = 0
        in_n = False

    p = Path(fasta_path)
    if not p.is_file() or p.stat().st_size == 0:
        return {
            "n_seqs": 0, "total_bp": 0, "n50": 0, "ng50": 0,
            "aun": 0.0, "l50": 0, "max_bp": 0, "n_gaps": 0, "gap_bp": 0,
        }

    with open(p, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if gz else open
    with opener(p, "rt", encoding="ascii", errors="replace") as f:
        for ln in f:
            if ln.startswith(">"):
                _flush()
            else:
                s = ln.strip()
                cur_len += len(s)
                for ch in s:
                    if ch in ("N", "n"):
                        gap_bp += 1
                        if not in_n:
                            n_gaps += 1
                            in_n = True
                    else:
                        in_n = False
        _flush()

    if not lens:
        return {
            "n_seqs": 0, "total_bp": 0, "n50": 0, "ng50": 0,
            "aun": 0.0, "l50": 0, "max_bp": 0, "n_gaps": 0, "gap_bp": 0,
        }
    lens.sort(reverse=True)
    tot = sum(lens)
    acc = 0
    n50 = 0
    l50 = 0
    for idx, length in enumerate(lens, 1):
        acc += length
        if acc >= tot / 2.0 and n50 == 0:
            n50 = length
            l50 = idx
    denom_g = genome_size_bp if genome_size_bp > 0 else tot
    acc_g = 0
    ng50 = 0
    for length in lens:
        acc_g += length
        if acc_g >= denom_g / 2.0:
            ng50 = length
            break
    aun = sum(length * length for length in lens) / float(tot)
    return {
        "n_seqs": len(lens),
        "total_bp": tot,
        "n50": n50,
        "ng50": ng50,
        "aun": round(aun, 2),
        "l50": l50,
        "max_bp": lens[0],
        "n_gaps": n_gaps,
        "gap_bp": gap_bp,
    }


def should_skip_purge_dups(
    compleasm_dup_pct: float | None,
    *,
    compleasm_dup_count: int | None = None,
    compleasm_total_loci: int | None = None,
    compleasm_status: str | None = None,
    max_dup_pct: float = 1.50,
    min_dup_loci: int = 3,
) -> tuple[bool, str]:
    """Bypass external haplotig purging unless single-copy duplication is ``>= max_dup_pct`` AND ``>= min_dup_loci``."""
    if compleasm_dup_pct is None:
        if compleasm_status and compleasm_status.startswith("COMPLEASM_FAILED"):
            return True, f"SKIP_PURGE_DUPS_{compleasm_status}"
        if compleasm_status == "SKIP_COMPLEASM_DISABLED":
            return True, "SKIP_PURGE_DUPS_COMPLEASM_DISABLED"
        if compleasm_status == "SKIP_NO_COMPLEASM_BIN":
            return True, "SKIP_PURGE_DUPS_NO_COMPLEASM_BIN"
        return True, "SKIP_PURGE_DUPS_NO_COMPLEASM_DB"

    dup_n: int | None = None
    if compleasm_dup_count is not None:
        dup_n = int(compleasm_dup_count)
    elif compleasm_total_loci is not None and int(compleasm_total_loci) > 0:
        dup_n = int(round((float(compleasm_dup_pct) / 100.0) * int(compleasm_total_loci)))

    if float(compleasm_dup_pct) < float(max_dup_pct):
        return True, f"SKIP_PURGE_DUPS(D={compleasm_dup_pct:.2f}%<{max_dup_pct:.2f}%)"
    if dup_n is not None and dup_n < int(min_dup_loci):
        return True, f"SKIP_PURGE_DUPS(D={compleasm_dup_pct:.2f}%,dup_loci={dup_n}<{min_dup_loci})"
    suffix = f",dup_loci={dup_n})" if dup_n is not None else ")"
    return False, f"TRIGGER_PURGE_DUPS(D={compleasm_dup_pct:.2f}%>={max_dup_pct:.2f}%{suffix}"


def purge_redundant_haplotigs(
    in_fasta: str | Path,
    out_fasta: str | Path,
    *,
    max_haplotig_bp: int = 2_000_000,
    min_cov_frac: float = 0.80,
    min_identity: float = 0.94,
    threads: int = 8,
) -> dict[str, int]:
    """Purge redundant uncollapsed haplotig contigs shadowed (`>=80%` span, `>=94%` id) by larger primary contigs."""
    import numpy as np

    recs = [(cid, seq) for cid, seq, _ in read_fasta(in_fasta)]
    out_p = Path(out_fasta)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if len(recs) <= 1:
        shutil.copy2(in_fasta, out_p)
        return {"kept_contigs": len(recs), "purged_contigs": 0, "purged_bp": 0}

    recs_sorted = sorted(recs, key=lambda x: (len(x[1]), x[0]), reverse=True)
    rank_of = {cid: idx for idx, (cid, _) in enumerate(recs_sorted)}
    len_of = {cid: len(seq) for cid, seq in recs_sorted}
    purged: set[str] = set()

    minimap2 = shutil.which("minimap2")
    if minimap2:
        with tempfile.TemporaryDirectory(prefix="focaloop_purge_") as td:
            paf_p = Path(td) / "self.paf"
            with open(paf_p, "w") as fpaf:
                subprocess.run(
                    [minimap2, "-x", "asm5", "-c", "-D", "--dual=yes", "-t", str(max(1, threads)), str(in_fasta), str(in_fasta)],
                    stdout=fpaf,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
            intervals_by_q: dict[str, list[tuple[int, int]]] = {}
            for ln in paf_p.read_text(encoding="ascii", errors="replace").splitlines():
                p = ln.split("\t")
                if len(p) < 12:
                    continue
                qname, qlen, qbeg, qend, tname, tlen, matches, blen = (
                    p[0], int(p[1]), int(p[2]), int(p[3]), p[5], int(p[6]), int(p[9]), int(p[10]),
                )
                if qname == tname or qlen > max_haplotig_bp:
                    continue
                if rank_of.get(tname, 10**9) >= rank_of.get(qname, -1):
                    continue
                if tname in purged:
                    continue
                if blen >= 200 and (matches / float(max(blen, 1))) >= min_identity:
                    intervals_by_q.setdefault(qname, []).append((qbeg, qend))

            for qname, ivs in intervals_by_q.items():
                ivs.sort()
                covered = 0
                cur_b, cur_e = ivs[0]
                for b, e in ivs[1:]:
                    if b <= cur_e:
                        cur_e = max(cur_e, e)
                    else:
                        covered += cur_e - cur_b
                        cur_b, cur_e = b, e
                covered += cur_e - cur_b
                if covered / float(max(len_of[qname], 1)) >= min_cov_frac:
                    purged.add(qname)
    elif allow_toy_fallback():
        kept_seqs: list[str] = []
        for cid, seq in recs_sorted:
            if len(seq) <= max_haplotig_bp and kept_seqs and len(seq) >= 31:
                bait = build_kmer_bait(kept_seqs, k=31)
                codes, ok = encode_canonical_kmers([seq], k=31)
                valid = codes[ok]
                if valid.size > 0 and (int(np.count_nonzero(np.isin(valid, bait))) / float(valid.size)) >= min_cov_frac:
                    purged.add(cid)
                    continue
            kept_seqs.append(seq)
    else:
        raise RuntimeError("minimap2 executable not found on PATH (required to execute TRIGGER_PURGE_DUPS)")

    purged_fa = out_p.with_suffix(".purged_haplotigs.fa")
    purged_bp = 0
    kept_n = 0
    with open(out_p, "w", encoding="ascii") as fk, open(purged_fa, "w", encoding="ascii") as fp:
        for cid, seq in recs:
            if cid in purged:
                fp.write(f">{cid}\n{seq}\n")
                purged_bp += len(seq)
            else:
                fk.write(f">{cid}\n{seq}\n")
                kept_n += 1
    return {
        "kept_contigs": kept_n,
        "purged_contigs": len(purged),
        "purged_bp": purged_bp,
        "purged_fasta": str(purged_fa),
    }


def _fallback_unitig_assembler(
    long_read_files: Sequence[str | Path],
    out_dir: Path,
    prefix: str,
    is_diploid: bool,
    k: int = 31,
    ul_files: Sequence[str | Path] | None = None,
) -> dict[str, Path]:
    """Compact exact-overlap unitig assembler gated strictly behind `FOCALOOP_ALLOW_TOY_FALLBACK=1`."""
    seqs: list[str] = []
    for rf in [*long_read_files, *(ul_files or [])]:
        for _, raw_s in iter_fastx_records(rf):
            s = raw_s.upper()
            if len(s) >= k:
                seqs.append(s)

    uniq = sorted(set(seqs), key=len, reverse=True)
    kept: list[str] = []
    for s in uniq:
        if not any(s in big for big in kept):
            kept.append(s)

    changed = True
    min_ov = min(60, max(25, k))
    while changed and len(kept) > 1:
        changed = False
        for i in range(len(kept)):
            for j in range(len(kept)):
                if i == j:
                    continue
                a, b = kept[i], kept[j]
                max_k = min(len(a), len(b)) - 1
                best_ov = 0
                for ov in range(max_k, min_ov - 1, -1):
                    if a.endswith(b[:ov]):
                        best_ov = ov
                        break
                if best_ov >= min_ov:
                    merged = a + b[best_ov:]
                    kept[i] = merged
                    kept.pop(j)
                    changed = True
                    break
            if changed:
                break

    hap1_gfa = out_dir / f"{prefix}.bp.p_ctg.gfa"
    hap1_fa = out_dir / f"{prefix}.hap1.p_ctg.fa"
    with open(hap1_gfa, "w") as fg:
        for idx, cseq in enumerate(kept, 1):
            fg.write(f"S\tptg{idx:06d}l\t{cseq}\tLN:i:{len(cseq)}\n")
    gfa_to_fasta(hap1_gfa, hap1_fa)
    result = {"hap1_fa": hap1_fa, "hap1_gfa": hap1_gfa}
    if is_diploid:
        hap2_gfa = out_dir / f"{prefix}.bp.hap2.p_ctg.gfa"
        hap2_fa = out_dir / f"{prefix}.hap2.p_ctg.fa"
        shutil.copy2(hap1_gfa, hap2_gfa)
        shutil.copy2(hap1_fa, hap2_fa)
        result["hap2_fa"] = hap2_fa
        result["hap2_gfa"] = hap2_gfa
    return result


def run_contig_assembly(
    long_read_files: Sequence[str | Path],
    out_dir: str | Path,
    *,
    prefix: str = "asmloop",
    tech: str = "hifi",          # "hifi" | "ont"
    mode: str = "hic_diploid",   # "haploid" | "primary_alt" | "hic_diploid" | "trio_diploid"
    genome_size_bp: int = 0,
    hic_r1_files: Sequence[str | Path] | None = None,
    hic_r2_files: Sequence[str | Path] | None = None,
    pat_yak: str | Path | None = None,
    mat_yak: str | Path | None = None,
    ul_files: Sequence[str | Path] | None = None,
    ul_rate: float = 0.2,
    ul_tip: int = 6,
    threads: int = 16,
    stream_from_trim: bool = False,
    trim_exe: str | Path | None = None,
    keep_frac: float = 1.0,
    max_out_bp: int = 0,
    check_smrtbell: bool | None = None,
    min_read_len: int = 500,
    trim_stats_out: str | Path | None = None,
    stream_ram_gb: float = 0.0,
) -> dict[str, Path]:
    """Execute `hifiasm 0.25+` via single-pass stdin/FIFO streaming when supported or standard file fallback."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    is_diploid = mode in ("hic_diploid", "trio_diploid")
    hifiasm = shutil.which("hifiasm")
    has_stream_input = any(is_stream_only_input(f) for f in long_read_files)
    has_stream_ul = any(is_stream_only_input(f) for f in (ul_files or []))
    total_input_bytes = sum(
        Path(f).stat().st_size for f in [*long_read_files, *(ul_files or [])]
        if not is_stream_only_input(f) and Path(f).is_file()
    )

    if not hifiasm:
        if allow_toy_fallback() and not has_stream_input and not has_stream_ul:
            return _fallback_unitig_assembler(long_read_files, out_p, prefix, is_diploid=is_diploid, ul_files=ul_files)
        raise RuntimeError(
            "hifiasm executable not found on PATH (install hifiasm>=0.25 or set FOCALOOP_ALLOW_TOY_FALLBACK=1 in unit tests)"
        )
    if allow_toy_fallback() and not has_stream_input and not has_stream_ul and total_input_bytes < 500_000:
        return _fallback_unitig_assembler(long_read_files, out_p, prefix, is_diploid=is_diploid, ul_files=ul_files)

    bloom_bits = 38 if genome_size_bp > 2_200_000_000 else (0 if 0 < genome_size_bp < 100_000_000 else 37)
    cmd = [hifiasm, "-t", str(threads), "-f", str(bloom_bits), "-o", str(out_p / prefix)]
    if genome_size_bp > 0:
        cmd.extend(["--hg-size", f"{max(1, genome_size_bp // 1000)}k"])
    if tech == "ont":
        cmd.append("--ont")

    if mode == "haploid":
        cmd.append("-l0")
    elif mode == "primary_alt":
        cmd.append("--primary")
    elif mode == "hic_diploid":
        if not (hic_r1_files and hic_r2_files):
            raise ValueError("hic_diploid mode requires both hic_r1_files and hic_r2_files")
        cmd.extend(["--l-msjoin", "500000"])
    elif mode == "trio_diploid":
        if not (pat_yak and mat_yak):
            raise ValueError("trio_diploid mode requires both pat_yak and mat_yak databases")
        cmd.extend(["-1", str(pat_yak), "-2", str(mat_yak)])

    # hifiasm reads --ul in two passes (scall_ul_pipeline + rescall_ul_pipeline), so any stream-only UL input must be staged once
    ul_staged_temps: list[Path] = []
    eff_ul_paths: list[str] = []
    if ul_files and tech == "hifi":
        comp_ul_cmd = "pigz -1 -p 4" if shutil.which("pigz") else "gzip -1"
        for idx_u, uf in enumerate(ul_files):
            if is_stream_only_input(uf):
                st_u = out_p / f"{prefix}.staged_ul_{idx_u}.fastq.gz"
                ul_staged_temps.append(st_u)
                subprocess.run(
                    ["bash", "-c", f"set -eo pipefail && {build_magic_stream_shell_cmd([uf], threads=4)} | {comp_ul_cmd} > {shlex.quote(str(st_u))}"],
                    check=True,
                )
                if st_u.is_file() and st_u.stat().st_size > 0:
                    eff_ul_paths.append(str(st_u))
            elif Path(uf).is_file() and Path(uf).stat().st_size > 0:
                eff_ul_paths.append(str(uf))
        if eff_ul_paths:
            cmd.extend([
                "--ul", ",".join(eff_ul_paths),
                "--ul-rate", f"{float(ul_rate):g}",
                "--ul-tip", str(int(ul_tip)),
            ])

    use_streaming = probe_hifiasm_streaming(hifiasm)
    hifiasm_log_p = out_p / f"{prefix}.hifiasm.log"

    try:
        if use_streaming:
            fifo_dir: Path | None = None
            lr_proc: subprocess.Popen[bytes] | None = None
            hic_p1: subprocess.Popen[bytes] | None = None
            hic_p2: subprocess.Popen[bytes] | None = None
            err_files: list[Any] = []
            lr_err_f: Any = None
            p1_err_f: Any = None
            p2_err_f: Any = None
            try:
                if mode == "hic_diploid":
                    assert hic_r1_files is not None and hic_r2_files is not None
                    fifo_dir = Path(tempfile.mkdtemp(prefix="hic_fifo_", dir=str(out_p)))
                    fifo_r1 = fifo_dir / "hic_r1.fifo"
                    fifo_r2 = fifo_dir / "hic_r2.fifo"
                    os.mkfifo(fifo_r1)
                    os.mkfifo(fifo_r2)
                    cmd.extend(["--h1", str(fifo_r1), "--h2", str(fifo_r2)])
                    r1_cmd = f"set -eo pipefail && {build_magic_stream_shell_cmd(hic_r1_files, threads=4)} > {shlex.quote(str(fifo_r1))}"
                    r2_cmd = f"set -eo pipefail && {build_magic_stream_shell_cmd(hic_r2_files, threads=4)} > {shlex.quote(str(fifo_r2))}"
                    p1_err_f = tempfile.TemporaryFile(dir=str(out_p))
                    p2_err_f = tempfile.TemporaryFile(dir=str(out_p))
                    err_files.extend([p1_err_f, p2_err_f])
                    hic_p1 = subprocess.Popen(
                        ["bash", "-c", r1_cmd], stdout=subprocess.DEVNULL, stderr=p1_err_f, start_new_session=True
                    )
                    hic_p2 = subprocess.Popen(
                        ["bash", "-c", r2_cmd], stdout=subprocess.DEVNULL, stderr=p2_err_f, start_new_session=True
                    )

                ram_arg = "0" if float(stream_ram_gb) <= 0.0 else f"{float(stream_ram_gb):g}"
                cmd.extend(["--no-write-bin", "--stream-ram-gb", ram_arg, "-"])

                raw_lr_cmd = build_magic_stream_shell_cmd(long_read_files, threads=4)
                stats_p: Path | None = Path(trim_stats_out) if trim_stats_out else None
                if stream_from_trim:
                    eff_trim = Path(trim_exe) if trim_exe else ensure_asm_native_bins()["asm_trim_core"]
                    do_smrt = (tech == "hifi") if check_smrtbell is None else bool(check_smrtbell)
                    smrt_flag = "" if do_smrt else "--no-smrtbell"
                    cap_parts: list[str] = []
                    if keep_frac < 1.0:
                        cap_parts.append(f"--keep-frac {keep_frac}")
                    if int(max_out_bp) > 0:
                        cap_parts.append(f"--max-out-bp {int(max_out_bp)}")
                    cap_args = " ".join(cap_parts)
                    if stats_p is None:
                        stats_p = out_p / f"{prefix}.trim_stats.json"
                    stats_p.parent.mkdir(parents=True, exist_ok=True)
                    lr_stream_cmd = (
                        f"set -eo pipefail && {raw_lr_cmd} | {shlex.quote(str(eff_trim))} {smrt_flag} "
                        f"--min-len {int(min_read_len)} {cap_args} --out-stats {shlex.quote(str(stats_p))} -"
                    )
                else:
                    lr_stream_cmd = f"set -eo pipefail && {raw_lr_cmd}"

                lr_err_f = tempfile.TemporaryFile(dir=str(out_p))
                err_files.append(lr_err_f)
                lr_proc = subprocess.Popen(
                    ["bash", "-c", lr_stream_cmd], stdout=subprocess.PIPE, stderr=lr_err_f, start_new_session=True
                )
                assert lr_proc.stdout is not None
                hifi_proc = subprocess.Popen(
                    cmd, stdin=lr_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
                )
                lr_proc.stdout.close()

                _, hifi_err = hifi_proc.communicate()
                if hifi_err:
                    hifiasm_log_p.write_text(hifi_err, encoding="utf-8")
                lr_proc.wait(timeout=30)
                lr_err_f.seek(0)
                lr_err = lr_err_f.read().decode("utf-8", errors="replace")

                if stream_from_trim and stats_p is not None and stats_p.is_file():
                    st_doc = json.loads(stats_p.read_text(encoding="utf-8"))
                    if int(st_doc.get("kept_reads", 0)) == 0:
                        raise RuntimeError("Zero long reads survived Stage-1 minimum-length and SMRTbell filtering")

                if lr_proc.returncode != 0:
                    raise RuntimeError(
                        f"Long-read stream into hifiasm failed (rc={lr_proc.returncode}):\n{lr_err[-1500:]}"
                    )
                if hifi_proc.returncode != 0:
                    raise RuntimeError(f"hifiasm failed (rc={hifi_proc.returncode}):\n{(hifi_err or '')[-2500:]}")

                if mode == "hic_diploid":
                    assert hic_p1 is not None and hic_p2 is not None
                    hic_p1.wait(timeout=30)
                    hic_p2.wait(timeout=30)
                    p1_err_f.seek(0)
                    p2_err_f.seek(0)
                    p1_err = p1_err_f.read().decode("utf-8", errors="replace")
                    p2_err = p2_err_f.read().decode("utf-8", errors="replace")
                    if hic_p1.returncode != 0 or hic_p2.returncode != 0:
                        raise RuntimeError(
                            f"Hi-C FIFO stream failed during hifiasm phasing "
                            f"(r1_rc={hic_p1.returncode}, r2_rc={hic_p2.returncode}):\n"
                            f"{p1_err[-800:]}\n{p2_err[-800:]}"
                        )
            finally:
                _terminate_proc_group(lr_proc)
                _terminate_proc_group(hic_p1)
                _terminate_proc_group(hic_p2)
                for ef in err_files:
                    try:
                        ef.close()
                    except Exception:
                        pass
                if fifo_dir is not None:
                    shutil.rmtree(fifo_dir, ignore_errors=True)
        else:
            staged_temps: list[Path] = []
            try:
                comp_out_cmd = "pigz -1 -p 4" if shutil.which("pigz") else "gzip -1"
                if mode == "hic_diploid":
                    assert hic_r1_files is not None and hic_r2_files is not None
                    eff_h1: list[str] = []
                    eff_h2: list[str] = []
                    for idx_h, hf in enumerate(hic_r1_files):
                        if is_stream_only_input(hf):
                            st_h = out_p / f"{prefix}.staged_h1_{idx_h}.fastq.gz"
                            staged_temps.append(st_h)
                            subprocess.run(
                                ["bash", "-c", f"set -eo pipefail && {build_magic_stream_shell_cmd([hf], threads=4)} | {comp_out_cmd} > {shlex.quote(str(st_h))}"],
                                check=True,
                            )
                            eff_h1.append(str(st_h))
                        else:
                            eff_h1.append(str(hf))
                    for idx_h, hf in enumerate(hic_r2_files):
                        if is_stream_only_input(hf):
                            st_h = out_p / f"{prefix}.staged_h2_{idx_h}.fastq.gz"
                            staged_temps.append(st_h)
                            subprocess.run(
                                ["bash", "-c", f"set -eo pipefail && {build_magic_stream_shell_cmd([hf], threads=4)} | {comp_out_cmd} > {shlex.quote(str(st_h))}"],
                                check=True,
                            )
                            eff_h2.append(str(st_h))
                        else:
                            eff_h2.append(str(hf))
                    cmd.extend(["--h1", ",".join(eff_h1)])
                    cmd.extend(["--h2", ",".join(eff_h2)])
                if stream_from_trim:
                    eff_trim = Path(trim_exe) if trim_exe else ensure_asm_native_bins()["asm_trim_core"]
                    do_smrt = (tech == "hifi") if check_smrtbell is None else bool(check_smrtbell)
                    smrt_flag = "" if do_smrt else "--no-smrtbell"
                    cap_parts_fb: list[str] = []
                    if keep_frac < 1.0:
                        cap_parts_fb.append(f"--keep-frac {keep_frac}")
                    if int(max_out_bp) > 0:
                        cap_parts_fb.append(f"--max-out-bp {int(max_out_bp)}")
                    cap_args = " ".join(cap_parts_fb)
                    stats_p = Path(trim_stats_out) if trim_stats_out else (out_p / f"{prefix}.trim_stats.json")
                    stats_p.parent.mkdir(parents=True, exist_ok=True)
                    staged_fallback = out_p / f"{prefix}.clean_fallback.fastq.gz"
                    staged_temps.append(staged_fallback)
                    raw_lr_cmd = build_magic_stream_shell_cmd(long_read_files, threads=4)
                    subprocess.run(
                        [
                            "bash",
                            "-c",
                            (
                                f"set -eo pipefail && {raw_lr_cmd} | {shlex.quote(str(eff_trim))} {smrt_flag} "
                                f"--min-len {int(min_read_len)} {cap_args} --out-stats {shlex.quote(str(stats_p))} - | "
                                f"{comp_out_cmd} > {shlex.quote(str(staged_fallback))}"
                            ),
                        ],
                        check=True,
                    )
                    st_doc = json.loads(stats_p.read_text(encoding="utf-8"))
                    if int(st_doc.get("kept_reads", 0)) == 0:
                        raise RuntimeError("Zero long reads survived Stage-1 minimum-length and SMRTbell filtering")
                    cmd.append(str(staged_fallback))
                elif has_stream_input:
                    staged_lr = out_p / f"{prefix}.staged_lr_fallback.fastq.gz"
                    staged_temps.append(staged_lr)
                    raw_lr_cmd = build_magic_stream_shell_cmd(long_read_files, threads=4)
                    subprocess.run(
                        ["bash", "-c", f"set -eo pipefail && {raw_lr_cmd} | {comp_out_cmd} > {shlex.quote(str(staged_lr))}"],
                        check=True,
                    )
                    cmd.append(str(staged_lr))
                else:
                    cmd.extend(str(p) for p in long_read_files)

                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.stderr:
                    hifiasm_log_p.write_text(res.stderr, encoding="utf-8")
                if res.returncode != 0:
                    raise RuntimeError(f"hifiasm failed (rc={res.returncode}):\n{res.stderr[-2500:]}")
            finally:
                for st_tmp in staged_temps:
                    st_tmp.unlink(missing_ok=True)
    finally:
        for st_u in ul_staged_temps:
            st_u.unlink(missing_ok=True)

    # Mode-aware GFA priority: haploid (-l0) and primary_alt prefer collapsed primary contigs (`bp.p_ctg` / `p_ctg`) FIRST!
    if mode in ("haploid", "primary_alt"):
        cand_hap1 = [
            out_p / f"{prefix}.bp.p_ctg.gfa",
            out_p / f"{prefix}.p_ctg.gfa",
            out_p / f"{prefix}.bp.hap1.p_ctg.gfa",
        ]
    elif mode == "trio_diploid":
        cand_hap1 = [
            out_p / f"{prefix}.dip.hap1.p_ctg.gfa",
            out_p / f"{prefix}.bp.hap1.p_ctg.gfa",
            out_p / f"{prefix}.bp.p_ctg.gfa",
        ]
    else:
        cand_hap1 = [
            out_p / f"{prefix}.hic.hap1.p_ctg.gfa",
            out_p / f"{prefix}.dip.hap1.p_ctg.gfa",
            out_p / f"{prefix}.bp.hap1.p_ctg.gfa",
            out_p / f"{prefix}.bp.p_ctg.gfa",
            out_p / f"{prefix}.p_ctg.gfa",
        ]

    gfa1 = next((p for p in cand_hap1 if p.is_file() and p.stat().st_size > 0), None)
    if gfa1 is None:
        raise RuntimeError(f"hifiasm produced no primary/hap1 GFA in {out_p}")

    fa1 = out_p / f"{prefix}.hap1.p_ctg.fa"
    gfa_to_fasta(gfa1, fa1)
    out_map: dict[str, Path] = {"hap1_fa": fa1, "hap1_gfa": gfa1}

    lowq1 = Path(str(gfa1).replace(".gfa", ".lowQ.bed"))
    if lowq1.is_file():
        out_map["hap1_lowq_bed"] = lowq1

    cand_hap2 = [
        out_p / f"{prefix}.hic.hap2.p_ctg.gfa",
        out_p / f"{prefix}.dip.hap2.p_ctg.gfa",
        out_p / f"{prefix}.bp.hap2.p_ctg.gfa",
        out_p / f"{prefix}.a_ctg.gfa",
    ]
    gfa2 = next((p for p in cand_hap2 if p.is_file() and p.stat().st_size > 0 and p != gfa1), None)
    if is_diploid and gfa2 is not None:
        fa2 = out_p / f"{prefix}.hap2.p_ctg.fa"
        gfa_to_fasta(gfa2, fa2)
        out_map["hap2_fa"] = fa2
        out_map["hap2_gfa"] = gfa2
        lowq2 = Path(str(gfa2).replace(".gfa", ".lowQ.bed"))
        if lowq2.is_file():
            out_map["hap2_lowq_bed"] = lowq2
    else:
        cand_alt = [
            out_p / f"{prefix}.bp.a_ctg.gfa",
            out_p / f"{prefix}.a_ctg.gfa",
        ]
        gfa_alt = next((p for p in cand_alt if p.is_file() and p.stat().st_size > 0 and p != gfa1), None)
        if gfa_alt is not None:
            fa_alt = out_p / f"{prefix}.alt.a_ctg.fa"
            try:
                gfa_to_fasta(gfa_alt, fa_alt)
                out_map["alt_fa"] = fa_alt
                out_map["alt_gfa"] = gfa_alt
            except RuntimeError:
                fa_alt.unlink(missing_ok=True)

    for bin_f in out_p.glob(f"{prefix}*.bin"):
        bin_f.unlink(missing_ok=True)

    return out_map

"""Five-stage closed-loop Focaloop BackfillLoop runner powered by SQUINT v0.2.5."""

from __future__ import annotations

import csv
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import requests
import zstandard as zstd

from ..archive import pack_state
from ..engine import STATE_META, write_json
from ..logan import MIN_LOGAN_ARCHIVE_BYTES, _ipv4_session, is_insdc_run
from ..reports import _BASE_CSS
from ..runners_expression import (
    _assert_manifest_uri_allowed,
    _is_sensitive_local_path,
    _request_ssrf_safe,
)
from .consensus import CodonConsensusAccumulator
from .judge import GoodTuringBackfillJudge
from .scheduler import TissueBioProjectBandit, discover_species_logan_pool

STOP_CODONS = frozenset({"TAA", "TAG", "TGA"})
CONTAM_SPECIES = ("hg38", "mm39", "rn7", "bosTau9", "susScr11", "canFam6", "felCat9", "equCab3")
MAJOR_CONTAM_SET = frozenset({"hg38", "mm39", "rn7", "bosTau9", "susScr11"})
_SAFE_LOCAL_ACC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_EXTRA_SENSITIVE_HOME_REL = (".ssh", ".aws", ".gnupg", ".kube", ".netrc", ".git-credentials", ".config/gcloud")
_EXTRA_SENSITIVE_ABS = ("/run", "/var/run", "/etc", "/proc", "/sys", "/dev", "/root", "/boot")


def _resolve_squint_exe(squint_bin: str) -> str:
    """Verify `squint` binary is executable before performing any network or indexing work."""
    raw = str(squint_bin or "").strip()
    if raw:
        found = shutil.which(raw)
        if found and os.access(found, os.X_OK):
            return found
        cand = Path(raw)
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError(
        "`squint` binary not found: install SQUINT v0.2.5+ from https://github.com/veg/squint "
        "or run inside the Focaloop container"
    )


def _is_sensitive_local_path_strict(raw_path: str) -> bool:
    """Reject system credential/device paths and sensitive home dotfiles (resolving symlinks)."""
    if _is_sensitive_local_path(raw_path):
        return True
    p_raw = Path(raw_path).expanduser()
    cands = [str(p_raw)]
    try:
        cands.append(str(p_raw.resolve()))
    except OSError:
        pass
    home_paths: list[Path] = []
    try:
        home_dir = Path.home()
        home_paths.append(home_dir)
        home_paths.append(home_dir.resolve())
    except Exception:
        pass
    sensitive_prefixes = list(_EXTRA_SENSITIVE_ABS)
    for hp in home_paths:
        for rel in _EXTRA_SENSITIVE_HOME_REL:
            sensitive_prefixes.append(str(hp / rel))
    for cs in cands:
        for pref in sensitive_prefixes:
            if cs == pref or cs.startswith(pref + "/"):
                return True
    return False


def _validate_run_accession(raw_acc: Any, *, allow_local_manifest_paths: bool) -> str:
    """Validate run accession to prevent path traversal and arbitrary file unlink."""
    acc = str(raw_acc or "").strip()
    if not acc or "/" in acc or "\\" in acc or "\x00" in acc or ".." in acc:
        raise ValueError(
            f"Invalid run accession {raw_acc!r}: path separators and '..' traversal segments are disallowed"
        )
    if is_insdc_run(acc):
        return acc.upper()
    if allow_local_manifest_paths and _SAFE_LOCAL_ACC_RE.fullmatch(acc):
        return acc.upper()
    raise ValueError(
        f"Invalid run accession {raw_acc!r}: expected INSDC run accession (SRR/ERR/DRR...) "
        "or a safe local identifier with --allow-local-manifest-paths"
    )


def _validate_run_entry(run: Mapping[str, Any], *, allow_local_manifest_paths: bool) -> dict[str, Any]:
    """Validate and normalize one run manifest entry (accession, local_path policy, SSRF-safe URL)."""
    entry = dict(run)
    acc = _validate_run_accession(
        entry.get("acc") or entry.get("run_accession") or "",
        allow_local_manifest_paths=allow_local_manifest_paths,
    )
    entry["acc"] = acc

    local_p = str(entry.get("local_path") or "").strip()
    if local_p:
        if local_p.lower().startswith("file:"):
            raise ValueError(f"Run {acc!r}: file:// URI in local_path is disallowed")
        if not allow_local_manifest_paths:
            raise ValueError(
                f"Run {acc!r}: local_path in runs manifest is disallowed "
                "(pass --allow-local-manifest-paths on CLI to allow local files)"
            )
        if _is_sensitive_local_path_strict(local_p):
            raise ValueError(f"Run {acc!r}: sensitive local filesystem path {local_p!r} is disallowed")
        entry["local_path"] = local_p

    url = str(entry.get("logan_url") or "").strip()
    if url:
        if url.startswith("-"):
            raise ValueError(f"Run {acc!r}: logan_url {url!r} must not start with '-'")
        _assert_manifest_uri_allowed(
            url,
            sample_id=acc,
            field_name="logan_url",
            disallow_local=True,
            allow_local=False,
        )
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError(f"Run {acc!r}: unsupported logan_url scheme in {url!r} (expected https:// or http://)")
        entry["logan_url"] = url

    return entry


def _resolve_tmp_base(scratch_root: str | Path | None) -> str:
    """Choose a verified writable scratch parent directory (safe under Apptainer --contain)."""
    for cand in (scratch_root, os.environ.get("SLURM_TMPDIR")):
        if cand:
            p = Path(str(cand))
            if p.is_dir() and os.access(p, os.W_OK | os.X_OK):
                return str(p)
    return tempfile.gettempdir()


def _sanitize_assembly_prefix(assembly: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(assembly or "asm"))[:48]
    return cleaned.strip("._-") or "asm"


def read_fa(path: str | Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return seqs
    hdr: str | None = None
    buf: list[str] = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith(">"):
                if hdr is not None:
                    seqs[hdr] = "".join(buf).upper()
                hdr = ln[1:].strip().split()[0]
                buf = []
            else:
                buf.append(ln.strip())
    if hdr is not None:
        seqs[hdr] = "".join(buf).upper()
    return seqs


def write_fa(path: str | Path, seqs: Mapping[str, str], keys: Sequence[str] | None = None) -> None:
    order = list(keys) if keys is not None else sorted(seqs.keys())
    with open(path, "w", encoding="utf-8") as out:
        for k in order:
            out.write(f">{k}\n{seqs.get(k, '')}\n")


def write_zst_text(path: str | Path, content: str) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        cctx = zstd.ZstdCompressor(level=3)
        with open(tmp, "wb") as fh:
            with cctx.stream_writer(fh, closefd=False) as zw:
                zw.write(content.encode("utf-8"))
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def count_internal_stops(seq: str) -> int:
    n = len(seq) // 3
    if n < 2:
        return 0
    return sum(1 for i in range(0, (n - 1) * 3, 3) if seq[i : i + 3] in STOP_CODONS)


def write_indexed_subset(
    all_fa_path: str | Path,
    idx_map: Mapping[str, Sequence[int]],
    gids: Sequence[str],
    out_path: str | Path,
) -> int:
    n_bytes = 0
    with open(all_fa_path, "rb") as src, open(out_path, "wb") as dst:
        for gid in gids:
            loc = idx_map.get(gid)
            if not loc or len(loc) < 2:
                continue
            off, length = int(loc[0]), int(loc[1])
            if off < 0 or length < 0:
                raise ValueError(f"Invalid byte index for {gid!r}: offset={off}, length={length}")
            src.seek(off)
            chunk = src.read(length)
            dst.write(chunk)
            n_bytes += len(chunk)
    return n_bytes


def _load_taxonomy(taxonomy_tsv: str | Path | None) -> dict[str, str]:
    tax: dict[str, str] = {}
    if not taxonomy_tsv or not Path(taxonomy_tsv).is_file():
        return tax
    with open(taxonomy_tsv, encoding="utf-8") as f:
        header = f.readline()
        if not header:
            return tax
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 2:
                tax[parts[0]] = parts[1]
    return tax


def _load_orig_meta(orig_meta_tsv: str | Path | None, defective_seqs: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if orig_meta_tsv and Path(orig_meta_tsv).is_file():
        with open(orig_meta_tsv, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                gid = row["gene_id"]
                meta[gid] = {
                    "defect_type": row.get("defect_type", "UNKNOWN"),
                    "intact_in_order": int(row.get("intact_in_order") or 0),
                    "intact_in_clade": int(row.get("intact_in_clade") or 0),
                    "order_med_len": int(row.get("order_med_len") or 0),
                    "guide_asm": row.get("guide_asm", ""),
                    "orig_len_nt": int(row.get("orig_len_nt") or len(defective_seqs.get(gid, ""))),
                    "orig_non_n": int(
                        row.get("orig_non_n")
                        if row.get("orig_non_n") not in (None, "")
                        else (len(defective_seqs.get(gid, "")) - defective_seqs.get(gid, "").count("N"))
                    ),
                }
    else:
        for gid, seq in defective_seqs.items():
            non_n = len(seq) - seq.count("N")
            meta[gid] = {
                "defect_type": "ABSENT" if non_n == 0 else "HAS_N_GAPS",
                "intact_in_order": 1,
                "intact_in_clade": 1,
                "order_med_len": len(seq),
                "guide_asm": "",
                "orig_len_nt": len(seq),
                "orig_non_n": non_n,
            }
    return meta


def _filter_pan_sentinels(pan_fa: str | Path, target_sentinels_fa: str | Path, out_fa: str | Path) -> tuple[int, int]:
    targ_gids = set(read_fa(target_sentinels_fa).keys())
    if not targ_gids:
        return 0, 0
    n_pan = 0
    with open(pan_fa, encoding="utf-8") as src, open(out_fa, "w", encoding="utf-8") as dst:
        keep = False
        for ln in src:
            if ln.startswith(">"):
                hdr = ln[1:].strip().split()[0]
                gid = hdr.split("::")[0]
                keep = gid in targ_gids
                if keep:
                    dst.write(f">{hdr}\n")
                    n_pan += 1
            elif keep:
                dst.write(ln)
    return len(targ_gids), n_pan


def _download_run_to_tmp(
    run: Mapping[str, Any],
    dest_path: Path,
    max_time_s: int = 1200,
    *,
    allow_local_manifest_paths: bool = False,
    retries: int = 3,
) -> tuple[bool, int, str]:
    """Copy a validated local path or stream a remote Logan archive via SSRF-safe HTTPS."""
    acc = str(run.get("acc") or run.get("run_accession") or "").strip()
    local_p = str(run.get("local_path") or "").strip()
    if local_p:
        if local_p.lower().startswith("file:"):
            raise ValueError(f"Run {acc!r}: file:// URI in local_path is disallowed")
        if not allow_local_manifest_paths:
            raise ValueError(
                f"Run {acc!r}: local_path in runs manifest is disallowed "
                "(pass --allow-local-manifest-paths on CLI to allow local files)"
            )
        if _is_sensitive_local_path_strict(local_p):
            raise ValueError(f"Run {acc!r}: sensitive local filesystem path {local_p!r} is disallowed")
        src = Path(local_p).expanduser()
        if not src.is_file():
            return False, 0, f"local_path does not exist: {local_p}"
        sz = src.stat().st_size
        if sz <= 0:
            return False, 0, f"local_path is empty: {local_p}"
        shutil.copyfile(src, dest_path)
        return True, sz, ""

    url = str(run.get("logan_url") or "").strip()
    if not url:
        return False, 0, "missing logan_url and local_path"
    if url.startswith("-"):
        raise ValueError(f"Run {acc!r}: logan_url {url!r} must not start with '-'")
    _assert_manifest_uri_allowed(
        url,
        sample_id=acc,
        field_name="logan_url",
        disallow_local=True,
        allow_local=False,
    )
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError(f"Run {acc!r}: unsupported logan_url scheme in {url!r} (expected https:// or http://)")

    sess = _ipv4_session()
    deadline = time.monotonic() + max(5.0, float(max_time_s))
    read_timeout = min(120.0, max(5.0, float(max_time_s)))
    min_ok_bytes = MIN_LOGAN_ARCHIVE_BYTES if str(dest_path).endswith(".zst") else 0
    last_err = "download failed"
    n_attempts = max(1, int(retries))

    for attempt in range(n_attempts):
        resp = None
        try:
            if time.monotonic() > deadline:
                dest_path.unlink(missing_ok=True)
                return False, 0, f"download timed out after {max_time_s}s"
            resp = _request_ssrf_safe(
                sess,
                "GET",
                url,
                disallow_loopback=True,
                allow_private=False,
                strict_allowlist=True,
                sample_id=acc,
                field_name="logan_url",
                stream=True,
                timeout=(20.0, read_timeout),
            )
            code = int(getattr(resp, "status_code", 0))
            if code in (400, 401, 403, 404, 410):
                dest_path.unlink(missing_ok=True)
                return False, 0, f"HTTP {code} for {url}"
            if code == 429 or code >= 500:
                last_err = f"HTTP {code} for {url}"
                if attempt + 1 < n_attempts:
                    time.sleep(min(10.0, 1.0 * (2**attempt)))
                    continue
                dest_path.unlink(missing_ok=True)
                return False, 0, last_err
            if code != 200:
                dest_path.unlink(missing_ok=True)
                return False, 0, f"unexpected HTTP {code} for {url}"

            written = 0
            with open(dest_path, "wb") as out_fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"download exceeded max_time_s={max_time_s}s")
                    if chunk:
                        out_fh.write(chunk)
                        written += len(chunk)

            if written <= min_ok_bytes:
                dest_path.unlink(missing_ok=True)
                return False, 0, f"empty or stub archive ({written} bytes)"
            return True, written, ""
        except ValueError:
            dest_path.unlink(missing_ok=True)
            raise
        except (requests.RequestException, TimeoutError, OSError) as exc:
            dest_path.unlink(missing_ok=True)
            last_err = str(exc)[-300:]
            if attempt + 1 < n_attempts and time.monotonic() < deadline:
                time.sleep(min(10.0, 1.0 * (2**attempt)))
                continue
            return False, 0, last_err
        finally:
            if resp is not None:
                close_fn = getattr(resp, "close", None)
                if callable(close_fn):
                    close_fn()

    dest_path.unlink(missing_ok=True)
    return False, 0, last_err


def _classify_sra_trust_tier(
    gate1_verdict: str,
    n_contam_tight: int,
    n_contam_exact_major: int,
) -> str:
    if gate1_verdict == "QUARANTINE_MISLABELED":
        return "TIER1_MISLABELED_SWAP"
    if gate1_verdict == "QUARANTINE_CONTAMINATED":
        return "TIER2_GROSS_CONTAMINATION"
    if gate1_verdict == "PASS" and (n_contam_tight >= 3 or n_contam_exact_major >= 1):
        return "TIER3_CRYPTIC_STAGE2_BLEED"
    if gate1_verdict == "LOW_YIELD":
        return "LOW_YIELD"
    if gate1_verdict == "PASS":
        return "CLEAN_PASS"
    return gate1_verdict


def _is_target_unsettled(
    gid: str,
    meta_row: Mapping[str, Any],
    cur_seq: str,
    accepted_genes: set[str],
) -> bool:
    """Return True if a target gene still has an unresolved defect (N-gaps, absent, truncated, frameshift, stop)."""
    dtype = str(meta_row.get("defect_type") or "").strip().upper()
    if dtype == "INTACT":
        return False
    if not cur_seq:
        return True
    non_n = len(cur_seq) - cur_seq.count("N")
    if non_n == 0 or cur_seq.count("N") > 0:
        return True
    if len(cur_seq) % 3 != 0 or count_internal_stops(cur_seq) > 0:
        return True
    if gid not in accepted_genes:
        return True
    return False


def _build_html_report(
    summary: Mapping[str, Any],
    sra_runs_df: pd.DataFrame,
    wave_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    def _esc(x: Any) -> str:
        return html.escape(str(x if x is not None else ""))

    run_rows = ""
    if not sra_runs_df.empty:
        for _, r in sra_runs_df.iterrows():
            run_rows += (
                f"<tr><td>{_esc(r.get('wave_idx'))}</td><td><code>{_esc(r.get('acc'))}</code></td>"
                f"<td>{_esc(r.get('study_accession'))}</td><td>{_esc(r.get('tissue_bucket'))}</td>"
                f"<td>{_esc(r.get('sex'))}</td><td>{_esc(r.get('gate1_verdict'))}</td>"
                f"<td><b>{_esc(r.get('sra_trust_tier'))}</b></td>"
                f"<td class='num'>{float(r.get('contamination_ratio') or 0.0):.4f}</td>"
                f"<td class='num'>{int(r.get('n_contam_rejected') or 0)}</td>"
                f"<td class='num'>{int(r.get('delta_new_genes') or 0)}</td>"
                f"<td class='num'>{int(r.get('delta_net_gain_nt') or 0):,}</td></tr>"
            )

    wave_rows = ""
    if not wave_df.empty:
        for _, r in wave_df.iterrows():
            wave_rows += (
                f"<tr><td>{_esc(r.get('pass_wave'))}</td><td><code>{_esc(r.get('acc'))}</code></td>"
                f"<td class='num'>{int(r.get('cumulative_patched_genes') or 0):,}</td>"
                f"<td class='num'>{int(r.get('cumulative_net_gain_nt') or 0):,}</td>"
                f"<td class='num'>{float(r.get('good_turing_ucb') or 0.0):.4f}</td>"
                f"<td class='num'>{float(r.get('novel_genes_per_10mb') or 0.0):.2f}</td>"
                f"<td>{_esc(r.get('stop_reason'))}</td></tr>"
            )

    doc = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>Focaloop BackfillLoop — {_esc(summary['assembly'])}</title>"
        f"{_BASE_CSS}</head><body><div class='wrap'>"
        "<div class='hero'>"
        f"<h1>Focaloop BackfillLoop Report — {_esc(summary['assembly'])} ({_esc(summary['order'])})</h1>"
        f"<p>SQUINT: <code>{_esc(summary.get('squint_version'))}</code> | "
        f"Seed mode: <code>{_esc(summary.get('seed_mode'))}</code> | "
        f"Stop reason: <code>{_esc(summary.get('stop_reason'))}</code></p>"
        "</div>"
        "<div class='kpis'>"
        f"<div class='kpi'><div class='label'>Accepted Patches</div><div class='val'>{int(summary['n_accepted_patches']):,}</div>"
        f"<div class='sub'>+{int(summary['total_net_gain_nt']):,} non-N nt</div></div>"
        f"<div class='kpi'><div class='label'>PASS / Probed Runs</div><div class='val'>{int(summary['n_pass_runs'])} / {int(summary['n_probed_runs'])}</div>"
        f"<div class='sub'>Quarantined: {int(summary['n_quarantined_runs'])} | Cryptic bleed: {int(summary['n_cryptic_bleed_runs'])}</div></div>"
        f"<div class='kpi'><div class='label'>Compressed Streamed</div><div class='val'>{float(summary['total_streamed_mb']):.1f} MB</div>"
        f"<div class='sub'>Wall: {float(summary['wall_s']):.1f} s</div></div>"
        f"<div class='kpi'><div class='label'>Stage-2 Flagged Hits</div><div class='val'>{int(summary['n_stage2_contam_hits']):,}</div>"
        "<div class='sub'>contam_rejected + phylo_rejected</div></div>"
        "</div>"
        "<div class='section'><h2>Probed SRA Runs &amp; Trust Tiers</h2>"
        "<table><thead><tr><th>Wave</th><th>Run</th><th>BioProject</th><th>Tissue</th><th>Sex</th>"
        "<th>Gate 1</th><th>Trust Tier</th><th class='num'>Foreign Ratio</th><th class='num'>Stage-2 Contam</th>"
        "<th class='num'>New Genes</th><th class='num'>Net Gain nt</th></tr></thead>"
        f"<tbody>{run_rows}</tbody></table></div>"
        "<div class='section'><h2>Good-Turing Wave Telemetry</h2>"
        "<table><thead><tr><th>PASS Wave</th><th>Run</th><th class='num'>Cum. Genes</th><th class='num'>Cum. Gain nt</th>"
        "<th class='num'>GT UCB</th><th class='num'>New Genes / 10 MB</th><th>Decision</th></tr></thead>"
        f"<tbody>{wave_rows}</tbody></table></div>"
        "</div></body></html>"
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")


def run_backfillloop(
    *,
    assembly: str,
    order: str,
    targets_fa: str | Path,
    defective_fa: str | Path,
    state_dir: str | Path,
    self_anchor_fa: str | Path | None = None,
    orig_meta_tsv: str | Path | None = None,
    clade_presence_tsv: str | Path | None = None,
    pan_sentinels_fa: str | Path | None = None,
    target_sentinels_fa: str | Path | None = None,
    taxonomy_tsv: str | Path | None = None,
    contam_fa: str | Path | None = None,
    contam_idx_json: str | Path | None = None,
    phylo_fa: str | Path | None = None,
    phylo_idx_json: str | Path | None = None,
    fs_in_jsonl: str | Path | None = None,
    runs: Sequence[Mapping[str, Any]] | None = None,
    runs_json: str | Path | None = None,
    allow_local_manifest_paths: bool = False,
    scientific_name: str = "",
    tax_id: str = "",
    enable_ena: bool = True,
    max_candidates: int = 24,
    squint_bin: str = "squint",
    seed_mode: str = "nt",
    murphy10: bool = False,
    min_ka: float = 5.0,
    min_ka_unanchored: float = 0.0,
    min_len: int = 120,
    min_mdl: float = 10.0,
    min_margin: float = 10.0,
    relative_ka_frac: float = 0.02,
    polish_consensus: bool = True,
    clade_presence_min: int = 1,
    contam_min_hits: int = 10,
    contam_max_frac: float = 0.02,
    min_pass_waves: int = 3,
    max_pass_waves: int = 8,
    max_probe_runs: int = 16,
    gt_ucb_floor: float = 0.05,
    novel_genes_per_10mb_floor: float = 1.5,
    rel_nt_gain_floor: float = 0.01,
    patience: int = 2,
    adaptive_stop: bool = True,
    threads: int = 4,
    state_archive: str | Path | None = None,
    out_patched_fa: str | Path | None = None,
    out_provenance_tsv: str | Path | None = None,
    out_frameshifts_tsv: str | Path | None = None,
    out_sra_runs_tsv: str | Path | None = None,
    out_contam_hits_tsv: str | Path | None = None,
    out_summary_json: str | Path | None = None,
    out_report: str | Path | None = None,
    scratch_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute closed-loop verified RNA-seq backfilling for a single mammalian assembly."""
    t0 = time.time()

    # Fail fast BEFORE any ENA/S3 network calls if `squint` is missing or non-executable
    squint_exe = _resolve_squint_exe(squint_bin)
    try:
        squint_ver = subprocess.check_output([squint_exe, "-V"], text=True, stderr=subprocess.STDOUT).strip()
    except Exception:
        squint_ver = "unknown"

    try:
        srch_help = subprocess.check_output(
            [squint_exe, "search", "--help"], text=True, stderr=subprocess.STDOUT
        )
    except Exception:
        srch_help = ""
    supports_native_targets = (
        "--native-targets" in srch_help and "--polish-consensus" in srch_help
    )
    supports_min_ka_unanchored = "--min-ka-unanchored" in srch_help

    # Load and strictly validate seed runs BEFORE any network calls
    seed_list: list[dict[str, Any]] = []
    if runs is not None:
        raw_seeds = list(runs)
    elif runs_json and Path(runs_json).is_file():
        loaded = json.loads(Path(runs_json).read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and "runs" in loaded:
            raw_seeds = list(loaded["runs"])
        elif isinstance(loaded, list):
            raw_seeds = loaded
        else:
            raw_seeds = []
    else:
        raw_seeds = []

    for sr in raw_seeds:
        seed_list.append(_validate_run_entry(sr, allow_local_manifest_paths=allow_local_manifest_paths))

    state_path = Path(state_dir)
    state_path.mkdir(parents=True, exist_ok=True)

    tax = _load_taxonomy(taxonomy_tsv)
    defective_orig = read_fa(defective_fa)
    self_anchor_path = Path(self_anchor_fa) if self_anchor_fa else Path(defective_fa)
    orig_meta = _load_orig_meta(orig_meta_tsv, defective_orig)
    sorted_gids = sorted(orig_meta.keys())

    # Resolve run pool
    if scientific_name and enable_ena:
        discovered = discover_species_logan_pool(
            scientific_name=scientific_name,
            tax_id=tax_id,
            seed_runs=seed_list,
            max_candidates=max_candidates,
            enable_ena=True,
        )
        pool = [
            _validate_run_entry(r, allow_local_manifest_paths=allow_local_manifest_paths)
            for r in discovered
        ]
    else:
        pool = seed_list

    bandit = TissueBioProjectBandit(pool)
    judge = GoodTuringBackfillJudge(
        min_pass_waves=min_pass_waves,
        max_pass_waves=max_pass_waves,
        max_probe_runs=max_probe_runs,
        gt_ucb_floor=gt_ucb_floor,
        novel_genes_per_10mb_floor=novel_genes_per_10mb_floor,
        rel_nt_gain_floor=rel_nt_gain_floor,
        patience=patience,
        adaptive_stop=adaptive_stop,
    )

    tmp_base = _resolve_tmp_base(scratch_root)
    safe_asm = _sanitize_assembly_prefix(assembly)
    with tempfile.TemporaryDirectory(prefix=f"fl_bf_{safe_asm}_", dir=tmp_base) as td:
        tdir = Path(td)
        tdir_resolved = tdir.resolve()

        # Build reusable indexes ONCE (capturing stderr for clear diagnostics)
        pan_sqi: Path | None = None
        n_target_sentinels = 0
        if pan_sentinels_fa and target_sentinels_fa and Path(pan_sentinels_fa).is_file() and Path(target_sentinels_fa).is_file():
            pan_sub_fa = tdir / "pan_sub.fa"
            n_target_sentinels, n_pan = _filter_pan_sentinels(pan_sentinels_fa, target_sentinels_fa, pan_sub_fa)
            if n_pan > 0:
                pan_sqi = tdir / "pan_sub.sqi"
                p_idx_pan = subprocess.run(
                    [squint_exe, "index", str(pan_sub_fa), "-o", str(pan_sqi), "--mode", "hybrid", "--seed-mode", "nt", "-T", str(max(1, threads))],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if p_idx_pan.returncode != 0:
                    raise RuntimeError(
                        f"squint index failed on pan sentinels (rc={p_idx_pan.returncode}): {(p_idx_pan.stderr or '')[-400:]}"
                    )

        seed_flags: list[str] = ["--seed-mode", seed_mode]
        if murphy10 and seed_mode != "nt":
            seed_flags.append("--murphy10")

        targets_sqi = tdir / "targets.sqi"
        has_targets = Path(targets_fa).is_file() and Path(targets_fa).stat().st_size > 0 and bool(sorted_gids)
        if has_targets:
            p_idx_tgt = subprocess.run(
                [squint_exe, "index", str(targets_fa), "-o", str(targets_sqi), "--mode", "hybrid", *seed_flags, "-T", str(max(1, threads))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            if p_idx_tgt.returncode != 0:
                raise RuntimeError(
                    f"squint index failed on targets (rc={p_idx_tgt.returncode}): {(p_idx_tgt.stderr or '')[-400:]}"
                )

        # Prepare per-assembly contaminant & phylo subsets ONCE
        contam_sub = tdir / "contam_sub.fa"
        c_bytes = 0
        if contam_fa and Path(contam_fa).is_file():
            if contam_idx_json and Path(contam_idx_json).is_file():
                c_idx = json.loads(Path(contam_idx_json).read_text(encoding="utf-8"))
                c_bytes = write_indexed_subset(contam_fa, c_idx, sorted_gids, contam_sub)
            else:
                shutil.copyfile(contam_fa, contam_sub)
                c_bytes = contam_sub.stat().st_size

        phylo_sub = tdir / "phylo_sub.fa"
        p_bytes = 0
        if phylo_fa and Path(phylo_fa).is_file():
            if phylo_idx_json and Path(phylo_idx_json).is_file():
                p_idx = json.loads(Path(phylo_idx_json).read_text(encoding="utf-8"))
                p_bytes = write_indexed_subset(phylo_fa, p_idx, sorted_gids, phylo_sub)
            else:
                shutil.copyfile(phylo_fa, phylo_sub)
                p_bytes = phylo_sub.stat().st_size

        allow_same_ord = [csp for csp in CONTAM_SPECIES if tax.get(csp) == order]
        has_fs_in = bool(fs_in_jsonl and Path(fs_in_jsonl).is_file() and Path(fs_in_jsonl).stat().st_size > 0)
        has_self_anchor = self_anchor_path.is_file() and self_anchor_path.stat().st_size > 0

        # Cumulative cross-wave state (native self_anchor remains IMMUTABLE)
        current_seqs: dict[str, str] = dict(defective_orig)
        best_prov: dict[str, dict[str, Any]] = {}
        accepted_genes: set[str] = set()
        consensus_acc: dict[str, CodonConsensusAccumulator] = {}
        fs_loci: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
        total_fs_targets = 0
        if has_fs_in:
            seen_fs: set[tuple[str, int]] = set()
            with open(fs_in_jsonl, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        obj = json.loads(ln)
                        seen_fs.add((str(obj["gene_id"]), int(obj["nt_pos"])))
            total_fs_targets = len(seen_fs)

        sra_run_rows: list[dict[str, Any]] = []
        sra_contam_hit_rows: list[dict[str, Any]] = []
        wave_rows: list[dict[str, Any]] = []
        global_tier_counts: Counter[str] = Counter()
        total_streamed_bytes = 0
        stop_reason = "no_runs_available" if bandit.remaining() == 0 else "no_targets"
        wave_idx = 0

        while has_targets:
            run = bandit.select_next_run()
            if run is None:
                stop_reason = "pool_exhausted"
                break
            wave_idx += 1
            acc = _validate_run_accession(
                run.get("acc") or "",
                allow_local_manifest_paths=allow_local_manifest_paths,
            )
            src_hint = str(run.get("local_path") or run.get("logan_url") or "")
            dl_name = f"{acc}.contigs.fa.zst" if src_hint.endswith(".zst") else f"{acc}.fa"
            run_tmp = (tdir / dl_name).resolve()
            if run_tmp.parent != tdir_resolved:
                raise ValueError(f"Unsafe temporary run path for accession {acc!r}")
            t_wave = time.time()

            ok_dl, dl_bytes, dl_err = _download_run_to_tmp(
                run,
                run_tmp,
                allow_local_manifest_paths=allow_local_manifest_paths,
            )
            if not ok_dl:
                bandit.record_outcome(run, "DOWNLOAD_OR_RUN_ERROR", cryptic_bleed=False)
                ev = judge.record_non_pass(bandit.remaining())
                sra_run_rows.append({
                    "assembly": assembly,
                    "order": order,
                    "wave_idx": wave_idx,
                    "acc": acc,
                    "study_accession": str(run.get("study_accession") or ""),
                    "sample_accession": str(run.get("sample_accession") or ""),
                    "sample_title": str(run.get("sample_title") or ""),
                    "tissue_type": str(run.get("tissue_type") or ""),
                    "tissue_bucket": str(run.get("tissue_bucket") or "unspecified"),
                    "sex": str(run.get("sex") or "unknown"),
                    "is_seed": bool(run.get("is_seed", False)),
                    "compressed_bytes": 0,
                    "gate1_verdict": "DOWNLOAD_OR_RUN_ERROR",
                    "sra_trust_tier": "DOWNLOAD_OR_RUN_ERROR",
                    "target_tight_hits": 0,
                    "expected_order_tight_hits": 0,
                    "foreign_order_tight_hits": 0,
                    "top_foreign_species": "",
                    "top_foreign_species_hits": 0,
                    "top_foreign_order": "",
                    "contamination_ratio": 0.0,
                    "n_contam_rejected": 0,
                    "n_contam_rejected_tight": 0,
                    "n_phylo_rejected": 0,
                    "cryptic_bleed_top_species": "",
                    "delta_new_genes": 0,
                    "delta_net_gain_nt": 0,
                    "wall_s": round(time.time() - t_wave, 2),
                    "error": dl_err,
                })
                if ev.stop:
                    stop_reason = ev.reason
                    break
                continue

            total_streamed_bytes += dl_bytes
            cur_def_fa = tdir / f"def_w{wave_idx}.fa"
            tsv_out = tdir / f"hits_w{wave_idx}.tsv"
            jsonl_out = tdir / f"hits_w{wave_idx}.jsonl"
            patched_fa = tdir / f"patched_w{wave_idx}.fa"
            fs_out = tdir / f"fs_w{wave_idx}.jsonl"

            try:
                # Gate 1: Run-level sentinel fingerprinting (unless no sentinel panel supplied)
                qc: dict[str, Any] = {"verdict": "PASS", "contamination_ratio": 0.0}
                if pan_sqi is not None:
                    qc_json = tdir / f"qc_{acc}.json"
                    fp_cmd = [
                        squint_exe, "fingerprint",
                        "--db", str(pan_sqi),
                        "--target-sentinels", str(target_sentinels_fa),
                        "--query", str(run_tmp),
                        "--expected-species", assembly,
                        "--expected-order", order,
                        "--contam-min-hits", str(contam_min_hits),
                        "--contam-max-frac", str(contam_max_frac),
                        "-o", str(qc_json),
                        "-T", str(max(1, threads)),
                    ]
                    if taxonomy_tsv and Path(taxonomy_tsv).is_file():
                        fp_cmd.extend(["--taxonomy", str(taxonomy_tsv)])
                    p_fp = subprocess.run(fp_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                    if p_fp.returncode != 0 or not qc_json.is_file():
                        qc = {"verdict": "FINGERPRINT_ERROR", "error": (p_fp.stderr or "")[-250:]}
                    else:
                        try:
                            qc = json.loads(qc_json.read_text(encoding="utf-8"))
                        except Exception as exc:
                            qc = {"verdict": "FINGERPRINT_ERROR", "error": f"invalid fingerprint JSON: {exc}"}
                        finally:
                            qc_json.unlink(missing_ok=True)
                else:
                    qc["verdict"] = "PASS"

                g1_verdict = str(qc.get("verdict") or "UNKNOWN")
                if g1_verdict != "PASS":
                    bandit.record_outcome(run, g1_verdict, cryptic_bleed=False)
                    ev = judge.record_non_pass(bandit.remaining())
                    sra_run_rows.append({
                        "assembly": assembly,
                        "order": order,
                        "wave_idx": wave_idx,
                        "acc": acc,
                        "study_accession": str(run.get("study_accession") or ""),
                        "sample_accession": str(run.get("sample_accession") or ""),
                        "sample_title": str(run.get("sample_title") or ""),
                        "tissue_type": str(run.get("tissue_type") or ""),
                        "tissue_bucket": str(run.get("tissue_bucket") or "unspecified"),
                        "sex": str(run.get("sex") or "unknown"),
                        "is_seed": bool(run.get("is_seed", False)),
                        "compressed_bytes": dl_bytes,
                        "gate1_verdict": g1_verdict,
                        "sra_trust_tier": _classify_sra_trust_tier(g1_verdict, 0, 0),
                        "target_tight_hits": int(qc.get("target_tight_hits") or 0),
                        "expected_order_tight_hits": int(qc.get("expected_order_tight_hits") or 0),
                        "foreign_order_tight_hits": int(qc.get("foreign_order_tight_hits") or 0),
                        "top_foreign_species": str(qc.get("top_foreign_species") or ""),
                        "top_foreign_species_hits": int(qc.get("top_foreign_species_hits") or 0),
                        "top_foreign_order": str(qc.get("top_foreign_order") or ""),
                        "contamination_ratio": round(float(qc.get("contamination_ratio") or 0.0), 6),
                        "n_contam_rejected": 0,
                        "n_contam_rejected_tight": 0,
                        "n_phylo_rejected": 0,
                        "cryptic_bleed_top_species": "",
                        "delta_new_genes": 0,
                        "delta_net_gain_nt": 0,
                        "wall_s": round(time.time() - t_wave, 2),
                        "error": str(qc.get("error") or ""),
                    })
                    if ev.stop:
                        stop_reason = ev.reason
                        break
                    continue

                # Stage 2: Search same local .contigs.fa.zst with zero extra download
                write_fa(cur_def_fa, current_seqs, keys=sorted_gids)

                srch_cmd = [
                    squint_exe, "search", str(targets_sqi), str(run_tmp),
                    "--mode", "hybrid", *seed_flags,
                    "--min-ka", str(min_ka),
                    "--min-len", str(min_len),
                    "--min-mdl", str(min_mdl),
                    "--min-margin", str(min_margin),
                    "--relative-ka-frac", str(relative_ka_frac),
                    "--splice-targets", str(cur_def_fa),
                    "--out-patched", str(patched_fa),
                    "--merge-all-contigs",
                    "-o", str(tsv_out), "-j", str(jsonl_out),
                    "-T", str(max(1, threads)),
                ]
                if clade_presence_tsv and Path(clade_presence_tsv).is_file():
                    srch_cmd.extend([
                        "--clade-presence-tsv", str(clade_presence_tsv),
                        "--clade-presence-min", str(clade_presence_min),
                    ])
                if has_self_anchor:
                    srch_cmd.extend(["--self-anchor", str(self_anchor_path)])
                if min_ka_unanchored > 0.0 and supports_min_ka_unanchored:
                    srch_cmd.extend(["--min-ka-unanchored", str(min_ka_unanchored)])
                if polish_consensus and supports_native_targets:
                    srch_cmd.extend(["--polish-consensus", "--native-targets", str(defective_fa)])
                if c_bytes > 0:
                    srch_cmd.extend(["--contam-db", str(contam_sub)])
                    if allow_same_ord:
                        srch_cmd.extend(["--allow-contam-species", ",".join(allow_same_ord)])
                if p_bytes > 0 and taxonomy_tsv and Path(taxonomy_tsv).is_file():
                    srch_cmd.extend([
                        "--phylo-place", str(phylo_sub),
                        "--expected-order", order,
                        "--taxonomy", str(taxonomy_tsv),
                    ])
                if has_fs_in:
                    srch_cmd.extend(["--adjudicate-frameshifts", str(fs_in_jsonl), "--out-frameshifts", str(fs_out)])

                p_srch = subprocess.run(srch_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                srch_err = ""
                if p_srch.returncode != 0:
                    srch_err = f"squint search failed (rc={p_srch.returncode}): {(p_srch.stderr or '')[-400:]}"

                # Parse Stage-2 hits & record Stage-2 contamination/phylo rejections (per-wave resilient)
                hits_by_gid: dict[str, list[dict[str, Any]]] = defaultdict(list)
                wave_tier_counts: Counter[str] = Counter()
                wave_contam_rows: list[dict[str, Any]] = []
                n_contam_rej = 0
                n_contam_tight = 0
                n_contam_exact_major = 0
                n_phylo_rej = 0
                bleed_species_counts: Counter[str] = Counter()

                if not srch_err and jsonl_out.is_file():
                    try:
                        with open(jsonl_out, encoding="utf-8") as f:
                            for ln in f:
                                if not ln.strip():
                                    continue
                                r = json.loads(ln)
                                tier = str(r.get("tier") or "")
                                wave_tier_counts[tier] += 1
                                hits_by_gid[str(r.get("target_id") or "")].append(r)

                                if tier in ("contam_rejected", "phylo_rejected"):
                                    cc = r.get("contam_check") or {}
                                    c_id = str(cc.get("contam_id") or "")
                                    c_mdl = float(cc.get("contam_mdl_nats") or 0.0)
                                    c_t = cc.get("contam_est_t_primary")
                                    c_t_f = float(c_t) if c_t is not None else None
                                    wave_contam_rows.append({
                                        "assembly": assembly,
                                        "order": order,
                                        "wave_idx": wave_idx,
                                        "acc": acc,
                                        "study_accession": str(run.get("study_accession") or ""),
                                        "query_id": str(r.get("query_id") or ""),
                                        "target_id": str(r.get("target_id") or ""),
                                        "tier": tier,
                                        "mdl_gain_nats": round(float(r.get("mdl_gain_nats") or 0.0), 2),
                                        "est_t_primary": r.get("est_t_primary"),
                                        "ka": r.get("ka"),
                                        "contam_id": c_id,
                                        "contam_mdl_nats": round(c_mdl, 2) if c_id else 0.0,
                                        "contam_est_t_primary": c_t_f,
                                    })
                                    if tier == "contam_rejected":
                                        n_contam_rej += 1
                                        if c_id:
                                            bleed_species_counts[c_id] += 1
                                        if c_t_f is not None and c_t_f <= 0.015:
                                            n_contam_tight += 1
                                        if (
                                            c_id in MAJOR_CONTAM_SET
                                            and tax.get(c_id) != order
                                            and c_t_f is not None
                                            and c_t_f <= 0.005
                                            and c_mdl >= 150.0
                                        ):
                                            n_contam_exact_major += 1
                                    else:
                                        n_phylo_rej += 1
                    except Exception as exc:
                        srch_err = f"corrupt squint search JSONL output: {exc}"

                if srch_err:
                    bandit.record_outcome(run, "SEARCH_ERROR", cryptic_bleed=False)
                    ev = judge.record_non_pass(bandit.remaining())
                    sra_run_rows.append({
                        "assembly": assembly,
                        "order": order,
                        "wave_idx": wave_idx,
                        "acc": acc,
                        "study_accession": str(run.get("study_accession") or ""),
                        "sample_accession": str(run.get("sample_accession") or ""),
                        "sample_title": str(run.get("sample_title") or ""),
                        "tissue_type": str(run.get("tissue_type") or ""),
                        "tissue_bucket": str(run.get("tissue_bucket") or "unspecified"),
                        "sex": str(run.get("sex") or "unknown"),
                        "is_seed": bool(run.get("is_seed", False)),
                        "compressed_bytes": dl_bytes,
                        "gate1_verdict": "SEARCH_ERROR",
                        "sra_trust_tier": "SEARCH_ERROR",
                        "target_tight_hits": int(qc.get("target_tight_hits") or 0),
                        "expected_order_tight_hits": int(qc.get("expected_order_tight_hits") or 0),
                        "foreign_order_tight_hits": int(qc.get("foreign_order_tight_hits") or 0),
                        "top_foreign_species": str(qc.get("top_foreign_species") or ""),
                        "top_foreign_species_hits": int(qc.get("top_foreign_species_hits") or 0),
                        "top_foreign_order": str(qc.get("top_foreign_order") or ""),
                        "contamination_ratio": round(float(qc.get("contamination_ratio") or 0.0), 6),
                        "n_contam_rejected": 0,
                        "n_contam_rejected_tight": 0,
                        "n_phylo_rejected": 0,
                        "cryptic_bleed_top_species": "",
                        "delta_new_genes": 0,
                        "delta_net_gain_nt": 0,
                        "wall_s": round(time.time() - t_wave, 2),
                        "error": srch_err,
                    })
                    if ev.stop:
                        stop_reason = ev.reason
                        break
                    continue

                global_tier_counts.update(wave_tier_counts)
                sra_contam_hit_rows.extend(wave_contam_rows)

                # Evaluate post-patch conservative acceptance filter & cross-wave codon consensus
                patched_seqs = read_fa(patched_fa)
                wave_acc_genes: set[str] = set()
                delta_new_genes = 0
                delta_net_gain_nt = 0

                for gid in sorted_gids:
                    m = orig_meta[gid]
                    prev_seq = current_seqs.get(gid, "")
                    cand_seq = patched_seqs.get(gid, prev_seq)
                    g_hits = hits_by_gid.get(gid, [])

                    qual_hits = [
                        h for h in g_hits
                        if h.get("tier") in ("rescued_anchored", "rescued_guide_only")
                        and float(h.get("mdl_margin_nats") or 0.0) >= min_margin
                        and not (
                            h.get("tier") == "rescued_guide_only"
                            and min_ka_unanchored > 0.0
                            and float(h.get("ka") or 0.0) < min_ka_unanchored
                        )
                    ]
                    win_hit = max(qual_hits, key=lambda h: float(h.get("mdl_gain_nats") or 0.0), default=None)

                    prev_non_n = len(prev_seq) - prev_seq.count("N")
                    after_len = len(cand_seq)
                    after_non_n = after_len - cand_seq.count("N")
                    after_stops = count_internal_stops(cand_seq) if cand_seq else 0
                    cand_struct_ok = (after_len > 0 and after_len % 3 == 0 and after_stops == 0)

                    if gid in accepted_genes:
                        if not qual_hits:
                            continue
                        acc_obj = consensus_acc.get(gid)
                        if acc_obj is None:
                            acc_obj = CodonConsensusAccumulator(defective_orig.get(gid, ""))
                            acc_obj.update_scaffold(prev_seq)
                            consensus_acc[gid] = acc_obj

                        prev_p = best_prov[gid]
                        prev_mdl = float(prev_p.get("mdl_gain_nats") or 0.0)
                        win_mdl = float(win_hit.get("mdl_gain_nats") or 0.0) if win_hit else 0.0
                        win_tier = str(win_hit.get("tier") or "") if win_hit else ""
                        prev_tier = str(prev_p.get("tier") or "")

                        added = acc_obj.ingest_hits(
                            qual_hits,
                            run_acc=acc,
                            default_run_acc=acc,
                            min_margin=min_margin,
                            min_ka_unanchored=min_ka_unanchored,
                        )

                        upgraded_scaffold = False
                        gain_delta = 0
                        is_net_gain = (
                            cand_seq != prev_seq
                            and cand_struct_ok
                            and win_hit is not None
                            and after_non_n > prev_non_n
                            and after_len >= m["orig_len_nt"]
                        )
                        is_same_non_n_change = (
                            cand_seq != prev_seq
                            and cand_struct_ok
                            and win_hit is not None
                            and after_non_n == prev_non_n
                            and after_len >= m["orig_len_nt"]
                        )
                        tier_upgraded = (win_tier == "rescued_anchored" and prev_tier == "rescued_guide_only")
                        better_hit = tier_upgraded or (win_mdl > prev_mdl + 1e-6)

                        if is_net_gain:
                            acc_obj.update_scaffold(cand_seq)
                            upgraded_scaffold = True
                            gain_delta = after_non_n - prev_non_n
                        elif is_same_non_n_change:
                            if len(cand_seq) != len(prev_seq):
                                pair_id = 0.0
                            else:
                                cmp_nt = sum(1 for a, b in zip(prev_seq, cand_seq) if a != "N" and b != "N")
                                eq_nt = sum(1 for a, b in zip(prev_seq, cand_seq) if a != "N" and a == b)
                                pair_id = (eq_nt / float(cmp_nt)) if cmp_nt > 0 else 0.0
                            if pair_id < 0.97 and better_hit:
                                acc_obj.update_scaffold(cand_seq)
                                upgraded_scaffold = True

                        if added == 0 and not upgraded_scaffold:
                            continue

                        cres = acc_obj.polish_and_summarize(
                            polish_enabled=polish_consensus,
                            fallback_run_acc=str(prev_p.get("source_run") or acc),
                        )

                        if (
                            not upgraded_scaffold
                            and is_same_non_n_change
                            and polish_consensus
                            and better_hit
                            and cres.polished_seq == prev_seq
                            and int(prev_p.get("n_supporting_waves") or 1) <= 1
                        ):
                            acc_obj.update_scaffold(cand_seq)
                            upgraded_scaffold = True
                            cres = acc_obj.polish_and_summarize(
                                polish_enabled=polish_consensus,
                                fallback_run_acc=acc,
                            )

                        final_seq = cres.polished_seq
                        final_non_n = len(final_seq) - final_seq.count("N")
                        if not is_net_gain and len(prev_seq) == len(final_seq):
                            diff_nt = sum(1 for a, b in zip(prev_seq, final_seq) if a != b)
                            n_pol_out = max(int(prev_p.get("n_polished_nt") or 0) + diff_nt, cres.n_polished_nt)
                        else:
                            n_pol_out = cres.n_polished_nt

                        current_seqs[gid] = final_seq
                        acc_obj.update_scaffold(final_seq)
                        wave_acc_genes.add(gid)
                        if gain_delta > 0:
                            delta_net_gain_nt += gain_delta

                        prev_runs = [x for x in str(prev_p.get("supporting_runs") or "").split(",") if x]
                        if acc not in prev_runs:
                            prev_runs.append(acc)
                        prev_p["supporting_runs"] = ",".join(prev_runs)
                        prev_p["n_supporting_waves"] = len(prev_runs)
                        prev_p["after_len_nt"] = len(final_seq)
                        prev_p["after_non_n"] = final_non_n
                        prev_p["net_gain_nt"] = final_non_n - m["orig_non_n"]
                        if upgraded_scaffold and win_hit is not None:
                            sa = win_hit.get("self_anchor") or {}
                            prev_p["tier"] = win_tier
                            prev_p["ortho_q"] = win_hit.get("ortho_q")
                            prev_p["mdl_gain_nats"] = round(win_mdl, 2)
                            prev_p["est_t_primary"] = win_hit.get("est_t_primary")
                            prev_p["ka"] = win_hit.get("ka")
                            prev_p["self_compared_nt"] = sa.get("compared_nt")
                            prev_p["self_identity"] = round(float(sa["identity"]), 5) if sa.get("identity") is not None else None
                            prev_p["self_n_filled"] = sa.get("n_bases_filled")
                            prev_p["source_query_id"] = str(win_hit.get("query_id") or "")
                            prev_p["source_run"] = acc
                        prev_p["n_corroborating_runs"] = cres.n_corroborating_runs
                        prev_p["n_corroborating_contigs"] = cres.n_corroborating_contigs
                        prev_p["multi_run_covered_nt"] = cres.multi_run_covered_nt
                        prev_p["multi_run_frac"] = cres.multi_run_frac
                        prev_p["n_polished_nt"] = n_pol_out
                        prev_p["mean_rescued_ka"] = cres.mean_rescued_ka
                        prev_p["support_rle"] = cres.support_rle
                        continue

                    # Initial acceptance for a previously unpatched target gene
                    if cand_seq == prev_seq or win_hit is None or not cand_struct_ok:
                        continue
                    if m["orig_non_n"] == 0 and prev_non_n == 0:
                        min_len_req = max(300, int(0.50 * m["order_med_len"]))
                        if after_non_n < min_len_req:
                            continue
                    else:
                        prev_had_struct_defect = (len(prev_seq) % 3 != 0) or (count_internal_stops(prev_seq) > 0)
                        if after_len < m["orig_len_nt"]:
                            continue
                        if after_non_n <= prev_non_n and not (prev_had_struct_defect and after_non_n >= prev_non_n):
                            continue

                    acc_obj = consensus_acc.get(gid)
                    if acc_obj is None:
                        acc_obj = CodonConsensusAccumulator(defective_orig.get(gid, ""))
                        consensus_acc[gid] = acc_obj
                    acc_obj.update_scaffold(cand_seq)
                    acc_obj.ingest_hits(
                        qual_hits,
                        run_acc=acc,
                        default_run_acc=acc,
                        min_margin=min_margin,
                        min_ka_unanchored=min_ka_unanchored,
                    )
                    cres = acc_obj.polish_and_summarize(
                        polish_enabled=polish_consensus,
                        fallback_run_acc=acc,
                    )
                    final_seq = cres.polished_seq
                    final_non_n = len(final_seq) - final_seq.count("N")
                    acc_obj.update_scaffold(final_seq)

                    gain_delta = max(0, final_non_n - prev_non_n)
                    total_gain = final_non_n - m["orig_non_n"]
                    current_seqs[gid] = final_seq
                    accepted_genes.add(gid)
                    wave_acc_genes.add(gid)
                    delta_net_gain_nt += gain_delta
                    delta_new_genes += 1

                    sa = win_hit.get("self_anchor") or {}
                    best_prov[gid] = {
                        "assembly": assembly,
                        "order": order,
                        "gene_id": gid,
                        "defect_type": m["defect_type"],
                        "intact_in_order": m["intact_in_order"],
                        "guide_asm": m["guide_asm"],
                        "orig_len_nt": m["orig_len_nt"],
                        "after_len_nt": len(final_seq),
                        "orig_non_n": m["orig_non_n"],
                        "after_non_n": final_non_n,
                        "net_gain_nt": total_gain,
                        "tier": str(win_hit.get("tier") or ""),
                        "filter_status": "ACCEPTED",
                        "ortho_q": win_hit.get("ortho_q"),
                        "mdl_gain_nats": round(float(win_hit.get("mdl_gain_nats") or 0.0), 2),
                        "est_t_primary": win_hit.get("est_t_primary"),
                        "ka": win_hit.get("ka"),
                        "self_compared_nt": sa.get("compared_nt"),
                        "self_identity": round(float(sa["identity"]), 5) if sa.get("identity") is not None else None,
                        "self_n_filled": sa.get("n_bases_filled"),
                        "source_query_id": str(win_hit.get("query_id") or ""),
                        "source_run": acc,
                        "supporting_runs": acc,
                        "n_supporting_waves": 1,
                        "n_corroborating_runs": cres.n_corroborating_runs,
                        "n_corroborating_contigs": cres.n_corroborating_contigs,
                        "multi_run_covered_nt": cres.multi_run_covered_nt,
                        "multi_run_frac": cres.multi_run_frac,
                        "n_polished_nt": cres.n_polished_nt,
                        "mean_rescued_ka": cres.mean_rescued_ka,
                        "support_rle": cres.support_rle,
                    }

                # Accumulate frameshift adjudications across PASS waves
                if has_fs_in and fs_out.is_file():
                    with open(fs_out, encoding="utf-8") as f:
                        for ln in f:
                            if not ln.strip():
                                continue
                            rec = json.loads(ln)
                            fs_loci[(str(rec["gene_id"]), int(rec["locus_nt_pos"]))][str(rec["verdict"])] += 1

                # Compute run trust tier & update bandit + Good-Turing judge
                trust_tier = _classify_sra_trust_tier("PASS", n_contam_tight, n_contam_exact_major)
                cryptic_bleed = trust_tier == "TIER3_CRYPTIC_STAGE2_BLEED"
                top_bleed_sp = bleed_species_counts.most_common(1)[0][0] if bleed_species_counts else ""
                bandit.record_outcome(run, "PASS", cryptic_bleed=cryptic_bleed)

                unsettled_targets = sum(
                    1
                    for gid, m in orig_meta.items()
                    if _is_target_unsettled(gid, m, current_seqs.get(gid, ""), accepted_genes)
                )
                uncovered_fs = max(
                    0,
                    total_fs_targets
                    - sum(
                        1
                        for vc in fs_loci.values()
                        if (
                            vc["INTACT_NO_FRAMESHIFT"]
                            + vc["CONFIRMED_EXPRESSED_FRAMESHIFT"]
                            + vc["ASSEMBLY_OR_TOGA_ARTIFACT"]
                        ) > 0
                    ),
                )

                ev = judge.record_pass_wave(
                    wave_accepted_genes=wave_acc_genes,
                    delta_new_genes=delta_new_genes,
                    delta_net_gain_nt=delta_net_gain_nt,
                    wave_compressed_bytes=dl_bytes,
                    remaining_candidates=bandit.remaining(),
                    unsettled_targets=unsettled_targets,
                    uncovered_frameshifts=uncovered_fs,
                )

                sra_run_rows.append({
                    "assembly": assembly,
                    "order": order,
                    "wave_idx": wave_idx,
                    "acc": acc,
                    "study_accession": str(run.get("study_accession") or ""),
                    "sample_accession": str(run.get("sample_accession") or ""),
                    "sample_title": str(run.get("sample_title") or ""),
                    "tissue_type": str(run.get("tissue_type") or ""),
                    "tissue_bucket": str(run.get("tissue_bucket") or "unspecified"),
                    "sex": str(run.get("sex") or "unknown"),
                    "is_seed": bool(run.get("is_seed", False)),
                    "compressed_bytes": dl_bytes,
                    "gate1_verdict": "PASS",
                    "sra_trust_tier": trust_tier,
                    "target_tight_hits": int(qc.get("target_tight_hits") or 0),
                    "expected_order_tight_hits": int(qc.get("expected_order_tight_hits") or 0),
                    "foreign_order_tight_hits": int(qc.get("foreign_order_tight_hits") or 0),
                    "top_foreign_species": str(qc.get("top_foreign_species") or ""),
                    "top_foreign_species_hits": int(qc.get("top_foreign_species_hits") or 0),
                    "top_foreign_order": str(qc.get("top_foreign_order") or ""),
                    "contamination_ratio": round(float(qc.get("contamination_ratio") or 0.0), 6),
                    "n_contam_rejected": n_contam_rej,
                    "n_contam_rejected_tight": n_contam_tight,
                    "n_phylo_rejected": n_phylo_rej,
                    "cryptic_bleed_top_species": top_bleed_sp,
                    "delta_new_genes": delta_new_genes,
                    "delta_net_gain_nt": delta_net_gain_nt,
                    "wall_s": round(time.time() - t_wave, 2),
                    "error": "",
                })
                wave_rows.append({
                    "assembly": assembly,
                    "pass_wave": ev.pass_waves,
                    "probed_run_idx": ev.probed_runs,
                    "acc": acc,
                    "tissue_bucket": str(run.get("tissue_bucket") or "unspecified"),
                    "compressed_bytes": dl_bytes,
                    "wave_accepted_genes": len(wave_acc_genes),
                    "delta_new_genes": ev.delta_new_genes,
                    "delta_net_gain_nt": ev.delta_net_gain_nt,
                    "cumulative_patched_genes": ev.cumulative_patched_genes,
                    "cumulative_net_gain_nt": ev.cumulative_net_gain_nt,
                    "singleton_genes": ev.singleton_genes,
                    "total_gene_wave_obs": ev.total_gene_wave_obs,
                    "good_turing_p0": ev.good_turing_p0,
                    "good_turing_ucb": ev.good_turing_ucb,
                    "novel_genes_per_10mb": ev.novel_genes_per_10mb,
                    "rel_nt_gain": ev.rel_nt_gain,
                    "low_yield_streak": ev.low_yield_streak,
                    "stop_reason": ev.reason,
                })

                if ev.stop:
                    stop_reason = ev.reason
                    break
            finally:
                for fp_clean in (cur_def_fa, tsv_out, jsonl_out, patched_fa, fs_out, run_tmp):
                    fp_clean.unlink(missing_ok=True)

    # Finalize frameshift consensus table
    fs_rows: list[dict[str, Any]] = []
    fs_locus_summary: Counter[str] = Counter()
    for (gid, pos), vc in sorted(fs_loci.items()):
        if vc["INTACT_NO_FRAMESHIFT"] > 0:
            v_best = "INTACT_NO_FRAMESHIFT"
        elif vc["CONFIRMED_EXPRESSED_FRAMESHIFT"] > 0:
            v_best = "CONFIRMED_EXPRESSED_FRAMESHIFT"
        elif vc["ASSEMBLY_OR_TOGA_ARTIFACT"] > 0:
            v_best = "ASSEMBLY_OR_TOGA_ARTIFACT"
        elif vc["INTERNAL_STOP"] > 0:
            v_best = "INTERNAL_STOP"
        else:
            v_best = "UNCOVERED"
        fs_locus_summary[v_best] += 1
        fs_rows.append({
            "assembly": assembly,
            "order": order,
            "gene_id": gid,
            "locus_nt_pos": pos,
            "n_contigs": int(sum(vc.values())),
            "verdict": v_best,
            "n_intact": int(vc["INTACT_NO_FRAMESHIFT"]),
            "n_confirmed": int(vc["CONFIRMED_EXPRESSED_FRAMESHIFT"]),
            "n_artifact": int(vc["ASSEMBLY_OR_TOGA_ARTIFACT"]),
            "n_internal_stop": int(vc["INTERNAL_STOP"]),
            "n_uncovered": int(vc["UNCOVERED"]),
        })

    prov_rows = [best_prov[g] for g in sorted(best_prov.keys())]
    accepted_by_tier = Counter(r["tier"] for r in prov_rows)
    total_gain_nt = int(sum(r["net_gain_nt"] for r in prov_rows))
    accepted_fa_content = "".join(f">{g}\n{current_seqs[g]}\n" for g in sorted(accepted_genes))

    prov_df = pd.DataFrame(prov_rows) if prov_rows else pd.DataFrame(columns=[
        "assembly", "order", "gene_id", "defect_type", "intact_in_order", "guide_asm",
        "orig_len_nt", "after_len_nt", "orig_non_n", "after_non_n", "net_gain_nt",
        "tier", "filter_status", "ortho_q", "mdl_gain_nats", "est_t_primary", "ka",
        "self_compared_nt", "self_identity", "self_n_filled", "source_query_id",
        "source_run", "supporting_runs", "n_supporting_waves",
        "n_corroborating_runs", "n_corroborating_contigs", "multi_run_covered_nt",
        "multi_run_frac", "n_polished_nt", "mean_rescued_ka", "support_rle",
    ])
    sra_runs_df = pd.DataFrame(sra_run_rows) if sra_run_rows else pd.DataFrame(columns=[
        "assembly", "order", "wave_idx", "acc", "study_accession", "sample_accession",
        "sample_title", "tissue_type", "tissue_bucket", "sex", "is_seed", "compressed_bytes",
        "gate1_verdict", "sra_trust_tier", "target_tight_hits", "expected_order_tight_hits",
        "foreign_order_tight_hits", "top_foreign_species", "top_foreign_species_hits",
        "top_foreign_order", "contamination_ratio", "n_contam_rejected",
        "n_contam_rejected_tight", "n_phylo_rejected", "cryptic_bleed_top_species",
        "delta_new_genes", "delta_net_gain_nt", "wall_s", "error",
    ])
    sra_contam_df = pd.DataFrame(sra_contam_hit_rows) if sra_contam_hit_rows else pd.DataFrame(columns=[
        "assembly", "order", "wave_idx", "acc", "study_accession", "query_id",
        "target_id", "tier", "mdl_gain_nats", "est_t_primary", "ka",
        "contam_id", "contam_mdl_nats", "contam_est_t_primary",
    ])
    fs_df = pd.DataFrame(fs_rows) if fs_rows else pd.DataFrame(columns=[
        "assembly", "order", "gene_id", "locus_nt_pos", "n_contigs", "verdict",
        "n_intact", "n_confirmed", "n_artifact", "n_internal_stop", "n_uncovered",
    ])
    wave_df = pd.DataFrame(wave_rows) if wave_rows else pd.DataFrame(columns=[
        "assembly", "pass_wave", "probed_run_idx", "acc", "tissue_bucket", "compressed_bytes",
        "wave_accepted_genes", "delta_new_genes", "delta_net_gain_nt",
        "cumulative_patched_genes", "cumulative_net_gain_nt", "singleton_genes",
        "total_gene_wave_obs", "good_turing_p0", "good_turing_ucb",
        "novel_genes_per_10mb", "rel_nt_gain", "low_yield_streak", "stop_reason",
    ])

    # Persist warm state tables inside state_dir
    prov_df.to_parquet(state_path / "provenance.parquet", index=False)
    sra_runs_df.to_parquet(state_path / "sra_runs.parquet", index=False)
    sra_contam_df.to_parquet(state_path / "sra_contam_hits.parquet", index=False)
    fs_df.to_parquet(state_path / "frameshifts.parquet", index=False)
    wave_df.to_parquet(state_path / "wave_telemetry.parquet", index=False)
    write_zst_text(state_path / "patched_accepted.fa.zst", accepted_fa_content)

    n_quar = sum(1 for r in sra_run_rows if r["gate1_verdict"] in ("QUARANTINE_CONTAMINATED", "QUARANTINE_MISLABELED"))
    n_cryptic = sum(1 for r in sra_run_rows if r["sra_trust_tier"] == "TIER3_CRYPTIC_STAGE2_BLEED")
    n_low_yield = sum(1 for r in sra_run_rows if r["gate1_verdict"] == "LOW_YIELD")
    n_pass = sum(1 for r in sra_run_rows if r["gate1_verdict"] == "PASS")

    summary: dict[str, Any] = {
        "engine": "backfillloop",
        "assembly": assembly,
        "order": order,
        "scientific_name": scientific_name,
        "tax_id": str(tax_id),
        "squint_version": squint_ver,
        "seed_mode": seed_mode,
        "murphy10": bool(murphy10),
        "adaptive_stop": bool(adaptive_stop),
        "stop_reason": stop_reason,
        "wall_s": round(time.time() - t0, 2),
        "pool_size": len(pool),
        "n_target_sentinels": n_target_sentinels,
        "n_targets": len(sorted_gids),
        "n_probed_runs": len(sra_run_rows),
        "n_pass_runs": n_pass,
        "n_quarantined_runs": n_quar,
        "n_cryptic_bleed_runs": n_cryptic,
        "n_low_yield_runs": n_low_yield,
        "total_streamed_bytes": int(total_streamed_bytes),
        "total_streamed_mb": round(total_streamed_bytes / 1e6, 2),
        "n_accepted_patches": len(prov_rows),
        "accepted_by_tier": dict(accepted_by_tier),
        "total_net_gain_nt": total_gain_nt,
        "polish_consensus": bool(polish_consensus),
        "min_ka_unanchored": float(min_ka_unanchored),
        "n_multi_run_corroborated_patches": sum(1 for r in prov_rows if int(r.get("n_corroborating_runs") or 0) >= 2),
        "total_multi_run_covered_nt": int(sum(int(r.get("multi_run_covered_nt") or 0) for r in prov_rows)),
        "total_polished_nt": int(sum(int(r.get("n_polished_nt") or 0) for r in prov_rows)),
        "hit_tier_counts": dict(global_tier_counts),
        "n_stage2_contam_hits": len(sra_contam_hit_rows),
        "fs_loci_counts": dict(fs_locus_summary),
    }

    write_json(state_path / STATE_META, summary)
    write_json(state_path / "summary.json", summary)

    # Optional explicit outputs
    if out_patched_fa:
        Path(out_patched_fa).parent.mkdir(parents=True, exist_ok=True)
        if str(out_patched_fa).endswith(".zst"):
            write_zst_text(out_patched_fa, accepted_fa_content)
        else:
            Path(out_patched_fa).write_text(accepted_fa_content, encoding="utf-8")
    if out_provenance_tsv:
        p_out = Path(out_provenance_tsv)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        if str(p_out).endswith(".zst"):
            write_zst_text(p_out, prov_df.to_csv(sep="\t", index=False))
        else:
            prov_df.to_csv(p_out, sep="\t", index=False)
    if out_frameshifts_tsv:
        f_out = Path(out_frameshifts_tsv)
        f_out.parent.mkdir(parents=True, exist_ok=True)
        if str(f_out).endswith(".zst"):
            write_zst_text(f_out, fs_df.to_csv(sep="\t", index=False))
        else:
            fs_df.to_csv(f_out, sep="\t", index=False)
    if out_sra_runs_tsv:
        Path(out_sra_runs_tsv).parent.mkdir(parents=True, exist_ok=True)
        sra_runs_df.to_csv(out_sra_runs_tsv, sep="\t", index=False)
    if out_contam_hits_tsv:
        Path(out_contam_hits_tsv).parent.mkdir(parents=True, exist_ok=True)
        sra_contam_df.to_csv(out_contam_hits_tsv, sep="\t", index=False)
    if out_summary_json:
        write_json(out_summary_json, summary)
    if out_report:
        _build_html_report(summary, sra_runs_df, wave_df, out_report)

    if state_archive:
        pack_state(state_path, state_archive)

    return summary

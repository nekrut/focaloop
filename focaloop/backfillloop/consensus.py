"""Run-aware, frame-preserving multi-contig codon consensus polishing for BackfillLoop.

Implements the exact invariants specified in SQUINT v0.2.5:
  1. Immutable native host DNA: bases that were A/C/G/T in `orig_seq` are NEVER altered,
     and restored onto variable-length or upgraded scaffolds strictly via colinear,
     codon-phase (`d % 3 == 0`), high-identity (`>= 0.96`), atomic stop-safe block
     projection (zero extrapolation past frameshift scars and zero `!diag_ok` splitting).
  2. Complete codon-triplet sense voting: avoids synthesizing internal stop codons from
     incompatible single-base majorities (e.g., TAC + AAG -> TAG).
  3. Run-aware `ln(1 + ka)` weighting: takes max-`ka` vote per SRA run per codon so
     redundant unitigs from one deep library cannot outvote multiple independent runs.
  4. Intra-run high-`ka` deep override: lets a much deeper partial contig (`ka >= 3x`,
     `ka >= 25`) fix a low-depth (`ka < 15`) single-run bridge error.
  5. Lossless 5-letter per-codon RLE confidence track (`N`, `U`, `L`, `S`, `M`) persisted
     in state archives with zero digit collision.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

STOP_CODONS = frozenset({"TAA", "TAG", "TGA"})
VALID_BASES = frozenset({"A", "C", "G", "T"})
SUPPORT_RLE_CODES = frozenset({"N", "U", "L", "S", "M"})
_RLE_FULL_RE = re.compile(r"^(?:[NULSM]\d+)*$")
_RLE_TOKEN_RE = re.compile(r"([NULSM])(\d+)")


def extract_run_accession(query_id: str, fallback: str = "") -> str:
    """Extract SRA/ENA run accession prefix before trailing '_<id>' or '.<id>' (e.g. 'SRR123_45' -> 'SRR123')."""
    qid = str(query_id or "").strip()
    if not qid:
        return str(fallback or "UNKNOWN")
    tok = qid.split()[0]
    if "_" in tok:
        head, tail = tok.rsplit("_", 1)
        if head and tail.isdigit():
            return head
        first = tok.split("_", 1)[0]
        if first:
            return first
    if "." in tok:
        head, tail = tok.rsplit(".", 1)
        if head and tail.isdigit():
            return head
    return tok or str(fallback or "UNKNOWN")


def rle_encode(chars: Sequence[str]) -> str:
    """Compact lossless run-length encoding for 5-letter `{N, U, L, S, M}` codon tracks."""
    if not chars:
        return ""
    out: list[str] = []
    cur = chars[0]
    cnt = 1
    for ch in chars[1:]:
        if ch == cur:
            cnt += 1
        else:
            out.append(f"{cur}{cnt}")
            cur = ch
            cnt = 1
    out.append(f"{cur}{cnt}")
    return "".join(out)


def parse_support_rle(rle: str) -> list[tuple[str, int]]:
    """Losslessly decode a 5-letter `{N, U, L, S, M}` `support_rle` string into `(code, count)` runs."""
    s = str(rle or "").strip()
    if not s:
        return []
    if not _RLE_FULL_RE.fullmatch(s):
        raise ValueError(f"Invalid support_rle string (expected ^[NULSM]\\d+$ runs): {rle!r}")
    return [(code, int(cnt)) for code, cnt in _RLE_TOKEN_RE.findall(s)]


def _count_internal_stops(seq: str) -> int:
    n = len(seq) // 3
    if n < 2:
        return 0
    return sum(1 for i in range(0, (n - 1) * 3, 3) if seq[i : i + 3] in STOP_CODONS)


def _restore_and_mask_native_dna(
    orig_seq: str,
    scaffold_seq: str,
    *,
    restore_bases: bool = True,
    kmer_size: int = 15,
    max_anchor_gap: int = 45,
    min_block_nt: int = 18,
) -> tuple[str, list[bool]]:
    """Project immutable native host genomic DNA onto `scaffold_seq` using strictly colinear,
    codon-phase (`d % 3 == 0`), high-identity (`>= 0.96`), atomic stop-safe blocks.

    Hard invariants:
      - Zero extrapolation before the first exact anchor or past the last exact anchor in a run.
      - Zero midpoint splitting or interpolation between runs on different diagonals (`d_1 != d_2`).
      - Zero non-mod-3 projection when `len(scaffold_seq) % 3 == 0`.
      - Atomic whole-block rollback if restoring native bases would increase internal stop codons.
    """
    n = len(scaffold_seq)
    if not orig_seq or n == 0:
        return scaffold_seq, [False] * n

    use_codon = (n % 3 == 0)
    scaf = list(scaffold_seq)
    mask = [False] * n
    orig_stops = _count_internal_stops(scaffold_seq)

    # Index exact k-mers on scaffold (capped at 16 occurrences to skip low-complexity repeats)
    k = min(kmer_size, min_block_nt)
    scaf_kpos: dict[str, list[int]] = defaultdict(list)
    for pos in range(0, max(0, n - k + 1)):
        km = scaffold_seq[pos : pos + k]
        if "N" not in km and all(b in VALID_BASES for b in km):
            locs = scaf_kpos[km]
            if len(locs) <= 16:
                locs.append(pos)

    # Collect candidate atomic colinear blocks: (blen, eq, abs_d, x0, x1, y0, y1)
    candidates: list[tuple[int, int, int, int, int, int, int]] = []
    orig_len = len(orig_seq)
    x = 0
    while x < orig_len:
        if orig_seq[x] not in VALID_BASES:
            x += 1
            continue
        seg_s = x
        while x < orig_len and orig_seq[x] in VALID_BASES:
            x += 1
        seg_e = x
        if seg_e - seg_s < min_block_nt:
            continue

        # Collect exact anchor pairs `(ax, d)` sorted by `(d, ax)`
        anchors_by_diag: dict[int, list[int]] = defaultdict(list)
        if seg_e - seg_s >= k:
            for ax in range(seg_s, seg_e - k + 1):
                km = orig_seq[ax : ax + k]
                locs = scaf_kpos.get(km)
                if not locs or len(locs) > 16:
                    continue
                for ay in locs:
                    d = ay - ax
                    if use_codon and (d % 3 != 0):
                        continue
                    anchors_by_diag[d].append(ax)

        for d, ax_list in anchors_by_diag.items():
            ax_list.sort()
            # Partition into maximal contiguous colinear runs with step gap <= max_anchor_gap
            run_s = ax_list[0]
            run_e = ax_list[0] + k
            for ax_cur in ax_list[1:]:
                if ax_cur - (run_e - k) <= max_anchor_gap:
                    run_e = max(run_e, ax_cur + k)
                else:
                    _eval_colinear_run(
                        orig_seq, scaffold_seq, seg_s, seg_e, run_s, run_e, d,
                        use_codon, min_block_nt, candidates,
                    )
                    run_s = ax_cur
                    run_e = ax_cur + k
            _eval_colinear_run(
                orig_seq, scaffold_seq, seg_s, seg_e, run_s, run_e, d,
                use_codon, min_block_nt, candidates,
            )

    # Apply longest / highest-identity / smallest-|d| non-overlapping colinear blocks atomically.
    # Both `mask` (scaffold coordinates) AND `orig_used` (host genomic coordinates) are 1-to-1
    # so a tandem-repeat host segment can NEVER stamp itself across an 'N' gap or duplicate copy!
    orig_used = [False] * orig_len
    candidates.sort(key=lambda r: (-r[0], -r[1], r[2], r[5], r[3]))
    for blen, _, _, x0, x1, y0, y1 in candidates:
        if any(mask[y0:y1]) or any(orig_used[x0:x1]):
            continue
        if restore_bases:
            prev_block = scaf[y0:y1]
            orig_block = list(orig_seq[x0:x1])
            if prev_block != orig_block:
                scaf[y0:y1] = orig_block
                if use_codon and _count_internal_stops("".join(scaf)) > orig_stops:
                    scaf[y0:y1] = prev_block
                    continue
        else:
            # Non-destructive mask-only mode requires exact equality with scaffold
            if scaf[y0:y1] != list(orig_seq[x0:x1]):
                continue
        for pos in range(y0, y1):
            mask[pos] = True
        for opos in range(x0, x1):
            orig_used[opos] = True

    return "".join(scaf), mask


def _eval_colinear_run(
    orig_seq: str,
    scaffold_seq: str,
    seg_s: int,
    seg_e: int,
    run_s: int,
    run_e: int,
    d: int,
    use_codon: bool,
    min_block_nt: int,
    out_candidates: list[tuple[int, int, int, int, int, int, int]],
) -> None:
    x0 = max(seg_s, run_s)
    x1 = min(seg_e, run_e)
    n = len(scaffold_seq)
    y0 = x0 + d
    y1 = x1 + d
    if y0 < 0:
        shift = -y0
        x0 += shift
        y0 = 0
    if y1 > n:
        shift = y1 - n
        x1 -= shift
        y1 = n
    if use_codon:
        rem0 = y0 % 3
        if rem0:
            adj = 3 - rem0
            x0 += adj
            y0 += adj
        rem1 = y1 % 3
        if rem1:
            x1 -= rem1
            y1 -= rem1
    blen = x1 - x0
    if blen < min_block_nt or y1 <= y0:
        return
    # Require all scaffold bases in [y0..y1) to be valid ACGT and gapless id >= 0.96
    mm = 0
    max_mm = (blen * 4 + 80) // 100
    for i in range(blen):
        sb = scaffold_seq[y0 + i]
        if sb not in VALID_BASES:
            return
        if orig_seq[x0 + i] != sb:
            mm += 1
            if mm > max_mm:
                return
    out_candidates.append((blen, blen - mm, abs(d), x0, x1, y0, y1))


@dataclass(frozen=True)
class ConsensusResult:
    polished_seq: str
    n_corroborating_runs: int
    n_corroborating_contigs: int
    multi_run_covered_nt: int
    multi_run_frac: float
    n_polished_nt: int
    mean_rescued_ka: float
    support_rle: str


class CodonConsensusAccumulator:
    """Accumulates qualifying ORF hits across intra-wave contigs and cross-wave SRA runs."""

    def __init__(
        self,
        orig_seq: str,
        *,
        max_hits: int = 128,
        min_ka_high_tier: float = 10.0,
        min_overlap_nt: int = 45,
        min_local_identity: float = 0.97,
    ) -> None:
        self.orig_seq = (orig_seq or "").upper()
        self.scaffold_seq = self.orig_seq
        self.max_hits = max(4, int(max_hits))
        self.min_ka_high_tier = float(min_ka_high_tier)
        self.min_overlap_nt = int(min_overlap_nt)
        self.min_local_identity = float(min_local_identity)
        # Stored entries keyed by (run_acc, query_id) -> (run_acc, query_id, ka, orf_nt)
        self._hits: dict[tuple[str, str], tuple[str, str, float, str]] = {}

    def update_scaffold(self, new_seq: str) -> None:
        self.scaffold_seq = (new_seq or "").upper()

    def _add_hit_record(self, run_acc: str, query_id: str, ka: float, orf_nt: str) -> None:
        seq = (orf_nt or "").upper()
        if len(seq) < self.min_overlap_nt:
            return
        key = (run_acc, query_id)
        prev = self._hits.get(key)
        if prev is None or ka > prev[2] or (ka == prev[2] and len(seq) > len(prev[3])):
            self._hits[key] = (run_acc, query_id, float(ka), seq)
        if len(self._hits) > self.max_hits:
            # Keep diverse high-ka hits (prefer keeping at least 1 hit per distinct run)
            by_run: dict[str, list[tuple[str, str, float, str]]] = defaultdict(list)
            for rec in self._hits.values():
                by_run[rec[0]].append(rec)
            keep: list[tuple[str, str, float, str]] = []
            extras: list[tuple[str, str, float, str]] = []
            for r_list in by_run.values():
                r_list.sort(key=lambda r: (-r[2], -len(r[3]), r[1]))
                keep.append(r_list[0])
                extras.extend(r_list[1:])
            keep.sort(key=lambda r: (-r[2], -len(r[3]), r[1]))
            extras.sort(key=lambda r: (-r[2], -len(r[3]), r[1]))
            trimmed = (keep + extras)[: self.max_hits]
            self._hits = {(r[0], r[1]): r for r in trimmed}

    def ingest_hits(
        self,
        hits: Sequence[Mapping[str, Any]],
        *,
        default_run_acc: str = "",
        min_margin: float = 10.0,
        min_ka_unanchored: float = 0.0,
    ) -> int:
        added = 0
        for h in hits:
            tier = str(h.get("tier") or "")
            if tier not in ("rescued_anchored", "rescued_guide_only"):
                continue
            if float(h.get("mdl_margin_nats") or 0.0) < min_margin:
                continue
            ka = float(h.get("ka") or 0.0)
            if tier == "rescued_guide_only" and min_ka_unanchored > 0.0 and ka < min_ka_unanchored:
                continue
            orf = h.get("orf") or {}
            if int(orf.get("internal_stops") or 0) != 0:
                continue
            orf_nt = str(orf.get("seq_nt") or "")
            if len(orf_nt) < self.min_overlap_nt:
                continue
            qid = str(h.get("query_id") or "")
            run_acc = extract_run_accession(qid, fallback=default_run_acc)
            self._add_hit_record(run_acc, qid, ka, orf_nt)
            added += 1
        return added

    def polish_and_summarize(
        self,
        polish_enabled: bool = True,
        *,
        fallback_run_acc: str = "",
    ) -> ConsensusResult:
        raw_scaf = self.scaffold_seq
        n = len(raw_scaf)
        if n == 0 or n % 3 != 0:
            return ConsensusResult(
                polished_seq=raw_scaf,
                n_corroborating_runs=0,
                n_corroborating_contigs=0,
                multi_run_covered_nt=0,
                multi_run_frac=0.0,
                n_polished_nt=0,
                mean_rescued_ka=0.0,
                support_rle="",
            )

        # Strictly restore & lock immutable native host genomic DNA via colinear codon-phase blocks
        scaf, native_mask = _restore_and_mask_native_dna(
            self.orig_seq,
            raw_scaf,
            restore_bases=polish_enabled,
        )
        n_cod = n // 3

        # Build codon-strided exact 15-mer index on scaffold
        k15_pos: dict[str, int] = {}
        for pos in range(0, n - 14, 3):
            km = scaf[pos : pos + 15]
            if "N" not in km and km not in k15_pos:
                k15_pos[km] = pos

        # Map each qualifying hit onto the scaffold via in-frame gapless diagonal voting
        # per_codon_run[k][run_acc] = (max_ka, codon_of_max_ka)
        # per_codon_intra[k][codon] = max_ka
        per_codon_run: list[dict[str, tuple[float, str]]] = [{} for _ in range(n_cod)]
        per_codon_intra: list[dict[str, float]] = [{} for _ in range(n_cod)]
        mapped_runs: set[str] = set()
        mapped_contigs: set[tuple[str, str]] = set()

        for run_acc, qid, ka, orf_nt in self._hits.values():
            diag_counts: Counter[int] = Counter()
            for qpos in range(0, len(orf_nt) - 14, 3):
                tpos = k15_pos.get(orf_nt[qpos : qpos + 15])
                if tpos is not None:
                    d = tpos - qpos
                    if d % 3 == 0:
                        diag_counts[d] += 1
            if not diag_counts:
                continue
            best_d, n_kmer_hits = diag_counts.most_common(1)[0]
            min_hits_req = 2 if len(orf_nt) < 60 else 3
            if n_kmer_hits < min_hits_req:
                continue
            q0 = max(0, -best_d)
            q1 = min(len(orf_nt), n - best_d)
            ov_len = q1 - q0
            if ov_len < self.min_overlap_nt:
                continue
            # Require high local identity against scaffold on overlapping non-N bases
            cmp_n = 0
            eq_n = 0
            for qp in range(q0, q1):
                tb = scaf[qp + best_d]
                qb = orf_nt[qp]
                if tb in VALID_BASES and qb in VALID_BASES:
                    cmp_n += 1
                    if tb == qb:
                        eq_n += 1
            id_req = 0.98 if n_kmer_hits == 2 else self.min_local_identity
            if cmp_n < self.min_overlap_nt or (eq_n / float(cmp_n)) < id_req:
                continue

            # Align to complete codon boundaries inside `[q0 + best_d, q1 + best_d)`
            t_start = q0 + best_d
            t_end = q1 + best_d
            c_start = (t_start + 2) // 3
            c_end = t_end // 3
            if c_end <= c_start:
                continue

            hit_used = False
            for k in range(c_start, c_end):
                tp = k * 3
                qp = tp - best_d
                cand_cod = orf_nt[qp : qp + 3]
                if len(cand_cod) != 3 or any(b not in VALID_BASES for b in cand_cod):
                    continue
                if k + 1 < n_cod and cand_cod in STOP_CODONS:
                    continue
                # Enforce immutable native bases on partial boundary codons
                if any(native_mask[tp + o] and cand_cod[o] != scaf[tp + o] for o in range(3)):
                    continue
                hit_used = True
                prev_r = per_codon_run[k].get(run_acc)
                if prev_r is None or ka > prev_r[0]:
                    per_codon_run[k][run_acc] = (ka, cand_cod)
                prev_i = per_codon_intra[k].get(cand_cod)
                if prev_i is None or ka > prev_i:
                    per_codon_intra[k][cand_cod] = ka

            if hit_used:
                mapped_runs.add(run_acc)
                mapped_contigs.add((run_acc, qid))

        polished = list(scaf)
        rle_chars: list[str] = []
        rescued_codons = 0
        multi_run_codons = 0
        rescued_ka_sum = 0.0
        rescued_ka_n = 0
        n_polished_nt = sum(1 for a, b in zip(raw_scaf, scaf) if a != b)

        for k in range(n_cod):
            tp = k * 3
            cur_cod = scaf[tp : tp + 3]
            if all(native_mask[tp + o] for o in range(3)):
                rle_chars.append("N")
                continue
            if "N" in cur_cod:
                rle_chars.append("U")
                continue

            rescued_codons += 1
            rv = per_codon_run[k]
            iv = per_codon_intra[k]
            chosen_cod = cur_cod

            if polish_enabled and rv:
                if len(rv) >= 2:
                    # Case A: cross-run ln(1 + ka)-weighted complete-codon voting
                    scores: dict[str, float] = defaultdict(float)
                    for rka, rcod in rv.values():
                        scores[rcod] += math.log1p(max(rka, 1.0))
                    cur_score = scores.get(cur_cod, 0.0)
                    best_cod, best_score = max(scores.items(), key=lambda kv: (kv[1], kv[0] == cur_cod))
                    if best_cod != cur_cod and best_score > cur_score + 1e-9:
                        chosen_cod = best_cod
                elif len(iv) >= 2:
                    # Case B: intra-run deep partial override over a low-ka single-run bridge
                    ka_scaf = iv.get(cur_cod, 0.0)
                    best_cod, ka_alt = max(iv.items(), key=lambda kv: kv[1])
                    if (
                        best_cod != cur_cod
                        and ka_scaf < 15.0
                        and ka_alt >= 25.0
                        and ka_alt >= 3.0 * max(ka_scaf, 1.0)
                    ):
                        chosen_cod = best_cod

            if chosen_cod != cur_cod:
                for o in range(3):
                    if not native_mask[tp + o] and polished[tp + o] != chosen_cod[o]:
                        polished[tp + o] = chosen_cod[o]
                        n_polished_nt += 1

            # Track lossless 5-letter support code for the final chosen codon
            agree_runs = [rka for rka, rcod in rv.values() if rcod == chosen_cod]
            if len(agree_runs) >= 2:
                rle_chars.append("M")
                multi_run_codons += 1
                rescued_ka_sum += max(agree_runs)
                rescued_ka_n += 1
            elif len(agree_runs) == 1:
                mka = agree_runs[0]
                rle_chars.append("S" if mka >= self.min_ka_high_tier else "L")
                rescued_ka_sum += mka
                rescued_ka_n += 1
            else:
                rle_chars.append("L")

        out_seq = "".join(polished)
        # Hard safety check: if any unexpected internal stop appeared, fall back to unpolished raw scaffold
        if len(out_seq) != n or _count_internal_stops(out_seq) > _count_internal_stops(raw_scaf):
            out_seq = raw_scaf
            n_polished_nt = 0

        n_runs_out = len(mapped_runs)
        n_contigs_out = len(mapped_contigs)
        if rescued_codons > 0 and n_runs_out == 0 and fallback_run_acc:
            n_runs_out = 1
            n_contigs_out = max(1, n_contigs_out)

        multi_run_nt = multi_run_codons * 3
        rescued_nt = rescued_codons * 3
        return ConsensusResult(
            polished_seq=out_seq,
            n_corroborating_runs=n_runs_out,
            n_corroborating_contigs=n_contigs_out,
            multi_run_covered_nt=multi_run_nt,
            multi_run_frac=round(multi_run_nt / float(rescued_nt), 4) if rescued_nt > 0 else 0.0,
            n_polished_nt=n_polished_nt,
            mean_rescued_ka=round(rescued_ka_sum / float(rescued_ka_n), 2) if rescued_ka_n > 0 else 0.0,
            support_rle=rle_encode(rle_chars),
        )

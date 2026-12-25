"""Run-aware, frame-preserving multi-contig codon consensus polishing for BackfillLoop.

Implements the exact invariants specified in SQUINT v0.2.4:
  1. Immutable native host DNA: bases that were A/C/G/T in `orig_seq` are NEVER altered.
  2. Complete codon-triplet sense voting: avoids synthesizing internal stop codons from
     incompatible single-base majorities (e.g., TAC + AAG -> TAG).
  3. Run-aware `ln(1 + ka)` weighting: takes max-`ka` vote per SRA run per codon so
     redundant unitigs from one deep library cannot outvote multiple independent runs.
  4. Intra-run high-`ka` deep override: lets a much deeper partial contig (`ka >= 3x`,
     `ka >= 25`) fix a low-depth (`ka < 15`) single-run bridge error.
  5. Per-codon RLE confidence track (`N`, `U`, `1`, `2`, `M`) persisted in state archives.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

STOP_CODONS = frozenset({"TAA", "TAG", "TGA"})
VALID_BASES = frozenset({"A", "C", "G", "T"})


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
    """Compact run-length encoding for per-codon confidence tracks (e.g. 'N40M60N80')."""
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


def _count_internal_stops(seq: str) -> int:
    n = len(seq) // 3
    if n < 2:
        return 0
    return sum(1 for i in range(0, (n - 1) * 3, 3) if seq[i : i + 3] in STOP_CODONS)


def _align_native_mask(orig_seq: str, scaffold_seq: str) -> list[bool]:
    """Return boolean mask `True` where `scaffold_seq[i]` is immutable native host DNA."""
    n = len(scaffold_seq)
    if not orig_seq:
        return [False] * n
    if len(orig_seq) == n:
        return [ch in VALID_BASES for ch in orig_seq]
    # Variable-length exon splice or 5'/3' extension: lock longest matching prefix & suffix
    # plus any exact interior anchor segments (`>= 18 nt`) that contain no 'N'.
    mask = [False] * n
    min_l = min(len(orig_seq), n)
    pref = 0
    while pref < min_l and (orig_seq[pref] == scaffold_seq[pref] or orig_seq[pref] == "N"):
        if orig_seq[pref] in VALID_BASES and orig_seq[pref] == scaffold_seq[pref]:
            mask[pref] = True
        pref += 1
    suf = 0
    while suf < min_l - pref:
        oi = len(orig_seq) - 1 - suf
        si = n - 1 - suf
        if orig_seq[oi] == scaffold_seq[si] or orig_seq[oi] == "N":
            if orig_seq[oi] in VALID_BASES and orig_seq[oi] == scaffold_seq[si]:
                mask[si] = True
            suf += 1
        else:
            break
    # Anchor any interior native blocks of >= 18 nt if variable-length splice occurred mid-gene
    if pref + suf < min_l:
        k_pos: dict[str, int] = {}
        for pos in range(pref, max(pref, n - suf - 17), 3):
            km = scaffold_seq[pos : pos + 18]
            if "N" not in km and km not in k_pos:
                k_pos[km] = pos
        i = pref
        end_o = len(orig_seq) - suf - 17
        while i < end_o:
            km = orig_seq[i : i + 18]
            if "N" not in km and km in k_pos:
                sp = k_pos[km]
                j = 0
                while i + j < len(orig_seq) - suf and sp + j < n - suf:
                    if orig_seq[i + j] in VALID_BASES and orig_seq[i + j] == scaffold_seq[sp + j]:
                        mask[sp + j] = True
                        j += 1
                    else:
                        break
                i += max(18, j)
            else:
                i += 1
    return mask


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
        max_hits: int = 32,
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

    def polish_and_summarize(self, polish_enabled: bool = True) -> ConsensusResult:
        scaf = self.scaffold_seq
        n = len(scaf)
        if n == 0 or n % 3 != 0:
            return ConsensusResult(
                polished_seq=scaf,
                n_corroborating_runs=0,
                n_corroborating_contigs=0,
                multi_run_covered_nt=0,
                multi_run_frac=0.0,
                n_polished_nt=0,
                mean_rescued_ka=0.0,
                support_rle="",
            )

        native_mask = _align_native_mask(self.orig_seq, scaf)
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
        n_polished_nt = 0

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
                # Re-verify native bases on partial boundary codon are untouched
                for o in range(3):
                    if not native_mask[tp + o] and polished[tp + o] != chosen_cod[o]:
                        polished[tp + o] = chosen_cod[o]
                        n_polished_nt += 1

            # Track support code for the final chosen codon
            agree_runs = [rka for rka, rcod in rv.values() if rcod == chosen_cod]
            if len(agree_runs) >= 2:
                rle_chars.append("M")
                multi_run_codons += 1
                rescued_ka_sum += max(agree_runs)
                rescued_ka_n += 1
            elif len(agree_runs) == 1:
                mka = agree_runs[0]
                rle_chars.append("2" if mka >= self.min_ka_high_tier else "1")
                rescued_ka_sum += mka
                rescued_ka_n += 1
            else:
                rle_chars.append("1")

        out_seq = "".join(polished)
        # Hard safety check: if any unexpected internal stop appeared, fall back to unpolished scaffold
        if len(out_seq) != n or _count_internal_stops(out_seq) > _count_internal_stops(scaf):
            out_seq = scaf
            n_polished_nt = 0

        multi_run_nt = multi_run_codons * 3
        rescued_nt = rescued_codons * 3
        return ConsensusResult(
            polished_seq=out_seq,
            n_corroborating_runs=len(mapped_runs),
            n_corroborating_contigs=len(mapped_contigs),
            multi_run_covered_nt=multi_run_nt,
            multi_run_frac=round(multi_run_nt / float(rescued_nt), 4) if rescued_nt > 0 else 0.0,
            n_polished_nt=n_polished_nt,
            mean_rescued_ka=round(rescued_ka_sum / float(rescued_ka_n), 2) if rescued_ka_n > 0 else 0.0,
            support_rle=rle_encode(rle_chars),
        )

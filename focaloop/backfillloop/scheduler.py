"""ENA BioSample/BioProject tissue metadata discovery and adaptive bandit scheduler."""

from __future__ import annotations

import csv
import io
import re
import time
import urllib.parse
from typing import Any, Mapping, Sequence

from .. import __version__
from ..logan import _ipv4_session, is_insdc_run, logan_contigs_url, probe_logan_runs
from ..runners_expression import _request_ssrf_safe

ENA_SEARCH_URL = "https://www.ebi.ac.uk/ena/portal/api/search"
ENA_FIELDS = (
    "run_accession,study_accession,sample_accession,sample_title,"
    "tissue_type,dev_stage,sex,base_count"
)

_TISSUE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "gonad_reproductive",
        re.compile(
            r"\b(?:testis\b|testes\b|testicular\b|ovary\b|ovaries\b|ovarian\b|"
            r"sperm\w*|gonad\w*|epididym\w*|prostate\b|prostatic\b|"
            r"uterus\b|uterine\b|endometr\w*|mammary\b|milk\b)",
            re.I,
        ),
    ),
    (
        "placenta_embryo",
        re.compile(
            r"\b(?:placenta\w*|trophoblast\w*|embryo\w*|fetal\b|foetal\b|"
            r"fetus\b|foetus\b|blastocyst\w*|amni(?:on|otic|o)\w*|"
            r"chorion\w*|umbilical\b|neonat\w*)",
            re.I,
        ),
    ),
    (
        "neural_brain",
        re.compile(
            r"\b(?:brain\w*|cortex\b|cortical\b|cerebell\w*|cerebr\w*|"
            r"hippocamp\w*|hypothalam\w*|striat\w*|amygdal\w*|neuron\w*|"
            r"neural\b|pituitary\b|spinal\b|retina\w*|eye\b|eyes\b|"
            r"cochlea\w*|olfact\w*|glia\w*|nerve\w*)",
            re.I,
        ),
    ),
    (
        "immune_blood",
        re.compile(
            r"\b(?:blood\b|pbmc\w*|wbc\b|leukocyt\w*|lymphocyt\w*|"
            r"spleen\b|splenic\b|splenocyt\w*|thymus\b|thymic\b|thymocyt\w*|"
            r"marrow\b|lymph\b|lymphoid\b|lymphatic\b|macrophag\w*|monocyt\w*|"
            r"t[-_ ]?cell\w*|b[-_ ]?cell\w*|immune\b|plasma\b|serum\b)",
            re.I,
        ),
    ),
    (
        "viscera_metabolic",
        re.compile(
            r"\b(?:liver\b|hepat\w*|kidney\w*|renal\b|lung\w*|pulmon\w*|"
            r"heart\b|cardiac\b|ventricl\w*|atria\b|atrial\b|atrium\b|"
            r"gut\b|colon\b|colonic\b|intestin\w*|ileum\b|jejun\w*|duoden\w*|"
            r"stomach\b|gastric\b|pancrea\w*|adrenal\b|thyroid\b|"
            r"adipose\b|adipocyt\w*|fat\b|muscle\w*|skeletal\b|"
            r"bladder\b|gallbladder\b)",
            re.I,
        ),
    ),
    (
        "structural_cell",
        re.compile(
            r"\b(?:skin\b|dermis\b|dermal\b|epiderm\w*|fibroblast\w*|"
            r"stem[- ]?cell\w*|msc\b|ipsc\w*|cell[- ]?line\w*|cultured\b|"
            r"chondrocyt\w*|osteoblast\w*|bone\b|cartilage\b|feather\w*|"
            r"hair\b|fin\b|wing\b|tail\b|ear\b|tongue\b|lip\b|"
            r"salivary\b|oral\b|mucosa\w*)",
            re.I,
        ),
    ),
)


def classify_tissue_bucket(
    tissue_type: str = "",
    sample_title: str = "",
    dev_stage: str = "",
) -> str:
    text = " ".join(x for x in (tissue_type, sample_title, dev_stage) if x).strip()
    if not text:
        return "unspecified"
    for bucket, pat in _TISSUE_RULES:
        if pat.search(text):
            return bucket
    return "unspecified"


def classify_sex(raw_sex: str = "", sample_title: str = "") -> str:
    s = str(raw_sex or "").strip().lower()
    if s in ("male", "m", "boar", "bull", "stallion", "ram", "buck"):
        return "male"
    if s in ("female", "f", "sow", "cow", "mare", "ewe", "doe"):
        return "female"
    t = str(sample_title or "")
    if re.search(r"\b(?:testis\b|testes\b|testicular\b|prostate\b|prostatic\b|epididym\w*|sperm\w*)", t, re.I):
        return "male"
    if re.search(r"\b(?:ovary\b|ovaries\b|ovarian\b|uterus\b|uterine\b|endometr\w*|mammary\b|milk\b|female\b)", t, re.I):
        return "female"
    if re.search(r"\bmale\b", t, re.I):
        return "male"
    return "unknown"


def _parse_acc_num(acc: str) -> tuple[str, int]:
    m = re.match(r"([SED]RR)(\d+)", str(acc or "").upper())
    return (m.group(1), int(m.group(2))) if m else ("", 0)


def _sanitize_ena_binomial(scientific_name: str) -> str:
    """Strip quotes/control operators from `scientific_name` before ENA query interpolation."""
    cleaned = re.sub(r'["\\\r\n\t;()]+', " ", str(scientific_name or "")).strip()
    toks = [re.sub(r"[^A-Za-z0-9._-]", "", tok) for tok in cleaned.split()]
    toks = [tok for tok in toks if tok]
    if len(toks) < 2:
        return ""
    return f"{toks[0]} {toks[1]}"


def _fetch_ena_rows(
    query_expr: str,
    limit: int = 80,
    timeout: float = 15.0,
    retries: int = 2,
) -> list[dict[str, str]]:
    params = {
        "result": "read_run",
        "query": query_expr,
        "fields": ENA_FIELDS,
        "limit": str(limit),
        "format": "tsv",
    }
    url = f"{ENA_SEARCH_URL}?{urllib.parse.urlencode(params)}"
    sess = _ipv4_session()
    sess.headers["User-Agent"] = f"focaloop-backfillloop/{__version__}"
    n_attempts = max(1, int(retries))
    for attempt in range(n_attempts):
        try:
            resp = _request_ssrf_safe(
                sess,
                "GET",
                url,
                disallow_loopback=False,
                strict_allowlist=False,
                timeout=timeout,
            )
            code = int(getattr(resp, "status_code", 0))
            if code == 200:
                body = (resp.text or "").strip()
                if not body:
                    return []
                lines = body.splitlines()
                if len(lines) < 2:
                    return []
                rdr = csv.DictReader(io.StringIO(resp.text), delimiter="\t")
                return [dict(r) for r in rdr if is_insdc_run(r.get("run_accession", ""))]
            if code in (400, 404):
                return []
            if (code == 429 or code >= 500) and attempt + 1 < n_attempts:
                retry_hdr = str((getattr(resp, "headers", None) or {}).get("Retry-After") or "").strip()
                try:
                    wait_s = min(10.0, max(0.25, float(retry_hdr)))
                except ValueError:
                    wait_s = 0.5 * (2**attempt)
                time.sleep(wait_s)
                continue
            return []
        except ValueError:
            raise
        except Exception:
            if attempt + 1 < n_attempts:
                time.sleep(0.5 * (2**attempt))
    return []


def _select_diverse_pool(candidates: list[dict[str, Any]], max_candidates: int) -> list[dict[str, Any]]:
    if len(candidates) <= max_candidates:
        return candidates

    def _size_tier(sz: int) -> int:
        mb = sz / (1024 * 1024)
        if 12 <= mb <= 160:
            return 2
        if 4 <= mb <= 250:
            return 1
        return 0

    chosen: list[dict[str, Any]] = []
    chosen_accs: set[str] = set()
    used_studies: set[str] = set()
    used_tissues: set[str] = set()
    has_male = False

    def _add(item: dict[str, Any]) -> None:
        nonlocal has_male
        acc = item["acc"]
        if acc in chosen_accs:
            return
        chosen.append(item)
        chosen_accs.add(acc)
        if item.get("study_accession"):
            used_studies.add(item["study_accession"])
        tb = item.get("tissue_bucket", "unspecified")
        if tb != "unspecified":
            used_tissues.add(tb)
        if item.get("sex") == "male":
            has_male = True

    # Always keep every seed run (sorted deterministically by acc)
    for item in sorted((c for c in candidates if c.get("is_seed")), key=lambda c: str(c["acc"])):
        _add(item)

    remaining = [c for c in candidates if c["acc"] not in chosen_accs]
    while len(chosen) < max_candidates and remaining:
        def _rank_key(it: dict[str, Any]) -> tuple[float, int, float, str]:
            sc = 0.0
            st = it.get("study_accession", "")
            tb = it.get("tissue_bucket", "unspecified")
            if st and st not in used_studies:
                sc += 3.0
            if tb != "unspecified" and tb not in used_tissues:
                sc += 2.5
            if not has_male and it.get("sex") == "male":
                sc += 1.5
            sz = int(it.get("logan_bytes", 0))
            mb = sz / (1024 * 1024)
            tier = _size_tier(sz)
            sc += float(tier) * 0.75
            # Accession spread tie-breaker against existing picks
            p1, n1 = _parse_acc_num(it["acc"])
            min_gap = min(
                (abs(n1 - _parse_acc_num(c["acc"])[1]) for c in chosen if _parse_acc_num(c["acc"])[0] == p1),
                default=10_000_000,
            )
            if min_gap >= 5000:
                sc += 1.0
            return (-sc, -tier, abs(mb - 55.0), str(it["acc"]))

        best = min(remaining, key=_rank_key)
        _add(best)
        remaining.remove(best)
    return chosen


def discover_species_logan_pool(
    scientific_name: str,
    tax_id: str = "",
    seed_runs: Sequence[Mapping[str, Any]] = (),
    max_candidates: int = 24,
    ena_timeout: float = 15.0,
    probe_workers: int = 8,
    min_bytes: int = 1_000_000,
    max_bytes: int = 350_000_000,
    enable_ena: bool = True,
) -> list[dict[str, Any]]:
    """Discover and probe tissue/BioProject-diverse Logan RNA-seq runs for one species."""
    by_acc: dict[str, dict[str, Any]] = {}
    for sr in seed_runs:
        acc = str(sr.get("acc") or sr.get("run_accession") or "").strip().upper()
        local_p = str(sr.get("local_path") or "").strip()
        if not is_insdc_run(acc) and not local_p:
            continue
        if not acc:
            continue
        entry: dict[str, Any] = {
            "acc": acc,
            "logan_url": str(sr.get("logan_url") or (logan_contigs_url(acc) if is_insdc_run(acc) else "")),
            "logan_bytes": int(sr.get("logan_bytes") or 0),
            "study_accession": str(sr.get("study_accession") or ""),
            "sample_accession": str(sr.get("sample_accession") or ""),
            "sample_title": str(sr.get("sample_title") or ""),
            "tissue_type": str(sr.get("tissue_type") or ""),
            "dev_stage": str(sr.get("dev_stage") or ""),
            "tissue_bucket": str(sr.get("tissue_bucket") or "unspecified"),
            "sex": str(sr.get("sex") or "unknown"),
            "base_count": int(sr.get("base_count") or 0),
            "is_seed": True,
            "metadata_source": str(sr.get("metadata_source") or "seed_manifest"),
        }
        if local_p:
            entry["local_path"] = local_p
        by_acc[acc] = entry

    ena_rows: list[dict[str, str]] = []
    if enable_ena:
        binom = _sanitize_ena_binomial(scientific_name)
        if binom:
            ena_rows = _fetch_ena_rows(
                f'scientific_name="{binom}*" AND library_strategy="RNA-Seq"',
                limit=80,
                timeout=ena_timeout,
            )
        if len(ena_rows) < 5 and str(tax_id or "").strip().isdigit():
            extra = _fetch_ena_rows(
                f'tax_tree({str(tax_id).strip()}) AND library_strategy="RNA-Seq"',
                limit=80,
                timeout=ena_timeout,
            )
            seen_ena = {r.get("run_accession", "").upper() for r in ena_rows}
            for er in extra:
                a = er.get("run_accession", "").upper()
                if a not in seen_ena:
                    ena_rows.append(er)
                    seen_ena.add(a)

        for r in ena_rows:
            acc = r["run_accession"].strip().upper()
            st = r.get("study_accession", "").strip()
            sa = r.get("sample_accession", "").strip()
            title = r.get("sample_title", "").strip()
            ttype = r.get("tissue_type", "").strip()
            dev = r.get("dev_stage", "").strip()
            bc_raw = r.get("base_count", "").strip()
            bc = int(bc_raw) if bc_raw.isdigit() else 0
            tb = classify_tissue_bucket(ttype, title, dev)
            sx = classify_sex(r.get("sex", ""), title)
            if acc in by_acc:
                cur = by_acc[acc]
                cur["study_accession"] = cur["study_accession"] or st
                cur["sample_accession"] = cur["sample_accession"] or sa
                cur["sample_title"] = cur["sample_title"] or title
                cur["tissue_type"] = cur["tissue_type"] or ttype
                cur["dev_stage"] = cur["dev_stage"] or dev
                cur["tissue_bucket"] = tb if tb != "unspecified" else cur["tissue_bucket"]
                cur["sex"] = sx if sx != "unknown" else cur["sex"]
                cur["base_count"] = cur["base_count"] or bc
                cur["metadata_source"] = "seed+ena"
            else:
                by_acc[acc] = {
                    "acc": acc,
                    "logan_url": logan_contigs_url(acc),
                    "logan_bytes": 0,
                    "study_accession": st,
                    "sample_accession": sa,
                    "sample_title": title,
                    "tissue_type": ttype,
                    "dev_stage": dev,
                    "tissue_bucket": tb,
                    "sex": sx,
                    "base_count": bc,
                    "is_seed": False,
                    "metadata_source": "ena",
                }

    # Probe Logan S3 HEAD only for remote entries lacking known byte size (capped to keep runtime polite)
    need_probe = [a for a, it in by_acc.items() if it["logan_bytes"] <= 0 and not it.get("local_path")]
    if len(need_probe) > 48:
        # Spread across distinct studies/tissues before probing S3
        seen_s: set[str] = set()
        seen_t: set[str] = set()
        prio: list[str] = []
        rest: list[str] = []
        for a in sorted(need_probe):
            it = by_acc[a]
            if (it["study_accession"] and it["study_accession"] not in seen_s) or (
                it["tissue_bucket"] != "unspecified" and it["tissue_bucket"] not in seen_t
            ):
                prio.append(a)
                if it["study_accession"]:
                    seen_s.add(it["study_accession"])
                if it["tissue_bucket"] != "unspecified":
                    seen_t.add(it["tissue_bucket"])
            else:
                rest.append(a)
        need_probe = (prio + rest)[:48]

    if need_probe:
        probe_res = probe_logan_runs(
            need_probe,
            kind="contigs",
            max_workers=probe_workers,
            timeout=8.0,
            retries=2,
        )
        probes = probe_res["probes"]
        for acc in need_probe:
            pr = probes.get(acc, {})
            if pr.get("available"):
                by_acc[acc]["logan_bytes"] = int(pr.get("content_length", 0))
                by_acc[acc]["logan_url"] = str(pr.get("url") or logan_contigs_url(acc))

    avail = [it for it in by_acc.values() if it["logan_bytes"] > 100 or bool(it.get("local_path"))]
    in_window = [it for it in avail if it["is_seed"] or (min_bytes <= it["logan_bytes"] <= max_bytes)]
    pool = in_window if in_window else avail
    return _select_diverse_pool(pool, max_candidates=max_candidates)


class TissueBioProjectBandit:
    """Online contextual bandit ranking unprobed RNA-seq runs by BioProject, tissue, and sex."""

    def __init__(self, runs: Sequence[Mapping[str, Any]]) -> None:
        self.runs: list[dict[str, Any]] = [dict(r) for r in runs]
        self.probed_accs: set[str] = set()
        self.pass_studies: set[str] = set()
        self.quarantined_studies: set[str] = set()
        self.pass_tissues: set[str] = set()
        self.pass_sexes: set[str] = set()

    def remaining(self) -> int:
        return sum(1 for r in self.runs if str(r.get("acc", "")).upper() not in self.probed_accs)

    def select_next_run(self) -> dict[str, Any] | None:
        unprobed = [r for r in self.runs if str(r.get("acc", "")).upper() not in self.probed_accs]
        if not unprobed:
            return None

        def _rank_key(r: Mapping[str, Any]) -> tuple[float, int, float, str]:
            sc = 0.0
            st = str(r.get("study_accession") or "")
            tb = str(r.get("tissue_bucket") or "unspecified")
            sx = str(r.get("sex") or "unknown")
            sz = int(r.get("logan_bytes") or 0)
            mb = sz / (1024 * 1024)
            if st:
                if st in self.quarantined_studies:
                    sc -= 4.0
                elif st not in self.pass_studies:
                    sc += 3.0
            if tb != "unspecified" and tb not in self.pass_tissues:
                sc += 2.5
            if sx == "male" and "male" not in self.pass_sexes:
                sc += 1.5
            if 12 <= mb <= 160:
                sc += 1.0
            elif 4 <= mb <= 250:
                sc += 0.5
            if r.get("is_seed"):
                sc += 0.5
            return (-sc, 0 if r.get("is_seed") else 1, abs(mb - 55.0), str(r.get("acc") or "").upper())

        return min(unprobed, key=_rank_key)

    def record_outcome(self, run: Mapping[str, Any], gate1_verdict: str, cryptic_bleed: bool = False) -> None:
        acc = str(run.get("acc") or "").upper()
        self.probed_accs.add(acc)
        st = str(run.get("study_accession") or "")
        tb = str(run.get("tissue_bucket") or "unspecified")
        sx = str(run.get("sex") or "unknown")
        if gate1_verdict in ("QUARANTINE_CONTAMINATED", "QUARANTINE_MISLABELED", "SEARCH_ERROR") or cryptic_bleed:
            if st:
                self.quarantined_studies.add(st)
        elif gate1_verdict == "PASS":
            if st:
                self.pass_studies.add(st)
            if tb != "unspecified":
                self.pass_tissues.add(tb)
            if sx in ("male", "female"):
                self.pass_sexes.add(sx)

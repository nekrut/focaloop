"""Shared helpers for the synthetic Logan-versus-raw tests.

* a vectorised paired-end read simulator with substitution errors,
* a unitig builder that reproduces the Logan unitig format (k=31, k-mers seen once are
  dropped, ``>ACC_i ka:f:<mean k-mer abundance>`` headers) using ``bcalm``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

_ENC = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _ENC[ord(_c)] = _i
    _ENC[ord(_c.lower())] = _i
_DEC = np.frombuffer(b"ACGT", dtype=np.uint8)


def encode(seq: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """ASCII sequence -> uint8 codes 0..3 (ambiguous bases are replaced by random bases)."""
    arr = _ENC[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    bad = arr > 3
    if bad.any():
        r = rng or np.random.default_rng(0)
        arr = arr.copy()
        arr[bad] = r.integers(0, 4, int(bad.sum()), dtype=np.uint8)
    return arr


def decode(codes: np.ndarray) -> str:
    return _DEC[codes].tobytes().decode("ascii")


class ReadWriter:
    """Writes paired FASTQ records from code matrices in fixed-width blocks."""

    def __init__(self, r1_path: Path, r2_path: Path) -> None:
        self.f1 = open(r1_path, "wb")
        self.f2 = open(r2_path, "wb")
        self.n = 0

    def write(self, m1: np.ndarray, m2: np.ndarray) -> None:
        n, rl = m1.shape
        ids = np.arange(self.n, self.n + n, dtype=np.int64)
        digits = ((ids[:, None] // (10 ** np.arange(9, -1, -1))) % 10 + 48).astype(np.uint8)
        for fh, mat in ((self.f1, m1), (self.f2, m2)):
            rec = np.empty((n, 2 + 10 + 1 + rl + 1 + 2 + rl + 1), dtype=np.uint8)
            c = 0
            rec[:, c] = ord("@"); rec[:, c + 1] = ord("r"); c += 2
            rec[:, c:c + 10] = digits; c += 10
            rec[:, c] = 10; c += 1
            rec[:, c:c + rl] = _DEC[mat]; c += rl
            rec[:, c] = 10; c += 1
            rec[:, c] = ord("+"); rec[:, c + 1] = 10; c += 2
            rec[:, c:c + rl] = ord("I"); c += rl
            rec[:, c] = 10
            fh.write(rec.tobytes())
        self.n += n

    def close(self) -> None:
        self.f1.close()
        self.f2.close()


def simulate_pairs(
    rng: np.random.Generator,
    concat: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    template_idx: np.ndarray,
    writer: ReadWriter,
    *,
    read_len: int = 100,
    frag_mean: float = 200.0,
    frag_sd: float = 25.0,
    err: float = 0.003,
    chunk: int = 400_000,
) -> None:
    """Simulate one unstranded read pair per entry of ``template_idx`` (index into offsets/lengths).

    Every template must be at least ``read_len`` long. Fragments are placed uniformly, the
    fragment strand is random, and each base is substituted with probability ``err``.
    """
    ar = np.arange(read_len)
    for lo in range(0, len(template_idx), chunk):
        t = template_idx[lo:lo + chunk]
        tl = lengths[t]
        flen = np.clip(np.rint(rng.normal(frag_mean, frag_sd, len(t))).astype(np.int64), read_len, tl)
        start = np.floor(rng.random(len(t)) * (tl - flen + 1)).astype(np.int64) + offsets[t]
        left = concat[start[:, None] + ar]
        right_fwd = concat[(start + flen - read_len)[:, None] + ar]
        right = 3 - right_fwd[:, ::-1]
        flip = rng.random(len(t)) < 0.5
        m1 = np.where(flip[:, None], right, left)
        m2 = np.where(flip[:, None], left, right)
        for m in (m1, m2):
            e = rng.random(m.shape) < err
            if e.any():
                m[e] = (m[e] + rng.integers(1, 4, int(e.sum()), dtype=np.uint8)) % 4
        writer.write(m1, m2)


_BCALM_LITE_C = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 31
#define MASK62 ((1ULL << 62) - 1ULL)
#define VIS_BIT (1U << 31)
#define CNT_MASK (VIS_BIT - 1U)

static const uint8_t ENC[256] = {
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
    4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
};
static const char DEC[4] = {'A', 'C', 'G', 'T'};

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}

static inline uint64_t rc31(uint64_t x) {
    uint64_t r = 0;
    for (int i = 0; i < K; i++) {
        r = (r << 2) | (3ULL - (x & 3ULL));
        x >>= 2;
    }
    return r & MASK62;
}

static inline uint64_t canon31(uint64_t x) {
    uint64_t r = rc31(x);
    return (x < r) ? x : r;
}

typedef struct { uint64_t key; uint32_t cnt; } Slot;
typedef struct { Slot *t; size_t cap, len; uint32_t min_ab; } KHT;

static void ht_init(KHT *h, size_t cap, uint32_t min_ab) {
    h->cap = cap; h->len = 0; h->min_ab = min_ab;
    h->t = (Slot *)calloc(cap, sizeof(Slot));
    if (!h->t) { fprintf(stderr, "OOM KHT\n"); exit(1); }
}

static void ht_grow(KHT *h) {
    KHT nh;
    ht_init(&nh, h->cap * 2, h->min_ab);
    size_t mask = nh.cap - 1;
    for (size_t i = 0; i < h->cap; i++) {
        if (!h->t[i].cnt) continue;
        size_t p = (size_t)mix64(h->t[i].key) & mask;
        while (nh.t[p].cnt) p = (p + 1) & mask;
        nh.t[p] = h->t[i];
        nh.len++;
    }
    free(h->t);
    *h = nh;
}

static inline void ht_inc(KHT *h, uint64_t ck) {
    if (h->len * 10 >= h->cap * 7) ht_grow(h);
    size_t mask = h->cap - 1;
    size_t p = (size_t)mix64(ck) & mask;
    while (h->t[p].cnt && h->t[p].key != ck) p = (p + 1) & mask;
    if (!h->t[p].cnt) {
        h->t[p].key = ck;
        h->t[p].cnt = 1;
        h->len++;
    } else if (h->t[p].cnt < CNT_MASK) {
        h->t[p].cnt++;
    }
}

static inline Slot *ht_find_solid(const KHT *h, uint64_t ck) {
    size_t mask = h->cap - 1;
    size_t p = (size_t)mix64(ck) & mask;
    while (h->t[p].cnt) {
        if (h->t[p].key == ck) {
            return ((h->t[p].cnt & CNT_MASK) >= h->min_ab) ? &h->t[p] : NULL;
        }
        p = (p + 1) & mask;
    }
    return NULL;
}

static inline int right_ext(const KHT *h, uint64_t x, uint64_t *out_y) {
    int deg = 0;
    uint64_t base = (x << 2) & MASK62;
    for (uint64_t b = 0; b < 4; b++) {
        uint64_t y = base | b;
        if (ht_find_solid(h, canon31(y))) { *out_y = y; deg++; }
    }
    return deg;
}

static inline int left_ext(const KHT *h, uint64_t x, uint64_t *out_y) {
    int deg = 0;
    uint64_t base = x >> 2;
    for (uint64_t b = 0; b < 4; b++) {
        uint64_t y = base | (b << 60);
        if (ht_find_solid(h, canon31(y))) { *out_y = y; deg++; }
    }
    return deg;
}

static inline int strict_right(const KHT *h, uint64_t x, uint64_t *out_y) {
    uint64_t y = 0, back = 0;
    if (right_ext(h, x, &y) != 1) return 0;
    if (canon31(y) == canon31(x)) return 0;
    if (left_ext(h, y, &back) != 1 || back != x) return 0;
    *out_y = y;
    return 1;
}

static inline int strict_left(const KHT *h, uint64_t x, uint64_t *out_y) {
    uint64_t y = 0, fwd = 0;
    if (left_ext(h, x, &y) != 1) return 0;
    if (canon31(y) == canon31(x)) return 0;
    if (right_ext(h, y, &fwd) != 1 || fwd != x) return 0;
    *out_y = y;
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: bcalm_lite31 <abundance_min> <acc> <out.fa> <fq1> [fq2...]\n");
        return 1;
    }
    uint32_t min_ab = (uint32_t)atoi(argv[1]);
    const char *acc = argv[2];
    const char *out_path = argv[3];

    KHT ht;
    ht_init(&ht, 1 << 20, min_ab);
    char *line = NULL;
    size_t cap = 0;

    for (int fi = 4; fi < argc; fi++) {
        const char *p = argv[fi];
        size_t plen = strlen(p);
        int is_gz = (plen > 3 && strcmp(p + plen - 3, ".gz") == 0);
        FILE *fp = NULL;
        char cmd[4096];
        if (is_gz) {
            snprintf(cmd, sizeof(cmd), "gzip -dc '%s'", p);
            fp = popen(cmd, "r");
        } else {
            fp = fopen(p, "r");
        }
        if (!fp) { perror("open fastq"); return 1; }
        int is_fq = -1;
        long long lno = 0;
        ssize_t nr;
        while ((nr = getline(&line, &cap, fp)) > 0) {
            if (is_fq < 0) is_fq = (line[0] == '@') ? 1 : 0;
            if (is_fq) {
                long long m = lno++ & 3LL;
                if (m != 1) continue;
            } else if (line[0] == '>') {
                continue;
            }
            uint64_t fwd = 0, rc = 0;
            int valid = 0;
            for (ssize_t i = 0; i < nr; i++) {
                uint8_t b = ENC[(uint8_t)line[i]];
                if (b > 3) {
                    if (line[i] != '\n' && line[i] != '\r') { valid = 0; fwd = 0; rc = 0; }
                    continue;
                }
                fwd = ((fwd << 2) | (uint64_t)b) & MASK62;
                rc = (rc >> 2) | ((uint64_t)(3U - b) << 60);
                if (++valid >= K) {
                    ht_inc(&ht, (fwd < rc) ? fwd : rc);
                }
            }
        }
        if (is_gz) pclose(fp); else fclose(fp);
    }
    free(line);

    FILE *out = fopen(out_path, "w");
    if (!out) { perror("open out"); return 1; }
    size_t seq_cap = 65536;
    char *seq = (char *)malloc(seq_cap);
    long long n_u = 0, tot_bp = 0;

    for (int pass = 0; pass < 2; pass++) {
        for (size_t i = 0; i < ht.cap; i++) {
            uint32_t raw_c = ht.t[i].cnt;
            if (!raw_c || (raw_c & VIS_BIT) || (raw_c & CNT_MASK) < min_ab) continue;
            uint64_t k0 = ht.t[i].key;
            uint64_t pl = 0, pr = 0;
            int hl = strict_left(&ht, k0, &pl);
            int hr = strict_right(&ht, k0, &pr);
            if (pass == 0 && hl && hr) continue;
            uint64_t cur = (!hl) ? k0 : rc31(k0);
            /* If both !hl and !hr, cur = k0 is canonical single-kmer or start */
            ht.t[i].cnt |= VIS_BIT;
            for (int b = 0; b < K; b++) {
                seq[b] = DEC[(cur >> (2 * (K - 1 - b))) & 3ULL];
            }
            size_t slen = K;
            double c_sum = (double)(raw_c & CNT_MASK);
            size_t n_km = 1;
            while (1) {
                uint64_t nxt = 0;
                if (!strict_right(&ht, cur, &nxt)) break;
                Slot *ns = ht_find_solid(&ht, canon31(nxt));
                if (!ns || (ns->cnt & VIS_BIT)) break;
                ns->cnt |= VIS_BIT;
                if (slen + 2 > seq_cap) {
                    seq_cap *= 2;
                    seq = (char *)realloc(seq, seq_cap);
                }
                seq[slen++] = DEC[nxt & 3ULL];
                c_sum += (double)(ns->cnt & CNT_MASK);
                n_km++;
                cur = nxt;
            }
            seq[slen] = '\0';
            fprintf(out, ">%s_%lld ka:f:%.1f\n%s\n", acc, n_u, c_sum / (double)n_km, seq);
            n_u++;
            tot_bp += (long long)slen;
        }
    }
    fclose(out);
    free(seq);
    free(ht.t);
    fprintf(stderr, "{\"n_unitigs\": %lld, \"unitig_bp\": %lld}\n", n_u, tot_bp);
    return 0;
}
"""


def _ensure_bcalm_lite_bin() -> Path:
    import hashlib
    h = hashlib.sha256(_BCALM_LITE_C.encode("utf-8")).hexdigest()[:12]
    bin_p = Path(f"/tmp/focaloop_bcalm_lite31_{os.getuid()}_{h}")
    if bin_p.is_file() and os.access(bin_p, os.X_OK):
        return bin_p
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("Neither bcalm nor a C compiler (gcc/cc/clang) is available to build synthetic unitigs")
    src_p = bin_p.with_suffix(".c")
    tmp_b = bin_p.with_suffix(".tmp")
    src_p.write_text(_BCALM_LITE_C, encoding="utf-8")
    subprocess.run([cc, "-O3", str(src_p), "-o", str(tmp_b)], check=True)
    os.replace(tmp_b, bin_p)
    src_p.unlink(missing_ok=True)
    return bin_p


def build_logan_unitigs(fastqs: list[Path], out_fa: Path, acc: str, *, threads: int = 2, abundance_min: int = 2) -> dict:
    """Build Logan-format unitigs (k=31, abundance filter, ``ka:f:`` mean abundance) from FASTQ files."""
    bcalm = shutil.which("bcalm")
    if not bcalm:
        lite_bin = _ensure_bcalm_lite_bin()
        out_fa.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [str(lite_bin), str(abundance_min), acc, str(out_fa), *[str(Path(f).resolve()) for f in fastqs]],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not out_fa.is_file():
            raise RuntimeError(f"bcalm_lite31 failed for {acc}: {res.stderr[-500:]}")
        import json
        meta = json.loads(res.stderr.strip().splitlines()[-1])
        return {"n_unitigs": int(meta["n_unitigs"]), "unitig_bp": int(meta["unitig_bp"]), "bytes": out_fa.stat().st_size}
    work = out_fa.parent / f".bcalm_{acc}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    lst = work / "reads.lst"
    lst.write_text("".join(f"{Path(f).resolve()}\n" for f in fastqs))
    env = dict(os.environ)
    res = subprocess.run(
        [bcalm, "-in", str(lst), "-kmer-size", "31", "-abundance-min", str(abundance_min),
         "-nb-cores", str(threads), "-out", str(work / "u"), "-verbose", "0"],
        cwd=work, env=env, capture_output=True, text=True,
    )
    raw = work / "u.unitigs.fa"
    if res.returncode != 0 or not raw.is_file():
        raise RuntimeError(f"bcalm failed for {acc}: {res.stderr[-500:]}")
    n = 0
    bp = 0
    with open(raw) as fin, open(out_fa, "w") as fout:
        for line in fin:
            if line.startswith(">"):
                km = line.split("km:f:")[1].split()[0]
                fout.write(f">{acc}_{n} ka:f:{float(km):.1f}\n")
                n += 1
            else:
                bp += len(line) - 1
                fout.write(line)
    shutil.rmtree(work, ignore_errors=True)
    return {"n_unitigs": n, "unitig_bp": bp, "bytes": out_fa.stat().st_size}

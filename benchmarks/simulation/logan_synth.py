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


def build_logan_unitigs(fastqs: list[Path], out_fa: Path, acc: str, *, threads: int = 2, abundance_min: int = 2) -> dict:
    """Build Logan-format unitigs (k=31, abundance filter, ``ka:f:`` mean abundance) from FASTQ files."""
    bcalm = shutil.which("bcalm")
    if not bcalm:
        raise RuntimeError("bcalm is required to build synthetic Logan unitigs")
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

#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define K 15
#define KMASK ((1U << (2 * K)) - 1U)
#define BITSET_BYTES (1ULL << (2 * K - 3)) /* 128 MiB: 2^30 bits */
#define MAX_TILE_LEN 2000
#define TILE_OVERLAP 30
#define MIN_TILE_TAIL 500

/* Logan k=31 unitig de Bruijn overlap is (k - 1) = 30 bp (60 bits in uint64_t). */
#define K_OV 30
#define OV_MASK ((1ULL << (2 * K_OV)) - 1ULL)
#define SHORT_PAD_THRESH 800
#define FLANK_PAD_MAX 600
#define REPEAT_BRIDGE_MAX 650
#define TIP_MAX_LEN 90
#define GRAPH_MAX_UNITIGS 4000000ULL
#define GRAPH_MAX_SEQ_BYTES (512ULL << 20)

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

static const char RC_CHAR[256] = {
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','T','N','G','N','N','N','C','N','N','N','N','N','N','N','N',
    'N','N','N','N','A','N','N','N','N','N','N','N','N','N','N','N',
    'N','T','N','G','N','N','N','C','N','N','N','N','N','N','N','N',
    'N','N','N','N','A','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
    'N','N','N','N','N','N','N','N','N','N','N','N','N','N','N','N',
};

/*
 * Emit a unitig, tiling sequences longer than MAX_TILE_LEN + MIN_TILE_TAIL into
 * overlapping chunks (TILE_OVERLAP = 30 bp) so bwa-mem2 never hits its >32 kb
 * signed-16-bit SIGSEGV or quadratic DP slowdown, while midpoint_only=1 (15 bp
 * trim each side) still counts every interior base of the unitig exactly once.
 */
static void emit_unitig_tiled(
    FILE *out,
    long long uid,
    long long ka100,
    const char *s,
    size_t slen,
    int trimL0,
    int trimR_last
) {
    if (slen <= (size_t)(MAX_TILE_LEN + MIN_TILE_TAIL)) {
        if (trimL0 == 15 && trimR_last == 15) {
            fprintf(out, ">%lld_%lld\n", uid, ka100);
        } else {
            fprintf(out, ">%lldt%dr%d_%lld\n", uid, trimL0, trimR_last, ka100);
        }
        fwrite(s, 1, slen, out);
        fputc('\n', out);
        return;
    }
    size_t pos = 0;
    int ci = 0;
    while (pos < slen) {
        size_t end = pos + (size_t)MAX_TILE_LEN;
        if (end >= slen || (slen - end) <= (size_t)MIN_TILE_TAIL) {
            end = slen;
        }
        int tL = (ci == 0) ? trimL0 : 15;
        int tR = (end >= slen) ? trimR_last : 15;
        if (tL == 15 && tR == 15) {
            fprintf(out, ">%lldc%d_%lld\n", uid, ci, ka100);
        } else {
            fprintf(out, ">%lldc%dt%dr%d_%lld\n", uid, ci, tL, tR, ka100);
        }
        fwrite(s + pos, 1, end - pos, out);
        fputc('\n', out);
        if (end >= slen) break;
        pos = end - (size_t)TILE_OVERLAP;
        ci++;
    }
}

static int build_index(const char *fasta_path, const char *out_path) {
    FILE *fp = fopen(fasta_path, "r");
    if (!fp) { perror("fopen fasta"); return 1; }
    uint8_t *bits = calloc(1, BITSET_BYTES);
    if (!bits) { fprintf(stderr, "OOM bitset\n"); fclose(fp); return 1; }
    char *line = NULL;
    size_t line_cap = 0;
    ssize_t nread;
    uint32_t fwd = 0, rc = 0;
    int valid = 0;
    long long n_kmers = 0, n_unique = 0;
    while ((nread = getline(&line, &line_cap, fp)) > 0) {
        if (line[0] == '>') { valid = 0; fwd = 0; rc = 0; continue; }
        for (ssize_t i = 0; i < nread; i++) {
            uint8_t b = ENC[(uint8_t)line[i]];
            if (b > 3) {
                if (line[i] != '\n' && line[i] != '\r' && line[i] != ' ') {
                    valid = 0; fwd = 0; rc = 0;
                }
                continue;
            }
            fwd = ((fwd << 2) | b) & KMASK;
            rc = (rc >> 2) | ((uint32_t)(3U - b) << (2 * (K - 1)));
            if (++valid >= K) {
                uint32_t c = (fwd < rc) ? fwd : rc;
                size_t byte_idx = (size_t)(c >> 3);
                uint8_t mask = (uint8_t)(1U << (c & 7U));
                if (!(bits[byte_idx] & mask)) {
                    bits[byte_idx] |= mask;
                    n_unique++;
                }
                n_kmers++;
            }
        }
    }
    free(line);
    fclose(fp);
    int fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open out"); free(bits); return 1; }
    size_t off = 0;
    while (off < BITSET_BYTES) {
        ssize_t w = write(fd, bits + off, BITSET_BYTES - off);
        if (w <= 0) { perror("write bitset"); close(fd); free(bits); return 1; }
        off += (size_t)w;
    }
    close(fd);
    free(bits);
    fprintf(stderr, "Built k=%d bitset: %lld scanned, %lld unique canonical kmers (%.2f%% occupancy) -> %s\n",
            K, n_kmers, n_unique, 100.0 * (double)n_unique / (double)(1ULL << (2 * K - 1)), out_path);
    return 0;
}

static inline int k15_pass(const uint8_t *bits, const char *seq, size_t slen, int need_hits) {
    if (need_hits <= 0) return 1;
    uint32_t fwd = 0, rc = 0;
    int valid = 0, hits = 0;
    for (size_t i = 0; i < slen; i++) {
        uint8_t b = ENC[(uint8_t)seq[i]];
        if (b > 3) { valid = 0; fwd = 0; rc = 0; continue; }
        fwd = ((fwd << 2) | b) & KMASK;
        rc = (rc >> 2) | ((uint32_t)(3U - b) << (2 * (K - 1)));
        if (++valid >= K) {
            uint32_t c = (fwd < rc) ? fwd : rc;
            if (bits[c >> 3] & (uint8_t)(1U << (c & 7U))) {
                if (++hits >= need_hits) return 1;
            }
        }
    }
    return 0;
}

static inline int encode30(const char *s, uint64_t *out) {
    uint64_t v = 0;
    for (int i = 0; i < K_OV; i++) {
        uint8_t b = ENC[(uint8_t)s[i]];
        if (b > 3) return 0;
        v = (v << 2) | (uint64_t)b;
    }
    *out = v & OV_MASK;
    return 1;
}

static inline uint64_t rc30(uint64_t kmer) {
    uint64_t r = 0;
    for (int i = 0; i < K_OV; i++) {
        r = (r << 2) | (3ULL - (kmer & 3ULL));
        kmer >>= 2;
    }
    return r & OV_MASK;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static void write_rc_slice(char *dst, const char *src_full, size_t full_len, size_t orient_start, size_t sub_len) {
    /* Copy substring [orient_start, orient_start + sub_len) of reverse_complement(src_full) into dst */
    for (size_t k = 0; k < sub_len; k++) {
        size_t orig_idx = full_len - 1 - (orient_start + k);
        dst[k] = RC_CHAR[(uint8_t)src_full[orig_idx]];
    }
}

typedef struct {
    long long uid;
    double ka;
    uint32_t slen;
    size_t seq_off;
    uint64_t out0; /* outward 30-mer walking out left end = rc30(prefix30) */
    uint64_t out1; /* outward 30-mer walking out right end = suffix30 */
    uint8_t valid_ends; /* bit 0: left 30-mer valid, bit 1: right 30-mer valid */
    uint8_t alive;
} GRec;

typedef struct {
    uint64_t key;       /* outward 30-mer */
    uint32_t count;     /* 0 = empty slot */
    uint32_t first_ue;  /* highest-ka (idx << 1) | end */
    uint32_t second_ue; /* second-highest-ka endpoint if count >= 2 */
    uint32_t third_ue;  /* third-highest-ka endpoint if count >= 3 */
} EndSlot;

typedef struct {
    EndSlot *slots;
    size_t mask;
} EndHT;

static int ht_build(EndHT *ht, const GRec *recs, size_t n_recs) {
    size_t active = 0;
    for (size_t i = 0; i < n_recs; i++) {
        if (recs[i].alive) active++;
    }
    size_t cap = 1024;
    while (cap < active * 4 + 1024) cap <<= 1;
    ht->slots = (EndSlot *)calloc(cap, sizeof(EndSlot));
    if (!ht->slots) return -1;
    ht->mask = cap - 1;

    for (size_t i = 0; i < n_recs; i++) {
        if (!recs[i].alive) continue;
        for (uint32_t end = 0; end < 2; end++) {
            if (!(recs[i].valid_ends & (1U << end))) continue;
            uint64_t k = (end == 0) ? recs[i].out0 : recs[i].out1;
            uint32_t ue = ((uint32_t)i << 1) | end;
            size_t pos = (size_t)mix64(k) & ht->mask;
            while (ht->slots[pos].count != 0 && ht->slots[pos].key != k) {
                pos = (pos + 1) & ht->mask;
            }
            if (ht->slots[pos].count == 0) {
                ht->slots[pos].key = k;
                ht->slots[pos].count = 1;
                ht->slots[pos].first_ue = ue;
            } else {
                uint32_t u1 = ht->slots[pos].first_ue;
                uint32_t u2 = ht->slots[pos].second_ue;
                if (recs[i].ka > recs[u1 >> 1].ka) {
                    ht->slots[pos].third_ue = u2;
                    ht->slots[pos].second_ue = u1;
                    ht->slots[pos].first_ue = ue;
                } else if (ht->slots[pos].count == 1 || recs[i].ka > recs[u2 >> 1].ka) {
                    ht->slots[pos].third_ue = u2;
                    ht->slots[pos].second_ue = ue;
                } else if (ht->slots[pos].count == 2 || recs[i].ka > recs[ht->slots[pos].third_ue >> 1].ka) {
                    ht->slots[pos].third_ue = ue;
                }
                ht->slots[pos].count++;
            }
        }
    }
    return 0;
}

static void ht_free(EndHT *ht) {
    free(ht->slots);
    ht->slots = NULL;
    ht->mask = 0;
}

/*
 * Query top-2 highest-ka distinct neighbors of endpoint (idx, end).
 * Endpoint (idx, end) connects to (j, end_j) iff out(j, end_j) == rc30(out(idx, end)).
 */
static uint32_t ht_top2_neighbors(
    const EndHT *ht,
    const GRec *recs,
    uint32_t idx,
    uint32_t end,
    uint32_t *out_u1,
    uint32_t *out_u2
) {
    if (!(recs[idx].valid_ends & (1U << end))) return 0;
    uint64_t out_k = (end == 0) ? recs[idx].out0 : recs[idx].out1;
    uint64_t target = rc30(out_k);
    int self_in_slot = (out_k == target);
    uint32_t self_ue = (idx << 1) | end;
    size_t pos = (size_t)mix64(target) & ht->mask;
    while (ht->slots[pos].count != 0) {
        if (ht->slots[pos].key == target) {
            uint32_t c = ht->slots[pos].count;
            uint32_t deg = self_in_slot ? (c > 0 ? c - 1 : 0) : c;
            if (deg == 0) return 0;
            uint32_t cands[3] = {ht->slots[pos].first_ue, ht->slots[pos].second_ue, ht->slots[pos].third_ue};
            uint32_t picked[2] = {0, 0};
            int np = 0;
            uint32_t lim = (c < 3) ? c : 3;
            for (uint32_t t = 0; t < lim && np < 2; t++) {
                if (self_in_slot && cands[t] == self_ue) continue;
                picked[np++] = cands[t];
            }
            if (out_u1) *out_u1 = picked[0];
            if (out_u2) *out_u2 = picked[1];
            return deg;
        }
        pos = (pos + 1) & ht->mask;
    }
    return 0;
}

static uint32_t ht_neighbors(const EndHT *ht, const GRec *recs, uint32_t idx, uint32_t end, uint32_t *out_nbr_ue) {
    return ht_top2_neighbors(ht, recs, idx, end, out_nbr_ue, NULL);
}

static void populate_rec_ends(GRec *r, const char *seq_base) {
    r->valid_ends = 0;
    r->out0 = 0;
    r->out1 = 0;
    if (r->slen < (uint32_t)(K_OV + 1)) return;
    const char *s = seq_base + r->seq_off;
    uint64_t l30 = 0, r30 = 0;
    if (encode30(s, &l30)) {
        r->out0 = rc30(l30);
        r->valid_ends |= 1U;
    }
    if (encode30(s + (r->slen - K_OV), &r30)) {
        r->out1 = r30;
        r->valid_ends |= 2U;
    }
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

/* Check strict 1-to-1 mergeability between (idx, end) and a distinct unitig j != idx */
static int strict_1to1_partner(const EndHT *ht, const GRec *recs, uint32_t idx, uint32_t end, uint32_t *out_j, uint32_t *out_end_j) {
    uint32_t nbr_ue = 0;
    uint32_t deg = ht_neighbors(ht, recs, idx, end, &nbr_ue);
    if (deg != 1) return 0;
    uint32_t j = nbr_ue >> 1;
    uint32_t end_j = nbr_ue & 1U;
    if (j == idx || !recs[j].alive) return 0;
    uint32_t back_ue = 0;
    uint32_t back_deg = ht_neighbors(ht, recs, j, end_j, &back_ue);
    if (back_deg != 1 || back_ue != ((idx << 1) | end)) return 0;
    *out_j = j;
    *out_end_j = end_j;
    return 1;
}

static int flush_graph_batch(
    FILE *out,
    GRec *recs,
    size_t n_recs,
    const char *seqs,
    int adaptive,
    double min_ka,
    double max_ka,
    double *out_med_len80,
    double *out_eff_min_ka,
    long long *kept_u,
    long long *kept_bp,
    long long *drop_ka,
    long long *pruned_tips,
    long long *merged_chains,
    long long *padded_short,
    double *w_bp
) {
    if (n_recs == 0) {
        *out_eff_min_ka = min_ka;
        return 0;
    }

    double eff_min_ka = min_ka;
    double med_len80 = -1.0;
    {
        size_t long_cnt = 0;
        for (size_t i = 0; i < n_recs; i++) {
            if (recs[i].slen >= 80) long_cnt++;
        }
        if (long_cnt >= 50) {
            double *lk = (double *)malloc(long_cnt * sizeof(double));
            if (!lk) return -1;
            size_t m = 0;
            for (size_t i = 0; i < n_recs; i++) {
                if (recs[i].slen >= 80) lk[m++] = recs[i].ka;
            }
            qsort(lk, m, sizeof(double), cmp_dbl);
            med_len80 = lk[m / 2];
            free(lk);
            if (adaptive && long_cnt >= 200) {
                if (med_len80 < 16.0) eff_min_ka = min_ka;
                else if (med_len80 >= 24.0) eff_min_ka = max_ka;
                else eff_min_ka = min_ka + (max_ka - min_ka) * ((med_len80 - 16.0) / 8.0);
            }
        }
    }
    *out_med_len80 = med_len80;
    *out_eff_min_ka = eff_min_ka;

    for (size_t i = 0; i < n_recs; i++) {
        if (recs[i].ka < eff_min_ka) {
            recs[i].alive = 0;
            (*drop_ka)++;
        } else {
            recs[i].alive = 1;
            populate_rec_ends(&recs[i], seqs);
        }
    }

    /*
     * Pass 1: Prune short dead-end sequencing-error tips (len <= 61 bp, degree 0 on one end,
     * connected on the other end to a high-coverage backbone unitig with ka >= tip_ratio * tip_ka).
     * Closed variant bubbles have degree >= 1 on BOTH ends, so minority variants are never pruned.
     */
    if (max_ka >= 1.55) {
        double tip_ratio = (max_ka >= 2.5) ? 6.0 : 12.0;
        for (int round = 0; round < 2; round++) {
            EndHT ht_tip;
            if (ht_build(&ht_tip, recs, n_recs) != 0) return -1;
            size_t round_pruned = 0;
            for (size_t i = 0; i < n_recs; i++) {
                if (!recs[i].alive || recs[i].slen > TIP_MAX_LEN || recs[i].slen <= K_OV || recs[i].ka >= 15.0) {
                    continue;
                }
                uint32_t u0 = 0, u1 = 0;
                uint32_t d0 = ht_neighbors(&ht_tip, recs, (uint32_t)i, 0, &u0);
                uint32_t d1 = ht_neighbors(&ht_tip, recs, (uint32_t)i, 1, &u1);
                if (d0 == 0 && d1 >= 1) {
                    uint32_t j = u1 >> 1;
                    if (recs[j].alive && recs[j].ka >= tip_ratio * recs[i].ka) {
                        recs[i].alive = 0;
                        round_pruned++;
                    }
                } else if (d1 == 0 && d0 >= 1) {
                    uint32_t j = u0 >> 1;
                    if (recs[j].alive && recs[j].ka >= tip_ratio * recs[i].ka) {
                        recs[i].alive = 0;
                        round_pruned++;
                    }
                }
            }
            ht_free(&ht_tip);
            (*pruned_tips) += (long long)round_pruned;
            (*drop_ka) += (long long)round_pruned;
            if (round_pruned == 0) break;
        }
    }

    /*
     * Pass 1b: When calling above 15% WSAF (max_ka >= 2.5), pop short closed sequencing-error
     * bubbles (len <= 90 bp, ka <= min(15, 0.12 * med_len80)) where BOTH flanking junctions have
     * an alternative high-coverage branch >= 8x stronger (so pruning never disconnects a single-path dip).
     */
    if (max_ka >= 2.5) {
        double bub_ratio = 8.0;
        double bub_max_ka = (med_len80 > 0.0) ? fmin(15.0, 0.12 * med_len80) : 10.0;
        EndHT ht_bub;
        if (ht_build(&ht_bub, recs, n_recs) != 0) return -1;
        size_t bub_pruned = 0;
        for (size_t i = 0; i < n_recs; i++) {
            if (!recs[i].alive || recs[i].slen > TIP_MAX_LEN || recs[i].slen <= K_OV || recs[i].ka > bub_max_ka) {
                continue;
            }
            uint32_t u0 = 0, u1 = 0;
            uint32_t d0 = ht_neighbors(&ht_bub, recs, (uint32_t)i, 0, &u0);
            uint32_t d1 = ht_neighbors(&ht_bub, recs, (uint32_t)i, 1, &u1);
            if (d0 >= 1 && d1 >= 1) {
                uint32_t j0 = u0 >> 1, e0 = u0 & 1U;
                uint32_t j1 = u1 >> 1, e1 = u1 & 1U;
                if (j0 == (uint32_t)i || j1 == (uint32_t)i || !recs[j0].alive || !recs[j1].alive) continue;
                if (recs[j0].ka < bub_ratio * recs[i].ka || recs[j1].ka < bub_ratio * recs[i].ka) continue;
                uint32_t alt0 = 0, alt1 = 0;
                uint32_t dj0 = ht_neighbors(&ht_bub, recs, j0, e0, &alt0);
                uint32_t dj1 = ht_neighbors(&ht_bub, recs, j1, e1, &alt1);
                if (dj0 >= 2 && dj1 >= 2 && (alt0 >> 1) != (uint32_t)i && (alt1 >> 1) != (uint32_t)i) {
                    if (recs[alt0 >> 1].ka >= bub_ratio * recs[i].ka && recs[alt1 >> 1].ka >= bub_ratio * recs[i].ka) {
                        recs[i].alive = 0;
                        bub_pruned++;
                    }
                }
            }
        }
        ht_free(&ht_bub);
        (*pruned_tips) += (long long)bub_pruned;
        (*drop_ka) += (long long)bub_pruned;
    }

    /* Pass 2: Re-compact maximal 1-to-1 unitig chains across (k - 1) = 30-bp overlaps */
    EndHT ht_comp;
    if (ht_build(&ht_comp, recs, n_recs) != 0) return -1;

    uint8_t *vis = (uint8_t *)calloc(n_recs, sizeof(uint8_t));
    uint32_t *chain_idx = (uint32_t *)malloc(n_recs * sizeof(uint32_t));
    uint8_t *chain_dir = (uint8_t *)malloc(n_recs * sizeof(uint8_t));
    size_t c_cap = 1024, n_comp = 0;
    GRec *crecs = (GRec *)malloc(c_cap * sizeof(GRec));
    size_t cseq_cap = 1 << 20, cseq_len = 0;
    char *cseqs = (char *)malloc(cseq_cap);
    if (!vis || !chain_idx || !chain_dir || !crecs || !cseqs) {
        ht_free(&ht_comp);
        free(vis); free(chain_idx); free(chain_dir); free(crecs); free(cseqs);
        return -1;
    }

    for (int pass_cycle = 0; pass_cycle < 2; pass_cycle++) {
        for (size_t i = 0; i < n_recs; i++) {
            if (!recs[i].alive || vis[i]) continue;
            uint32_t pj0 = 0, pe0 = 0, pj1 = 0, pe1 = 0;
            int p0 = strict_1to1_partner(&ht_comp, recs, (uint32_t)i, 0, &pj0, &pe0);
            int p1 = strict_1to1_partner(&ht_comp, recs, (uint32_t)i, 1, &pj1, &pe1);
            if (pass_cycle == 0 && p0 && p1) {
                continue; /* interior of chain or pure cycle; start from chain endpoints first */
            }
            /* Choose starting orientation so the non-1to1 end is on the left and we walk out the right */
            uint8_t dir0 = (!p0) ? 0 : 1;
            uint32_t walk_end = (dir0 == 0) ? 1U : 0U;

            size_t clen = 0;
            vis[i] = 1;
            chain_idx[clen] = (uint32_t)i;
            chain_dir[clen] = dir0;
            clen++;

            uint32_t cur = (uint32_t)i;
            uint32_t cur_out = walk_end;
            while (1) {
                uint32_t nxt = 0, nxt_in_end = 0;
                if (!strict_1to1_partner(&ht_comp, recs, cur, cur_out, &nxt, &nxt_in_end)) break;
                if (vis[nxt]) break;
                vis[nxt] = 1;
                uint8_t nxt_dir = (nxt_in_end == 0U) ? 0 : 1;
                chain_idx[clen] = nxt;
                chain_dir[clen] = nxt_dir;
                clen++;
                cur = nxt;
                cur_out = 1U - nxt_in_end;
            }

            if (clen > 1) (*merged_chains)++;

            size_t merged_bp = recs[chain_idx[0]].slen;
            for (size_t t = 1; t < clen; t++) {
                merged_bp += (recs[chain_idx[t]].slen - K_OV);
            }
            if (cseq_len + merged_bp + 2 > cseq_cap) {
                while (cseq_len + merged_bp + 2 > cseq_cap) cseq_cap *= 2;
                char *ncs = (char *)realloc(cseqs, cseq_cap);
                if (!ncs) return -1;
                cseqs = ncs;
            }
            size_t dst_off = cseq_len;
            double km_num = 0.0, km_den = 0.0;
            for (size_t t = 0; t < clen; t++) {
                const GRec *ru = &recs[chain_idx[t]];
                const char *su = seqs + ru->seq_off;
                double kspan = (ru->slen > K_OV) ? (double)(ru->slen - K_OV) : 1.0;
                km_num += ru->ka * kspan;
                km_den += kspan;
                size_t skip = (t == 0) ? 0 : (size_t)K_OV;
                size_t copy_n = (size_t)ru->slen - skip;
                if (chain_dir[t] == 0) {
                    memcpy(cseqs + cseq_len, su + skip, copy_n);
                } else {
                    write_rc_slice(cseqs + cseq_len, su, ru->slen, skip, copy_n);
                }
                cseq_len += copy_n;
            }
            cseqs[cseq_len] = '\0';

            if (n_comp >= c_cap) {
                c_cap *= 2;
                GRec *ncr = (GRec *)realloc(crecs, c_cap * sizeof(GRec));
                if (!ncr) return -1;
                crecs = ncr;
            }
            GRec *cr = &crecs[n_comp++];
            cr->uid = recs[chain_idx[0]].uid;
            cr->ka = (km_den > 0.0) ? (km_num / km_den) : recs[chain_idx[0]].ka;
            cr->slen = (uint32_t)merged_bp;
            cr->seq_off = dst_off;
            cr->alive = 1;
            populate_rec_ends(cr, cseqs);
        }
    }
    ht_free(&ht_comp);
    free(vis);
    free(chain_idx);
    free(chain_dir);

    /*
     * Pass 3: Bridge collapsed multi-copy repeats (<= 650 bp) onto their unique flanking contigs
     * (splitting each repeat's interior bases into non-overlapping halves) AND pad remaining short
     * unitigs (< 260 bp) with up to 150 bp of unique-neighbor alignment-only flank context.
     */
    EndHT ht_pad;
    if (ht_build(&ht_pad, crecs, n_comp) != 0) {
        free(crecs); free(cseqs);
        return -1;
    }

    uint8_t *is_rep = (uint8_t *)calloc(n_comp > 0 ? n_comp : 1, sizeof(uint8_t));
    uint32_t *rep_ad0 = (uint32_t *)calloc(n_comp > 0 ? n_comp : 1, sizeof(uint32_t));
    uint32_t *rep_ad1 = (uint32_t *)calloc(n_comp > 0 ? n_comp : 1, sizeof(uint32_t));
    size_t dyn_cap = 8192;
    char *dyn_buf = (char *)malloc(dyn_cap);
    if (!is_rep || !rep_ad0 || !rep_ad1 || !dyn_buf) {
        ht_free(&ht_pad);
        free(is_rep); free(rep_ad0); free(rep_ad1); free(dyn_buf);
        free(crecs); free(cseqs);
        return -1;
    }

    if (med_len80 > 0.0) {
        for (size_t i = 0; i < n_comp; i++) {
            const GRec *cr = &crecs[i];
            if (cr->slen <= K_OV || cr->slen > REPEAT_BRIDGE_MAX || cr->ka < 1.35 * med_len80) continue;
            uint32_t u0_1 = 0, u0_2 = 0, u1_1 = 0, u1_2 = 0;
            uint32_t d0 = ht_top2_neighbors(&ht_pad, crecs, (uint32_t)i, 0, &u0_1, &u0_2);
            uint32_t d1 = ht_top2_neighbors(&ht_pad, crecs, (uint32_t)i, 1, &u1_1, &u1_2);
            if (d0 >= 2 && d1 >= 2) {
                if (crecs[u0_1 >> 1].ka >= 0.45 * med_len80 &&
                    crecs[u0_2 >> 1].ka >= 0.45 * med_len80 &&
                    crecs[u1_1 >> 1].ka >= 0.45 * med_len80 &&
                    crecs[u1_2 >> 1].ka >= 0.45 * med_len80) {
                    is_rep[i] = 1;
                }
            }
        }
    }

    char left_flank[REPEAT_BRIDGE_MAX + FLANK_PAD_MAX];
    char right_flank[REPEAT_BRIDGE_MAX + FLANK_PAD_MAX];

    /* Pass 3a: Emit all non-repeat unitigs, extending into adjacent collapsed repeats or multi-hop unique flanks */
    for (size_t i = 0; i < n_comp; i++) {
        if (is_rep[i]) continue;
        const GRec *cr = &crecs[i];
        const char *cs = cseqs + cr->seq_off;
        long long ka100 = llround(cr->ka * 100.0);
        if (ka100 < 1) ka100 = 1;

        (*kept_u)++;
        (*kept_bp) += (long long)cr->slen;
        (*w_bp) += cr->ka * (double)cr->slen;

        if (cr->slen <= K_OV) {
            emit_unitig_tiled(out, cr->uid, ka100, cs, cr->slen, 15, 15);
            continue;
        }

        uint32_t u0 = 0, u1 = 0;
        uint32_t d0 = ht_neighbors(&ht_pad, crecs, (uint32_t)i, 0, &u0);
        uint32_t d1 = ht_neighbors(&ht_pad, crecs, (uint32_t)i, 1, &u1);
        int is_short = (cr->slen < SHORT_PAD_THRESH);

        size_t padL = 0, padR = 0;
        const char *lf_ptr = left_flank;
        int trimL = 15, trimR = 15;

        if (d0 == 0 && cr->slen < 140) {
            trimL = 0;
        } else if (d0 == 1 && (u0 >> 1) != (uint32_t)i) {
            uint32_t nl_idx = u0 >> 1;
            uint32_t nl_end = u0 & 1U;
            const GRec *nl = &crecs[nl_idx];
            if (is_rep[nl_idx] && cr->slen >= 60 && nl->slen > K_OV) {
                size_t m = (size_t)nl->slen - K_OV;
                padL = m;
                const char *ns = cseqs + nl->seq_off;
                if (nl_end == 1U) {
                    memcpy(left_flank, ns, padL);
                } else {
                    write_rc_slice(left_flank, ns, nl->slen, 0, padL);
                }
                lf_ptr = left_flank;
                size_t adopt = (nl_end == 0U) ? ((m + 1) / 2) : (m / 2);
                trimL = 15 + (int)(m - adopt);
                if (nl_end == 0U) rep_ad0[nl_idx]++; else rep_ad1[nl_idx]++;
            } else if (is_short && nl->slen > K_OV) {
                size_t lf_pos = FLANK_PAD_MAX;
                uint32_t cur_idx = (uint32_t)i;
                uint32_t cur_end = 0U;
                for (int hop = 0; hop < 6 && lf_pos > 0; hop++) {
                    uint32_t un = 0;
                    if (ht_neighbors(&ht_pad, crecs, cur_idx, cur_end, &un) != 1) break;
                    uint32_t n_idx = un >> 1;
                    uint32_t n_end = un & 1U;
                    if (n_idx == (uint32_t)i || n_idx == cur_idx) break;
                    const GRec *nr_h = &crecs[n_idx];
                    if (nr_h->slen <= K_OV) break;
                    size_t avail = (size_t)nr_h->slen - K_OV;
                    size_t take = (avail > lf_pos) ? lf_pos : avail;
                    const char *ns = cseqs + nr_h->seq_off;
                    size_t start_off = (size_t)nr_h->slen - K_OV - take;
                    if (n_end == 1U) {
                        memcpy(left_flank + (lf_pos - take), ns + start_off, take);
                    } else {
                        write_rc_slice(left_flank + (lf_pos - take), ns, nr_h->slen, start_off, take);
                    }
                    lf_pos -= take;
                    if (take < avail) break;
                    cur_idx = n_idx;
                    cur_end = 1U - n_end;
                }
                padL = FLANK_PAD_MAX - lf_pos;
                lf_ptr = left_flank + lf_pos;
                if (padL > 0) trimL = (int)padL + 15;
            }
        }

        if (d1 == 0 && cr->slen < 140) {
            trimR = 0;
        } else if (d1 == 1 && (u1 >> 1) != (uint32_t)i) {
            uint32_t nr_idx = u1 >> 1;
            uint32_t nr_end = u1 & 1U;
            const GRec *nr = &crecs[nr_idx];
            if (is_rep[nr_idx] && cr->slen >= 60 && nr->slen > K_OV) {
                size_t m = (size_t)nr->slen - K_OV;
                padR = m;
                const char *ns = cseqs + nr->seq_off;
                if (nr_end == 0U) {
                    memcpy(right_flank, ns + K_OV, padR);
                } else {
                    write_rc_slice(right_flank, ns, nr->slen, K_OV, padR);
                }
                size_t adopt = (nr_end == 0U) ? ((m + 1) / 2) : (m / 2);
                trimR = 15 + (int)(m - adopt);
                if (nr_end == 0U) rep_ad0[nr_idx]++; else rep_ad1[nr_idx]++;
            } else if (is_short && nr->slen > K_OV) {
                uint32_t cur_idx = (uint32_t)i;
                uint32_t cur_end = 1U;
                for (int hop = 0; hop < 6 && padR < FLANK_PAD_MAX; hop++) {
                    uint32_t un = 0;
                    if (ht_neighbors(&ht_pad, crecs, cur_idx, cur_end, &un) != 1) break;
                    uint32_t n_idx = un >> 1;
                    uint32_t n_end = un & 1U;
                    if (n_idx == (uint32_t)i || n_idx == cur_idx) break;
                    const GRec *nr_h = &crecs[n_idx];
                    if (nr_h->slen <= K_OV) break;
                    size_t avail = (size_t)nr_h->slen - K_OV;
                    size_t rem = FLANK_PAD_MAX - padR;
                    size_t take = (avail > rem) ? rem : avail;
                    const char *ns = cseqs + nr_h->seq_off;
                    if (n_end == 0U) {
                        memcpy(right_flank + padR, ns + K_OV, take);
                    } else {
                        write_rc_slice(right_flank + padR, ns, nr_h->slen, K_OV, take);
                    }
                    padR += take;
                    if (take < avail) break;
                    cur_idx = n_idx;
                    cur_end = 1U - n_end;
                }
                if (padR > 0) trimR = (int)padR + 15;
            }
        }

        if (padL == 0 && padR == 0 && trimL == 15 && trimR == 15) {
            emit_unitig_tiled(out, cr->uid, ka100, cs, cr->slen, 15, 15);
        } else {
            if (padL > 0 || padR > 0) (*padded_short)++;
            size_t tot_len = padL + (size_t)cr->slen + padR;
            if (tot_len + 2 > dyn_cap) {
                while (tot_len + 2 > dyn_cap) dyn_cap *= 2;
                char *nd = (char *)realloc(dyn_buf, dyn_cap);
                if (!nd) {
                    ht_free(&ht_pad);
                    free(is_rep); free(rep_ad0); free(rep_ad1); free(dyn_buf);
                    free(crecs); free(cseqs);
                    return -1;
                }
                dyn_buf = nd;
            }
            if (padL > 0) memcpy(dyn_buf, lf_ptr, padL);
            memcpy(dyn_buf + padL, cs, cr->slen);
            if (padR > 0) memcpy(dyn_buf + padL + cr->slen, right_flank, padR);
            emit_unitig_tiled(out, cr->uid, ka100, dyn_buf, tot_len, trimL, trimR);
        }
    }

    /* Pass 3b: Emit any repeat unitig whose interior was NOT completely adopted by unique flanking contigs */
    for (size_t i = 0; i < n_comp; i++) {
        if (!is_rep[i]) continue;
        const GRec *cr = &crecs[i];
        uint32_t u0 = 0, u1 = 0;
        uint32_t d0 = ht_neighbors(&ht_pad, crecs, (uint32_t)i, 0, &u0);
        uint32_t d1 = ht_neighbors(&ht_pad, crecs, (uint32_t)i, 1, &u1);
        if (rep_ad0[i] >= d0 && rep_ad1[i] >= d1) {
            /* Fully bridged and accounted for on flanking contigs */
            (*kept_bp) += (long long)cr->slen;
            (*w_bp) += cr->ka * (double)cr->slen;
            continue;
        }
        const char *cs = cseqs + cr->seq_off;
        long long ka100 = llround(cr->ka * 100.0);
        if (ka100 < 1) ka100 = 1;
        (*kept_u)++;
        (*kept_bp) += (long long)cr->slen;
        (*w_bp) += cr->ka * (double)cr->slen;
        emit_unitig_tiled(out, cr->uid, ka100, cs, cr->slen, 15, 15);
    }

    free(is_rep);
    free(rep_ad0);
    free(rep_ad1);
    free(dyn_buf);
    ht_free(&ht_pad);
    free(crecs);
    free(cseqs);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "--build") == 0) {
        return build_index(argv[2], argv[3]);
    }
    /* Usage: prep_unitigs_filt_adapt <min_ka|adapt> <min_len> <bit_path|-> <min_hits> <relax_ka> [max_ka_adapt=3.0] */
    int adaptive = (argc > 1 && strcmp(argv[1], "adapt") == 0);
    double min_ka = adaptive ? 1.5 : ((argc > 1) ? atof(argv[1]) : 1.5);
    double max_ka = (argc > 6) ? atof(argv[6]) : (adaptive ? 3.0 : min_ka);
    size_t min_len = (argc > 2) ? (size_t)atol(argv[2]) : 0;
    const char *bit_path = (argc > 3 && argv[3][0] && strcmp(argv[3], "-") != 0) ? argv[3] : NULL;
    int min_hits = (argc > 4) ? atoi(argv[4]) : 2;
    double relax_ka = (argc > 5) ? atof(argv[5]) : 5.0;

    const uint8_t *bits = NULL;
    int fd = -1;
    if (bit_path) {
        fd = open(bit_path, O_RDONLY);
        if (fd < 0) { perror("open bitset"); return 1; }
        void *p = mmap(NULL, BITSET_BYTES, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { perror("mmap bitset"); close(fd); return 1; }
        bits = (const uint8_t *)p;
    }

    char *line = NULL;
    size_t line_cap = 0;
    size_t seq_cap = 1U << 20;
    char *seq = (char *)malloc(seq_cap);
    if (!seq) {
        fprintf(stderr, "OOM allocating initial unitig sequence buffer\n");
        return 1;
    }
    seq[0] = '\0';
    setvbuf(stdin, NULL, _IOFBF, 4 << 20);
    setvbuf(stdout, NULL, _IOFBF, 4 << 20);

    size_t g_cap = 16384, g_n = 0;
    GRec *grecs = (GRec *)malloc(g_cap * sizeof(GRec));
    size_t gseq_cap = 16ULL << 20, gseq_len = 0;
    char *gseqs = (char *)malloc(gseq_cap);
    if (!grecs || !gseqs) {
        fprintf(stderr, "OOM allocating graph unitig buffer\n");
        return 1;
    }

    int graph_flushed = 0;
    double med_len80 = -1.0;
    double eff_min_ka = min_ka;

    long long n_u = 0, kept_u = 0, drop_ka = 0, drop_host = 0;
    long long pruned_tips = 0, merged_chains = 0, padded_short = 0;
    long long tot_bp = 0, kept_bp = 0;
    double w_bp = 0.0;

    int have = 0;
    double ka = 1.0;
    size_t slen = 0;

    #define STORE_OR_STREAM_REC() do { \
        n_u++; \
        tot_bp += (long long)slen; \
        double cur_floor = graph_flushed ? eff_min_ka : min_ka; \
        if (ka < cur_floor || slen < min_len) { \
            drop_ka++; \
        } else { \
            int need = min_hits; \
            if (relax_ka > 0.0 && ka >= relax_ka && need > 1) need = 1; \
            if (!bits || k15_pass(bits, seq, slen, need)) { \
                if (!graph_flushed && (g_n >= GRAPH_MAX_UNITIGS || gseq_len + slen + 2 > GRAPH_MAX_SEQ_BYTES)) { \
                    if (flush_graph_batch(stdout, grecs, g_n, gseqs, adaptive, min_ka, max_ka, \
                                          &med_len80, &eff_min_ka, &kept_u, &kept_bp, &drop_ka, \
                                          &pruned_tips, &merged_chains, &padded_short, &w_bp) != 0) { \
                        fprintf(stderr, "OOM during unitig graph compaction\n"); \
                        return 1; \
                    } \
                    free(grecs); grecs = NULL; g_n = 0; \
                    free(gseqs); gseqs = NULL; gseq_len = 0; \
                    graph_flushed = 1; \
                } \
                if (!graph_flushed) { \
                    if (g_n >= g_cap) { \
                        g_cap *= 2; \
                        GRec *ngr = (GRec *)realloc(grecs, g_cap * sizeof(GRec)); \
                        if (!ngr) { fprintf(stderr, "OOM growing grecs\n"); return 1; } \
                        grecs = ngr; \
                    } \
                    if (gseq_len + slen + 1 > gseq_cap) { \
                        while (gseq_len + slen + 1 > gseq_cap) gseq_cap *= 2; \
                        char *ngs = (char *)realloc(gseqs, gseq_cap); \
                        if (!ngs) { fprintf(stderr, "OOM growing gseqs\n"); return 1; } \
                        gseqs = ngs; \
                    } \
                    memcpy(gseqs + gseq_len, seq, slen); \
                    gseqs[gseq_len + slen] = '\0'; \
                    GRec *r = &grecs[g_n++]; \
                    r->uid = n_u - 1; \
                    r->ka = ka; \
                    r->slen = (uint32_t)slen; \
                    r->seq_off = gseq_len; \
                    r->alive = 1; \
                    gseq_len += slen + 1; \
                } else { \
                    if (ka < eff_min_ka) { \
                        drop_ka++; \
                    } else { \
                        long long ka100 = llround(ka * 100.0); \
                        if (ka100 < 1) ka100 = 1; \
                        emit_unitig_tiled(stdout, n_u - 1, ka100, seq, slen, 15, 15); \
                        kept_u++; kept_bp += (long long)slen; w_bp += ka * (double)slen; \
                    } \
                } \
            } else { \
                drop_host++; \
            } \
        } \
    } while (0)

    ssize_t nread;
    while ((nread = getline(&line, &line_cap, stdin)) > 0) {
        if (line[0] == '>') {
            if (have) STORE_OR_STREAM_REC();
            have = 1; slen = 0; seq[0] = '\0'; ka = 1.0;
            char *p = strstr(line, "ka:f:");
            if (p) ka = strtod(p + 5, NULL);
        } else if (have) {
            size_t l = (size_t)nread;
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) l--;
            if (slen + l + 1U > seq_cap) {
                while (slen + l + 1U > seq_cap) seq_cap *= 2U;
                char *grown = (char *)realloc(seq, seq_cap);
                if (!grown) {
                    fprintf(stderr, "OOM growing unitig sequence buffer to %zu bytes\n", seq_cap);
                    free(line);
                    free(seq);
                    return 1;
                }
                seq = grown;
            }
            memcpy(seq + slen, line, l);
            slen += l;
            seq[slen] = '\0';
        }
    }
    if (have) STORE_OR_STREAM_REC();
    if (!graph_flushed) {
        if (flush_graph_batch(stdout, grecs, g_n, gseqs, adaptive, min_ka, max_ka,
                              &med_len80, &eff_min_ka, &kept_u, &kept_bp, &drop_ka,
                              &pruned_tips, &merged_chains, &padded_short, &w_bp) != 0) {
            fprintf(stderr, "OOM during unitig graph compaction\n");
            return 1;
        }
        free(grecs);
        free(gseqs);
    }

    fflush(stdout);
    int out_err = ferror(stdout);
    fprintf(stderr,
            "{\"n_unitigs\": %lld, \"total_bp\": %lld, \"kept_unitigs\": %lld, \"kept_bp\": %lld, "
            "\"drop_ka\": %lld, \"drop_host\": %lld, \"pruned_tips\": %lld, \"merged_chains\": %lld, "
            "\"padded_short\": %lld, \"weighted_bp\": %.2f, "
            "\"adaptive\": %d, \"med_len80_ka\": %.2f, \"eff_min_ka\": %.2f}\n",
            n_u, tot_bp, kept_u, kept_bp, drop_ka, drop_host, pruned_tips, merged_chains, padded_short,
            w_bp, adaptive, med_len80, eff_min_ka);

    free(line);
    free(seq);
    if (bits) munmap((void *)bits, BITSET_BYTES);
    if (fd >= 0) close(fd);
    return out_err ? 1 : 0;
}

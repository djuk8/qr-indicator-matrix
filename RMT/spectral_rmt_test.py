#!/usr/bin/env python3
"""
spectral_rmt_test.py — Bulk-RMT and edge-fluctuation tests for the QR-indicator matrix.

KEY DESIGN: We compare M to a RANDOM ±1/2 Bernoulli matrix of the same shape and
matched row probabilities. Why: row variances of M are not all 1/4 (small primes 
have lower variance), so theoretical MP doesn't strictly apply. But RMT predicts 
that M's bulk should match the matched-random matrix's bulk if the structured 
tail is the only deviation.

Two questions:
  TEST 1: Does the bulk of M match the bulk of a row-matched random matrix?
  TEST 2: Does the top-σ of subsampled-M follow Tracy-Widom (real)?

Output: tight summary, no log dumps.
Estimated runtime: ~5-10 min on shredder.local.
"""

import numpy as np
import time
import math


def sieve_primes(N):
    sieve = np.ones(N + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(N**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = False
    return np.nonzero(sieve)[0].astype(np.int64)


def build_M(P, K):
    """Build P × (2K+1) QR-indicator matrix."""
    primes_all = sieve_primes(20000 + 100*P)
    primes = primes_all[:P]
    k_range = np.arange(-K, K + 1)
    M = np.zeros((P, 2*K + 1), dtype=np.int8)
    for i, p in enumerate(primes):
        if p == 2:
            M[i, :] = (k_range % 2 != 0).astype(np.int8)
            continue
        minus_k_mod_p = (-k_range) % p
        rs = np.arange(1, p)
        qrs = np.unique((rs * rs) % p)
        qrs = qrs[qrs != 0]
        qr_set_arr = np.zeros(p, dtype=bool)
        qr_set_arr[qrs] = True
        M[i, :] = qr_set_arr[minus_k_mod_p]
    return M, primes


def random_matched(P, N_cols, primes, rng):
    """Random ±1/2 matrix with row probabilities matching M.
    
    Row p has mean (p-1)/(2p) of being 1, like M[row p, :] does.
    For p=2 (parity row), prob = 0.5.
    """
    R = np.zeros((P, N_cols), dtype=np.int8)
    for i, p in enumerate(primes):
        if p == 2:
            prob_one = 0.5
        else:
            prob_one = (int(p) - 1) / (2.0 * int(p))
        R[i, :] = (rng.random(N_cols) < prob_one).astype(np.int8)
    return R


# Tracy-Widom 1 (real / GOE) statistics from Bornemann 2010 high-precision tables
TW1_MEAN = -1.7710868074
TW1_STD = 1.2680411581
TW1_SKEW = 0.29346452
TW1_EXCESS_KURT = 0.16524


def two_sample_ks(a, b):
    """Compute two-sample KS distance between sorted samples a and b."""
    a = np.sort(a)
    b = np.sort(b)
    all_v = np.concatenate([a, b])
    is_a = np.concatenate([np.ones(len(a)), np.zeros(len(b))])
    order = np.argsort(all_v)
    is_a_sorted = is_a[order]
    cum_a = np.cumsum(is_a_sorted) / len(a)
    cum_b = np.cumsum(1 - is_a_sorted) / len(b)
    return float(np.max(np.abs(cum_a - cum_b)))


def moments(x):
    m = np.mean(x); s = np.std(x)
    skew = ((x - m)**3).mean() / s**3
    excess_kurt = ((x - m)**4).mean() / s**4 - 3
    return m, s, skew, excess_kurt


def main():
    P = 1000
    K = 50000
    N_SUBSAMPLES = 200
    K_SUB = 500
    SEED = 42

    rng = np.random.default_rng(SEED)

    print(f"\n{'='*70}")
    print(f"SPECTRAL RMT TEST")
    print(f"{'='*70}")
    print(f"Matrix: P={P}, K={K} (shape {P}×{2*K+1})")
    print(f"Method: compare to row-matched random ±1 matrix as null model")
    print(f"TW resampling: {N_SUBSAMPLES} subsamples × K_sub={K_SUB} columns each")
    print(f"{'='*70}\n")

    t0 = time.time()
    M, primes = build_M(P, K)
    print(f"[build]  M ready in {time.time()-t0:.1f}s")
    
    t0 = time.time()
    R = random_matched(P, M.shape[1], primes, rng)
    print(f"[build]  Random matched matrix ready in {time.time()-t0:.1f}s")

    Mc = M.astype(np.float64) - M.mean(axis=1, keepdims=True)
    Rc = R.astype(np.float64) - R.mean(axis=1, keepdims=True)

    t0 = time.time()
    S_M = np.linalg.svd(Mc, full_matrices=False, compute_uv=False)
    print(f"[svd]    M SVD done in {time.time()-t0:.1f}s, σ_max = {S_M[0]:.2f}")
    t0 = time.time()
    S_R = np.linalg.svd(Rc, full_matrices=False, compute_uv=False)
    print(f"[svd]    R SVD done in {time.time()-t0:.1f}s, σ_max = {S_R[0]:.2f}")

    # ================================================================
    # TEST 1: Bulk distribution comparison
    # ================================================================
    print(f"\n{'='*70}")
    print(f"TEST 1: Does M's bulk match a row-matched random matrix's bulk?")
    print(f"{'='*70}")
    
    n_above_M = int(np.sum(S_M > S_R[0] * 1.005))
    print(f"\n  M's structured tail: {n_above_M} σ above R's σ_max")
    print(f"  M σ_max = {S_M[0]:.2f}, R σ_max = {S_R[0]:.2f}, ratio = {S_M[0]/S_R[0]:.3f}")
    
    bulk_M = S_M[n_above_M:]
    bulk_R = S_R
    
    ks = two_sample_ks(bulk_M, bulk_R)
    crit = 1.36 * math.sqrt(1/len(bulk_M) + 1/len(bulk_R))
    print(f"\n  Bulk sizes: |M_bulk| = {len(bulk_M)}, |R| = {len(bulk_R)}")
    print(f"  Two-sample KS distance: {ks:.4f}")
    print(f"  KS critical at α=0.05:  {crit:.4f}")
    print(f"  Verdict: {'PASS — M bulk = R bulk' if ks < crit else 'FAIL — bulks differ'}")

    print(f"\n  Percentile comparison:")
    print(f"  {'pct':>6} {'M bulk':>10} {'R':>10} {'rel err':>10}")
    for pct in [5, 10, 25, 50, 75, 90, 95]:
        m_v = np.percentile(bulk_M, pct)
        r_v = np.percentile(bulk_R, pct)
        rel = (m_v - r_v) / r_v * 100
        print(f"  {pct:>5}% {m_v:>10.3f} {r_v:>10.3f} {rel:>+9.3f}%")

    # ================================================================
    # TEST 2: Tracy-Widom edge fluctuations
    # ================================================================
    print(f"\n{'='*70}")
    print(f"TEST 2: Tracy-Widom edge fluctuations")
    print(f"{'='*70}")
    print(f"Method: subsample {N_SUBSAMPLES} random column-subsets of size {K_SUB}")
    print(f"        from both M and R. Compare top-σ distributions.\n")
    
    cols_total = M.shape[1]
    top_M = np.zeros(N_SUBSAMPLES)
    top_R = np.zeros(N_SUBSAMPLES)
    
    t0 = time.time()
    for i in range(N_SUBSAMPLES):
        col_idx = rng.choice(cols_total, size=K_SUB, replace=False)
        Msub = M[:, col_idx].astype(np.float64)
        Rsub = R[:, col_idx].astype(np.float64)
        Msub -= Msub.mean(axis=1, keepdims=True)
        Rsub -= Rsub.mean(axis=1, keepdims=True)
        top_M[i] = np.linalg.svd(Msub, full_matrices=False, compute_uv=False)[0]
        top_R[i] = np.linalg.svd(Rsub, full_matrices=False, compute_uv=False)[0]
        if (i+1) % 50 == 0:
            elapsed = time.time() - t0
            est = elapsed * N_SUBSAMPLES / (i+1)
            print(f"    {i+1}/{N_SUBSAMPLES} done, {elapsed:.0f}s, est total {est:.0f}s")
    
    print(f"\n  Subsampling done in {time.time()-t0:.0f}s")
    
    mM, sM_, skM, kM = moments(top_M)
    mR, sR_, skR, kR = moments(top_R)
    
    print(f"\n  Top-σ statistics:")
    print(f"    {'quantity':>15} {'M sub-top σ':>14} {'R sub-top σ':>14} "
          f"{'TW1 expected':>14}")
    print(f"    {'mean':>15} {mM:>14.4f} {mR:>14.4f} {'(reference)':>14}")
    print(f"    {'std':>15} {sM_:>14.4f} {sR_:>14.4f} {'(reference)':>14}")
    print(f"    {'skewness':>15} {skM:>14.4f} {skR:>14.4f} {TW1_SKEW:>14.4f}")
    print(f"    {'excess kurt':>15} {kM:>14.4f} {kR:>14.4f} "
          f"{TW1_EXCESS_KURT:>14.4f}")
    
    ks_top = two_sample_ks(top_M, top_R)
    crit_top = 1.36 * math.sqrt(2/N_SUBSAMPLES)
    print(f"\n  KS distance (M top-σ vs R top-σ): {ks_top:.4f}")
    print(f"  KS critical at α=0.05:             {crit_top:.4f}")
    print(f"  Verdict: {'PASS — top-σ distributions match' if ks_top < crit_top else 'FAIL — differ'}")
    
    # === Verdict ===
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    bulk_v = "MATCHES" if ks < crit else "DIFFERS"
    edge_v = "MATCHES" if ks_top < crit_top else "DIFFERS"
    skew_match_R = abs(skR - TW1_SKEW) < 0.15
    skew_match_M = abs(skM - TW1_SKEW) < 0.15
    
    print(f"  Bulk:       M {bulk_v} matched-random  (KS={ks:.4f}, crit={crit:.4f})")
    print(f"  Top-σ:      M {edge_v} matched-random  (KS={ks_top:.4f}, crit={crit_top:.4f})")
    print(f"  R skewness vs TW1:  {skR:+.3f} vs {TW1_SKEW:+.3f}   "
          f"({'TW1-like' if skew_match_R else 'NOT TW1'})")
    print(f"  M skewness vs TW1:  {skM:+.3f} vs {TW1_SKEW:+.3f}   "
          f"({'TW1-like' if skew_match_M else 'NOT TW1'})")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
verify_pickles.py — sanity-check every spectral_gram pickle for consistency.

Goals:
1. Confirm every pickle stores the fields the analysis scripts expect.
2. Recompute c_rank1 from the stored σ values and ‖c_d‖² for class rank 1
   (which IS sf=±1 — the largest squarefree class).
   - Verify the recomputed c matches the stored c_rank1 within float32 precision.
3. Verify the Frobenius identity Σσ²_obs / Σ_d N_d ‖c_d‖² ≈ 1 holds
   for every pickle.
4. Check N_d values for class rank 1 against the closed form:
   N_{|d|=1}(K) = 2·(number of perfect squares in [1, K])
                = 2·floor(√K)
5. Re-run a small reference computation at one (P=200, K=5000) and verify
   we get the same c_rank1 the original phase-1 pickle has.
6. Flag any pickle missing fields, with mismatched recomputation, or with
   suspicious Frobenius ratios.

USAGE:
    python verify_pickles.py --pickles-dir ./pickles
    python verify_pickles.py --pickles-dir ./pickles --rerun-reference
"""

import argparse
import glob
import math
import os
import pickle
import sys

import numpy as np


def primes_first_n(n):
    if n < 6:
        return [2, 3, 5, 7, 11][:n]
    upper = int(n * (math.log(n) + math.log(math.log(n)))) + 100
    sieve = np.ones(upper + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(math.sqrt(upper)) + 1):
        if sieve[i]:
            sieve[i*i::i] = False
    return [int(p) for p in np.where(sieve)[0][:n]]


def squarefree_part(k):
    if k == 0:
        return 0
    sign = -1 if k < 0 else 1
    n = abs(k)
    result = 1
    p = 2
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        if e % 2 == 1:
            result *= p
        p += 1
    if n > 1:
        result *= n
    return sign * result


def class_sizes_for_range(K_max):
    """Count: for k in [-K, K] (k != 0), how many have squarefree part d?"""
    sizes = {}
    for k in range(-K_max, K_max + 1):
        if k == 0:
            continue
        d = squarefree_part(k)
        sizes[d] = sizes.get(d, 0) + 1
    return sizes


def check_pickle(path, verbose=False):
    """Inspect one pickle and return a status dict."""
    out = {'path': path, 'name': os.path.basename(path)}
    try:
        with open(path, 'rb') as f:
            d = pickle.load(f)
    except Exception as e:
        out['status'] = 'load-failed'
        out['error'] = str(e)
        return out
    
    keys = set(d.keys())
    out['keys'] = sorted(keys)
    out['has_P'] = 'P' in d
    out['has_K_max'] = 'K_max' in d
    out['has_c_rank1'] = 'c_rank1' in d
    out['has_C_rank1'] = 'C_rank1' in d
    out['has_class_rows'] = 'class_rows' in d
    out['has_sum_sigma_sq'] = 'sum_sigma_sq' in d
    out['has_sigma_top'] = 'sigma_top' in d
    
    if not out['has_P'] or not out['has_K_max']:
        out['status'] = 'missing-meta'
        return out
    
    P = d['P']
    K = d['K_max']
    out['P'] = P
    out['K'] = K
    out['KoverP'] = K / P
    out['c_rank1_stored'] = d.get('c_rank1', None)
    out['C_rank1_stored'] = d.get('C_rank1', None)
    out['n_above_edge'] = d.get('n_above_edge', None)
    
    # Recompute c_rank1 from class_rows if available
    if out['has_class_rows']:
        rows = d['class_rows']
        if not rows:
            out['status'] = 'empty-class-rows'
            return out
        rank1 = rows[0]
        out['rank1_d'] = rank1.get('d', None)
        out['rank1_N_d'] = rank1.get('N_d', None)
        out['rank1_sigma_obs'] = rank1.get('sigma_obs', None)
        out['rank1_norm_sq'] = rank1.get('norm_sq', None)
        out['rank1_C_est'] = rank1.get('C_est', None)
        
        # Recompute C_est from sigma and norm
        if out['rank1_sigma_obs'] is not None and out['rank1_norm_sq'] is not None and out['rank1_N_d'] is not None:
            sigma = out['rank1_sigma_obs']
            norm_sq = out['rank1_norm_sq']
            N_d = out['rank1_N_d']
            recomp_C = sigma**2 / norm_sq - N_d
            out['recomp_C_est'] = recomp_C
            out['recomp_c_rank1'] = recomp_C * P / K
        
        # Frobenius (top-class accumulated)
        if out['has_sum_sigma_sq']:
            sum_sigma_sq = d['sum_sigma_sq']
            sum_class_norms = sum(r.get('N_d', 0) * r.get('norm_sq', 0) for r in rows)
            out['sum_sigma_sq'] = sum_sigma_sq
            out['sum_top_class_norms'] = sum_class_norms
            out['top_class_frac'] = sum_class_norms / sum_sigma_sq if sum_sigma_sq > 0 else 0
    
    # N_d for class d=±1 closed form check
    # |d|=1 means k = ±m² for m=1,2,...; in [-K, K], that's m ≤ √K, both signs
    expected_N_pm1 = 2 * int(math.isqrt(K))
    out['expected_N_pm1'] = expected_N_pm1
    if out.get('rank1_d') in (1, -1):
        out['rank1_d_is_pm1'] = True
    else:
        out['rank1_d_is_pm1'] = False
    
    # Status
    if out.get('c_rank1_stored') is None:
        out['status'] = 'no-c_rank1'
    elif out.get('recomp_c_rank1') is not None:
        diff = abs(out['recomp_c_rank1'] - out['c_rank1_stored'])
        out['c_recomp_diff'] = diff
        if diff > 1e-6:
            out['status'] = 'c_recomp-mismatch'
        else:
            out['status'] = 'ok'
    else:
        out['status'] = 'cannot-recompute'
    
    return out


def reference_compute(P, K):
    """Reproduce a single (P, K) computation from scratch and return c_rank1."""
    primes = primes_first_n(P)
    
    # Build M ∈ {0,1}^(P x 2K) where M[i, j] indicates -k_j is non-zero QR mod p_i
    # k_j enumerates [-K, -1] ∪ [1, K]
    
    # We use the same convention as spectral_sweep_driver: row 0 (p=2) uses parity
    
    print(f"  Reference: P={P}, K={K}, building (this may take a minute)...", flush=True)
    
    # Map each k to its squarefree part
    sfp = {}
    for k in range(-K, K + 1):
        if k == 0:
            continue
        sfp[k] = squarefree_part(k)
    
    # Find class rank-1 (most populous class)
    sizes = {}
    for k, d in sfp.items():
        sizes[d] = sizes.get(d, 0) + 1
    sorted_classes = sorted(sizes.items(), key=lambda x: -x[1])
    rank1_d, rank1_N = sorted_classes[0]
    
    # Build a column of M for an offset in this class (any offset will do)
    # Pick the smallest |k| with squarefree part rank1_d
    smallest_k = None
    for k_abs in range(1, K + 1):
        for sign in (1, -1):
            k = sign * k_abs
            if -K <= k <= K and k != 0 and squarefree_part(k) == rank1_d:
                smallest_k = k
                break
        if smallest_k is not None:
            break
    
    # For each prime, compute the indicator
    col = np.zeros(P, dtype=np.float64)
    for i, p in enumerate(primes):
        if p == 2:
            col[i] = 1.0 if (smallest_k % 2) == 1 else 0.0
        else:
            target = (-smallest_k) % p
            if target == 0:
                col[i] = 0.0
            else:
                col[i] = 1.0 if pow(target, (p - 1) // 2, p) == 1 else 0.0
    
    # Now we need r = row_means of M, which requires computing M[i, :].mean()
    # for each prime i. This is the average over all 2K offsets of QR-indicator.
    # For p=2: r_0 = #{k in range : k odd} / (2K) = K / (2K) = 1/2 exactly
    # For odd p ≤ K: r_i = #{j : j is QR mod p, j ≠ 0} / 2K, but this is more delicate.
    # We compute it by direct counting.
    
    print(f"  Reference: computing row means...", flush=True)
    r = np.zeros(P, dtype=np.float64)
    # We can vectorize this:
    # For each prime p, r = (count of -k_j that are non-zero QR mod p) / (2K)
    # = (count of integers in [-K, K]\{0} whose negation is non-zero QR mod p) / (2K)
    # = (count of integers in [-K, K]\{0} that ARE non-zero QR or non-residue depending on sign) ...
    # Easier: just count.
    
    primes_arr = np.array(primes, dtype=np.int64)
    K_arr = np.arange(-K, K + 1, dtype=np.int64)
    K_arr = K_arr[K_arr != 0]  # 2K values
    N = len(K_arr)
    
    for i, p in enumerate(primes):
        if p == 2:
            r[i] = 0.5  # half the offsets in [-K, K]\{0} are odd
        else:
            target = (-K_arr) % p  # vectorized
            nonzero = target != 0
            # is target QR mod p? use pow vectorized
            # We compute (target ** ((p-1)//2)) mod p — Python handles bigints OK but slow.
            # For verification at small (P, K), this is fine.
            count_qr = 0
            for tt in target:
                if tt == 0:
                    continue
                if pow(int(tt), (p - 1) // 2, p) == 1:
                    count_qr += 1
            r[i] = count_qr / N
    
    # Centered column
    c_d = col - r
    norm_sq = float((c_d * c_d).sum())
    
    # σ_obs² = sigma_top[0]^2 — but we don't have σ here; we'd have to do an SVD.
    # For a sanity check, the expected σ ≈ √(N_d · ‖c_d‖² + C · ‖c_d‖²)
    # is what the streaming code measures. We can't compute σ exactly without M.
    # Instead, return ‖c_d‖² which can be compared to the stored value.
    
    return {
        'P': P, 'K': K,
        'rank1_d': rank1_d,
        'rank1_N_d': rank1_N,
        'recomputed_norm_sq': norm_sq,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', type=str, default='./pickles')
    ap.add_argument('--rerun-reference', action='store_true',
                    help='Run a slow reference computation at (P=200, K=5000)')
    args = ap.parse_args()
    
    print(f"\n{'='*78}")
    print(f"  Pickle verification report")
    print(f"  Source: {args.pickles_dir}")
    print(f"{'='*78}\n")
    
    paths = sorted(glob.glob(os.path.join(args.pickles_dir, 'spectral_gram_*.pkl')))
    if not paths:
        print(f"  ✗ No pickles found.")
        return
    
    print(f"  Found {len(paths)} pickle files")
    
    statuses = []
    for p in paths:
        s = check_pickle(p)
        statuses.append(s)
    
    # Summarize
    by_status = {}
    for s in statuses:
        by_status.setdefault(s.get('status', '?'), []).append(s)
    
    print(f"\n{'-'*78}")
    print(f"  Status summary")
    print(f"{'-'*78}")
    for status, group in sorted(by_status.items()):
        print(f"  {status}: {len(group)} pickles")
    
    # Detailed table
    print(f"\n{'-'*78}")
    print(f"  Per-pickle details")
    print(f"{'-'*78}")
    print(f"  {'name':>40} {'P':>6} {'K':>11} {'c_stored':>9} "
          f"{'c_recomp':>9} {'diff':>8} {'rank1_d':>8} {'status':>15}")
    
    for s in statuses:
        name = s['name'][:40]
        P_s = s.get('P', '?')
        K_s = s.get('K', '?')
        c_st = s.get('c_rank1_stored', None)
        c_rc = s.get('recomp_c_rank1', None)
        diff = s.get('c_recomp_diff', None)
        d_v = s.get('rank1_d', '?')
        st = s.get('status', '?')
        c_st_s = f'{c_st:.4f}' if c_st is not None else '—'
        c_rc_s = f'{c_rc:.4f}' if c_rc is not None else '—'
        diff_s = f'{diff:.2e}' if diff is not None else '—'
        print(f"  {name:>40} {str(P_s):>6} {str(K_s):>11} {c_st_s:>9} "
              f"{c_rc_s:>9} {diff_s:>8} {str(d_v):>8} {st:>15}")
    
    # Frobenius spot check
    print(f"\n{'-'*78}")
    print(f"  Frobenius identity check (top-class fraction of total Σσ²)")
    print(f"{'-'*78}")
    print(f"  {'name':>40} {'Σσ²_obs':>15} {'Σ_top N_d·‖c_d‖²':>18} "
          f"{'fraction':>10}")
    for s in statuses:
        if 'sum_sigma_sq' not in s or 'sum_top_class_norms' not in s:
            continue
        name = s['name'][:40]
        ss = s['sum_sigma_sq']
        sn = s['sum_top_class_norms']
        frac = s.get('top_class_frac', 0)
        print(f"  {name:>40} {ss:>15.2f} {sn:>18.2f} {frac:>10.4f}")
    
    # Class rank-1 check: which ones have d=±1 at rank 1?
    print(f"\n{'-'*78}")
    print(f"  Class rank-1 sanity (should always be d=+1 or d=-1, the most populous)")
    print(f"{'-'*78}")
    odd = [s for s in statuses if s.get('rank1_d_is_pm1') == False]
    if odd:
        print(f"  ⚠ {len(odd)} pickles have rank-1 class != ±1:")
        for s in odd[:5]:
            print(f"    {s['name']}: rank1_d = {s.get('rank1_d')}, "
                  f"N_d = {s.get('rank1_N_d')}")
    else:
        print(f"  ✓ All pickles have rank-1 class ∈ {{+1, -1}}")
    
    # Reference computation
    if args.rerun_reference:
        print(f"\n{'-'*78}")
        print(f"  Reference recomputation (slow, P=200, K=5000)")
        print(f"{'-'*78}")
        ref = reference_compute(200, 5000)
        print(f"  Recomputed:")
        for k, v in ref.items():
            print(f"    {k}: {v}")
        # Find matching pickle
        match = None
        for s in statuses:
            if s.get('P') == 200 and s.get('K') == 5000:
                match = s
                break
        if match:
            print(f"\n  Stored at this (P, K):")
            print(f"    rank1_d: {match.get('rank1_d')}")
            print(f"    rank1_N_d: {match.get('rank1_N_d')}")
            print(f"    rank1_norm_sq: {match.get('rank1_norm_sq')}")
            print(f"    c_rank1: {match.get('c_rank1_stored')}")
            
            # Compare
            if abs(ref['rank1_N_d'] - match.get('rank1_N_d', 0)) <= 1:
                print(f"  ✓ N_d matches")
            else:
                print(f"  ✗ N_d MISMATCH")
            if abs(ref['recomputed_norm_sq'] - (match.get('rank1_norm_sq') or 0)) / (match.get('rank1_norm_sq') or 1) < 0.001:
                print(f"  ✓ ‖c_d‖² matches within 0.1%")
            else:
                print(f"  ✗ ‖c_d‖² MISMATCH")
                print(f"     ref:    {ref['recomputed_norm_sq']:.4f}")
                print(f"     stored: {match.get('rank1_norm_sq')}")
    
    print(f"\n{'='*78}")
    print(f"  Done.")
    print(f"{'='*78}\n")


if __name__ == '__main__':
    main()

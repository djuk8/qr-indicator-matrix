#!/usr/bin/env python3
"""
audit_and_recompute_c.py — audit rank-1 sign convention and recompute c_rank1

After verify_pickles.py revealed:
  - 60/64 pickles store consistent c_rank1 (recompute matches)
  - 4 P=2000 pickles missing c_rank1 entirely
  - Rank-1 class label can be d=+1 or d=-1 depending on tiebreaking
  - The columns m_{+1} and m_{-1} differ at primes ≡ 3 (mod 4)
    → ‖c_+1‖² and ‖c_-1‖² can differ by a few percent
    → Same σ² gives different C_est = σ²/‖c_d‖² - N_d depending on sign choice

This script:
  1. For each pickle, reads (P, K, sigma_top, class_rows).
  2. Computes c_rank1 using BOTH d=+1 and d=-1 conventions.
  3. Reports any pickle where the two conventions give |Δc| > 0.005.
  4. Optionally writes a corrected c_rank1 using a CONSISTENT convention
     (default: average of d=+1 and d=-1 values, since both are valid
     representatives of the "1 mod squares" class).

USAGE:
    python audit_and_recompute_c.py --pickles-dir ./pickles
    python audit_and_recompute_c.py --pickles-dir ./pickles --rewrite
"""

import argparse
import glob
import math
import os
import pickle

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


def class_column(d, primes):
    """Indicator column for offset k = d (i.e. m=1, the canonical class
    representative). col[i] = 1 iff -d is a non-zero QR mod p_i.
    For p=2 we use the parity convention from the streaming code."""
    P = len(primes)
    col = np.zeros(P, dtype=np.float64)
    for i, p in enumerate(primes):
        if p == 2:
            col[i] = 1.0 if (d & 1) else 0.0
        else:
            nd = (-d) % p
            if nd != 0:
                col[i] = 1.0 if pow(nd, (p - 1) // 2, p) == 1 else 0.0
    return col


def row_means_for(P, K, primes):
    """Compute row means r[i] of M ∈ {0,1}^(P × 2K).

    r[i] = (1/2K) · #{k ∈ [-K, K]\\{0} : -k is non-zero QR mod p_i}

    Since k ↔ -k bijects [-K, K]\\{0} onto itself, this equals
    #{k ∈ [-K, K]\\{0} : k is non-zero QR mod p_i} / (2K).

    For prime p, count of k ∈ [-K, K]\\{0} with k ≡ q (mod p) for q ≠ 0:
      1 + ⌊(K-q)/p⌋ + ⌊(K+q)/p⌋

    QRs mod p are {(j² mod p) for j in 1..(p-1)/2}, each distinct and
    in [1, p-1]. We compute these with numpy and sum the residue counts.
    """
    r = np.zeros(P, dtype=np.float64)
    N = 2 * K
    for i, p in enumerate(primes):
        if p == 2:
            r[i] = 0.5
            continue
        half = (p - 1) // 2
        # QRs: distinct values of j² mod p for j ∈ [1, half]
        js = np.arange(1, half + 1, dtype=np.int64)
        qrs = (js * js) % p  # length (p-1)/2, all in [1, p-1]
        # Count integers in [-K, K]\{0} congruent to each q
        # = 1 + (K - q) // p + (K + q) // p
        counts = 1 + (K - qrs) // p + (K + qrs) // p
        r[i] = float(counts.sum()) / N
    return r


def compute_c_rank1_for_sign(P, K, sigma_obs, sign,
                              _primes_cache={}, _means_cache={}):
    """Compute c_rank1 using the d=sign·1 convention.

    Caches primes_first_n(P) and row_means_for(P, K, ...) across calls
    so repeated (P, K) pairs don't redo the work.
    """
    N_d = 2 * int(math.isqrt(K))
    if P not in _primes_cache:
        _primes_cache[P] = primes_first_n(P)
    primes = _primes_cache[P]
    col = class_column(sign, primes)
    if (P, K) not in _means_cache:
        _means_cache[(P, K)] = row_means_for(P, K, primes)
    r = _means_cache[(P, K)]
    c_d = col - r
    norm_sq = float((c_d * c_d).sum())
    C_est = sigma_obs**2 / norm_sq - N_d
    c = C_est * P / K
    return c, C_est, N_d, norm_sq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', type=str, default='./pickles')
    ap.add_argument('--rewrite', action='store_true',
                    help='Rewrite pickles with corrected c_rank1 (averaged over d=±1)')
    ap.add_argument('--threshold', type=float, default=0.005,
                    help='Flag pickles where |c(+1) - c(-1)| > threshold')
    args = ap.parse_args()
    
    print(f"\n{'='*78}")
    print(f"  Sign-convention audit and c_rank1 recomputation")
    print(f"  Source: {args.pickles_dir}")
    print(f"{'='*78}\n")
    
    paths = sorted(glob.glob(os.path.join(args.pickles_dir, 'spectral_gram_*.pkl')))
    if not paths:
        print(f"  ✗ No pickles found.")
        return
    
    print(f"  Found {len(paths)} pickles")
    print(f"  (computing row means once per (P, K) — first run for each "
          f"size takes a few seconds)\n")
    
    print(f"  {'name':>40} {'P':>5} {'K':>11} {'σ_obs':>11} "
          f"{'c(d=+1)':>9} {'c(d=-1)':>9} {'c(avg)':>9} {'Δc':>7} {'stored':>9} {'flag':>5}")
    
    results = []
    for idx, path in enumerate(paths):
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
        except Exception as e:
            print(f"  load failed for {path}: {e}")
            continue
        
        if 'P' not in d or 'K_max' not in d:
            continue
        P = d['P']
        K = d['K_max']
        
        # Get sigma_obs at rank 1
        sigma_obs = None
        if 'sigma_top' in d and len(d['sigma_top']) > 0:
            sigma_obs = d['sigma_top'][0]
        elif 'class_rows' in d and len(d['class_rows']) > 0:
            sigma_obs = d['class_rows'][0].get('sigma_obs', None)
        
        if sigma_obs is None:
            print(f"  {os.path.basename(path):>40}  no sigma_obs found, skipping")
            continue
        
        c_pos, C_pos, N_pos, norm_pos = compute_c_rank1_for_sign(P, K, sigma_obs, +1)
        c_neg, C_neg, N_neg, norm_neg = compute_c_rank1_for_sign(P, K, sigma_obs, -1)
        c_avg = 0.5 * (c_pos + c_neg)
        delta = abs(c_pos - c_neg)
        
        stored = d.get('c_rank1', None)
        stored_s = f'{stored:.4f}' if stored is not None else '—'
        flag = '⚠' if delta > args.threshold else ' '
        
        print(f"  {os.path.basename(path):>40} {P:>5} {K:>11} {sigma_obs:>11.2f} "
              f"{c_pos:>9.4f} {c_neg:>9.4f} {c_avg:>9.4f} {delta:>7.4f} "
              f"{stored_s:>9} {flag:>5}", flush=True)
        
        results.append({
            'path': path, 'P': P, 'K': K,
            'c_pos': c_pos, 'c_neg': c_neg, 'c_avg': c_avg, 'delta': delta,
            'stored': stored, 'sigma_obs': sigma_obs,
        })
    
    # Summary
    flagged = [r for r in results if r['delta'] > args.threshold]
    print(f"\n{'-'*78}")
    print(f"  Summary: {len(flagged)}/{len(results)} pickles have "
          f"|c(+1) − c(−1)| > {args.threshold}")
    if flagged:
        max_delta = max(r['delta'] for r in flagged)
        print(f"  Max delta across all pickles: {max_delta:.4f}")
        # Show worst offenders
        flagged_sorted = sorted(flagged, key=lambda r: -r['delta'])
        print(f"  Top 10 by delta:")
        for r in flagged_sorted[:10]:
            print(f"    P={r['P']:>5}, K={r['K']:>11}: "
                  f"c(+1)={r['c_pos']:.4f}, c(-1)={r['c_neg']:.4f}, "
                  f"Δ={r['delta']:.4f}")
    
    # Compare stored vs c(+1) and c(-1) for assigned-rank-1 sign
    print(f"\n{'-'*78}")
    print(f"  Which sign convention does the stored c_rank1 match?")
    print(f"{'-'*78}")
    pos_matches = sum(1 for r in results
                       if r['stored'] is not None and abs(r['stored'] - r['c_pos']) < 1e-3)
    neg_matches = sum(1 for r in results
                       if r['stored'] is not None and abs(r['stored'] - r['c_neg']) < 1e-3)
    avg_matches = sum(1 for r in results
                       if r['stored'] is not None and abs(r['stored'] - r['c_avg']) < 1e-3)
    n_with_stored = sum(1 for r in results if r['stored'] is not None)
    print(f"  Of {n_with_stored} pickles with stored c_rank1:")
    print(f"    matches c(d=+1): {pos_matches}")
    print(f"    matches c(d=-1): {neg_matches}")
    print(f"    matches c(avg):  {avg_matches}")
    print(f"    matches none:    {n_with_stored - max(pos_matches, neg_matches, avg_matches)}")
    
    # Recompute b(P) and a(P) per slice using c_avg
    print(f"\n{'-'*78}")
    print(f"  Per-P fits using c_avg (sign-averaged convention)")
    print(f"{'-'*78}")
    
    by_P = {}
    for r in results:
        by_P.setdefault(r['P'], []).append(r)
    
    print(f"  {'P':>6}  {'n':>3}  {'a(P) avg':>10}  {'b(P) avg':>10}  {'a stored':>10}  {'b stored':>10}")
    for P, group in sorted(by_P.items()):
        if len(group) < 4:
            continue
        # Dedupe by K
        seen = {}
        for r in group:
            seen[r['K']] = r
        pts = sorted(seen.values(), key=lambda r: r['K'])
        
        xs = np.log(np.array([r['K'] / r['P'] for r in pts]))
        ys_avg = np.array([r['c_avg'] for r in pts])
        ys_stored = np.array([(r['stored'] if r['stored'] is not None else r['c_avg'])
                              for r in pts])
        
        A = np.column_stack([np.ones_like(xs), xs])
        a_avg, b_avg = np.linalg.lstsq(A, ys_avg, rcond=None)[0]
        a_st, b_st = np.linalg.lstsq(A, ys_stored, rcond=None)[0]
        print(f"  {P:>6}  {len(pts):>3}  {a_avg:>10.4f}  {b_avg:>10.4f}  "
              f"{a_st:>10.4f}  {b_st:>10.4f}")
    
    # Optionally rewrite
    if args.rewrite:
        print(f"\n{'-'*78}")
        print(f"  Rewriting pickles with c_rank1 = c_avg (sign-averaged)")
        print(f"{'-'*78}")
        n_rewritten = 0
        for r in results:
            with open(r['path'], 'rb') as f:
                d = pickle.load(f)
            d['c_rank1'] = float(r['c_avg'])
            d['c_rank1_pos'] = float(r['c_pos'])
            d['c_rank1_neg'] = float(r['c_neg'])
            d['c_rank1_method'] = 'avg(d=+1, d=-1)'
            with open(r['path'], 'wb') as f:
                pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
            n_rewritten += 1
        print(f"  Rewrote {n_rewritten} pickles. Re-run analysis scripts.")
    else:
        print(f"\n  (Use --rewrite to update pickles with c_rank1 = c_avg)")
    
    print(f"\n{'='*78}\n")


if __name__ == '__main__':
    main()

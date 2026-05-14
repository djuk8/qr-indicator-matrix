#!/usr/bin/env python3
"""
verify_norm_sq_baseline.py — quick numerical check of §2.1 of the
heuristic derivation framework.

Claim: ‖c_d‖² → P/4 as K → ∞ for class d = ±1.

The rationale: c_d[i] = (m_d[i] − r[i]) and for odd primes p_i ∤ d,
  m_d[i] = (1 + χ_{-d}(p_i))/2
so the deviation from 1/2 is ±1/2 in a sign-controlled way. The square
of each deviation is 1/4, summed over P primes gives P/4.

The row-mean r[i] also approaches 1/2 as K → ∞, with finite-K
corrections of order O(1/K).

Hypothesis: ratio ‖c_d‖² / (P/4) → 1 as K → ∞, deviation scales as
some negative power of K (probably 1/K or 1/K² depending on convention).

This script reads the stored ‖c_d‖² from every pickle and reports:
  - ratio = ‖c_d‖² / (P/4)
  - deviation = ratio - 1 (positive or negative)
  - tabulated by P and K to look for systematic behavior

USAGE:
    python verify_norm_sq_baseline.py --pickles-dir ./pickles
"""

import argparse
import glob
import math
import os
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', default='./pickles')
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.pickles_dir, 'spectral_gram_*.pkl')))
    
    print(f'\n{"=" * 90}')
    print(f'  Verifying ‖c_d‖² → P/4 as K → ∞   (§2.1 of phase-A derivation)')
    print(f'{"=" * 90}\n')

    records = []
    for path in paths:
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
        except Exception:
            continue
        if 'P' not in d or 'K_max' not in d:
            continue
        if 'class_rows' not in d or not d['class_rows']:
            continue
        rank1 = d['class_rows'][0]
        norm_sq = rank1.get('norm_sq')
        rank1_d = rank1.get('d')
        N_d = rank1.get('N_d')
        if norm_sq is None or rank1_d is None:
            continue
        # Only look at d = ±1 (where the derivation is cleanest)
        if rank1_d not in (1, -1):
            continue
        P = d['P']
        K = d['K_max']
        ratio = norm_sq / (P / 4.0)
        deviation = ratio - 1.0
        records.append({
            'P': P, 'K': K, 'KoverP': K / P,
            'd': rank1_d, 'N_d': N_d,
            'norm_sq': norm_sq,
            'expected': P / 4.0,
            'ratio': ratio, 'deviation': deviation,
        })

    if not records:
        print(f'  No usable pickles found in {args.pickles_dir}')
        return

    print(f'  Found {len(records)} pickles with class d ∈ {{+1, -1}}')
    print(f'\n  P range: {min(r["P"] for r in records)} – {max(r["P"] for r in records)}')
    print(f'  K range: {min(r["K"] for r in records)} – {max(r["K"] for r in records)}\n')

    # Group by P, show how ratio changes with K
    by_P = {}
    for r in records:
        by_P.setdefault(r['P'], []).append(r)

    print(f'{"-" * 90}')
    print(f'  Per-(P, K) detail — does ratio approach 1 as K grows?')
    print(f'{"-" * 90}')
    print(f'  {"P":>6} {"K":>11} {"K/P":>6}  {"‖c‖²":>11} {"P/4":>11}  '
          f'{"ratio":>8}  {"dev = ratio − 1":>16}')

    for P in sorted(by_P.keys()):
        rows = sorted(by_P[P], key=lambda r: r['K'])
        for r in rows:
            print(f'  {r["P"]:>6} {r["K"]:>11} {r["KoverP"]:>6.0f}  '
                  f'{r["norm_sq"]:>11.4f} {r["expected"]:>11.4f}  '
                  f'{r["ratio"]:>8.5f}  {r["deviation"]:>+16.5f}')
        print()

    # Summary stats: how does deviation scale?
    print(f'{"-" * 90}')
    print(f'  Summary: does deviation shrink with K?')
    print(f'{"-" * 90}')

    # Fit deviation vs 1/K and 1/K²
    devs = np.array([r['deviation'] for r in records])
    Ks = np.array([r['K'] for r in records], dtype=float)
    Ps = np.array([r['P'] for r in records], dtype=float)

    print(f'  All deviations: mean = {devs.mean():+.6f}, '
          f'std = {devs.std():.6f}')
    print(f'  Range: min = {devs.min():+.6f}, max = {devs.max():+.6f}')

    # Try fitting deviation = c/K^α for various α
    abs_devs = np.abs(devs) + 1e-12  # avoid log(0)
    log_K = np.log(Ks)
    log_dev = np.log(abs_devs)

    # log|dev| = log|c| - α·log(K)
    A = np.column_stack([np.ones_like(log_K), log_K])
    coef, *_ = np.linalg.lstsq(A, log_dev, rcond=None)
    log_c, neg_alpha = coef
    alpha = -neg_alpha
    fit_c = math.exp(log_c)
    print(f'\n  Fit |deviation| = c · K^(−α):')
    print(f'    α = {alpha:+.3f}  (theory says α = 1 if finite-K correction is O(1/K))')
    print(f'    c = {fit_c:.4f}')

    # Now try the P-dependence: is the deviation P-independent or not?
    print(f'\n  How does deviation depend on P at similar K/P?')
    by_KP = {}
    for r in records:
        kp = round(r['KoverP'])
        by_KP.setdefault(kp, []).append(r)

    for kp in sorted(by_KP.keys()):
        rows = sorted(by_KP[kp], key=lambda r: r['P'])
        if len(rows) < 3:
            continue
        print(f'\n  K/P ≈ {kp}:')
        print(f'    {"P":>6}  {"deviation":>14}')
        for r in rows:
            print(f'    {r["P"]:>6}  {r["deviation"]:>+14.6f}')

    # Bottom line
    print(f'\n{"=" * 90}')
    print(f'  CONCLUSION')
    print(f'{"=" * 90}')
    max_dev = max(abs(d) for d in devs)
    if max_dev < 0.001:
        print(f'  ✓ All pickles show ratio within 0.1% of 1.0 (max |dev| = {max_dev:.5f})')
        print(f'    §2.1 confirmed: ‖c_d‖² ≈ P/4 at the precision we measure.')
    elif max_dev < 0.01:
        print(f'  ✓ Most pickles within 1% (max |dev| = {max_dev:.5f}).')
        print(f'    §2.1 likely correct, but finite-K corrections are visible.')
    else:
        print(f'  ⚠ Some deviations > 1% (max |dev| = {max_dev:.5f}).')
        print(f'    The "P/4" baseline may not hold cleanly. Investigate.')

    print(f'\n  Next: characterize the finite-K correction shape')
    print(f'  (current fit: |dev| ≈ {fit_c:.4f} · K^(−{alpha:.2f}))')
    print(f'\n{"=" * 90}\n')


if __name__ == '__main__':
    main()

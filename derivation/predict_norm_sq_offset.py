#!/usr/bin/env python3
"""
predict_norm_sq_offset.py — Step 2 of Phase A derivation.

Empirical observation: ‖c_{d=+1}‖² ≈ P/4 − 0.117, where the offset is
essentially K-independent.

Analytical decomposition (from §2.1 of derivation_phase_A.md):
  c_d[i] = (m_d[i] − 1/2) − (r[i] − 1/2)
        = χ_{-1}(p_i)/2 − (r[i] − 1/2)        for odd p_i, d=+1
  ‖c_d‖² = diag + p_mean - cross
  where
    diag    = Σ_i (m_d[i] − 1/2)²        ≈ P/4 + corrections for p=2 and p|d
    p_mean  = Σ_i (r[i] − 1/2)²          → Σ_odd 1/(4p_i²)
    cross   = 2 Σ_i (m_d[i] − 1/2)(r[i] − 1/2)
            ≈ Σ_odd χ_{-1}(p_i)/(2p_i) · (-1) flip sign carefully

Predicted offset:
  ‖c_d‖² − P/4 = (diag − P/4) + p_mean − cross

This script computes each component analytically (using the actual primes
and the limit r[i] → 1/2 − 1/(2p_i)) for each P in the dataset, and
compares to the empirical offset from the pickles.

USAGE:
    python predict_norm_sq_offset.py --pickles-dir ./pickles
"""

import argparse
import glob
import os
import pickle

import numpy as np


# Sieve of Eratosthenes — needs enough primes for the largest P
def primes_first_n(n, upper_bound=2_000_000):
    """Return the first n primes."""
    sieve = np.ones(upper_bound, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(upper_bound ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    ps = np.flatnonzero(sieve)
    if len(ps) < n:
        raise ValueError(f"Sieve upper bound {upper_bound} too small for {n} primes")
    return ps[:n].tolist()


def legendre_minus1(p):
    """χ_{-1}(p) = +1 if p ≡ 1 mod 4, -1 if p ≡ 3 mod 4, 0 if p=2."""
    if p == 2:
        return 0
    return 1 if p % 4 == 1 else -1


def predicted_offset(P, d=1):
    """Predict ‖c_d‖² − P/4 from the analytical decomposition.

    For d = +1, no primes divide d. The decomposition is:
      ‖c_d‖² = Σ (m_d[i] − r[i])²
             = Σ [(m_d[i] − 1/2) − (r[i] − 1/2)]²
             = Σ (m_d − 1/2)² + Σ (r − 1/2)² − 2 Σ (m_d − 1/2)(r − 1/2)

    For odd p with d=+1:
      m_d[i] − 1/2 = χ_{-1}(p) / 2
      r[i] − 1/2 = − 1/(2 p) + O(1/K)  (in the K → ∞ limit)

    So:
      (m_d − 1/2)² = 1/4  for odd p
      (r − 1/2)² → 1/(4 p²)  for odd p
      (m_d − 1/2)(r − 1/2) = (χ/2)(−1/(2p)) = −χ/(4p)

    For p=2 with d=+1 (odd):
      m_d[1] = 1 (since d=1 is odd), m_d − 1/2 = +1/2
      r[1] = K/(2K) = 1/2 exactly, r − 1/2 = 0
      So (m_d − 1/2)² = 1/4, p_mean contrib = 0, cross contrib = 0

    Summing:
      Σ (m_d − 1/2)² = P/4  (exactly, contributions from all P primes)
      Σ (r − 1/2)² = Σ_{p odd, p≤p_P} 1/(4 p²)
      Σ (m_d − 1/2)(r − 1/2) = Σ_{p odd, p≤p_P} −χ_{-1}(p)/(4 p)

    ‖c_d‖² − P/4 = Σ_{p odd} 1/(4p²) − 2 · Σ_{p odd} −χ_{-1}(p)/(4p)
                = Σ_{p odd} 1/(4p²) + Σ_{p odd} χ_{-1}(p)/(2p)
    """
    ps = primes_first_n(P)
    odd_ps = [p for p in ps if p > 2]

    diag_offset = 0.0  # contribution to (diag − P/4); should be 0 by construction
    p_mean = 0.0
    cross_signed = 0.0

    for p in odd_ps:
        chi = legendre_minus1(p)
        p_mean += 1.0 / (4.0 * p * p)
        # The cross term contribution to ‖c_d‖² is +Σ_odd χ/(2p)
        # (sign analysis: -2·(χ/2)·(-1/(2p)) = +χ/(2p))
        cross_signed += chi / (2.0 * p)

    predicted = p_mean + cross_signed
    return {
        'p_mean': p_mean,
        'cross_signed': cross_signed,
        'predicted_offset': predicted,
        'last_prime': ps[-1] if ps else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', default='./pickles')
    args = ap.parse_args()

    # Find one pickle per P (any K — offset is K-independent)
    paths = sorted(glob.glob(os.path.join(args.pickles_dir, 'spectral_gram_*.pkl')))
    by_P = {}
    for p in paths:
        try:
            with open(p, 'rb') as f:
                d = pickle.load(f)
        except Exception:
            continue
        if 'P' not in d or 'class_rows' not in d or not d['class_rows']:
            continue
        rank1 = d['class_rows'][0]
        if rank1.get('d') not in (1, -1):
            continue
        if rank1.get('norm_sq') is None:
            continue
        P = d['P']
        # Use the largest-K pickle for this P (best convergence)
        if P not in by_P or d['K_max'] > by_P[P]['K_max']:
            by_P[P] = d

    if not by_P:
        print(f'No usable pickles in {args.pickles_dir}')
        return

    print(f'\n{"=" * 95}')
    print(f'  Predicting ‖c_d‖² − P/4 from analytical decomposition (§2.1)')
    print(f'  Using the largest-K pickle for each P')
    print(f'{"=" * 95}\n')

    print(f'  {"P":>6}  {"empirical":>12}  {"p_mean":>10}  '
          f'{"cross":>11}  {"predicted":>12}  {"emp − pred":>12}')
    print(f'  {"":>6}  {"offset":>12}  {"Σ 1/(4p²)":>10}  '
          f'{"Σ χ/(2p)":>11}  {"offset":>12}  {"residual":>12}')
    print(f'  ' + '-' * 87)

    rows = []
    for P in sorted(by_P.keys()):
        d = by_P[P]
        rank1 = d['class_rows'][0]
        norm_sq = rank1['norm_sq']
        emp_offset = norm_sq - P / 4.0

        pred = predicted_offset(P, d=rank1['d'])
        residual = emp_offset - pred['predicted_offset']

        rows.append({
            'P': P,
            'K': d['K_max'],
            'empirical_offset': emp_offset,
            'p_mean': pred['p_mean'],
            'cross_signed': pred['cross_signed'],
            'predicted': pred['predicted_offset'],
            'residual': residual,
        })

        print(f'  {P:>6}  {emp_offset:>+12.6f}  {pred["p_mean"]:>10.6f}  '
              f'{pred["cross_signed"]:>+11.6f}  {pred["predicted_offset"]:>+12.6f}  '
              f'{residual:>+12.6f}')

    # Summary
    print(f'\n  ' + '-' * 87)
    residuals = np.array([r['residual'] for r in rows])
    emps = np.array([r['empirical_offset'] for r in rows])
    preds = np.array([r['predicted'] for r in rows])

    print(f'  Residual stats:')
    print(f'    mean: {residuals.mean():+.6f}')
    print(f'    std:  {residuals.std():.6f}')
    print(f'    range: [{residuals.min():+.6f}, {residuals.max():+.6f}]')

    # Relative match
    rel_match = 1.0 - np.abs(residuals).mean() / np.abs(emps).mean()
    print(f'    average match: {rel_match:.1%} of empirical offset explained')

    # Does residual depend on P?  Look for P-trend
    P_arr = np.array([r['P'] for r in rows], dtype=float)
    log_P_arr = np.log(P_arr)
    # Fit residual = a + b·log(P) — see if there's a log-P trend
    if len(rows) >= 5:
        A = np.column_stack([np.ones_like(P_arr), log_P_arr])
        coef, *_ = np.linalg.lstsq(A, residuals, rcond=None)
        intercept, slope = coef
        print(f'\n  Residual vs log(P) linear fit:')
        print(f'    intercept = {intercept:+.5f}')
        print(f'    slope     = {slope:+.5f}')
        if abs(slope) < 0.001:
            print(f'    → residual is essentially P-independent')
        else:
            print(f'    → residual has P-trend; suggests missing term')

    # Asymptotic predicted offset (P → ∞)
    # p_mean → (1/4)·(P(2) - 1/4) = (1/4)·(0.4522 - 0.25) ≈ 0.0506
    # cross → log L(1, χ_{-1}) - constant from Mertens with character
    print(f'\n  Asymptotic values (P → ∞):')
    print(f'    p_mean    → (1/4)·(P(2) − 1/4) ≈ 0.05057')
    print(f'      [P(2) = Σ over all primes of 1/p² ≈ 0.45224]')
    print(f'    cross     → ??? (related to L(1, χ_{{-1}}) = π/4)')
    print(f'    predicted offset → ???')

    last_row = rows[-1]
    print(f'\n  At largest P = {last_row["P"]} (the most asymptotic value we have):')
    print(f'    empirical:  {last_row["empirical_offset"]:+.5f}')
    print(f'    predicted:  {last_row["predicted"]:+.5f}')
    print(f'    p_mean:     {last_row["p_mean"]:+.5f}')
    print(f'    cross:      {last_row["cross_signed"]:+.5f}')

    print(f'\n{"=" * 95}')
    print(f'  INTERPRETATION')
    print(f'{"=" * 95}')
    if abs(residuals).mean() < 0.001:
        print(f'  ✓ The structural decomposition fully predicts the offset.')
        print(f'    No missing terms; ‖c_d‖² analytically understood.')
    elif abs(residuals).mean() / abs(emps).mean() < 0.10:
        print(f'  ~ Decomposition predicts ~{rel_match:.0%} of the offset.')
        print(f'    Residuals are small but nonzero — minor missing terms.')
        print(f'    Worth investigating but the leading-order story is correct.')
    else:
        print(f'  ⚠ Decomposition explains only ~{rel_match:.0%} of the offset.')
        print(f'    Significant missing terms; check the sign analysis above.')

    print(f'\n  Next: if residual is small, move to Step 3 (σ_top derivation).')
    print(f'  If residual is large or has P-trend, identify the missing piece.')
    print(f'{"=" * 95}\n')


if __name__ == '__main__':
    main()

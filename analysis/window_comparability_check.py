#!/usr/bin/env python3
"""
window_comparability_check.py — is b(P) contaminated by fit-window width?

THE PROBLEM
-----------
We tabulate b(P) as the slope of c(K,P) = a(P) + b(P)*log(K/P), fit per P-slice.
But each P-slice has a different K/P window:
    P=200..5000   : K/P up to 8000   (n=9)
    P=7000,10000  : K/P up to 4000   (n=8)
    P=15000,20000 : K/P up to 2000   (n=7)
    P=30000       : K/P up to 1000   (n=6)
    P=50000       : K/P up to 200    (n=4)

We watched b(P=30000) move from 0.0371 to 0.0335 just by extending its window
from K/P<=500 to K/P<=1000. If the c-vs-log(K/P) relation has even slight
curvature, then a narrow window samples a different local slope than a wide
window -- and since window width is correlated with P, some of the apparent
"b decreases with P" could actually be "b decreases with window width".

THE TEST
--------
For every P-slice, re-fit b on a sequence of nested K/P windows:
    [25, 200], [25, 500], [25, 1000], [25, 2000], [25, 4000], [25, 8000]
(each truncated to whatever the slice actually has).

Then:
  1. For slices that HAVE wide windows, show how much b moves as the window
     grows. If b is stable, the window effect is negligible. If b drifts
     systematically, the window effect is real.
  2. Re-extract the cross-P b(P) curve on a COMMON window (the widest window
     that every slice shares -- currently K/P <= 200) and compare the inv-sqrt-P
     fit to the full-window version. If the asymptotic b_inf and the shape are
     robust, we're fine. If they shift materially, the paper's section 3.5
     needs the common-window treatment.
  3. Fit per-slice curvature: c = a + b*log(K/P) + e*log^2(K/P). Report e.
     If e is small and roughly P-independent, the linear b is well-defined.
     If e varies with P, the curvature itself is a finding.

USAGE
    python window_comparability_check.py --pickles-dir ./pickles --depth 30
"""

import argparse
import glob
import math
import os
import pickle

import numpy as np


def load_runs(pickles_dir, depth):
    paths = sorted(glob.glob(os.path.join(pickles_dir, 'spectral_gram_*.pkl')))
    runs = []
    for p in paths:
        try:
            with open(p, 'rb') as f:
                d = pickle.load(f)
        except Exception:
            continue
        if 'P' not in d or 'K_max' not in d:
            continue
        c_at_depth = None
        if depth == 1:
            c_at_depth = d.get('c_rank1')
        elif 'depths' in d and depth in d['depths']:
            c_at_depth = d['depths'][depth][1]
        if c_at_depth is None:
            continue
        d['c_used'] = c_at_depth
        d.setdefault('KoverP', d['K_max'] / d['P'])
        runs.append(d)
    return runs


def fit_linear(xs, ys):
    """Fit y = a + b*x. Return (a, b, r2)."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    A = np.column_stack([np.ones_like(xs), xs])
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    a, b = coef
    resid = ys - A @ coef
    ss_tot = np.sum((ys - ys.mean()) ** 2) if len(ys) > 1 else 1.0
    r2 = 1 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else 1.0
    return float(a), float(b), float(r2)


def fit_quadratic(xs, ys):
    """Fit y = a + b*x + e*x^2. Return (a, b, e, r2)."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    A = np.column_stack([np.ones_like(xs), xs, xs ** 2])
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    a, b, e = coef
    resid = ys - A @ coef
    ss_tot = np.sum((ys - ys.mean()) ** 2) if len(ys) > 1 else 1.0
    r2 = 1 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else 1.0
    return float(a), float(b), float(e), float(r2)


def fit_inv_sqrt_P(P_arr, b_arr):
    """Fit b(P) = b_inf + c1/sqrt(P). Return (b_inf, c1, r2)."""
    P_arr = np.asarray(P_arr, float)
    b_arr = np.asarray(b_arr, float)
    feat = 1.0 / np.sqrt(P_arr)
    A = np.column_stack([np.ones_like(feat), feat])
    coef, *_ = np.linalg.lstsq(A, b_arr, rcond=None)
    b_inf, c1 = coef
    resid = b_arr - A @ coef
    ss_tot = np.sum((b_arr - b_arr.mean()) ** 2)
    r2 = 1 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else 1.0
    return float(b_inf), float(c1), float(r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', default='./pickles')
    ap.add_argument('--depth', type=int, default=30)
    args = ap.parse_args()

    runs = load_runs(args.pickles_dir, args.depth)
    by_P = {}
    for r in runs:
        by_P.setdefault(r['P'], {})[r['KoverP']] = r['c_used']

    Ps = sorted(by_P.keys())

    print(f'\n{"=" * 92}')
    print(f'  Window-comparability check for b(P)  --  depth = {args.depth}')
    print(f'  Does the per-slice slope depend on which K/P window it is fit over?')
    print(f'{"=" * 92}\n')

    # The nested windows we test (upper bound on K/P)
    window_caps = [200, 500, 1000, 2000, 4000, 8000]

    # ------------------------------------------------------------------
    # PART 1: per-slice, b as a function of window cap
    # ------------------------------------------------------------------
    print(f'{"-" * 92}')
    print(f'  PART 1: b(P) re-fit on nested windows [K/P=25 .. cap]')
    print(f'  (a slice only contributes a column if it has >= 3 points within that cap)')
    print(f'{"-" * 92}')

    header = f'  {"P":>6} | ' + ' | '.join(f'cap={c:>5}' for c in window_caps) + ' |  full-range drift'
    print(header)
    print('  ' + '-' * (len(header) - 2))

    # Store b at the common cap (200) and b at full window for Part 2
    b_common = {}   # P -> b fit on K/P <= 200
    b_full = {}     # P -> b fit on full window
    n_common = {}

    for P in Ps:
        kp_dict = by_P[P]
        kps_all = sorted(kp_dict.keys())
        row_vals = []
        b_by_cap = {}
        for cap in window_caps:
            kps = [k for k in kps_all if k <= cap * 1.001]
            if len(kps) < 3:
                row_vals.append(f'{"--":>9}')
                continue
            xs = [math.log(k) for k in kps]
            ys = [kp_dict[k] for k in kps]
            _, b, _ = fit_linear(xs, ys)
            b_by_cap[cap] = b
            row_vals.append(f'{b:>9.4f}')
        # drift = b(widest available) - b(narrowest, cap=200)
        if 200 in b_by_cap and len(b_by_cap) >= 2:
            widest_cap = max(b_by_cap.keys())
            drift = b_by_cap[widest_cap] - b_by_cap[200]
            drift_str = f'{drift:>+10.4f}  (cap{widest_cap} - cap200)'
            b_common[P] = b_by_cap[200]
            b_full[P] = b_by_cap[widest_cap]
        else:
            drift_str = f'{"n/a":>10}'
        # count points within cap 200
        n_common[P] = len([k for k in kps_all if k <= 200 * 1.001])
        print(f'  {P:>6} | ' + ' | '.join(row_vals) + f' | {drift_str}')

    # ------------------------------------------------------------------
    # PART 2: cross-P b(P) curve on common window vs full window
    # ------------------------------------------------------------------
    print(f'\n{"-" * 92}')
    print(f'  PART 2: cross-P inv-sqrt-P fit  --  common window (K/P<=200) vs full window')
    print(f'{"-" * 92}')

    common_Ps = sorted(b_common.keys())
    if len(common_Ps) >= 5:
        bc = [b_common[P] for P in common_Ps]
        bf = [b_full[P] for P in common_Ps]

        print(f'\n  {"P":>6} | {"b (common, K/P<=200)":>22} | {"b (full window)":>18} | {"diff":>10}')
        print('  ' + '-' * 64)
        for P, c, f in zip(common_Ps, bc, bf):
            print(f'  {P:>6} | {c:>22.4f} | {f:>18.4f} | {f - c:>+10.4f}')

        binf_c, c1_c, r2_c = fit_inv_sqrt_P(common_Ps, bc)
        binf_f, c1_f, r2_f = fit_inv_sqrt_P(common_Ps, bf)

        print(f'\n  inv-sqrt-P fit  b(P) = b_inf + c1/sqrt(P):')
        print(f'    COMMON window (K/P<=200):  b_inf = {binf_c:.5f},  c1 = {c1_c:.4f},  R2 = {r2_c:.4f}')
        print(f'    FULL window:               b_inf = {binf_f:.5f},  c1 = {c1_f:.4f},  R2 = {r2_f:.4f}')
        print(f'    b_inf shift: {binf_f - binf_c:+.5f}  '
              f'({abs(binf_f - binf_c) / max(abs(binf_c), 1e-9) * 100:.1f}% of common value)')

        # Verdict on b_inf robustness
        rel_shift = abs(binf_f - binf_c) / max(abs(binf_c), 1e-9)
        print()
        if rel_shift < 0.05:
            print(f'  -> b_inf is ROBUST to window choice (shift < 5%). Cross-P comparison is sound.')
        elif rel_shift < 0.20:
            print(f'  -> b_inf shifts MODERATELY ({rel_shift*100:.0f}%) with window. Section 3.5')
            print(f'     should report the common-window value or fit curvature explicitly.')
        else:
            print(f'  -> b_inf shifts SUBSTANTIALLY ({rel_shift*100:.0f}%) with window. The full-window')
            print(f'     b(P) curve is contaminated; common-window or curvature fit is REQUIRED.')
    else:
        print(f'  Not enough slices with both common and full windows.')

    # ------------------------------------------------------------------
    # PART 3: per-slice curvature
    # ------------------------------------------------------------------
    print(f'\n{"-" * 92}')
    print(f'  PART 3: per-slice curvature  --  fit c = a + b*log(K/P) + e*log^2(K/P)')
    print(f'  (small, roughly P-independent e  =>  linear b is well-defined.')
    print(f'   e varying with P  =>  the curvature itself is a structural feature.)')
    print(f'{"-" * 92}')
    print(f'  {"P":>6} | {"n":>3} | {"b (linear)":>11} | {"b (quad)":>10} | '
          f'{"e (curv)":>10} | {"R2 lin":>8} | {"R2 quad":>8}')
    print('  ' + '-' * 74)

    e_vals = []
    e_Ps = []
    for P in Ps:
        kp_dict = by_P[P]
        kps = sorted(kp_dict.keys())
        if len(kps) < 4:
            continue  # need >= 4 points for a meaningful quadratic
        xs = [math.log(k) for k in kps]
        ys = [kp_dict[k] for k in kps]
        _, b_lin, r2_lin = fit_linear(xs, ys)
        _, b_quad, e_quad, r2_quad = fit_quadratic(xs, ys)
        e_vals.append(e_quad)
        e_Ps.append(P)
        print(f'  {P:>6} | {len(kps):>3} | {b_lin:>11.4f} | {b_quad:>10.4f} | '
              f'{e_quad:>+10.5f} | {r2_lin:>8.4f} | {r2_quad:>8.4f}')

    if len(e_vals) >= 5:
        e_arr = np.array(e_vals)
        print(f'\n  Curvature summary:')
        print(f'    mean e   = {e_arr.mean():+.5f}')
        print(f'    std  e   = {e_arr.std(ddof=1):.5f}')
        print(f'    range    = [{e_arr.min():+.5f}, {e_arr.max():+.5f}]')
        # Is e P-dependent?  fit e vs log P
        logP = np.log(np.array(e_Ps, float))
        _, slope_e, r2_e = fit_linear(logP, e_arr)
        print(f'    e vs log(P) slope = {slope_e:+.6f}  (R2 = {r2_e:.3f})')
        if abs(e_arr.mean()) < 0.002 and e_arr.std(ddof=1) < 0.002:
            print(f'  -> curvature is SMALL and stable. Linear b(P) is well-defined; '
                  f'window effect is minor.')
        elif abs(slope_e) < 0.001:
            print(f'  -> curvature is non-negligible but roughly P-INDEPENDENT. '
                  f'Linear b is still\n     comparable across P (all slices curve the same way).')
        else:
            print(f'  -> curvature VARIES with P. This is itself a structural feature and')
            print(f'     means the linear-only b(P) mixes slope and curvature. Worth reporting.')

    print(f'\n{"=" * 92}')
    print(f'  BOTTOM LINE')
    print(f'{"=" * 92}')
    print(f'  Part 1 shows how much each slice\'s b moves as its window grows.')
    print(f'  Part 2 shows whether the headline inv-sqrt-P fit survives on a common window.')
    print(f'  Part 3 shows whether slight curvature explains the window sensitivity.')
    print(f'  If Part 2 says ROBUST and Part 3 says SMALL/stable -> section 3.5 stands as written.')
    print(f'  Otherwise -> re-extract b(P) on the common window before the paper claims a law.')
    print(f'{"=" * 92}\n')


if __name__ == '__main__':
    main()

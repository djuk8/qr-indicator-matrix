#!/usr/bin/env python3
"""
exp_A_scaling_depth.py — scaling analysis at specified depth.

Identical to exp_A_fractal_scaling_v3.py but reads c at depth=12 (default)
instead of c_rank1. This is the right object for asymptotic analysis since
rank-1 has finite-P mixing artifacts.

USAGE:
    python exp_A_scaling_depth.py --pickles-dir ./pickles
    python exp_A_scaling_depth.py --pickles-dir ./pickles --depth 24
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


def fit_per_P(runs):
    by_P = {}
    for r in runs:
        by_P.setdefault(r['P'], {})[r['KoverP']] = r
    fits = []
    for P, kp_dict in sorted(by_P.items()):
        if len(kp_dict) < 4:
            continue
        kps = sorted(kp_dict.keys())
        xs = np.log(np.array(kps))
        ys = np.array([kp_dict[kp]['c_used'] for kp in kps])
        A = np.column_stack([np.ones_like(xs), xs])
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        a, b = coef
        resid = ys - A @ coef
        ss_tot = np.sum((ys - ys.mean()) ** 2) if len(ys) > 1 else 1
        r2 = 1 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else 1.0
        fits.append({'P': int(P), 'a': float(a), 'b': float(b),
                     'r2': float(r2), 'n': len(kps)})
    return fits


def fit_with_features(features, y):
    A = np.column_stack(features)
    n_obs = len(y)
    n_params = A.shape[1]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    sse = float(np.sum((y - pred) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - sse / sst if sst > 0 else 1.0
    aic = n_obs * math.log(sse / n_obs + 1e-30) + 2 * n_params
    return coef, r2, aic


def analyze_quantity(name, P_arr, y_arr):
    print(f"\n{'-' * 78}")
    print(f"  Scaling forms for {name}(P)")
    print(f"{'-' * 78}")
    print(f"  {'form':>50}  {'R²':>8}  {'ΔAIC':>8}")

    log_P = np.log(P_arr)
    loglog_P = np.log(np.log(P_arr))
    inv_log_P = 1.0 / log_P
    inv_sqrt_P = 1.0 / np.sqrt(P_arr)
    inv_P = 1.0 / P_arr

    forms = []
    forms.append(('y = c·1/log(P)', [inv_log_P]))
    forms.append(('y = c·loglog(P)/log(P)', [loglog_P / log_P]))
    forms.append(('y = c₀ + c₁/log(P)', [np.ones_like(P_arr), inv_log_P]))
    forms.append(('y = c₀ + c₁·loglog(P)/log(P)',
                  [np.ones_like(P_arr), loglog_P / log_P]))
    forms.append(('y = c₀ + c₁/log(P) + c₂·loglog(P)/log(P)',
                  [inv_log_P, loglog_P / log_P]))
    forms.append(('y = c₀ + c₁·log(P)', [np.ones_like(P_arr), log_P]))
    forms.append(('y = c₀ + c₁/√P', [np.ones_like(P_arr), inv_sqrt_P]))
    forms.append(('y = c₀ + c₁/P', [np.ones_like(P_arr), inv_P]))
    forms.append(('y = c₀ + c₁/log(P) + c₂·loglog(P)/log(P)  (+ intercept)',
                  [np.ones_like(P_arr), inv_log_P, loglog_P / log_P]))

    results = []
    for form_name, features in forms:
        try:
            coef, r2, aic = fit_with_features(features, y_arr)
            results.append((form_name, r2, aic, coef))
        except Exception:
            results.append((form_name, float('nan'), float('inf'), None))

    if (y_arr > 0).all():
        log_y = np.log(y_arr)
        coef, _, _ = fit_with_features([np.ones_like(log_P), log_P], log_y)
        pred = np.exp(coef[0] + coef[1] * log_P)
        sse = float(np.sum((y_arr - pred) ** 2))
        sst = float(np.sum((y_arr - y_arr.mean()) ** 2))
        r2_direct = 1 - sse / sst if sst > 0 else 1.0
        n_obs = len(y_arr)
        aic_direct = n_obs * math.log(sse / n_obs + 1e-30) + 2 * 2
        results.append((
            f'y = {math.exp(coef[0]):.4f}·P^({coef[1]:+.4f})  (power law)',
            r2_direct, aic_direct, coef,
        ))

    results.sort(key=lambda r: r[2])
    aic_min = min(r[2] for r in results if not math.isinf(r[2]))

    for form_name, r2, aic, coef in results:
        delta_aic = aic - aic_min if not math.isinf(aic) else float('inf')
        marker = ('★' if delta_aic < 2 else
                  '✓' if delta_aic < 4 else ' ')
        print(f"  {marker} {form_name:>48}  {r2:>7.4f}  {delta_aic:>7.2f}")

    best = results[0]
    if best[3] is not None:
        print(f"\n  Best by AIC: {best[0]}")
        print(f"    Coefficients: {[float(c) for c in best[3]]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', default='./pickles')
    ap.add_argument('--depth', type=int, default=12)
    args = ap.parse_args()

    runs = load_runs(args.pickles_dir, args.depth)
    fits = fit_per_P(runs)

    if len(fits) < 5:
        print(f'Need ≥ 5 P-slices, have {len(fits)}')
        return

    print(f'\n{"=" * 78}')
    print(f'  Scaling analysis at DEPTH = {args.depth}')
    print(f'{"=" * 78}\n')

    print(f'  {len(fits)} P-slices:')
    print(f'  {"P":>6}  {"a(P)":>9}  {"b(P)":>9}  {"R²":>8}  {"n":>3}')
    for f in fits:
        print(f'  {f["P"]:>6}  {f["a"]:>9.4f}  {f["b"]:>9.4f}  '
              f'{f["r2"]:>8.4f}  {f["n"]:>3}')

    P_arr = np.array([f['P'] for f in fits], dtype=float)
    a_arr = np.array([f['a'] for f in fits])
    b_arr = np.array([f['b'] for f in fits])

    analyze_quantity('b', P_arr, b_arr)
    analyze_quantity('a', P_arr, a_arr)

    # Pivot constraint analysis (kept for diagnostic, but expect it to be
    # weaker at depth=12 since the rank-1 dips are gone)
    cov = np.cov(a_arr, b_arr, ddof=0)[0, 1]
    var_b = np.var(b_arr, ddof=0)
    gamma = -cov / var_b if var_b > 0 else 0
    constraint = a_arr + gamma * b_arr
    kappa_mean = float(np.mean(constraint))
    kappa_std = float(np.std(constraint, ddof=1))

    print(f'\n{"-" * 78}')
    print(f'  Constraint a(P) + γ·b(P) analysis (diagnostic at depth={args.depth})')
    print(f'{"-" * 78}')
    print(f'  γ = {gamma:.4f}')
    print(f'  κ = {kappa_mean:.5f} ± {kappa_std:.5f}')
    print(f'  Per-P κ values:')
    for f, k in zip(fits, constraint):
        print(f'    P = {f["P"]:>6}: κ_P = {k:.5f}  (Δ {k - kappa_mean:+.5f})')

    print(f'\n{"=" * 78}\n')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
parameter_table_depth12.py — like parameter_table.py but reads c at depth=12
instead of c_rank1. This is the right object for asymptotic analysis since
rank-1 has finite-P mixing artifacts that vanish at depth >= 6.

Usage:
    python parameter_table_depth12.py --pickles-dir ./pickles
    python parameter_table_depth12.py --pickles-dir ./pickles --depth 24
    python parameter_table_depth12.py --pickles-dir ./pickles --tsv params_d12.tsv
"""

import argparse
import glob
import math
import os
import pickle

import numpy as np


def load_runs(pickles_dir, depth):
    """Load runs and pull c at the requested depth. Skip pickles missing that depth."""
    paths = sorted(glob.glob(os.path.join(pickles_dir, 'spectral_gram_*.pkl')))
    runs = []
    skipped = 0
    for p in paths:
        try:
            with open(p, 'rb') as f:
                d = pickle.load(f)
        except Exception:
            continue
        if 'P' not in d or 'K_max' not in d:
            continue
        # Try to get c at the requested depth
        c_at_depth = None
        if depth == 1:
            c_at_depth = d.get('c_rank1')
        elif 'depths' in d and depth in d['depths']:
            c_at_depth = d['depths'][depth][1]
        if c_at_depth is None:
            skipped += 1
            continue
        d['c_used'] = c_at_depth
        d.setdefault('KoverP', d['K_max'] / d['P'])
        runs.append(d)
    return runs, skipped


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
        fits.append({
            'P': int(P), 'a': float(a), 'b': float(b),
            'r2': float(r2), 'n': len(kps),
            'kp_min': min(kps), 'kp_max': max(kps),
        })
    return fits


def fit_gamma_kappa(fits):
    a = np.array([f['a'] for f in fits])
    b = np.array([f['b'] for f in fits])
    cov = np.cov(a, b, ddof=0)[0, 1]
    var_b = np.var(b, ddof=0)
    gamma = -cov / var_b if var_b > 0 else 0
    kappa = float(np.mean(a + gamma * b))
    return float(gamma), kappa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', default='./pickles')
    ap.add_argument('--depth', type=int, default=12,
                    help='Spectral depth to read c from (1=rank1, 6, 12, 24)')
    ap.add_argument('--tsv', default=None)
    args = ap.parse_args()

    runs, skipped = load_runs(args.pickles_dir, args.depth)
    fits = fit_per_P(runs)

    if len(fits) < 4:
        print(f'Need ≥ 4 P-slices, have {len(fits)}')
        return

    gamma, kappa = fit_gamma_kappa(fits)

    print(f'\n{"=" * 130}')
    print(f'  PARAMETER TABLE at DEPTH = {args.depth}')
    print(f'  {len(fits)} P-slices loaded from {args.pickles_dir}')
    print(f'  ({skipped} pickles skipped — missing depth={args.depth})')
    print(f'  Best-fit γ = {gamma:.4f}, κ_mean = {kappa:.5f}')
    print(f'  c(K, P) ≈ a(P) + b(P)·log(K/P)')
    print(f'{"=" * 130}\n')

    hdr_row = (
        '  {P:>5}  {n:>3}  {a:>7}  {b:>7}  {r2:>6}  '
        '{kappa_P:>7}  {log_P:>7}  {loglog_P:>7}  '
        '{inv_log_P:>7}  {inv_sqrt_P:>7}  '
        '{b_logP:>7}  {a_over_b:>7}  {a_minus_b:>7}  '
        '{c_at_1000:>7}  {c_at_812:>7}'
    ).format(
        P='P', n='n', a='a(P)', b='b(P)', r2='R²',
        kappa_P='κ(P)', log_P='log(P)', loglog_P='loglog(P)',
        inv_log_P='1/logP', inv_sqrt_P='1/√P',
        b_logP='b·logP', a_over_b='a/b', a_minus_b='a−b',
        c_at_1000='c@1000', c_at_812='c@812',
    )
    print(hdr_row)
    print('  ' + '-' * 128)

    rows = []
    for f in fits:
        P = f['P']
        a = f['a']
        b = f['b']
        log_P = math.log(P)
        loglog_P = math.log(log_P)
        kappa_P = a + gamma * b
        c_at_1000 = a + b * math.log(1000)
        c_at_812 = a + b * math.log(812.11)
        row_data = {
            'P': P, 'n': f['n'], 'a': a, 'b': b, 'r2': f['r2'],
            'kappa_P': kappa_P,
            'log_P': log_P, 'loglog_P': loglog_P,
            'inv_log_P': 1 / log_P, 'inv_sqrt_P': 1 / math.sqrt(P),
            'b_logP': b * log_P, 'a_over_b': a / b, 'a_minus_b': a - b,
            'c_at_1000': c_at_1000, 'c_at_812': c_at_812,
        }
        rows.append(row_data)
        print(
            '  {P:>5}  {n:>3}  {a:>7.4f}  {b:>7.4f}  {r2:>6.4f}  '
            '{kappa_P:>7.4f}  {log_P:>7.4f}  {loglog_P:>7.4f}  '
            '{inv_log_P:>7.4f}  {inv_sqrt_P:>7.4f}  '
            '{b_logP:>7.4f}  {a_over_b:>7.2f}  {a_minus_b:>7.4f}  '
            '{c_at_1000:>7.4f}  {c_at_812:>7.4f}'.format(**row_data)
        )

    # Summary
    print(f'\n{"-" * 60}')
    print(f'  Summary at depth={args.depth}')
    print(f'{"-" * 60}')
    b_vals = np.array([r['b'] for r in rows])
    a_vals = np.array([r['a'] for r in rows])
    k_vals = np.array([r['kappa_P'] for r in rows])
    blogP_vals = np.array([r['b_logP'] for r in rows])
    print(f'  κ(P): min={k_vals.min():.4f}, max={k_vals.max():.4f}, '
          f'mean={k_vals.mean():.4f}, std={k_vals.std(ddof=1):.4f}')
    print(f'  b·log(P): min={blogP_vals.min():.4f}, max={blogP_vals.max():.4f}, '
          f'mean={blogP_vals.mean():.4f}, std={blogP_vals.std(ddof=1):.4f}')

    print(f'\n  Useful constants:')
    print(f'    φ                 = {(1 + math.sqrt(5)) / 2:.6f}')
    print(f'    π/2               = {math.pi / 2:.6f}')
    print(f'    ln(5)             = {math.log(5):.6f}')
    print(f'    π²/6              = {math.pi ** 2 / 6:.6f}')
    print(f'    e^(1/2)           = {math.exp(0.5):.6f}')

    if args.tsv:
        with open(args.tsv, 'w') as f:
            cols = ['P', 'n', 'a', 'b', 'r2', 'kappa_P', 'log_P', 'loglog_P',
                    'inv_log_P', 'inv_sqrt_P', 'b_logP', 'a_over_b',
                    'a_minus_b', 'c_at_1000', 'c_at_812']
            f.write('\t'.join(cols) + '\n')
            for r in rows:
                f.write('\t'.join(f'{r[c]:.6f}' if isinstance(r[c], float)
                                  else str(r[c]) for c in cols) + '\n')
        print(f'\n  TSV written to {args.tsv}')

    print(f'\n{"=" * 130}\n')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
direct_kappa_depth.py — measure c at a target K/P, at arbitrary depth.

Unlike the rank-1 version, this one reads c at depth=12 (default) which
is depth-stable and free of finite-P mixing artifacts.

For each P:
  - c at K/P=200, 500, target_kp, 1000, 2000 (interpolating from
    available pickles in log K/P space)
  - All at the specified depth

USAGE:
    python direct_kappa_depth.py --pickles-dir ./pickles
    python direct_kappa_depth.py --pickles-dir ./pickles --depth 24
    python direct_kappa_depth.py --pickles-dir ./pickles --pivot-kp 1000
"""

import argparse
import glob
import math
import os
import pickle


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', default='./pickles')
    ap.add_argument('--depth', type=int, default=12)
    ap.add_argument('--pivot-kp', type=float, default=590.0)
    args = ap.parse_args()

    runs = load_runs(args.pickles_dir, args.depth)
    by_P = {}
    for r in runs:
        by_P.setdefault(r['P'], {})[r['KoverP']] = r['c_used']

    targets = sorted({200, 500, int(args.pivot_kp), 812, 1000, 2000})

    print(f'\n{"=" * 100}')
    print(f'  Direct c measurement at depth = {args.depth}')
    print(f'  Pivot target K/P = {args.pivot_kp}')
    print(f'  (values read from pickles; missing ones interpolated in log K/P)')
    print(f'{"=" * 100}\n')

    header = '  {:>6} | {:>3} | '.format('P', 'n') + ' | '.join(
        f'c@K/P={t:>5}' for t in targets)
    print(header)
    print('  ' + '-' * (len(header) - 2))

    pivot_vals = []
    for P in sorted(by_P.keys()):
        kp_dict = by_P[P]
        if len(kp_dict) < 2:
            continue
        kp_sorted = sorted(kp_dict.keys())
        c_at_targets = []
        for t in targets:
            if t in kp_dict:
                c = kp_dict[t]
            else:
                below = [k for k in kp_sorted if k < t]
                above = [k for k in kp_sorted if k > t]
                if not below or not above:
                    c = None
                else:
                    k_lo, k_hi = max(below), min(above)
                    c_lo, c_hi = kp_dict[k_lo], kp_dict[k_hi]
                    x_lo, x_hi = math.log(k_lo), math.log(k_hi)
                    x = math.log(t)
                    c = c_lo + (c_hi - c_lo) * (x - x_lo) / (x_hi - x_lo)
            c_at_targets.append(c)
        # Record the pivot
        pivot_c = c_at_targets[targets.index(int(args.pivot_kp))]
        if pivot_c is not None:
            pivot_vals.append((P, pivot_c))

        row = f'  {P:>6} | {len(kp_dict):>3} | '
        row += ' | '.join(
            f'{c:>9.4f}' if c is not None else f'{"—":>9}'
            for c in c_at_targets
        )
        print(row)

    if pivot_vals:
        Ps = [p for p, _ in pivot_vals]
        cs = [c for _, c in pivot_vals]
        mean_c = sum(cs) / len(cs)
        var_c = sum((c - mean_c) ** 2 for c in cs) / max(1, len(cs) - 1)
        std_c = math.sqrt(var_c)

        print(f'\n{"-" * 60}')
        print(f'  c at K/P = {args.pivot_kp} depth={args.depth} '
              f'({len(pivot_vals)} P-values)')
        print(f'{"-" * 60}')
        print(f'  P range: {min(Ps)} - {max(Ps)} (factor {max(Ps) / min(Ps):.1f})')
        print(f'  c range: {min(cs):.4f} - {max(cs):.4f}')
        print(f'  Mean:    {mean_c:.5f}')
        print(f'  Std:     {std_c:.5f}')
        print(f'  Rel:     {std_c / mean_c:.3%}')

        # Monotonicity check
        diffs = [cs[i + 1] - cs[i] for i in range(len(cs) - 1)]
        n_increases = sum(1 for d in diffs if d > 0)
        n_decreases = sum(1 for d in diffs if d < 0)
        print(f'  Monotonicity: {n_increases} increases, {n_decreases} decreases')
        if n_increases == len(diffs) or n_decreases == len(diffs):
            print(f'  ✓ Monotonic — no local minima/maxima')
        else:
            print(f'  ⚠ Not monotonic — local extrema present')

        # Compare to candidate constants
        print(f'\n  Compared to candidate constants:')
        phi = (1 + math.sqrt(5)) / 2
        candidates = [
            ('φ', phi),
            ('ln(5)', math.log(5)),
            ('π/2 + 1/24', math.pi / 2 + 1 / 24),
            ('π²/6', math.pi ** 2 / 6),
            ('e^(1/2)', math.exp(0.5)),
        ]
        for name, val in candidates:
            n_sigma = abs(mean_c - val) / (std_c + 1e-9)
            print(f'    {name:>14} = {val:.5f}  '
                  f'(mean − const = {mean_c - val:+.5f}, {n_sigma:.1f}σ)')

    print(f'\n{"=" * 100}\n')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
depth_dip_check.py — does the dip pattern persist across spectral depths?

The direct measurement of c at K/P=590 (and nearby K/P) shows dips at
P=1000 and P=3000. We want to know if these dips are:
  (a) Real spectral features (would appear at all depths)
  (b) Rank-1-specific mixing artifacts (would change/vanish at depth)

The streaming code stores per-class C estimates in class_rows. The c
value at "depth d" is computed by averaging C estimates over the top-d
classes. Specifically, the script's depths field has entries for
6, 12, 24 etc.

For each P, read the c values at multiple depths and report whether
the dip at P=1000 / P=3000 is depth-stable.

USAGE:
    python depth_dip_check.py --pickles-dir ./pickles
"""

import argparse
import glob
import math
import os
import pickle


def load_runs(pickles_dir):
    paths = sorted(glob.glob(os.path.join(pickles_dir, 'spectral_gram_*.pkl')))
    runs = []
    for p in paths:
        try:
            with open(p, 'rb') as f:
                d = pickle.load(f)
        except Exception:
            continue
        if 'P' in d and 'K_max' in d:
            d.setdefault('KoverP', d['K_max'] / d['P'])
            runs.append(d)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', default='./pickles')
    ap.add_argument('--target-kp', type=float, default=590.0,
                    help='Target K/P to interpolate to (default 590)')
    args = ap.parse_args()
    
    runs = load_runs(args.pickles_dir)
    
    # Group runs by P
    by_P = {}
    for r in runs:
        by_P.setdefault(r['P'], {})[r['KoverP']] = r
    
    # For each P, look at c values at multiple depths
    print(f'\n{"="*82}')
    print(f'  Depth dip check: c at K/P near {args.target_kp:.0f} across spectral depths')
    print(f'  (Tests whether the P=1000 and P=3000 dips are depth-stable)')
    print(f'{"="*82}\n')
    
    # Standard depths in the streaming code: depths is a dict {6: (C, c), 12: (...), 24: (...)}
    standard_depths = [1, 6, 12, 24]  # 1 = rank1 separately stored
    
    header = '  {:>5} | {:>10} | '.format('P', 'K/P')
    for d in standard_depths:
        header += f'{f"depth={d}":>10}  '
    print(header)
    print('  ' + '-' * (len(header) - 2))
    
    # We want one row per P at K/P closest to target
    for P in sorted(by_P.keys()):
        kp_dict = by_P[P]
        # Pick K/P closest to target
        closest_kp = min(kp_dict.keys(),
                          key=lambda kp: abs(math.log(kp) - math.log(args.target_kp)))
        run = kp_dict[closest_kp]
        
        row = '  {:>5} | {:>10.1f} | '.format(P, closest_kp)
        
        # Pull c at each depth
        for d in standard_depths:
            c_val = None
            if d == 1:
                c_val = run.get('c_rank1')
            elif 'depths' in run and d in run['depths']:
                # depths[d] is a tuple (C_avg, c)
                c_val = run['depths'][d][1]
            
            if c_val is not None:
                row += f'{c_val:>10.4f}  '
            else:
                row += f'{"—":>10}  '
        print(row)
    
    # Now show the differences (depth_d − rank1) — this is the depth-induced shift
    print(f'\n{"="*82}')
    print(f'  Depth-induced shift: c at depth d minus c at rank 1')
    print(f'  (Should be smooth in P if the rank-1 dip is part of overall spectral feature.')
    print(f'   Should be P-specific if rank-1 has a P-dependent mixing artifact.)')
    print(f'{"="*82}\n')
    
    header = '  {:>5} | {:>10} | '.format('P', 'K/P')
    for d in [6, 12, 24]:
        header += f'{f"Δ(d={d}-rank1)":>16}  '
    print(header)
    print('  ' + '-' * (len(header) - 2))
    
    for P in sorted(by_P.keys()):
        kp_dict = by_P[P]
        closest_kp = min(kp_dict.keys(),
                          key=lambda kp: abs(math.log(kp) - math.log(args.target_kp)))
        run = kp_dict[closest_kp]
        
        c_rank1 = run.get('c_rank1')
        if c_rank1 is None:
            continue
        
        row = '  {:>5} | {:>10.1f} | '.format(P, closest_kp)
        for d in [6, 12, 24]:
            c_d = None
            if 'depths' in run and d in run['depths']:
                c_d = run['depths'][d][1]
            if c_d is not None:
                row += f'{c_d - c_rank1:>+16.4f}  '
            else:
                row += f'{"—":>16}  '
        print(row)
    
    # Look at the rank-1 column specifically: highlight the dips
    print(f'\n{"="*82}')
    print(f'  Rank-1 c values, sorted by P, with dip markers')
    print(f'{"="*82}\n')
    
    vals = []
    for P in sorted(by_P.keys()):
        kp_dict = by_P[P]
        closest_kp = min(kp_dict.keys(),
                          key=lambda kp: abs(math.log(kp) - math.log(args.target_kp)))
        run = kp_dict[closest_kp]
        c = run.get('c_rank1')
        if c is None:
            continue
        vals.append((P, closest_kp, c))
    
    # Local minimum detection (point lower than both neighbors)
    print(f'  {"P":>6} | {"K/P":>6} | {"c_rank1":>10} | dip?')
    for i, (P, kp, c) in enumerate(vals):
        marker = ''
        if 0 < i < len(vals) - 1:
            c_prev = vals[i-1][2]
            c_next = vals[i+1][2]
            if c < c_prev and c < c_next:
                depth = min(c_prev - c, c_next - c)
                marker = f'   ← local min (depth {depth:.4f})'
        print(f'  {P:>6} | {kp:>6.1f} | {c:>10.4f} |{marker}')
    
    print(f'\n{"="*82}\n')


if __name__ == '__main__':
    main()

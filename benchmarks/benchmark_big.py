#!/usr/bin/env python3
"""
benchmark_big.py — push the spectral algorithm benchmarks harder.

Demonstrates 100×+ speedup at large P with realistic batch sizes.

Strategy:
  - Cached spectral: run on the full batch (the realistic use case)
  - Direct: run on a small subsample (3-20 tuples), extrapolate
    per-tuple cost to the full batch. Verify match on the subsample.

This avoids waiting forever for direct to finish at very high P_count
while still getting an accurate speedup measurement.

Usage:
    python benchmark_big.py                   # default (~5min, P up to 200k, batch 500)
    python benchmark_big.py --max-p 500000    # push to P=500k (slower)
    python benchmark_big.py --batch 1000      # bigger batch
    python benchmark_big.py --quick           # smaller, ~1min
"""

import argparse
import sys
import time
from itertools import combinations

import numpy as np

sys.path.insert(0, '.')
from spectral_joint_S import (
    joint_S_direct, joint_S_cached, ChiCache, squarefree_part
)


MAGIC_POOL = [
    -1722, -6888, -15498, -3582, -2910, -1592, -1482,
    -3230, +462, +708, +190, -398, -9588, -1452, +18, +100, -8,
    -27552, -54450,
    +18*4, +18*9, +18*16,
    +462*4,
    +708*4,
    +100*4, +100*9,
    -398*4, -398*9,
    -8*4, -8*9, -8*16,
    -3230*4,
]


def run_block(label, tuples, p_values, direct_subsample=10):
    print(f"\n{'='*86}")
    print(f"  {label}    (n_tuples={len(tuples)})")
    print(f"{'='*86}")
    
    sf_classes_used = set()
    for t in tuples:
        for k in t:
            sf_classes_used.add(squarefree_part(k))
    s_per_tuple = [len(set(squarefree_part(k) for k in t)) for t in tuples]
    
    print(f"  Distinct squarefree classes: {len(sf_classes_used)}")
    print(f"  Tuple size t = {len(tuples[0])}")
    print(f"  Mean s (classes per tuple): {sum(s_per_tuple)/len(s_per_tuple):.2f}")
    print(f"  Direct: timed on {direct_subsample}-tuple subsample, extrapolated")
    
    print(f"\n  {'P_count':>10} {'t_dir extrap':>14} {'t_cached(full)':>16} "
          f"{'t/tup_dir':>11} {'t/tup_cache':>13} {'speedup':>10} {'match':>10}")
    print('  ' + '-' * 86)

    sample_size = min(direct_subsample, len(tuples))
    sample = tuples[:sample_size]
    
    for P_count in p_values:
        t0 = time.time()
        Sd_sample = [joint_S_direct(list(q), P_count) for q in sample]
        t_direct_sample = time.time() - t0
        per_tuple_direct = t_direct_sample / sample_size
        t_direct_full_extrap = per_tuple_direct * len(tuples)
        
        t0 = time.time()
        cache = ChiCache(P_count)
        Sc = [joint_S_cached(list(q), cache) for q in tuples]
        t_cached = time.time() - t0
        per_tuple_cached = t_cached / len(tuples)
        
        Sc_sample = Sc[:sample_size]
        n_match = sum(
            1 for a, b in zip(Sd_sample, Sc_sample)
            if (a == 0 and b == 0) or
               (a > 0 and b > 0 and abs(a / b - 1) < 1e-9)
        )
        
        speedup = t_direct_full_extrap / t_cached if t_cached > 0 else float('inf')
        
        print(f"  {P_count:>10} {t_direct_full_extrap:>12.1f}s "
              f"{t_cached:>14.2f}s "
              f"{per_tuple_direct*1000:>9.1f}ms {per_tuple_cached*1000:>11.2f}ms "
              f"{speedup:>9.1f}× {n_match}/{sample_size}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-p', type=int, default=200_000)
    ap.add_argument('--batch', type=int, default=500)
    ap.add_argument('--subsample', type=int, default=10)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    
    if args.quick:
        p_values = sorted({10_000, 50_000, 100_000})
        batch = min(args.batch, 100)
        subsample = 5
    else:
        p_values = sorted({10_000, 50_000, 100_000, args.max_p})
        batch = args.batch
        subsample = args.subsample
    
    mq = list(combinations(MAGIC_POOL, 4))[:batch]
    run_block(
        f"Magic-offset quadruples (beam-search realistic case)",
        mq, p_values=p_values, direct_subsample=subsample
    )
    
    mq5 = list(combinations(MAGIC_POOL, 5))[:batch // 2]
    run_block(
        f"Magic-offset quintuples",
        mq5, p_values=p_values[:3], direct_subsample=subsample
    )
    
    print('\n' + '='*86)
    print('  Done.')
    print('='*86)


if __name__ == '__main__':
    main()

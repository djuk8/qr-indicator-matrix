#!/usr/bin/env python3
"""
benchmark_spectral_S.py — reproduce the speedup numbers in the paper.

Tests the spectral vs direct methods on:
  - Magic-offset quadruples and quintuples (the realistic beam-search case)
  - Random offset tuples (stress test, many distinct squarefree classes)
  - Across multiple P_count values

Usage:
    python benchmark_spectral_S.py                # default (~5 min)
    python benchmark_spectral_S.py --large        # extends to P=50000
    python benchmark_spectral_S.py --quick        # smaller, ~30s

Prints a table suitable for inclusion in publications, plus per-tuple
match counts (should always be 100%).
"""

import argparse
import sys
import time
from itertools import combinations

import numpy as np

# Import from the spectral_joint_S module (must be on path)
sys.path.insert(0, '.')
from spectral_joint_S import (
    joint_S_direct, joint_S_cached, ChiCache, squarefree_part
)


# Magic-offset set: squarefree classes that recur in beam-search top results
MAGIC_OFFSETS = [
    -1722, -6888, -15498, -3582, -2910, -1592, -1482,
    -3230, +462, +708, +190, -398, -9588, -1452, +18, +100, -8,
]


def run_test(quadruples, label, p_values):
    print(f"\n{'='*78}")
    print(f"TEST: {label}    (n_tuples={len(quadruples)})")
    print(f"{'='*78}")

    sf_classes_used = set()
    for q in quadruples:
        for k in q:
            sf_classes_used.add(squarefree_part(k))
    print(f"Distinct squarefree classes across all tuples: {len(sf_classes_used)}")

    print(f"\n{'P_count':>10} {'t_direct':>12} {'t_cached':>12} "
          f"{'t/tup_dir':>11} {'t/tup_cache':>12} {'speedup':>10} {'match':>10}")
    print('-' * 90)

    for P_count in p_values:
        # Direct
        t0 = time.time()
        Sd = [joint_S_direct(list(q), P_count) for q in quadruples]
        t_direct = time.time() - t0

        # Cached spectral (cache build + queries)
        t0 = time.time()
        cache = ChiCache(P_count)
        Sc = [joint_S_cached(list(q), cache) for q in quadruples]
        t_cached = time.time() - t0

        n_match = sum(
            1 for a, b in zip(Sd, Sc)
            if (a == 0 and b == 0) or
               (a > 0 and b > 0 and abs(a / b - 1) < 1e-9)
        )

        speedup = t_direct / t_cached
        per_d = t_direct / len(quadruples) * 1000
        per_c = t_cached / len(quadruples) * 1000

        print(f"{P_count:>10} {t_direct*1000:>10.0f}ms {t_cached*1000:>10.0f}ms "
              f"{per_d:>9.1f}ms {per_c:>10.2f}ms "
              f"{speedup:>9.1f}× {n_match:>4}/{len(quadruples):<4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--large', action='store_true',
                    help='Extends benchmarks to P=50000 (slower)')
    ap.add_argument('--quick', action='store_true',
                    help='Quick smoke test')
    args = ap.parse_args()

    if args.quick:
        p_quad = (1000, 5000)
        p_quint = (1000,)
        n_quad, n_quint, n_random = 10, 5, 10
    elif args.large:
        p_quad = (1000, 5000, 10000, 25000, 50000)
        p_quint = (1000, 5000, 10000, 25000)
        n_quad, n_quint, n_random = 50, 30, 30
    else:
        p_quad = (1000, 5000, 10000)
        p_quint = (1000, 5000, 10000)
        n_quad, n_quint, n_random = 30, 20, 20

    # Test 1: magic quadruples
    mq = list(combinations(MAGIC_OFFSETS, 4))[:n_quad]
    run_test(mq, "Magic-offset quadruples (realistic beam case)",
             p_values=p_quad)

    # Test 2: magic quintuples
    mq5 = list(combinations(MAGIC_OFFSETS, 5))[:n_quint]
    run_test(mq5, "Magic-offset quintuples", p_values=p_quint)

    # Test 3: random stress
    np.random.seed(42)
    randoms = []
    while len(randoms) < n_random:
        t = sorted(np.random.choice(np.concatenate([
            np.arange(-2000, -1), np.arange(1, 2001)]), 4, replace=False).tolist())
        randoms.append(t)
    run_test(randoms, "Random quadruples (stress test, |k|≤2000)",
             p_values=p_quad)

    print('\n' + '='*78)
    print('Done. Match column should always read N/N for all tests.')
    print('='*78)


if __name__ == '__main__':
    main()

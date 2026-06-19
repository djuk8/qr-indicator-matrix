#!/usr/bin/env python3
"""
asymptote_sweep_big.py — focused sweep on the upgraded hardware
(a large-memory workstation) targeting the asymptotic-b(P) question.

Tier 1 (foundation, ~3-6 hr): fill in P=10000, 15000, 20000, 30000, 50000
to 7-9 K/P points each.

Tier 2 (the decisive datapoint, ~5-8 hr): P=100000 at K/P ∈ {25, 50, 100,
200, 500}. Tells us if b(P=100000) matches the inv-√P prediction (~0.035)
or if b(P) is still descending faster.

Tier 3 (asymptote pin, ~10-15 hr): P=200000 at K/P ∈ {25, 50, 100, 200}.
The big one — pins b_∞ to ~0.002 precision.

Memory budgets per cell (with the new 512 GB):
  P=50000:  gram 20 GB, runs comfortably
  P=100000: gram 80 GB, runs comfortably
  P=200000: gram 320 GB, runs but only 1 at a time (2 × 320 = 640 > 512 GB)

Parallel strategy:
  Tier 1 (small/mid P): 8 workers × 8 BLAS threads = 64 threads. Each cell
                        up to ~40 GB, so 8 concurrent = 320 GB peak —
                        comfortably under 512 GB without swap.
                        (16 × 4 was tried initially but P=20000 cells
                        pushed total memory to 640+ GB, triggering swap.)
  Tier 2 (P=100000):    4 workers × 16 BLAS threads = 64 threads. Per-cell
                        memory 80 GB × 4 = 320 GB (comfortable).
  Tier 3 (P=200000):    1 worker × 32 BLAS threads. Single cell at a time
                        (memory constraint). BLAS past 32 has diminishing
                        returns on a single GEMM.

To force 2 concurrent at P=200000 (will swap on 512 GB), use --t3-aggressive.

USAGE:
    python asymptote_sweep_big.py --dry-run                  # preview all tiers
    python asymptote_sweep_big.py --tiers 1                  # just Tier 1
    python asymptote_sweep_big.py --tiers 1,2                # T1 + T2
    python asymptote_sweep_big.py --tiers 1,2,3              # all
    python asymptote_sweep_big.py --tiers 3 --t3-aggressive  # 2 concurrent at P=200k
"""

import argparse
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import time
from datetime import datetime


# ---------------------------------------------------------------------------
# Tier definitions
# ---------------------------------------------------------------------------

TIER_1 = [
    # Fill in the gaps at moderate P. Target 7-9 K/P points per slice.
    # We list ALL cells the analysis would want; the run_one function skips
    # those already done (cached).
    (10000, 250_000),   # K/P = 25
    (10000, 500_000),   # K/P = 50
    (10000, 1_000_000), # K/P = 100  ← gap
    (10000, 2_000_000), # K/P = 200  ← gap
    (10000, 5_000_000), # K/P = 500
    (10000, 10_000_000),# K/P = 1000 ← gap
    (10000, 20_000_000),# K/P = 2000 ← gap
    (10000, 40_000_000),# K/P = 4000 ← gap
    
    (15000, 375_000),   # K/P = 25
    (15000, 750_000),   # K/P = 50
    (15000, 1_500_000), # K/P = 100
    (15000, 3_000_000), # K/P = 200
    (15000, 7_500_000), # K/P = 500
    (15000, 15_000_000),# K/P = 1000 ← gap
    (15000, 30_000_000),# K/P = 2000 ← gap
    
    (20000, 500_000),   # K/P = 25  ← gap
    (20000, 1_000_000), # K/P = 50
    (20000, 2_000_000), # K/P = 100 ← gap
    (20000, 4_000_000), # K/P = 200 ← gap
    (20000, 10_000_000),# K/P = 500
    (20000, 20_000_000),# K/P = 1000
    (20000, 40_000_000),# K/P = 2000 ← gap
    
    (30000, 750_000),   # K/P = 25
    (30000, 1_500_000), # K/P = 50
    (30000, 3_000_000), # K/P = 100 ← gap
    (30000, 6_000_000), # K/P = 200 ← gap
    (30000, 15_000_000),# K/P = 500 ← gap
    (30000, 30_000_000),# K/P = 1000 ← gap
    
    (50000, 1_250_000), # K/P = 25  ← gap
    (50000, 2_500_000), # K/P = 50  ← gap
    (50000, 5_000_000), # K/P = 100 ← gap
    (50000, 10_000_000),# K/P = 200 ← gap
    (50000, 25_000_000),# K/P = 500 ← gap
    (50000, 50_000_000),# K/P = 1000 ← gap
]

TIER_2 = [
    # The decisive P=100000 column
    (100000, 2_500_000),   # K/P = 25
    (100000, 5_000_000),   # K/P = 50
    (100000, 10_000_000),  # K/P = 100
    (100000, 20_000_000),  # K/P = 200
    (100000, 50_000_000),  # K/P = 500
    (100000, 100_000_000),  # K/P = 1000  ← new
    (100000, 200_000_000),  # K/P = 2000  ← new
]

TIER_3 = [
    # The asymptote-killer P=200000 column
    (200000, 5_000_000),   # K/P = 25
    (200000, 10_000_000),  # K/P = 50
    (200000, 20_000_000),  # K/P = 100
    (200000, 40_000_000),  # K/P = 200
    (200000, 100_000_000),  # K/P = 500   ← new
    (200000, 200_000_000),  # K/P = 1000  ← new
]


def log(msg, path='./asymptote_big.log'):
    ts = datetime.now().strftime('%H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    with open(path, 'a') as f:
        f.write(line + '\n')


def run_one(args):
    P, K, n_threads, output_dir = args
    pickle_path = os.path.join(output_dir, f'spectral_gram_{P}_{K // 1000}k.pkl')
    if os.path.exists(pickle_path):
        try:
            with open(pickle_path, 'rb') as f:
                d = pickle.load(f)
            if d.get('c_rank1') is not None and 'depths' in d:
                return (P, K, True, 0.0, 'cached')
        except Exception:
            pass
    cmd = [
        sys.executable, '-c',
        f'''
import os
os.environ["OMP_NUM_THREADS"] = "{n_threads}"
os.environ["OPENBLAS_NUM_THREADS"] = "{n_threads}"
os.environ["MKL_NUM_THREADS"] = "{n_threads}"
import sys
sys.path.insert(0, ".")
from spectral_sweep_driver import run_one
run_one({P}, {K}, output_dir="{output_dir}", verbose=False)
''',
    ]
    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=86400 * 7)
        wall = time.time() - t0
        return (P, K, result.returncode == 0, wall,
                result.stderr[-400:] if result.returncode != 0 else 'ok')
    except Exception as e:
        return (P, K, False, time.time() - t0, str(e))


def run_tier(tier_cells, n_workers, n_threads, output_dir, tier_name):
    todo = []
    cached = 0
    for P, K in tier_cells:
        path = os.path.join(output_dir, f'spectral_gram_{P}_{K // 1000}k.pkl')
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    d = pickle.load(f)
                if d.get('c_rank1') is not None and 'depths' in d:
                    cached += 1
                    continue
            except Exception:
                pass
        todo.append((P, K))
    
    log('')
    log(f'=== {tier_name}: {len(tier_cells)} cells, {cached} cached, '
        f'{len(todo)} to run ===')
    log(f'Workers: {n_workers} × {n_threads} BLAS threads each '
        f'= {n_workers * n_threads} cores used')
    
    if not todo:
        return [], []
    
    # Smallest first so worker pool stays busy
    todo_sorted = sorted(todo, key=lambda pk: pk[0] * pk[1])
    worker_args = [(P, K, n_threads, output_dir) for P, K in todo_sorted]
    
    t_start = time.time()
    completed = []
    failed = []
    with mp.Pool(processes=n_workers) as pool:
        for result in pool.imap_unordered(run_one, worker_args):
            P, K, success, wall, msg = result
            tier_elapsed = (time.time() - t_start) / 60
            status = '✓' if success else '✗'
            log(f'{status} P={P:>6}, K={K:>11}, K/P={K // P:>5}  '
                f'wall={wall / 60:>6.1f}m  {msg}  '
                f'[{len(completed) + len(failed) + 1}/{len(todo)}] '
                f'(+{tier_elapsed:.0f}m in tier)')
            if success:
                completed.append((P, K))
            else:
                failed.append((P, K, msg))
    
    return completed, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', default='./pickles')
    ap.add_argument('--tiers', default='1,2',
                    help='Comma-separated tiers to run (1, 2, 3 or any subset)')
    ap.add_argument('--t3-aggressive', action='store_true',
                    help='For Tier 3, use 2 workers × 16 threads (needs ~640 GB, '
                         'will swap on a 512 GB machine — only if you accept the risk)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    
    tiers = sorted(int(t.strip()) for t in args.tiers.split(','))
    
    tier_defs = {
        # Tier 1: 8 workers × 8 BLAS threads = 64 threads.
        # 8 × ~40 GB per cell = 320 GB peak, fits in 512 GB without swap.
        # (16 × 4 was tried initially and caused 60 GB of swap on heavy cells.)
        1: (TIER_1, 8, 8, 'TIER 1: fill mid-P gaps (P=10k..50k)'),
        2: (TIER_2, 4, 16, 'TIER 2: P=100000 column (decisive)'),
        # Tier 3 cells are 320 GB each. 2 concurrent = 640 GB > 512 GB RAM.
        # Default: 1 worker × 32 threads (past 32, BLAS gains shrink on a
        # single GEMM). --t3-aggressive overrides to 2 × 16 (will swap).
        3: (TIER_3,
            2 if args.t3_aggressive else 1,
            16 if args.t3_aggressive else 32,
            'TIER 3: P=200000 column (asymptote-killer)'),
    }
    
    log('=' * 70)
    log(f'Asymptote sweep on upgraded hardware')
    log(f'Tiers requested: {tiers}')
    log(f'Output dir: {args.output_dir}')
    
    if args.dry_run:
        for t in tiers:
            cells, _, _, name = tier_defs[t]
            log('')
            log(f'--dry-run: {name}')
            for P, K in cells:
                size_gb = 8 * P * P / 1e9
                log(f'  P={P:>6}, K={K:>11}, K/P={K // P:>5}  '
                    f'(gram = {size_gb:.1f} GB)')
        return
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    overall_completed = 0
    overall_failed = 0
    
    for t in tiers:
        cells, n_workers, n_threads, name = tier_defs[t]
        completed, failed = run_tier(cells, n_workers, n_threads,
                                       args.output_dir, name)
        overall_completed += len(completed)
        overall_failed += len(failed)
        if failed:
            log(f'')
            log(f'Tier {t} had {len(failed)} failures:')
            for P, K, msg in failed:
                log(f'  ✗ P={P}, K={K}: {msg}')
    
    log('')
    log('=' * 70)
    log(f'SWEEP DONE')
    log(f'Total completed: {overall_completed}')
    log(f'Total failed: {overall_failed}')
    log(f'')
    log(f'Next: rerun analyses at depth=12 and depth=30 to see the new picture')
    log(f'  python3 exp_A_scaling_depth.py --depth 30')
    log(f'  python3 parameter_table_depth12.py --depth 30')


if __name__ == '__main__':
    main()

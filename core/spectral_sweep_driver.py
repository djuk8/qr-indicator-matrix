#!/usr/bin/env python3
"""
spectral_sweep_driver.py

Batch runner for the spectral analysis. Runs a planned set of (P, K) pairs
sequentially using spectral_gram_streaming.analyze, captures the C∞ values
at multiple matched depths (rank 1, top 6, top 12, top 24, top n_above_edge),
and emits a clean comparison table at the end.

Each individual run checkpoints internally (chunk-by-chunk) AND we record
completed (P, K) pairs in a sweep-level checkpoint file. Safe to interrupt
and resume — already-completed runs are skipped.

Plan:
  Phase 1: Re-run the original 9 data points with the new code at matched
           depths.
  Phase 2: P-sweep at fixed K/P=1000 to test for P-dependence cleanly.

Usage:
  python spectral_sweep_driver.py                 # run everything
  python spectral_sweep_driver.py --phase 1       # phase 1 only
  python spectral_sweep_driver.py --phase 2       # phase 2 only
  python spectral_sweep_driver.py --resume        # resume from sweep ckpt
  python spectral_sweep_driver.py --report-only   # don't run, just report
                                                  # from already-completed runs
"""

import argparse
import io
import os
import pickle
import sys
import time
from contextlib import redirect_stdout

import numpy as np

# Reuse the streaming analyzer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_gram_streaming import (
    primes_first_n,
    build_qr_tables,
    compute_class_column,
    class_sizes_for_range,
    stream_gram,
)


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

PHASE_1_ORIGINAL_NINE = [
    # (P, K_max) — the original 9 data points
    (200,    5_000),
    (1_000,  50_000),
    (2_000,  100_000),
    (5_000,  500_000),
    (1_000,  200_000),
    (2_000,  500_000),
    (1_000,  500_000),
    (1_000,  1_000_000),
    (1_000,  2_000_000),
]

PHASE_2_P_SWEEP_AT_KP_1000 = [
    # P-sweep at fixed K/P = 1000
    (500,    500_000),
    # (1_000, 1_000_000),  # already in phase 1
    # (2_000, 2_000_000),  # already analyzed
    (5_000,  5_000_000),
    (10_000, 10_000_000),
]

PHASE_3_KP_SWEEP_AT_P_1000 = [
    # K/P sweep at fixed P=1000 — clean K/P-slope read with no P confound.
    # We already have at P=1000: K/P = 50, 200, 500, 1000, 2000.
    # Add K/P = 25, 100, 4000, 8000 to densify and extend.
    (1_000,  25_000),       # K/P = 25
    (1_000,  100_000),      # K/P = 100
    (1_000,  4_000_000),    # K/P = 4000
    (1_000,  8_000_000),    # K/P = 8000
]

PHASE_4_P_SWEEP_AT_KP_200 = [
    # P-sweep at fixed K/P=200 — does the P-dependence vary with K/P?
    # We already have (1000, 200000) at K/P=200 from phase 1.
    (500,    100_000),
    # (1_000,  200_000),    # already in phase 1
    (2_000,  400_000),
    (5_000,  1_000_000),
]

PHASE_5_KP_SWEEP_AT_P_2000 = [
    # K/P sweep at fixed P=2000 — confirm phase 3's clean law generalizes.
    # We already have at P=2000: K/P = 50, 250, 1000.
    # Phase 4 added K/P = 200.
    # Add K/P = 25, 100, 4000, 8000 to mirror phase 3 coverage.
    (2_000,    50_000),     # K/P = 25
    (2_000,   200_000),     # K/P = 100  (also acts as densification)
    (2_000,  8_000_000),    # K/P = 4000
    (2_000, 16_000_000),    # K/P = 8000
]


# Experiment A (Stream 3): K/P sweeps at additional P values to test the
# "fractal" hypothesis — does b(P) and a(P) follow a clean scaling rule
# across P? With phases 3+5 we have b(1000)=0.060 and b(2000)=0.039.
# Adding P=500, P=5000, P=10000 gives 5 P-slices.

PHASE_6_KP_SWEEP_AT_P_500 = [
    # K/P sweep at fixed P=500.
    # We already have at P=500: K/P = 200 (phase 4), 1000 (phase 2).
    # Add K/P = 25, 100, 2000, 4000, 8000 for matched coverage.
    (500,     12_500),      # K/P = 25
    (500,     50_000),      # K/P = 100
    (500,  1_000_000),      # K/P = 2000
    (500,  2_000_000),      # K/P = 4000
    (500,  4_000_000),      # K/P = 8000
]

PHASE_7_KP_SWEEP_AT_P_5000 = [
    # K/P sweep at fixed P=5000.
    # We already have at P=5000: K/P = 100 (phase 1), 200 (phase 4),
    # 1000 (phase 2).
    # Add K/P = 25, 2000, 4000 for matched coverage. K/P=8000 (K=40M) is
    # too large for routine inclusion; can be added as an extension.
    (5_000,    125_000),    # K/P = 25
    (5_000, 10_000_000),    # K/P = 2000
    (5_000, 20_000_000),    # K/P = 4000
]

PHASE_8_KP_SWEEP_AT_P_10000 = [
    # K/P sweep at fixed P=10000.
    # We already have at P=10000: K/P = 1000 (phase 2).
    # Add K/P = 25, 100, 200, 2000 for matched coverage. K/P=4000+ is too
    # large for routine inclusion.
    (10_000,    250_000),    # K/P = 25
    (10_000,  1_000_000),    # K/P = 100
    (10_000,  2_000_000),    # K/P = 200
    (10_000, 20_000_000),    # K/P = 2000
]


# Pivot anchor experiments (Experiment A follow-up):
# After Experiment A revealed the constraint a(P) + γ·b(P) ≈ κ with
# γ ≈ 6.70 and κ ≈ 1.616 (cross-validated, R²=0.992 across 33 points),
# we firm up κ via two complementary checks.

PHASE_9_PIVOT_DENSITY_AT_P_1000 = [
    # High-density sweep near the pivot K/P ≈ 812 at P=1000.
    # Goal: measure κ directly to sub-percent precision rather than via
    # the (a, b) constraint. We already have K/P=500 (K=500k) and
    # K/P=1000 (K=1M) at P=1000. Add 4 points in between.
    (1_000,  600_000),     # K/P = 600
    (1_000,  700_000),     # K/P = 700
    (1_000,  800_000),     # K/P = 800 — closest to pivot
    (1_000,  900_000),     # K/P = 900
]

PHASE_10_KP_SWEEP_AT_P_200 = [
    # K/P sweep at fixed P=200 — extend constraint validation to a new P
    # value below the current range (smallest tested was P=500).
    # We already have K/P=25 (K=5k) from phase 1. Add 4 more.
    (200,     20_000),       # K/P = 100
    (200,    100_000),       # K/P = 500
    (200,    200_000),       # K/P = 1000
    (200,    400_000),       # K/P = 2000
]


# Densification phases (May 2026 follow-up):
# Phase 10 results showed P=200 lies off the pivot constraint determined
# by P ∈ {500..10000}. Two questions:
#   (a) Is P=200's deviation a smooth small-P drift, or measurement noise?
#   (b) Does the constraint stabilize asymptotically as P grows?
# We probe (a) by densifying small P with P=300, 400, 700, and (b) by
# pushing larger with P=20000, 50000.

PHASE_11_SMALL_P_DENSIFY = [
    # Small-P densification: P ∈ {300, 400, 700}
    # K/P sweep at each: {25, 100, 500, 1000, 2000} — 5 points each
    (300,      7_500),       # K/P = 25
    (300,     30_000),       # K/P = 100
    (300,    150_000),       # K/P = 500
    (300,    300_000),       # K/P = 1000
    (300,    600_000),       # K/P = 2000
    
    (400,     10_000),       # K/P = 25
    (400,     40_000),       # K/P = 100
    (400,    200_000),       # K/P = 500
    (400,    400_000),       # K/P = 1000
    (400,    800_000),       # K/P = 2000
    
    (700,     17_500),       # K/P = 25
    (700,     70_000),       # K/P = 100
    (700,    350_000),       # K/P = 500
    (700,    700_000),       # K/P = 1000
    (700,  1_400_000),       # K/P = 2000
]

PHASE_12_LARGE_P_20K = [
    # Push to P=20000. K/P up to 1000 (K=20M) — beyond that gets heavy.
    (20_000,    500_000),     # K/P = 25
    (20_000,  2_000_000),     # K/P = 100
    (20_000,  4_000_000),     # K/P = 200
    (20_000, 10_000_000),     # K/P = 500
    (20_000, 20_000_000),     # K/P = 1000
]

PHASE_13_LARGE_P_50K = [
    # Push to P=50000. Memory and time scale roughly with P×K, so we
    # cap at K/P=200 (K=10M) for routine; larger needs ~hours.
    (50_000,  1_250_000),     # K/P = 25
    (50_000,  5_000_000),     # K/P = 100
    (50_000, 10_000_000),     # K/P = 200
    (50_000, 25_000_000),     # K/P = 500 — heavy, ~1-2 hr
    # K/P = 1000 (K=50M) would be ~3-5 hr; skip unless needed
]


# ---------------------------------------------------------------------------
# Per-run analysis (no print spam, returns a dict)
# ---------------------------------------------------------------------------

def run_one(P, K_max, chunk_K=None, top_classes=120, ckpt_dir='./ckpts',
            output_dir='./pickles', verbose=True):
    """Run streaming gram + eigh for (P, K_max) and return a result dict.

    top_classes: how many top squarefree classes to compute C estimates for.
                 Make this generous (>n_above_edge) so we can extract
                 c at multiple depths.
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f'.ckpt_gram_{P}_{K_max // 1000}k.pkl')
    out_path = os.path.join(output_dir, f'spectral_gram_{P}_{K_max // 1000}k.pkl')

    # Pick a sensible chunk size if not provided
    if chunk_K is None:
        # Float32 chunk uses 4·P·chunk_K bytes; keep it under ~4 GB
        target_bytes = 4_000_000_000
        chunk_K = max(50_000, min(500_000,
                                  target_bytes // (4 * P) // 50_000 * 50_000))
        # ensure not larger than K_max
        chunk_K = min(chunk_K, max(50_000, K_max // 4))

    if verbose:
        print(f"\n{'='*70}")
        print(f"RUN: P={P}, K_max={K_max:_}, K/P={K_max/P:.0f}, "
              f"chunk_K={chunk_K:_}")
        print(f"{'='*70}", flush=True)

    t_start = time.time()

    G, r, primes, N, qr_tables = stream_gram(
        P, K_max, chunk_K=chunk_K, ckpt_path=ckpt_path, verbose=verbose)
    t_gram = time.time() - t_start

    if verbose:
        print(f"  Gram built in {t_gram:.1f}s, eigh on {P}x{P}...", flush=True)
    t1 = time.time()
    eigvals = np.linalg.eigvalsh(G)[::-1]
    sigma_sq = eigvals
    sigma = np.sqrt(np.maximum(sigma_sq, 0))
    if verbose:
        print(f"  eigh done in {time.time()-t1:.2f}s", flush=True)

    # Class sizes
    sizes = class_sizes_for_range(K_max)
    sorted_classes = sorted(sizes.items(), key=lambda x: -x[1])
    n_use = min(top_classes, len(sorted_classes), P)

    # Per-class C estimates
    rows = []
    for rank, (d, N_d) in enumerate(sorted_classes[:n_use]):
        col = compute_class_column(d, primes, qr_tables)
        c_d = col.astype(np.float64) - r
        norm_sq = float((c_d * c_d).sum())
        sigma_obs = float(sigma[rank])
        # σ²_obs ≈ N_d · ‖c_d‖² + C · ‖c_d‖²  ⇒  C = σ²_obs/‖c_d‖² - N_d
        C_est = sigma_obs ** 2 / norm_sq - N_d
        rows.append({
            'rank': rank + 1, 'd': d, 'N_d': N_d,
            'sigma_obs': sigma_obs, 'norm_sq': norm_sq, 'C_est': C_est,
        })

    # MP edge & n_above
    mp_edge = float(np.sqrt(N * 0.25) * (1 + np.sqrt(P / N)))
    n_above = int(np.sum(sigma > mp_edge))
    n_above_loose = int(np.sum(sigma > 1.1 * mp_edge))

    # C∞ at multiple depths (linear fit C = C∞ + C₁/N_d)
    def c_at_depth(n_d):
        if n_d > len(rows) or n_d < 2:
            return None, None
        Cs = np.array([r_['C_est'] for r_ in rows[:n_d]])
        Ns = np.array([r_['N_d'] for r_ in rows[:n_d]])
        A = np.column_stack([np.ones(n_d), 1.0 / Ns])
        coef, *_ = np.linalg.lstsq(A, Cs, rcond=None)
        C_inf = float(coef[0])
        return C_inf, C_inf * P / K_max

    # Also rank-1-only c (just C_est at rank 1 / use directly)
    c_rank1 = rows[0]['C_est'] * P / K_max

    depths = {}
    for n_d in [6, 12, 18, 24, 30, 50, n_above, n_above_loose, n_use]:
        if n_d <= 1 or n_d > len(rows):
            continue
        C_inf, c = c_at_depth(n_d)
        depths[n_d] = (C_inf, c)

    # Frobenius
    sum_obs = float(sigma_sq.sum())

    result = {
        'P': P,
        'K_max': K_max,
        'KoverP': K_max / P,
        'N': N,
        'wall_time': time.time() - t_start,
        'gram_time': t_gram,
        'sigma_top': sigma[:max(200, n_above_loose + 20)].tolist(),
        'class_rows': rows,
        'mp_edge': mp_edge,
        'n_above_edge': n_above,
        'n_above_1p1_edge': n_above_loose,
        'sum_sigma_sq': sum_obs,
        'c_rank1': c_rank1,
        'C_rank1': rows[0]['C_est'],
        'depths': depths,  # {n_d: (C_inf, c)}
    }

    # Save full pickle (compact — no eigvecs, just sigmas and class table)
    with open(out_path, 'wb') as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    if verbose:
        print(f"  Saved {out_path}")
        print(f"  n_above_edge={n_above}, c_rank1={c_rank1:.4f}", flush=True)

    # Clean up the chunk-level ckpt now that we're done
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    return result


# ---------------------------------------------------------------------------
# Sweep checkpoint
# ---------------------------------------------------------------------------

def load_sweep_state(path):
    if not os.path.exists(path):
        return {'completed': {}}  # {(P, K): result_dict}
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_sweep_state(state, path):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def fmt_depth(depths_dict, key):
    if key not in depths_dict:
        return '   --   '
    _, c = depths_dict[key]
    if c is None:
        return '   --   '
    return f'{c:>7.4f}'


def report(state, fp=sys.stdout):
    completed = state['completed']
    if not completed:
        print("No completed runs yet.", file=fp)
        return

    # Sort by K/P then P
    rows = sorted(completed.values(), key=lambda r: (r['KoverP'], r['P']))

    print(file=fp)
    print("=" * 110, file=fp)
    print("MATCHED-DEPTH COMPARISON TABLE", file=fp)
    print("=" * 110, file=fp)
    print(file=fp)
    print(f"{'P':>6} {'K':>10} {'K/P':>6} {'n_ab':>5} {'rank1':>8}"
          f" {'top6':>8} {'top12':>8} {'top24':>8} {'top_n_ab':>9}"
          f" {'wall':>7}", file=fp)
    print("-" * 110, file=fp)

    for r in rows:
        d = r['depths']
        n_ab = r['n_above_edge']

        rank1 = f'{r["c_rank1"]:>7.4f}'
        top6 = fmt_depth(d, 6)
        top12 = fmt_depth(d, 12)
        top24 = fmt_depth(d, 24)

        # c at depth = n_above_edge (best "structured signal only" reading)
        if n_ab in d and n_ab >= 2:
            top_nab = f'{d[n_ab][1]:>7.4f}'
        else:
            top_nab = '   --  '

        wall = f'{r["wall_time"]:>6.0f}s'

        print(f" {r['P']:>5} {r['K_max']:>10_} {r['KoverP']:>6.0f}"
              f" {n_ab:>5} {rank1:>8} {top6:>8} {top12:>8} {top24:>8}"
              f" {top_nab:>9} {wall:>7}", file=fp)

    print(file=fp)
    print("Frobenius identity check:", file=fp)
    print(f"  {'P':>6} {'K':>10} {'Σσ²':>18}", file=fp)
    for r in rows:
        print(f"  {r['P']:>6} {r['K_max']:>10_} {r['sum_sigma_sq']:>18.2f}",
              file=fp)
    print(file=fp)

    # Slope analyses if we have enough points
    print("=" * 110, file=fp)
    print("SLOPE FITS — c vs log(K/P) at each fixed depth", file=fp)
    print("=" * 110, file=fp)

    # Group by depth and fit c = a + b·log(K/P)
    for label, depth_key in [('rank1', 'rank1'), ('top6', 6),
                              ('top12', 12), ('top24', 24)]:
        pts = []
        for r in rows:
            if depth_key == 'rank1':
                c = r['c_rank1']
                pts.append((np.log(r['KoverP']), c, np.log(r['P'])))
            elif depth_key in r['depths']:
                _, c = r['depths'][depth_key]
                if c is not None:
                    pts.append((np.log(r['KoverP']), c, np.log(r['P'])))

        if len(pts) >= 3:
            x = np.array([p[0] for p in pts])
            y = np.array([p[1] for p in pts])
            # 1-var fit: c = a + b·log(K/P)
            A = np.column_stack([np.ones_like(x), x])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = y - A @ coef
            ss_tot = np.sum((y - y.mean())**2)
            ss_res = np.sum(resid**2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
            print(f"  {label:>8}:  c ≈ {coef[0]:.4f} + {coef[1]:.4f}·log(K/P)"
                  f"   R² = {r2:.4f}   ({len(pts)} pts)", file=fp)

            # 2-var fit: c = a + b·log(K/P) + c·log(P) — only if P varies
            xp = np.array([p[2] for p in pts])
            if xp.std() > 0.5:  # need at least some P spread
                A2 = np.column_stack([np.ones_like(x), x, xp])
                coef2, *_ = np.linalg.lstsq(A2, y, rcond=None)
                resid2 = y - A2 @ coef2
                ss_res2 = np.sum(resid2**2)
                r2_2 = 1 - ss_res2 / ss_tot if ss_tot > 0 else float('nan')
                print(f"            c ≈ {coef2[0]:.4f} + {coef2[1]:.4f}·log(K/P)"
                      f" + {coef2[2]:+.4f}·log(P)"
                      f"   R² = {r2_2:.4f}", file=fp)

    print(file=fp)
    print("=" * 110, file=fp)
    print("PER-DEPTH c WITHIN EACH RUN (depth-dependence of c)", file=fp)
    print("=" * 110, file=fp)
    print(f"{'P':>6} {'K/P':>6} {'rank1':>8} {'top6':>8} {'top12':>8}"
          f" {'top24':>8} {'top50':>8}", file=fp)
    for r in rows:
        d = r['depths']
        print(f" {r['P']:>5} {r['KoverP']:>6.0f}"
              f" {r['c_rank1']:>8.4f}"
              f" {fmt_depth(d, 6):>8}"
              f" {fmt_depth(d, 12):>8}"
              f" {fmt_depth(d, 24):>8}"
              f" {fmt_depth(d, 50):>8}", file=fp)
    print(file=fp)

    # ---- Fixed-P slices (K/P-slope at each P, no P confound) ----
    print(file=fp)
    print("=" * 110, file=fp)
    print("FIXED-P SLICE: c vs log(K/P) at each P (K/P-slope, no P confound)",
          file=fp)
    print("=" * 110, file=fp)

    by_P = {}
    for r in rows:
        by_P.setdefault(r['P'], []).append(r)

    for P_val, group in sorted(by_P.items()):
        if len(group) < 3:
            continue
        group_sorted = sorted(group, key=lambda r: r['KoverP'])
        print(f"\n  P = {P_val}  ({len(group_sorted)} points):", file=fp)
        print(f"    {'K/P':>7}  {'rank1':>8} {'top6':>8} {'top12':>8} {'top24':>8}",
              file=fp)
        for r in group_sorted:
            d = r['depths']
            print(f"    {r['KoverP']:>7.0f}  {r['c_rank1']:>8.4f}"
                  f" {fmt_depth(d, 6):>8} {fmt_depth(d, 12):>8}"
                  f" {fmt_depth(d, 24):>8}", file=fp)

        for label, key in [('rank1', 'rank1'), ('top6', 6),
                           ('top12', 12), ('top24', 24)]:
            xs, ys = [], []
            for r in group_sorted:
                if key == 'rank1':
                    ys.append(r['c_rank1'])
                    xs.append(np.log(r['KoverP']))
                elif key in r['depths']:
                    _, c_v = r['depths'][key]
                    if c_v is not None:
                        ys.append(c_v)
                        xs.append(np.log(r['KoverP']))
            if len(xs) < 3:
                continue
            xs, ys = np.array(xs), np.array(ys)
            A = np.column_stack([np.ones_like(xs), xs])
            coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
            ss_tot = np.sum((ys - ys.mean())**2)
            r2 = 1 - np.sum((ys - A @ coef)**2) / ss_tot if ss_tot > 0 else 1.0
            print(f"    fit {label:>6}: c ≈ {coef[0]:.4f} + {coef[1]:.4f}"
                  f"·log(K/P)  R²={r2:.4f}", file=fp)

    # ---- Fixed-K/P slices (P-dependence at each K/P) ----
    print(file=fp)
    print("=" * 110, file=fp)
    print("FIXED-K/P SLICE: c vs log(P) at each K/P (P-dependence, no K/P confound)",
          file=fp)
    print("=" * 110, file=fp)

    by_KP = {}
    for r in rows:
        by_KP.setdefault(round(r['KoverP']), []).append(r)

    for KP_val, group in sorted(by_KP.items()):
        if len(group) < 2:
            continue
        group_sorted = sorted(group, key=lambda r: r['P'])
        print(f"\n  K/P = {KP_val}  ({len(group_sorted)} points):", file=fp)
        print(f"    {'P':>6}  {'rank1':>8} {'top6':>8} {'top12':>8} {'top24':>8}",
              file=fp)
        for r in group_sorted:
            d = r['depths']
            print(f"    {r['P']:>6}  {r['c_rank1']:>8.4f}"
                  f" {fmt_depth(d, 6):>8} {fmt_depth(d, 12):>8}"
                  f" {fmt_depth(d, 24):>8}", file=fp)

        if len(group_sorted) >= 3:
            for label, key in [('rank1', 'rank1'), ('top6', 6),
                               ('top12', 12), ('top24', 24)]:
                xs, ys = [], []
                for r in group_sorted:
                    if key == 'rank1':
                        ys.append(r['c_rank1'])
                        xs.append(np.log(r['P']))
                    elif key in r['depths']:
                        _, c_v = r['depths'][key]
                        if c_v is not None:
                            ys.append(c_v)
                            xs.append(np.log(r['P']))
                if len(xs) < 3:
                    continue
                xs, ys = np.array(xs), np.array(ys)
                A = np.column_stack([np.ones_like(xs), xs])
                coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
                ss_tot = np.sum((ys - ys.mean())**2)
                r2 = 1 - np.sum((ys - A @ coef)**2) / ss_tot if ss_tot > 0 else 1.0
                print(f"    fit {label:>6}: c ≈ {coef[0]:.4f} + {coef[1]:.4f}"
                      f"·log(P)  R²={r2:.4f}", file=fp)

    print(file=fp)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', type=int,
                    choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                    default=None,
                    help='Run only phase 1-13 (default: all)')
    ap.add_argument('--resume', action='store_true',
                    help='Resume from sweep checkpoint')
    ap.add_argument('--report-only', action='store_true',
                    help='Just report from completed runs, do not run anything')
    ap.add_argument('--state', type=str, default='./sweep_state.pkl')
    ap.add_argument('--ckpt-dir', type=str, default='./ckpts')
    ap.add_argument('--out-dir', type=str, default='./pickles')
    ap.add_argument('--report-out', type=str, default='./sweep_report.txt')
    ap.add_argument('--top-classes', type=int, default=120,
                    help='Number of top squarefree classes to compute C for')
    ap.add_argument('--chunk', type=int, default=None,
                    help='Chunk size in offsets (auto-pick if not set)')
    args = ap.parse_args()

    if args.phase is None:
        plan = (PHASE_1_ORIGINAL_NINE + PHASE_2_P_SWEEP_AT_KP_1000
                + PHASE_3_KP_SWEEP_AT_P_1000 + PHASE_4_P_SWEEP_AT_KP_200
                + PHASE_5_KP_SWEEP_AT_P_2000
                + PHASE_6_KP_SWEEP_AT_P_500
                + PHASE_7_KP_SWEEP_AT_P_5000
                + PHASE_8_KP_SWEEP_AT_P_10000
                + PHASE_9_PIVOT_DENSITY_AT_P_1000
                + PHASE_10_KP_SWEEP_AT_P_200
                + PHASE_11_SMALL_P_DENSIFY
                + PHASE_12_LARGE_P_20K
                + PHASE_13_LARGE_P_50K)
    elif args.phase == 1:
        plan = PHASE_1_ORIGINAL_NINE
    elif args.phase == 2:
        plan = PHASE_2_P_SWEEP_AT_KP_1000
    elif args.phase == 3:
        plan = PHASE_3_KP_SWEEP_AT_P_1000
    elif args.phase == 4:
        plan = PHASE_4_P_SWEEP_AT_KP_200
    elif args.phase == 5:
        plan = PHASE_5_KP_SWEEP_AT_P_2000
    elif args.phase == 6:
        plan = PHASE_6_KP_SWEEP_AT_P_500
    elif args.phase == 7:
        plan = PHASE_7_KP_SWEEP_AT_P_5000
    elif args.phase == 8:
        plan = PHASE_8_KP_SWEEP_AT_P_10000
    elif args.phase == 9:
        plan = PHASE_9_PIVOT_DENSITY_AT_P_1000
    elif args.phase == 10:
        plan = PHASE_10_KP_SWEEP_AT_P_200
    elif args.phase == 11:
        plan = PHASE_11_SMALL_P_DENSIFY
    elif args.phase == 12:
        plan = PHASE_12_LARGE_P_20K
    else:
        plan = PHASE_13_LARGE_P_50K

    state = load_sweep_state(args.state) if args.resume or args.report_only \
        else {'completed': {}}

    if args.report_only:
        report(state)
        with open(args.report_out, 'w') as f:
            report(state, fp=f)
        print(f"\nReport written to {args.report_out}")
        return

    # Run plan
    total_runs = len(plan)
    for idx, (P, K_max) in enumerate(plan, 1):
        key = (P, K_max)
        if key in state['completed']:
            print(f"\n[{idx}/{total_runs}] (P={P}, K={K_max:_}) — already done, "
                  f"skipping.", flush=True)
            continue

        print(f"\n[{idx}/{total_runs}] Starting (P={P}, K={K_max:_})...",
              flush=True)
        try:
            result = run_one(P, K_max,
                             chunk_K=args.chunk,
                             top_classes=args.top_classes,
                             ckpt_dir=args.ckpt_dir,
                             output_dir=args.out_dir,
                             verbose=True)
            state['completed'][key] = result
            save_sweep_state(state, args.state)
        except Exception as e:
            print(f"  ERROR on (P={P}, K={K_max}): {e}", flush=True)
            import traceback
            traceback.print_exc()
            print("  Continuing to next run.", flush=True)

    # Final report
    print("\n\n" + "=" * 70)
    print("ALL RUNS COMPLETE — FINAL REPORT")
    print("=" * 70)
    report(state)
    with open(args.report_out, 'w') as f:
        report(state, fp=f)
    print(f"\nReport written to {args.report_out}")


if __name__ == '__main__':
    main()

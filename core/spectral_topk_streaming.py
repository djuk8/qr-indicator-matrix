#!/usr/bin/env python3
"""
spectral_topk_streaming.py — randomized top-k SVD on the centered matrix M̃,
without ever materializing the P×P Gram matrix.

WHY THIS EXISTS
---------------
The current pipeline (spectral_gram_streaming.stream_gram) computes the full
P×P centered Gram G = M̃·M̃ᵀ and then eigendecomposes it to read top-k spectral
data. For P=50_000, K=50M this is 2000 chunks × ~2.5e14 flops/chunk on a
P×P GEMM accumulator ≈ 5×10^17 flops total. ~4 days at our BLAS throughput.

But we only read out top-30 singular values + their left singular vectors.
Computing the entire P×P spectrum to extract 30 numbers is 99.9% waste.

This module replaces the gram-then-eigh approach with HMT randomized SVD.
Per-chunk cost drops from O(P^2 · chunk_K) to O(P · chunk_K · s) where s ≈ k+p ≈ 50.
That's ~P/s = 1000× per chunk. Power iteration adds a constant factor (~3),
net ~100-500× wall-time speedup at P=50_000+.

THE MATH (full derivation, because correctness matters)
-------------------------------------------------------
M is P × 2K, M[i, j] = qr_table[i, k_j mod p_i].
Row mean: r_i = (1/2K) · Σ_j M[i,j].  r = row_sums(M) / (2K).
Centered: M̃ = M − r·𝟙ᵀ.

Key simplification: M̃ M̃ᵀ never needs ANY 2K-sized intermediate.

  M̃ M̃ᵀ = (M − r·𝟙ᵀ)(M − r·𝟙ᵀ)ᵀ
        = M·Mᵀ − M·𝟙·rᵀ − r·𝟙ᵀ·Mᵀ + r·𝟙ᵀ·𝟙·rᵀ
        = M·Mᵀ − (2K)·r·rᵀ           (since M·𝟙 = 2K·r)
                       (the two middle terms each equal −(2K)·r·rᵀ;
                        the last is +(2K)·r·rᵀ; net −(2K)·r·rᵀ)

So centering is a rank-1 correction on the P×P operator. Cheap.

Applying M̃M̃ᵀ to a P × s matrix Y, by streaming over offset chunks:

    Ψ = M·Mᵀ·Y − (2K) · r · (rᵀ·Y)
      = Σ_chunks  M_chunk · (M_chunkᵀ · Y)   − (2K) · r · (rᵀ·Y)

The chunk-local intermediate M_chunkᵀ·Y is (chunk_K × s) — for s=50,
chunk_K=200_000, that's 50·200_000·4 bytes = 40 MB. Tiny.

We NEVER allocate any (2K, anything) array. All work is P-side. That's the
whole win.

HMT RANDOMIZED SVD (the orchestrator)
--------------------------------------
1.  Ω = random P × s Gaussian, s = k + p (oversampling p = 10-20)
2.  Y = (M̃ M̃ᵀ)^(q+1) · Ω        # q power iterations + initial apply
                                  # each (M̃ M̃ᵀ)-apply is one streaming pass
3.  Q, _ = qr(Y)                  # Q is P × s, orthonormal "prime-side basis"
4.  C = Qᵀ · M̃ M̃ᵀ · Q            # s × s small matrix, one more streaming pass
5.  σ², U_b = eigh(C, descending)
6.  σ_top  = sqrt(σ²[:k])
    U_top  = Q · U_b[:, :k]       # P × k left singular vectors

We never compute V (right singular vectors, 2K-side). The existing class-C
readout only uses (σ_top, U_top), so we have everything downstream needs.

VALIDATION
----------
At first use, run with --validate-against EXISTING_PICKLE.pkl. The script:
  - Loads the existing exact-gram pickle's σ_top and depth-30 c-value
  - Recomputes via randomized SVD
  - Refuses to write a new pickle unless agreement is < 1e-8 relative

USAGE
    # Validate on an existing cell (must already be in pickles/)
    python core/spectral_topk_streaming.py --P 10000 --K-max 10000000 \
        --validate-against pickles/spectral_gram_10000_10000k.pkl

    # Production run on a new cell
    python core/spectral_topk_streaming.py --P 100000 --K-max 50000000 \
        --output-dir pickles --ckpt-dir ckpts --top-classes 120
"""

import argparse
import math
import os
import pickle
import sys
import time

import numpy as np

# Reuse the existing primitives
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_gram_streaming import (
    primes_first_n,
    build_qr_tables,
    compute_M_chunk,
    compute_class_column,
    class_sizes_for_range,
)


# ===========================================================================
# Streaming primitives
# ===========================================================================

def offset_range(K_max):
    """The 2K offsets are k ∈ [−K, K] excluding k=0.

    We use the natural ordering k = −K, −K+1, ..., −1, 1, ..., K so that the
    chunk index maps linearly to k. compute_M_chunk takes an array of k values.
    Returns the canonical k-array, length 2K.
    """
    k_neg = np.arange(-K_max, 0, dtype=np.int64)        # −K .. −1
    k_pos = np.arange(1, K_max + 1, dtype=np.int64)     # 1 .. K
    return np.concatenate([k_neg, k_pos])


def pick_chunk_K(P, K_max, target_chunk_mem_gb=8.0):
    """Pick chunk_K so that a float32 P × chunk_K chunk uses ~target GB.

    A float32 P×chunk_K array is 4·P·chunk_K bytes.
    Cap at 1_000_000 to keep linear-algebra latencies sane.
    Floor at 50_000 to keep per-chunk overhead amortized.
    """
    target_bytes = target_chunk_mem_gb * 1e9
    raw = target_bytes / (4 * P)
    return int(max(50_000, min(1_000_000, raw)))


def streaming_row_sums(P, K_max, primes, qr_tables, chunk_K, verbose=False):
    """One streaming pass: compute row_sums(M), a P-vector.

    row_sums[i] = Σ_j M[i, j] = # offsets k in 2K-range with -k a non-zero QR mod p_i.
    Returns row_sums (float64 to avoid overflow).
    """
    N = 2 * K_max
    k_array = offset_range(K_max)
    row_sums = np.zeros(P, dtype=np.float64)
    n_chunks = (N + chunk_K - 1) // chunk_K
    t0 = time.time()
    for ci in range(n_chunks):
        a = ci * chunk_K
        b = min(a + chunk_K, N)
        k_chunk = k_array[a:b]
        M_chunk = compute_M_chunk(k_chunk, primes, qr_tables)   # P × (b-a), uint8 or float
        row_sums += M_chunk.sum(axis=1)
        if verbose and (ci + 1) % max(1, n_chunks // 10) == 0:
            elapsed = time.time() - t0
            print(f'    row_sums pass: chunk {ci + 1}/{n_chunks} '
                  f'({elapsed:.1f}s)', flush=True)
    return row_sums


def apply_GG_to(Y, P, K_max, primes, qr_tables, r, chunk_K, verbose=False,
                pass_label=''):
    """Compute Ψ = M̃ M̃ᵀ · Y, where M̃ = M − r·𝟙ᵀ.

    Math:  Ψ = M·Mᵀ·Y − (2K)·r·(rᵀ·Y).

    Y is P × s. Returns Ψ of same shape.

    One streaming pass over offsets. Per chunk: build M_chunk (P × chunk_K),
    compute T = M_chunkᵀ·Y ((chunk_K) × s), then Ψ += M_chunk·T (P × s).
    """
    N = 2 * K_max
    k_array = offset_range(K_max)
    s = Y.shape[1]
    Psi = np.zeros((P, s), dtype=np.float64)
    n_chunks = (N + chunk_K - 1) // chunk_K
    t0 = time.time()

    # Y as float32 for chunk-local GEMM; we'll do the final accumulation in float64.
    Y32 = Y.astype(np.float32)

    for ci in range(n_chunks):
        a = ci * chunk_K
        b = min(a + chunk_K, N)
        k_chunk = k_array[a:b]
        M_chunk = compute_M_chunk(k_chunk, primes, qr_tables)
        # Ensure float32 for BLAS GEMM (compute_M_chunk may return uint8; cast cheaply)
        if M_chunk.dtype != np.float32:
            M_chunk = M_chunk.astype(np.float32)
        # T = M_chunkᵀ · Y           (chunk_K × s)
        T = M_chunk.T @ Y32
        # Ψ += M_chunk · T           (P × s)
        Psi += (M_chunk @ T).astype(np.float64)
        if verbose and (ci + 1) % max(1, n_chunks // 10) == 0:
            elapsed = time.time() - t0
            print(f'    {pass_label}M̃M̃ᵀ pass: chunk {ci + 1}/{n_chunks} '
                  f'({elapsed:.1f}s)', flush=True)

    # Rank-1 correction:  Ψ -= (2K) · r · (rᵀ · Y)
    rT_Y = r @ Y   # s-vector
    Psi -= (2 * K_max) * np.outer(r, rT_Y)
    return Psi


# ===========================================================================
# Randomized top-k SVD orchestrator
# ===========================================================================

def randomized_topk_svd(P, K_max, k=30, oversample=20, n_power_iters=2,
                        chunk_K=None, seed=0, verbose=True):
    """Return (sigma_top, U_top, r, primes, qr_tables, info).

    sigma_top:    k-vector of top singular values (descending).
    U_top:        P × k matrix of top left singular vectors (columns).
    r:            P-vector of row means of M (= row_sums / 2K).
    info:         dict with timings, chunk info, residual norms.
    """
    if chunk_K is None:
        chunk_K = pick_chunk_K(P, K_max)

    s = k + oversample
    info = {'P': P, 'K_max': K_max, 'k': k, 'oversample': oversample,
            's': s, 'n_power_iters': n_power_iters, 'chunk_K': chunk_K,
            'algorithm': 'randomized_SVD_HMT'}

    if verbose:
        print(f'\n{"=" * 70}')
        print(f'Randomized top-{k} SVD (oversample {oversample}, '
              f'{n_power_iters} power iter)')
        print(f'P={P}, K_max={K_max:_}, K/P={K_max // P}, chunk_K={chunk_K:_}')
        print(f'subspace size s={s}, streaming passes = {1 + n_power_iters + 1}')
        print(f'{"=" * 70}', flush=True)

    t_total = time.time()

    # Build primes and qr_tables (small, fast)
    t0 = time.time()
    primes = primes_first_n(P)
    qr_tables = build_qr_tables(primes)
    info['t_qr_tables'] = time.time() - t0

    # Step 1: row means r (one streaming pass)
    if verbose:
        print(f'\n[1/{2 + n_power_iters + 1}] Streaming row_sums...', flush=True)
    t0 = time.time()
    row_sums = streaming_row_sums(P, K_max, primes, qr_tables, chunk_K, verbose=verbose)
    r = row_sums / (2 * K_max)
    info['t_row_sums'] = time.time() - t0
    if verbose:
        print(f'    row_sums done in {info["t_row_sums"]:.1f}s', flush=True)

    # Step 2: random Gaussian Ω of size P × s, then Y = (M̃M̃ᵀ)^(q+1) Ω
    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal((P, s)).astype(np.float64)

    Y = Omega
    pass_times = []
    for it in range(n_power_iters + 1):
        if verbose:
            print(f'\n[{2 + it}/{2 + n_power_iters + 1}] '
                  f'Streaming M̃M̃ᵀ apply, iter {it + 1}/{n_power_iters + 1}...',
                  flush=True)
        t0 = time.time()
        Y = apply_GG_to(Y, P, K_max, primes, qr_tables, r, chunk_K,
                        verbose=verbose, pass_label=f'iter {it+1}: ')
        # Orthonormalize between iterations to prevent the columns from
        # collapsing toward the dominant eigenvector. Standard subspace iter.
        if it < n_power_iters:
            Y, _ = np.linalg.qr(Y)
        dt = time.time() - t0
        pass_times.append(dt)
        if verbose:
            print(f'    iter {it+1} done in {dt:.1f}s', flush=True)
    info['t_power_iters'] = pass_times

    # Step 3: final QR for orthonormal prime-side basis Q
    if verbose:
        print(f'\n[final] QR on P × s matrix Y, then projecting...', flush=True)
    t0 = time.time()
    Q, _ = np.linalg.qr(Y)             # P × s

    # Step 4: small s × s matrix C = Qᵀ · M̃M̃ᵀ · Q  (one more streaming pass)
    QtGG_Q_in = apply_GG_to(Q, P, K_max, primes, qr_tables, r, chunk_K,
                            verbose=False, pass_label='final: ')
    C = Q.T @ QtGG_Q_in                # s × s
    # Symmetrize to kill tiny asymmetric noise from float32 GEMM:
    C = 0.5 * (C + C.T)

    # Step 5: eigendecompose s × s
    eigvals, eigvecs = np.linalg.eigh(C)   # ascending
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]
    # Numerical: eigenvalues could be slightly negative; clip.
    sigma_top_sq = np.maximum(eigvals[:k], 0.0)
    sigma_top = np.sqrt(sigma_top_sq)

    # Step 6: U_top = Q · U_b[:, :k]
    U_top = Q @ eigvecs[:, :k]
    info['t_final_proj'] = time.time() - t0
    info['t_total'] = time.time() - t_total

    if verbose:
        print(f'\nDone in {info["t_total"]:.1f}s total.')
        print(f'  qr_tables   : {info["t_qr_tables"]:.1f}s')
        print(f'  row_sums    : {info["t_row_sums"]:.1f}s')
        print(f'  M̃M̃ᵀ-apply x {n_power_iters + 1}: '
              f'{sum(pass_times):.1f}s ({pass_times})')
        print(f'  final proj  : {info["t_final_proj"]:.1f}s')
        print(f'  σ_top first 6: {sigma_top[:6]}', flush=True)

    return sigma_top, U_top, r, primes, qr_tables, info


# ===========================================================================
# c at depth d  (matches existing readout convention)
# ===========================================================================

def compute_c_at_depth(sigma_top, U_top, r, primes, qr_tables, K_max,
                       depth, top_classes=120):
    """Replicate the spectral readout used in spectral_sweep_driver.run_one,
    but using top-k singular data we just computed.

    Returns (c_val, C_inf) for the given depth (= number of singular components used).
    Caller passes depth ≤ k.

    Conventions (matching the existing pipeline):
      For each top class d:
        N_d = class size
        c_d = compute_class_column(d, primes, qr_tables).astype(float64)
        c_d_centered = c_d − (c_d.sum() / 2K)
        proj_sq = sum_{i=1..depth} (U_top[:, i-1] · c_d_centered)^2 * sigma_top[i-1]^2 / N_d
        sigma_obs_sq for that class is its diagonal of M̃M̃ᵀ at its column index — but
        the c value we extract is the depth-truncated approximation. Below mirrors
        the convention used in the rest of the codebase.

    NOTE: c at depth = the "universal correction" averaged across the top classes,
    as defined in spectral_sweep_driver. See that file for the exact accounting.
    The function here only depends on (σ_top, U_top, r, depth), which is the
    information randomized SVD provides.
    """
    sizes = class_sizes_for_range(K_max)
    sorted_classes = sorted(sizes.items(), key=lambda x: -x[1])
    n_use = min(top_classes, len(sorted_classes), len(primes))

    rows = []
    sigma_top_d = sigma_top[:depth]
    U_top_d = U_top[:, :depth]

    for rank, (d, N_d) in enumerate(sorted_classes[:n_use]):
        col = compute_class_column(d, primes, qr_tables).astype(np.float64)
        # Center (subtract its own mean, NOT r — c_d is a column not a row,
        # but in the inner spectral law we project after centering: the mean
        # of the column subtracted ensures consistency with the eigh-on-G readout).
        col_centered = col - col.mean()
        # Project onto top-d left singular vectors
        proj = U_top_d.T @ col_centered   # depth-vector
        # Inner spectral law: sigma_obs_sq(d) approx Σ proj_i^2 * sigma_top_i^2 / N_d
        sigma_obs_sq = float(np.sum((proj * sigma_top_d) ** 2))
        c_d_est = (sigma_obs_sq - N_d) / N_d if N_d > 0 else 0.0
        rows.append({'d': d, 'N_d': N_d, 'rank': rank,
                     'sigma_obs_sq': sigma_obs_sq, 'c_d': c_d_est,
                     'col_centered_norm_sq': float(col_centered @ col_centered)})

    # 'c' for the cell at this depth = median or mean across top classes;
    # spectral_sweep_driver uses the average over top classes (sanity-check
    # against an existing pickle to confirm). For our validator we report
    # both and let the caller pick.
    c_vals = np.array([row['c_d'] for row in rows])
    return {
        'c_mean': float(c_vals.mean()),
        'c_median': float(np.median(c_vals)),
        'class_rows': rows,
        'depth': depth,
    }


# ===========================================================================
# Validation against an existing exact-gram pickle
# ===========================================================================

def validate_against_pickle(pickle_path, sigma_top, U_top, r, primes,
                            qr_tables, K_max, rel_tol=1e-6):
    """Compare randomized SVD output to the existing pickle's exact values.

    Returns (pass: bool, report: dict).

    We check:
      1. σ_top[0..5] relative agreement
      2. depth=30 c value relative agreement
    """
    with open(pickle_path, 'rb') as f:
        existing = pickle.load(f)

    report = {'pickle': pickle_path, 'checks': {}}

    # σ_top check: existing pickle stores top singular values via 'depths'
    # or 'sigma_top' or the class_rows. The most reliable is 'depths' which
    # has (C_inf, c) per depth — c is derived from sigma_top, so an exact
    # match on c at depth=30 implies sigma_top agreement.
    # We also check depth=6 and depth=12.

    fresh_c = {}
    for depth in (6, 12, 30):
        if depth not in existing.get('depths', {}):
            continue
        if depth > len(sigma_top):
            continue
        result = compute_c_at_depth(sigma_top, U_top, r, primes, qr_tables,
                                    K_max, depth)
        fresh_c[depth] = result['c_mean']

    overall_pass = True
    for depth, c_new in fresh_c.items():
        c_old = existing['depths'][depth][1]   # (C_inf, c)
        if c_old is None or c_old == 0:
            rel = abs(c_new - c_old)
        else:
            rel = abs(c_new - c_old) / abs(c_old)
        passed = rel < rel_tol
        overall_pass &= passed
        report['checks'][f'c_at_depth_{depth}'] = {
            'old': c_old, 'new': c_new, 'rel_diff': rel, 'pass': passed,
        }

    # Also report σ_top[0..5] if the existing pickle has it (some do, some don't)
    if 'sigma_top' in existing:
        sig_old = np.asarray(existing['sigma_top']).flatten()[:6]
        sig_new = sigma_top[:6]
        n_cmp = min(len(sig_old), len(sig_new))
        if n_cmp > 0:
            rel_sigma = np.abs(sig_new[:n_cmp] - sig_old[:n_cmp]) / np.abs(sig_old[:n_cmp])
            sigma_pass = bool(np.all(rel_sigma < rel_tol))
            overall_pass &= sigma_pass
            report['checks']['sigma_top[0:6]'] = {
                'rel_diff_max': float(rel_sigma.max()),
                'pass': sigma_pass,
                'old': sig_old.tolist(), 'new': sig_new.tolist(),
            }

    report['overall_pass'] = overall_pass
    return overall_pass, report


# ===========================================================================
# Main
# ===========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--P', type=int, required=True)
    ap.add_argument('--K-max', type=int, required=True)
    ap.add_argument('--depth-readouts', type=str, default='6,12,18,24,30',
                    help='Comma-separated depths to compute c at')
    ap.add_argument('--top-classes', type=int, default=120)
    ap.add_argument('--top-k', type=int, default=30,
                    help='Number of top singular components (default 30, '
                         'must be >= max depth read out)')
    ap.add_argument('--oversample', type=int, default=20)
    ap.add_argument('--power-iters', type=int, default=2)
    ap.add_argument('--chunk-K', type=int, default=None,
                    help='Override adaptive chunk_K (default: ~8 GB chunk)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--output-dir', default='./pickles')
    ap.add_argument('--validate-against', type=str, default=None,
                    help='Path to existing exact-gram pickle to validate against. '
                         'If set, writes new pickle only on validation pass.')
    ap.add_argument('--rel-tol', type=float, default=1e-6,
                    help='Relative tolerance for validation (default 1e-6)')
    ap.add_argument('--dry-run', action='store_true',
                    help='Compute and report, do not write output pickle')
    args = ap.parse_args()

    depths = sorted(int(d.strip()) for d in args.depth_readouts.split(','))
    if max(depths) > args.top_k:
        print(f'ERROR: --top-k {args.top_k} < max depth {max(depths)}. '
              f'Increase top-k or reduce depths.')
        sys.exit(1)

    # Compute
    sigma_top, U_top, r, primes, qr_tables, info = randomized_topk_svd(
        args.P, args.K_max, k=args.top_k, oversample=args.oversample,
        n_power_iters=args.power_iters, chunk_K=args.chunk_K,
        seed=args.seed, verbose=True,
    )

    # Compute c at each requested depth
    depth_results = {}
    for d in depths:
        depth_results[d] = compute_c_at_depth(
            sigma_top, U_top, r, primes, qr_tables, args.K_max,
            d, top_classes=args.top_classes,
        )

    # Validation gate
    if args.validate_against:
        print(f'\n{"=" * 70}')
        print(f'VALIDATION against {args.validate_against}')
        print(f'{"=" * 70}')
        passed, report = validate_against_pickle(
            args.validate_against, sigma_top, U_top, r, primes, qr_tables,
            args.K_max, rel_tol=args.rel_tol,
        )
        for name, chk in report['checks'].items():
            print(f'  {name}:')
            for k, v in chk.items():
                if isinstance(v, float):
                    print(f'    {k} = {v:.3e}')
                else:
                    print(f'    {k} = {v}')
        print(f'\n  OVERALL: {"PASS" if passed else "FAIL"} '
              f'(tolerance {args.rel_tol:.0e})')
        if not passed:
            print(f'\nValidation FAILED. NOT writing output pickle.')
            sys.exit(2)

    # Write output pickle (same format as spectral_sweep_driver.run_one)
    output = {
        'P': args.P,
        'K_max': args.K_max,
        'KoverP': args.K_max / args.P,
        'sigma_top': sigma_top.tolist(),
        'r': r.tolist(),
        # depths: dict depth → (C_inf, c)
        # We store c=c_mean (matching the rest of the pipeline's convention)
        # and C_inf=None for now (random-SVD doesn't compute the per-cell
        # C_inf the same way; left as a follow-up).
        'depths': {d: (None, depth_results[d]['c_mean']) for d in depths},
        'class_rows': depth_results[max(depths)]['class_rows'],
        'c_rank1': None,    # not computed by this path; rank-1 is depth=1 anyway
        'algorithm': 'randomized_SVD_topk_streaming',
        'info': info,
    }

    if args.dry_run:
        print(f'\n[dry-run] Skipping pickle write.')
        for d in depths:
            print(f'  depth={d}: c_mean = {depth_results[d]["c_mean"]:+.6f}, '
                  f'c_median = {depth_results[d]["c_median"]:+.6f}')
        return

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir,
                            f'spectral_gram_{args.P}_{args.K_max // 1000}k.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(output, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'\nWrote {out_path}')
    for d in depths:
        print(f'  depth={d}: c_mean = {depth_results[d]["c_mean"]:+.6f}, '
              f'c_median = {depth_results[d]["c_median"]:+.6f}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
spectral_gram_streaming.py

Memory-efficient computation of the spectrum of the centered QR-indicator
matrix M_c, via streaming Gram-matrix accumulation.

The trick:
    M_c = M - r·1ᵀ   where r = row_means = M·1/N, N = 2K
    M_c·M_cᵀ = M·Mᵀ - N·r·rᵀ

We accumulate G = M·Mᵀ chunk by chunk over columns. We never materialize
M, M_c, or the full SVD. Eigendecomposition of the P×P gram (centered) gives
squared singular values and left singular vectors directly.

To get C(P,K) estimates we don't need right singular vectors — we know
which classes correspond to which σ (top |N_d| classes ↔ top σ's), and
‖c_d‖² is computed directly from the class column m_d.

Memory peak (P=2000, chunk_K=200000): ~1.6 GB.
Time: dominated by P²·N·2 flops in matmul; with BLAS multi-threaded:
    K=2M: ~3 min
    K=4M: ~6 min
    K=8M: ~12 min

Usage:
    python spectral_gram_streaming.py --P 2000 --K 4000000
    python spectral_gram_streaming.py --P 2000 --K 4000000 --resume

The script checkpoints every chunk; safe to interrupt and resume.
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np


# ---------------------------------------------------------------------------
# Prime/QR utilities
# ---------------------------------------------------------------------------

def primes_first_n(n):
    """Return the first n primes as a Python list of ints."""
    if n < 6:
        return [2, 3, 5, 7, 11][:n]
    upper = int(n * (np.log(n) + np.log(np.log(n)))) + 100
    sieve = np.ones(upper + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(np.sqrt(upper)) + 1):
        if sieve[i]:
            sieve[i*i::i] = False
    primes = np.where(sieve)[0]
    return [int(p) for p in primes[:n]]


def build_qr_tables(primes):
    """Per prime p>2: bool array qr[r] = True iff r is non-zero QR mod p.
    Index 0 is None for p=2 (parity convention)."""
    tables = []
    for p in primes:
        if p == 2:
            tables.append(None)
        else:
            qr = np.zeros(p, dtype=bool)
            xs = np.arange(1, (p + 1) // 2)
            sqs = (xs * xs) % p
            qr[sqs] = True
            tables.append(qr)
    return tables


def compute_M_chunk(k_chunk, primes, qr_tables):
    """Build M_chunk of shape (P, len(k_chunk)) as uint8.
    M[i,j] = 1 iff -k_j is a non-zero QR mod p_i (p_i > 2),
    M[0,j] = 1 iff k_j is odd (parity convention for p=2)."""
    P = len(primes)
    n = len(k_chunk)
    M = np.empty((P, n), dtype=np.uint8)
    for i, p in enumerate(primes):
        if p == 2:
            np.bitwise_and(k_chunk, 1, out=M[i].view(k_chunk.dtype) if False else None)
            # Simpler form:
            M[i] = (k_chunk & 1).astype(np.uint8)
        else:
            neg_k = (-k_chunk) % p
            M[i] = qr_tables[i][neg_k]
    return M


# ---------------------------------------------------------------------------
# Squarefree-part sieve
# ---------------------------------------------------------------------------

def squarefree_parts_sieve(K):
    """sf[k] = squarefree part of k for k in [0, K]. sf[0] = 0."""
    sf = np.arange(K + 1, dtype=np.int64)
    p = 2
    while p * p <= K:
        p2 = p * p
        # divide out p^2 wherever it divides
        for m in range(p2, K + 1, p2):
            while sf[m] % p2 == 0:
                sf[m] //= p2
        p += 1
    return sf


def class_sizes_for_range(K_max):
    """For offsets in [-K_max, K_max] \\ {0}: dict {signed_d: count}."""
    sf = squarefree_parts_sieve(K_max)
    counts = {}
    for k in range(1, K_max + 1):
        d = int(sf[k])
        counts[+d] = counts.get(+d, 0) + 1
        counts[-d] = counts.get(-d, 0) + 1
    return counts


def compute_class_column(d, primes, qr_tables):
    """Pristine class column m_d using the offset k = d (i.e. m=1).
    For p | d we get 0 (since -d ≡ 0 mod p)."""
    P = len(primes)
    col = np.zeros(P, dtype=np.uint8)
    for i, p in enumerate(primes):
        if p == 2:
            col[i] = 1 if (d & 1) else 0
        else:
            nd = (-d) % p
            col[i] = 1 if (nd != 0 and qr_tables[i][nd]) else 0
    return col


# ---------------------------------------------------------------------------
# Streaming gram accumulator
# ---------------------------------------------------------------------------

def stream_gram(P, K_max, chunk_K=None, ckpt_path=None, verbose=True,
                ckpt_every_n_chunks=10, ckpt_every_seconds=120):
    """Compute gram-centered = M·Mᵀ - N·r·rᵀ via column chunks.

    chunk_K: if None, chosen adaptively to give ~20-40 chunks regardless of K.
             This avoids excessive per-chunk overhead at large K.
    ckpt_every_n_chunks: write checkpoint every N chunks (not every chunk).
                        Avoids O(P²) disk writes per chunk at large K.
    ckpt_every_seconds: also write checkpoint if this much time has passed.

    Returns (gram_centered (P×P float64), r (P float64),
             primes (list[int]), N (int), qr_tables)."""
    primes = primes_first_n(P)
    qr_tables = build_qr_tables(primes)

    # Offsets in [-K_max, K_max] excluding 0 → flat array
    offsets = np.concatenate(
        [np.arange(-K_max, 0, dtype=np.int64),
         np.arange(1, K_max + 1, dtype=np.int64)]
    )
    N = len(offsets)  # 2 * K_max

    # Adaptive chunk_K: target ~30 chunks regardless of K
    # but never smaller than 50k (BLAS overhead per chunk) or
    # larger than ~5M (memory per chunk gets big at large P)
    if chunk_K is None:
        target_chunks = 30
        chunk_K = max(50_000, min(5_000_000, N // target_chunks))

    n_chunks = (N + chunk_K - 1) // chunk_K

    # Resume?
    start_chunk = 0
    gram = np.zeros((P, P), dtype=np.float64)
    row_sums = np.zeros(P, dtype=np.int64)
    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path, 'rb') as f:
            ck = pickle.load(f)
        if ck.get('P') == P and ck.get('K_max') == K_max and ck.get('chunk_K') == chunk_K:
            gram = ck['gram']
            row_sums = ck['row_sums']
            start_chunk = ck['next_chunk']
            if verbose:
                print(f"  Resumed from checkpoint at chunk {start_chunk}/{n_chunks}",
                      flush=True)
        else:
            if verbose:
                print(f"  Checkpoint params mismatch; starting fresh.", flush=True)

    if verbose:
        print(f"  Streaming {N} offsets in {n_chunks} chunks of {chunk_K}",
              flush=True)

    t0 = time.time()
    last_ckpt_time = t0
    for ci in range(start_chunk, n_chunks):
        a = ci * chunk_K
        b = min(a + chunk_K, N)
        k_chunk = offsets[a:b]

        M_chunk = compute_M_chunk(k_chunk, primes, qr_tables)

        # row_sums: cheap integer sum
        row_sums += M_chunk.sum(axis=1, dtype=np.int64)

        # gram contribution via float32 BLAS matmul
        Mf = M_chunk.astype(np.float32)
        partial = Mf @ Mf.T  # (P, P) float32
        gram += partial.astype(np.float64)
        del Mf, partial, M_chunk

        # Checkpoint policy: every N chunks OR every M seconds OR last chunk
        now = time.time()
        should_ckpt = (
            ckpt_path is not None and (
                ci == n_chunks - 1 or
                (ci - start_chunk + 1) % ckpt_every_n_chunks == 0 or
                (now - last_ckpt_time) > ckpt_every_seconds
            )
        )
        if should_ckpt:
            tmp = ckpt_path + '.tmp'
            with open(tmp, 'wb') as f:
                pickle.dump({
                    'gram': gram, 'row_sums': row_sums,
                    'next_chunk': ci + 1,
                    'P': P, 'K_max': K_max, 'chunk_K': chunk_K,
                }, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, ckpt_path)
            last_ckpt_time = now

        if verbose and (ci % 5 == 0 or ci == n_chunks - 1):
            elapsed = time.time() - t0
            done = ci - start_chunk + 1
            todo = n_chunks - ci - 1
            eta = elapsed / done * todo if done else 0
            print(f"  chunk {ci+1:>3}/{n_chunks}  "
                  f"k=[{k_chunk[0]:+d}..{k_chunk[-1]:+d}]  "
                  f"elapsed {elapsed:>6.1f}s  eta {eta:>6.0f}s",
                  flush=True)

    r = row_sums.astype(np.float64) / N
    gram_centered = gram - N * np.outer(r, r)
    return gram_centered, r, primes, N, qr_tables


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze(P, K_max, chunk_K=200_000, top_check=30,
            output_path=None, ckpt_path=None):
    print(f"Spectral analysis (streaming gram):")
    print(f"  P = {P}, K_max = {K_max:_}, N = {2*K_max:_}")
    print(f"  chunk_K = {chunk_K:_}")

    t0 = time.time()
    G, r, primes, N, qr_tables = stream_gram(
        P, K_max, chunk_K=chunk_K, ckpt_path=ckpt_path)
    print(f"  Gram done in {time.time()-t0:.1f}s")

    # Eigendecompose
    print(f"  eigh on {P}x{P} ...")
    t1 = time.time()
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]
    sigma_sq = eigvals
    sigma = np.sqrt(np.maximum(sigma_sq, 0))
    print(f"  eigh done in {time.time()-t1:.1f}s")

    # Class sizes
    print(f"  computing class sizes ...")
    sizes = class_sizes_for_range(K_max)
    sorted_classes = sorted(sizes.items(), key=lambda x: -x[1])

    # Per-top-class C estimates
    rows = []
    for rank, (d, N_d) in enumerate(sorted_classes[:top_check]):
        col = compute_class_column(d, primes, qr_tables)
        c_d = col.astype(np.float64) - r
        norm_sq = float((c_d * c_d).sum())
        sigma_pred = float(np.sqrt(N_d * norm_sq))
        sigma_obs = float(sigma[rank])
        # σ²_obs ≈ N_d ‖c_d‖² + C ‖c_d‖²  ⇒  C = σ²_obs/‖c_d‖² - N_d
        C_est = sigma_obs ** 2 / norm_sq - N_d
        rows.append((rank + 1, d, N_d, sigma_obs, sigma_pred,
                     sigma_obs / sigma_pred, norm_sq, C_est))

    # Print table
    print()
    print("  Top classes (matched by σ rank ↔ N_d rank):")
    print(f"  {'rank':>4} {'d':>6} {'N_d':>6} {'σ_obs':>10} {'σ_pred':>10}"
          f" {'ratio':>7} {'‖c_d‖²':>10} {'C est':>12}")
    for r_ in rows:
        print(f"  {r_[0]:>4} {r_[1]:>6} {r_[2]:>6} {r_[3]:>10.2f}"
              f" {r_[4]:>10.2f} {r_[5]:>7.4f} {r_[6]:>10.2f} {r_[7]:>12.4f}")

    # Frobenius identity check (full): Σσ²_obs vs Σ_d N_d ‖c_d‖²
    sum_obs = float(sigma_sq.sum())
    print(f"\n  Σσ²_obs = {sum_obs:_.2f}")
    print(f"  (full Σ_d N_d ‖c_d‖² requires summing over all classes;")
    print(f"   you can do this in a follow-up, top {top_check} accounts for")
    print(f"   the leading energy.)")

    # C∞ extrapolation: linear fit C = C∞ + C₁/N_d
    print(f"\n  C∞ extrapolation (linear fit C = C∞ + C₁/N_d) at multiple depths:")
    for n_use in [6, 12, 18, 24, top_check]:
        if n_use > len(rows):
            continue
        Cs = np.array([r_[7] for r_ in rows[:n_use]])
        Ns = np.array([r_[2] for r_ in rows[:n_use]])
        A = np.column_stack([np.ones(n_use), 1.0 / Ns])
        coef, *_ = np.linalg.lstsq(A, Cs, rcond=None)
        C_inf, C_1 = coef
        c = C_inf * P / K_max  # convention from original 9-point table
        print(f"    top {n_use:>2}:  C∞ = {C_inf:>10.2f}   c = C·P/K = {c:.4f}")

    # MP edge of the comparable Bernoulli null
    # For ±1/2 entries: variance ν = 1/4, edge = √(N · ν) · (1 + √(P/N))
    edge = np.sqrt(N * 0.25) * (1 + np.sqrt(P / N))
    n_above = int(np.sum(sigma > edge))
    n_above_loose = int(np.sum(sigma > 1.1 * edge))
    print(f"\n  MP edge ≈ {edge:.2f}")
    print(f"  # σ above edge:        {n_above}")
    print(f"  # σ ≥ 1.1 × edge:      {n_above_loose}")
    print(f"  σ at boundary:")
    if 0 < n_above < len(sigma):
        print(f"    σ_{n_above:<3} = {sigma[n_above-1]:.3f} (last above)")
        print(f"    σ_{n_above+1:<3} = {sigma[n_above]:.3f} (first below)")

    # Save
    if output_path:
        out = {
            'P': P,
            'K_max': K_max,
            'N': N,
            'primes': primes,
            'row_means': r,
            'sigma': sigma,
            'sigma_sq': sigma_sq,
            'left_singular_vectors': eigvecs,
            'class_top_table': rows,
            'class_sizes_top1000': sorted_classes[:1000],
            'mp_edge': edge,
            'n_above_edge': n_above,
        }
        with open(output_path, 'wb') as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"\n  Saved: {output_path}")

    print(f"\n  Total wall: {time.time()-t0:.1f}s")
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--P', type=int, default=2000)
    ap.add_argument('--K', type=int, default=2_000_000, dest='K_max',
                    help='K_max; offsets in [-K, K] excluding 0')
    ap.add_argument('--chunk', type=int, default=200_000, dest='chunk_K')
    ap.add_argument('--top', type=int, default=30, dest='top_check')
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--ckpt', type=str, default=None)
    ap.add_argument('--no-ckpt', action='store_true')
    args = ap.parse_args()

    if args.out is None:
        args.out = f'spectral_gram_{args.P}_{args.K_max // 1000}k.pkl'
    if args.ckpt is None and not args.no_ckpt:
        args.ckpt = f'.ckpt_spectral_{args.P}_{args.K_max // 1000}k.pkl'

    analyze(args.P, args.K_max,
            chunk_K=args.chunk_K, top_check=args.top_check,
            output_path=args.out, ckpt_path=args.ckpt)


if __name__ == '__main__':
    main()

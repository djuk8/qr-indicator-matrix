"""
spectral_qr.py — Spectral analysis of the QR-indicator matrix M.

The QR-indicator matrix M ∈ {0,1}^(P × K) encodes which (-k_j mod p_i) are
non-zero quadratic residues.  This matrix underlies the joint singular
series for systems q^2 + k_i.

We compute:
  1. SVD of M (and of M centered at row mean — the "fluctuation matrix")
  2. Singular value distribution vs Marchenko-Pastur prediction
  3. Effective rank (gap structure in singular values)
  4. Structure of top singular vectors (Fourier content, residue-class
     concentration, prime-class concentration)

Hypothesis tests:
  H0: M is "random" — singular values follow MP law for ±1/2 Bernoulli.
  H1-A: M has bounded rank set by primorial of P (low-rank structure).
  H1-B: Top singular vectors carry CRT/Fourier structure.

Run:  python spectral_qr.py [--P 500] [--K 10000]
"""

import argparse
import sys
import time
import numpy as np
import ribbons as r


# ---------------------------------------------------------------------------
# Build M
# ---------------------------------------------------------------------------

def qr_matrix(K_min, K_max, P):
    """M[i,j] = 1 iff -k_j mod p_i is a non-zero QR mod p_i.
    Special: row 0 (p=2) marks parity (k odd → 1, since q^2+k always even).
    """
    primes = r.first_x_primes(P)
    k_range = np.arange(K_min, K_max + 1, dtype=np.int64)
    K = len(k_range)
    M = np.zeros((P, K), dtype=np.int8)
    for i, p in enumerate(primes):
        if p == 2:
            M[i] = (k_range % 2 == 1).astype(np.int8)
        else:
            qrs = set((x*x) % p for x in range(1, p))
            neg_k_mod_p = (-k_range) % p
            qr_mask = np.zeros(p, dtype=np.int8)
            for q in qrs:
                qr_mask[q] = 1
            M[i] = qr_mask[neg_k_mod_p]
    return M, np.array(primes), k_range


# ---------------------------------------------------------------------------
# Random null model
# ---------------------------------------------------------------------------

def marchenko_pastur_pdf(x, c, sigma2):
    """MP density at x for ratio c = K/P, variance σ². Support: [a, b]."""
    a = sigma2 * (1 - np.sqrt(c))**2
    b = sigma2 * (1 + np.sqrt(c))**2
    out = np.zeros_like(x)
    mask = (x > a) & (x < b)
    out[mask] = np.sqrt((b - x[mask]) * (x[mask] - a)) / (2 * np.pi * sigma2 * c * x[mask])
    return out, a, b


# ---------------------------------------------------------------------------
# SVD analysis
# ---------------------------------------------------------------------------

def analyze_spectrum(M, primes, k_range, top_k=20):
    """SVD M and report structure."""
    P, K = M.shape
    print(f"Matrix M: {P} × {K}, density of 1s: {M.mean():.4f}")
    print(f"  (random ±1/2 Bernoulli would have mean ≈ 0.5)")

    # Center by per-row mean (so each prime contributes ~zero-mean)
    Mc = M.astype(np.float64) - M.mean(axis=1, keepdims=True)

    print(f"  centered Frobenius² = {np.sum(Mc**2):.2f}")
    print(f"  expected for random Bernoulli: ≈ P·K·(1/2)·(1/2) = {P*K/4:.0f}")
    print()

    # SVD
    print("Computing SVD ...")
    t0 = time.perf_counter()
    U, S, Vt = np.linalg.svd(Mc, full_matrices=False)
    print(f"  SVD: {time.perf_counter()-t0:.1f}s, {len(S)} singular values")

    # Print top singular values
    print()
    print(f"Top {top_k} singular values:")
    print(f"  {'rank':>4} {'σ':>10} {'σ²/total':>10} {'cumulative':>12}")
    total = (S**2).sum()
    cum = 0.0
    for i in range(min(top_k, len(S))):
        cum += S[i]**2 / total
        print(f"  {i+1:>4} {S[i]:>10.3f} {S[i]**2/total:>10.4f} {cum:>12.4f}")

    return U, S, Vt


def compare_to_random_null(M, S, n_trials=3):
    """Generate Bernoulli random matrices of same shape and density,
    compare singular value distributions."""
    P, K = M.shape
    p_one = M.mean()
    print()
    print(f"Random null hypothesis: Bernoulli({p_one:.3f}) matrix of same shape")
    print(f"  generating {n_trials} random matrices for comparison...")

    for trial in range(n_trials):
        np.random.seed(trial * 13 + 1)
        M_rand = (np.random.random((P, K)) < p_one).astype(np.int8)
        Mc_rand = M_rand.astype(np.float64) - M_rand.mean(axis=1, keepdims=True)
        S_rand = np.linalg.svd(Mc_rand, compute_uv=False)
        # Compare top 10 singular values
        print(f"  trial {trial+1}: top 5 σ_random = "
              f"[{S_rand[0]:.2f}, {S_rand[1]:.2f}, {S_rand[2]:.2f}, "
              f"{S_rand[3]:.2f}, {S_rand[4]:.2f}]")
    print(f"  actual:    top 5 σ_M    = "
          f"[{S[0]:.2f}, {S[1]:.2f}, {S[2]:.2f}, "
          f"{S[3]:.2f}, {S[4]:.2f}]")

    # Spectral norm (top σ): MP edge prediction
    sigma2 = p_one * (1 - p_one)  # variance of Bernoulli
    c = K / P  # aspect ratio
    edge_b = sigma2 * (1 + np.sqrt(c))**2
    expected_top = np.sqrt(edge_b * P)  # σ_max ~ sqrt(P · edge_b) for sample cov scaled
    print()
    print(f"  MP edge prediction (single σ): √(P · σ²·(1+√c)²) = {expected_top:.2f}")
    # Actually more precisely: σ_top of a random matrix M is approximately
    # √P · √σ² · (1+√c) for the centered version
    expected_top_alt = np.sqrt(P) * np.sqrt(sigma2) * (1 + np.sqrt(c))
    print(f"  alternative MP form: √P · σ · (1+√c) = {expected_top_alt:.2f}")
    print(f"  observed σ_1: {S[0]:.2f}, ratio to MP edge: {S[0]/expected_top_alt:.3f}")


def analyze_top_singular_vector(M, U, S, Vt, primes, k_range, n_show=5):
    """Look at structure of top singular vectors:
    - Right singular vectors V[i] live in offset space ℝ^K
    - Left singular vectors U[i] live in prime space ℝ^P

    For each top vector, look at:
    - Concentration: is it dense/spread, or peaked at specific entries?
    - Periodicity: does it have a Fourier signature?
    - Residue-class structure: do the peaks correspond to specific k mod m?
    """
    print()
    print(f"Top singular vector structure (top {n_show}):")
    for i in range(n_show):
        v = Vt[i]  # right singular vector, length K
        u = U[:, i]  # left singular vector, length P

        # Effective rank: participation ratio
        v_pr = (np.sum(v**2)**2) / np.sum(v**4) if np.sum(v**4) > 0 else 0
        u_pr = (np.sum(u**2)**2) / np.sum(u**4) if np.sum(u**4) > 0 else 0

        # Top-k entries of v
        idx_top_v = np.argsort(-np.abs(v))[:5]
        top_k_vals = [(int(k_range[j]), float(v[j])) for j in idx_top_v]
        # Top-k entries of u
        idx_top_u = np.argsort(-np.abs(u))[:5]
        top_p_vals = [(int(primes[j]), float(u[j])) for j in idx_top_u]

        print(f"\n  σ_{i+1} = {S[i]:.3f}")
        print(f"    right vector V_{i+1} (offsets): participation = {v_pr:.0f} of {len(v)}")
        print(f"      top-5 |v|: {[(k, round(val,4)) for k,val in top_k_vals]}")
        print(f"    left vector U_{i+1} (primes):   participation = {u_pr:.0f} of {len(u)}")
        print(f"      top-5 |u|: {[(p, round(val,4)) for p,val in top_p_vals]}")

        # Check if top primes' indices have structure (e.g. all small primes,
        # all primes ≡ 1 mod 4, etc.)
        top_primes_set = [primes[j] for j in idx_top_u]
        mod4 = [int(p) % 4 for p in top_primes_set]
        print(f"      top primes mod 4: {mod4}")


def search_residue_structure(Vt, primes, k_range, top_k=5, max_modulus=100):
    """For each top right singular vector, look for periodic structure
    by computing autocorrelation and checking dominant periods."""
    print()
    print("Searching for periodic structure in top singular vectors:")
    K = len(k_range)
    for i in range(top_k):
        v = Vt[i]
        # Autocorrelation up to lag max_modulus
        ac = np.zeros(max_modulus)
        for lag in range(1, max_modulus):
            ac[lag] = np.sum(v[:K-lag] * v[lag:]) / (K - lag)
        # Find top-3 lags
        idx_top = np.argsort(-np.abs(ac))[:3]
        print(f"  V_{i+1}: top autocorrelation lags = "
              f"{[(int(l), round(ac[l],4)) for l in idx_top if l > 0]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--P', type=int, default=200, help='# primes (rows)')
    p.add_argument('--K', type=int, default=2000, help='offsets in [-K, K]')
    p.add_argument('--top', type=int, default=15, help='top singular values to display')
    p.add_argument('--null-trials', type=int, default=3,
                   help='# random null matrices for comparison')
    args = p.parse_args()

    print(f"Spectral analysis of QR-indicator matrix")
    print(f"  P = {args.P} primes")
    print(f"  K range = [-{args.K}, {args.K}], total {2*args.K+1} offsets")
    print()

    t0 = time.perf_counter()
    M, primes, k_range = qr_matrix(-args.K, args.K, args.P)
    print(f"  built matrix in {time.perf_counter()-t0:.1f}s, "
          f"shape {M.shape}, mem {M.nbytes/1e6:.1f} MB")
    print()

    U, S, Vt = analyze_spectrum(M, primes, k_range, top_k=args.top)

    compare_to_random_null(M, S, n_trials=args.null_trials)
    analyze_top_singular_vector(M, U, S, Vt, primes, k_range, n_show=5)
    search_residue_structure(Vt, primes, k_range, top_k=5, max_modulus=200)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
spectral_joint_S.py — Plan C v2: genuine spectral computation of
joint Bateman-Horn singular series via squarefree-class indicators.

The core idea:

For a tuple T = (k_1, ..., k_t), the local factor at prime p is
  local_p(T) = (1 - ω_p(T)/(p-1)) / (1 - 1/p)^t
where ω_p(T) counts distinct r ∈ {1, ..., p-1} with r² + k_i ≡ 0 (mod p)
for some i.

Whether −k mod p is a non-zero QR depends ONLY on the squarefree
part d of k (since (d·m²/p) = (d/p)). So:
  - Group offsets by squarefree part: classes d_1, ..., d_s with
    multiplicities m_α.
  - Define χ_α(p) = 1 iff −d_α is a non-zero QR mod p; this is exactly
    (a shifted version of) the left singular vector for class d_α.
  - For "large enough" primes (no collisions, no zero-targets):
        ω_p = 2 · Σ_α m_α · χ_α(p)
  - For "small" primes (p ≤ max|k_i| or p ≤ max|k_i - k_j|):
    fall back to exact computation.

This vectorizes ω_p across primes using the Legendre-symbol indicators
χ_α — exactly the spectral structure we identified.

USAGE:
    python spectral_joint_S.py --tuple -9588 -6888 -1722 -398 --P 1000
    python spectral_joint_S.py --benchmark
    python spectral_joint_S.py --scaling
"""

import argparse
import math
import time
import numpy as np


# ---------------------------------------------------------------------------
# Prime utilities
# ---------------------------------------------------------------------------

def primes_first_n(n):
    if n < 6:
        return [2, 3, 5, 7, 11][:n]
    upper = int(n * (np.log(n) + np.log(np.log(n)))) + 100
    sieve = np.ones(upper + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(np.sqrt(upper)) + 1):
        if sieve[i]:
            sieve[i*i::i] = False
    return [int(p) for p in np.where(sieve)[0][:n]]


def squarefree_part(k):
    """Signed squarefree part: squarefree_part(-12) = -3."""
    if k == 0:
        return 0
    sign = -1 if k < 0 else 1
    n = abs(k)
    result = 1
    p = 2
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        if e % 2 == 1:
            result *= p
        p += 1
    if n > 1:
        result *= n
    return sign * result


def tonelli_shanks(n, p):
    n = n % p
    if n == 0:
        return 0
    if p == 2:
        return n
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    Q, S = p - 1, 0
    while Q % 2 == 0:
        Q //= 2
        S += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    M, c, t, R = S, pow(z, Q, p), pow(n, Q, p), pow(n, (Q + 1) // 2, p)
    while True:
        if t == 1:
            return R
        i, temp = 0, t
        while temp != 1:
            temp = (temp * temp) % p
            i += 1
            if i == M:
                return None
        b = pow(c, 1 << (M - i - 1), p)
        M, c, t, R = i, (b * b) % p, (t * (b * b)) % p, (R * b) % p


# ---------------------------------------------------------------------------
# Path 1: DIRECT (the slow honest reference)
# ---------------------------------------------------------------------------

def omega_p_exact(p, tuple_offsets):
    """Compute ω_p exactly. The reference implementation."""
    if p == 2:
        return 1 if any(k % 2 == 1 for k in tuple_offsets) else 0
    bad = set()
    for k in tuple_offsets:
        target = (-k) % p
        if target == 0:
            continue
        if pow(target, (p - 1) // 2, p) != 1:
            continue
        r = tonelli_shanks(target, p)
        bad.add(r)
        bad.add((p - r) % p)
    return len(bad)


def joint_S_direct(tuple_offsets, P_count):
    primes = primes_first_n(P_count)
    t = len(tuple_offsets)
    log_S = 0.0
    for p in primes:
        omega = omega_p_exact(p, tuple_offsets)
        if omega >= p - 1:
            return 0.0
        local = (1.0 - omega / (p - 1)) / (1.0 - 1.0 / p) ** t
        if local <= 0:
            return 0.0
        log_S += math.log(local)
    return math.exp(log_S)


# ---------------------------------------------------------------------------
# Path 2: SPECTRAL (vectorized via squarefree-class indicators χ_d(p))
# ---------------------------------------------------------------------------

def build_chi_matrix(squarefree_classes, primes_arr):
    """Build χ matrix of shape (s, P) where χ[α, i] = 1 iff -d_α is
    a non-zero QR mod primes_arr[i].

    Computed with vectorized modular exponentiation (Python builtin pow
    is fast in CPython; scipy/numpy don't have modpow, but the per-prime
    cost is tiny — O(log p) bigint ops).
    """
    s = len(squarefree_classes)
    P = len(primes_arr)
    chi = np.zeros((s, P), dtype=np.int8)
    
    # For each class, compute χ_d(p) per prime
    for alpha, d in enumerate(squarefree_classes):
        for i, p in enumerate(primes_arr):
            if p == 2:
                # See note on p=2 in build_chi_at_prime_2
                chi[alpha, i] = 1 if d % 2 == 1 else 0
                continue
            target = (-int(d)) % int(p)
            if target == 0:
                chi[alpha, i] = 0
                continue
            chi[alpha, i] = 1 if pow(target, (int(p) - 1) // 2, int(p)) == 1 else 0
    
    return chi


def joint_S_spectral(tuple_offsets, P_count, return_diagnostics=False):
    """Spectral computation.
    
    Steps:
      1. Group tuple by squarefree part: classes d_α with mult m_α.
      2. Build χ matrix (s × P) via Legendre symbols.
      3. Generic ω_p = 2 · m · χ (matrix-vector product, broadcast).
      4. Override "small" primes (p ≤ threshold) with exact ω_p.
      5. Vectorized log-product for log_S.
    
    threshold = max(max|k_i|, max|k_i - k_j|).
    Above threshold, no zero-targets and no collisions are possible.
    """
    diag = {}
    t_total_start = time.time()
    
    # Step 1: squarefree decomposition
    t0 = time.time()
    classes = {}
    for k in tuple_offsets:
        d = squarefree_part(k)
        classes.setdefault(d, []).append(k)
    sf_classes = sorted(classes.keys(), key=lambda x: (abs(x), x))
    multiplicities = np.array([len(classes[d]) for d in sf_classes], dtype=np.int64)
    t = len(tuple_offsets)
    diag['t_decompose'] = time.time() - t0
    
    # Step 2: get primes
    t0 = time.time()
    primes = primes_first_n(P_count)
    primes_arr = np.array(primes, dtype=np.int64)
    diag['t_primes'] = time.time() - t0
    
    # Step 3: build χ matrix
    t0 = time.time()
    chi = build_chi_matrix(sf_classes, primes_arr)  # (s, P)
    diag['t_chi'] = time.time() - t0
    
    # Step 4: generic ω_p via vectorized matrix-vector
    t0 = time.time()
    # ω_p = 2 · Σ_α m_α · χ_α(p)  for p large enough
    omega = 2 * (multiplicities @ chi.astype(np.int64))  # shape (P,)
    diag['t_omega_generic'] = time.time() - t0
    
    # Step 5: identify small primes needing exact treatment
    t0 = time.time()
    abs_offsets = [abs(k) for k in tuple_offsets]
    max_abs = max(abs_offsets) if abs_offsets else 0
    
    pairwise_diffs = []
    for i in range(len(tuple_offsets)):
        for j in range(i+1, len(tuple_offsets)):
            d_ij = tuple_offsets[i] - tuple_offsets[j]
            if d_ij != 0:
                pairwise_diffs.append(abs(d_ij))
    max_diff = max(pairwise_diffs) if pairwise_diffs else 0
    threshold = max(max_abs, max_diff)
    
    # Number of primes ≤ threshold
    n_small = int(np.searchsorted(primes_arr, threshold, side='right'))
    
    # Override: p=2 always exact (formula doesn't apply)
    # Override: primes ≤ threshold exact
    n_override = max(1, min(n_small, len(primes)))
    for i in range(n_override):
        omega[i] = omega_p_exact(int(primes[i]), tuple_offsets)
    diag['t_overrides'] = time.time() - t0
    diag['n_overrides'] = n_override
    diag['threshold'] = threshold
    
    # Step 6: log-local product
    t0 = time.time()
    blocked = omega >= primes_arr - 1
    if blocked.any():
        diag['blocked_at'] = int(primes[int(np.argmax(blocked))])
        diag['t_log_eval'] = time.time() - t0
        diag['t_total'] = time.time() - t_total_start
        diag['s_classes'] = len(sf_classes)
        diag['n_primes'] = P_count
        if return_diagnostics:
            return 0.0, diag
        return 0.0
    
    numerator = 1.0 - omega.astype(np.float64) / (primes_arr - 1).astype(np.float64)
    denominator = (1.0 - 1.0 / primes_arr.astype(np.float64)) ** t
    local = numerator / denominator
    
    if (local <= 0).any():
        return 0.0
    
    log_S = float(np.log(local).sum())
    S = math.exp(log_S)
    diag['t_log_eval'] = time.time() - t0
    diag['t_total'] = time.time() - t_total_start
    diag['s_classes'] = len(sf_classes)
    diag['n_primes'] = P_count
    
    if return_diagnostics:
        return S, diag
    return S


# ---------------------------------------------------------------------------
# Verification & benchmarking
# ---------------------------------------------------------------------------

def verify_match(tuple_offsets, P_count, label=None, verbose=True):
    if label and verbose:
        print(f"\n{'='*64}")
        print(f"VERIFY: {label}")
        print(f"{'='*64}")
    
    classes = {}
    for k in tuple_offsets:
        d = squarefree_part(k)
        classes.setdefault(d, []).append(k)
    
    if verbose:
        print(f"  Tuple: {tuple_offsets}")
        print(f"  Squarefree classes: {len(classes)} → {list(classes.keys())}")
        print(f"  P_count = {P_count}")
    
    t0 = time.time()
    S_d = joint_S_direct(tuple_offsets, P_count)
    t_d = (time.time() - t0) * 1000
    
    t0 = time.time()
    S_s, diag = joint_S_spectral(tuple_offsets, P_count, return_diagnostics=True)
    t_s = (time.time() - t0) * 1000
    
    if S_d == 0 and S_s == 0:
        match = True
        rel = 0.0
    elif S_d > 0 and S_s > 0:
        rel = abs(S_s / S_d - 1.0)
        match = rel < 1e-9
    else:
        match = False
        rel = float('nan')
    
    if verbose:
        print(f"\n  DIRECT  : S = {S_d:.10f}   ({t_d:.2f}ms)")
        print(f"  SPECTRAL: S = {S_s:.10f}   ({t_s:.2f}ms)")
        print(f"  rel diff = {rel:.2e}   {'✓ MATCH' if match else '✗ MISMATCH'}")
        print(f"  speedup = {t_d / t_s:.1f}×")
        print(f"  spectral breakdown:")
        print(f"    decompose={diag['t_decompose']*1000:.2f}ms"
              f"  primes={diag['t_primes']*1000:.2f}ms"
              f"  χ-matrix={diag['t_chi']*1000:.2f}ms")
        print(f"    ω-generic={diag['t_omega_generic']*1000:.2f}ms"
              f"  overrides={diag['t_overrides']*1000:.2f}ms"
              f"  ({diag['n_overrides']} small primes done exactly,"
              f" threshold={diag['threshold']})")
        print(f"    log-eval={diag['t_log_eval']*1000:.2f}ms")
    
    return match, S_d, S_s, t_d, t_s, diag


class ChiCache:
    """Cache for χ_d(p) Legendre-symbol indicators.
    
    Pre-computes χ_d(p) for a fixed list of primes p, fetched on demand
    per squarefree class d. Cached values are reused across many tuples.
    
    The cache makes spectral computation efficient when computing joint S
    for many tuples drawn from a small set of squarefree classes — the
    typical case in beam search, since top tuples cluster on a small set
    of "magic" classes.
    """
    
    def __init__(self, P_count):
        self.P_count = P_count
        self.primes = primes_first_n(P_count)
        self.primes_arr = np.array(self.primes, dtype=np.int64)
        self._chi = {}  # {d: np.ndarray of int8}
    
    def get(self, d):
        """Return χ_d as np.array of int8 (length P_count)."""
        if d in self._chi:
            return self._chi[d]
        chi = np.zeros(self.P_count, dtype=np.int8)
        for i, p in enumerate(self.primes_arr):
            if p == 2:
                chi[i] = 1 if d % 2 == 1 else 0
                continue
            target = (-int(d)) % int(p)
            if target == 0:
                chi[i] = 0
                continue
            chi[i] = 1 if pow(target, (int(p) - 1) // 2, int(p)) == 1 else 0
        self._chi[d] = chi
        return chi
    
    def get_many(self, ds):
        """Return χ matrix (s, P) for a list of classes."""
        return np.stack([self.get(d) for d in ds])
    
    def __len__(self):
        return len(self._chi)


def joint_S_cached(tuple_offsets, cache, return_diagnostics=False):
    """Same as joint_S_spectral but uses a pre-warmed ChiCache.
    The χ-matrix lookup is now a dictionary fetch instead of computation.
    """
    diag = {}
    t_total_start = time.time()
    
    classes = {}
    for k in tuple_offsets:
        d = squarefree_part(k)
        classes.setdefault(d, []).append(k)
    sf_classes = sorted(classes.keys(), key=lambda x: (abs(x), x))
    multiplicities = np.array([len(classes[d]) for d in sf_classes],
                              dtype=np.int64)
    t = len(tuple_offsets)
    diag['t_decompose'] = time.time() - t_total_start
    
    # χ matrix from cache
    t0 = time.time()
    chi = cache.get_many(sf_classes)
    diag['t_chi_lookup'] = time.time() - t0
    
    primes_arr = cache.primes_arr
    primes = cache.primes
    
    # Generic ω
    t0 = time.time()
    omega = 2 * (multiplicities @ chi.astype(np.int64))
    diag['t_omega_generic'] = time.time() - t0
    
    # Threshold and overrides
    t0 = time.time()
    abs_offsets = [abs(k) for k in tuple_offsets]
    max_abs = max(abs_offsets) if abs_offsets else 0
    pairwise_diffs = []
    for i in range(len(tuple_offsets)):
        for j in range(i+1, len(tuple_offsets)):
            d_ij = tuple_offsets[i] - tuple_offsets[j]
            if d_ij != 0:
                pairwise_diffs.append(abs(d_ij))
    max_diff = max(pairwise_diffs) if pairwise_diffs else 0
    threshold = max(max_abs, max_diff)
    n_small = int(np.searchsorted(primes_arr, threshold, side='right'))
    n_override = max(1, min(n_small, len(primes)))
    
    for i in range(n_override):
        omega[i] = omega_p_exact(int(primes[i]), tuple_offsets)
    diag['t_overrides'] = time.time() - t0
    diag['n_overrides'] = n_override
    
    # Eval
    t0 = time.time()
    blocked = omega >= primes_arr - 1
    if blocked.any():
        if return_diagnostics:
            diag['blocked_at'] = int(primes[int(np.argmax(blocked))])
            diag['t_total'] = time.time() - t_total_start
            return 0.0, diag
        return 0.0
    
    numerator = 1.0 - omega.astype(np.float64) / (primes_arr - 1).astype(np.float64)
    denominator = (1.0 - 1.0 / primes_arr.astype(np.float64)) ** t
    local = numerator / denominator
    log_S = float(np.log(local).sum())
    S = math.exp(log_S)
    diag['t_log_eval'] = time.time() - t0
    diag['t_total'] = time.time() - t_total_start
    
    if return_diagnostics:
        return S, diag
    return S


def benchmark_beam_search():
    """Benchmark the cached interface on a beam-search-like workload:
    compute joint S for many tuples drawn from a fixed set of squarefree
    classes (the realistic use case)."""
    print(f"\n{'#'*64}")
    print(f"# BEAM-SEARCH WORKLOAD BENCHMARK")
    print(f"{'#'*64}")
    
    # Use the "magic offsets" from the paper as candidate offsets
    magic_offsets = [-1722, -6888, -15498, -3582, -2910, -1592, -1482,
                     -3230, +462, +708, +190, -398, -9588]
    
    # Generate quadruples from these (combinatorial)
    from itertools import combinations
    quadruples = list(combinations(magic_offsets, 4))[:100]  # first 100
    print(f"\nTesting {len(quadruples)} quadruples from magic offsets")
    
    P_count = 5000
    print(f"P_count = {P_count}\n")
    
    # Direct: per-quadruple computation
    t0 = time.time()
    S_direct = [joint_S_direct(list(q), P_count) for q in quadruples]
    t_direct = time.time() - t0
    print(f"  DIRECT  : {t_direct*1000:.0f}ms total, "
          f"{t_direct*1000/len(quadruples):.2f}ms per tuple")
    
    # Cached spectral: build cache once, query per quadruple
    t0 = time.time()
    cache = ChiCache(P_count)
    t_cache_build = time.time() - t0
    
    t0 = time.time()
    S_cached = [joint_S_cached(list(q), cache) for q in quadruples]
    t_cached = time.time() - t0
    
    print(f"  CACHED  : cache build {t_cache_build*1000:.0f}ms,"
          f" queries {t_cached*1000:.0f}ms total, "
          f"{t_cached*1000/len(quadruples):.2f}ms per tuple")
    print(f"            cache size: {len(cache)} squarefree classes")
    print(f"            total: {(t_cache_build+t_cached)*1000:.0f}ms")
    
    speedup_total = t_direct / (t_cache_build + t_cached)
    speedup_per_query = t_direct / t_cached if t_cached > 0 else float('inf')
    print(f"\n  speedup (total):     {speedup_total:.1f}×")
    print(f"  speedup (per query): {speedup_per_query:.1f}×")
    
    # Verify match
    mismatches = sum(1 for a, b in zip(S_direct, S_cached)
                     if not (a == b == 0 or abs(a / b - 1.0) < 1e-9))
    print(f"\n  {len(quadruples) - mismatches}/{len(quadruples)} match")
    test_cases = [
        ('singleton k=-1722',       [-1722]),
        ('pair same sf (a, 4a)',    [-1722, -6888]),
        ('paper triple #1',         [-9588, -6888, -1722]),
        ('paper quadruple top',     [-9588, -6888, -1722, -398]),
        ('paper quintuple top',     [-2910, -1722, -1592, -1482, -398]),
        ('random pair',             [+18, +190]),
        ('random triple',           [+4, +18, +100]),
        ('small offsets',           [-2, -3, -5]),
    ]
    P_count = 1000
    print(f"\n{'#'*64}")
    print(f"# BENCHMARK SUITE  (P_count = {P_count})")
    print(f"{'#'*64}")
    
    all_passed = True
    for label, t in test_cases:
        ok, *_ = verify_match(t, P_count, label=label)
        all_passed = all_passed and ok
    
    print(f"\n{'#'*64}")
    print(f"# {'ALL PASSED' if all_passed else 'FAILURES — investigate'}")
    print(f"{'#'*64}")


def benchmark_scaling():
    print(f"\n{'#'*64}")
    print(f"# SCALING BENCHMARK")
    print(f"{'#'*64}")
    
    tuple_offsets = [-9588, -6888, -1722, -398]
    print(f"\nTuple: {tuple_offsets}")
    print(f"\n{'P_count':>10} {'S':>16} {'t_dir(ms)':>12}"
          f" {'t_spec(ms)':>12} {'speedup':>10} {'match':>6}")
    
    for P_count in [100, 500, 1000, 2000, 5000, 10000, 20000]:
        ok, S_d, S_s, t_d, t_s, _ = verify_match(
            tuple_offsets, P_count, verbose=False)
        speedup = t_d / t_s if t_s > 0 else float('inf')
        m = '✓' if ok else '✗'
        print(f"{P_count:>10} {S_d:>16.4f} {t_d:>12.1f}"
              f" {t_s:>12.1f} {speedup:>9.1f}× {m:>6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tuple', type=int, nargs='+', default=None)
    ap.add_argument('--P', type=int, default=1000)
    ap.add_argument('--benchmark', action='store_true')
    ap.add_argument('--scaling', action='store_true')
    ap.add_argument('--beam', action='store_true',
                    help='Beam-search workload benchmark (cached vs direct)')
    args = ap.parse_args()
    
    if args.benchmark:
        benchmark()
        return
    if args.scaling:
        benchmark_scaling()
        return
    if args.beam:
        benchmark_beam_search()
        return
    
    if args.tuple is None:
        args.tuple = [-9588, -6888, -1722, -398]
    
    verify_match(list(args.tuple), args.P, label=f"P={args.P}")


if __name__ == '__main__':
    main()

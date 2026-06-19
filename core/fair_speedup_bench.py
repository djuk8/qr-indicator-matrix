"""
fair_speedup_bench.py
=====================
Honest re-measurement of the Section 3.6 speedup against a FAIR direct baseline.

Three methods, all computing the identical prime-input singular series:
  B0  joint_S_direct          -- current reference: Euler check + Tonelli-Shanks
                                  for every QR (offset,prime) pair. Finds roots it
                                  never needs above p_thr.
  B1  joint_S_fair (here)     -- competent direct method: generic omega = 2*#{QR
                                  offsets} via the Legendre bit only (no roots),
                                  with exact Tonelli override ONLY for p <= p_thr.
  B2  joint_S_cached          -- the paper's method: chi_d cached per class, reused
                                  across the batch; generic omega via NumPy.

The reported 139x is B0/B2. The honest contribution of Prop 2.1 is B1/B2 (caching
over a fair baseline). B0/B1 is the Tonelli artifact -- work the singular series
does not require -- and should NOT be credited to the method.

Run on the real core module:
    cd /usr/local/bin/primes/ribbons-toolkit/core
    python3 fair_speedup_bench.py
B0 at P=1e6, batch 500 is ~75 min (as in the paper, extrapolated); by default B0
is extrapolated from a short run and only B1/B2 are measured at full scale. Pass
--full-b0 to time B0 directly at every cell.
"""
import time, math, argparse
from itertools import combinations
import numpy as np
from spectral_joint_S import (primes_first_n, omega_p_exact, ChiCache,
                              joint_S_cached, joint_S_direct)

MAGIC = [-1722, -6888, -15498, -3582, -2910, -1592, -1482,
         -3230, 462, 708, 190, -398, -9588]
QUADS = [list(q) for q in combinations(MAGIC, 4)]

import random
def _wide_pool(n_off=300, lo=-30000, hi=30000):
    """Generic admissible offsets: even, nonzero, not -m^2, and k != 2 (mod 3)
    (the p=3 obstruction that zeroes the singular series), spread across a wide
    range so squarefree classes are mostly distinct."""
    sq = set(m*m for m in range(0, int(hi**0.5) + 2))
    evens = [k for k in range(lo, hi + 1, 2)
             if k != 0 and (-k) not in sq and (k % 3) != 2]
    step = max(1, len(evens) // n_off)
    return evens[::step][:n_off]

def wide_quads(nq, seed=0):
    """Quadruples from the wide pool, REJECTING any with S=0 so every tuple
    computes through all P primes (fair timing). Spans many distinct classes."""
    pool = _wide_pool(); rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < nq and tries < nq * 200:
        tries += 1
        q = rng.sample(pool, 4)
        if joint_S_fair(q, 200) > 0.0:   # cheap admissibility check
            out.append(q)
    return out

def _thr(offs):
    ma = max(abs(k) for k in offs)
    df = [abs(offs[i]-offs[j]) for i in range(len(offs)) for j in range(i+1, len(offs)) if offs[i] != offs[j]]
    return max(ma, max(df) if df else 0)

def _omega_generic_legendre(p, offs):
    if p == 2:
        return 1 if any(k % 2 == 1 for k in offs) else 0
    c = 0
    for k in offs:
        target = (-k) % p
        if target and pow(target, (p - 1) // 2, p) == 1:
            c += 1
    return 2 * c

def joint_S_fair(offs, P_count):
    primes = primes_first_n(P_count); t = len(offs); thr = _thr(offs)
    logS = 0.0
    for p in primes:
        om = omega_p_exact(p, offs) if p <= thr else _omega_generic_legendre(p, offs)
        if om >= p - 1:
            return 0.0
        local = (1.0 - om / (p - 1)) / (1.0 - 1.0 / p) ** t
        if local <= 0:
            return 0.0
        logS += math.log(local)
    return math.exp(logS)

def time_list(fn, qs):
    t0 = time.time()
    for q in qs:
        fn(q)
    return time.time() - t0

def check(qs, P_count):
    cache = ChiCache(P_count)
    for q in qs[:5]:
        a = joint_S_direct(q, P_count); b = joint_S_fair(q, P_count); c = joint_S_cached(q, cache)
        ok = (a == b == c == 0) or (abs(a/b - 1) < 1e-9 and abs(a/c - 1) < 1e-9)
        assert ok, (q, a, b, c)

def cell(P_count, nq, full_b0, b0_probe=8, qs=None, label="magic"):
    if qs is None:
        qs = QUADS[:nq]
    check(qs, P_count)
    # B1
    tB1 = time_list(lambda q: joint_S_fair(q, P_count), qs)
    # B2 = cache build + queries
    t0 = time.time(); cache = ChiCache(P_count); _ = [joint_S_cached(q, cache) for q in qs]; tB2 = time.time() - t0
    # B0 (measure or extrapolate from b0_probe tuples)
    if full_b0:
        tB0 = time_list(lambda q: joint_S_direct(q, P_count), qs)
        b0tag = ""
    else:
        tp = time_list(lambda q: joint_S_direct(q, P_count), qs[:b0_probe])
        tB0 = tp * nq / b0_probe
        b0tag = " (extrap)"
    print(f"[{label:>5}] P={P_count:>8} batch={nq:>4} | B0={tB0:8.2f}s{b0tag}  B1={tB1:8.2f}s  B2={tB2:7.3f}s "
          f"| B0/B2={tB0/tB2:7.1f}x  B1/B2={tB1/tB2:7.1f}x  B0/B1={tB0/tB1:5.2f}x  "
          f"[cls={len(cache)}]", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full-b0', action='store_true', help="time B0 directly (slow at large P)")
    ap.add_argument('--wide', action='store_true', help="also run a generic many-class batch")
    a = ap.parse_args()
    print("# Fair-baseline speedup decomposition. B0=Tonelli ref, B1=Legendre-only fair, B2=cached.")
    print("# B1/B2 is the honest class-caching contribution; B0/B1 is the Tonelli artifact.\n")
    print("## Tonelli-artifact factor B0/B1 across P (small batch; watch it climb toward ~2x):")
    for P in [10000, 20000, 50000]:
        cell(P, 30, a.full_b0)
    print("\n## Paper Section 3.6 cells, fair baseline (B1/B2 is the number to report):")
    for P, nq in [(100000, 500), (200000, 500), (1000000, 500)]:
        cell(P, nq, a.full_b0)
    if a.wide:
        print("\n## GENERIC batch (wide offset pool -> many classes -> representative B1/B2):")
        for P, nq in [(100000, 500), (200000, 500)]:
            qs = wide_quads(nq)
            cell(P, nq, a.full_b0, qs=qs, label="wide")

if __name__ == '__main__':
    main()

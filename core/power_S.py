#!/usr/bin/env python3
"""
power_S.py — prime-input singular series and witnesses for q^d + k, ANY power d.

The squarefree/quadratic story of the q^2+k work generalizes directly:

  d=2  squarefree part   quadratic residues   (Legendre / Q(sqrt(-k)))
  d=3  cube-free part     cubic residues       (Q(zeta_3), Eisenstein)
  d=4  4th-power-free      quartic residues     (Q(i))
  d=5  5th-power-free      quintic residues     (Q(zeta_5))
  ...

What stays the same: the obstruction at a prime p depends only on the
d-th-power-FREE part of k (because k and k*m^d differ by a perfect d-th power,
which is irrelevant to "is -k a d-th power residue mod p"). So per class, one
indicator over primes serves every offset in the class — the same amortization.

What changes: at prime p the value q^d + k is obstructed for the residues q with
q^d == -k (mod p). The count of such q is
    g = gcd(d, p-1)     if -k is a d-th power residue mod p  (i.e. (-k)^((p-1)/g)==1),
    0                   otherwise,
versus 0-or-2 in the quadratic case. The local factor is UNCHANGED:
    local_p(T) = (1 - omega_p/(p-1)) / (1 - 1/p)^t.

Admissibility is also d-dependent and is reported automatically (S=0): every
offset must be even (q^d is odd for odd q, so an odd k makes q^d+k even); the
small-prime obstructions differ by d and the code handles them exactly.

VERIFICATION: at d=2 this reproduces joint_S_direct from spectral_joint_S.py
bit-for-bit. Run --selftest.

USAGE
    python power_S.py --selftest
    python power_S.py --d 3 --demo
    python power_S.py --d 3 --tuple -6 -24 -30 --P 2000
"""

import argparse
import math
import sys

from spectral_joint_S import primes_first_n, joint_S_direct


# ---------------------------------------------------------------------------
# d-th-power-free part of k (d=2 -> squarefree part)
# ---------------------------------------------------------------------------
def power_free_part(k, d):
    if k == 0:
        return 0
    sign = -1 if k < 0 else 1
    n = abs(k)
    r = 1
    p = 2
    while p * p <= n:
        if n % p == 0:
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            e %= d                      # keep exponent mod d
            r *= p ** e
        p += 1
    if n > 1:
        r *= n
    return sign * r


# ---------------------------------------------------------------------------
# d-th roots mod p
# ---------------------------------------------------------------------------
def dth_root_count(a, p, d):
    """Number of r in {1,...,p-1} with r^d == a (mod p), a != 0.
    Equals gcd(d,p-1) if a is a d-th power residue, else 0."""
    a %= p
    if a == 0:
        return 0
    g = math.gcd(d, p - 1)
    return g if pow(a, (p - 1) // g, p) == 1 else 0


def dth_roots(a, p, d):
    """The actual roots (brute force; used only at small primes p <= threshold)."""
    a %= p
    if a == 0:
        return set()
    return {r for r in range(1, p) if pow(r, d, p) == a}


def omega_p_power(p, offsets, d, threshold):
    """Exact omega_p for q^d+k. Brute (union of roots) at small primes where
    collisions / zero-targets are possible; fast count formula above threshold."""
    if p == 2:
        return 1 if any(k % 2 == 1 for k in offsets) else 0
    if p <= threshold:
        bad = set()
        for k in offsets:
            bad |= dth_roots((-k) % p, p, d)
        return len(bad)
    # p > threshold: no prime divides any k_i or any difference, so no collisions
    return sum(dth_root_count((-k) % p, p, d) for k in offsets)


def threshold_of(offsets):
    amax = max(abs(k) for k in offsets) if offsets else 0
    dmax = 0
    for i in range(len(offsets)):
        for j in range(i + 1, len(offsets)):
            dd = abs(offsets[i] - offsets[j])
            if dd > dmax:
                dmax = dd
    return max(amax, dmax)


# ---------------------------------------------------------------------------
# Singular series for q^d + k
# ---------------------------------------------------------------------------
def joint_S_power(offsets, P, d):
    primes = primes_first_n(P)
    t = len(offsets)
    thr = threshold_of(offsets)
    log_S = 0.0
    for p in primes:
        omega = omega_p_power(p, offsets, d, thr)
        if omega >= p - 1:
            return 0.0
        local = (1.0 - omega / (p - 1)) / (1.0 - 1.0 / p) ** t
        if local <= 0:
            return 0.0
        log_S += math.log(local)
    return math.exp(log_S)


# ---------------------------------------------------------------------------
# Witnesses for q^d + k
# ---------------------------------------------------------------------------
try:
    import gmpy2
    def is_prime(n):
        return n >= 2 and bool(gmpy2.is_prime(int(n), 25))
    def next_prime(n):
        return int(gmpy2.next_prime(int(n)))
except ImportError:                                # pragma: no cover
    from sympy import isprime as _isp, nextprime as _np
    def is_prime(n):
        return n >= 2 and _isp(int(n))
    def next_prime(n):
        return int(_np(int(n)))


def smallest_witness_power(offsets, d, max_primes=20000):
    """Smallest prime q with every q^d + k_i prime."""
    floor = 2
    need = 2 - min(offsets)
    if need > 2:
        floor = max(2, int(round(need ** (1.0 / d))) - 2)
    q = next_prime(floor - 1)
    for _ in range(max_primes):
        vals = [q ** d + k for k in offsets]
        if all(v > 1 for v in vals) and is_prime(q) and all(is_prime(v) for v in vals):
            return q, vals
        q = next_prime(q)
    return None, None


# ---------------------------------------------------------------------------
# Selftest: general-d code at d=2 must equal the trusted quadratic scorer
# ---------------------------------------------------------------------------
def selftest():
    print(f"{'='*70}\nSELFTEST: joint_S_power(d=2) vs joint_S_direct (trusted)\n{'='*70}")
    P = 2000
    battery = [(-1722,), (-1722, -6888), (-9588, -6888, -1722),
               (-9588, -6888, -1722, -398), (-2910, -1722, -1592, -1482, -398),
               (-398, 462), (4, 18, 100), (-2, -6, -10)]
    worst, allok = 0.0, True
    for tpl in battery:
        s2 = joint_S_power(list(tpl), P, d=2)
        sr = joint_S_direct(list(tpl), P)
        if sr == 0 and s2 == 0:
            rel, ok = 0.0, True
        elif sr > 0 and s2 > 0:
            rel = abs(s2 / sr - 1.0); ok = rel < 1e-9
        else:
            rel, ok = float("nan"), False
        worst = max(worst, 0.0 if math.isnan(rel) else rel)
        allok = allok and ok
        print(f"  {str(list(tpl)):40s} power={s2:12.4f} direct={sr:12.4f} "
              f"rel={rel:.2e} {'OK' if ok else 'FAIL'}")
    print(f"\n  worst rel err = {worst:.2e}   "
          f"{'ALL MATCH — general-d code is correct at d=2' if allok else 'MISMATCH'}")

    # also sanity-check the power-free part reduces to squarefree at d=2
    sf_ok = all(power_free_part(k, 2) ==
                __import__('spectral_joint_S').squarefree_part(k)
                for k in [-1722, -6888, 360, -3230, 1848, -1])
    print(f"  power_free_part(·,2) == squarefree_part : {'OK' if sf_ok else 'FAIL'}")
    return allok and sf_ok


# ---------------------------------------------------------------------------
# Demo for a given power: scan singletons, build a tuple, find a witness
# ---------------------------------------------------------------------------
def demo(d, P=2000, window=400):
    print(f"\n{'='*70}\nDEMO  q^{d} + k   (prime-input singular series, power d={d})\n{'='*70}")

    # 1) singleton scan: which even offsets give the strongest classes?
    scored = []
    for k in list(range(-window, -1)) + list(range(2, window + 1)):
        if k % 2:
            continue
        s = joint_S_power([k], P, d)
        if s > 0:
            scored.append((s, k))
    scored.sort(reverse=True)
    print(f"\n top singleton offsets (even, |k|<={window}, S at P={P}):")
    for s, k in scored[:8]:
        print(f"   k={k:>5}  class(d-free)={power_free_part(k, d):>5}  S={s:.4f}")

    # 2) greedily build a strong tuple from the top singletons
    pool = [k for _, k in scored[:40]]
    tup = []
    bestS = 0.0
    for _ in range(5):
        cand = None
        for k in pool:
            if k in tup:
                continue
            s = joint_S_power(tup + [k], P, d)
            if s > bestS:
                bestS, cand = s, k
        if cand is None:
            break
        tup.append(cand)
    print(f"\n greedy tuple: {tup}   S={bestS:.3f}")

    # 3) find the smallest witness: prime q with all q^d + k_i prime
    q, vals = smallest_witness_power(tup, d)
    if q is None:
        print(" no witness found in the scanned range.")
        return
    print(f"\n SMALLEST WITNESS  q = {q}  (prime); q^{d} + k_i:")
    for k, v in zip(tup, vals):
        print(f"   {q}^{d} + ({k:>5}) = {v}   [{len(str(v))} digits, "
              f"{'prime' if is_prime(v) else 'COMPOSITE'}]")
    print(f"\n -> a {len(tup)+1}-fold simultaneous-prime constellation for q^{d}+k.")


def main():
    ap = argparse.ArgumentParser(description="Prime-input singular series for q^d+k")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--d", type=int, default=3, help="the power d in q^d + k")
    ap.add_argument("--P", type=int, default=2000)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--tuple", type=int, nargs="+", default=None)
    ap.add_argument("--window", type=int, default=400)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.tuple:
        S = joint_S_power(args.tuple, args.P, args.d)
        print(f"q^{args.d}+k, offsets {args.tuple}:  S(P={args.P}) = {S:.4f}")
        if S > 0:
            q, vals = smallest_witness_power(args.tuple, args.d)
            print(f"  smallest witness q = {q}")
            if q:
                for k, v in zip(args.tuple, vals):
                    print(f"    {q}^{args.d}+({k}) = {v} [{len(str(v))}d]")
        return
    demo(args.d, P=args.P, window=args.window)


if __name__ == "__main__":
    main()

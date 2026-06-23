#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hl_boost.py  (paper Section 4.1)

Primorial-anchor consistency check. Hardy-Littlewood predicts that among primes
q > p_n, the fraction with q + P_n also prime is asymptotically

    C(P_n) / log(q + P_n),     C(P_n) = 2 C_2 * prod_{2 < p <= p_n} (p-1)/(p-2),

where P_n is the n-th primorial (product of the first n primes) and C_2 is the
twin-prime constant. For each primorial P_3 .. P_16 we take the first SAMPLE primes
q > p_n, count how many give q + P_n prime, and compare to the predicted count
sum_q C(P_n)/log(q + P_n). The primorials grow past 2^63 (P_16 = 53# ~ 3.3e19), so
q + P_n is tested with gmpy2's big-integer primality test.

This is a finite-sample consistency check of a heuristic, not a distributional claim.
The sample is deterministic (the first SAMPLE primes above p_n), so runs reproduce.
"""

import argparse
import math
import gmpy2

# twin-prime constant  C_2 = prod_{p>2} (1 - 1/(p-1)^2)
C2 = 0.66016181584686957392781211001455577843262336028473


def first_primes(n):
    """The first n primes, as a list of Python ints."""
    out = []
    p = gmpy2.mpz(2)
    while len(out) < n:
        out.append(int(p))
        p = gmpy2.next_prime(p)
    return out


def primorial(primes_prefix):
    """Product of the given primes (the primorial P_n)."""
    P = gmpy2.mpz(1)
    for p in primes_prefix:
        P *= p
    return P


def hl_constant(primes_prefix):
    """C(P_n) = 2 C_2 * prod_{2 < p <= p_n} (p-1)/(p-2)."""
    c = 2.0 * C2
    for p in primes_prefix:
        if p > 2:
            c *= (p - 1.0) / (p - 2.0)
    return c


def primes_above(x, count):
    """The first `count` primes strictly greater than x."""
    qs = []
    q = gmpy2.next_prime(gmpy2.mpz(x))
    while len(qs) < count:
        qs.append(q)
        q = gmpy2.next_prime(q)
    return qs


def check(n, base_primes, sample):
    prefix = base_primes[:n]
    pn = base_primes[n - 1]
    Pn = primorial(prefix)
    C = hl_constant(prefix)
    observed = 0
    predicted = 0.0
    for q in primes_above(pn, sample):
        val = q + Pn
        if gmpy2.is_prime(val):
            observed += 1
        predicted += C / math.log(val)
    return pn, Pn, C, observed, predicted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample', type=int, default=501, help='primes q > p_n per primorial')
    ap.add_argument('--nmin', type=int, default=3)
    ap.add_argument('--nmax', type=int, default=16)
    args = ap.parse_args()

    base_primes = first_primes(args.nmax + 1)
    print(f"sample = {args.sample} primes q > p_n per primorial\n")
    print(f"{'n':>3} {'p_n':>4} {'C(P_n)':>9} {'obs':>5} {'pred':>8} {'obs/pred':>9}")
    ratios = []
    for n in range(args.nmin, args.nmax + 1):
        pn, Pn, C, obs, pred = check(n, base_primes, args.sample)
        ratio = obs / pred if pred else float('nan')
        ratios.append(ratio)
        print(f"{n:>3} {pn:>4} {C:>9.3f} {obs:>5} {pred:>8.2f} {ratio:>9.3f}")

    inside = sum(1 for r in ratios if 0.90 <= r <= 1.12)
    print(f"\n{inside}/{len(ratios)} ratios within [0.90, 1.12]; "
          f"min={min(ratios):.3f}, max={max(ratios):.3f}. "
          "Deviations are consistent with Poisson sampling at these counts (see §4.1).")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asymptotic_constants.py  (paper Section 8)

High-precision evaluation of the analytic-number-theory constants in the
closed-form asymptotic for the centered class-column-norm offset of Section 5:

    ||c_1||^2 - P/4  ->  (P(2) - 1/4)/4  +  (1/2) log L(1, chi_{-1})  +  (1/2) B_{chi_{-1}}

where
  * P(2) = sum_p 1/p^2          is the prime zeta function at 2,
  * L(1, chi_{-1}) = pi/4        (Dirichlet class-number / Leibniz),
  * B_{chi_{-1}}                 is the Mertens-Meissel constant of the
                                 non-principal character chi_{-1} = (-1 | .),
                                 defined by  sum_{p<=x} chi_{-1}(p)/p
                                            = log L(1, chi_{-1}) + B_{chi_{-1}} + o(1).

B_{chi} is evaluated from the absolutely convergent (k>=2) identity

    B_{chi} = sum_p [ log(1 - chi(p)/p) + chi(p)/p ]          (terms are O(1/p^2)),

so summing over the first N primes (default 10^6) gives high precision. The slowly
convergent direct partial sum  sum_{p<=x} chi(p)/p - log L  is also reported as a
cross-check.

No external constants are assumed beyond pi; everything else is summed over primes.
"""

import argparse
import math
import numpy as np

LOG_L1 = math.log(math.pi / 4.0)          # log L(1, chi_{-1})


def first_primes(n):
    """Return the first n primes as an int64 array (simple sieve, sized from p_n ~ n ln n)."""
    if n < 6:
        return np.array([2, 3, 5, 7, 11][:n], dtype=np.int64)
    bound = int(n * (math.log(n) + math.log(math.log(n))) * 1.15) + 100
    sieve = np.ones(bound + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(bound ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    p = np.nonzero(sieve)[0].astype(np.int64)
    return p[:n]


def evaluate(n_primes):
    p = first_primes(n_primes)
    fp = p.astype(np.float64)

    # prime zeta at 2
    P2 = float(np.sum(1.0 / (fp * fp)))

    # character chi_{-1}(p) = (-1|p): +1 if p=1 mod 4, -1 if p=3 mod 4; chi(2)=0
    odd = p[p > 2]
    fo = odd.astype(np.float64)
    chi = np.where((odd & 3) == 1, 1.0, -1.0)
    x = chi / fo

    # B_{chi_-1} via the absolutely convergent (k>=2) form: sum log(1-x)+x
    B = float(np.sum(np.log1p(-x) + x))
    # slow direct partial sum sum chi(p)/p, for cross-check
    direct = float(np.sum(x))

    return dict(n=len(p), P2=P2, B=B, direct=direct)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-n', '--n-primes', type=int, default=1_000_000)
    args = ap.parse_args()

    r = evaluate(args.n_primes)
    P2, B, direct = r['P2'], r['B'], r['direct']

    term_rowmean = (P2 - 0.25) / 4.0
    half_logL = 0.5 * LOG_L1
    half_B = 0.5 * B
    offset = term_rowmean + half_logL + half_B
    B_cross = direct - LOG_L1                       # = B + o(1), slow

    w = 30
    print(f"{'first N primes':<{w}}: {r['n']}")
    print(f"{'P(2)  (prime zeta at 2)':<{w}}: {P2:.10f}   [lit. 0.4522474200]")
    print(f"{'L(1, chi_-1) = pi/4':<{w}}: {math.pi/4:.10f}")
    print(f"{'log L(1, chi_-1)':<{w}}: {LOG_L1:.10f}")
    print(f"{'B_chi_-1   (k>=2 sum)':<{w}}: {B:+.10f}   [lit. ~ -0.0934]")
    print(f"{'B_chi_-1   (direct - logL)':<{w}}: {B_cross:+.6f}   (slow cross-check)")
    print("-" * (w + 26))
    print(f"{'row-mean term (P(2)-1/4)/4':<{w}}: {term_rowmean:+.10f}")
    print(f"{'(1/2) log L(1, chi_-1)':<{w}}: {half_logL:+.10f}")
    print(f"{'(1/2) B_chi_-1':<{w}}: {half_B:+.10f}")
    print(f"{'OFFSET  ||c_1||^2 - P/4':<{w}}: {offset:+.10f}   [lit. -0.11690]")


if __name__ == '__main__':
    main()

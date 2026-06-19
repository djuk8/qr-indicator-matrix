"""
admissibility.py -- core routines for the (q^2 + k) minimal-diameter note.

Companion code for

    M. Vojvoda, "Minimal diameters of admissible q^2 + k constellations
    coincide with the classical admissible-tuple diameters" (2026).

Conventions follow the note. An *offset tuple* is a set of integers
K = {k_1 < ... < k_t}; its *diameter* is k_t - k_1. We study q^2 + k_i with
the variable q ranging over PRIMES (the "prime-input" convention), and the
associated singular series

        S(K) = prod_p ( 1 - omega_p(K)/(p-1) ) / (1 - 1/p)^t ,

    omega_p(K) = #{ r in (Z/pZ)^* : r^2 + k_i = 0 (mod p) for some i } .

K is called *(q^2+k)-admissible* if S(K) > 0, equivalently omega_p(K) < p-1
for every prime p. By the note's Lemma, for odd p one has omega_p = 2 N_p with
N_p the number of distinct nonzero quadratic residues among {-k_i mod p}, so
omega_p = p-1 iff {-k_i} hits every nonzero residue mod p; this can happen only
for p <= 2t+1. At p = 2 the factor vanishes iff some k_i is odd.

No external data is required beyond `sympy` (primes / primality). Nothing here
assumes the theorem: the admissibility predicates evaluate S directly.
"""

from math import prod
from sympy import primerange, nextprime

# OEIS A008407: minimal diameter of a classical admissible prime k-tuple.
# Values are quoted from OEIS, used here only as the comparison target.
A008407 = {1: 0, 2: 2, 3: 6, 4: 8, 5: 12, 6: 16, 7: 20,
           8: 26, 9: 30, 10: 32, 11: 36, 12: 42, 13: 48, 14: 50}


def odd_binding_primes(t):
    """Odd primes p with 3 <= p <= 2t+1 -- the only odd primes that can bind."""
    return [p for p in primerange(3, 2 * t + 2)]


def omega_p(offsets, p):
    """omega_p(K): number of units r mod p with r^2 + k = 0 (mod p) for some k."""
    hit = set()
    for r in range(1, p):
        rr = (r * r) % p
        for k in offsets:
            if (rr + k) % p == 0:
                hit.add(r)
                break
    return len(hit)


def singular_series(offsets, n_primes=2000):
    """
    Prime-input singular series S(K), truncated to the first `n_primes` primes.
    Returns 0.0 exactly if any local factor vanishes (i.e. K is not admissible).
    """
    t = len(offsets)
    S = 1.0
    count, p = 0, 2
    while count < n_primes:
        w = omega_p(offsets, p)
        if w == p - 1:
            return 0.0
        S *= (1.0 - w / (p - 1)) / (1.0 - 1.0 / p) ** t
        count += 1
        p = nextprime(p)
    return S


def is_qsq_admissible(offsets):
    """True iff S(K) > 0. Exact: checks p = 2 (parity) and odd p <= 2t+1."""
    t = len(offsets)
    if any(k % 2 for k in offsets):          # p = 2: q odd => q^2 + k even if k odd
        return False
    return all(omega_p(offsets, p) < p - 1 for p in odd_binding_primes(t))


def is_classically_admissible(offsets):
    """
    True iff {k_i} omits a residue class mod every prime (classical admissibility,
    the condition behind OEIS A008407). Checking p <= 2t+1 is more than enough.
    """
    t = len(offsets)
    return all(len({k % p for k in offsets}) < p for p in primerange(2, 2 * t + 2))


def _nonzero_qrs(p):
    return {(r * r) % p for r in range(1, p)}


def has_qsq_translate(shape):
    """
    True iff SOME integer translate `shape + c` is (q^2+k)-admissible.

    This is the diameter-relevant predicate: admissibility is NOT translation
    invariant, but the diameter is. By CRT the question factorizes over primes:
    a common c exists iff, for every odd p <= 2t+1, there is a residue c (mod p)
    for which {-(x+c) mod p} misses some nonzero QR (the p = 2 parity condition
    is met by taking c even). We test each prime independently -- this does not
    assume the theorem; it is a direct search over translates.
    """
    t = len(shape)
    for p in odd_binding_primes(t):
        qr = _nonzero_qrs(p)
        ok_p = False
        for c in range(p):
            hit = {(-(x + c)) % p for x in shape}
            if not qr.issubset(hit):         # some nonzero QR missed -> good c mod p
                ok_p = True
                break
        if not ok_p:
            return False
    return True


def construct_shift(H):
    """
    The note's explicit upper-bound construction (Proposition 3).

    Given a classically admissible tuple H (taken with even entries), return the
    smallest c >= 0 with c = -1 - g_p (mod p) for each odd p <= 2t+1, where g_p
    is a residue missed by H mod p, and c = 0 (mod 2). Then H + c is
    (q^2+k)-admissible with the same diameter as H.
    """
    t = len(H)
    congruences = [(0, 2)]                    # parity: keep entries even
    for p in odd_binding_primes(t):
        present = {h % p for h in H}
        g_p = next(r for r in range(p) if r not in present)   # a missed residue
        congruences.append(((-1 - g_p) % p, p))
    # Chinese Remainder Theorem over pairwise-coprime moduli.
    residue, modulus = 0, 1
    for r, m in congruences:
        inv = pow(modulus, -1, m)
        residue = (residue + modulus * ((r - residue) * inv % m)) % (modulus * m)
        modulus *= m
    return residue % modulus

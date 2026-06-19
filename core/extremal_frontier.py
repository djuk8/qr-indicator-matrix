#!/usr/bin/env python3
"""
extremal_frontier.py — the extremal frontier of admissible q^2+k constellations.

For each length t, find the MINIMAL-DIAMETER admissible tuple of offsets:
the smallest max(k_i) - min(k_i) over tuples for which the prime-input singular
series is positive (so witnesses exist). This is the prime-input analogue of
Engelsma's minimal-diameter admissible k-tuple tables for the classical linear
case -- a first systematic map for this family.

Why it is exactly computable (the key fact):
  A length-t tuple obstructs q^2 + k_i = 0 (mod p) at at most 2t residues q.
  S = 0 requires omega_p >= p-1 at some prime, hence p - 1 <= 2t, i.e. p <= 2t+1.
  So admissibility is decided by the ODD PRIMES p <= 2t+1 only -- a finite,
  small condition. (p=2 is handled by taking every offset even.)

Admissibility (prime-input q^2+k):
  * every offset even (else q^2+k even for odd q),
  * no offset 0 or -m^2 (reducible: q^2 factors / q^2-m^2 factors),
  * for each odd prime p <= 2t+1, the obstructed units don't fill >= p-1 of them.

Method: work in u = k/2.  Admissibility depends only on u mod M, M = prod of
odd primes <= 2t+1.  Translating by M preserves it, so every admissible pattern
has a representative with min-u in [1, M].  We enumerate that anchor and do a
branch-and-bound on the offset differences (admissibility is downward-closed, so
inadmissible partials are pruned).  When M is small enough this is EXHAUSTIVE
(true minimum); beyond that we sample anchors (upper bound on the minimum).

USAGE
    python extremal_frontier.py                 # t = 2..10
    python extremal_frontier.py --tmax 12 --anchor-cap 20000
"""

import argparse
import math
import os
import multiprocessing as mp
import time

from spectral_joint_S import primes_first_n

# Set in the parent before forking; workers inherit it (no pickling of obstr).
_W = {}

try:
    import gmpy2
    def is_prime(n):
        return n >= 2 and bool(gmpy2.is_prime(int(n), 25))
    def next_prime(n):
        return int(gmpy2.next_prime(int(n)))
except ImportError:
    from sympy import isprime as _isp, nextprime as _np
    def is_prime(n):
        return n >= 2 and _isp(int(n))
    def next_prime(n):
        return int(_np(int(n)))

INF = float("inf")


def binding_primes(t):
    return [p for p in primes_first_n(2 * t + 1) if p % 2 == 1 and p <= 2 * t + 1]


def precompute_obstructions(P_bind):
    """obstr[p][r] = set of units q in {1..p-1} with q^2 == -2r (mod p),
    i.e. the q obstructed by an offset k=2u with u == r (mod p)."""
    obstr = {}
    for p in P_bind:
        tab = []
        for r in range(p):
            target = (-2 * r) % p
            tab.append(frozenset(q for q in range(1, p) if (q * q) % p == target))
        obstr[p] = tab
    return obstr


def search_anchor(u0, t, P_bind, obstr, best):
    """Branch-and-bound: minimal-span admissible tuple whose minimum u is u0.
    best = [best_span_u, best_tuple_u]; updated in place."""
    # initialize per-prime obstructed-unit sets for the single offset u0
    bad0 = {}
    for p in P_bind:
        b = obstr[p][u0 % p]
        if len(b) >= p - 1:
            return                              # u0 alone already inadmissible
        bad0[p] = b

    def rec(tup, bad_by_p):
        if len(tup) == t:
            span = tup[-1] - tup[0]
            if span < best[0]:
                best[0] = span
                best[1] = tup[:]
            return
        last = tup[-1]
        hi = tup[0] + best[0]                   # span must stay < best[0]
        for nxt in range(last + 1, hi):
            ok = True
            new_bad = {}
            for p in P_bind:
                nb = bad_by_p[p] | obstr[p][nxt % p]
                if len(nb) >= p - 1:
                    ok = False
                    break
                new_bad[p] = nb
            if ok:
                tup.append(nxt)
                rec(tup, new_bad)
                tup.pop()

    rec([u0], bad0)


def _range_worker(rng):
    lo, hi = rng
    best = [_W["cap_u"], None]
    for u0 in range(lo, hi):
        search_anchor(u0, _W["t"], _W["P_bind"], _W["obstr"], best)
    return best[0], best[1]


def _list_worker(sub):
    best = [_W["cap_u"], None]
    for u0 in sub:
        search_anchor(u0, _W["t"], _W["P_bind"], _W["obstr"], best)
    return best[0], best[1]


def _reduce(results, cap_u):
    cand = [r for r in results if r[1] is not None]
    return list(min(cand, key=lambda r: r[0])) if cand else [cap_u, None]


def minimal_diameter(t, anchor_cap=20000, anchor_samples=20000, seed=0, workers=1):
    P_bind = binding_primes(t)
    M = 1
    for p in P_bind:
        M *= p
    obstr = precompute_obstructions(P_bind)
    cap_u = max(60, 40 * t)                       # finite search width; tightened on first hit

    par = workers and workers > 1 and os.name == "posix"
    if par:
        global _W
        _W = {"t": t, "P_bind": P_bind, "obstr": obstr, "cap_u": cap_u}

    if M <= anchor_cap:                            # exhaustive -> true minimum
        rigorous = True
        if par:
            step = max(1, M // (workers * 8))
            chunks = [(lo, min(lo + step, M + 1)) for lo in range(1, M + 1, step)]
            with mp.Pool(workers) as pool:
                best = _reduce(pool.map(_range_worker, chunks), cap_u)
        else:
            best = [cap_u, None]
            for u0 in range(1, M + 1):
                search_anchor(u0, t, P_bind, obstr, best)
    else:                                          # sampled -> upper bound
        import random
        rng = random.Random(seed)
        sample = [rng.randrange(1, M + 1) for _ in range(anchor_samples)]
        rigorous = False
        if par:
            step = max(1, len(sample) // (workers * 8))
            chunks = [sample[i:i + step] for i in range(0, len(sample), step)]
            with mp.Pool(workers) as pool:
                best = _reduce(pool.map(_list_worker, chunks), cap_u)
        else:
            best = [cap_u, None]
            for u0 in sample:
                search_anchor(u0, t, P_bind, obstr, best)

    span_u, tup_u = best
    if tup_u is None:
        return {"t": t, "diameter": None, "offsets": [],
                "P_bind": P_bind, "M": M, "rigorous": rigorous}
    offsets = sorted(2 * u for u in tup_u)         # k = 2u, kept as found (k >= 0)
    return {"t": t, "diameter": 2 * span_u, "offsets": offsets,
            "P_bind": P_bind, "M": M, "rigorous": rigorous}


def smallest_witness(offsets, max_primes=20000):
    need = 2 - min(offsets)
    floor = 2 if need <= 2 else int(need ** 0.5)
    q = next_prime(floor - 1)
    for _ in range(max_primes):
        vals = [q * q + k for k in offsets]
        if all(v > 1 for v in vals) and is_prime(q) and all(is_prime(v) for v in vals):
            return q
        q = next_prime(q)
    return None


# OEIS A008407: minimal diameter of an admissible prime k-tuple, k = 2,3,4,...
A008407 = {2: 2, 3: 6, 4: 8, 5: 12, 6: 16, 7: 20, 8: 26, 9: 30, 10: 32,
           11: 36, 12: 42, 13: 48, 14: 50, 15: 56, 16: 60, 17: 66, 18: 70}


def main():
    ap = argparse.ArgumentParser(description="Extremal frontier of admissible q^2+k constellations")
    ap.add_argument("--tmax", type=int, default=7)
    ap.add_argument("--anchor-cap", type=int, default=20000,
                    help="exhaustive anchor enumeration when M <= this (else sampled)")
    ap.add_argument("--anchor-samples", type=int, default=20000)
    ap.add_argument("--witness-primes", type=int, default=20000,
                    help="primes q scanned for the smallest witness (bounded)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="parallel worker processes for the anchor search")
    args = ap.parse_args()

    from power_S import joint_S_power

    print(f"{'='*82}")
    print("EXTREMAL FRONTIER: minimal-diameter admissible q^2+k constellations")
    print(f"{'='*82}")
    print(f"(workers: {args.workers})")
    print(f"{'t':>2} {'min diam':>9} {'A008407':>8} {'match':>6} {'rig?':>5} "
          f"{'S(P=2k)':>10} {'smallest q':>11}")
    print("-" * 82)

    rows = []
    for t in range(2, args.tmax + 1):
        t0 = time.time()
        r = minimal_diameter(t, anchor_cap=args.anchor_cap,
                             anchor_samples=args.anchor_samples, workers=args.workers)
        r["S"] = joint_S_power(r["offsets"], 2000, 2)
        r["witness"] = smallest_witness(r["offsets"], max_primes=args.witness_primes)
        r["secs"] = time.time() - t0
        rows.append(r)
        classical = A008407.get(t, "?")
        match = "=" if classical == r["diameter"] else ("<" if isinstance(classical, int)
                and r["diameter"] < classical else ">")
        flag = "yes" if r["rigorous"] else "samp"
        wit = str(r["witness"]) if r["witness"] else ">scan"
        print(f"{t:>2} {r['diameter']:>9} {str(classical):>8} {match:>6} {flag:>5} "
              f"{r['S']:>10.2f} {wit:>11}   ({r['secs']:.1f}s)")

    print("-" * 82)
    print("\nminimal-diameter tuples (offsets k, constellation q^2 + k):")
    for r in rows:
        print(f"  t={r['t']:>2}  diam={r['diameter']:>4}  offsets={r['offsets']}")

    rig = [r for r in rows if r["rigorous"]]
    match_all = all(A008407.get(r["t"]) == r["diameter"] for r in rig if r["t"] in A008407)
    print(f"\nrigorous range t=2..{max((r['t'] for r in rig), default=1)}: "
          f"minimal diameters {'MATCH' if match_all else 'DIVERGE from'} "
          f"classical A008407.")


if __name__ == "__main__":
    main()

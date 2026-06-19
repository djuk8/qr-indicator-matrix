#!/usr/bin/env python3
"""
verify_minimal_diameter.py -- reproduce the worked example and the upper-bound
construction of the (q^2 + k) minimal-diameter note.

For each t this script
  (1) takes a classical minimal admissible tuple H of diameter A008407(t)
      (hardcoded, but re-checked at runtime for admissibility and diameter),
  (2) applies the note's explicit shift c (Proposition 3),
  (3) verifies the translate H + c is (q^2+k)-admissible at the SAME diameter,
  (4) confirms the translate is also classically admissible (the easy direction
      of the equivalence).
It also prints the t = 4 worked example in full -- the shift c = 10 sending
{0,2,6,8} to {10,12,16,18}, its singular series, and the smallest prime witness
q with q^2 + {10,12,16,18} all prime (q = 601) -- and spot-checks the lemma
"(q^2+k)-admissible  =>  classically admissible" on random tuples.

Run:
    python verify_minimal_diameter.py
    python verify_minimal_diameter.py --tmax 12 --json results.json

Dependencies: sympy. Runs in well under a second; no dataset required.
Exit status 0 iff every check passes.
"""

import argparse
import json
import random
import sys

from sympy import isprime, nextprime

from admissibility import (
    A008407,
    construct_shift,
    is_classically_admissible,
    is_qsq_admissible,
    singular_series,
)

# Classical minimal admissible tuples (one representative each), even entries,
# min 0. These are re-verified at runtime, so a wrong entry would be caught.
CLASSICAL_MINIMAL = {
    2:  [0, 2],
    3:  [0, 2, 6],
    4:  [0, 2, 6, 8],
    5:  [0, 2, 6, 8, 12],
    6:  [0, 4, 6, 10, 12, 16],
    7:  [0, 2, 6, 8, 12, 18, 20],
    8:  [0, 2, 6, 8, 12, 18, 20, 26],
    9:  [0, 2, 6, 8, 12, 18, 20, 26, 30],
    10: [0, 2, 6, 8, 12, 18, 20, 26, 30, 32],
    11: [0, 2, 6, 8, 12, 18, 20, 26, 30, 32, 36],
    12: [0, 2, 6, 8, 12, 18, 20, 26, 30, 32, 36, 42],
}


def smallest_witness(offsets, q_max=5000):
    """Smallest prime q with q^2 + k_i all prime; None if none below q_max."""
    q = 2
    while q <= q_max:
        if all(isprime(q * q + k) for k in offsets):
            return q
        q = nextprime(q)
    return None


def worked_example():
    print("Worked example (t = 4)")
    print("-" * 60)
    H = [0, 2, 6, 8]
    c = construct_shift(H)
    tup = [h + c for h in H]
    S = singular_series(tup)
    q = smallest_witness(tup)
    print(f"  classical minimal 4-tuple H = {H}   (diameter {max(H) - min(H)})")
    print(f"  CRT shift c = {c}")
    print(f"  translate H + c = {tup}   (diameter {max(tup) - min(tup)})")
    print(f"  (q^2+k)-admissible: {is_qsq_admissible(tup)};  S ~ {S:.2f}")
    if q is not None:
        primes = [q * q + k for k in tup]
        print(f"  smallest prime witness q = {q}  ->  {primes}")
    print()
    return is_qsq_admissible(tup) and (max(tup) - min(tup) == A008407[4])


def construction_table(tmax):
    print(f"Upper-bound construction, t = 2..{tmax}")
    print("-" * 60)
    print(f"  {'t':>2}  {'A008407':>7}  {'shift c':>12}  {'diam':>4}  {'qsq':>4}  {'clscl':>5}")
    all_ok = True
    results = []
    for t in range(2, tmax + 1):
        H = CLASSICAL_MINIMAL[t]
        # re-check the hardcoded representative
        base_ok = is_classically_admissible(H) and (max(H) - min(H) == A008407[t])
        c = construct_shift(H)
        tup = [h + c for h in H]
        diam = max(tup) - min(tup)
        qsq = is_qsq_admissible(tup)
        clsc = is_classically_admissible(tup)
        ok = base_ok and qsq and clsc and (diam == A008407[t])
        all_ok &= ok
        flag = "ok" if ok else "FAIL"
        print(f"  {t:>2}  {A008407[t]:>7}  {c:>12}  {diam:>4}  {str(qsq):>4}  {str(clsc):>5}   {flag}")
        results.append({"t": t, "A008407": A008407[t], "shift": c,
                        "tuple": tup, "diameter": diam,
                        "qsq_admissible": qsq, "classically_admissible": clsc})
    print()
    return all_ok, results


def lemma_spotcheck(trials=400, seed=1):
    """Empirical check of: (q^2+k)-admissible  =>  classically admissible."""
    print("Lemma spot-check: (q^2+k)-admissible  =>  classically admissible")
    print("-" * 60)
    rng = random.Random(seed)
    checked = violations = 0
    for t in range(2, 8):
        span = range(0, 4 * t, 2)               # random even tuples
        for _ in range(trials):
            tup = sorted(rng.sample(list(span), t))
            if is_qsq_admissible(tup):
                checked += 1
                if not is_classically_admissible(tup):
                    violations += 1
    print(f"  {checked} (q^2+k)-admissible tuples checked, "
          f"classical violations = {violations}")
    print()
    return violations == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tmax", type=int, default=12, choices=range(2, 13),
                    help="largest t to verify (2..12; default 12)")
    ap.add_argument("--json", metavar="PATH", default=None,
                    help="optionally write the construction table to JSON")
    args = ap.parse_args()

    ex_ok = worked_example()
    constr_ok, results = construction_table(args.tmax)
    lemma_ok = lemma_spotcheck()

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"worked_example_ok": ex_ok,
                       "construction": results,
                       "lemma_spotcheck_ok": lemma_ok}, fh, indent=2)
        print(f"wrote {args.json}")

    ok = ex_ok and constr_ok and lemma_ok
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

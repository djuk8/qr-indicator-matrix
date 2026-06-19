#!/usr/bin/env python3
"""
extremal_frontier.py -- exhaustive minimal-diameter search for (q^2 + k)
constellations, the independent lower-bound check behind the note.

For each t we find the smallest even diameter D for which some t-point even
shape on {0, ..., D} (with endpoints 0 and D) admits a (q^2+k)-admissible
translate, and compare it to OEIS A008407(t). The diameter is what is
translation-invariant; admissibility is not, so the search ranges over shapes
and the existence of a translate is decided per shape.

Three predicates (`--mode`):
  translate  (default) -- a translate exists; decided by CRT factorization over
              odd primes p <= 2t+1 (fast, exact, rigorous to large t).
  classical            -- the shape is classically admissible (the A008407
              condition). The search then reproduces A008407 directly.
  brute                -- enumerate translates c in [0, 2M) explicitly, M the
              product of odd primes <= 2t+1, and test (q^2+k)-admissibility of
              shape + c. Fully independent of the note; small t only.

`--audit-equivalence` separately checks, on every even shape in a bounded
window, that "a (q^2+k) translate exists" and "classically admissible" agree --
the computational content of the equivalence (expected: 0 disagreements).

The shape enumeration is parallelized by anchor (the first interior point) via
multiprocessing, and results are checkpointed per t to a pickle so an
interrupted run resumes.

Run:
    python extremal_frontier.py --tmax 11
    python extremal_frontier.py --tmax 8 --mode brute --workers 16
    python extremal_frontier.py --tmax 7 --audit-equivalence
"""

import argparse
import itertools
import os
import pickle
import sys
import time
from math import prod
from multiprocessing import Pool

from sympy import primerange

from admissibility import (
    A008407,
    has_qsq_translate,
    is_classically_admissible,
    is_qsq_admissible,
    odd_binding_primes,
)


def _predicate(mode, t):
    if mode == "translate":
        return has_qsq_translate
    if mode == "classical":
        return is_classically_admissible
    if mode == "brute":
        M = prod(odd_binding_primes(t)) or 1

        def _brute(shape):
            return any(is_qsq_admissible([x + c for x in shape])
                       for c in range(0, 2 * M, 2))
        return _brute
    raise ValueError(mode)


def _search_anchor(args):
    """
    Worker: enumerate all even shapes [0, anchor, ...interior..., D] for a fixed
    first interior point `anchor`, returning the first one satisfying the
    predicate (or None). Top-level so it is picklable by multiprocessing.
    """
    t, D, anchor, mode = args
    pred = _predicate(mode, t)
    inner = range(anchor + 2, D, 2)            # remaining interior candidates
    for combo in itertools.combinations(inner, t - 3):
        shape = [0, anchor, *combo, D]
        if pred(shape):
            return shape
    return None


def min_diameter(t, mode, pool, dmax):
    """Smallest even diameter admitting an admissible shape, with a witness."""
    pred = _predicate(mode, t)
    D = 2
    while D <= dmax:
        if t == 2:
            if pred([0, D]):
                return D, [0, D]
        else:
            # anchors: first interior point, leaving room for t-2 interior points
            anchors = range(2, D - 2 * (t - 2) + 1, 2)
            tasks = [(t, D, a, mode) for a in anchors]
            if tasks:
                for shape in pool.imap_unordered(_search_anchor, tasks):
                    if shape is not None:
                        return D, shape
        D += 2
    return None, None


def audit_equivalence(tmax):
    """Check has_qsq_translate == is_classically_admissible on bounded shapes."""
    print("Equivalence audit: (q^2+k)-translate exists  <=>  classically admissible")
    print("-" * 68)
    total = disagree = 0
    for t in range(2, min(tmax, 7) + 1):
        pts = list(range(0, 2 * (2 * t + 2), 2))
        for combo in itertools.combinations(pts, t):
            total += 1
            if has_qsq_translate(list(combo)) != is_classically_admissible(list(combo)):
                disagree += 1
    print(f"  {total} even shapes checked (t = 2..{min(tmax, 7)}), "
          f"disagreements = {disagree}\n")
    return disagree == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tmax", type=int, default=10, help="largest t (default 10)")
    ap.add_argument("--mode", choices=["translate", "classical", "brute"],
                    default="translate", help="admissibility predicate")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="parallel worker processes")
    ap.add_argument("--dmax", type=int, default=200, help="diameter search cap")
    ap.add_argument("--checkpoint", default="frontier_results.pkl",
                    help="checkpoint pickle path")
    ap.add_argument("--resume", action="store_true",
                    help="skip t already present in the checkpoint")
    ap.add_argument("--audit-equivalence", action="store_true",
                    help="run the equivalence audit and exit")
    args = ap.parse_args()

    if args.audit_equivalence:
        return 0 if audit_equivalence(args.tmax) else 1

    results = {}
    if args.resume and os.path.exists(args.checkpoint):
        with open(args.checkpoint, "rb") as fh:
            results = pickle.load(fh)
        print(f"resumed from {args.checkpoint}: t = {sorted(results)}")

    print(f"minimal (q^2+k) diameter via mode='{args.mode}', "
          f"{args.workers} workers")
    print("-" * 68)
    print(f"  {'t':>2}  {'min diam':>8}  {'A008407':>7}  {'match':>5}   witness shape")

    all_ok = True
    with Pool(args.workers) as pool:
        for t in range(2, args.tmax + 1):
            if t in results:
                rec = results[t]
            else:
                start = time.time()
                D, shape = min_diameter(t, args.mode, pool, args.dmax)
                rec = {"diameter": D, "shape": shape, "mode": args.mode,
                       "seconds": round(time.time() - start, 2)}
                results[t] = rec
                with open(args.checkpoint, "wb") as fh:
                    pickle.dump(results, fh)
            D = rec["diameter"]
            match = (D == A008407.get(t))
            all_ok &= bool(match)
            print(f"  {t:>2}  {str(D):>8}  {str(A008407.get(t)):>7}  "
                  f"{str(match):>5}   {rec['shape']}")

    print("-" * 68)
    print(f"checkpoint: {args.checkpoint}")
    print("FRONTIER MATCHES A008407" if all_ok else "MISMATCH vs A008407")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

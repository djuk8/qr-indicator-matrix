#!/usr/bin/env python3
"""
tuple_search.py — high-S prime-input q^2+k tuple search (the §7 deliverable).

Finds, for each tuple size t, the highest prime-input Bateman-Horn singular
series S among ADMISSIBLE offset tuples inside a fixed window k in [-K, K].
This is the "Engelsma analogue" for the q^2+k family: maximal-S tuples within
a diameter budget, tabulated at scales the per-tuple direct method can't reach.

Why a window matters
--------------------
Raw S is unbounded: stacking one squarefree class (-d, -4d, -9d, ...) multiplies
S without limit. Fixing the window k in [-K, K] caps each class at m^2*|d| <= K,
which makes "maximal S at size t" a well-posed objective. K is the diameter
budget; results report their actual diameter so you see the trade-off.

Admissibility (prime-input convention, q ranges over primes)
------------------------------------------------------------
  * offsets must be EVEN  -- an odd offset makes q^2+k even for every odd
    prime q, so S = 0 (the p=2 parity obstruction).
  * exclude the class d = -1 (k = -m^2): q^2 - m^2 = (q-m)(q+m) is reducible,
    S degenerates to 0.
Everything else is admissible. Same-class repeats are allowed -- they raise S
(verified) and appear in the best known tuples.

The amortization (this is the whole point of Plan C, pushed all the way)
-----------------------------------------------------------------------
A beam search scores thousands of tuples drawn from ONE offset pool. Both kinds
of per-prime work are precomputed ONCE and reused across every tuple:
  * class indicators chi_d(p) for p over the first P primes (the singular vector);
  * exact quadratic roots of r^2 = -k (mod p) for the small primes p <= 2K that
    need exact treatment (the override the paper does per-tuple in Python).
After warm-up, scoring a tuple is pure vectorized NumPy: no Legendre symbols,
no Tonelli-Shanks, no Python prime loop.

Procedural by design (no OOP): warmed tables live in module globals so worker
processes inherit them for free via fork().

Verified: the fast scorer is checked bit-for-bit (rel err < 1e-9) against
joint_S_direct from spectral_joint_S.py in --selftest before any search runs.

USAGE
    python tuple_search.py --selftest
    python tuple_search.py --P 2000 --window 10000 --sizes 5 --beam 200
    python tuple_search.py --P 100000 --window 10000 --sizes 6 --beam 400 \
                           --workers 64 --out search_P100k.pkl
    python tuple_search.py --resume search_P100k.pkl        # continue a run
"""

import argparse
import math
import os
import pickle
import sys
import time
from itertools import combinations

import numpy as np

# Reuse the VERIFIED primitives from the paper's canonical module.
from spectral_joint_S import (
    primes_first_n,
    squarefree_part,
    tonelli_shanks,
    omega_p_exact,
    joint_S_direct,
)

# ---------------------------------------------------------------------------
# Module globals (warmed once, inherited by fork() workers; no pickling).
# ---------------------------------------------------------------------------
_P_COUNT = None         # int                  prime-count truncation P
_PRIMES = None          # list[int]            first P primes
_PRIMES_ARR = None      # np.int64[P]
_PM1 = None             # np.float64[P]        (p - 1)
_INV_DEN_BASE = None    # np.float64[P]        (1 - 1/p)  -- raised to t per tuple
_CHI = None             # dict d -> np.int8[P] class indicator 1_{-d is QR mod p}
_L_SMALL = 0            # number of small primes (<= 2K) needing exact override
_ROOTS = None           # dict k -> np.int32[L_SMALL, 2]  roots of r^2=-k (mod p), -1 = none
_HAS_ODD = None         # dict k -> bool (k odd?)  -- for the p=2 row; even pool => all False


# ---------------------------------------------------------------------------
# Admissible offset pool
# ---------------------------------------------------------------------------
def build_pool(K):
    """Even offsets in [-K, K]\\{0}, excluding the reducible class d = -1."""
    pool = []
    for k in range(-K, K + 1):
        if k == 0 or (k & 1):           # nonzero and even
            continue
        if squarefree_part(k) == -1:    # k = -m^2, reducible
            continue
        pool.append(k)
    return pool


# ---------------------------------------------------------------------------
# Warm-up: precompute chi_d(p) and small-prime roots for the whole pool, once.
# ---------------------------------------------------------------------------
def _chi_row(d, primes):
    """1_{-d is a nonzero QR mod p} over the prime list. Matches build_chi_matrix."""
    row = np.zeros(len(primes), dtype=np.int8)
    for i, p in enumerate(primes):
        if p == 2:
            row[i] = 1 if (d % 2 == 1) else 0
            continue
        t = (-int(d)) % int(p)
        if t == 0:
            row[i] = 0
            continue
        row[i] = 1 if pow(t, (int(p) - 1) // 2, int(p)) == 1 else 0
    return row


def _roots_for_offset(k, small_primes):
    """For each small prime p, the roots of r^2 = -k (mod p) as a length-2 int32
    row (-1 padding). p=2 stored as [-1,-1]; its obstruction is handled by parity.
    Mirrors exactly the residues omega_p_exact would collect."""
    out = np.full((len(small_primes), 2), -1, dtype=np.int32)
    for i, p in enumerate(small_primes):
        if p == 2:
            continue
        target = (-int(k)) % int(p)
        if target == 0:
            continue                                  # p | k: no obstructed unit residue
        if pow(target, (int(p) - 1) // 2, int(p)) != 1:
            continue                                  # -k is a non-residue: no roots
        r = tonelli_shanks(target, int(p))
        out[i, 0] = r
        out[i, 1] = (int(p) - r) % int(p)
    return out


def warm(pool, P, K, workers=1, verbose=True):
    """Populate the module globals for a given pool / prime count / window."""
    global _PRIMES, _PRIMES_ARR, _PM1, _INV_DEN_BASE, _CHI
    global _L_SMALL, _ROOTS, _HAS_ODD, _P_COUNT

    t0 = time.time()
    _P_COUNT = P
    _PRIMES = primes_first_n(P)
    _PRIMES_ARR = np.array(_PRIMES, dtype=np.int64)
    _PM1 = (_PRIMES_ARR - 1).astype(np.float64)
    _INV_DEN_BASE = 1.0 - 1.0 / _PRIMES_ARR.astype(np.float64)

    # Small primes needing exact treatment: p <= 2K (max possible |k_i - k_j|).
    threshold_max = 2 * K
    _L_SMALL = int(np.searchsorted(_PRIMES_ARR, threshold_max, side="right"))
    small_primes = _PRIMES[:_L_SMALL]

    classes = sorted({squarefree_part(k) for k in pool}, key=lambda x: (abs(x), x))
    if verbose:
        print(f"[warm] P={P}  window={K}  pool={len(pool)} offsets  "
              f"classes={len(classes)}  small_primes(<= {threshold_max})={_L_SMALL}")

    # --- chi_d per class (the Legendre-heavy part) ---
    t1 = time.time()
    if workers and workers > 1 and os.name == "posix":
        import multiprocessing as mp
        with mp.Pool(workers) as pool_proc:
            rows = pool_proc.starmap(
                _chi_row, [(d, _PRIMES) for d in classes],
                chunksize=max(1, len(classes) // (workers * 4)))
        _CHI = dict(zip(classes, rows))
    else:
        _CHI = {d: _chi_row(d, _PRIMES) for d in classes}
    if verbose:
        print(f"[warm] chi: {len(_CHI)} class indicators in {time.time()-t1:.1f}s")

    # --- small-prime roots per offset (the Tonelli-heavy part, amortized) ---
    t2 = time.time()
    _HAS_ODD = {k: bool(k & 1) for k in pool}
    if workers and workers > 1 and os.name == "posix":
        import multiprocessing as mp
        with mp.Pool(workers) as pool_proc:
            mats = pool_proc.starmap(
                _roots_for_offset, [(k, small_primes) for k in pool],
                chunksize=max(1, len(pool) // (workers * 4)))
        _ROOTS = dict(zip(pool, mats))
    else:
        _ROOTS = {k: _roots_for_offset(k, small_primes) for k in pool}
    if verbose:
        approx_mb = sum(m.nbytes for m in _ROOTS.values()) / 1e6
        print(f"[warm] roots: {len(_ROOTS)} offset tables (~{approx_mb:.0f} MB) "
              f"in {time.time()-t2:.1f}s   total warm {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# Fast vectorized scorer  (reads globals; bit-for-bit vs joint_S_direct)
# ---------------------------------------------------------------------------
def _distinct_count_per_row(stacked):
    """Vectorized: count distinct non-(-1) values in each row of a (rows, cols)
    int array. Used to turn precomputed roots into omega_p at small primes."""
    s = np.sort(stacked, axis=1)
    valid = s != -1
    diff = np.empty(s.shape, dtype=bool)
    diff[:, 0] = True
    diff[:, 1:] = s[:, 1:] != s[:, :-1]
    return (valid & diff).sum(axis=1)


def score_tuple(offsets):
    """Prime-input singular series S(offsets), truncated to the first P primes.
    Pure NumPy over warmed tables. Returns 0.0 if the product degenerates."""
    t = len(offsets)

    # Group by squarefree class -> generic omega = 2 * sum_a m_a * chi_a(p).
    classes = {}
    for k in offsets:
        d = squarefree_part(k)
        classes[d] = classes.get(d, 0) + 1
    omega = np.zeros(len(_PRIMES), dtype=np.int64)
    for d, m in classes.items():
        omega += (2 * m) * _CHI[d].astype(np.int64)

    # Exact override for small primes p <= threshold(tuple).
    amax = max(abs(k) for k in offsets)
    dmax = 0
    for i in range(t):
        for j in range(i + 1, t):
            dd = abs(offsets[i] - offsets[j])
            if dd > dmax:
                dmax = dd
    threshold = max(amax, dmax)
    n_ovr = int(np.searchsorted(_PRIMES_ARR, threshold, side="right"))
    n_ovr = min(n_ovr, _L_SMALL)

    if n_ovr > 0:
        # Stack the offsets' root rows over the first n_ovr small primes.
        stacked = np.concatenate([_ROOTS[k][:n_ovr] for k in offsets], axis=1)
        omega[:n_ovr] = _distinct_count_per_row(stacked)
        # p = 2 (index 0) is parity, not a quadratic-root count.
        if _PRIMES[0] == 2:
            omega[0] = 1 if any(_HAS_ODD[k] for k in offsets) else 0

    # Degenerate local factor -> S = 0.
    if np.any(omega >= _PM1):           # omega >= p-1  <=>  numerator <= 0
        return 0.0

    numer = 1.0 - omega.astype(np.float64) / _PM1
    denom = _INV_DEN_BASE ** t
    log_S = float(np.log(numer / denom).sum())
    return math.exp(log_S)


# Worker entry point (for multiprocessing.Pool over candidate tuples).
def _score_one(tpl):
    return tpl, score_tuple(tpl)


# ---------------------------------------------------------------------------
# Beam search over the admissible window
# ---------------------------------------------------------------------------
def _score_batch(cands, workers):
    if workers and workers > 1 and os.name == "posix" and len(cands) > 2000:
        import multiprocessing as mp
        with mp.Pool(workers) as pool_proc:
            return pool_proc.map(_score_one, cands,
                                 chunksize=max(1, len(cands) // (workers * 8)))
    return [(_t, score_tuple(_t)) for _t in cands]


def beam_search(pool, sizes_max, beam, workers=1, ckpt_path=None,
                start_level=1, beam_state=None, verbose=True):
    """Greedy beam search. Level r holds the top-`beam` r-tuples by S.
    Extensions keep offsets strictly increasing (each combination once)."""
    pool_sorted = sorted(pool)
    results = {}              # size -> list[(S, tuple)] sorted desc

    # Level 1: score every singleton, keep top-beam.
    if start_level <= 1:
        if verbose:
            print(f"[beam] level 1: scoring {len(pool_sorted)} singletons")
        scored = _score_batch([(k,) for k in pool_sorted], workers)
        scored = [(s, t) for (t, s) in scored if s > 0.0]
        scored.sort(reverse=True)
        beam_cur = scored[:beam]
        results[1] = list(beam_cur)
        _checkpoint(ckpt_path, 1, beam_cur, results, pool, sizes_max, beam)
        if verbose and beam_cur:
            print(f"        best singleton S={beam_cur[0][0]:.3f} at {beam_cur[0][1]}")
    else:
        beam_cur = beam_state
        results[start_level - 1] = list(beam_cur)

    # Levels 2..sizes_max: extend each beam tuple with larger offsets.
    for level in range(max(2, start_level), sizes_max + 1):
        t1 = time.time()
        seen = set()
        cands = []
        for _, tpl in beam_cur:
            last = tpl[-1]
            for k in pool_sorted:
                if k <= last:
                    continue
                nt = tpl + (k,)
                if nt not in seen:
                    seen.add(nt)
                    cands.append(nt)
        if not cands:
            if verbose:
                print(f"[beam] level {level}: no extensions, stopping")
            break
        if verbose:
            print(f"[beam] level {level}: scoring {len(cands)} candidates "
                  f"(from {len(beam_cur)} parents)")
        scored = _score_batch(cands, workers)
        scored = [(s, t) for (t, s) in scored if s > 0.0]
        scored.sort(reverse=True)
        beam_cur = scored[:beam]
        results[level] = list(beam_cur)
        _checkpoint(ckpt_path, level, beam_cur, results, pool, sizes_max, beam)
        if verbose and beam_cur:
            print(f"        best {level}-tuple S={beam_cur[0][0]:.3f} "
                  f"at {beam_cur[0][1]}   ({time.time()-t1:.1f}s)")
    return results


def _checkpoint(path, level, beam_cur, results, pool, sizes_max, beam):
    if not path:
        return
    state = {
        "level": level,
        "beam_state": beam_cur,
        "results": results,
        "params": {"P": _P_COUNT,
                   "pool_min": min(pool), "pool_max": max(pool),
                   "pool_size": len(pool), "sizes_max": sizes_max, "beam": beam},
        "saved": time.time(),
    }
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _class_signature(tpl):
    cls = {}
    for k in tpl:
        d = squarefree_part(k)
        cls[d] = cls.get(d, 0) + 1
    parts = []
    for d in sorted(cls, key=lambda x: (abs(x), x)):
        parts.append(f"{d}" + (f"x{cls[d]}" if cls[d] > 1 else ""))
    return ", ".join(parts)


def report(results, top=3):
    print(f"\n{'='*72}\nMAXIMAL-S TUPLES PER SIZE\n{'='*72}")
    for size in sorted(results):
        rows = results[size]
        if not rows:
            continue
        print(f"\nsize {size}:")
        for S, tpl in rows[:top]:
            diam = max(tpl) - min(tpl)
            print(f"  S={S:>12.3f}  diam={diam:>6}  classes=[{_class_signature(tpl)}]")
            print(f"               offsets={list(tpl)}")


# ---------------------------------------------------------------------------
# Self-test: fast scorer must match joint_S_direct on the paper's battery.
# ---------------------------------------------------------------------------
def selftest():
    print(f"{'='*72}\nSELFTEST: fast scorer vs joint_S_direct (paper battery)\n{'='*72}")
    P, K = 2000, 16000
    battery = [
        (-1722,),
        (-1722, -6888),                          # (a, 4a) same class
        (-9588, -6888, -1722),                   # paper triple
        (-9588, -6888, -1722, -398),             # paper top quadruple
        (-2910, -1722, -1592, -1482, -398),      # paper top quintuple
        (-398, 462),                             # paper top pair (mixed sign)
        (4, 18, 100),                            # small / positive
        (-2, -6, -10),
    ]
    pool = sorted(set(k for tpl in battery for k in tpl))
    warm(pool, P, K, workers=1, verbose=False)

    worst = 0.0
    allok = True
    for tpl in battery:
        s_fast = score_tuple(tuple(tpl))
        s_ref = joint_S_direct(list(tpl), P)
        if s_ref == 0.0 and s_fast == 0.0:
            rel, ok = 0.0, True
        elif s_ref > 0 and s_fast > 0:
            rel = abs(s_fast / s_ref - 1.0)
            ok = rel < 1e-9
        else:
            rel, ok = float("nan"), False
        worst = max(worst, 0.0 if math.isnan(rel) else rel)
        allok = allok and ok
        print(f"  {str(list(tpl)):42s} fast={s_fast:14.6f} ref={s_ref:14.6f} "
              f"rel={rel:.2e} {'OK' if ok else 'FAIL'}")
    print(f"\n  worst rel err = {worst:.2e}   "
          f"{'ALL MATCH' if allok else 'MISMATCH — investigate'}")
    return allok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="High-S prime-input q^2+k tuple search")
    ap.add_argument("--selftest", action="store_true",
                    help="verify the fast scorer against joint_S_direct and exit")
    ap.add_argument("--P", type=int, default=2000, help="prime-count truncation P")
    ap.add_argument("--window", type=int, default=10000,
                    help="offset window K (diameter budget); offsets in [-K, K]")
    ap.add_argument("--sizes", type=int, default=5, help="max tuple size to search")
    ap.add_argument("--beam", type=int, default=200, help="beam width")
    ap.add_argument("--workers", type=int, default=1,
                    help="worker processes (fork; use many on a big box)")
    ap.add_argument("--out", type=str, default=None, help="checkpoint/result pickle")
    ap.add_argument("--resume", type=str, default=None,
                    help="resume a run from its checkpoint pickle")
    ap.add_argument("--top", type=int, default=3, help="rows printed per size")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)

    if args.resume:
        with open(args.resume, "rb") as f:
            state = pickle.load(f)
        prm = state["params"]
        K = max(abs(prm["pool_min"]), abs(prm["pool_max"]))
        pool = build_pool(K)
        P = prm.get("P", args.P)          # self-contained: use the checkpoint's P
        warm(pool, P, K, workers=args.workers)
        res = beam_search(pool, prm["sizes_max"], prm["beam"], workers=args.workers,
                          ckpt_path=args.resume, start_level=state["level"] + 1,
                          beam_state=state["beam_state"])
        # merge any earlier-size results that predate the resume point
        for s, rows in state["results"].items():
            res.setdefault(s, rows)
        report(res, top=args.top)
        return

    pool = build_pool(args.window)
    warm(pool, args.P, args.window, workers=args.workers)
    res = beam_search(pool, args.sizes, args.beam, workers=args.workers,
                      ckpt_path=args.out)
    report(res, top=args.top)
    if args.out:
        print(f"\n[done] results + checkpoint in {args.out}")


if __name__ == "__main__":
    main()

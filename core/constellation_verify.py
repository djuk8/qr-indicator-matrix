#!/usr/bin/env python3
"""
constellation_verify.py — turn a high-S q^2+k tuple into a concrete object.

Given an admissible offset tuple T = (k_1, ..., k_t), a WITNESS is a prime q
such that q^2 + k_i is prime for every i. The constellation is then the t+1
primes  q,  q^2+k_1,  ...,  q^2+k_t.  A high prime-input singular series S says
witnesses are dense; this script finds them.

Two things it does:

  VERIFY (default) -- the publishable pair of facts about a tuple:
    (1) the smallest witness q and its full constellation certificate, and
    (2) a finite-sample Bateman-Horn check: over the first N primes q, the
        observed witness rate vs the predicted rate S/N * sum_q prod_i 1/log(q^2+k_i).
        This is exactly the protocol of the paper's Section 4.3 and reproduces
        its numbers (see --selftest).

  HUNT -- scan primes q upward from a chosen start to collect witnesses with
    large q (the record-flavoured use), reporting digit sizes per value.

Primality: gmpy2.is_prime (BPSW + Miller-Rabin) when available, else a
self-contained deterministic-for-small / strong-probable Miller-Rabin fallback.
For the small numbers in VERIFY the result is effectively certain; for HUNT at
large q the values are probable primes, the standard footing for record work.

No OOP. Reuses the verified joint_S_direct from spectral_joint_S.py for S, so S
sits behind the same verification wall as the rest of the toolkit.

USAGE
    python constellation_verify.py --selftest
    python constellation_verify.py --tuple -1722 -1592 -398 462 1848
    python constellation_verify.py --from-pickle q2k_w10k.pkl --size 5 --rank 1
    python constellation_verify.py --tuple -1722 -1592 -398 462 1848 \
                                   --hunt --q-start 1000000 --max-tests 200000
"""

import argparse
import math
import pickle
import sys
import time

from spectral_joint_S import (joint_S_direct, squarefree_part, primes_first_n,
                              tonelli_shanks)
import numpy as np

# --- primality backend -----------------------------------------------------
try:
    import gmpy2
    _HAVE_GMPY2 = True

    def is_prime(n, rounds=25):
        if n < 2:
            return False
        return bool(gmpy2.is_prime(int(n), rounds))

    def next_prime(n):
        return int(gmpy2.next_prime(int(n)))

    def isqrt(n):
        return int(gmpy2.isqrt(int(n)))
except ImportError:                                    # pragma: no cover
    _HAVE_GMPY2 = False
    _SMALL = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]

    def is_prime(n, rounds=25):
        n = int(n)
        if n < 2:
            return False
        for p in _SMALL:
            if n % p == 0:
                return n == p
        d, s = n - 1, 0
        while d % 2 == 0:
            d //= 2
            s += 1
        for a in _SMALL[:rounds]:
            x = pow(a, d, n)
            if x == 1 or x == n - 1:
                continue
            for _ in range(s - 1):
                x = (x * x) % n
                if x == n - 1:
                    break
            else:
                return False
        return True

    def next_prime(n):
        n = int(n) + 1
        if n <= 2:
            return 2
        if n % 2 == 0:
            n += 1
        while not is_prime(n):
            n += 2
        return n

    def isqrt(n):
        return math.isqrt(int(n))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def floor_q(offsets):
    """Smallest q with q^2 + k_i >= 2 for every offset (so each value can be
    a positive prime). Below this, some q^2+k_i <= 1 and can never be prime."""
    need = 2 - min(offsets)            # binding constraint is the most negative k
    if need <= 4:
        return 2
    r = isqrt(need)
    while r * r < need:
        r += 1
    return r


def constellation_values(q, offsets):
    return [q * q + k for k in offsets]


def is_witness(q, offsets, rounds=25):
    """q must itself be prime; every q^2+k_i must be prime; all values >= 2."""
    if not is_prime(q, rounds):
        return False
    for v in constellation_values(q, offsets):
        if v <= 1 or not is_prime(v, rounds):
            return False
    return True


# ---------------------------------------------------------------------------
# VERIFY: smallest witness + Section-4.3 finite-sample BH check
# ---------------------------------------------------------------------------
def verify(offsets, P=10000, sample_primes=2000, rounds=25, verbose=True):
    t = len(offsets)
    if verbose:
        classes = {}
        for k in offsets:
            d = squarefree_part(k)
            classes[d] = classes.get(d, 0) + 1
        sig = ", ".join(f"{d}" + (f"x{c}" if c > 1 else "")
                        for d, c in sorted(classes.items(), key=lambda kv: (abs(kv[0]), kv[0])))
        print(f"{'='*72}\nCONSTELLATION VERIFY  q^2 + k,  k in {list(offsets)}\n{'='*72}")
        print(f"  size t = {t}   classes = [{sig}]   diameter = {max(offsets)-min(offsets)}")

    # admissibility sanity (matches tuple_search's pool rules)
    if any(k & 1 for k in offsets):
        print("  ** WARNING: an offset is ODD -> q^2+k is even for odd q; S = 0.")
    if any(squarefree_part(k) == -1 for k in offsets):
        print("  ** WARNING: an offset is in class d=-1 (k=-m^2) -> reducible; S = 0.")

    t0 = time.time()
    S = joint_S_direct(list(offsets), P)
    if verbose:
        print(f"  prime-input S (P={P}) = {S:.4f}   [{time.time()-t0:.2f}s]")
    if S == 0.0:
        print("  S = 0: this tuple is inadmissible; no witnesses exist. Stopping.")
        return {"S": 0.0, "witnesses": [], "observed": 0,
                "observed_rate": 0.0, "predicted_rate": 0.0}

    primes_q = primes_first_n(sample_primes)
    observed = 0
    pred_sum = 0.0
    witnesses = []
    skipped_subfloor = 0
    for q in primes_q:
        vals = constellation_values(q, offsets)
        if any(v <= 1 for v in vals):        # contributes 0 to both; kept in N
            skipped_subfloor += 1
            continue
        pred_sum += math.prod(1.0 / math.log(v) for v in vals)
        if all(is_prime(v, rounds) for v in vals):
            observed += 1
            witnesses.append(q)

    observed_rate = observed / sample_primes
    predicted_rate = S * pred_sum / sample_primes
    ratio = observed_rate / predicted_rate if predicted_rate > 0 else float("nan")

    if verbose:
        print(f"\n  finite-sample Bateman-Horn check (first {sample_primes} primes q,"
              f" {skipped_subfloor} below floor):")
        print(f"    observed   : {observed}/{sample_primes} = {observed_rate*100:.3f}%")
        print(f"    predicted  : {predicted_rate*100:.3f}%")
        print(f"    obs/pred   : {ratio:.3f}")
        # Poisson sigma on the count, for honest interpretation of the ratio
        exp_count = predicted_rate * sample_primes
        if exp_count > 0:
            sigma = (observed - exp_count) / math.sqrt(exp_count)
            print(f"    deviation  : {sigma:+.2f} sigma (Poisson)")

    if witnesses:
        q0 = witnesses[0]
        if verbose:
            print(f"\n  SMALLEST WITNESS: q = {q0}")
            _print_certificate(q0, offsets, rounds)
            print(f"\n  witnesses among first {sample_primes} primes: {len(witnesses)}")
            print(f"    {witnesses[:20]}{' ...' if len(witnesses) > 20 else ''}")
    else:
        if verbose:
            fl = floor_q(offsets)
            print(f"\n  no witness among the first {sample_primes} primes "
                  f"(floor q >= {fl}). Try --hunt or a larger --sample-primes.")

    return {"S": S, "witnesses": witnesses, "observed": observed,
            "observed_rate": observed_rate, "predicted_rate": predicted_rate,
            "ratio": ratio}


def _print_certificate(q, offsets, rounds=25):
    vals = constellation_values(q, offsets)
    print(f"    q                = {q}  ({'prime' if is_prime(q, rounds) else 'COMPOSITE?!'})")
    for k, v in zip(offsets, vals):
        d = len(str(v))
        print(f"    q^2 + ({k:>7}) = {v}  [{d} digit{'s' if d != 1 else ''}, "
              f"{'prime' if is_prime(v, rounds) else 'COMPOSITE?!'}]")


# ---------------------------------------------------------------------------
# HUNT: scan primes q upward from a start, collect witnesses with large q
# ---------------------------------------------------------------------------
def hunt(offsets, q_start=10**6, max_tests=100000, want=5, rounds=25, verbose=True):
    fl = floor_q(offsets)
    q = next_prime(max(q_start, fl) - 1)
    if verbose:
        print(f"{'='*72}\nHUNT for large witnesses  q^2 + k,  k in {list(offsets)}\n{'='*72}")
        print(f"  starting at q = {q}  (floor {fl}); up to {max_tests} primes, "
              f"want {want} witnesses\n")
    found = []
    tested = 0
    t0 = time.time()
    while tested < max_tests and len(found) < want:
        vals = constellation_values(q, offsets)
        if all(v > 1 and is_prime(v, rounds) for v in vals):
            found.append(q)
            if verbose:
                digits = max(len(str(v)) for v in vals)
                print(f"  witness #{len(found)}: q = {q}   "
                      f"(largest value ~{digits} digits, {time.time()-t0:.1f}s, "
                      f"{tested} primes tested)")
        q = next_prime(q)
        tested += 1
    if verbose:
        if found:
            print(f"\n  largest witness found: q = {found[-1]}")
            _print_certificate(found[-1], offsets, rounds)
        else:
            print(f"  none in {tested} primes from {q_start}.")
        print(f"\n  ({tested} primes tested in {time.time()-t0:.1f}s)")
    return found


# ---------------------------------------------------------------------------
# SIEVED HUNT: skip q whose residue lands in an obstructed class (same roots
# that define omega_p). The sieve is EXACT — it never removes a witness.
# ---------------------------------------------------------------------------
def sieve_upto(bound):
    """All primes <= bound."""
    if bound < 2:
        return []
    s = np.ones(bound + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(bound ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return [int(x) for x in np.nonzero(s)[0]]


def forbidden_residues(offsets, sieve_primes):
    """For each sieve prime p, the q-residues mod p that cannot yield a witness:
      * q ≡ 0           (then q is composite, since q > p),
      * q ≡ ±sqrt(-k_i) (then p | q^2+k_i and the value is composite).
    These ±roots are exactly the residues omega_p_exact collects."""
    forb = {}
    for p in sieve_primes:
        F = {0}
        if p != 2:
            for k in offsets:
                tk = (-int(k)) % p
                if tk == 0:                      # p | k: value ≡ q^2, only q≡0 kills it
                    continue
                if pow(tk, (p - 1) // 2, p) != 1:  # -k a non-residue: no roots
                    continue
                r = tonelli_shanks(tk, p)
                F.add(r)
                F.add((p - r) % p)
        forb[p] = sorted(F)
    return forb


def sieve_window(q_start, length, sieve_primes, forb):
    """Boolean survivors over q in [q_start, q_start+length). alive[j] True means
    q = q_start+j is coprime to all sieve primes and hits no obstructed class."""
    alive = np.ones(length, dtype=bool)
    for p in sieve_primes:
        for f in forb[p]:
            start = (f - q_start) % p
            alive[start::p] = False
    return alive


def hunt_sieved(offsets, q_start=10**9, want=5, sieve_bound=20000,
                window_len=10**7, max_q=None, rounds=25, verbose=True):
    """Find witnesses with large q, sieving out obstructed residues first so
    full primality runs only on survivors."""
    fl = floor_q(offsets)
    q_start = max(q_start, fl + 1)
    if max_q is None:
        max_q = q_start + 100 * window_len
    if q_start <= sieve_bound:
        raise ValueError("q_start must exceed sieve_bound")

    sps = sieve_upto(sieve_bound)
    forb = forbidden_residues(offsets, sps)
    if verbose:
        print(f"{'='*72}\nSIEVED HUNT  q^2 + k,  k in {list(offsets)}\n{'='*72}")
        print(f"  start q = {q_start}   sieve primes <= {sieve_bound} ({len(sps)} primes)"
              f"   window = {window_len}\n")

    found, survivors, full_tests, scanned = [], 0, 0, 0
    q0 = q_start
    t0 = time.time()
    while q0 < max_q and len(found) < want:
        length = int(min(window_len, max_q - q0))
        alive = sieve_window(q0, length, sps, forb)
        idx = np.nonzero(alive)[0]
        survivors += len(idx)
        scanned += length
        for j in idx:
            q = q0 + int(j)
            if not is_prime(q, rounds):
                continue
            vals = constellation_values(q, offsets)
            full_tests += 1
            if all(v > 1 and is_prime(v, rounds) for v in vals):
                found.append(q)
                if verbose:
                    digits = max(len(str(v)) for v in vals)
                    print(f"  witness #{len(found)}: q = {q}   "
                          f"(~{digits} digits, {time.time()-t0:.1f}s, "
                          f"{survivors} survivors of {scanned} integers)")
                if len(found) >= want:
                    break
        q0 += length

    if verbose:
        keep = survivors / scanned if scanned else 0.0
        print(f"\n  scanned {scanned} integers -> {survivors} sieve survivors "
              f"({keep*100:.3f}% kept)  -> {full_tests} full constellation tests")
        if found:
            print(f"  largest witness: q = {found[-1]}")
            _print_certificate(found[-1], offsets, rounds)
        print(f"  ({time.time()-t0:.1f}s total)")
    return found, {"scanned": scanned, "survivors": survivors,
                   "full_tests": full_tests, "seconds": time.time() - t0}


def check_sieve(offsets, q_start=10**6, length=200000, sieve_bound=2000, rounds=25):
    """Correctness + speed: sieved survivors must contain every brute-force
    witness in the range, and the two witness sets must be identical."""
    print(f"{'='*72}\nSIEVE CHECK  vs brute force,  q in [{q_start}, {q_start+length})\n{'='*72}")

    t0 = time.time()
    brute = [q_start + j for j in range(length)
             if is_witness(q_start + j, offsets, rounds)]
    t_brute = time.time() - t0

    sps = sieve_upto(sieve_bound)
    forb = forbidden_residues(offsets, sps)
    t1 = time.time()
    alive = sieve_window(q_start, length, sps, forb)
    idx = np.nonzero(alive)[0]
    sieved = [q_start + int(j) for j in idx
              if is_witness(q_start + int(j), offsets, rounds)]
    t_sieve = time.time() - t1

    same = brute == sieved
    survivors = len(idx)
    print(f"  brute force : {len(brute)} witnesses, tested {length} integers, {t_brute:.2f}s")
    print(f"  sieved      : {len(sieved)} witnesses, tested {survivors} survivors "
          f"({survivors/length*100:.2f}% of range), {t_sieve:.2f}s")
    print(f"  witness sets identical : {'YES' if same else 'NO — BUG'}")
    if t_sieve > 0:
        print(f"  speedup     : {t_brute/t_sieve:.1f}x  "
              f"(full primality calls cut {length}->{survivors}, "
              f"{length/max(1,survivors):.0f}x fewer)")
    return same


# ---------------------------------------------------------------------------
# Load a tuple from a tuple_search.py results pickle
# ---------------------------------------------------------------------------
def load_tuple(path, size, rank):
    with open(path, "rb") as f:
        state = pickle.load(f)
    results = state.get("results", state)
    rows = results[size]
    S, tpl = rows[rank - 1]
    return list(tpl)


# ---------------------------------------------------------------------------
# Selftest: reproduce the paper's Section 4.3 quadruple
# ---------------------------------------------------------------------------
def selftest():
    print(f"{'='*72}\nSELFTEST: reproduce paper Section 4.3 quadruple\n{'='*72}")
    quad = [-9588, -6888, -1722, -398]    # paper top quadruple
    print(f"  tuple {quad}   paper: S=3214.49, obs 87/2000=4.35%, pred 4.44%, "
          f"obs/pred 0.979\n")
    r = verify(quad, P=10000, sample_primes=2000, verbose=True)
    # tolerances: observed is an exact integer count; allow +-2 for backend/MR;
    # S and predicted within a couple percent of the paper's rounded figures.
    ok_S = abs(r["S"] - 3214.49) / 3214.49 < 0.02
    ok_obs = abs(r["observed"] - 87) <= 2
    ok_pred = abs(r["predicted_rate"] * 100 - 4.44) < 0.30
    print(f"\n  check S      : {r['S']:.2f} vs 3214.49   {'OK' if ok_S else 'OFF'}")
    print(f"  check obs    : {r['observed']} vs 87        {'OK' if ok_obs else 'OFF'}")
    print(f"  check pred   : {r['predicted_rate']*100:.2f}% vs 4.44%   {'OK' if ok_pred else 'OFF'}")
    allok = ok_S and ok_obs and ok_pred
    print(f"\n  {'ALL CHECKS PASS' if allok else 'MISMATCH — investigate'}")
    return allok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Verify high-S q^2+k tuples by finding prime constellations")
    ap.add_argument("--selftest", action="store_true",
                    help="reproduce the paper's Section 4.3 quadruple and exit")
    ap.add_argument("--tuple", type=int, nargs="+", default=None,
                    help="offsets k_1 k_2 ... (must be even; no -m^2)")
    ap.add_argument("--from-pickle", type=str, default=None,
                    help="load a tuple from a tuple_search.py results pickle")
    ap.add_argument("--size", type=int, default=5, help="tuple size (with --from-pickle)")
    ap.add_argument("--rank", type=int, default=1, help="rank within size (with --from-pickle)")
    ap.add_argument("--P", type=int, default=10000, help="prime-count truncation for S")
    ap.add_argument("--sample-primes", type=int, default=2000,
                    help="how many primes q to sample for the BH check / smallest witness")
    ap.add_argument("--rounds", type=int, default=25, help="Miller-Rabin rounds")
    ap.add_argument("--hunt", action="store_true", help="hunt large-q witnesses instead")
    ap.add_argument("--no-sieve", action="store_true",
                    help="(hunt) use the naive next_prime scan instead of the sieve")
    ap.add_argument("--check-sieve", action="store_true",
                    help="verify the sieve returns the same witnesses as brute force, and exit")
    ap.add_argument("--q-start", type=int, default=10**6, help="(hunt) starting q")
    ap.add_argument("--max-tests", type=int, default=100000,
                    help="(naive hunt) max primes to test")
    ap.add_argument("--sieve-bound", type=int, default=20000,
                    help="(sieved hunt) sieve with primes up to this bound")
    ap.add_argument("--window-len", type=int, default=10**7,
                    help="(sieved hunt) integers per sieve window")
    ap.add_argument("--length", type=int, default=200000,
                    help="(check-sieve) length of the brute-force comparison range")
    ap.add_argument("--want", type=int, default=5, help="(hunt) how many witnesses to collect")
    args = ap.parse_args()

    if not _HAVE_GMPY2:
        print("[note] gmpy2 not found — using the Python Miller-Rabin fallback "
              "(fine for VERIFY; install gmpy2 for fast HUNT).")

    if args.selftest:
        sys.exit(0 if selftest() else 1)

    if args.from_pickle:
        offsets = load_tuple(args.from_pickle, args.size, args.rank)
        print(f"[loaded] size-{args.size} rank-{args.rank} tuple from "
              f"{args.from_pickle}: {offsets}\n")
    elif args.tuple:
        offsets = args.tuple
    else:
        ap.error("provide --tuple ... or --from-pickle ... (or --selftest)")

    if args.check_sieve:
        ok = check_sieve(offsets, q_start=args.q_start, length=args.length,
                         sieve_bound=args.sieve_bound, rounds=args.rounds)
        sys.exit(0 if ok else 1)

    if args.hunt:
        S = joint_S_direct(list(offsets), args.P)
        print(f"prime-input S (P={args.P}) = {S:.4f}\n")
        if S == 0.0:
            print("S = 0: inadmissible tuple, no witnesses. Stopping.")
            return
        if args.no_sieve:
            hunt(offsets, q_start=args.q_start, max_tests=args.max_tests,
                 want=args.want, rounds=args.rounds)
        else:
            hunt_sieved(offsets, q_start=args.q_start, want=args.want,
                        sieve_bound=args.sieve_bound, window_len=args.window_len,
                        rounds=args.rounds)
    else:
        verify(offsets, P=args.P, sample_primes=args.sample_primes, rounds=args.rounds)


if __name__ == "__main__":
    main()

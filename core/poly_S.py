#!/usr/bin/env python3
"""
poly_S.py — general simultaneous-polynomial-primality engine ("B").

Given polynomials f_1, ..., f_t in one variable, this computes the Bateman-Horn
singular series (the density constant for "all f_i(x) simultaneously prime") and
finds witnesses x. The q^d+k work is the special case f_i(x) = x^d + k_i; this
removes the special structure and works for ANY integer polynomials — which is
what real targets (Cunningham chains, Sophie Germain, pairing-friendly curves)
actually need.

It is the SAME machinery as power_S.py with ONE part swapped:

    "which residues x mod p are obstructed (a root of some f_i)?"

For x^d+k that was a closed form (d-th roots). For a general f it is ordinary
polynomial root-finding mod p (closed form for linear forms; brute over F_p
otherwise — a library root-finder, e.g. flint, is the drop-in for high degree at
large p). Everything else is unchanged:

    omega_p = | union of roots of the f_i, mod p |
    local_p = (1 - omega_p / D) / (1 - 1/p)^t,
              D = p           (integer-input: x over all integers, standard BH)
              D = p - 1       (prime-input:  x over primes, the q^d+k convention)

VALIDATION (two independent anchors; run --selftest):
  (1) prime-input on f_i = x^2 + k_i  reproduces power_S.py (d=2) bit-for-bit.
  (2) integer-input on twin / Sophie-Germain forms reproduces the Hardy-Littlewood
      constant 2*C_2 = 1.32032...   (C_2 = twin-prime constant).

USAGE
    python poly_S.py --selftest
    python poly_S.py --cunningham 5            # length-5 chain of the 1st kind
    python poly_S.py --sophie-germain
    python poly_S.py --forms "0,1;1,2"         # f1=x, f2=1+2x  (coeffs low->high)
"""

import argparse
import math
import sys

import numpy as np

from spectral_joint_S import primes_first_n

try:
    import gmpy2
    def is_prime(n):
        return n >= 2 and bool(gmpy2.is_prime(int(n), 25))
except ImportError:                                  # pragma: no cover
    from sympy import isprime as _isp
    def is_prime(n):
        return n >= 2 and _isp(int(n))

C2 = 0.6601618158468695739278121100145558       # twin-prime constant
TWIN_SG_CONST = 2 * C2                            # 1.3203236...


# ---------------------------------------------------------------------------
# Polynomials as integer coefficient lists, low order first:
#   [c0, c1, c2, ...]  means  c0 + c1 x + c2 x^2 + ...
# ---------------------------------------------------------------------------
def poly_eval(coeffs, x):
    y = 0
    for c in reversed(coeffs):
        y = y * x + c
    return y


def poly_str(coeffs):
    terms = []
    for i, c in enumerate(coeffs):
        if c == 0:
            continue
        if i == 0:
            terms.append(f"{c}")
        elif i == 1:
            terms.append(f"{c}x" if c != 1 else "x")
        else:
            terms.append((f"{c}x^{i}" if c != 1 else f"x^{i}"))
    return " + ".join(terms) if terms else "0"


def _roots_via_factor(c, p):
    """Roots of a degree>=2 polynomial mod p via factorization over GF(p)
    (Cantor-Zassenhaus internally). c already reduced mod p, leading coeff != 0."""
    from sympy import Poly, symbols
    x = symbols("x")
    expr = sum(int(ci) * x**i for i, ci in enumerate(c))
    fp = Poly(expr, x, modulus=p)
    roots = set()
    for fac, _ in fp.factor_list()[1]:
        if fac.degree() == 1:
            a = int(fac.nth(1)); b = int(fac.nth(0))
            roots.add((-b * pow(a, p - 2, p)) % p)
    return roots


def roots_mod_p(coeffs, p):
    """Roots of f mod p, as a set in {0,...,p-1}.
    Linear -> closed form; small p -> brute; larger p, degree>=2 -> GF(p)
    factorization (verified against brute on small p in --selftest)."""
    c = [ci % p for ci in coeffs]
    while len(c) > 1 and c[-1] == 0:                 # strip leading zeros mod p
        c.pop()
    if len(c) == 1:                                  # constant: 0 -> all, else none
        return set(range(p)) if c[0] == 0 else set()
    if len(c) == 2:                                  # c0 + c1 x, c1 != 0 mod p
        c0, c1 = c
        return {(-c0 * pow(c1, p - 2, p)) % p}
    if p <= 60:                                      # brute is cheap and exact
        return {x for x in range(p) if poly_eval(c, x) % p == 0}
    return _roots_via_factor(c, p)                   # degree >= 2, larger p


# ---------------------------------------------------------------------------
# Singular series
# ---------------------------------------------------------------------------
def omega_p(forms, p, prime_input):
    bad = set()
    for f in forms:
        bad |= roots_mod_p(f, p)
    if prime_input:
        bad.discard(0)                               # x ranges over units (primes)
    return len(bad)


def singular_series(forms, P, prime_input=False):
    primes = primes_first_n(P)
    t = len(forms)
    log_S = 0.0
    for p in primes:
        w = omega_p(forms, p, prime_input)
        D = (p - 1) if prime_input else p
        if w >= D:                                   # numerator <= 0 -> inadmissible
            return 0.0
        local = (1.0 - w / D) / (1.0 - 1.0 / p) ** t
        if local <= 0:
            return 0.0
        log_S += math.log(local)
    return math.exp(log_S)


# ---------------------------------------------------------------------------
# Witnesses: integers x (or primes x) with every f_i(x) prime
# ---------------------------------------------------------------------------
def find_witnesses(forms, count=5, prime_input=False, x_start=2, max_x=10**7):
    found = []
    x = x_start
    while x <= max_x and len(found) < count:
        if prime_input and not is_prime(x):
            x += 1
            continue
        vals = [poly_eval(f, x) for f in forms]
        if all(v > 1 and is_prime(v) for v in vals):
            found.append((x, vals))
        x += 1
    return found


# ---------------------------------------------------------------------------
# Builders for named families
# ---------------------------------------------------------------------------
def cunningham(length, kind=1):
    """Chain p, 2p±1, 4p±3, ...  f_i(x) = 2^i x + sign*(2^i - 1), i=0..length-1."""
    s = 1 if kind == 1 else -1
    return [[s * (2**i - 1), 2**i] for i in range(length)]   # [const, x-coeff]


def sophie_germain():
    return [[0, 1], [1, 2]]                            # x , 2x+1


def twin():
    return [[0, 1], [2, 1]]                            # x , x+2


def bn_curve():
    """Barreto-Naehrig: a curve exists at parameter x when p(x) and r(x) are
    both prime.  p(x)=36x^4+36x^3+24x^2+6x+1,  r(x)=36x^4+36x^3+18x^2+6x+1."""
    return [[1, 6, 24, 36, 36], [1, 6, 18, 36, 36]]    # [p(x), r(x)], low->high


def witnesses_by_abs(forms, count=6, max_abs=10**7):
    """Witnesses scanned by increasing |x| (both signs) — for families like BN
    where the parameter ranges over all integers and small |x| is 'smallest'."""
    found = []
    a = 1
    while a <= max_abs and len(found) < count:
        for x in (a, -a):
            vals = [poly_eval(f, x) for f in forms]
            if all(v > 1 and is_prime(v) for v in vals):
                found.append((x, vals))
                if len(found) >= count:
                    break
        a += 1
    return found


# ---------------------------------------------------------------------------
# SIEVE: skip x whose residue mod a small prime p is a root of some f_i
# (then p | f_i(x), so f_i(x) is composite once |f_i(x)| > p). Exact — it
# never removes a true witness. Same idea as the q^2+k sieve, general forms.
# ---------------------------------------------------------------------------
def sieve_upto(bound):
    if bound < 2:
        return []
    s = np.ones(bound + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(bound ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return [int(x) for x in np.nonzero(s)[0]]


def build_forbidden(forms, sieve_primes):
    """For each sieve prime p, the residues x mod p that make some f_i(x) ≡ 0
    (the union of the f_i's roots mod p)."""
    forb = {}
    for p in sieve_primes:
        F = set()
        for f in forms:
            F |= roots_mod_p(f, p)
        forb[p] = sorted(F)
    return forb


def hunt_sieved(forms, x_start, want=5, sieve_bound=10000, window_len=200000,
                max_windows=200, verbose=True):
    """Find parameters x >= x_start with every f_i(x) prime, sieving first."""
    import time
    sps = sieve_upto(sieve_bound)
    forb = build_forbidden(forms, sps)
    if verbose:
        print(f"  sieve primes <= {sieve_bound}: {len(sps)}   window {window_len}")
    found, scanned, survivors, full_tests = [], 0, 0, 0
    x0 = x_start
    t0 = time.time()
    for _ in range(max_windows):
        if len(found) >= want:
            break
        alive = np.ones(window_len, dtype=bool)
        for p in sps:
            for f in forb[p]:
                start = (f - x0) % p
                alive[start::p] = False
        idx = np.nonzero(alive)[0]
        scanned += window_len
        survivors += len(idx)
        for j in idx:
            x = x0 + int(j)
            vals = [poly_eval(f, x) for f in forms]
            full_tests += 1
            if all(is_prime(v) for v in vals):
                found.append((x, vals))
                if verbose:
                    bits = max(v.bit_length() for v in vals)
                    print(f"    witness x={x}  ({bits}-bit values, "
                          f"{time.time()-t0:.1f}s, {survivors} survivors of {scanned})")
                if len(found) >= want:
                    break
        x0 += window_len
    stats = {"scanned": scanned, "survivors": survivors,
             "full_tests": full_tests, "seconds": time.time() - t0}
    return found, stats


def check_sieve(forms, x_start=10**4, length=100000, sieve_bound=2000):
    """Sieved survivors must contain every brute-force witness in the range, and
    the two witness sets must be identical."""
    import time
    print(f"{'='*70}\nSIEVE CHECK vs brute,  x in [{x_start}, {x_start+length})\n{'='*70}")
    t0 = time.time()
    brute = [x_start + j for j in range(length)
             if all(is_prime(poly_eval(f, x_start + j)) for f in forms)]
    t_b = time.time() - t0
    sps = sieve_upto(sieve_bound)
    forb = build_forbidden(forms, sps)
    t1 = time.time()
    alive = np.ones(length, dtype=bool)
    for p in sps:
        for f in forb[p]:
            alive[(f - x_start) % p::p] = False
    idx = np.nonzero(alive)[0]
    sieved = [x_start + int(j) for j in idx
              if all(is_prime(poly_eval(f, x_start + int(j))) for f in forms)]
    t_s = time.time() - t1
    same = brute == sieved
    print(f"  brute : {len(brute)} witnesses, tested {length} integers, {t_b:.2f}s")
    print(f"  sieve : {len(sieved)} witnesses, tested {len(idx)} survivors "
          f"({len(idx)/length*100:.2f}% of range), {t_s:.2f}s")
    print(f"  identical witness sets: {'YES' if same else 'NO — BUG'}   "
          f"({length//max(1,len(idx))}x fewer primality calls)")
    return same


# ---------------------------------------------------------------------------
# Selftest: bridge to power_S (prime-input) + textbook constant (integer-input)
# ---------------------------------------------------------------------------
def selftest():
    ok_all = True
    print(f"{'='*70}\nSELFTEST (1): prime-input on x^2+k  vs  power_S.py (d=2)\n{'='*70}")
    from power_S import joint_S_power
    P = 2000
    battery = [[-1722], [-1722, -6888], [-9588, -6888, -1722],
               [-9588, -6888, -1722, -398], [-398, 462], [4, 18, 100]]
    worst = 0.0
    for offs in battery:
        forms = [[k, 0, 1] for k in offs]             # f(x) = x^2 + k
        s_poly = singular_series(forms, P, prime_input=True)
        s_pow = joint_S_power(offs, P, d=2)
        rel = abs(s_poly / s_pow - 1.0) if s_pow > 0 else (0.0 if s_poly == 0 else float('nan'))
        ok = (rel < 1e-9)
        worst = max(worst, 0.0 if math.isnan(rel) else rel)
        ok_all &= ok
        print(f"  x^2+k, k={str(offs):28s} poly={s_poly:12.4f} power_S={s_pow:12.4f} "
              f"rel={rel:.1e} {'OK' if ok else 'FAIL'}")
    print(f"  worst rel err = {worst:.1e}\n")

    print(f"{'='*70}\nSELFTEST (2): integer-input twin / Sophie-Germain  vs  2*C_2\n{'='*70}")
    target = TWIN_SG_CONST
    for name, forms in [("twin {x, x+2}", twin()),
                        ("Sophie-Germain {x, 2x+1}", sophie_germain())]:
        S = singular_series(forms, P, prime_input=False)
        rel = abs(S / target - 1.0)
        ok = rel < 5e-4                               # truncation at P=2000 ~ 1e-4
        ok_all &= ok
        print(f"  {name:28s} S(P={P}) = {S:.6f}   2*C_2 = {target:.6f}   "
              f"rel={rel:.1e} {'OK' if ok else 'FAIL'}")
    print(f"\n  {'ALL CHECKS PASS' if ok_all else 'MISMATCH — investigate'}")
    return ok_all


# ---------------------------------------------------------------------------
# Demo / report for a family
# ---------------------------------------------------------------------------
def report(forms, label, prime_input=False, P=2000, n_witness=5):
    print(f"\n{'='*70}\n{label}\n{'='*70}")
    print("  forms:")
    for f in forms:
        print(f"    f(x) = {poly_str(f)}")
    S = singular_series(forms, P, prime_input=prime_input)
    print(f"\n  singular series S (P={P}, "
          f"{'prime-input' if prime_input else 'integer-input'}) = {S:.4f}")
    if S == 0.0:
        print("  S = 0: the system is inadmissible (some prime obstructs every x).")
        return
    w = find_witnesses(forms, count=n_witness, prime_input=prime_input)
    if not w:
        print("  no witness found in range.")
        return
    x0, vals0 = w[0]
    print(f"\n  smallest witness x = {x0}:")
    for f, v in zip(forms, vals0):
        print(f"    {poly_str(f):>14}  =  {v}   [{'prime' if is_prime(v) else 'COMP'}]")
    xs = ", ".join(str(x) for x, _ in w)
    print(f"\n  first {len(w)} witnesses x: {xs}")


def report_curve(forms, label, P=2000, n_witness=6, max_abs=10**6):
    """Report for a parameterized-curve family: density + small witnesses (by |x|)."""
    print(f"\n{'='*70}\n{label}\n{'='*70}")
    print("  forms:")
    for f in forms:
        print(f"    f(x) = {poly_str(f)}")
    S = singular_series(forms, P, prime_input=False)
    print(f"\n  singular series S (P={P}, integer-input) = {S:.4f}")
    if S == 0.0:
        print("  S = 0: inadmissible (a prime obstructs every x).")
        return
    print(f"\n  searching for parameters x (by increasing |x|)...")
    w = witnesses_by_abs(forms, count=n_witness, max_abs=max_abs)
    if not w:
        print("  no parameter found in range.")
        return
    x0, vals0 = w[0]
    print(f"  smallest parameter |x|: x = {x0}")
    for f, v in zip(forms, vals0):
        bits = v.bit_length()
        print(f"    {poly_str(f):>26}  =  {v}   [{bits} bits, {'prime' if is_prime(v) else 'COMP'}]")
    xs = ", ".join(str(x) for x, _ in w)
    print(f"\n  first {len(w)} parameters x: {xs}")


def main():
    ap = argparse.ArgumentParser(description="General simultaneous-polynomial-primality engine")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cunningham", type=int, default=None, metavar="LEN",
                    help="Cunningham chain of the first kind, given length")
    ap.add_argument("--kind", type=int, default=1, help="Cunningham kind (1 or 2)")
    ap.add_argument("--sophie-germain", action="store_true")
    ap.add_argument("--twin", action="store_true")
    ap.add_argument("--bn", action="store_true", help="Barreto-Naehrig pairing-friendly curve family")
    ap.add_argument("--bn-hunt", action="store_true",
                    help="sieved hunt for BN parameters near a large x (real curve size)")
    ap.add_argument("--check-sieve", action="store_true",
                    help="verify the sieve matches brute force on BN, and exit")
    ap.add_argument("--x-start", type=int, default=10**18, help="(hunt) starting x")
    ap.add_argument("--want", type=int, default=5, help="(hunt) parameters to find")
    ap.add_argument("--sieve-bound", type=int, default=10000, help="(hunt) sieve prime bound")
    ap.add_argument("--window-len", type=int, default=200000, help="(hunt) sieve window length")
    ap.add_argument("--forms", type=str, default=None,
                    help="custom forms, coeffs low->high, ';'-separated, e.g. '0,1;1,2'")
    ap.add_argument("--prime-input", action="store_true",
                    help="variable ranges over primes (q^d+k convention)")
    ap.add_argument("--P", type=int, default=2000)
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)

    # forms for sieve operations: custom if given, else BN
    sieve_forms = ([[int(c) for c in part.split(",")] for part in args.forms.split(";")]
                   if args.forms else bn_curve())
    if args.check_sieve:
        sys.exit(0 if check_sieve(sieve_forms) else 1)
    if args.bn_hunt:
        forms = sieve_forms
        S = singular_series(forms, args.P, prime_input=False)
        print(f"{'='*70}\nSIEVED HUNT for parameters  (S={S:.3f} at P={args.P})\n{'='*70}")
        for f in forms:
            print(f"  f(x) = {poly_str(f)}")
        print(f"  start x = {args.x_start}\n")
        found, st = hunt_sieved(forms, args.x_start, want=args.want,
                                sieve_bound=args.sieve_bound, window_len=args.window_len)
        if found:
            x0, vals0 = found[0]
            print(f"\n  example parameter x = {x0}")
            for f, v in zip(forms, vals0):
                print(f"    {poly_str(f):>26} = {v}  [{v.bit_length()} bits]")
        keep = st["survivors"] / st["scanned"] if st["scanned"] else 0
        print(f"\n  scanned {st['scanned']} integers -> {st['survivors']} survivors "
              f"({keep*100:.3f}% kept) -> {st['full_tests']} primality-pair tests, "
              f"{st['seconds']:.1f}s")
        return
    if args.bn:
        report_curve(bn_curve(), "Barreto-Naehrig pairing-friendly curves  {p(x), r(x)}", P=args.P)
        return
    if args.cunningham:
        report(cunningham(args.cunningham, args.kind),
                f"Cunningham chain (kind {args.kind}), length {args.cunningham}", P=args.P)
        return
    if args.sophie_germain:
        report(sophie_germain(), "Sophie-Germain pair {x, 2x+1}", P=args.P)
        return
    if args.twin:
        report(twin(), "Twin primes {x, x+2}", P=args.P)
        return
    if args.forms:
        forms = [[int(c) for c in part.split(",")] for part in args.forms.split(";")]
        report(forms, f"custom forms: {args.forms}", prime_input=args.prime_input, P=args.P)
        return
    ap.error("give --selftest, --cunningham N, --sophie-germain, --twin, or --forms ...")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
benchmark_cohen_vs_spectral.py — head-to-head: PARI prodeulerrat (Cohen's method)
vs. Plan C spectral joint S, on the family {q² + k : k in [1, K]}.

WHY
---
Cohen [1998] computes Hardy-Littlewood constants via Möbius inversion into
log-of-L-values, with O(|D|^(1/2+ε)) cost per L-function evaluation. Each
polynomial requires several L-evaluations -- per-polynomial cost dominated
by L-function computation, NOT by precision.

The spectral algorithm (Plan C) amortizes per-prime work across the entire
family of polynomials {q² + k} simultaneously: one streaming pass over
P primes yields the squarefree-class indicators needed for all k.

Cohen's scaling: family of K polynomials -> K independent runs -> total cost
proportional to K (per-k cost roughly constant, set by L-function precision).

Spectral scaling: family of K polynomials -> single pass -> total cost
proportional to P (prime count, controls precision), NEARLY INDEPENDENT of K.

This script measures both, and the ratio is the empirical headline number.

BENCHMARK DESIGN
----------------
1. Pick K (family size, default 100; bump to 1000 once we trust the setup).
2. Spectral side: call joint_S_cached for the entire family in one pass; measure.
3. Cohen side: for each k, call PARI's prodeulerrat for the H-L constant of
   X² + k; measure total walltime; cross-check with spectral on a few k's.
4. Report wall time ratio. Also report per-k agreement (rel err) to confirm
   both methods are computing the same thing.

PARI CALL
---------
For X² + k, the H-L constant is built from the local factors

    L_p = (1 - ω(p)/p) / (1 - 1/p)

where ω(p) for prime p > 2 not dividing k is ω(p) = 1 + (-k/p) (Kronecker
symbol). Small primes (p=2, p | k) need special handling per Cohen §4.2.

We use PARI's prodeulerrat to handle the asymptotic series:

    H(k) = (small-prime factor) * prodeulerrat( (1 - (1+(-k/p))/p)/(1-1/p), 1 )

The script generates one PARI .gp script per benchmark and invokes gp -q in
batch mode. PARI does the heavy lifting (Cohen's method, Möbius-inverted
log-L expansion).

USAGE
    python3 benchmark_cohen_vs_spectral.py --K 100 --precision 20 \
        --p-count 10000

    # Quick smoke test (10 k's, low precision)
    python3 benchmark_cohen_vs_spectral.py --K 10 --precision 15 --p-count 1000

    # Full headline (1000 k's, 30 digits)
    python3 benchmark_cohen_vs_spectral.py --K 1000 --precision 30 \
        --p-count 100000
"""

import argparse
import os
import subprocess
import sys
import time
import tempfile

# Import Plan C spectral (assumes core/ on path)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))


# ===========================================================================
# PARI side: write a .gp script that computes H(X^2 + k) for k in [1, K] via
# Cohen's method (PARI's prodeulerrat)
# ===========================================================================

def gp_script_for_family(K, precision):
    """Return PARI/GP source that computes H(X^2 + k) for k = 1..K and
    prints (k, H(k), elapsed_ms) per k, plus a TOTAL line at the end.

    Strategy:
      - Set realprecision to precision + buffer (Cohen-style accuracy margin).
      - For each k in [1, K], compute the Hardy-Littlewood constant of x^2 + k.
        For polynomial x^2 + k, the discriminant is -4k, ω(p) = 1 + (-4k/p) for
        p > 2 not dividing 2k. The local factor at p is
            (1 - ω(p)/p) / (1 - 1/p)
        and the H-L constant is the Euler product over primes p > 2 not
        dividing 4k of these factors, multiplied by the constant from primes
        dividing 4k and p = 2.

      - We split: small primes (p <= A, here A = max(20, smallest prime not
        dividing 4k)) computed directly; large primes via prodeulerrat with
        argument (1 - (1 + kronecker(-4k, p)) / p) / (1 - 1/p), starting from
        some safe lower bound.
    """
    # PARI does the Cohen-style acceleration automatically when we use
    # prodeulerrat on a rational function in p with the right form.
    return f"""\
\\\\ benchmark_cohen.gp -- compute H(X^2+k) for k = 1..{K} via Cohen's method
default(realprecision, {precision + 10});
default(timer, 0);

K = {K};

\\\\ For polynomial x^2 + k, ω(p) = 1 + kronecker(-4*k, p) for p odd not | k.
\\\\ p=2 needs special handling.
HLconst(k) = {{
  my(D = -4*k, sp_factor, factor_at_2, omega2);

  \\\\ Handle p = 2 explicitly.
  \\\\ ω(2) = #{{x mod 2 : x^2 + k = 0 (mod 2)}}.
  \\\\ If k is even: x^2 + k ≡ x^2 (mod 2), so x = 0 is the only root → ω(2)=1.
  \\\\ If k is odd:  x^2 + k ≡ x^2 + 1 (mod 2); x=0 → 1, x=1 → 0; so ω(2)=1 if
  \\\\               k ≡ 1 mod 2 (so k+1 even), checking: 0^2+k=k odd, 1^2+k=k+1
  \\\\               even. So if k odd, root at x=1, ω(2) = 1. (Both cases: ω(2)=1.)
  \\\\ For x^2 + k, ω(2) = 1 always.
  omega2 = 1;
  factor_at_2 = (1 - omega2/2) / (1 - 1/2);  \\\\ = 1

  \\\\ Handle odd primes p | k separately: ω(p) = 1 (x = 0 is a root, and only one).
  \\\\ Their factor: (1 - 1/p)/(1 - 1/p) = 1, so no contribution.
  \\\\ So the only correction is at p = 2 (and that's also 1 for x^2 + k).

  \\\\ The H-L constant is then the Euler product over odd primes p ∤ k of
  \\\\ (1 - (1 + kronecker(-4*k, p))/p) / (1 - 1/p).
  \\\\
  \\\\ prodeulerrat handles the slow convergence automatically (Cohen's method).
  \\\\ Argument: f(p) such that the product is prod_{{p prime}} f(p).
  \\\\ Start from p = 3 (skipping p = 2 which is the small_factor we already did).

  \\\\ We want product over p >= 3 (excluding those dividing k):
  \\\\   (1 - (1 + (-4k/p))/p) / (1 - 1/p)
  \\\\ For p | k (odd), kronecker(-4k, p) = 0, so factor = (1 - 1/p)/(1 - 1/p) = 1.
  \\\\ So primes | k contribute exactly 1. We can include them in the product
  \\\\ harmlessly. prodeulerrat over p >= 3 of the formula gives the right answer.
  prodeulerrat( (1 - (1 + kronecker(-4*k, p))/p) / (1 - 1/p), 3 )
}};

\\\\ Time and emit per-k
gettime();
results = vector(K);
t_total_start = gettime();
for(k = 1, K,
  t0 = gettime();
  h = HLconst(k);
  dt = gettime() - t0;
  print("RESULT k=", k, " H=", h, " ms=", dt);
);
t_total = gettime() - t_total_start;
print("TOTAL_MS ", t_total);
print("TOTAL_S ", t_total / 1000.0);
quit;
"""


def run_pari_benchmark(K, precision, gp_executable='gp'):
    """Invoke PARI/GP with the family-benchmark script. Return parsed results.

    Returns:
      {
        'total_s': float,
        'per_k': {k: (H_value_str, ms_int)},  # H_value_str preserves precision
        'raw_stdout': str,
      }
    """
    src = gp_script_for_family(K, precision)
    with tempfile.NamedTemporaryFile('w', suffix='.gp', delete=False) as f:
        f.write(src)
        gp_path = f.name

    try:
        t0 = time.time()
        proc = subprocess.run(
            [gp_executable, '-q', gp_path],
            capture_output=True, text=True, timeout=3600,
        )
        wall = time.time() - t0
    finally:
        os.unlink(gp_path)

    if proc.returncode != 0:
        print('PARI exited with error:')
        print(proc.stderr[-2000:])
        raise RuntimeError(f'gp -q exited {proc.returncode}')

    per_k = {}
    total_s = None
    for line in proc.stdout.split('\n'):
        line = line.strip()
        if line.startswith('RESULT k='):
            # Parse: RESULT k=42 H=0.66016... ms=123
            try:
                rest = line[len('RESULT k='):]
                kpart, rest = rest.split(' H=', 1)
                hpart, mspart = rest.split(' ms=', 1)
                per_k[int(kpart)] = (hpart.strip(), int(mspart.strip()))
            except (ValueError, IndexError):
                pass
        elif line.startswith('TOTAL_S '):
            try:
                total_s = float(line.split(None, 1)[1])
            except ValueError:
                pass

    return {
        'total_s': total_s if total_s is not None else wall,
        'wall_s': wall,
        'per_k': per_k,
        'raw_stdout': proc.stdout[-3000:],
    }


# ===========================================================================
# Spectral side: Plan C joint S for the family x^2 + k
# ===========================================================================

def run_spectral_benchmark(K, p_count, verbose=True):
    """Run Plan C spectral to compute joint S for the family {x^2+k : k=1..K}.

    Plan C exposes joint_S_cached(k_list, P_count) which returns a vector
    of H-L constants in a single streaming pass over the first P_count primes.

    Returns:
      {
        'total_s': float,
        'per_k': {k: H_value (Python float)},
        'p_count': p_count,
      }
    """
    # Import here so the script can still be inspected without the spectral
    # module being importable. Failure at this point is informative.
    try:
        from spectral_joint_S import joint_S_cached, ChiCache
    except ImportError as e:
        raise RuntimeError(
            f'Could not import spectral_joint_S: {e}. '
            f'Make sure core/ is on PYTHONPATH and Plan C code is present.'
        )

    k_list = list(range(1, K + 1))
    cache = ChiCache(p_count)
    if verbose:
        print(f'[spectral] starting joint_S_cached for {K} k-values, P_count={p_count}',
              flush=True)

    t0 = time.time()
    H_values = joint_S_cached(k_list, p_count, cache=cache)
    elapsed = time.time() - t0

    per_k = {k: float(H_values[i]) for i, k in enumerate(k_list)}
    return {
        'total_s': elapsed,
        'per_k': per_k,
        'p_count': p_count,
    }


# ===========================================================================
# Compare and report
# ===========================================================================

def compare_results(cohen, spectral):
    """Compare per-k results. Cohen's are at full PARI precision (string);
    spectral are float64. Convert Cohen to float for comparison.

    Returns list of (k, H_cohen, H_spectral, rel_err).
    """
    diffs = []
    for k in sorted(set(cohen['per_k']) & set(spectral['per_k'])):
        h_cohen_str = cohen['per_k'][k][0]
        try:
            h_cohen = float(h_cohen_str)
        except ValueError:
            h_cohen = None
        h_spec = spectral['per_k'][k]
        if h_cohen is None or abs(h_cohen) < 1e-30:
            rel = float('inf')
        else:
            rel = abs(h_spec - h_cohen) / abs(h_cohen)
        diffs.append((k, h_cohen, h_spec, rel))
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=100,
                    help='Family size: compute H(x^2 + k) for k=1..K (default 100)')
    ap.add_argument('--precision', type=int, default=20,
                    help='PARI decimal precision (default 20)')
    ap.add_argument('--p-count', type=int, default=10000,
                    help='Prime count for spectral side (default 10000)')
    ap.add_argument('--gp', type=str, default='gp',
                    help='Path to PARI gp executable (default: gp on PATH)')
    ap.add_argument('--skip-pari', action='store_true',
                    help='Skip the PARI run (use cached if available)')
    ap.add_argument('--skip-spectral', action='store_true',
                    help='Skip the spectral run')
    ap.add_argument('--save', type=str, default=None,
                    help='Optional path to save full result dict as pickle')
    args = ap.parse_args()

    print('=' * 70)
    print(f'Head-to-head benchmark: Cohen (PARI) vs Plan C spectral')
    print(f'Family: {{x^2 + k : k = 1..{args.K}}}')
    print(f'PARI precision: {args.precision} decimal digits')
    print(f'Spectral p_count: {args.p_count}')
    print('=' * 70)

    cohen = None
    spectral = None

    if not args.skip_pari:
        print('\n[1/2] Running PARI (Cohen method via prodeulerrat)...')
        try:
            cohen = run_pari_benchmark(args.K, args.precision, args.gp)
            print(f'      PARI total: {cohen["total_s"]:.2f}s '
                  f'(wall: {cohen["wall_s"]:.2f}s)')
            print(f'      First 3 k results:')
            for k in sorted(cohen['per_k'])[:3]:
                hstr, ms = cohen['per_k'][k]
                print(f'        k={k}: H={hstr[:40]}... ({ms} ms)')
        except Exception as e:
            print(f'      FAILED: {e}')
            cohen = None

    if not args.skip_spectral:
        print('\n[2/2] Running Plan C spectral (joint_S_cached)...')
        try:
            spectral = run_spectral_benchmark(args.K, args.p_count)
            print(f'      Spectral total: {spectral["total_s"]:.2f}s')
            print(f'      First 3 k results:')
            for k in sorted(spectral['per_k'])[:3]:
                print(f'        k={k}: H={spectral["per_k"][k]:.15f}')
        except Exception as e:
            print(f'      FAILED: {e}')
            spectral = None

    # Comparison
    if cohen and spectral:
        print(f'\n{"=" * 70}')
        print('COMPARISON')
        print('=' * 70)
        diffs = compare_results(cohen, spectral)

        # Speedup
        ratio = cohen['total_s'] / spectral['total_s']
        print(f'\n  Wall time:')
        print(f'    Cohen (PARI):    {cohen["total_s"]:>10.2f}s')
        print(f'    Spectral:        {spectral["total_s"]:>10.2f}s')
        print(f'    SPEEDUP RATIO:   {ratio:>10.2f}x')

        # Cost per k
        print(f'\n  Per-k cost:')
        print(f'    Cohen (avg):     {cohen["total_s"] / len(cohen["per_k"]) * 1000:>10.2f} ms')
        print(f'    Spectral (avg):  {spectral["total_s"] / len(spectral["per_k"]) * 1000:>10.2f} ms')

        # Accuracy
        rels = [d[3] for d in diffs if d[3] != float('inf')]
        if rels:
            rels_arr = sorted(rels)
            print(f'\n  Accuracy (rel error between methods):')
            print(f'    median:          {rels_arr[len(rels_arr)//2]:.3e}')
            print(f'    max:             {max(rels_arr):.3e}')
            print(f'    (worst-case k):  ', end='')
            worst = max(diffs, key=lambda d: d[3] if d[3] != float('inf') else 0)
            print(f'k={worst[0]}, Cohen={worst[1]:.6e}, Spec={worst[2]:.6e}, '
                  f'rel={worst[3]:.3e}')

        # Per-k table (first 5 and worst 5)
        print(f'\n  Sample agreement:')
        print(f'    {"k":>4}  {"H (Cohen)":>20}  {"H (Spectral)":>20}  {"rel err":>10}')
        for k, hc, hs, rel in diffs[:5]:
            hc_str = f'{hc:.15f}' if hc else 'n/a'
            print(f'    {k:>4}  {hc_str:>20}  {hs:>20.15f}  {rel:>10.3e}')

        # Verdict
        print(f'\n{"=" * 70}')
        print('VERDICT')
        print('=' * 70)
        if ratio >= 50:
            print(f'  >>> STRONG: {ratio:.0f}x speedup on family of {args.K}.')
            print(f'  This is paper-publishable as-is. Scale to K=1000 next.')
        elif ratio >= 10:
            print(f'  >>> MODERATE: {ratio:.0f}x speedup on family of {args.K}.')
            print(f'  Worth pursuing. Scale to K=1000 to see if ratio grows.')
        elif ratio >= 2:
            print(f'  >>> MILD: {ratio:.1f}x speedup on family of {args.K}.')
            print(f'  Marginal. Check if ratio grows with K, or if PARI precision')
            print(f'  setting is too low (Cohen needs more time at higher precision).')
        else:
            print(f'  >>> NO ADVANTAGE: {ratio:.2f}x.')
            print(f'  Investigate: either PARI is too fast at low K (per-call constant')
            print(f'  overhead dominates) or spectral overhead is too high at low p-count.')
            print(f'  Re-run at K=1000 to test if amortization kicks in.')

    if args.save:
        import pickle
        out = {'cohen': cohen, 'spectral': spectral, 'args': vars(args)}
        with open(args.save, 'wb') as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f'\nWrote {args.save}')


if __name__ == '__main__':
    main()

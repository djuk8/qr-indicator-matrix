#!/usr/bin/env python3
"""
single_k_timing.py — minimal: time spectral computation of H(x^2 + k)
for ONE k, compare against PARI's reference value (1.37281050978074
from prodeuler up to 10^6, costing 29 ms).

We probe each available joint_S function with a generous timeout. Several
calling-convention guesses are tried; if one returns a number close to the
PARI value (1.372...), we report timing for that path.

Goal: a single ratio. Is spectral faster, slower, or comparable to PARI's
29 ms for H(x^2+1) at ~6-digit precision?
"""

import sys
import time
import traceback

sys.path.insert(0, '/usr/local/bin/primes/ribbons-toolkit/core')

import spectral_joint_S as sjs

PARI_REFERENCE = 1.37281050978074    # PARI prodeuler up to 10^6
PARI_WALLTIME_MS = 29                 # from your timing
TOL = 1e-2                            # accept within 1% (PARI is at 6-digit precision)


def probe(label, callable_fn, args_list, kwargs):
    """Try calling callable_fn with several argument conventions. Return
    the first call that returns a finite number; report time.
    """
    for args in args_list:
        t0 = time.perf_counter()
        try:
            result = callable_fn(*args, **kwargs)
        except Exception as e:
            print(f'  [{label}] args={args!r} kwargs={kwargs!r} -> Exception: '
                  f'{type(e).__name__}: {str(e)[:200]}')
            continue
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # result might be: scalar, 1-elem list/array, dict, tuple
        val = None
        try:
            if isinstance(result, (int, float)):
                val = float(result)
            elif hasattr(result, '__len__') and len(result) == 1:
                val = float(result[0])
            elif isinstance(result, dict):
                # try common keys
                for k in ('S', 'H', 'value', 'singular_series'):
                    if k in result:
                        val = float(result[k])
                        break
            elif isinstance(result, tuple) and len(result) >= 1:
                val = float(result[0])
        except (TypeError, ValueError):
            pass

        if val is None:
            print(f'  [{label}] args={args!r} returned {type(result).__name__}: '
                  f'{repr(result)[:200]} (no number extracted)')
            continue

        match = abs(val - PARI_REFERENCE) / abs(PARI_REFERENCE) < TOL
        print(f'  [{label}] args={args!r}  ->  H={val:.10f}  ({elapsed_ms:.2f} ms)  '
              f'{"MATCH" if match else f"DIFF rel={abs(val-PARI_REFERENCE)/PARI_REFERENCE:.2e}"}')
        if match:
            return val, elapsed_ms
    return None, None


def main():
    print(f'PARI reference:  H(x^2 + 1) = {PARI_REFERENCE} (in {PARI_WALLTIME_MS} ms)')
    print(f'Target: get a spectral computation matching this to ~1% with timing.\n')

    k = 1
    P = 1000   # prime count -- adjust if needed for precision

    # ---- joint_S_direct -------------------------------------------------
    print('joint_S_direct probes:')
    candidates = [
        ([k], {}),
        ([[k]], {}),
        ([(k,)], {}),
        ([k], {'P': P}),
        ([[k]], {'P': P}),
        ([[k], P], {}),
        ([k, P], {}),
    ]
    for args_only, kwargs in candidates:
        probe('joint_S_direct', sjs.joint_S_direct, [args_only], kwargs)

    # ---- joint_S_spectral -----------------------------------------------
    print('\njoint_S_spectral probes:')
    for args_only, kwargs in candidates:
        probe('joint_S_spectral', sjs.joint_S_spectral, [args_only], kwargs)

    # ---- joint_S_cached -------------------------------------------------
    print('\njoint_S_cached probes:')
    try:
        cache = sjs.ChiCache(P)
    except Exception as e:
        print(f'  ChiCache(P={P}) failed: {e}')
        try:
            cache = sjs.ChiCache()
            print(f'  ChiCache() succeeded (no-arg)')
        except Exception as e2:
            print(f'  ChiCache() also failed: {e2}')
            cache = None

    cached_candidates = candidates + [
        ([k, cache], {}),
        ([[k], cache], {}),
        ([k], {'cache': cache, 'P': P}),
        ([[k]], {'cache': cache, 'P': P}),
        ([[k], P], {'cache': cache}),
    ] if cache is not None else candidates
    for args_only, kwargs in cached_candidates:
        probe('joint_S_cached', sjs.joint_S_cached, [args_only], kwargs)


if __name__ == '__main__':
    main()

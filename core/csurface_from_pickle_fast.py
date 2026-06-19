"""
csurface_from_pickle_fast.py
============================
Fast validation of the character-sum formula against a whole sweep of
spectral_gram_*.pkl files.

Key fact: S_d(P)=sum_i (d/p_i) does NOT depend on K -- only the cutoff |d'|<=K
and N_d=floor(sqrt(K/|d'|)) do. So compute the Kronecker sums ONCE per distinct
P (at that P's largest K) and reuse across every K at that P. Per-pickle reuse
is ~10-100 ms instead of 10-40 s.

Cost ~ one heavy pass per distinct P (not per pickle): a 131-pickle sweep with
~6 distinct P values finishes in a few minutes vs ~45-90 min naive.

Usage:  python3 csurface_from_pickle_fast.py /path/to/pickles/  [depth=30]
Requires csurface_charsum.py in the same directory.
"""
import pickle, glob, os, sys, time
import numpy as np
from csurface_charsum import first_primes, squarefree_mask, kronecker_sums


def recompute_c(class_rows, P, K, depth):
    """Exact pipeline c at given depth from stored per-class spectra (no SVD)."""
    rows = sorted(class_rows, key=lambda r: -r['N_d'])[:depth]
    if len(rows) < 2:
        return None, None
    C = np.array([r['sigma_obs'] ** 2 / r['norm_sq'] - r['N_d'] for r in rows])
    N = np.array([r['N_d'] for r in rows], float)
    A = np.column_stack([np.ones(len(N)), 1.0 / N])
    coef, *_ = np.linalg.lstsq(A, C, rcond=None)
    return coef[0] * P / K, float(coef[0])


def build_table(P, Kmax):
    """One heavy Kronecker pass for this P; reusable for all K<=Kmax."""
    primes = first_primes(P)
    pos = np.nonzero(squarefree_mask(Kmax)[:Kmax + 1])[0]
    pos = pos[pos >= 1]
    signed = np.concatenate([pos, -pos]).astype(np.int64)
    absd = np.abs(signed).astype(np.float64)
    S2 = kronecker_sums(signed, primes) ** 2
    return signed, absd, S2


def c_chi(signed, absd, S2, P, K):
    m = (absd <= K) & (signed != 1)          # exclude only d'=+1; keep d'=-1
    Nd = np.floor(np.sqrt(K / absd[m]))
    return (1.0 / (P * K)) * np.sum(Nd * S2[m])


def load_any(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and 'class_rows' in obj:
        yield obj
    elif isinstance(obj, dict) and 'completed' in obj:
        for _, res in sorted(obj['completed'].items()):
            if isinstance(res, dict) and 'class_rows' in res:
                yield res
    else:
        sys.stderr.write(f"  skip {os.path.basename(path)} (unrecognized)\n")


def main(target, depth=30):
    paths = (sorted(glob.glob(os.path.join(target, '*.pkl')))
             if os.path.isdir(target) else [target])
    if not paths:
        sys.exit(f"no .pkl found at {target}")
    items = []
    for p in paths:
        for res in load_any(p):
            items.append((res['P'], res['K_max'], res))
    byP = {}
    for P, K, res in items:
        g = byP.setdefault(P, {'Kmax': 0, 'rows': []})
        g['Kmax'] = max(g['Kmax'], K); g['rows'].append((K, res))

    print(f"{len(items)} runs, {len(byP)} distinct P values\n")
    print(f"{'P':>6}{'K':>10}{'K/P':>7} | {'C_inf':>9}{'c_pipe':>9}{'c_chi':>9}{'resid':>8}")
    grand = []
    for P in sorted(byP):
        t = time.time()
        signed, absd, S2 = build_table(P, byP[P]['Kmax'])
        sys.stderr.write(f"  [P={P}] table to Kmax={byP[P]['Kmax']:,} in "
                         f"{time.time()-t:.1f}s ({len(byP[P]['rows'])} runs)\n")
        for K, res in sorted(byP[P]['rows']):
            cp, Cinf = recompute_c(res['class_rows'], P, K, depth)
            if cp is None:
                continue
            cc = c_chi(signed, absd, S2, P, K)
            print(f"{P:>6}{K:>10}{K/P:>7.0f} | {Cinf:>9.2f}{cp:>9.4f}{cc:>9.4f}{cp-cc:>+8.4f}")
            grand.append(cp - cc)
    if grand:
        r = np.array(grand)
        print(f"\nresidual (c_pipeline - c_chi): mean={r.mean():+.4f} "
              f"std={r.std():.4f} min={r.min():+.4f} max={r.max():+.4f}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit("usage: python3 csurface_from_pickle_fast.py <dir-or-pickle> [depth]")
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30)

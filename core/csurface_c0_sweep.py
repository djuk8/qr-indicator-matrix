"""
csurface_c0_sweep.py
====================
In-regime extraction of the off-diagonal main-term constant c_0(P).

    c(K,P)   = c_diag - |offdiag|
    c_diag   = (1/PK) sum_{d'!=1}^flat N_d' (P - omega_{<=p_P}(d'))   -> 2
    offdiag  = c_chi - c_diag  ~  -c_0(P)/sqrt(K)      (K >> p_P^2)
    c_0(P)   = |offdiag| * sqrt(K)                     empirically ~ P

Goal: confirm c_0(P)/P -> 1 (not 0.95, not a slow drift) at P = 300..1000.
Only meaningful for K >> p_P^2; cells default to mult * p_P^2 with mult in {4,8}
so you can SEE c_0 is flat in K at each P (already flat by ~3x in the P<=200 data).

Reuses the tested kronecker logic from csurface_charsum (identical numbers,
just chunked across workers). Linux fork shares the big SIGNED array with
workers copy-on-write -- no per-task pickling of the array.

Workflow: edit CELLS / N_WORKERS, run, paste the grep line. Resumable: a cell
already in the pickle is skipped. Output pickle = csurface_c0.pkl.

  python3 csurface_c0_sweep.py                 # default grid, 30 workers
  python3 csurface_c0_sweep.py 24              # 24 workers
  grep -E "^c0 " <logfile>                      # compact result lines
"""
import numpy as np
import os, sys, pickle, time
from multiprocessing import Pool, cpu_count
from csurface_charsum import first_primes, squarefree_mask

PICKLE = "csurface_c0.pkl"

# (P, mult): K = round(mult * p_P^2). Two mults per P shows flatness in K.
CELLS = [
    (300, 4), (300, 8),
    (500, 4), (500, 8),
    (800, 5),
    (1000, 5),
    # (1000, 8),   # ~5e8, heavy (~1-2h). uncomment if 5x looks unconverged.
    # (1500, 4),   # ~5.6e8, heavy. optional extra anchor.
]

# globals shared with workers via fork (set in compute_cell before Pool)
_SIGNED = None
_PRIMES = None


def _scan(chunk, primes, K, P):
    """partial (sum N S^2 , sum N (P-omega)) over a chunk of signed sqfree d'.
    One prime-loop computes both the Kronecker sum S and omega -- matches
    csurface_charsum.kronecker_sums plus the omega count in split()."""
    d = chunk
    S = np.zeros(len(d), np.float64)
    om = np.zeros(len(d), np.float64)
    for p in primes:
        p = int(p)
        if p == 2:
            even = (d % 2 == 0)
            a8 = d % 8
            S += np.where(even, 0.0, np.where((a8 == 1) | (a8 == 7), 1.0, -1.0))
            om += even
            continue
        qr = np.zeros(p, bool); xs = np.arange(1, p); qr[(xs * xs) % p] = True
        res = d % p
        S += np.where(res == 0, 0.0, np.where(qr[res], 1.0, -1.0))
        om += (res == 0)
    Nf = np.floor(np.sqrt(K / np.abs(d)))
    keep = d != 1
    s2 = float(np.sum(Nf[keep] * S[keep] ** 2))
    dg = float(np.sum(Nf[keep] * (P - om)[keep]))
    return s2, dg


def _worker(args):
    start, end, K, P = args
    return _scan(_SIGNED[start:end], _PRIMES, K, P)


def compute_cell(P, K, nw):
    global _SIGNED, _PRIMES
    _PRIMES = first_primes(P)
    pP2 = int(_PRIMES[-1]) ** 2
    sf = squarefree_mask(K)
    pos = np.nonzero(sf[:K + 1])[0]; pos = pos[pos >= 1]
    _SIGNED = np.concatenate([pos, -pos]).astype(np.int64)
    n = len(_SIGNED)
    bounds = [(i * n // nw, (i + 1) * n // nw, K, P) for i in range(nw)]
    with Pool(nw) as pool:                      # forks here -> children see _SIGNED
        res = pool.map(_worker, bounds)
    S2 = sum(r[0] for r in res); DG = sum(r[1] for r in res)
    c_chi = S2 / (P * K); c_diag = DG / (P * K); off = c_chi - c_diag
    c0 = abs(off) * np.sqrt(K)
    # free before next cell
    _SIGNED = None
    return dict(P=P, K=K, reg=K / pP2, c_chi=c_chi, c_diag=c_diag,
                offdiag=off, c0=c0, c0_over_P=c0 / P)


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else min(30, cpu_count())
    done = {}
    if os.path.exists(PICKLE):
        with open(PICKLE, "rb") as f:
            done = pickle.load(f)
        print(f"# resuming: {len(done)} cells already done", flush=True)

    print(f"# c_0(P) sweep, {nw} workers", flush=True)
    print(f"#{'P':>5}{'K':>12}{'K/pP2':>7} | {'c_chi':>7}{'c_diag':>7}"
          f"{'offdiag':>10}{'c_0':>9}{'c_0/P':>7}{'sec':>7}", flush=True)
    for P, mult in CELLS:
        pP = int(first_primes(P)[-1]); K = int(round(mult * pP * pP))
        if (P, K) in done:
            r = done[(P, K)]
        else:
            # rough memory note: SIGNED ~ 2*(6/pi^2)*K int64 bytes
            gb = 2 * 0.6079 * K * 8 / 1e9
            print(f"#  -> P={P} K={K:.3g}  (SIGNED ~ {gb:.1f} GB, scan ~ P*K = "
                  f"{P*K:.2g} ops)", flush=True)
            t0 = time.time()
            r = compute_cell(P, K, nw); r["sec"] = time.time() - t0
            done[(P, K)] = r
            with open(PICKLE, "wb") as f:
                pickle.dump(done, f)
        print(f"c0 {r['P']:>5}{r['K']:>12}{r['reg']:>7.1f} | "
              f"{r['c_chi']:>7.4f}{r['c_diag']:>7.4f}{r['offdiag']:>+10.4f}"
              f"{r['c0']:>9.1f}{r['c0_over_P']:>7.3f}{r.get('sec',0):>7.0f}",
              flush=True)

    print("\n# trend in c_0/P  (target: -> 1):", flush=True)
    for P, mult in CELLS:
        pP = int(first_primes(P)[-1]); K = int(round(mult * pP * pP))
        if (P, K) in done:
            r = done[(P, K)]
            print(f"#   P={P:>5} (mult {mult})  c_0/P = {r['c0_over_P']:.3f}",
                  flush=True)


if __name__ == "__main__":
    main()

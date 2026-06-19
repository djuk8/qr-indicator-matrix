"""
csurface_charsum.py
===================

The c-surface is a Kronecker character-sum second moment.

    c(K,P) ~ (1/(P*K)) * sum_{d' sqfree, d'!=1, |d'|<=K}  N_d' * S_d'(P)^2
           = (1/(P*sqrt K)) * sum_{d'!=1, |d'|<=K}  S_d'(P)^2 / sqrt(|d'|)

    N_d'   = floor(sqrt(K/|d'|))            (class size)
    S_d'(P)= sum_{i=1..P} ( d' / p_i )      (Kronecker symbol, signed d')

DERIVATION
----------
A global left singular vector v1 ~ chat_1 (centered class-1 pattern) gives
    sigma_1^2 = ||M_c^T v1||^2 = sum_k <v1, col_k>^2.
Within-class columns agree off dividing primes (Prop 2.1), so
    sigma_1^2 ~ sum_{d'} N_d' <chat_1, c_d'>^2.
Self term (d'=1) = N_1 ||c_1||^2 (the "bare" class signal); the rest is the
BBP lift. The overlap is a character sum,
    <c_1, c_d'> ~ sum_i (chi_{-1}(p_i)/2)(chi_{-d'}(p_i)/2) = (1/4) S_d'(P),
using (-1/p)(-d'/p) = (d'/p). With ||c_1||^2 ~ P/4, C = lift/||c_1||^2 and
c = C * P/K, this yields the formula above.

This REPLACES the discredited log-linear law c ~ a(P) + b(P) log(K/P):
the K/P dependence is the slow convergence of the 1/sqrt|d'|-weighted
second moment; the sqrt(P) in the old b(P) fit was a finite-window proxy
for S_d'(P) accumulating over more primes. No RMT / Tracy-Widom needed.

KNOWN GAPS (the ~0.08-0.15 residual vs the real pipeline, not yet derived):
  (1) centering cross-terms  <c_1,c_d'> = (1/4)S_d' + (1/4)(T_{-1}+T_{-d'})+...
      with T_chi = sum_i chi(p_i)/p_i  (Mertens-with-character constants).
  (2) the degeneracy: v1 is a MIX of c_1 (chi_{-1} pattern) and c_{-1}
      (constant pattern), both co-equal sqrt(K) spikes. Formula idealizes
      v1 = chat_1. Needs a 2x2 degenerate-perturbation calc.

Author: collaboration w/ Claude. All claims verified by direct computation.
"""
import numpy as np
import os, pickle, time


# ----------------------------------------------------------------------
# primes & squarefree
# ----------------------------------------------------------------------
def first_primes(P):
    limit = max(30, int(P * (np.log(P) + np.log(np.log(P))) * 1.3)) if P > 5 else 30
    while True:
        s = np.ones(limit, bool); s[:2] = False
        for i in range(2, int(limit ** 0.5) + 1):
            if s[i]: s[i * i::i] = False
        pr = np.nonzero(s)[0]
        if len(pr) >= P:
            return pr[:P].astype(np.int64)
        limit *= 2


def squarefree_mask(N):
    """boolean mask[0..N], True iff n squarefree."""
    m = np.ones(N + 1, bool); m[0] = False
    lim = int(N ** 0.5) + 1
    s = np.ones(lim + 1, bool); s[:2] = False
    for i in range(2, int(lim ** 0.5) + 1):
        if s[i]: s[i * i::i] = False
    for p in np.nonzero(s)[0]:
        m[p * p::p * p] = False
    return m


# ----------------------------------------------------------------------
# Kronecker character sums  S_d(P) = sum_i (d/p_i)
# ----------------------------------------------------------------------
def kronecker_sums(signed_d, primes):
    """vectorized over signed_d; loop over primes (parallelize this loop for huge P)."""
    d = np.asarray(signed_d, dtype=np.int64)
    S = np.zeros(len(d), dtype=np.float64)
    for p in primes:
        p = int(p)
        if p == 2:
            a8 = d % 8
            S += np.where(d % 2 == 0, 0.0,
                          np.where((a8 == 1) | (a8 == 7), 1.0, -1.0))
            continue
        qr = np.zeros(p, bool); xs = np.arange(1, p); qr[(xs * xs) % p] = True
        res = d % p
        S += np.where(res == 0, 0.0, np.where(qr[res], 1.0, -1.0))
    return S


def c_charsum(P, K, return_diag=False):
    """The closed character-sum prediction. No SVD; scales to large K."""
    primes = first_primes(P)
    pos = np.nonzero(squarefree_mask(K)[:K + 1])[0]
    pos = pos[pos >= 1]
    signed = np.concatenate([pos, -pos]).astype(np.int64)
    Nd = np.floor(np.sqrt(K / np.abs(signed))).astype(float)
    S = kronecker_sums(signed, primes)
    keep = signed != 1
    c = (1.0 / (P * K)) * np.sum(Nd[keep] * S[keep] ** 2)
    if return_diag:
        ms = float(np.mean(S[np.abs(signed) != 1] ** 2))  # <S^2> over d'!=+-1
        return c, ms / P
    return c


# ----------------------------------------------------------------------
# faithful pipeline reproduction (validation only; needs P x 2K SVD)
# ----------------------------------------------------------------------
def _canonical_col(d, primes):
    P = len(primes); col = np.empty(P); nk = -d
    for i, p in enumerate(primes):
        p = int(p)
        if p == 2:
            col[i] = 1.0 if (d % 2 != 0) else 0.0
        else:
            r = nk % p
            if r == 0:
                col[i] = 0.0
            else:
                col[i] = 1.0 if pow(int(r), (p - 1) // 2, p) == 1 else 0.0
    return col


def c_pipeline(P, K, depth=30):
    """Global-SVD rank-paired readout, matching spectral_sweep_driver.py."""
    primes = first_primes(P)
    ks = np.concatenate([np.arange(1, K + 1), -np.arange(1, K + 1)]).astype(np.int64)
    M = np.empty((P, 2 * K), np.float32)
    for i, p in enumerate(primes):
        p = int(p)
        if p == 2:
            M[i] = (np.abs(ks) & 1).astype(np.float32); continue
        qr = np.zeros(p, bool); xs = np.arange(1, p); qr[(xs * xs) % p] = True
        M[i] = qr[((-ks) % p)]
    r = M.mean(axis=1)
    Mc = (M - r[:, None]).astype(np.float64)
    sigma = np.sqrt(np.maximum(np.linalg.eigvalsh(Mc @ Mc.T)[::-1], 0))
    sm = squarefree_mask(K)
    sizes = {}
    for a in range(1, K + 1):
        if sm[a]:
            n = int(np.floor(np.sqrt(K / a)))
            if n >= 1:
                sizes[a] = n; sizes[-a] = n
    sc = sorted(sizes.items(), key=lambda x: -x[1])[:depth]
    Cs, Ns = [], []
    for rank, (d, Nd) in enumerate(sc):
        cd = _canonical_col(d, primes) - r
        Cs.append(sigma[rank] ** 2 / float((cd * cd).sum()) - Nd); Ns.append(Nd)
    Ns = np.array(Ns, float); Cs = np.array(Cs)
    A = np.column_stack([np.ones(len(Ns)), 1.0 / Ns])
    coef, *_ = np.linalg.lstsq(A, Cs, rcond=None)
    return coef[0] * P / K


# ----------------------------------------------------------------------
# checkpointed sweep over (P,K) cells -> c_charsum (+ diag)
# ----------------------------------------------------------------------
def sweep(cells, ckpt="ckpt_csurface.pkl", verbose=True):
    done = {}
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            done = pickle.load(f)
    for (P, K) in cells:
        if (P, K) in done:
            continue
        t = time.time()
        c, msP = c_charsum(P, K, return_diag=True)
        done[(P, K)] = dict(c_chi=c, msq_over_P=msP, secs=time.time() - t)
        with open(ckpt, "wb") as f:
            pickle.dump(done, f)
        if verbose:
            print(f"P={P:>6} K={K:>9} K/P={K/P:>6.0f}  c_chi={c:.4f} "
                  f"<S^2>/P={msP:.4f}  ({done[(P,K)]['secs']:.0f}s)", flush=True)
    return done


if __name__ == "__main__":
    # validation: formula vs faithful pipeline at small sizes
    print("validation (formula vs SVD pipeline):")
    for P, K in [(200, 5000), (200, 20000), (200, 80000)]:
        cp = c_pipeline(P, K); cc = c_charsum(P, K)
        print(f"  P={P} K={K:>6}: pipeline={cp:.4f}  charsum={cc:.4f}  "
              f"resid={cp-cc:+.4f}")
    # scalable sweep (extend on big hardware to watch c_inf converge)
    print("\ncharacter-sum sweep:")
    sweep([(200, 5000), (1000, 50000), (1000, 500000), (1000, 2000000)])

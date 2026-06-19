"""
The c-surface IS the spectrum of the idealized P x P Gram
    G = sum_{d sqfree, |d|<=K} N_d c_d c_d^T ,   c_d = centered canonical column.
Within-class deviation is negligible (<0.5%), so this reproduces the real
pipeline c WITHOUT the P x 2K SVD. Streamed over classes => O(P^2) memory,
scales to any K. c_chi is the diagonal of G; the residual is its off-diagonal
mixing (cross-class character overlaps <c_d,c_d'> = (1/4) S_{dd'}).
"""
import numpy as np
from csurface_charsum import first_primes, squarefree_mask

def c_ideal(P, K, depth=30, chunk=20000):
    primes = first_primes(P).astype(np.int64)
    rinv = np.where(primes == 2, 0.5, 0.5 - 0.5/primes)      # analytic row mean
    pos = np.nonzero(squarefree_mask(K)[:K+1])[0]; pos = pos[pos>=1]
    signed = np.concatenate([pos, -pos]).astype(np.int64)
    N = np.floor(np.sqrt(K/np.abs(signed))).astype(np.float64)
    # QR tables
    qr = {int(p): (lambda p:(lambda t,xs:(t.__setitem__(slice(None),False) or
            t.__setitem__((xs*xs)%p,True) or t))(np.zeros(p,bool),np.arange(1,p)))(int(p))
          for p in primes if p != 2}
    G = np.zeros((P, P), np.float64)
    cn2 = np.empty(len(signed))                              # ||c_d||^2 per class
    for s in range(0, len(signed), chunk):
        ds = signed[s:s+chunk]; Ns = N[s:s+chunk]
        B = np.empty((len(ds), P), np.float64)
        for i, p in enumerate(primes):
            p = int(p)
            if p == 2:
                B[:, i] = np.where(ds % 2 != 0, 1.0, 0.0) - 0.5
            else:
                res = (-ds) % p
                B[:, i] = np.where(res == 0, 0.0, np.where(qr[p][res], 1.0, 0.0)) - rinv[i]
        cn2[s:s+chunk] = np.einsum('ij,ij->i', B, B)
        G += (B.T * Ns) @ B
    ev = np.sort(np.linalg.eigvalsh(G))[::-1]
    order = np.argsort(-N)[:depth]
    C = np.array([ev[rk] / cn2[t] - N[t] for rk, t in enumerate(order)])
    co = np.polyfit(1.0 / N[order], C, 1)
    return np.polyval(co, 0.0) * P / K

if __name__ == '__main__':
    DATA = {(200,5000):1.3072,(200,40000):None,(1000,50000):1.4708,
            (1000,200000):1.5330,(1000,500000):1.6087,(1000,1000000):1.6695,
            (1000,2000000):1.7217}
    print(f"{'P':>5}{'K':>9}{'K/P':>6} | {'c_ideal':>8}  {'c_real(stored)':>14}")
    import time
    for (P,K),cs in DATA.items():
        t=time.time(); ci=c_ideal(P,K)
        ref = f"{cs:.4f}" if cs else "  (no SVD)"
        print(f"{P:>5}{K:>9}{K/P:>6.0f} | {ci:>8.4f}  {ref:>14}   ({time.time()-t:.0f}s)",flush=True)

"""Verify the general-d ||c_d||^2 offset formula of paper section 5.3.
offset(d) = ||c_d||^2 - P/4 = sum_odd (r-1/2)^2 - 2 sum_odd (m_d-1/2)(r-1/2)
  r[i]   = exact finite-K row mean of M at prime p_i  (even K -> r=1/2 at p=2)
  m_d[i] = 1 iff -d is a nonzero QR mod p_i ; =0 if p_i|d ; parity at p=2
predicted (sec 5.3 asymptotic, summed over actual odd primes <= p_P):
  sum_odd 1/(4p^2)  +  (1/2) sum_{odd, p∤d} chi_{-d}(p)/p  -  (1/2) sum_{p|d, odd} 1/p
"""
import numpy as np
from csurface_charsum import first_primes

def row_means(primes, K):
    r = np.empty(len(primes))
    for idx, p in enumerate(primes):
        p = int(p)
        if p == 2:
            r[idx] = 0.5; continue                 # K even => exactly 1/2
        Q = np.unique((np.arange(1, p)**2) % p)     # nonzero QRs
        a = ((p - Q) % p).astype(np.int64)          # residues with (-k/p)=+1
        cnt = np.floor((K - a)/p) - np.floor((-K - 1 - a)/p)
        r[idx] = cnt.sum()/(2*K)
    return r

def md_minus_half(primes, d):
    out = np.empty(len(primes))
    for idx, p in enumerate(primes):
        p = int(p)
        if p == 2:
            out[idx] = 0.5 if d % 2 else -0.5; continue
        if d % p == 0:
            out[idx] = -0.5; continue               # -d == 0, not a nonzero QR
        rr = (-d) % p
        qr = np.zeros(p, bool); qr[(np.arange(1, p)**2) % p] = True
        out[idx] = 0.5 if qr[rr] else -0.5
    return out

def offsets(d, P, K):
    pr = first_primes(P)
    r = row_means(pr, K); mh = md_minus_half(pr, d)
    odd = pr != 2
    emp = np.sum((r[odd]-0.5)**2) - 2*np.sum(mh[odd]*(r[odd]-0.5))
    # predicted
    po = pr[odd].astype(np.float64)
    chi = 2*mh[odd]                                  # chi_{-d}(p) for p∤d; for p|d this is -1 (wrong) -> fix
    divd = (d % pr[odd]) == 0
    rowmean = np.sum(1.0/(4*po**2))
    cross = 0.5*np.sum(np.where(divd, 0.0, chi)/po) - 0.5*np.sum(np.where(divd, 1.0/po, 0.0))
    return emp, rowmean + cross

if __name__ == '__main__':
    print("VALIDATE d=1 vs paper Table 5.4 (expect -0.11425 @P=200, -0.11625 @P=1000):")
    for P in [200, 1000]:
        e, p = offsets(1, P, 8000*P)
        print(f"  d=1 P={P} K/P=8000:  emp={e:.5f}  pred={p:.5f}  resid={e-p:+.5f}")
    print("\nGENERAL-d VERIFICATION  (P=1000, K/P=8000):")
    pr = first_primes(1000); r = row_means(pr, 8000*1000); odd = pr != 2
    print(f"{'d':>5} | {'empirical':>10}{'predicted':>10}{'residual':>10}")
    for d in [1, 2, 3, 5, 6, 7, 10, 15, 21, -2, -3, -7]:
        mh = md_minus_half(pr, d)
        emp = np.sum((r[odd]-0.5)**2) - 2*np.sum(mh[odd]*(r[odd]-0.5))
        po = pr[odd].astype(np.float64); chi = 2*mh[odd]; dv = (d % pr[odd]) == 0
        pred = np.sum(1.0/(4*po**2)) + 0.5*np.sum(np.where(dv,0.0,chi)/po) - 0.5*np.sum(np.where(dv,1.0/po,0.0))
        print(f"{d:>5} | {emp:>10.5f}{pred:>10.5f}{emp-pred:>+10.5f}")

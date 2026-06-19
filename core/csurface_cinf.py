"""
c_infinity extractor.  Splits c_chi = c_diag + offdiag and fits the approach
to the limit.

  c_chi(K,P)  = (1/PK) sum_{d'!=1} N_d' S_d'(P)^2
  c_diag(K,P) = (1/PK) sum_{d'!=1} N_d' (P - omega_{<=p_P}(d'))    -> 2 - 1/sqrtK - O(loglogP/P)
  offdiag     = c_chi - c_diag                                     ~ -c0(P)/sqrtK -> 0

Per fixed P, fit c_chi ~ A(P) - a(P)/sqrt(K) over K (regime K >> p_P^2 only),
and offdiag ~ -c0(P)/sqrt(K).  A(P) -> 2 as P -> inf  (diagonal limit).
"""
import numpy as np
from csurface_charsum import first_primes, squarefree_mask, kronecker_sums

def split(P, K):
    primes = first_primes(P)
    pos = np.nonzero(squarefree_mask(K)[:K+1])[0]; pos = pos[pos>=1]
    signed = np.concatenate([pos,-pos]).astype(np.int64)
    N = np.floor(np.sqrt(K/np.abs(signed))).astype(np.float64); keep = signed!=1
    S = kronecker_sums(signed, primes)
    c_chi = (1.0/(P*K))*np.sum(N[keep]*S[keep]**2)
    om = np.zeros(len(signed))
    for p in primes: om += (signed % int(p) == 0)
    c_diag = (1.0/(P*K))*np.sum(N[keep]*(P-om)[keep])
    pP2 = int(primes[-1])**2
    return c_chi, c_diag, c_chi-c_diag, K/pP2

def c0_in_regime(P, K):
    """c_0(P) = |offdiag| * sqrt(K), the off-diagonal main-term constant.
    Only meaningful for K >> p_P^2 (else pre-asymptotic). Empirically ~ P."""
    cc, cd, off, reg = split(P, K)
    return abs(off)*np.sqrt(K), reg

if __name__ == '__main__':
    # WARNING: do NOT fit full c_chi ~ A - a/sqrtK on a grid with K < p_P^2 --
    # it is pre-asymptotic and the intercept lands near ~1.6-1.7, not 2.
    # The limit lives in (a) the proven diagonal -> 2, and (b) offdiag -> 0.
    print("diagonal/off split  (c = c_diag - |offdiag|):")
    print(f"{'P':>5}{'K':>10}{'K/P':>7} | {'c_chi':>7}{'c_diag':>7}{'offdiag':>9}  K/p_P^2")
    for P,Ks in {200:[5000,40000,200000,1000000]}.items():
        for K in Ks:
            cc,cd,off,reg = split(P,K)
            flag = "" if reg>2 else "  (pre-asymp)"
            print(f"{P:>5}{K:>10}{K/P:>7.0f} | {cc:>7.4f}{cd:>7.4f}{off:>+9.4f}  {reg:>6.2g}{flag}")

    print("\noff-diagonal main term  offdiag ~ -c_0(P)/sqrtK,  IN REGIME K>>p_P^2:")
    print(f"{'P':>5}{'K':>10} | {'c_0=|off|sqrtK':>14}{'c_0/P':>7}")
    for P,K in [(100,3000000),(150,9000000),(200,16000000)]:
        c0,reg = c0_in_regime(P,K)
        tag = "" if reg>2 else "  (NOT in regime!)"
        print(f"{P:>5}{K:>10} | {c0:>14.1f}{c0/P:>7.2f}{tag}")
    print("\n=> c(K,P) = 2 - 1/sqrtK - c1*loglogP/P - c0(P)/sqrtK + ...,  c0(P)~P,  -> 2")

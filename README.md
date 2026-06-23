# Quadratic-Residue Indicator Matrix and Prime-Input Singular Series

Code and data accompanying the paper

> **Squarefree-Class Structure in Quadratic-Residue Indicator Matrices and a
> Vectorized Computation of Prime-Input Singular Series**
> Mario Vojvoda (independent researcher), June 2026.
> Paper: [`vojvoda-squarefree-singular-series.pdf`](./vojvoda-squarefree-singular-series.pdf) · arXiv: _link to be added once posted_.

## Summary

The paper studies the family `q^2 + k` evaluated at **prime** arguments `q`. Whether
`-k` is a quadratic residue mod `p` depends only on the *signed squarefree part* of `k`
(by multiplicativity of the Legendre symbol), so the QR data for an entire squarefree
class is a single function of `p` — computable once and reused across every tuple
touching that class. From this the paper develops a vectorized algorithm for the
prime-input Bateman–Horn singular series (verified against direct computation to
relative error below `1e-13`), finite-sample consistency checks against observed prime
counts across four tuple sizes and the classical primorial case, and a closed-form
asymptotic for the centered class-column norm in terms of the prime zeta function,
`L(1, χ_{-d})`, and Mertens–Meissel constants.

This repository contains the code and data for the published results. The spectral
follow-up referenced in §7 of the paper is separate, in-progress work and is **not**
included here.

## Scripts (paper §8)

| file | purpose |
|------|---------|
| `core/spectral_joint_S.py` | the vectorized algorithm (§3), with verification battery and scaling benchmark. Includes `ChiCache` and entry points `joint_S_direct` (reference), `joint_S_spectral` (single call), `joint_S_cached` (cached). |
| `core/spectral_gram_streaming.py` | memory-efficient streaming computation of the centered column norms (§5); never materializes M. |
| `derivation/verify_norm_sq_baseline.py` | verifies ‖c₁‖² ≈ P/4 empirically. |
| `derivation/predict_norm_sq_offset.py` | analytical prediction of the column-norm offset per measurement. |
| `core/verify_norm_general_d.py` | extends the §5.4 comparison to general squarefree classes via exact finite-K row means. |
| `core/asymptotic_constants.py` | high-precision evaluation of the asymptotic constants up to 1e6 primes. |
| `core/hl_boost.py` | primorial-anchor consistency check (§4.1). |
| `core/fair_speedup_bench.py` | the fair-baseline vs cached benchmark behind the §3.6 speedup table. |

Supporting search tooling for §4 (`core/tuple_search.py`, `constellation_verify.py`,
`results_table.py`, `power_S.py`, `poly_S.py`, `extremal_frontier.py`) is also included.

## Data

_Add the §8 measurement data here (column-norm measurements through P = 50000 and the
consistency-check counts), e.g._ `data/`.

## Environment

CPython 3.12.3, NumPy 2.4.4, gmpy2 (big-integer primality checks); Ubuntu 24.04 on a
workstation with an AMD Ryzen 9 5950X (16 cores / 32 threads) and 256 GiB RAM. PARI/GP
2.15.4 was used for independent cross-checks of individual Euler products during
development but is **not** required to reproduce the results.

## Reproducing

- Column-norm measurements through P = 30000: ≈24 hours (16 cores). The P = 50000 cells
  require additional days per cell.
- Algorithm benchmarks of §3.6 reproduce in under two hours.

## License

See `LICENSE`. (Note: the code license is separate from the paper/arXiv license.)

## Citation

_arXiv reference to be added once the paper is posted._

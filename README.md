# QR-Indicator-Matrix Toolkit

Computational companion to

> M. Vojvoda, *Squarefree-Class Structure in Quadratic-Residue Indicator
> Matrices and a Vectorized Computation of Prime-Input Singular Series* (2026).

The object of study is the binary indicator matrix **M ∈ {0,1}^{P×K}**: rows are
the first P primes, columns are offsets k, and M[i, j] = 1 iff −k_j is a nonzero
quadratic residue mod p_i. Its columns encode the local factors of the joint
prime-input Bateman–Horn singular series for the systems q² + k with q prime.

This repository contains the algorithm and analyses behind the paper, plus a
self-contained companion (`minimal_diameter/`) for a short separate note.

---

## The paper's results, and where they live

**1. A vectorized algorithm for the joint singular series — the headline.**
The columns of **M** organize into *squarefree-class indicators*
𝟙_d(p) = (1 + (−d/p))/2. By an elementary Legendre-multiplicativity argument
(Proposition 2.1) — columns in the same squarefree class agree off the dividing
primes, and columns in distinct classes disagree at density ½ — these indicators
are exactly the data needed to evaluate the joint prime-input singular series.
Caching them across a family gives a vectorized algorithm with measured speedups
up to **139× at P_count = 10⁶** (batch of 500), agreeing with direct computation
to **relative error < 10⁻¹³** (not bit-identical — the summation order differs).

→ `core/spectral_joint_S.py` (the algorithm), `benchmarks/` (the speedups).

> The squarefree-class indicators were first found as the left singular vectors
> of **M**; the paper derives them from Legendre multiplicativity instead, so no
> SVD is needed for the algorithm. The spectral viewpoint, and the c-surface it
> exposes, are exploratory and are **not** part of this paper — see *Exploratory*
> below.

**2. A closed-form asymptotic for ‖c₁‖².**
The squared norm of the centered class-d = 1 column has a closed-form asymptotic
in terms of the prime zeta value P(2), the Dirichlet L-value L(1, χ₋₁) = π/4, and
the Mertens–Meissel constant for χ₋₁, with offset ≈ −0.1169. Verified against
data to 4–5 decimals.

→ `derivation/`.

**3. Finite-sample consistency checks.**
The algorithm's output is compared against direct per-prime computation across
singletons, pairs, triples, quadruples and quintuples.

→ `benchmarks/`.

---

## Repository layout

```
core/             the indicator matrix and the vectorized algorithm
benchmarks/       speedup and consistency checks for the algorithm
derivation/       the ‖c₁‖² closed-form asymptotic (Phase A)
analysis/         c-surface characterization        [exploratory — see below]
RMT/              random-matrix-theory tests        [exploratory — see below]
audit/            data-hygiene / consistency scripts for the sweep dataset
minimal_diameter/ self-contained companion to the separate q²+k diameter note
```

---

## Dependencies

- Python 3.12 (developed on CPython 3.12.3)
- `numpy` (2.4.4 in the paper's runs)
- `gmpy2` — fast Legendre symbols and square roots
- `sympy` — used by `minimal_diameter/`

```bash
pip install -r requirements.txt
```

No GPU is required. The reported algorithm timings were measured on an
**AMD Ryzen 9 5950X (16 cores / 32 threads), 256 GiB RAM, Ubuntu 24.04**. The
exploratory large-P sweeps below were run on a many-core workstation.

---

## Reproducing the paper's results

**The algorithm and its benchmarks** (fast, no dataset needed):

```bash
python benchmarks/benchmark_spectral_S.py   # consistency vs direct + speedup table
python benchmarks/benchmark_big.py          # larger P_count / batch timings
```

**The ‖c₁‖² asymptotic** (reads the sweep dataset; see *The dataset*):

```bash
python derivation/verify_norm_sq_baseline.py --pickles-dir ./pickles  # ‖c_d‖² ~ P/4
python derivation/predict_norm_sq_offset.py  --pickles-dir ./pickles  # offset, per cell
```

---

## Exploratory — spectral structure and the c-surface (future work)

The following are **not** part of the paper above; they are the discovery-path
spectral analysis, slated for separate future work. The "universal correction"
c(K, P) — the class-independent additive term in the inner spectral law — has
measurable structure, but **its precise functional form is unresolved**: the
per-P log-linear fit is a limited-window approximation, not the true form (see
`analysis/window_comparability_check.py`). Treat any reported `b(P)` as
window-dependent.

```bash
# generate the (P, K) dataset (the expensive stage; resume-safe)
python core/spectral_sweep_driver.py --pickles-dir ./pickles

# c-surface analyses (read ./pickles; --depth 30 standard, depth ≥ 6 required)
python analysis/parameter_table_depth12.py    --pickles-dir ./pickles --depth 30
python analysis/exp_A_scaling_depth.py         --pickles-dir ./pickles --depth 30
python analysis/window_comparability_check.py  --pickles-dir ./pickles --depth 30
python analysis/depth_dip_check.py             --pickles-dir ./pickles

# random-matrix-theory edge test
python RMT/spectral_rmt_test.py
```

After a sweep, the audit scripts check the dataset is internally consistent:

```bash
python audit/audit_consistency.py    --pickles-dir ./pickles
python audit/verify_pickles.py       --pickles-dir ./pickles
python audit/audit_and_recompute_c.py --pickles-dir ./pickles
```

---

## The minimal-diameter note

`minimal_diameter/` is a self-contained companion to a separate short note on
admissible q² + k constellations (it has its own README and depends only on
`sympy`):

```bash
cd minimal_diameter
python verify_minimal_diameter.py     # construction + worked example
python extremal_frontier.py --tmax 11  # exhaustive frontier vs OEIS A008407
```

---

## The dataset

The exploratory analysis and the ‖c₁‖² derivation read a directory of `.pkl`
files, one per (P, K) cell, produced by the sweep. The pickle directory is
git-ignored (large and binary) and should be released as a separate data
artifact so the analyses can be reproduced without re-running the multi-day
sweep. Each pickle stores, per cell, the per-class data (`norm_sq`,
`sigma_obs`, `C_est`) and the correction `c` at several spectral readout depths.

See `SCRIPT_MANIFEST.md` for a per-file description.

---

## License and citation

Code is released under the MIT License (see `LICENSE`). If you use it, please
cite the paper (bibliographic details on publication).

## Acknowledgments

Computational implementation and empirical exploration were carried out in
iterative collaboration with Anthropic's Claude. The author retains full
responsibility for the mathematical content and all conclusions, and every
empirical claim was verified by direct computation.

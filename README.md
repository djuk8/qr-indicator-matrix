# Ribbon Decomposition — Spectral Toolkit

Computational toolkit for the paper
*"The Quadratic-Residue Indicator Matrix: Spectral Structure and a Vectorized
Algorithm for Joint Bateman-Horn Singular Series"* (djuk8, 2026).

This repository contains the spectral-analysis pipeline: the code that builds
and analyzes the quadratic-residue indicator matrix **M**, the vectorized
algorithm for joint Bateman-Horn singular series (the paper's headline
algorithmic result), and the scripts behind the empirical and analytical
findings.

> The earlier ribbon-framework / admissible-tuple exploration (the May 2026
> pre-spectral work) is **not** in this repository — it lives in a separate
> archive. This repo is scoped to the spectral paper.

---

## What the toolkit does

The object of study is the binary matrix **M** ∈ {0,1}^(P × 2K): rows are the
first P primes, columns are offsets k ∈ [−K, K]\{0}, and M[i,j] = 1 iff −k_j is
a non-zero quadratic residue mod p_i. This matrix encodes the local factors of
the joint Bateman-Horn singular series for systems q² + k.

Three things come out of analyzing it:

1. **A fast algorithm.** The squarefree-class indicators that appear as left
   singular vectors of M are exactly the data needed to compute joint singular
   series. Exploiting this gives a vectorized algorithm with measured speedups
   up to 139× at P_count = 10⁶ (bit-perfect against direct computation).

2. **An empirical structural law.** The "universal correction" c(K,P) — the
   class-independent additive bonus in the inner spectral law — has measurable
   structure across factor 250 in P and factor 320 in K/P.
   *(Note: the precise functional form of c(K,P) is under active
   characterization — see "Current status" below.)*

3. **A heuristic analytical derivation.** The squared norm ‖c_d‖² of the
   centered class column has a closed-form asymptotic expression in terms of
   the prime zeta function, the Dirichlet L-value L(1,χ₋₁) = π/4, and the
   Mertens-Meissel constant for χ₋₁. Verified against data to 4–5 decimals.

---

## Repository layout

```
core/          the spectral computation pipeline (build M, sweep, the algorithm)
analysis/      scripts that read the pickle dataset and characterize c(K,P)
derivation/    Phase A heuristic-derivation scripts (the ‖c_d‖² analytical work)
benchmarks/    speedup measurements for the joint-S algorithm
RMT/           random-matrix-theory tests (Marchenko-Pastur edge)
audit/         data-hygiene and consistency-checking scripts
archive/       superseded scripts, kept for history — do not build on these
```

Data and cache directories (`pickles/`, `ckpts/`, `spectral_runs/`) are
git-ignored — see "The dataset" below.

---

## Dependencies

- Python 3.10+
- `numpy`
- `gmpy2` — fast Legendre symbols and Tonelli-Shanks square roots
- standard library: `pickle`, `multiprocessing`, `glob`, `math`

No GPU required. The sweep scripts use `multiprocessing`; worker counts are
command-line tunable.

```bash
pip install numpy gmpy2
```

---

## Workflow: from zero to results

The pipeline has three stages. Stage 1 (the sweep) is the expensive one and
produces the dataset; stages 2 and 3 are fast and read that dataset.

### Stage 1 — generate the dataset (the spectral sweep)

The sweep computes, for each (P, K) cell, the centered Gram matrix M·Mᵀ via
memory-efficient streaming, extracts the singular values and per-class data,
and writes one pickle per cell into `pickles/`.

**Standard sweep** over the core (P, K/P) grid:

```bash
python core/spectral_sweep_driver.py --pickles-dir ./pickles
```

**Large-P tiered sweep** (for the asymptotic regime, multi-core hardware):

```bash
# Tier 1: fill mid-P gaps P=10k..50k   (8 workers x 8 BLAS threads)
python core/asymptote_sweep_big.py --tiers 1 --pickles-dir ./pickles

# Tier 2: the P=100k column            (4 workers x 16 BLAS threads)
python core/asymptote_sweep_big.py --tiers 2 --pickles-dir ./pickles

# Tier 3: the P=200k column            (1 worker x 32 BLAS threads, memory-bound)
python core/asymptote_sweep_big.py --tiers 3 --pickles-dir ./pickles

# preview what each tier will run, without running:
python core/asymptote_sweep_big.py --tiers 1,2,3 --dry-run
```

Both sweep drivers are **resume-safe**: re-running the same command skips
cells that already have a complete pickle, and individual cells checkpoint
chunk-by-chunk, so an interrupted run picks up where it stopped. Launch long
sweeps under `nohup`:

```bash
nohup python core/asymptote_sweep_big.py --tiers 1 > sweep.log 2>&1 &
tail -f asymptote_big.log
```

**A single cell**, for testing:

```bash
python -c "import sys; sys.path.insert(0,'core'); \
from spectral_sweep_driver import run_one; \
run_one(10000, 2_000_000, output_dir='./pickles', verbose=True)"
```

**Check sweep coverage** — which grid cells are present vs missing:

```bash
python audit/sweep_status.py --pickles-dir ./pickles
```

### Stage 2 — verify dataset integrity

After a sweep, confirm the pickles are internally consistent and use uniform
conventions (run before trusting any analysis):

```bash
python audit/audit_consistency.py --pickles-dir ./pickles
python audit/verify_pickles.py    --pickles-dir ./pickles
```

### Stage 3 — analyze the c-surface

All analysis scripts read `./pickles` and take `--depth N` (the spectral
readout depth; depth=30 is the working standard, depth ≥ 6 required — rank-1
has finite-P mixing artifacts).

```bash
# per-P parameter table at depth 30
python analysis/parameter_table_depth12.py --pickles-dir ./pickles --depth 30

# scaling analysis: per-P fits + AIC model comparison
python analysis/exp_A_scaling_depth.py --pickles-dir ./pickles --depth 30

# direct measurement of c at fixed K/P values across P
python analysis/direct_kappa_depth.py --pickles-dir ./pickles --depth 30

# functional-form diagnostic: is the per-P fit window-stable?
python analysis/window_comparability_check.py --pickles-dir ./pickles --depth 30

# rank-1 vs depth>=6 sanity check (proves rank-1 dips are artifacts)
python analysis/depth_dip_check.py --pickles-dir ./pickles
```

### The heuristic derivation (Phase A)

These verify and evaluate the closed-form ‖c_d‖² result:

```bash
# Step 1: verify  ||c_d||^2 ~ P/4  empirically
python derivation/verify_norm_sq_baseline.py --pickles-dir ./pickles

# Step 2: analytical prediction of the offset, compared per-pickle
python derivation/predict_norm_sq_offset.py --pickles-dir ./pickles

# Step 2: high-precision evaluation of the asymptotic constants
#         (prime zeta P(2), the chi_{-1} character sum, B_{chi_{-1}})
python derivation/asymptotic_constants.py --max-P 1000000
```

### The algorithm and its benchmarks

```bash
# verify the vectorized joint-S algorithm is bit-perfect vs direct,
# and run the scaling benchmark (produces the 21x/71x/124x/139x numbers)
python benchmarks/benchmark_spectral_S.py
python benchmarks/benchmark_big.py

# random-matrix-theory test: does the M_c bulk follow Marchenko-Pastur?
python RMT/spectral_rmt_test.py
```

---

## The dataset

The analysis and derivation scripts need a directory of `.pkl` files, one per
(P, K) cell, produced by Stage 1. The full dataset behind the paper is ~128
cells spanning P ∈ [200, 50000] and K/P ∈ [25, 8000].

Regenerating it from scratch takes roughly a day on a 64-core workstation.
The pickle directory is **not** committed to git (it is binary and large);
it should be released as a separate data artifact so the analysis can be
reproduced without re-running the multi-day sweep.

Each pickle stores, for one (P, K) cell: the per-class data (`norm_sq`,
`sigma_obs`, `C_est`), the universal correction `c` at multiple spectral
readout depths {6, 12, 18, 24, 30, ...}, and `c_rank1`.

---

## Current status (May 2026)

The toolkit is under active development. Two things to know if you are reading
the code against the paper:

1. **The vectorized algorithm (`core/spectral_joint_S.py`) and the ‖c_d‖²
   derivation (`derivation/`) are settled** and bit-perfect / 5-decimal
   verified respectively.

2. **The functional form of the c-surface is under active characterization.**
   The per-P log-linear fit performed by `analysis/exp_A_scaling_depth.py` is
   known to be a limited-window approximation, not the true functional form —
   the curvature in c vs log(K/P) is a structured function of P. A dedicated
   functional-form analysis is in progress. Treat the `b(P)` values reported by
   the depth-aware analysis scripts as window-dependent until that work lands.

See `SCRIPT_MANIFEST.md` for a per-file description of every script.

---

## Citation

If you use this toolkit, please cite the paper (details on publication).

## Acknowledgments

Computational implementation and empirical exploration were carried out in
iterative collaboration with Anthropic's Claude (Opus 4.7). The author retains
full responsibility for the mathematical content and conclusions.

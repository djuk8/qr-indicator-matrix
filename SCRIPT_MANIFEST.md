# Script Manifest

Per-file description of the scripts in this repository, grouped by directory.
Each entry is marked **[paper]** (supports the published results) or
**[exploratory]** (discovery-path / future work, not part of the paper).

---

## core/ — the indicator matrix and the algorithm

### `spectral_joint_S.py` — **[paper]** — the vectorized algorithm
The vectorized algorithm for the joint prime-input Bateman–Horn singular series.
Contains `joint_S_direct` (classical per-prime reference), `joint_S_spectral`
(single-call vectorized), `joint_S_cached` (with `ChiCache` for batch reuse over
a family), the consistency battery (agreement with direct to relative
error < 10⁻¹³), and the scaling-benchmark hooks. The squarefree-class indicators
it uses follow from elementary Legendre multiplicativity (Proposition 2.1); the
spectral/SVD viewpoint was the discovery path only. This is the code behind the
139× speedup.

### `spectral_gram_streaming.py` — **[exploratory]** — memory-efficient Gram/SVD
Computes the centered Gram matrix M·Mᵀ chunk-by-chunk, never materializing full
M; adaptive `chunk_K`, checkpoints every 10 chunks or 120 s. Bit-identical
output to the dense path, several times faster at large K, ~5 GB peak at K = 8M.
Resume-safe. Used to generate the c-surface dataset.

### `spectral_sweep_driver.py` — **[exploratory]** — batch sweep runner
Drives matched-depth measurements across many (P, K) cells: calls the streaming
Gram code, extracts singular values and per-class data (`norm_sq`, `sigma_obs`,
`C_est`) and the correction `c` at spectral depths {6, 12, 18, 24, 30, …}, and
writes one pickle per cell. Resume-safe.

### `asymptote_sweep_big.py` — **[exploratory]** — tiered large-P sweep
Tiered sweep for the large-P regime on a many-core workstation: Tier 1 fills
mid-P gaps, Tier 2 the P = 100k column, Tier 3 the P = 200k column. Worker /
BLAS-thread ratios are tunable from the command line to avoid memory
oversubscription. Resume-safe; `--dry-run` previews the cells.

### `spectral_qr.py` — **[exploratory]** — original SVD-of-M exploration
The early SVD-of-M script the streaming pipeline grew out of. Kept for
reference; superseded for production by `spectral_gram_streaming.py` +
`spectral_sweep_driver.py`.

---

## benchmarks/ — **[paper]**

### `benchmark_spectral_S.py`
Measures direct-vs-vectorized agreement (relative error < 10⁻¹³) and the speedup
across prime counts. Produces the 21× / 71× / 124× / 139× numbers.

### `benchmark_big.py`
Larger-scale timing runs (bigger P_count, bigger batches).

---

## derivation/ — the ‖c₁‖² closed-form asymptotic (**[paper]**)

### `verify_norm_sq_baseline.py`
Verifies empirically that ‖c_d‖² ≈ P/4 for the class d = 1 and characterizes the
K-independent offset.

### `predict_norm_sq_offset.py`
Computes the analytical prediction for ‖c_d‖² − P/4 (prime-zeta term +
Mertens-with-character cross term) and compares it to the empirical offset per
cell. Matches data to 4–5 decimals.

---

## analysis/ — c-surface characterization (**[exploratory]**)

All take `--pickles-dir` and `--depth N` (depth = 30 standard; depth ≥ 6
required — the rank-1 readout has finite-P mixing artifacts).

### `exp_A_scaling_depth.py`
Per-P fits of c(K, P) at a given depth, with AIC model comparison. **Note:** the
per-P log-linear fit is a limited-window approximation, not the true functional
form (see `window_comparability_check.py`); treat the reported `b(P)` as
window-dependent.

### `parameter_table_depth12.py`
Tabulates a(P), b(P), R² and derived quantities per P-slice at a given depth.

### `direct_kappa_depth.py`
Measures c directly at target K/P values across P, at a given depth.

### `window_comparability_check.py`
The diagnostic that showed the per-P log-linear law is window-dependent: nested
K/P window re-fits, a cross-P fit on a common vs full window reporting how much
the asymptotic constant shifts, and a per-slice curvature fit
c = a + b·log(K/P) + e·log²(K/P).

### `depth_dip_check.py`
Confirms the apparent c-surface "dips" are rank-1 readout artifacts that vanish
at depth ≥ 6.

*(Planned, not yet in the repo: `csurface_functional_form.py` — polynomial fits
of c vs log(K/P) at degrees 1–4 with AIC and window-stability, to settle the
functional form.)*

---

## RMT/ — **[exploratory]**

### `spectral_rmt_test.py`
Tests whether the bulk of the centered spectrum follows Marchenko–Pastur and
counts singular values above the MP edge.

---

## audit/ — data-hygiene scripts for the sweep dataset

### `audit_consistency.py`
Checks that all pickles use consistent conventions (sign, N_d formula, `c_rank1`
definition) — run after a sweep.

### `verify_pickles.py`
Per-pickle internal-consistency verification (sigma values, class data,
Frobenius identity).

### `audit_and_recompute_c.py`
Re-derives the c value from stored per-class data and flags discrepancies.

### `restore_c_rank1.py`
Recomputes the `c_rank1` field for pickles where it was absent.

### `inspect_suspect.py`
Inspects the contents of an individual pickle (diagnostic helper).

---

## minimal_diameter/ — companion to the q² + k diameter note

A self-contained package (own README; depends only on `sympy`).

### `admissibility.py`
Core routines: `omega_p`, `singular_series`, `is_qsq_admissible`,
`is_classically_admissible`, `has_qsq_translate`, and the CRT construction
`construct_shift`. Includes the OEIS A008407 comparison values.

### `verify_minimal_diameter.py`
Reproduces the worked example and the upper-bound construction for t = 2..12,
and spot-checks the lemma "(q²+k)-admissible ⇒ classically admissible".

### `extremal_frontier.py`
Exhaustive minimal-diameter search over shapes, compared to A008407;
parallelized by anchor and checkpointed. `--mode brute` re-confirms small t
independently; `--audit-equivalence` checks the equivalence directly.

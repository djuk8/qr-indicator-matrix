# Script Manifest — Ribbon Decomposition Spectral Toolkit

Per-file description of every script in the repository, grouped by directory.

**Tags:**
- **CANONICAL** — current, use these.
- **SUPERSEDED** — kept for history (in `archive/`); do not build on these.
- **DIAGNOSTIC** — one-off investigative or data-hygiene scripts.
- **[UNVERIFIED]** — author wrote this; descriptions below are placeholders
  to be confirmed/corrected before publishing the repo.

---

## core/ — the spectral computation pipeline

### `spectral_joint_S.py` — CANONICAL — the algorithm (paper's alpha result)
The vectorized algorithm for joint Bateman-Horn singular series. Contains
`joint_S_direct` (classical per-prime reference), `joint_S_spectral`
(single-call vectorized), `joint_S_cached` (with `ChiCache` for batch reuse),
the verification battery (bit-perfect vs direct, rel err < 1e-13), and the
scaling benchmark hooks. This is the code behind the 139× speedup.

### `spectral_gram_streaming.py` — CANONICAL — memory-efficient SVD
Computes the centered Gram matrix M·Mᵀ chunk-by-chunk, never materializing
full M. **Patched version** (adaptive `chunk_K`; checkpoint every 10 chunks or
120 s rather than every chunk): bit-identical output, 3–5× faster at large K,
~5 GB peak at K=8M. Resume-safe via chunk checkpoints.

### `spectral_sweep_driver.py` — CANONICAL — batch sweep runner
Drives matched-depth measurements across many (P, K) cells. Per cell: calls the
streaming Gram code, computes singular values, extracts per-class data
(`norm_sq`, `sigma_obs`, `C_est`) and the universal correction `c` at spectral
depths {6, 12, 18, 24, 30, ...}. Writes one pickle per cell. Resume-safe.

### `asymptote_sweep_big.py` — CANONICAL — tiered large-P sweep
Tiered sweep for the asymptotic regime on multi-core hardware. Tier 1 fills
mid-P gaps (P=10k–50k), Tier 2 the P=100k column, Tier 3 the P=200k column.
Worker/BLAS-thread ratios tuned for 64-core / 512 GB (8×8 for Tier 1 to avoid
memory oversubscription). Resume-safe; `--dry-run` previews.

### `spectral_data_points.py` — CANONICAL — grid helper
Defines the standard (P, K/P) measurement grid.

### `spectral_verify.py` — [UNVERIFIED] — Era-2 (May 8)
*Placeholder:* appears to be the verification harness from the original
spectral-discovery work — likely checks the spectral approach against direct
computation. **Confirm description before publishing.**

### `spectral_qr.py` — [UNVERIFIED] — Era-2 (May 8)
*Placeholder:* appears to be the original SVD-of-M exploration script that the
streaming pipeline grew out of. May belong in `archive/` if fully superseded
by `spectral_gram_streaming.py` + `spectral_sweep_driver.py`. **Confirm
description and whether it is canonical or superseded before publishing.**

### `runs_spectral_grid.sh` — [UNVERIFIED] — shell driver (May 8)
*Placeholder:* shell script that drives a grid of spectral runs. **Confirm
whether still in use or superseded by the Python sweep drivers.**

### `prime_table.py` — [UNVERIFIED] — (May 11)
*Placeholder:* prime-generation / prime-table helper. **Confirm description
and whether it is a core dependency or a standalone utility.**

---

## analysis/ — c-surface characterization

All take `--pickles-dir` and `--depth N` (depth=30 standard; depth ≥ 6 required).

### `exp_A_scaling_depth.py` — CANONICAL — depth-aware scaling analysis
Per-P fits of c(K,P) at a specified spectral depth, with AIC model comparison
across candidate asymptotic forms for b(P) and a(P).
**Note:** the per-P log-linear fit is now known to be a limited-window
approximation, not the true functional form (see
`window_comparability_check.py`). The b(P) output is window-contaminated;
treat as provisional pending the functional-form analysis.

### `parameter_table_depth12.py` — CANONICAL — depth-aware parameter table
Tabulates a(P), b(P), R² and derived quantities per P-slice at a given depth.

### `direct_kappa_depth.py` — CANONICAL — depth-aware direct measurement
Measures c directly at target K/P values across P, at a given spectral depth.

### `window_comparability_check.py` — CANONICAL — functional-form diagnostic
The script that revealed the per-P log-linear law is window-dependent. Three
parts: (1) per-slice b re-fit on nested K/P windows; (2) cross-P fit on a
common window vs full window, reporting how much the asymptotic constant
shifts; (3) per-slice curvature fit c = a + b·log(K/P) + e·log²(K/P). Run this
to see why the functional form needs careful treatment.

### `depth_dip_check.py` — CANONICAL — rank-1 vs depth≥6 sanity check
Proves the apparent c-surface "dips" at P≈1000 and P≈3000 are rank-1 readout
artifacts that vanish at depth ≥ 6. Run before claiming any rank-1 feature.

### `csurface_functional_form.py` — PLANNED (not yet written)
The next deliverable: per-slice polynomial fits of c vs log(K/P) at degrees
1–4 with AIC, plus window-stability of the winning form. Will determine the
true functional form of the c-surface. Spec in `SESSION_HANDOFF.md`.

---

## derivation/ — Phase A heuristic derivation

### `verify_norm_sq_baseline.py` — CANONICAL — Phase A Step 1
Verifies empirically that ‖c_d‖² ≈ P/4 for the d=±1 class, and characterizes
the deviation (a K-independent offset scaling as ≈ −0.47/P).

### `predict_norm_sq_offset.py` — CANONICAL — Phase A Step 2
Computes the analytical prediction for ‖c_d‖² − P/4 from the structural
decomposition (prime-zeta term + Mertens-with-character cross term) and
compares to the empirical offset per pickle. Matches data to 4–5 decimals.

### `asymptotic_constants.py` — CANONICAL — Phase A Step 2, high precision
High-precision numerical evaluation of the asymptotic constants in the offset
formula — prime zeta P(2), the χ₋₁ character sum, the Mertens-Meissel constant
B_{χ₋₁} — sieving up to ~10⁶ primes. Independent of the pickle dataset.

---

## benchmarks/

### `benchmark_spectral_S.py` — CANONICAL — joint-S speedup benchmark
Measures direct-vs-spectral speedup for joint singular series across prime
counts. Produces the 21× / 71× / 124× / 139× headline numbers.

### `benchmark_big.py` — CANONICAL — large-scale benchmark
Larger-scale timing runs (bigger P_count, bigger batches).

---

## RMT/

### `spectral_rmt_test.py` — CANONICAL — Marchenko-Pastur edge test
Tests whether the bulk of the M_c spectrum follows Marchenko-Pastur, and
counts singular values above the MP edge (the "structured tail"). Relevant to
the open question of whether RMT explains part of the c-surface behavior.

---

## audit/ — data hygiene (one-off / diagnostic)

### `audit_consistency.py` — DIAGNOSTIC
Checks that all pickles use consistent conventions (sign, N_d formula,
c_rank1 definition). Run after a sweep to confirm no mixed-vintage data.

### `verify_pickles.py` — DIAGNOSTIC
Per-pickle internal-consistency verification (sigma values, class data,
Frobenius identity).

### `sweep_status.py` — DIAGNOSTIC — coverage report
Reports which (P, K/P) grid cells are present vs missing in the pickle
directory. Run before kicking off a sweep.

### `audit_and_recompute_c.py` — DIAGNOSTIC
Re-derives the c value from stored per-class data and flags discrepancies.

### `restore_c_rank1.py` — DIAGNOSTIC — one-off repair
Recomputes and restores the `c_rank1` field for pickles where it was missing.

### `inspect_suspect.py` — DIAGNOSTIC — one-off
Inspects the contents of individual suspect pickles. Used during the May 2026
data-provenance investigation.

---

## archive/ — superseded, kept for history

### `spectral_sweep.py` — SUPERSEDED
Original sweep runner before the streaming refactor. Use
`core/spectral_sweep_driver.py`.

### `asymptotic_sweep.py` — SUPERSEDED
Predecessor to `asymptote_sweep_big.py`, before the hardware upgrade and
worker-ratio tuning.

### `overnight_sweep.py` — SUPERSEDED
Earlier resume-safe overnight runner. Superseded by `asymptote_sweep_big.py`.

### `new_sweep.py` — [UNVERIFIED] — (May 11)
*Placeholder:* a sweep driver dated between `overnight_sweep.py` and
`asymptote_sweep_big.py`. **Confirm what it does and that it is superseded
before publishing** — if it is actually the current driver this needs to move
to `core/`.

### `parameter_table.py` — SUPERSEDED
Original parameter table using the rank-1 readout. Superseded by
`analysis/parameter_table_depth12.py` after rank-1 mixing artifacts were
identified.

### `direct_kappa_at_pivot.py` — SUPERSEDED
Original direct-measurement script at the (now-retired) K/P≈590 "pivot",
rank-1 readout. Superseded by `analysis/direct_kappa_depth.py`.

### `exp_A_fractal_scaling.py`, `_v2.py`, `_v3.py` — SUPERSEDED
Three generations of the scaling analysis; v3 was the last rank-1-era version.
All superseded by `analysis/exp_A_scaling_depth.py`.

### `exp_A_pivot_analysis.py` — SUPERSEDED
Analyzed the apparent κ≈φ "pivot constraint" at K/P≈590. The pivot was later
shown to be a rank-1 readout artifact (depth-stability check). Do not build on
this.

### `exp_A_anchor.py` — SUPERSEDED
Generated dense measurements near the apparent K/P≈590 pivot to refine κ. Part
of the retired pivot-constraint line.

### `exp_A_subrange_check.py` — SUPERSEDED
Early check of c-surface fit stability across K/P sub-ranges. A precursor in
spirit to `analysis/window_comparability_check.py`, which supersedes it.

### `archive_suspect_batch.py` — SUPERSEDED — one-off
Moved a batch of suspected mixed-vintage pickles to an archive directory during
the May 2026 cleanup. The suspicion turned out to be a false alarm.

### `redo_reformatted_batch.py`, `redo_dip_test.py` — SUPERSEDED — one-off
Re-ran specific batches during the cleanup investigation.

### `measure_200k.py` — SUPERSEDED — one-off
Single-cell measurement at P=200k during early large-P exploration.

### `big_batch.py`, `big_speedup_test.py` — SUPERSEDED — scratch benchmarks
One-off scaling tests from algorithm development. Superseded by `benchmarks/`.

### `decompose_cost.py` — SUPERSEDED — one-off
Broke down where time goes in a joint-S call. Used to confirm the χ-cache was
the right optimization.

### `test_cached_scaling.py`, `test_driver.py`, `test_gram_vs_svd.py` — tests
Sanity tests. `test_gram_vs_svd.py` confirms streaming Gram == direct dense SVD
on small cases; `test_driver.py` is a minimal sweep-driver smoke test;
`test_cached_scaling.py` checks ChiCache amortization. Kept for history; could
be promoted to a `tests/` directory if the repo adds CI.

---

## TODO before publishing the repo

Five scripts are tagged **[UNVERIFIED]** — confirm/correct their one-line
descriptions, and in three cases decide their placement:
- `core/spectral_verify.py` — confirm description
- `core/spectral_qr.py` — confirm description; decide core vs archive
- `core/runs_spectral_grid.sh` — confirm still in use vs superseded
- `core/prime_table.py` — confirm description; decide core vs utility
- `archive/new_sweep.py` — confirm superseded vs current (placement matters)

Also: drop a `.gitignore` covering `pickles/`, `ckpts/`, `spectral_runs/`,
`__pycache__/`, `*.log`, and the stray `.,` file.

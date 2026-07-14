#!/usr/bin/env bash
# fix_repo.sh — prune the public repo down to the Paper-1 artifacts.
#
# HOW TO USE
#   1. git clone https://github.com/djuk8/qr-indicator-matrix && cd qr-indicator-matrix
#   2. copy vojvoda-squarefree-singular-series.pdf and the new README.md into the repo root
#   3. review this script, then:  bash fix_repo.sh
#   4. add the two missing §8 scripts + the measurement data (see TODO at bottom)
#   5. git push
#
# It only runs `git rm` / `git add`; nothing is pushed. Review the diff before pushing.

set -e
cd "$(git rev-parse --show-toplevel)"

echo ">> removing Paper-2 spectral / c-surface / RMT / amplitude / audit material"
git rm -q -r --ignore-unmatch \
  RMT \
  analysis \
  audit \
  core/asymptote_sweep_big.py \
  core/csurface_c0_sweep.py core/csurface_charsum.py core/csurface_cinf.py \
  core/csurface_from_pickle_fast.py core/csurface_gram_ideal.py \
  core/spectral_qr.py core/spectral_sweep_driver.py core/spectral_topk_streaming.py \
  benchmarks/benchmark_spectral_S.py benchmarks/benchmark_cohen_vs_spectral.py

echo ">> removing the stale manifest (script list now lives in README.md)"
git rm -q --ignore-unmatch SCRIPT_MANIFEST.md

# ----------------------------------------------------------------------------
# RECOMMENDED removals — uncomment the ones you agree with.
# ----------------------------------------------------------------------------
# (a) dev utility, not meant to be public:
# git rm -q --ignore-unmatch core/qsq_chat_search.py
#
# (b) the separate q^2+k constellation note + tables (a distinct side-deliverable):
# git rm -q --ignore-unmatch core/q2k_constellations_note.md core/q2k_table_final.json core/q2k_table_final.md
#
# (c) the minimal-diameter note is a SEPARATE paper — move it to its own repo
#     rather than ship it with Paper 1:
# git rm -q -r --ignore-unmatch minimal_diameter
#
# (d) generic timing benchmarks (kept by default; remove if you want a leaner repo):
# git rm -q --ignore-unmatch benchmarks/benchmark_big.py benchmarks/single_k_timing.py

echo ">> staging the paper PDF and refreshed README (copy them in first!)"
[ -f vojvoda-squarefree-singular-series.pdf ] && git add vojvoda-squarefree-singular-series.pdf || echo "   !! vojvoda-squarefree-singular-series.pdf not found in repo root — copy it in before committing"
[ -f README.md ]        && git add README.md        || echo "   !! README.md not found — copy the new one in"

echo ""
echo ">> staged state:"
git status --short

cat <<'TODO'

------------------------------------------------------------------------------
STILL TO DO BY HAND (these live on shredder, not in the repo or sandbox):
  * add the two remaining §8 scripts:
        core/asymptotic_constants.py
        core/hl_boost.py
  * add the §8 measurement data (column-norm measurements through P=50000,
    consistency-check counts) under data/   — then point the README "Data"
    section at it.

Then:   git commit -m "Prune to Paper-1 artifacts; add paper PDF + measurement data"
        git push
------------------------------------------------------------------------------
TODO

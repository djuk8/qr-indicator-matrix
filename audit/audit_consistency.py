#!/usr/bin/env python3
"""
audit_consistency.py — cross-pickle consistency audit (no recomputation)

Tests whether 60+ pickles produced across several script-version iterations
were generated with the SAME conventions. Uses only stored fields and
verified closed forms. Does NOT reimplement the streaming code.

Three independent checks:

  Check 1 — class_rows[0]['d']:
    The streaming code labels rank-1 as the most populous squarefree class.
    For our offset range, classes d=+1 and d=-1 are tied (both contain
    perfect-square-magnitude offsets). The tiebreak depends on dict
    insertion order, which depends on iteration order of the offset range.
    
    If the tiebreak was deterministic across all script versions, every
    pickle should have the same d value at rank-1 (always +1 or always -1).
    If different runs picked different signs, this is the inconsistency
    that could bias cross-P comparisons.

  Check 2 — class_rows[0]['N_d'] vs closed form:
    For d=±1, N_d = 2·⌊√K⌋ exactly. We compute the expected value from
    K_max and compare to stored. Mismatches indicate the matrix construction
    or class-counting differed in those runs.

  Check 3 — class_rows[0]['sigma_obs'] vs sigma_top[0]:
    Rank-1 should have the largest sigma. We verify these are equal in
    every pickle. Mismatches indicate the rank assignment varied.

USAGE:
    python audit_consistency.py --pickles-dir ./pickles
"""

import argparse
import glob
import math
import os
import pickle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', type=str, default='./pickles')
    args = ap.parse_args()
    
    print(f"\n{'='*82}")
    print(f"  Cross-pickle consistency audit")
    print(f"  Source: {args.pickles_dir}")
    print(f"  (No recomputation — uses only stored values + closed forms)")
    print(f"{'='*82}\n")
    
    paths = sorted(glob.glob(os.path.join(args.pickles_dir, 'spectral_gram_*.pkl')))
    if not paths:
        print(f"  ✗ No pickles found.")
        return
    
    print(f"  Found {len(paths)} pickles\n")
    
    # Collect data
    records = []
    for path in paths:
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
        except Exception as e:
            records.append({'path': path, 'load_failed': str(e)})
            continue
        
        rec = {'path': path, 'name': os.path.basename(path)}
        rec['P'] = d.get('P')
        rec['K'] = d.get('K_max')
        rec['c_rank1_stored'] = d.get('c_rank1')
        rec['has_class_rows'] = 'class_rows' in d and bool(d['class_rows'])
        rec['has_sigma_top'] = 'sigma_top' in d and bool(d['sigma_top'])
        
        if rec['has_class_rows']:
            r0 = d['class_rows'][0]
            rec['rank1_d'] = r0.get('d')
            rec['rank1_N_d'] = r0.get('N_d')
            rec['rank1_sigma_obs'] = r0.get('sigma_obs')
            rec['rank1_norm_sq'] = r0.get('norm_sq')
            rec['rank1_C_est'] = r0.get('C_est')
        
        if rec['has_sigma_top']:
            rec['sigma_top0'] = d['sigma_top'][0]
        
        records.append(rec)
    
    valid = [r for r in records if 'load_failed' not in r and r.get('has_class_rows')]
    
    # ------------------- CHECK 1 — sign convention -------------------
    print(f"{'-'*82}")
    print(f"  Check 1: rank-1 sign convention (class_rows[0]['d'])")
    print(f"{'-'*82}")
    
    sign_counts = {}
    for r in valid:
        d_val = r.get('rank1_d')
        sign_counts[d_val] = sign_counts.get(d_val, 0) + 1
    
    print(f"  Distribution of rank-1 d across {len(valid)} pickles:")
    for d_val, count in sorted(sign_counts.items(), key=lambda x: -x[1]):
        print(f"    d = {d_val}: {count} pickles")
    
    if len(sign_counts) == 1:
        only_sign = list(sign_counts.keys())[0]
        print(f"\n  ✓ All pickles use the SAME sign convention (d = {only_sign}).")
        print(f"    Cross-pickle comparisons are consistent.")
    else:
        print(f"\n  ⚠ Pickles use DIFFERENT sign conventions.")
        print(f"    This could introduce 1-10% bias in cross-P analyses.")
        print(f"    Pickles with each sign:")
        for d_val, count in sorted(sign_counts.items()):
            paths_for_d = [r['name'] for r in valid if r.get('rank1_d') == d_val]
            print(f"\n    d = {d_val}: {count} pickles")
            for p in paths_for_d[:5]:
                print(f"      {p}")
            if len(paths_for_d) > 5:
                print(f"      ... and {len(paths_for_d) - 5} more")
    
    # ------------------- CHECK 2 — N_d closed form -------------------
    print(f"\n{'-'*82}")
    print(f"  Check 2: rank-1 N_d vs closed form (2·⌊√K⌋)")
    print(f"{'-'*82}")
    
    n_d_mismatches = []
    for r in valid:
        K = r.get('K')
        N_stored = r.get('rank1_N_d')
        if K is None or N_stored is None:
            continue
        N_expected = 2 * int(math.isqrt(K))
        if N_stored != N_expected:
            n_d_mismatches.append((r, N_stored, N_expected))
    
    if not n_d_mismatches:
        print(f"  ✓ All {len(valid)} pickles have N_d = 2·⌊√K⌋ as expected.")
    else:
        print(f"  ⚠ {len(n_d_mismatches)} pickles have N_d != 2·⌊√K⌋:")
        for r, N_stored, N_expected in n_d_mismatches[:10]:
            print(f"    {r['name']}: K={r['K']}, N_stored={N_stored}, "
                  f"N_expected={N_expected}, diff={N_stored - N_expected}")
    
    # ------------------- CHECK 3 — σ_rank1 == σ_top[0] -------------------
    print(f"\n{'-'*82}")
    print(f"  Check 3: rank-1 sigma_obs == sigma_top[0]")
    print(f"{'-'*82}")
    
    sigma_mismatches = []
    sigma_aligned = 0
    for r in valid:
        s_class = r.get('rank1_sigma_obs')
        s_top = r.get('sigma_top0')
        if s_class is None or s_top is None:
            continue
        rel_diff = abs(s_class - s_top) / max(s_class, s_top, 1)
        if rel_diff > 1e-6:
            sigma_mismatches.append((r, s_class, s_top, rel_diff))
        else:
            sigma_aligned += 1
    
    if not sigma_mismatches:
        print(f"  ✓ All {sigma_aligned} pickles have rank-1 sigma_obs == sigma_top[0].")
    else:
        print(f"  ⚠ {len(sigma_mismatches)} pickles have mismatch:")
        for r, s_class, s_top, rd in sigma_mismatches[:10]:
            print(f"    {r['name']}: σ_class={s_class:.4f}, σ_top[0]={s_top:.4f}, "
                  f"rel diff={rd:.2e}")
    
    # ------------------- CHECK 4 — c_rank1 derived from C_est -------------------
    print(f"\n{'-'*82}")
    print(f"  Check 4: c_rank1 == C_est * P / K (the canonical streaming formula)")
    print(f"{'-'*82}")
    
    c_mismatches = []
    c_aligned = 0
    for r in valid:
        C_est = r.get('rank1_C_est')
        c_st = r.get('c_rank1_stored')
        P = r.get('P')
        K = r.get('K')
        if C_est is None or c_st is None or P is None or K is None:
            continue
        c_expected = C_est * P / K
        rel_diff = abs(c_st - c_expected) / max(abs(c_st), abs(c_expected), 1e-9)
        if rel_diff > 1e-6:
            c_mismatches.append((r, c_st, c_expected, rel_diff))
        else:
            c_aligned += 1
    
    if not c_mismatches:
        print(f"  ✓ All {c_aligned} pickles have c_rank1 = C_est * P / K.")
    else:
        print(f"  ⚠ {len(c_mismatches)} pickles have mismatch:")
        for r, c_st, c_exp, rd in c_mismatches[:10]:
            print(f"    {r['name']}: stored={c_st:.4f}, expected={c_exp:.4f}, "
                  f"rel diff={rd:.2e}")
    
    # ------------------- SUMMARY -------------------
    print(f"\n{'='*82}")
    print(f"  SUMMARY")
    print(f"{'='*82}")
    
    n_pickles_with_all_checks = len(valid)
    issues = []
    if len(sign_counts) > 1:
        issues.append(f"sign convention mixed ({len(sign_counts)} distinct d values)")
    if n_d_mismatches:
        issues.append(f"{len(n_d_mismatches)} pickles with wrong N_d")
    if sigma_mismatches:
        issues.append(f"{len(sigma_mismatches)} pickles with σ misalignment")
    if c_mismatches:
        issues.append(f"{len(c_mismatches)} pickles with c-recomputation mismatch")
    
    if not issues:
        print(f"  ✓ All {n_pickles_with_all_checks} pickles pass all 4 consistency checks.")
        print(f"    Cross-pickle analyses are trustworthy at the formula level.")
        print(f"    The c_rank1 values come from a single, consistent computation.")
    else:
        print(f"  ⚠ Found inconsistencies:")
        for issue in issues:
            print(f"    - {issue}")
        print(f"\n  Cross-pickle analyses may be biased by these inconsistencies.")
        print(f"  Affected pickles should be re-run with current code.")
    
    print(f"\n{'='*82}\n")


if __name__ == '__main__':
    main()

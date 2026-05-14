#!/usr/bin/env python3
"""
restore_c_rank1.py — undo the bad rewrite from audit_and_recompute_c.py

The audit script's recomputation formula disagreed with the streaming
code on every pickle (60/60 mismatches). The rewrite then corrupted
c_rank1 in every pickle.

But: class_rows[0] is untouched. It contains 'C_est' and the streaming
formula is just c_rank1 = C_est * P / K. So we can restore the
original c_rank1 from class_rows[0]['C_est'] in each pickle.

This script:
  1. Reads each pickle
  2. Reads class_rows[0]['C_est'] (the streaming code's authoritative C_est)
  3. Computes c_rank1 = C_est * P / K_max
  4. Writes that back as c_rank1
  5. Removes the bad fields c_rank1_pos, c_rank1_neg, c_rank1_method

Pickles missing class_rows or class_rows[0]['C_est'] cannot be restored
this way and need to be re-run from scratch (or otherwise recovered).

USAGE:
    python restore_c_rank1.py --pickles-dir ./pickles --dry-run
    python restore_c_rank1.py --pickles-dir ./pickles
"""

import argparse
import glob
import os
import pickle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles-dir', type=str, default='./pickles')
    ap.add_argument('--dry-run', action='store_true',
                    help='Show what would be restored without writing')
    args = ap.parse_args()
    
    print(f"\n{'='*78}")
    print(f"  Restore c_rank1 from class_rows[0]['C_est']")
    print(f"  Source: {args.pickles_dir}")
    print(f"  Mode: {'DRY RUN' if args.dry_run else 'WRITING'}")
    print(f"{'='*78}\n")
    
    paths = sorted(glob.glob(os.path.join(args.pickles_dir, 'spectral_gram_*.pkl')))
    if not paths:
        print(f"  ✗ No pickles found.")
        return
    
    print(f"  Found {len(paths)} pickles\n")
    
    print(f"  {'name':>40} {'P':>5} {'K':>11} {'old_c':>10} {'new_c':>10} {'status':>15}")
    
    n_restored = 0
    n_skipped = 0
    n_unchanged = 0
    
    for path in paths:
        name = os.path.basename(path)
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
        except Exception as e:
            print(f"  {name:>40} load failed: {e}")
            n_skipped += 1
            continue
        
        if 'class_rows' not in d or not d['class_rows']:
            print(f"  {name:>40} no class_rows, cannot restore")
            n_skipped += 1
            continue
        
        rank1 = d['class_rows'][0]
        if 'C_est' not in rank1:
            print(f"  {name:>40} no C_est in rank1, cannot restore")
            n_skipped += 1
            continue
        
        P = d.get('P')
        K = d.get('K_max')
        if P is None or K is None:
            print(f"  {name:>40} missing P or K_max, cannot restore")
            n_skipped += 1
            continue
        
        C_est = rank1['C_est']
        c_correct = C_est * P / K
        c_current = d.get('c_rank1', None)
        
        c_current_s = f'{c_current:.4f}' if c_current is not None else '—'
        
        if c_current is not None and abs(c_current - c_correct) < 1e-6:
            status = 'unchanged'
            n_unchanged += 1
        else:
            status = 'restore' if not args.dry_run else 'would restore'
            n_restored += 1
            
            if not args.dry_run:
                d['c_rank1'] = float(c_correct)
                # Remove bad fields if present
                for bad_field in ('c_rank1_pos', 'c_rank1_neg', 'c_rank1_method'):
                    if bad_field in d:
                        del d[bad_field]
                with open(path, 'wb') as f:
                    pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        print(f"  {name:>40} {P:>5} {K:>11} {c_current_s:>10} "
              f"{c_correct:>10.4f} {status:>15}")
    
    print(f"\n{'-'*78}")
    print(f"  Summary")
    print(f"{'-'*78}")
    print(f"  Restored: {n_restored}")
    print(f"  Already correct: {n_unchanged}")
    print(f"  Skipped: {n_skipped}")
    
    if args.dry_run:
        print(f"\n  This was a dry run. Re-run without --dry-run to actually write.")
    
    print(f"\n{'='*78}\n")


if __name__ == '__main__':
    main()

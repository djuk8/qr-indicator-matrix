#!/usr/bin/env python3
"""Inspect the one big May-8 pickle with the spectral_gram_ prefix to see
if it's in the same format as the other spectral_gram_ pickles."""
import pickle
import sys

paths = [
    './pickles/spectral_gram_2000_10000k.pkl',  # 32 MB May 8 — suspect
    './pickles/spectral_gram_2000_1000k.pkl',   # 8 KB May 9 — trusted
]

for path in paths:
    print(f'\n{"="*60}')
    print(f'  {path}')
    print(f'{"="*60}')
    try:
        with open(path, 'rb') as f:
            d = pickle.load(f)
    except Exception as e:
        print(f'  Failed to load: {e}')
        continue
    
    print(f'  Keys: {sorted(d.keys())}')
    print(f'  P = {d.get("P")}, K_max = {d.get("K_max")}')
    print(f'  c_rank1 = {d.get("c_rank1")}')
    if 'class_rows' in d and d['class_rows']:
        r0 = d['class_rows'][0]
        print(f'  rank-1 class: d={r0.get("d")}, N_d={r0.get("N_d")}, '
              f'sigma_obs={r0.get("sigma_obs")}')
    if 'sigma_top' in d:
        print(f'  sigma_top[:3] = {list(d["sigma_top"])[:3]}')
    # Heavy fields that explain the large size
    heavy = {}
    for k, v in d.items():
        try:
            size = sys.getsizeof(pickle.dumps(v))
            if size > 100_000:
                heavy[k] = size
        except Exception:
            pass
    if heavy:
        print(f'  Heavy fields (>100KB):')
        for k, size in sorted(heavy.items(), key=lambda x: -x[1]):
            print(f'    {k}: {size/1e6:.1f} MB')

#!/usr/bin/env python3
"""
results_table.py — the publishable artifact: a systematic tabulation of
high-S prime-input q^2+k constellations, one row per tuple size.

For each size t it: (1) takes the top tuples from a tuple_search beam run,
(2) re-ranks the top few at the reporting precision P_table and picks the
best, (3) runs the Section-4.3 finite-sample Bateman-Horn check (obs/pred),
(4) finds the smallest witness q and one large (30+ digit) witness via the
exact residue sieve. Emits a console table, a Markdown table (drops into the
note), and a JSON/pickle with full constellation certificates.

Every number traces to a verified source: S from joint_S_direct, witnesses
from gmpy2 primality, obs/pred from the §4.3 protocol the verifier reproduces.

This is a *driver*: it imports tuple_search.py and constellation_verify.py and
orchestrates them. Run it after (or alongside) a search; or let it search inline.

USAGE
    # search inline on a big box, then tabulate sizes 2..7:
    python results_table.py --window 10000 --sizes 7 --beam 400 --workers 64 \
                            --out q2k_table

    # reuse an existing tuple_search pickle (skip re-searching):
    python results_table.py --search-pickle q2k_w10k.pkl --sizes 7 --out q2k_table
"""

import argparse
import json
import math
import os
import pickle
import time

import tuple_search as ts
from spectral_joint_S import joint_S_direct, squarefree_part
import constellation_verify as cv


def class_signature(tpl):
    cls = {}
    for k in tpl:
        d = squarefree_part(k)
        cls[d] = cls.get(d, 0) + 1
    return ", ".join(f"{d}" + (f"x{c}" if c > 1 else "")
                     for d, c in sorted(cls.items(), key=lambda kv: (abs(kv[0]), kv[0])))


def smallest_witness_from_floor(offsets, max_primes=50000, rounds=25):
    """First witness scanning primes from the admissibility floor upward."""
    q = cv.next_prime(cv.floor_q(offsets) - 1)
    for _ in range(max_primes):
        if cv.is_witness(q, offsets, rounds):
            return q
        q = cv.next_prime(q)
    return None


def build_rows(search_results, sizes, P_table, sample_primes, rerank_top,
               big_q_start, sieve_bound, window_len, rounds, out_pkl, verbose=True):
    rows = []
    done_sizes = set()
    if out_pkl and os.path.exists(out_pkl):              # resume
        with open(out_pkl, "rb") as f:
            rows = pickle.load(f)
        done_sizes = {r["size"] for r in rows}
        if verbose and done_sizes:
            print(f"[resume] {sorted(done_sizes)} already tabulated")

    for size in range(2, sizes + 1):
        if size in done_sizes:
            continue
        cands = search_results.get(size, [])[:rerank_top]
        if not cands:
            if verbose:
                print(f"[size {size}] no candidates in search results, skipping")
            continue

        t0 = time.time()
        # Re-rank the search's top few at the reporting precision and pick the best.
        rescored = sorted(((joint_S_direct(list(t), P_table), t) for _, t in cands),
                          reverse=True)
        S_top, tpl = rescored[0]
        tpl = tuple(tpl)

        # Finite-sample Bateman-Horn check + smallest witness.
        vr = cv.verify(tpl, P=P_table, sample_primes=sample_primes,
                       rounds=rounds, verbose=False)
        smallest = vr["witnesses"][0] if vr["witnesses"] else \
            smallest_witness_from_floor(tpl, rounds=rounds)

        # One large (30+ digit) witness via the exact sieve.
        big, stats = cv.hunt_sieved(tpl, q_start=big_q_start, want=1,
                                    sieve_bound=sieve_bound, window_len=window_len,
                                    rounds=rounds, verbose=False)
        big_q = big[0] if big else None

        row = {
            "size": size,
            "tuple": list(tpl),
            "classes": class_signature(tpl),
            "S": S_top,
            "P_table": P_table,
            "diameter": max(tpl) - min(tpl),
            "smallest_witness": smallest,
            "smallest_values": cv.constellation_values(smallest, tpl) if smallest else None,
            "large_witness": big_q,
            "large_values": cv.constellation_values(big_q, tpl) if big_q else None,
            "large_digits": max(len(str(v)) for v in cv.constellation_values(big_q, tpl)) if big_q else None,
            "observed": vr["observed"],
            "observed_rate": vr["observed_rate"],
            "predicted_rate": vr["predicted_rate"],
            "obs_pred": vr.get("ratio"),
            "sigma": ((vr["observed"] - vr["predicted_rate"] * sample_primes) /
                      math.sqrt(vr["predicted_rate"] * sample_primes))
                     if vr["predicted_rate"] > 0 else None,
            "sample_primes": sample_primes,
        }
        rows.append(row)
        if out_pkl:
            with open(out_pkl, "wb") as f:
                pickle.dump(rows, f)
        if verbose:
            sw = row["smallest_witness"]
            print(f"[size {size}] S={S_top:.2f}  diam={row['diameter']}  "
                  f"smallest q={sw}  large q={big_q} ({row['large_digits']}-digit)  "
                  f"obs/pred={row['obs_pred']:.3f}  ({time.time()-t0:.1f}s)")
    return rows


def write_markdown(rows, path, P_table):
    L = []
    L.append("# High-S prime-input q^2+k constellations\n")
    L.append("Simultaneous-primality constellations: for prime q, every q^2+k_i "
             "is prime at the listed offsets. S is the prime-input singular series "
             f"(truncated at the first {P_table} primes); obs/pred is the "
             "finite-sample Bateman-Horn check of Section 4.3.\n")
    L.append("| t | offsets | classes | S | diameter | smallest q | "
             "large witness q | digits | obs/pred | dev |")
    L.append("|---|---------|---------|---|----------|-----------|"
             "-----------------|--------|----------|-----|")
    for r in rows:
        sig = f"{r['sigma']:+.1f}σ" if r['sigma'] is not None else "—"
        ratio = f"{r['obs_pred']:.3f}" if r['obs_pred'] is not None else "—"
        L.append(f"| {r['size']} | {', '.join(map(str, r['tuple']))} | {r['classes']} "
                 f"| {r['S']:.1f} | {r['diameter']} | {r['smallest_witness']} "
                 f"| {r['large_witness']} | {r['large_digits']} | {ratio} | {sig} |")
    L.append("\n## Certificates\n")
    for r in rows:
        L.append(f"### t = {r['size']}: offsets {r['tuple']}\n")
        if r["smallest_witness"]:
            L.append(f"**Smallest witness** q = {r['smallest_witness']}:")
            for k, v in zip(r["tuple"], r["smallest_values"]):
                L.append(f"- q^2 + ({k}) = {v}")
        if r["large_witness"]:
            L.append(f"\n**Large witness** q = {r['large_witness']} "
                     f"({r['large_digits']}-digit values, strong probable primes):")
            for k, v in zip(r["tuple"], r["large_values"]):
                L.append(f"- q^2 + ({k}) = {v}")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


def write_console(rows):
    print(f"\n{'='*100}\nHIGH-S q^2+k CONSTELLATIONS\n{'='*100}")
    print(f"{'t':>2} {'S':>11} {'diam':>7} {'smallest q':>12} "
          f"{'large q':>22} {'dig':>4} {'obs/pred':>9} {'dev':>7}")
    print("-" * 100)
    for r in rows:
        ratio = f"{r['obs_pred']:.3f}" if r['obs_pred'] is not None else "—"
        sig = f"{r['sigma']:+.1f}" if r['sigma'] is not None else "—"
        print(f"{r['size']:>2} {r['S']:>11.1f} {r['diameter']:>7} "
              f"{str(r['smallest_witness']):>12} {str(r['large_witness']):>22} "
              f"{str(r['large_digits']):>4} {ratio:>9} {sig:>7}")
    print("-" * 100)
    for r in rows:
        print(f" t={r['size']}: {r['tuple']}   classes=[{r['classes']}]")


def main():
    ap = argparse.ArgumentParser(description="Tabulate high-S q^2+k constellations")
    # search (inline) params
    ap.add_argument("--window", type=int, default=10000, help="offset window K")
    ap.add_argument("--sizes", type=int, default=7, help="max tuple size")
    ap.add_argument("--beam", type=int, default=400, help="beam width")
    ap.add_argument("--P-search", type=int, default=2000, help="P for the search ranking")
    ap.add_argument("--workers", type=int, default=1, help="search workers (fork)")
    ap.add_argument("--search-pickle", type=str, default=None,
                    help="reuse a tuple_search results pickle instead of searching")
    # reporting / verification params
    ap.add_argument("--P-table", type=int, default=10000,
                    help="P for the reported S and the BH check (matches Section 4.3)")
    ap.add_argument("--rerank-top", type=int, default=5,
                    help="re-score this many top tuples per size at P-table and pick best")
    ap.add_argument("--sample-primes", type=int, default=2000,
                    help="primes q sampled for the BH check / smallest witness")
    ap.add_argument("--rounds", type=int, default=25, help="Miller-Rabin rounds")
    # large-witness hunt params
    ap.add_argument("--big-q-start", type=int, default=10**18,
                    help="start q for the large-witness sieve hunt")
    ap.add_argument("--sieve-bound", type=int, default=100000, help="sieve prime bound")
    ap.add_argument("--window-len", type=int, default=10**7, help="sieve window length")
    # output
    ap.add_argument("--out", type=str, default="q2k_table", help="output file prefix")
    args = ap.parse_args()

    # --- 1. obtain search results ---
    if args.search_pickle:
        with open(args.search_pickle, "rb") as f:
            state = pickle.load(f)
        search_results = state.get("results", state)
        print(f"[search] loaded results for sizes "
              f"{sorted(search_results.keys())} from {args.search_pickle}")
    else:
        pool = ts.build_pool(args.window)
        ts.warm(pool, args.P_search, args.window, workers=args.workers)
        search_results = ts.beam_search(pool, args.sizes, args.beam,
                                        workers=args.workers,
                                        ckpt_path=args.out + "_search.pkl")

    # --- 2. build rows (verify + hunt per size), resumable ---
    rows = build_rows(search_results, args.sizes, args.P_table, args.sample_primes,
                      args.rerank_top, args.big_q_start, args.sieve_bound,
                      args.window_len, args.rounds, out_pkl=args.out + "_rows.pkl")

    # --- 3. emit artifact in three forms ---
    write_console(rows)
    write_markdown(rows, args.out + ".md", args.P_table)
    with open(args.out + ".json", "w") as f:
        json.dump([{k: (str(v) if isinstance(v, list) and v and isinstance(v[0], int)
                        and len(str(v[0])) > 15 else v)
                    for k, v in r.items()} for r in rows], f, indent=2, default=str)
    print(f"\n[done] {args.out}.md  {args.out}.json  {args.out}_rows.pkl")


if __name__ == "__main__":
    main()

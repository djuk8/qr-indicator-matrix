#!/usr/bin/env python3
"""qsq_chat_search.py - interactive max-S search for (q^2+k) tuples (no API, no funsearch repo).
  greedy mode:  ./qsq_chat_search.py --t 5
  beam mode:    ./qsq_chat_search.py --t 5 --beam 120 --window 1000000 --pool 3000 --depth 25
Beam pools the top-`pool` candidates by single-offset small-prime score (captures the good classes
regardless of magnitude), then keeps the top-`beam` partial tuples at each step.
"""
import argparse, math, os, sys, pickle, time

def backend():
    d = os.environ.get("SPECTRAL_DIR", "")
    if d and d not in sys.path: sys.path.insert(0, d)
    from spectral_joint_S import joint_S_cached, ChiCache, omega_p_exact, squarefree_part, primes_first_n
    return joint_S_cached, ChiCache, omega_p_exact, squarefree_part, primes_first_n
JOINT_S, CHICACHE, OMEGA, SF, PRIMES_FIRST_N = backend()

P_COUNT = 2_000
_CACHE  = CHICACHE(P_COUNT)
_BIG    = PRIMES_FIRST_N(200)

def S_of(t): return JOINT_S(list(t), _CACHE)
def sp_logS(tup, n=25):
    t = len(tup); lg = 0.0
    for p in _BIG[:n]:
        w = OMEGA(p, tup)
        if w >= p - 1: return -1e18
        local = (1.0 - w/(p - 1)) / (1.0 - 1.0/p)**t
        if local <= 0: return -1e18
        lg += math.log(local)
    return lg
CTX = {"S": S_of, "logS": lambda t: (math.log(S_of(t)) if S_of(t) > 0 else -1e18), "sf": SF, "sp_logS": sp_logS}

def candidates(window):
    out = []
    for k in range(-window, window + 1, 2):
        if k == 0: continue
        if k < 0:
            r = math.isqrt(-k)
            if r*r == -k: continue
        out.append(k)
    return out

def obstructing_primes(t):
    limit = 2*t + 1; sieve = bytearray([1])*(limit+1); ps = []
    for n in range(3, limit+1, 2):
        if sieve[n]:
            ps.append(n)
            for m in range(n*n, limit+1, n): sieve[m] = 0
    return ps

def admissible_add(chosen, k, obstruct):
    trial = chosen + [k]
    if OMEGA(2, trial) >= 1: return False
    for p in obstruct:
        if OMEGA(p, trial) >= p - 1: return False
    return True

# ----- greedy mode (cheap priority heuristics) -----
def sp_marginal(depth):
    def f(k, t, chosen, ctx): return ctx["sp_logS"](chosen + [k], depth)
    return f
GREEDY = {"sp_marginal_25": sp_marginal(25), "sp_marginal_60": sp_marginal(60)}

def greedy_solve(priority_fn, t, window):
    cands = candidates(window); obstruct = obstructing_primes(t)
    chosen, remaining = [], list(cands)
    for _ in range(t):
        best_k, best_p = None, -1e18
        for k in remaining:
            if not admissible_add(chosen, k, obstruct): continue
            pk = priority_fn(k, t, chosen, CTX)
            if pk > best_p: best_p, best_k = pk, k
        if best_k is None: return None
        chosen.append(best_k); remaining.remove(best_k)
    return chosen

# ----- beam mode (depth-of-search + class breadth via pooling) -----
def beam_solve(t, window, depth, B, pool_size):
    cands = candidates(window)
    if pool_size and pool_size < len(cands):
        pool = sorted(cands, key=lambda k: sp_logS([k], depth), reverse=True)[:pool_size]
    else:
        pool = cands
    obstruct = obstructing_primes(t)
    partials = {tuple(): 0.0}
    for _ in range(t):
        new = {}
        for ptup in partials:
            plist = list(ptup)
            for k in pool:
                if k in ptup or not admissible_add(plist, k, obstruct): continue
                cand = tuple(sorted(plist + [k]))
                if cand not in new: new[cand] = sp_logS(list(cand), depth)
        if not new: return None
        partials = dict(sorted(new.items(), key=lambda kv: kv[1], reverse=True)[:B])
    return list(max(partials, key=lambda c: S_of(list(c))))

def report(name, tup, dt):
    if tup is None: print(f"RESULT {name:16s} FAILED ({dt:.0f}s)"); return None
    s = S_of(tup); cl = sorted(set(SF(k) for k in tup))
    print(f"RESULT {name:16s} S={s:11.2f} logS={math.log(s):8.4f} classes={cl} tuple={tup} ({dt:.0f}s)")
    return {"tuple": tup, "S": s, "classes": cl}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=5)
    ap.add_argument("--window", type=int, default=10000)
    ap.add_argument("--beam", type=int, default=0, help="beam width (0 = greedy mode)")
    ap.add_argument("--pool", type=int, default=3000, help="candidate pool size for beam")
    ap.add_argument("--depth", type=int, default=25, help="small-prime truncation depth")
    a = ap.parse_args()
    print(f"# t={a.t} window={a.window} mode={'beam B='+str(a.beam) if a.beam else 'greedy'} pool={a.pool} depth={a.depth}")
    res = {}
    if a.beam:
        t0 = time.time(); tup = beam_solve(a.t, a.window, a.depth, a.beam, a.pool)
        r = report(f"beam_d{a.depth}", tup, time.time()-t0)
        if r: res["beam"] = r
    else:
        for name, fn in GREEDY.items():
            t0 = time.time(); res[name] = report(name, greedy_solve(fn, a.t, a.window), time.time()-t0)
    pickle.dump(res, open(f"qsq_round_t{a.t}.pkl", "wb"))

if __name__ == "__main__":
    main()

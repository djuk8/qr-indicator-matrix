# Minimal diameters of admissible q² + k constellations

Self-contained companion code for the note

> M. Vojvoda, *Minimal diameters of admissible q² + k constellations coincide
> with the classical admissible-tuple diameters* (2026).

**Claim.** For every t ≥ 2, the minimal diameter of a *(q²+k)-admissible*
prime-input t-tuple (one with singular series 𝔖 > 0) equals A008407(t), the
classical minimal admissible prime k-tuple diameter (OEIS
[A008407](https://oeis.org/A008407)).

The argument is elementary and both directions are unconditional — they concern
the singular series, not the existence of prime witnesses. This folder lets you
reproduce both directions in seconds; it depends only on `sympy` and needs no
dataset. Nothing here assumes the result: the admissibility predicates evaluate
the singular series directly.

## Files

| file | what it does |
|------|--------------|
| `admissibility.py` | core routines: `omega_p`, `singular_series`, `is_qsq_admissible`, `is_classically_admissible`, `has_qsq_translate`, and the CRT construction `construct_shift` |
| `verify_minimal_diameter.py` | the **upper bound**: takes a classical minimal tuple, applies the construction, and checks the translate is (q²+k)-admissible at the same diameter for t = 2..12; prints the t = 4 worked example; spot-checks the lemma |
| `extremal_frontier.py` | the **lower bound / independent check**: exhaustive minimal-diameter search over shapes, compared to A008407; parallelized and checkpointed |

## Quick start

```bash
pip install sympy
python verify_minimal_diameter.py          # construction + worked example, < 1 s
python extremal_frontier.py --tmax 11       # exhaustive frontier vs A008407
```

`verify_minimal_diameter.py` reproduces the note's worked example exactly: the
classical minimal 4-tuple {0, 2, 6, 8} shifts by **c = 10** to {10, 12, 16, 18},
which is (q²+k)-admissible with 𝔖 ≈ 35.67, and the smallest prime witness is
**q = 601**, giving the four primes 361211, 361213, 361217, 361219.

## How the two scripts cover the two directions

- **Upper bound (≤).** `verify_minimal_diameter.py` applies Proposition 3:
  given a classical minimal tuple H, the explicit shift c ≡ −1 − g_p (mod p)
  (with g_p a residue missed by H) makes H + c admissible at the same diameter.
  Verified for t = 2..12.

- **Lower bound (≥).** A (q²+k)-admissible tuple is classically admissible
  (the note's easy direction), so its diameter is at least A008407(t).
  `extremal_frontier.py` checks this computationally two ways: its default
  `--mode translate` finds the smallest diameter admitting a (q²+k) translate
  and matches A008407, and `--audit-equivalence` confirms on every shape in a
  bounded window that "admits a (q²+k) translate" and "classically admissible"
  coincide. `--mode brute` re-confirms small t by enumerating translates
  explicitly, without using the equivalence at all.

```bash
python extremal_frontier.py --tmax 7  --mode brute          # independent of the note
python extremal_frontier.py --tmax 7  --audit-equivalence   # the equivalence, checked
```

Admissibility here is **not** translation-invariant (it depends on the offsets
mod each prime), but the diameter is — which is why the frontier search ranges
over shapes *and* the existence of a translate, and why the construction shifts
a classical tuple into an admissible position.

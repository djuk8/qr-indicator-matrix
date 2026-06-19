**High-S Constellations in the Prime-Input q² + k Family: A Systematic Tabulation**

*A computational companion note*

**Mario Vojvoda**

*Independent researcher*

DrDjuk@proton.me

June 2026 (draft v0)

---

# Abstract

We tabulate high-density prime constellations of the form q, q² + k_1, …, q² + k_t,
where q ranges over primes and the offsets k_i are drawn from a fixed window
[−K, K]. Density is measured by the prime-input Bateman-Horn singular series S
of the companion paper [Vojvoda 2026]; the squarefree-class structure established
there reduces the search to a tractable beam search and the witness hunt to an
exact residue sieve. For each tuple size t = 2 … 7 we report the highest-S
admissible tuple found within K = 10⁴, its diameter, the smallest witness prime q,
a large (37-digit) witness, and a finite-sample Bateman-Horn check. The observed
witness rates match the predicted rates within ±1.1σ across all sizes (first 20000
primes q). This is, to
our knowledge, the first systematic tabulation of high-S constellations for this
family — the prime-input analogue of admissible-tuple tables for the classical
linear case. All constellations are exhibited explicitly; the large witnesses are
strong probable primes (BPSW + 25 Miller-Rabin rounds).

*Keywords: prime constellations, Bateman-Horn conjecture, quadratic residues,
singular series, computational number theory.*

---

# 1. Setup

For a tuple of offsets T = (k_1, …, k_t), call a prime q a **witness** if every
q² + k_i is prime. The constellation is then the t + 1 simultaneous primes
q, q² + k_1, …, q² + k_t. The prime-input Bateman-Horn heuristic predicts that
witnesses occur among primes q at asymptotic rate

  S(T) · ∏_i 1 / log(q² + k_i),

where S(T) is the prime-input singular series defined and derived in the companion
paper [Vojvoda 2026, §2]. A tuple is **admissible** when S(T) > 0; for this family
that requires every offset to be even (an odd offset makes q² + k_i even for every
odd prime q) and excludes the reducible class k = −m² (where q² − m² factors).

**What is being measured, and what is not.** A witness is a *simultaneous*-primality
event at t fixed quadratic offsets from a prime q. This is rare among primes, and S
quantifies that rarity; it is not a statement about prime density in an interval.
Near 10³⁷ the primes have density ≈ 1/85, so any width-10⁴ interval already contains
~120 primes — the content here is the simultaneity, not the clustering.

**Objective.** Raw S is unbounded (stacking one squarefree class −d, −4d, −9d, …
multiplies S without limit), so "maximal S" is well-posed only inside a fixed window
[−K, K], which caps each class at m²|d| ≤ K. We therefore tabulate, for each size t,
the highest-S admissible tuple found within a diameter budget K = 10⁴.

# 2. The Tabulation

Window K = 10⁴; S truncated at the first 10⁴ primes; offsets ordered as found.
Witness rates are the finite-sample check of [Vojvoda 2026, §4.3]: over the first
20000 primes q, the observed witness rate against the predicted rate
(1/N) · S · Σ_q ∏_i 1/log(q² + k_i). "dev" is the Poisson deviation of the observed
count.

| t | offsets | classes | S | diameter | smallest q | large witness q | digits | obs/pred | dev |
|---|---------|---------|---|----------|-----------|-----------------|--------|----------|-----|
| 2 | −6888, −1722 | −1722×2 | 59.8 | 5166 | 89 | 1000000000000000183 | 37 | 0.993 | −0.3σ |
| 3 | −6888, −5180, −1722 | −1295, −1722×2 | 446.8 | 5166 | 89 | 1000000000000155211 | 37 | 0.983 | −0.5σ |
| 4 | −6888, −4758, −1722, 4048 | 253, −1722×2, −4758 | 3356.7 | 10936 | 89 | 1000000000000337191 | 37 | 0.938 | −1.1σ |
| 5 | −6888, −4758, −1722, −398, 4048 | 253, −398, −1722×2, −4758 | 25016.6 | 10936 | 89 | 1000000000001299741 | 37 | 1.054 | +0.6σ |
| 6 | −6888, −5180, −4758, −1722, −398, 4048 | 253, −398, −1295, −1722×2, −4758 | 185863.0 | 10936 | 89 | 1000000000029709453 | 37 | 1.034 | +0.2σ |
| 7 | −6888, −6368, −5180, −4758, −1722, −398, 4048 | 253, −398×2, −1295, −1722×2, −4758 | 1360217.4 | 10936 | 89 | 1000000000598077943 | 37 | 1.038 | +0.2σ |

Two structural features are visible and worth stating plainly.

**Geometric growth of S is classical.** S grows by a near-constant factor ≈ 7.4 per
added offset (59.8 → 446.8 → 3356.7 → 25016.6 → 185863 → 1360217; successive ratios
7.47, 7.51, 7.45, 7.43, 7.32). This is the expected
consequence of multiplicativity: each added strong-class offset contributes roughly
its own singleton factor (the strongest singletons here are S(−1722) ≈ 7.74 and
S(−398) ≈ 7.32), and near-independent classes multiply. No new phenomenon is implied.

**Optimal composition depends on the window.** Within K = 10⁴ the best tuples use a
single stacked class pair (−1722, −6888 = 4·(−1722)) together with a spread of
distinct strong classes (−4758, −5180, +4048, −398), rather than several stacked
pairs. A wider window admits stronger singleton classes, shifting the optimum from
stacking toward spreading.

# 3. Validation

Across t = 2 … 7 the observed/predicted witness-rate ratios over the first 20000
primes q are 0.993, 0.983, 0.938, 1.054, 1.034, 1.038, with Poisson deviations
−0.3σ, −0.5σ, −1.1σ, +0.6σ, +0.2σ, +0.2σ. All six lie within ±1.1σ of unity,
consistent with sampling fluctuation and with the scatter band of
[Vojvoda 2026, §4.3]. As a robustness check, the same comparison at N = 2000 gave a
wider spread (ratios 0.957 … 1.200, up to ±1.4σ); increasing the sample tenfold
contracted every ratio toward 1 — the t = 5 ratio, the largest excursion at N = 2000
(1.200, +1.4σ), regressed to 1.054 (+0.6σ) — exactly the behaviour expected if the
N = 2000 deviations were sampling noise rather than systematic.

These are finite-sample consistency checks of a heuristic, not evidence about
asymptotic behaviour; they confirm that the algorithm's predictions track observation
at the scales tested.

These are finite-sample consistency checks of a heuristic, not evidence about
asymptotic behaviour; they confirm that the algorithm's predictions track observation
at the scales tested.

# 4. Certificates

The smallest and a large witness for the size-7 tuple — the highest-S tuple in the
table — are exhibited in full; the remaining certificates are in the released data.
All values were verified prime (strong probable prime at 37 digits).

**Tuple t = 7:** (−6888, −6368, −5180, −4758, −1722, −398, 4048).

Smallest witness q = 89 (prime):

  q² − 6888 = 1033
  q² − 6368 = 1553
  q² − 5180 = 2741
  q² − 4758 = 3163
  q² − 1722 = 6199
  q² −  398 = 7523
  q² + 4048 = 11969

Large witness q = 1000000000598077943 (19-digit prime; the seven values are 37-digit
strong probable primes):

  q² − 6888 = 1000000001196155886357697225903104361
  q² − 6368 = 1000000001196155886357697225903104881
  q² − 5180 = 1000000001196155886357697225903106069
  q² − 4758 = 1000000001196155886357697225903106491
  q² − 1722 = 1000000001196155886357697225903109527
  q² −  398 = 1000000001196155886357697225903110851
  q² + 4048 = 1000000001196155886357697225903115297

This is an eight-fold simultaneous-primality constellation (q together with seven
37-digit primes).

# 5. What is classical, what is new

**Classical / expected.** The geometric growth of S with tuple size (multiplicativity);
the residue-class sieve used to locate witnesses (the standard prime-k-tuple sieve,
here specialized to q² + k and reusing the obstructed-residue sets ±√(−k_i) mod p
that define ω_p); and the fact that the Bateman-Horn rate matches observation — a
heuristic, checked, not proved.

**New, to our knowledge.** A systematic tabulation of high-S constellations for the
prime-input q² + k family — the prime-input analogue of admissible-tuple tables for
the classical linear case; concrete witnessed constellations at small and 37-digit
scale; and the search → verify → sieve toolkit that makes the tabulation routine,
built on the squarefree-class structure of [Vojvoda 2026].

# 6. Methods and reproducibility

Three scripts, released with the companion paper's repository:

**tuple_search.py** — beam search over admissible offsets in [−K, K], scoring with
the vectorized prime-input singular series. The per-class indicators χ_d(p) and the
exact small-prime roots are precomputed once for the whole offset pool and reused
across every tuple, so scoring is vectorized after warm-up. The scorer is verified
bit-for-bit (relative error < 10⁻⁹) against the direct per-prime computation.

**constellation_verify.py** — computes S, runs the §4.3 finite-sample check, finds
the smallest witness, and hunts large witnesses with an exact residue sieve that
removes q whose residue mod a small prime p lands in an obstructed class
(q ≡ 0, or q ≡ ±√(−k_i)). The sieve provably removes no witness; a built-in check
confirms its survivors contain every brute-force witness in a test range. Primality
uses gmpy2 (BPSW + Miller-Rabin).

**results_table.py** — orchestrates the above into this tabulation, re-ranking the
search's top candidates at the reporting precision before selecting each row, and
emitting the table and full certificates.

Environment: CPython 3.12, NumPy 2.4, gmpy2 2.3 (GMP). All tuple searches ran at
truncation P = 2000 for ranking; reported S and witness rates use P = 10⁴.

# 7. Limitations

The tabulated tuples are the best *found* by beam search, not proven maximal. The
size-t rows are produced by an extending beam search and share structure across
sizes; they are not independent discoveries. The witness-rate checks are finite-sample
(N = 2000, to be tightened) and consistency-level, not asymptotic evidence. Large
witnesses (≥ 20 digits, q ≳ 4·10⁹) are strong probable primes rather than certified
primes; a record claim should either remain in the BPSW-certified range
(values < 2⁶⁴) or ECPP-certify the published winners. Novelty is stated to the best
of our knowledge of the surveyed literature.

# References

M. Vojvoda, Squarefree-Class Structure in Quadratic-Residue Indicator Matrices and a
Vectorized Computation of Prime-Input Singular Series. 2026.

P. T. Bateman and R. A. Horn, A heuristic asymptotic formula concerning the
distribution of prime numbers. *Mathematics of Computation* **16** (1962), 363–367.

T. J. Engelsma, Permissible patterns (tables of minimal-diameter admissible
k-tuples). Online tables, http://www.opertech.com/primes/k-tuples.html.

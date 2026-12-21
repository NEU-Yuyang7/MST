# MST Benchmark Report

Generated: 2026-12-21 14:27:31

## Metric Definitions

### ξ — Component Shrinkage Factor

```
ξ_i = C_i / C_{i+1}  (ratio of component counts before/after step i)

boruvka  per round:      theory lower bound  ξ ≥ 2
BMS      per super-step: theory value        ξ = 2^t

The final step is excluded: it always ends at C = 1, so it is truncated,
and including it makes ∏ξ_i = n, i.e. the geometric mean over k steps
is exactly n^(1/k) regardless of the shrinkage pattern.

Steps        actual vs. theory P = ⌈log₂ n / t⌉ (bms)
ξ_full       geometric mean of the non-final ξ_i, vs. ξ_theory
min ξ_full   smallest non-final ξ_i (the ξ ≥ 2 test for boruvka)
N/A          only one step, so no full step to measure
Scans/edge   bms: t · Σ M_i / m  (M_i = edges entering step i; upper bound)
             boruvka: rounds     (each round scans all m edges)
Carried      bms: largest m'_i, edges carried from a super-step into the
             next after compression; c = largest m'_i / A_i, A_i = the
             components those edges touch. Condition (H) of the analysis
             asks m'_i <= c * A_i for a constant c; 0 carried satisfies it.
```

### t̂ — Normalised Throughput (ops/ms)

```
t̂ = θ₀(n, m) / T_mean

T_mean = MST construction time only, measured inside each binary with
         steady_clock after parsing and before printing. It does NOT
         include reading the graph file or writing the MST out.

boruvka / par_T*:  θ₀ = m · log₂(n)              [O(m log n)]
bms:               θ₀ = m · (log₂ n)^(2/3)        [O(m log^{2/3} n)]

Note: (log₂ n)^(2/3) means the whole log₂(n) raised to power 2/3,
      NOT log₂(n^(2/3)).

t̂ → constant as n increases  ⟹  bound is empirically tight.

Both θ₀ carry the m term, so t̂ is comparable across densities.
```

### Trials formula

```
trials = max(min_trials, min(max_trials, floor((T/k − parse) / algo)))

T     = total target time (ms) for this size
k     = number of algorithms compared
parse = fixed cost of reading the graph, paid ONCE per (size, algorithm)
algo  = slowest per-repeat MST construction time (ms) for this size

Trials are in-process repeats (--repeat), so the graph is parsed once
and each extra trial costs only `algo`. The first repeat is discarded
as a warm-up.
Defaults: min_trials = 3, max_trials = 60
```

## ξ Results (Shrinkage Factor)

*Ranges (e.g. 2–3) mean the value differed between graph instances. ξ_full is averaged over instances; min ξ_full is the smallest seen. Scans/edge is edge work per input edge: t·ΣM_i/m for bms (an upper bound; M_i is the edge list entering step i), rounds for boruvka (each round scans all m edges). Carried is the largest number of edges carried into a following super-step (bms), c the largest carried/components ratio. Like ξ these depend only on the graph.*

| Size | n | m | algo | Steps | Steps (theory P) | ξ_full | min ξ_full | ξ_theory | t | Scans/edge | Carried | c |
|------|---|---|------|-------|------------------|--------|------------|----------|---|------------|---------|---|
| logn_1m | 1,000,000 | 13,815,510 | bms | 2 | 3 | **10109.10** | 9708.74 | 256.0 | 8 | 2.92 | 1 | 0.50 |
| logn_1m | 1,000,000 | 13,815,510 | boruvka | 8–9 | — | **5.74** | 2.00 | 2.0 |  | 8.33 |  |  |
| | | | | | | | | | | | | |
| logn_1m_ties | 1,000,000 | 13,815,510 | bms | 3 | 3 | **446.38** | 194.40 | 256.0 | 8 | 2.70 | 0 |  |
| logn_1m_ties | 1,000,000 | 13,815,510 | boruvka | 8 | — | **6.07** | 4.00 | 2.0 |  | 8.00 |  |  |
| | | | | | | | | | | | | |
| logn_1m_small | 1,000,000 | 13,815,510 | bms | 2 | 3 | **9638.36** | 8547.01 | 256.0 | 8 | 2.67 | 0 |  |
| logn_1m_small | 1,000,000 | 13,815,510 | boruvka | 8–9 | — | **5.80** | 2.00 | 2.0 |  | 8.33 |  |  |
| | | | | | | | | | | | | |

## t̂ and Timing Results

*Mean (ms) is MST construction only, measured inside each binary with steady_clock after parsing and before printing. Overhead (ms) is everything the process did outside the timed region — spawning, loading the binary, parsing the graph, printing, and for the algorithms that mutate their input, the per-repeat copy of the edge vector. It is paid once per (size, algorithm), is excluded from the comparison, and is NOT parse cost alone — which is why it differs between algorithms on the same input.*

*Graph instances per size: 3 (seeds 42…44). Mean pools all instances. σ is the spread of individual runs; σ_inst is the standard deviation of the per-instance means, i.e. variation across random graphs (0 with a single instance).*

*vs boruvka = boruvka mean / algo mean; vs bms = bms mean / algo mean. Ratios > 1 indicate the algorithm is faster than the reference.*

| Size | n | m | trials | algo | Mean (ms) | σ | σ_inst | Overhead (ms) | t̂ (ops/ms) | vs boruvka | vs bms |
|------|---|---|--------|------|-----------|---|--------|---------------|-----------|-----------|--------|
| logn_1m | 1,000,000 | 13,815,510 | 18 | boruvka | 2639.13 | 99.98 | 121.24 | 3458 | **104339** | — | 0.64× |
| logn_1m | 1,000,000 | 13,815,510 | 18 | kruskal | 1549.69 | 5.87 | 7.08 | 4798 | **177690** | 1.70× | 1.10× |
| logn_1m | 1,000,000 | 13,815,510 | 18 | filter_kruskal | 711.66 | 30.76 | 37.32 | 4711 | **386932** | 3.71× | 2.39× |
| logn_1m | 1,000,000 | 13,815,510 | 18 | prim | 6376.38 | 74.55 | 90.34 | 3411 | **43185** | 0.41× | 0.27× |
| logn_1m | 1,000,000 | 13,815,510 | 18 | bms | 1698.41 | 29.42 | 35.56 | 4772 | **59798** | 1.55× | — |
| | | | | | | | | | | | |
| logn_1m_ties | 1,000,000 | 13,815,510 | 18 | boruvka | 2828.54 | 171.74 | 207.77 | 2896 | **97352** | — | 0.55× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 18 | kruskal | 3434.47 | 28.33 | 34.38 | 4245 | **80177** | 0.82× | 0.45× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 18 | filter_kruskal | 3709.58 | 24.77 | 30.05 | 4209 | **74231** | 0.76× | 0.42× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 18 | prim | 6312.44 | 48.82 | 58.87 | 2866 | **43623** | 0.45× | 0.25× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 18 | bms | 1554.20 | 22.03 | 26.49 | 4252 | **65346** | 1.82× | — |
| | | | | | | | | | | | |
| logn_1m_small | 1,000,000 | 13,815,510 | 17 | boruvka | 2523.35 | 60.80 | 73.16 | 2957 | **109127** | — | 0.62× |
| logn_1m_small | 1,000,000 | 13,815,510 | 17 | kruskal | 2871.96 | 2.68 | 3.21 | 4287 | **95880** | 0.88× | 0.55× |
| logn_1m_small | 1,000,000 | 13,815,510 | 17 | filter_kruskal | 769.51 | 5.89 | 6.81 | 4248 | **357846** | 3.28× | 2.04× |
| logn_1m_small | 1,000,000 | 13,815,510 | 17 | prim | 6823.71 | 57.45 | 69.52 | 2957 | **40354** | 0.37× | 0.23× |
| logn_1m_small | 1,000,000 | 13,815,510 | 17 | bms | 1566.13 | 53.11 | 64.27 | 4231 | **64849** | 1.61× | — |
| | | | | | | | | | | | |

## Convergence Analysis (Sparse series: logn_10k, logn_30k, logn_100k, logn_300k, logn_1m)

t̂ stabilising → complexity bound is tight. ξ_full (non-final steps only) is compared against 2^t for bms; min ξ_full ≥ 2 is the Borůvka bound.

| n | steps bms (P) | ξ_full (bms) | 2^t | min ξ_full (boruvka) | t̂_bms | t̂_boruvka |
|---|---------------|--------------|-----|----------------------|-------|----------|
| 1,000,000 | 2 (3) | 10109.10 | 256.0 | 2.00 | 59798 | 104339 |

# MST Benchmark Report

Generated: 2026-12-08 16:10:21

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
| logn_1m | 1,000,000 | 13,815,510 | 4 | boruvka | 3480.68 | 337.97 | 214.26 | 3368 | **79112** | — | 0.70× |
| logn_1m | 1,000,000 | 13,815,510 | 4 | kruskal | 1429.45 | 87.91 | 9.42 | 4380 | **192637** | 2.43× | 1.72× |
| logn_1m | 1,000,000 | 13,815,510 | 4 | filter_kruskal | 818.85 | 170.75 | 166.73 | 4291 | **336282** | 4.25× | 3.00× |
| logn_1m | 1,000,000 | 13,815,510 | 4 | prim | 6257.14 | 225.19 | 52.22 | 3424 | **44008** | 0.56× | 0.39× |
| logn_1m | 1,000,000 | 13,815,510 | 4 | bms | 2453.49 | 656.28 | 75.41 | 4348 | **41395** | 1.42× | — |
| logn_1m | 1,000,000 | 13,815,510 | 4 | par_T2 | 2416.56 | 57.46 | 62.53 | 3241 | **113949** | 1.44× | 1.02× |
| logn_1m | 1,000,000 | 13,815,510 | 4 | par_T4 | 1657.50 | 50.66 | 46.75 | 3261 | **166132** | 2.10× | 1.48× |
| | | | | | | | | | | | |
| logn_1m_ties | 1,000,000 | 13,815,510 | 4 | boruvka | 2893.19 | 246.54 | 288.90 | 2772 | **95177** | — | 0.71× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 4 | kruskal | 3097.18 | 37.73 | 20.63 | 3627 | **88908** | 0.93× | 0.66× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 4 | filter_kruskal | 3512.55 | 201.45 | 93.75 | 3615 | **78395** | 0.82× | 0.58× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 4 | prim | 6567.94 | 485.50 | 445.84 | 2840 | **41926** | 0.44× | 0.31× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 4 | bms | 2043.90 | 245.66 | 40.52 | 3629 | **49690** | 1.42× | — |
| logn_1m_ties | 1,000,000 | 13,815,510 | 4 | par_T2 | 2133.53 | 112.05 | 130.30 | 2879 | **129066** | 1.36× | 0.96× |
| logn_1m_ties | 1,000,000 | 13,815,510 | 4 | par_T4 | 1411.99 | 73.01 | 83.28 | 2877 | **195019** | 2.05× | 1.45× |
| | | | | | | | | | | | |
| logn_1m_small | 1,000,000 | 13,815,510 | 5 | boruvka | 2825.01 | 289.58 | 342.25 | 2921 | **97474** | — | 0.84× |
| logn_1m_small | 1,000,000 | 13,815,510 | 5 | kruskal | 2681.81 | 19.28 | 5.15 | 3619 | **102679** | 1.05× | 0.89× |
| logn_1m_small | 1,000,000 | 13,815,510 | 5 | filter_kruskal | 940.05 | 135.26 | 159.74 | 3881 | **292927** | 3.01× | 2.54× |
| logn_1m_small | 1,000,000 | 13,815,510 | 5 | prim | 6556.46 | 305.51 | 289.87 | 2980 | **41999** | 0.43× | 0.36× |
| logn_1m_small | 1,000,000 | 13,815,510 | 5 | bms | 2383.11 | 697.37 | 820.24 | 3860 | **42617** | 1.19× | — |
| logn_1m_small | 1,000,000 | 13,815,510 | 5 | par_T2 | 2350.88 | 54.84 | 57.45 | 2819 | **117133** | 1.20× | 1.01× |
| logn_1m_small | 1,000,000 | 13,815,510 | 5 | par_T4 | 1613.91 | 44.37 | 29.38 | 2775 | **170619** | 1.75× | 1.48× |
| | | | | | | | | | | | |

## Convergence Analysis (Sparse series: logn_10k, logn_30k, logn_100k, logn_300k, logn_1m)

t̂ stabilising → complexity bound is tight. ξ_full (non-final steps only) is compared against 2^t for bms; min ξ_full ≥ 2 is the Borůvka bound.

| n | steps bms (P) | ξ_full (bms) | 2^t | min ξ_full (boruvka) | t̂_bms | t̂_boruvka |
|---|---------------|--------------|-----|----------------------|-------|----------|
| 1,000,000 | 2 (3) | 10109.10 | 256.0 | 2.00 | 41395 | 79112 |

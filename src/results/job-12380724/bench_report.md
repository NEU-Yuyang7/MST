# MST Benchmark Report

Generated: 2026-12-03 20:02:55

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
| logn_10k | 10,000 | 92,103 | bms | 2 | 3 | **554.03** | 416.67 | 64.0 | 6 | 2.01 | 0 |  |
| logn_10k | 10,000 | 92,103 | boruvka | 5–6 | — | **5.44** | 4.00 | 2.0 |  | 5.67 |  |  |
| | | | | | | | | | | | | |
| logn_30k | 30,000 | 309,268 | bms | 2 | 3 | **1021.63** | 882.35 | 128.0 | 7 | 2.34 | 0 |  |
| logn_30k | 30,000 | 309,268 | boruvka | 6–7 | — | **5.17** | 3.50 | 2.0 |  | 6.33 |  |  |
| | | | | | | | | | | | | |
| logn_100k | 100,000 | 1,151,292 | bms | 2 | 3 | **2196.97** | 1818.18 | 128.0 | 7 | 2.34 | 0 |  |
| logn_100k | 100,000 | 1,151,292 | boruvka | 6–7 | — | **5.70** | 3.98 | 2.0 |  | 6.33 |  |  |
| | | | | | | | | | | | | |
| logn_300k | 300,000 | 3,783,461 | bms | 2 | 3 | **4291.98** | 3947.37 | 128.0 | 7 | 2.71 | 1 | 0.50 |
| logn_300k | 300,000 | 3,783,461 | boruvka | 7–8 | — | **5.74** | 4.00 | 2.0 |  | 7.67 |  |  |
| | | | | | | | | | | | | |
| logn_1m | 1,000,000 | 13,815,510 | bms | 2 | 3 | **10109.10** | 9708.74 | 256.0 | 8 | 2.92 | 1 | 0.50 |
| logn_1m | 1,000,000 | 13,815,510 | boruvka | 8–9 | — | **5.74** | 2.00 | 2.0 |  | 8.33 |  |  |
| | | | | | | | | | | | | |

## t̂ and Timing Results

*Mean (ms) is MST construction only, measured inside each binary with steady_clock after parsing and before printing. Overhead (ms) is everything the process did outside the timed region — spawning, loading the binary, parsing the graph, printing, and for the algorithms that mutate their input, the per-repeat copy of the edge vector. It is paid once per (size, algorithm), is excluded from the comparison, and is NOT parse cost alone — which is why it differs between algorithms on the same input.*

*Graph instances per size: 3 (seeds 42…44). Mean pools all instances. σ is the spread of individual runs; σ_inst is the standard deviation of the per-instance means, i.e. variation across random graphs (0 with a single instance).*

*vs boruvka = boruvka mean / algo mean; vs bms = bms mean / algo mean. Ratios > 1 indicate the algorithm is faster than the reference.*

| Size | n | m | trials | algo | Mean (ms) | σ | σ_inst | Overhead (ms) | t̂ (ops/ms) | vs boruvka | vs bms |
|------|---|---|--------|------|-----------|---|--------|---------------|-----------|-----------|--------|
| logn_10k | 10,000 | 92,103 | 60 | boruvka | 5.38 | 0.40 | 0.48 | 53 | **227535** | — | 0.92× |
| logn_10k | 10,000 | 92,103 | 60 | kruskal | 6.24 | 0.12 | 0.08 | 81 | **196233** | 0.86× | 0.79× |
| logn_10k | 10,000 | 92,103 | 60 | filter_kruskal | 2.95 | 0.17 | 0.20 | 110 | **414682** | 1.82× | 1.68× |
| logn_10k | 10,000 | 92,103 | 60 | prim | 16.29 | 0.35 | 0.33 | 62 | **75129** | 0.33× | 0.30× |
| logn_10k | 10,000 | 92,103 | 60 | bms | 4.94 | 0.22 | 0.21 | 61 | **104497** | 1.09× | — |
| logn_10k | 10,000 | 92,103 | 60 | par_T2 | 13.93 | 1.37 | 1.65 | 69 | **87825** | 0.39× | 0.35× |
| logn_10k | 10,000 | 92,103 | 60 | par_T4 | 9.14 | 0.70 | 0.82 | 67 | **133950** | 0.59× | 0.54× |
| | | | | | | | | | | | |
| logn_30k | 30,000 | 309,268 | 60 | boruvka | 22.51 | 1.35 | 1.63 | 109 | **204336** | — | 0.80× |
| logn_30k | 30,000 | 309,268 | 60 | kruskal | 23.07 | 0.30 | 0.09 | 141 | **199377** | 0.98× | 0.78× |
| logn_30k | 30,000 | 309,268 | 60 | filter_kruskal | 9.82 | 0.34 | 0.37 | 216 | **468312** | 2.29× | 1.83× |
| logn_30k | 30,000 | 309,268 | 60 | prim | 61.00 | 0.93 | 0.98 | 116 | **75400** | 0.37× | 0.30× |
| logn_30k | 30,000 | 309,268 | 60 | bms | 18.00 | 0.40 | 0.36 | 174 | **103914** | 1.25× | — |
| logn_30k | 30,000 | 309,268 | 60 | par_T2 | 47.09 | 3.67 | 4.45 | 149 | **97681** | 0.48× | 0.38× |
| logn_30k | 30,000 | 309,268 | 60 | par_T4 | 30.03 | 2.34 | 2.59 | 125 | **153151** | 0.75× | 0.60× |
| | | | | | | | | | | | |
| logn_100k | 100,000 | 1,151,292 | 60 | boruvka | 112.10 | 6.93 | 8.43 | 356 | **170583** | — | 0.82× |
| logn_100k | 100,000 | 1,151,292 | 60 | kruskal | 95.15 | 0.81 | 0.92 | 530 | **200981** | 1.18× | 0.96× |
| logn_100k | 100,000 | 1,151,292 | 60 | filter_kruskal | 43.44 | 2.28 | 2.76 | 780 | **440242** | 2.58× | 2.11× |
| logn_100k | 100,000 | 1,151,292 | 60 | prim | 295.25 | 1.49 | 0.98 | 391 | **64768** | 0.38× | 0.31× |
| logn_100k | 100,000 | 1,151,292 | 60 | bms | 91.67 | 3.78 | 3.86 | 590 | **81762** | 1.22× | — |
| logn_100k | 100,000 | 1,151,292 | 60 | par_T2 | 146.63 | 7.52 | 9.14 | 336 | **130418** | 0.76× | 0.63× |
| logn_100k | 100,000 | 1,151,292 | 60 | par_T4 | 94.42 | 5.88 | 5.83 | 293 | **202534** | 1.19× | 0.97× |
| | | | | | | | | | | | |
| logn_300k | 300,000 | 3,783,461 | 33 | boruvka | 527.86 | 21.56 | 26.25 | 938 | **130411** | — | 0.76× |
| logn_300k | 300,000 | 3,783,461 | 33 | kruskal | 344.22 | 2.32 | 1.09 | 1859 | **199986** | 1.53× | 1.17× |
| logn_300k | 300,000 | 3,783,461 | 33 | filter_kruskal | 156.77 | 7.53 | 9.10 | 1754 | **439102** | 3.37× | 2.56× |
| logn_300k | 300,000 | 3,783,461 | 33 | prim | 1283.89 | 45.14 | 54.82 | 1026 | **53617** | 0.41× | 0.31× |
| logn_300k | 300,000 | 3,783,461 | 33 | bms | 401.89 | 30.60 | 34.80 | 1746 | **65125** | 1.31× | — |
| logn_300k | 300,000 | 3,783,461 | 33 | par_T2 | 586.03 | 19.52 | 22.46 | 965 | **117467** | 0.90× | 0.69× |
| logn_300k | 300,000 | 3,783,461 | 33 | par_T4 | 374.74 | 19.02 | 12.95 | 1011 | **183695** | 1.41× | 1.07× |
| | | | | | | | | | | | |
| logn_1m | 1,000,000 | 13,815,510 | 6 | boruvka | 2360.07 | 46.68 | 55.42 | 3339 | **116677** | — | 0.65× |
| logn_1m | 1,000,000 | 13,815,510 | 6 | kruskal | 1344.63 | 2.58 | 2.91 | 3974 | **204788** | 1.76× | 1.15× |
| logn_1m | 1,000,000 | 13,815,510 | 6 | filter_kruskal | 592.90 | 26.31 | 31.24 | 3986 | **464439** | 3.98× | 2.61× |
| logn_1m | 1,000,000 | 13,815,510 | 6 | prim | 6532.05 | 73.70 | 73.89 | 3366 | **42156** | 0.36× | 0.24× |
| logn_1m | 1,000,000 | 13,815,510 | 6 | bms | 1544.77 | 83.61 | 80.04 | 3871 | **65745** | 1.53× | — |
| logn_1m | 1,000,000 | 13,815,510 | 6 | par_T2 | 2387.45 | 53.53 | 52.24 | 3275 | **115338** | 0.99× | 0.65× |
| logn_1m | 1,000,000 | 13,815,510 | 6 | par_T4 | 1647.47 | 64.07 | 44.21 | 3283 | **167144** | 1.43× | 0.94× |
| | | | | | | | | | | | |

## Convergence Analysis (Sparse series: logn_10k, logn_30k, logn_100k, logn_300k, logn_1m)

t̂ stabilising → complexity bound is tight. ξ_full (non-final steps only) is compared against 2^t for bms; min ξ_full ≥ 2 is the Borůvka bound.

| n | steps bms (P) | ξ_full (bms) | 2^t | min ξ_full (boruvka) | t̂_bms | t̂_boruvka |
|---|---------------|--------------|-----|----------------------|-------|----------|
| 10,000 | 2 (3) | 554.03 | 64.0 | 4.00 | 104497 | 227535 |
| 30,000 | 2 (3) | 1021.63 | 128.0 | 3.50 | 103914 | 204336 |
| 100,000 | 2 (3) | 2196.97 | 128.0 | 3.98 | 81762 | 170583 |
| 300,000 | 2 (3) | 4291.98 | 128.0 | 4.00 | 65125 | 130411 |
| 1,000,000 | 2 (3) | 10109.10 | 256.0 | 2.00 | 65745 | 116677 |

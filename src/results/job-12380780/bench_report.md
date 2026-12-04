# MST Benchmark Report

Generated: 2026-12-03 20:32:22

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
| rootlo_30k | 30,000 | 1,299,038 | bms | 1 | 3 | **N/A** | N/A | 128.0 | 7 | 2.33 |  |  |
| rootlo_30k | 30,000 | 1,299,038 | boruvka | 6 | — | **5.51** | 4.02 | 2.0 |  | 6.00 |  |  |
| | | | | | | | | | | | | |
| roothi_30k | 30,000 | 5,196,152 | bms | 1 | 3 | **N/A** | N/A | 128.0 | 7 | 2.33 |  |  |
| roothi_30k | 30,000 | 5,196,152 | boruvka | 6 | — | **5.07** | 4.00 | 2.0 |  | 6.00 |  |  |
| | | | | | | | | | | | | |
| rootlo_100k | 100,000 | 7,905,694 | bms | 1 | 3 | **N/A** | N/A | 128.0 | 7 | 2.33 |  |  |
| rootlo_100k | 100,000 | 7,905,694 | boruvka | 7 | — | **5.87** | 4.00 | 2.0 |  | 7.00 |  |  |
| | | | | | | | | | | | | |
| roothi_100k | 100,000 | 31,622,776 | bms | 1 | 3 | **N/A** | N/A | 128.0 | 7 | 2.33 |  |  |
| roothi_100k | 100,000 | 31,622,776 | boruvka | 7 | — | **5.87** | 3.97 | 2.0 |  | 7.00 |  |  |
| | | | | | | | | | | | | |

## t̂ and Timing Results

*Mean (ms) is MST construction only, measured inside each binary with steady_clock after parsing and before printing. Overhead (ms) is everything the process did outside the timed region — spawning, loading the binary, parsing the graph, printing, and for the algorithms that mutate their input, the per-repeat copy of the edge vector. It is paid once per (size, algorithm), is excluded from the comparison, and is NOT parse cost alone — which is why it differs between algorithms on the same input.*

*Graph instances per size: 2 (seeds 42…43). Mean pools all instances. σ is the spread of individual runs; σ_inst is the standard deviation of the per-instance means, i.e. variation across random graphs (0 with a single instance).*

*vs boruvka = boruvka mean / algo mean; vs bms = bms mean / algo mean. Ratios > 1 indicate the algorithm is faster than the reference.*

| Size | n | m | trials | algo | Mean (ms) | σ | σ_inst | Overhead (ms) | t̂ (ops/ms) | vs boruvka | vs bms |
|------|---|---|--------|------|-----------|---|--------|---------------|-----------|-----------|--------|
| rootlo_30k | 30,000 | 1,299,038 | 60 | boruvka | 80.72 | 0.65 | 0.81 | 345 | **239333** | — | 0.80× |
| rootlo_30k | 30,000 | 1,299,038 | 60 | kruskal | 102.78 | 0.56 | 0.72 | 555 | **187970** | 0.79× | 0.63× |
| rootlo_30k | 30,000 | 1,299,038 | 60 | filter_kruskal | 31.80 | 1.00 | 1.33 | 870 | **607541** | 2.54× | 2.03× |
| rootlo_30k | 30,000 | 1,299,038 | 60 | prim | 329.40 | 4.23 | 5.89 | 409 | **58653** | 0.25× | 0.20× |
| rootlo_30k | 30,000 | 1,299,038 | 60 | bms | 64.55 | 3.18 | 4.37 | 574 | **121713** | 1.25× | — |
| rootlo_30k | 30,000 | 1,299,038 | 60 | par_T2 | 176.63 | 2.03 | 1.31 | 321 | **109385** | 0.46× | 0.37× |
| rootlo_30k | 30,000 | 1,299,038 | 60 | par_T4 | 100.85 | 1.04 | 0.09 | 364 | **191575** | 0.80× | 0.64× |
| | | | | | | | | | | | |
| roothi_30k | 30,000 | 5,196,152 | 25 | boruvka | 308.00 | 4.16 | 5.81 | 1205 | **250908** | — | 0.98× |
| roothi_30k | 30,000 | 5,196,152 | 25 | kruskal | 447.56 | 3.46 | 4.35 | 2024 | **172670** | 0.69× | 0.67× |
| roothi_30k | 30,000 | 5,196,152 | 25 | filter_kruskal | 132.04 | 1.76 | 2.27 | 2081 | **585299** | 2.33× | 2.28× |
| roothi_30k | 30,000 | 5,196,152 | 25 | prim | 1608.67 | 7.82 | 9.56 | 1302 | **48040** | 0.19× | 0.19× |
| roothi_30k | 30,000 | 5,196,152 | 25 | bms | 301.63 | 2.84 | 3.70 | 2100 | **104184** | 1.02× | — |
| roothi_30k | 30,000 | 5,196,152 | 25 | par_T2 | 706.82 | 9.51 | 4.90 | 1228 | **109336** | 0.44× | 0.43× |
| roothi_30k | 30,000 | 5,196,152 | 25 | par_T4 | 396.05 | 3.93 | 2.11 | 1211 | **195127** | 0.78× | 0.76× |
| | | | | | | | | | | | |
| rootlo_100k | 100,000 | 7,905,694 | 15 | boruvka | 769.70 | 14.83 | 17.49 | 1825 | **170601** | — | 0.74× |
| rootlo_100k | 100,000 | 7,905,694 | 15 | kruskal | 701.38 | 0.86 | 0.83 | 2632 | **187218** | 1.10× | 0.81× |
| rootlo_100k | 100,000 | 7,905,694 | 15 | filter_kruskal | 209.30 | 2.88 | 3.88 | 2609 | **627371** | 3.68× | 2.71× |
| rootlo_100k | 100,000 | 7,905,694 | 15 | prim | 2663.08 | 16.36 | 21.56 | 1848 | **49308** | 0.29× | 0.21× |
| rootlo_100k | 100,000 | 7,905,694 | 15 | bms | 567.61 | 19.59 | 27.09 | 2553 | **90669** | 1.36× | — |
| rootlo_100k | 100,000 | 7,905,694 | 15 | par_T2 | 992.37 | 8.17 | 10.63 | 1785 | **132320** | 0.78× | 0.57× |
| rootlo_100k | 100,000 | 7,905,694 | 15 | par_T4 | 574.17 | 4.27 | 4.02 | 1806 | **228697** | 1.34× | 0.99× |
| | | | | | | | | | | | |
| roothi_100k | 100,000 | 31,622,776 | 3 | boruvka | 3070.31 | 49.64 | 64.08 | 7229 | **171072** | — | 0.75× |
| roothi_100k | 100,000 | 31,622,776 | 3 | kruskal | 3026.53 | 1.69 | 1.62 | 8084 | **173547** | 1.01× | 0.76× |
| roothi_100k | 100,000 | 31,622,776 | 3 | filter_kruskal | 792.00 | 9.85 | 12.49 | 8115 | **663185** | 3.88× | 2.92× |
| roothi_100k | 100,000 | 31,622,776 | 3 | prim | 12911.36 | 53.49 | 68.66 | 7262 | **40681** | 0.24× | 0.18× |
| roothi_100k | 100,000 | 31,622,776 | 3 | bms | 2311.99 | 5.84 | 7.27 | 7884 | **89041** | 1.33× | — |
| roothi_100k | 100,000 | 31,622,776 | 3 | par_T2 | 3895.61 | 46.44 | 58.53 | 7161 | **134829** | 0.79× | 0.59× |
| roothi_100k | 100,000 | 31,622,776 | 3 | par_T4 | 2223.80 | 20.02 | 25.70 | 7127 | **236191** | 1.38× | 1.04× |
| | | | | | | | | | | | |

## Convergence Analysis (Sparse series: logn_10k, logn_30k, logn_100k, logn_300k, logn_1m)

t̂ stabilising → complexity bound is tight. ξ_full (non-final steps only) is compared against 2^t for bms; min ξ_full ≥ 2 is the Borůvka bound.

| n | steps bms (P) | ξ_full (bms) | 2^t | min ξ_full (boruvka) | t̂_bms | t̂_boruvka |
|---|---------------|--------------|-----|----------------------|-------|----------|

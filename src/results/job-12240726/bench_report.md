# MST Benchmark Report

Generated: 2026-11-29 19:47:54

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
| logn_10k | 10,000 | 92,103 | bms | 2 | 3 | **592.95** | 416.67 | 64.0 | 6 | 2.01 | 0 |  |
| logn_10k | 10,000 | 92,103 | boruvka | 5–6 | — | **5.63** | 4.05 | 2.0 |  | 5.50 |  |  |
| | | | | | | | | | | | | |
| logn_30k | 30,000 | 309,268 | bms | 2 | 3 | **976.89** | 882.35 | 128.0 | 7 | 2.34 | 0 |  |
| logn_30k | 30,000 | 309,268 | boruvka | 6 | — | **5.28** | 4.02 | 2.0 |  | 6.00 |  |  |
| | | | | | | | | | | | | |
| logn_100k | 100,000 | 1,151,292 | bms | 2 | 3 | **2045.45** | 1818.18 | 128.0 | 7 | 2.34 | 0 |  |
| logn_100k | 100,000 | 1,151,292 | boruvka | 6 | — | **5.71** | 3.98 | 2.0 |  | 6.00 |  |  |
| | | | | | | | | | | | | |
| logn_300k | 300,000 | 3,783,461 | bms | 2 | 3 | **4354.64** | 3947.37 | 128.0 | 7 | 2.72 | 1 | 0.50 |
| logn_300k | 300,000 | 3,783,461 | boruvka | 7–8 | — | **5.87** | 4.00 | 2.0 |  | 7.50 |  |  |
| | | | | | | | | | | | | |
| logn_1m | 1,000,000 | 13,815,510 | bms | 2 | 3 | **10009.01** | 9708.74 | 256.0 | 8 | 2.67 | 0 |  |
| logn_1m | 1,000,000 | 13,815,510 | boruvka | 8 | — | **6.03** | 3.99 | 2.0 |  | 8.00 |  |  |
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
| | | | | | | | | | | | |
| | | | | | | | | | | | |
| | | | | | | | | | | | |
| | | | | | | | | | | | |
| | | | | | | | | | | | |
| | | | | | | | | | | | |
| | | | | | | | | | | | |

## Convergence Analysis (Sparse series: logn_10k, logn_30k, logn_100k, logn_300k, logn_1m)

t̂ stabilising → complexity bound is tight. ξ_full (non-final steps only) is compared against 2^t for bms; min ξ_full ≥ 2 is the Borůvka bound.

| n | steps bms (P) | ξ_full (bms) | 2^t | min ξ_full (boruvka) | t̂_bms | t̂_boruvka |
|---|---------------|--------------|-----|----------------------|-------|----------|
| 10,000 | 2 (3) | 592.95 | 64.0 | 4.05 | 0 | 0 |
| 30,000 | 2 (3) | 976.89 | 128.0 | 4.02 | 0 | 0 |
| 100,000 | 2 (3) | 2045.45 | 128.0 | 3.98 | 0 | 0 |
| 300,000 | 2 (3) | 4354.64 | 128.0 | 4.00 | 0 | 0 |
| 1,000,000 | 2 (3) | 10009.01 | 256.0 | 3.99 | 0 | 0 |

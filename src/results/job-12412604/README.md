# Job 12412604 — maxcomp probe, six sizes, 30 seeds

Explorer, exclusive node, `scratch/maxcomp-probe` @ `75429d2`.
Report generated 2026-12-04 20:07:10. 180 instances.

The run the paper's Condition (H) numbers come from. It extends job 12398241
to four more sizes chosen to straddle the points where `t = ceil((log2 n)^(2/3))`
crosses an integer — `logn_26k` and `logn_360k` sit just below a boundary,
`logn_30k` and `logn_400k` just above.

Reproduce with:

    sbatch cluster/maxcomp_probe.sbatch \
        --sizes logn_26k,logn_30k,logn_300k,logn_360k,logn_400k,logn_1m \
        --n-seeds 30

## Files

| file | what it holds |
|---|---|
| `maxcomp_probe.csv` | one row per (size, seed), as the job wrote it |
| `maxcomp_probe.md` | the job's own report, as it wrote it |
| `carry_comps.csv` | component counts behind each carry — see below |

The first two are the job's output unmodified.

## Carry-over and Condition (H)

| carried m'₁ | instances |
|---:|---:|
| 0 | 144 |
| 1 | 31 |
| **3** | **5** |

The five are `logn_300k` seed 71 and `logn_360k` seeds 42, 47, 53 and 60.

Condition (H) bounds m'ᵢ against the active component count Aᵢ, which the
probe's CSV does not record — it has `carry_1` but not `carry_comps`. The
binary writes both to the `bms_xi` stderr JSON, so `carry_comps.csv` was
recovered by replaying the 36 carrying instances locally from the same
`src/bin_probe` build the job used.

Every replayed instance was checked against `maxcomp_probe.csv` on four
independently measured fields — `C_after_1`, `maxcomp_after_1`, `M_2` and
`carry_1` — and all 36 matched exactly, which is what establishes that the
replay is the same computation. bms is deterministic: there is no RNG in
`BMSBoruvka.cpp`, and `gen` is seeded.

Result, all 36:

| carried m'₁ | components A₁ | c = m'₁/A₁ | instances |
|---:|---:|---:|---:|
| 1 | 2 | 0.500 | 31 |
| **3** | **3** | **1.000** | **5** |

Three edges over three components is a triangle of super-nodes, the smallest
configuration that survives deduplication with more than one edge. So the
observed bound on this data is **c = 1**, not c ≤ 0.5. This is the measurement
behind issue #7 and the §4.3 correction.

The 144 carry = 0 instances are omitted from `carry_comps.csv`: the binary
pushes a component count of 0 when nothing is carried, so the ratio is not
defined rather than measured.

## What this does not establish

Five instances out of 180, and the largest carry seen is three. There is still
no instance where (H) does real work, because every size here runs at
d̄ = 2 ln n, well above the connectivity threshold. The sparser group in
[PR #8](https://github.com/NEU-Yuyang7/MST/pull/8) is meant to find one, and
may well move the constant again — so c = 1 is the largest value yet observed,
not a settled bound.

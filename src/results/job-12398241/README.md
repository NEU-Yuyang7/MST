# Job 12398241 — maxcomp probe, logn_300k and logn_1m, 20 seeds

Explorer, exclusive node, `scratch/maxcomp-probe` @ `177fa97`.
Report generated 2026-12-04 11:12:11. 40 instances.

Asks whether `t = ceil((log2 n)^(2/3))` is large enough for one super-step to
contract the giant component, and what the extra round costs when it is not.

Reproduce with:

    sbatch cluster/maxcomp_probe.sbatch

(the sbatch defaults are `--sizes logn_300k,logn_1m --n-seeds 20 --repeats 10`,
which is what this job ran.)

## Files

| file | what it holds |
|---|---|
| `maxcomp_probe.csv` | one row per (size, seed), as the job wrote it |
| `maxcomp_probe.md` | the job's own report, as it wrote it |
| `carry_comps.csv` | component counts behind each carry — see below |

The first two are the job's output unmodified.

## Carry-over and Condition (H)

Super-step 1 left the giant component incomplete in 8 of 20 `logn_300k`
instances and 1 of 20 `logn_1m` instances. Carry picks out exactly those:

| carried m'₁ | instances |
|---:|---:|
| 0 | 31 |
| 1 | 9 |

Condition (H) bounds m'ᵢ against the active component count Aᵢ, which the
probe's CSV does not record — it has `carry_1` but not `carry_comps`. The
binary writes both to the `bms_xi` stderr JSON, so `carry_comps.csv` was
recovered by replaying the 9 carrying instances locally from the same
`src/bin_probe` build the job used.

Every replayed instance was checked against `maxcomp_probe.csv` on four
independently measured fields — `C_after_1`, `maxcomp_after_1`, `M_2` and
`carry_1` — and all 9 matched exactly, which is what establishes that the
replay is the same computation. bms is deterministic: there is no RNG in
`BMSBoruvka.cpp`, and `gen` is seeded.

Result, all 9:

| carried m'₁ | components A₁ | c = m'₁/A₁ | instances |
|---:|---:|---:|---:|
| 1 | 2 | 0.500 | 9 |

So this job on its own supports c ≤ 0.5. The larger run, job 12412604,
does not — it reaches three edges over three components, c = 1.0. See
issue #7.

The 31 carry = 0 instances are omitted from `carry_comps.csv`: the binary
pushes a component count of 0 when nothing is carried, so the ratio is not
defined rather than measured.

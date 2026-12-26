# Job 12769913 — Group C, 3 seeds, the control for the trial-budget fix

Explorer, exclusive node, 2026-12-21 13:29:40 – 14:27:31 (58 minutes).
Nine instances: `logn_1m`, `logn_1m_ties`, `logn_1m_small` at seeds 42–44.

Reproduce with:

    sbatch cluster/run_bench.sbatch \
        --sizes logn_1m,logn_1m_ties,logn_1m_small \
        --target-sec 600 --no-par --n-seeds 3

(the arguments the log records; the sbatch's own `--time=04:00:00` was ample
for 58 minutes, and `--time=02:00:00` would queue sooner on a repeat.)

Run on the **pre-fix** `calc_trials` — one trial count per size, taken from
the slowest algorithm — which is what makes it a control for #14 rather than
a test of it. The exact commit is not recorded in the log; `paper` was at
`a2fbc4c` at the time, and the log's `slowest algo=… → 18 trials` lines
confirm the old scheme whatever the commit.

## Files

| file | what it holds |
|---|---|
| `bench_timing.csv` | one row per (case, algorithm), as the job wrote it |
| `bench_xi.csv` | per-instance ξ rows, as the job wrote it |
| `bench_report.md` | the job's own report, as it wrote it |
| `../../../logs/bench-12769913.out` | the Slurm log |

All four are the job's output unmodified. The log is kept because it carries
the probe block and the `→ N trials` lines, which the CSVs do not, and every
number below is derived from it.

## Why this run exists

Issue #11: adding prim to the suite cut the trial count for everything else,
because one count per size was computed from the slowest algorithm. This job
measures Group C at an honest count without the fix, by raising the budget to
600 s and dropping the parallel variants, so there is something to check the
fix against that the fix did not produce.

It reached 18 trials at `logn_1m` and `logn_1m_ties`, 17 at `logn_1m_small`.

## It supersedes job 12502832

That run measured the same three cases at 4–5 trials. It is archived
alongside this one, in `../job-12502832/`, so the comparison below can be
checked rather than taken on trust — see its README for why its numbers
should not be quoted.

**The two jobs ran on different nodes** — 12502832 on c3029, this one on
c3156 — so no single pair of numbers is a clean before-and-after. What makes
the comparison readable anyway is that the changes go *both ways*, and which
way they go is predicted by how noisy the old measurement was:

| case | algorithm | old mean | old σ/mean | new mean | new σ/mean | change |
|---|---|---:|---:|---:|---:|---:|
| `logn_1m` | boruvka | 3480.7 | 9.7% | 2639.1 | 3.8% | −24.2% |
| | kruskal | 1429.5 | 6.1% | 1549.7 | 0.4% | **+8.4%** |
| | filter_kruskal | 818.9 | 20.9% | 711.7 | 4.3% | −13.1% |
| | prim | 6257.1 | 3.6% | 6376.4 | 1.2% | **+1.9%** |
| | bms | 2453.5 | 26.7% | 1698.4 | 1.7% | −30.8% |
| `logn_1m_ties` | boruvka | 2893.2 | 8.5% | 2828.5 | 6.1% | −2.2% |
| | kruskal | 3097.2 | 1.2% | 3434.5 | 0.8% | **+10.9%** |
| | filter_kruskal | 3512.5 | 5.7% | 3709.6 | 0.7% | **+5.6%** |
| | prim | 6567.9 | 7.4% | 6312.4 | 0.8% | −3.9% |
| | bms | 2043.9 | 12.0% | 1554.2 | 1.4% | −24.0% |
| `logn_1m_small` | boruvka | 2825.0 | 10.3% | 2523.3 | 2.4% | −10.7% |
| | kruskal | 2681.8 | 0.7% | 2872.0 | 0.1% | **+7.1%** |
| | filter_kruskal | 940.0 | 14.4% | 769.5 | 0.8% | −18.1% |
| | prim | 6556.5 | 4.7% | 6823.7 | 0.8% | **+4.1%** |
| | bms | 2383.1 | 29.3% | 1566.1 | 3.4% | −34.3% |

Every algorithm that was *already stable* in 12502832 — kruskal at 0.7–6.1%,
prim at 3.6–7.4% — moved between −3.9% and +10.9%, mostly upward. That spread
is the node-and-conditions difference, and it is the control on the
comparison. Every algorithm that was *noisy* came down, and the size of the
fall tracks how noisy it was: bms, at 12.0–29.3%, falls 24.0–34.3%.

A slower node would push everything one way. This pushes the noisy ones down
and leaves the stable ones alone, which is what inflated means look like:
at 4 trials the first repeat is discarded as warm-up, so each mean rests on
three timed repeats, and three cannot average out an occasional slow one.
bms is worst affected because its per-repeat time is the most variable.

One ranking flips: at `logn_1m_small` 12502832 put kruskal ahead of boruvka
by 0.49σ — no result at all — and this job puts boruvka ahead by 5.7σ.

**Do not quote a bms number from a run whose `trials` column is under ~15.**

## What it says about the fix

Driving the per-algorithm `calc_trials` from #14 with this job's own probe
numbers, at the same 600 s budget:

| | prim | boruvka | kruskal | filter_kruskal | bms |
|---|---:|---:|---:|---:|---:|
| this job (measured) | 18 | 18 | 18 | 18 | 18 |
| per-algorithm (computed) | **18** | 45 | 60 | 60 | 60 |

Prim's count does not move: the slowest algorithm is the one the old scheme
sized for, so it keeps exactly its budget and the others stop being starved
on its behalf. Projected total over the three cases goes 42.2 → 77.5 min,
×1.84.

Measured wall clock for the timing phase was 45.3 min against 42.2 projected
for the old scheme, consistently about 7% over, which is the discarded
warm-up repeat that `overhead + trials × algo` does not count.

## Equal weights — the one input class where bms wins

`logn_1m_ties` gives every edge the same weight. Means over 18 trials:

| | bms | boruvka | kruskal | filter_kruskal | prim |
|---|---:|---:|---:|---:|---:|
| ms | **1554.2** | 2828.5 | 3434.5 | 3709.6 | 6312.4 |

Filter-Kruskal loses to bms by 2.39×, inverting the Group A/B result where it
beat bms by 1.68–2.92× on all nine inputs. The natural reading is that
Filter-Kruskal's partition has nothing to discriminate on when no weight is
smaller than another, so the filter does no useful work and it falls behind
even plain Kruskal. 12502832 showed the same ordering at 4 trials.

Two limits on that claim. The run was `--no-par`, so it ranks bms against the
sequential algorithms only; par_T4's sole Group C number (1411.99 ms at ties)
comes from 12502832, i.e. from the budget this job discredits. Settling bms
against par_T4 on equal weights needs a Group C run with the parallel
variants on.

# Job 12502832 — Group C, 3 seeds — SUPERSEDED, do not quote

Explorer, exclusive node. Report generated 2026-12-08 16:10:21.
`logn_1m`, `logn_1m_ties`, `logn_1m_small` at seeds 42–44, with the parallel
variants on.

**This run is archived for reference only. Job 12769913 measures the same
three cases properly and supersedes it.** It is here so the drift recorded in
`../job-12769913/README.md` can be checked against the data rather than taken
on trust.

## Why it should not be quoted

It ran at **4 trials** (5 at `logn_1m_small`), which is the problem issue #11
describes: `calc_trials` computed one count per size from the slowest
algorithm, so adding prim — about 6.3 s per repeat at this size — cut the
count for every other algorithm to what prim could afford. The first repeat
is discarded as warm-up, so these means rest on three timed repeats each.

bms suffers most, because its per-repeat time is the most variable of the
algorithms tested — σ/mean of 12.0%, 26.7% and 29.3% here against 1.4%, 1.7%
and 3.4% in 12769913 at 17–18 trials. Its means fall 24.0%, 30.8% and 34.3%
between the two runs.

That comparison is confounded: the two jobs ran on different nodes, c3029
here and c3156 there. The reason it is still readable is that the changes go
*both ways*, and which way is predicted by how stable the measurement was
here. Kruskal (σ/mean 0.7–6.1%) and prim (3.6–7.4%) move between −3.9% and
+10.9%, mostly upward — that band is the node difference. Everything noisy
falls, by an amount tracking how noisy it was. A slower node would move
everything one way; this moves the unstable ones down and leaves the stable
ones where they are, which is the signature of means inflated by a slow
repeat the three-repeat sample could not average out. The full
algorithm-by-algorithm table is in `../job-12769913/README.md`.

One ranking in this job is an artefact: at `logn_1m_small` it puts kruskal
ahead of boruvka by 0.49σ, which is not a result at all, and 12769913 puts
boruvka ahead by 5.7σ.

## What is still usable

The ξ rows in `bench_xi.csv` are structural — component counts, super-step
counts, carry flags — and do not depend on the trial count, so they stand.

The parallel timings (`par_T2`, `par_T4`) are the only Group C numbers for
those variants anywhere, because 12769913 ran `--no-par`. They are subject to
exactly the same four-trial problem, so `par_T4`'s 1411.99 ms at
`logn_1m_ties` should be treated as unmeasured rather than as a result —
which matters, because it is the one number standing between bms and an
outright win on equal weights. A Group C run with the parallel variants on,
after #14 merges, settles it.

## Files

| file | what it holds |
|---|---|
| `bench_timing.csv` | one row per (case, algorithm), as the job wrote it |
| `bench_xi.csv` | per-instance ξ rows, as the job wrote it |
| `bench_report.md` | the job's own report, as it wrote it |

All three are the job's output unmodified. The Slurm log is kept at
`../../../logs/bench-12502832.out`.

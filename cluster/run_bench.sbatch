#!/bin/bash
#SBATCH --job-name=mst-bench
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclusive
#SBATCH --output=logs/bench-%j.out
#SBATCH --error=logs/bench-%j.err

# ---------------------------------------------------------------------------
# MST benchmark — Slurm batch job
#
# Submit from the repository root:
#     mkdir -p logs
#     sbatch cluster/run_bench.sbatch
#
# Anything after the script name is passed straight through to run_bench.py,
# so a one-off run needs no edit to this file:
#     sbatch cluster/run_bench.sbatch --sizes logn_10k,logn_30k,logn_100k,logn_300k,logn_1m --n-seeds 3
#
# Because argparse keeps the last occurrence of an option, a passed-through
# flag overrides the default set below — e.g. `--target-sec 600` wins over the
# `--target-sec 300` in section 4. Slurm's own options still belong before the
# script name: `sbatch --time=01:00:00 cluster/run_bench.sbatch --xi-only`.
#
# Watch it:   squeue --me
# Tail it:    tail -f logs/bench-<jobid>.out
# Cancel it:  scancel <jobid>
#
# Notes on the #SBATCH settings above:
#   --cpus-per-task=8  must be >= the largest --par-threads value (default 4).
#   --exclusive        gives you the whole node. Timing numbers are worthless
#                      if another job is competing for memory bandwidth, so
#                      keep this even though it costs more queue time.
#   --mem=32G          the largest inputs are roothi_100k (~685 MB of text,
#                      31.6M edges) and the logn_1m cases (~327 MB, 13.8M
#                      edges). Peak resident memory is prim on roothi_100k:
#                      the edge list (~0.5 GB), its adjacency array (~0.5 GB)
#                      and a lazy heap that can hold up to 2m entries
#                      (~1 GB), about 2-3 GB in all. 32G is ample headroom.
#   --time=04:00:00    generous. Shorten it once you know the real runtime —
#                      shorter jobs are scheduled sooner.
# ---------------------------------------------------------------------------

set -euo pipefail

echo "=== Job $SLURM_JOB_ID on $(hostname) ==="
echo "Started: $(date)"

# --- 1. Toolchain ----------------------------------------------------------
# No modules needed on this cluster: the system compiler is GCC 11.5.0, which
# has C++17, <bits/stdc++.h> (GCC-only) and OpenMP. If you move this script to
# a cluster whose default compiler is older than GCC 9, or is Clang, you will
# need `module load` lines here — `module spider gcc` finds the candidates.
echo "--- Toolchain ---"
g++ --version | head -1
python3 --version

# Fail early and loudly rather than part-way through a 4-hour job.
# TMPDIR is not guaranteed to be set, and `set -u` above would abort on it.
PROBE_DIR="${TMPDIR:-/tmp}"
printf '#include <bits/stdc++.h>\n#include <omp.h>\nint main(){std::vector<int> v{1};return omp_get_max_threads()>0?0:1;}\n' > "$PROBE_DIR/probe.cpp"
if ! g++ -O2 -std=c++17 -fopenmp "$PROBE_DIR/probe.cpp" -o "$PROBE_DIR/probe"; then
    echo "ERROR: compiler cannot build C++17 + bits/stdc++.h + OpenMP" >&2
    exit 1
fi
echo "Toolchain OK"

# --- 2. Where to work ------------------------------------------------------
# The job works in $SLURM_SUBMIT_DIR/src and writes generated graphs to
# src/data/ underneath it. There is no SCRATCH option (an earlier version of
# this comment claimed there was): to keep the data off a quota-limited home
# directory, clone the repository onto your scratch filesystem and submit
# from that checkout.
#
# A full single-seed set is roughly 600 MB, but --n-seeds K multiplies every
# per-case file by K, and the 1m cases dominate at ~327 MB each: the three
# logn_1m weight-distribution cases at --n-seeds 3 are about 2.9 GB on their
# own. Data files are reused when they already exist, so a repeat run adds
# nothing.
#
# Slurm copies the batch script to a spool directory before running it, so
# ${BASH_SOURCE[0]} points at /var/spool/.../slurm_script rather than this
# repository. SLURM_SUBMIT_DIR is the directory sbatch was run from, which is
# what we want; the BASH_SOURCE form is the fallback for running this script
# directly outside Slurm.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

if [[ ! -d "$REPO_ROOT/src" ]]; then
    echo "ERROR: no src/ under '$REPO_ROOT'. Submit with 'sbatch cluster/run_bench.sbatch'" >&2
    echo "       from the repository root, so SLURM_SUBMIT_DIR points at it." >&2
    exit 1
fi

cd "$REPO_ROOT/src"

echo "--- Working in $(pwd) ---"
df -h . | tail -1

# --- 3. Pin threads --------------------------------------------------------
# run_bench.py sets OMP_NUM_THREADS per measurement, so do NOT set it here.
# These two stop OpenMP threads migrating between cores mid-run, which
# otherwise adds variance to the par_T* numbers.
export OMP_PROC_BIND=close
export OMP_PLACES=cores

# --- 4. Build, generate, run ----------------------------------------------
# --target-sec 300: the trial count is (target_sec/k - overhead) / algo, where
# algo is the slowest per-repeat time at that size. At 1m that is par_T2 at
# ~950 ms and overhead is ~2.7 s, so 60 s would give about 7 trials and 300 s
# gives 49 — which is what job 11805997 measured. The smaller sizes hit the
# 60-trial cap either way.
#
# (Not, as this comment used to claim, because parsing costs ~17.5 s. That
# figure included writing n-1 MST edges, which --quiet suppresses; the parse
# is ~1.2 s for the 113 MB graph.)
#
# "$@" forwards whatever followed the script name on the sbatch line. It comes
# last so those flags override the defaults above rather than the other way
# round. Echoed first so the log records what was actually run — the defaults
# below are no longer the whole story once this is used.
if [[ $# -gt 0 ]]; then
    echo "--- Extra arguments: $* ---"
fi

python3 run_bench.py \
    --build \
    --gen \
    --target-sec 300 \
    --par-threads 2,4 \
    --xi-repeats 3 \
    --output-dir "results/job-${SLURM_JOB_ID}" \
    "$@"

echo "Finished: $(date)"
echo "Results in: $REPO_ROOT/src/results/job-${SLURM_JOB_ID}"

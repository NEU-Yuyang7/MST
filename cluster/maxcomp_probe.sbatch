#!/bin/bash
#SBATCH --job-name=mst-maxcomp
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --exclusive
#SBATCH --output=logs/maxcomp-%j.out
#SBATCH --error=logs/maxcomp-%j.err

# ---------------------------------------------------------------------------
# Is `t` large enough to contract the giant component in one super-step?
#
# Submit from the repository root:
#     mkdir -p logs
#     sbatch cluster/maxcomp_probe.sbatch
#
# Anything after the script name is passed through to maxcomp_probe.py:
#     sbatch cluster/maxcomp_probe.sbatch --sizes logn_1m --n-seeds 30
#
# Watch it:   squeue --me
# Tail it:    tail -f logs/maxcomp-<jobid>.out
# Cancel it:  scancel <jobid>
#
# Why these #SBATCH settings differ from run_bench.sbatch:
#   --cpus-per-task=4  nothing here is parallel; 4 is just elbow room.
#   --exclusive        kept, and it is the whole point of running this on the
#                      cluster rather than a laptop. The local attempt put the
#                      effect of raising t at -1.0% with a per-seed spread of
#                      -10% to +11% — noise an order of magnitude larger than
#                      the signal. An exclusive node is what makes the timing
#                      column worth reading.
#   --mem=32G          graphs are written to TMPDIR one at a time, so the
#                      footprint is one parsed graph: ~1.5 GB at logn_1m.
#                      32G matches the other job for consistency.
#   --time=03:00:00    a logn_300k seed takes ~55 s end to end on a laptop
#                      (generate, probe, sweep t, time both settings); a
#                      logn_1m seed is several times that. 20 seeds at each
#                      size should land near 90 min, so 3 h is real slack.
# ---------------------------------------------------------------------------

set -euo pipefail

echo "=== Job $SLURM_JOB_ID on $(hostname) ==="
echo "Started: $(date)"

# --- 1. Toolchain ----------------------------------------------------------
echo "--- Toolchain ---"
g++ --version | head -1
python3 --version

# --- 2. Where to work ------------------------------------------------------
# Slurm copies the batch script to a spool directory, so ${BASH_SOURCE[0]}
# does not point into the repository. SLURM_SUBMIT_DIR is the directory
# sbatch was run from, which must be the repository root.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    REPO_ROOT="$SLURM_SUBMIT_DIR"
else
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

if [[ ! -d "$REPO_ROOT/src" ]]; then
    echo "ERROR: no src/ under '$REPO_ROOT'. Submit with" >&2
    echo "       'sbatch cluster/maxcomp_probe.sbatch' from the repo root." >&2
    exit 1
fi

cd "$REPO_ROOT/src"
echo "--- Working in $(pwd) ---"
BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
COMMIT="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "--- Branch: $BRANCH @ $COMMIT ---"

# Graphs are written here one at a time and deleted after each seed.
# Node-local scratch is both faster and kinder to the shared filesystem.
WORKDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
echo "--- Graph workdir: $WORKDIR ---"
df -h "$WORKDIR" | tail -1

# --- 3. Run ----------------------------------------------------------------
# "$@" comes last so passed-through flags override these defaults.
if [[ $# -gt 0 ]]; then
    echo "--- Extra arguments: $* ---"
fi

python3 maxcomp_probe.py \
    --build \
    --sizes logn_300k,logn_1m \
    --n-seeds 20 \
    --repeats 10 \
    --workdir "$WORKDIR" \
    --output-dir "results/job-${SLURM_JOB_ID}" \
    "$@"

echo "Finished: $(date)"
echo "Results in: $REPO_ROOT/src/results/job-${SLURM_JOB_ID}"

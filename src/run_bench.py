#!/usr/bin/env python3
"""
run_bench.py — MST Benchmark: ξ (shrinkage factor) + t̂ (normalised throughput)
=================================================================================

Two core metrics:

  ξ (xi)
    Per-step / per-round component shrinkage factor.
      ξ_i = C_i / C_{i+1}
    boruvka : theory lower bound  ξ ≥ 2     (each round halves components)
    BMS     : theory per super-step  ξ = 2^t

    The final step is EXCLUDED from every reported ξ statistic. It always
    ends at C = 1, so it is truncated rather than a full step, and including
    it makes the product of all ξ_i telescope to C_0 / 1 = n: the geometric
    mean over k steps would then be exactly n^(1/k) whatever the shrinkage
    pattern was, i.e. a step count in disguise. Reported instead:

      steps         actual steps vs. theory P = ⌈log₂ n / t⌉ (bms)
      ξ_full        geometric mean of ξ over the non-final steps,
                    compared against 2^t (bms)
      min ξ_full    smallest non-final ξ — the direct test of ξ ≥ 2 (boruvka)

    A run with a single step has no full step; ξ_full is then N/A.
    xi_geomean (all steps, = n^(1/k)) stays in bench_xi.csv for reference only.

  t̂ (t_hat) — normalised throughput
    t̂ = θ₀(n, m) / T_mean   [theoretical ops per millisecond]

    T_mean is MST CONSTRUCTION TIME ONLY. Each binary times itself with
    steady_clock after parsing the graph and before printing the MST, and
    reports the result on stderr; this script reads that number. Timing whole
    processes instead measured text I/O: on the 1m case ~18 s of the ~19 s
    total, which swamped every algorithmic difference. Most of that was
    *writing* the MST, which --quiet now suppresses; parsing alone is ~1.2 s
    for the 113 MB 1m graph.

    boruvka / par_T*:  θ₀ = m · log₂(n)              [O(m log n)]
    bms:               θ₀ = m · (log₂ n)^(2/3)        [O(m log^{2/3} n)]

    t̂ → constant as n grows  ⟹  bound is empirically tight.

    Both θ₀ carry the m term, so t̂ is comparable across densities and
    between bms and Borůvka. (θ₀ for bms used to be n · (log₂ n)^(2/3); with
    no m term, dense graphs read ~10× lower than sparse ones purely as an
    artifact of the formula. On the sparse series, m = 5n, so the change
    only rescales t̂ by 5.) The convergence table uses the sparse series.

Graph instances (--n-seeds K):
    Each case is generated K times with seeds seed, seed+1, …, seed+K-1 and
    every algorithm is timed on every instance. Reported means pool all
    instances; σ_inst is the standard deviation of the per-instance means,
    i.e. variation across random graphs rather than across repeated runs.

Trials formula:
    trials = max(min_trials, min(max_trials, floor((T/k − parse) / algo)))
    where T = target_ms and k = number of algorithms, with `parse` and `algo`
    both measured for the algorithm being sized. Each algorithm gets an equal
    share T/k of the total budget and spends it on itself, so the trial count
    is per (size, algorithm): a slow algorithm in the suite no longer costs
    the fast ones their trials.

Usage:
  python3 run_bench.py [--build] [--gen] [--target-sec N] [--sizes S] [options]

Options:
  --build            Compile all binaries
  --gen              Generate test data
  --target-sec N     Total timing budget per size (seconds, default 30)
  --min-trials N     Minimum trials per algorithm (default 3)
  --max-trials N     Maximum trials per algorithm (default 60)
  --par-threads S    Threads for parallel_boruvka, comma-separated (default 2,4)
  --output-dir D     Results directory (default ./results)
  --sizes S          Only run specified size tags, comma-separated
  --skip-verify      Skip correctness check
  --xi-only          Collect ξ data only, skip multi-trial timing
  --xi-repeats N     Number of ξ collection repeats per test case (default 3)
  --seed N           Random seed for gen (default 42)
  --n-seeds K        Independent graph instances per case (default 1)
"""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
BIN_DIR    = SCRIPT_DIR
DATA_DIR   = SCRIPT_DIR / "data"

SOURCES = {
    "boruvka":        SCRIPT_DIR / "boruvka.cpp",
    "parallel":       SCRIPT_DIR / "parallel_boruvka.cpp",
    "bms":            SCRIPT_DIR / "BMSBoruvka.cpp",
    # ξ trace comes from the same source as the timed bms, compiled with
    # -DBMS_XI. The old bms_instrumented.cpp skipped the final super-step
    # (it jumped to `done` once the MST was complete), so it under-counted
    # steps on sparse graphs and recorded nothing at all on dense ones.
    "bms_xi":         SCRIPT_DIR / "BMSBoruvka.cpp",
    "boruvka_xi":     SCRIPT_DIR / "boruvka_xi.cpp",
    "kruskal":        SCRIPT_DIR / "kruskal.cpp",
    "filter_kruskal": SCRIPT_DIR / "filter_kruskal.cpp",
    "prim":           SCRIPT_DIR / "prim.cpp",
    "gen":            SCRIPT_DIR / "gen.cpp",
}

# ── Test cases ─────────────────────────────────────────────────────────────────
# (tag, n, m, extra_gen_args)
#
# Density is set by mean degree d̄ = 2m/n, at 2·ln n, √n/2 and 2·√n. The two
# reference points do NOT have equal standing, and it is worth being exact
# about which is which:
#
#   d̄ = ln n   A THEOREM. The Erdős–Rényi sharp threshold: below it a uniform
#              random graph is a.a.s. disconnected. Not negotiable.
#
#              It does double duty here. Fredman–Tarjan is O(m·β(m,n)) with
#              β(m,n) = min{i : log^(i) n ≤ m/n}, so once m/n ≥ log n — i.e.
#              d̄ ≥ 2 log n — β collapses to 1 and MST is already O(m) by a
#              1987 comparison-based algorithm. Group A sits within a constant
#              factor of that point (natural log puts d̄ = 27.6 at n = 10⁶
#              against 39.9 for base 2, so just under it).
#
#   d̄ = √n     A CHOICE, not a convention. There is no standard sparse/dense
#              boundary at √n. What is standard is coarser: sparse means
#              m = O(n) or O(n polylog n), dense means m = Θ(n²) or
#              m = Ω(n^(1+ε)). The real qualitative line behind those is
#              polylogarithmic vs polynomial growth in d̄ — no amount of
#              iterating logs reaches n^ε — and √n is one representative of
#              the polynomial side, chosen because m = Θ(n^1.5) is the
#              geometric mean of n and n² and is still reachable at n ≤ 10⁵.
#              n^(1/3) or n^(2/3) would be defensible too.
#
# Note that "beyond any polylog" is asymptotic and weak at these sizes: √n
# overtakes (log₂ n)² only at n ≈ 10^4.8 and (log₂ n)³ not until n ≈ 10^8.8, so
# across 10⁴–10⁶ it sits between the square and the cube of the log. The case
# for 2√n is that it is decisively past m = 50n (d̄ 632 against 100), not that
# it is qualitatively elsewhere.
#
# Previously the suite used m = 5n ("sparse") and m = 50n ("dense"). Neither
# dense case cleared √n — at n = 10⁵, d̄ = 100 against √n = 316 — so m = 50n is
# a constant factor denser, not asymptotically denser, and cannot show BMS
# degrading toward O(m log n). The m = 5n series sat *below* ln n from n = 10⁵
# up, so those graphs were connected only because gen imposed a Hamiltonian
# path on them.
#
# NOTE: a data file is reused whenever test_<tag>.txt exists, so changing the
# n or m of an existing tag silently reads the old graph. Every case whose
# size changed therefore has a new tag.
#
# Group A — convergence series, d̄ = 2 ln n (m = n ln n). The n-scaling series
# for ξ and t̂. Above the connectivity threshold, so these are true G(n, m).
#
# Group B — density triples at fixed n, spanning ln n → √n → above √n. Group A
# supplies each triple's lowest-density member, so only two new cases per n.
#
# Group C — weight distributions at d̄ = 2 ln n, the same density as Group A.
# `logn_1m` (Group A) is the random-weight control, so only the two skewed
# distributions are new cases. Generated unforced, so they are true G(n, m)
# like the control. This is where the weight-distribution result (bms vs
# Filter-Kruskal on low-entropy weights) is measured.
#
# Group D — the legacy weight-distribution cases at m = 5n (d̄ = 10). Kept
# only for comparability with jobs 11742193 and 11805997, which measured the
# original 2.11× bms result on 1m_ties against `1m`. They sit below the
# connectivity threshold and need gen's forced Hamiltonian path, so they are
# not uniform random graphs; quote Group C, not these.
TEST_CASES = [
    # Group A — d̄ = 2 ln n
    ("logn_10k",    10_000,      92_103, []),
    ("logn_30k",    30_000,     309_268, []),
    ("logn_100k",  100_000,   1_151_292, []),
    ("logn_300k",  300_000,   3_783_461, []),
    ("logn_1m",  1_000_000,  13_815_510, []),
    # Group B — d̄ = √n/2 and 2√n
    ("rootlo_30k",  30_000,   1_299_038, []),
    ("roothi_30k",  30_000,   5_196_152, []),
    ("rootlo_100k", 100_000,  7_905_694, []),
    ("roothi_100k", 100_000, 31_622_776, []),
    # Group C — weight distributions at d̄ = 2 ln n; control is logn_1m
    ("logn_1m_ties",  1_000_000, 13_815_510, ["--weights", "uniform"]),
    ("logn_1m_small", 1_000_000, 13_815_510, ["--weights", "small"]),
    # Group D — legacy weight distributions at d̄ = 10 (forced connected)
    ("1m",      1_000_000,   5_000_000, []),
    ("1m_ties",  1_000_000,   5_000_000, ["--weights", "uniform"]),
    ("1m_small", 1_000_000,   5_000_000, ["--weights", "small"]),
    # roadNet-CA: pre-converted from SNAP via convert_snap.py
    # n=1,965,206  m=2,766,607  (real-world sparse graph, m ≈ 1.4n)
    # Generate with:  python3 convert_snap.py roadNet-CA.txt --output data/test_roadnet_ca.txt
    # Then add to TEST_CASES by uncommenting the line below:
    # ("roadnet_ca", 1_965_206, 2_766_607, []),   # real-world; use --sizes roadnet_ca
]

# Group A: the n-scaling series used by the convergence table. One density
# regime (d̄ = 2 ln n), so t̂ across these rows varies with n alone.
SPARSE_SERIES = ("logn_10k", "logn_30k", "logn_100k", "logn_300k", "logn_1m")

# Cases generated with gen --connected. gen imposes a random Hamiltonian path
# before filling the rest uniformly, so a forced graph is
# `path ∪ G(n, m-n+1)`: every vertex has degree >= 2 and the degree
# distribution is roughly 2 + Poisson(d̄-2) rather than Poisson(d̄). That is
# only acceptable where it is unavoidable.
#
# Group D sits at d̄ = 10 against ln(10⁶) = 13.8, where a uniform graph is
# a.a.s. disconnected, so the path is doing structural work and must stay.
# Groups A, B and C are at or above 2 ln n, where P(disconnected) ≈ n·e^(-d̄)
# = 1/n, so they are generated unforced and are true uniform random graphs.
# A disconnected draw is not a failure — every algorithm computes the MSF and
# the weights still agree — it is merely unlikely.
FORCE_CONNECTED = frozenset({"1m", "1m_ties", "1m_small"})

# Graph instance seeds, set from --seed / --n-seeds in main. SEEDS[0] is the
# base seed; its data file keeps the original name test_<tag>.txt.
SEEDS = [42]

COMPILE_FLAGS = ["-O2", "-std=c++17"]

# Defaults for --min-trials / --max-trials. MIN_TRIALS is also the fallback
# when a (case, algorithm) never reached the probe, which only happens if its
# data file went missing between the probe and the timing pass.
MIN_TRIALS = 3
MAX_TRIALS = 60

# ── Utilities ─────────────────────────────────────────────────────────────────
def log(msg, level="INFO"):
    print(f"[{time.strftime('%H:%M:%S')}] {level:5s}  {msg}", flush=True)


TIMEOUT_RC = 124   # conventional exit status for a timed-out command


def run_cmd(cmd, *, stdin=None, capture_out=False, capture_err=False,
            env=None, timeout=600):
    """
    Run cmd, returning (returncode, stdout, stderr).

    A timeout returns TIMEOUT_RC rather than raising. An uncaught
    TimeoutExpired here used to abort the entire benchmark with a traceback —
    one binary looping on one graph would destroy a multi-hour job after
    everything else had already succeeded. Callers decide what a timeout means.
    """
    fh = open(stdin) if isinstance(stdin, (str, Path)) else stdin
    try:
        r = subprocess.run(
            cmd,
            stdin=fh,
            stdout=subprocess.PIPE if capture_out  else subprocess.DEVNULL,
            stderr=subprocess.PIPE if capture_err  else subprocess.DEVNULL,
            env={**os.environ, **(env or {})},
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return TIMEOUT_RC, "", f"timed out after {timeout}s"
    finally:
        # subprocess.run does not close a handle we opened.
        if fh is not None and fh is not stdin:
            fh.close()
    return (
        r.returncode,
        r.stdout.decode() if capture_out  and r.stdout else "",
        r.stderr.decode() if capture_err  and r.stderr else "",
    )


def time_run(cmd, stdin, env=None, repeat=1):
    """
    Run cmd with stdin redirected. Returns (algo_ms_list, wall_ms).

      algo_ms_list  the binary's own measurements of MST construction only,
                    one per in-process repeat, taken with steady_clock after
                    parsing and before printing and reported on stderr as
                    {"type":"timing","ms":...}. Empty if the binary doesn't
                    report any (e.g. an old build without bench_harness.h).

      wall_ms       whole-process wall clock: spawn + parse + K× compute + print.

    algo_ms is the metric. wall_ms is kept only for reference: under the old
    print-everything regime ~18 s of the ~19 s at 1m was text I/O, which buried
    the differences between algorithms entirely.
    """
    e = {**os.environ, **(env or {})}
    full = list(cmd) + (["--repeat", str(repeat)] if repeat > 1 else [])
    with open(stdin) as fh:
        t0 = time.perf_counter()
        r = subprocess.run(
            full, stdin=fh,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=e, check=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

    algo = []
    for line in r.stderr.decode(errors="replace").splitlines():
        try:
            obj = json.loads(line)
            if obj.get("type") == "timing":
                algo.append(float(obj["ms"]))
        except Exception:
            pass
    return algo, wall_ms


def primary_times(rec):
    """
    The series to report on: in-process algorithm times when the binaries
    provide them, otherwise whole-process wall clock.
    """
    algo = [x for x in rec.get("algo", []) if x is not None]
    return algo if algo else rec.get("wall", [])


def get_weight(cmd, stdin, env=None):
    """
    Run cmd and parse 'Total weight = ...' from stdout.

    Returns the weight as a string, or a marker describing what went wrong:
    "<timeout>" if it exceeded the limit, "<crash rc=N>" if it died (a stack
    overflow from unbounded recursion shows up here as rc=-11), or "<no output>"
    if it exited cleanly without printing a weight. These markers compare
    unequal to a real weight, so verify_all reports them as a mismatch and
    names the algorithm.
    """
    rc, out, _ = run_cmd(cmd, stdin=stdin, capture_out=True,
                         env={**os.environ, **(env or {})})
    if rc == TIMEOUT_RC:
        return "<timeout>"
    for line in out.splitlines():
        if line.startswith("Total weight"):
            return line.split("=")[1].strip()
    return f"<crash rc={rc}>" if rc != 0 else "<no output>"


def data_path(tag, seed=None):
    if seed is None or seed == SEEDS[0]:
        return DATA_DIR / f"test_{tag}.txt"
    return DATA_DIR / f"test_{tag}_s{seed}.txt"


def instances(tag):
    """(seed, path) for every graph instance of this case."""
    return [(s, data_path(tag, s)) for s in SEEDS]


def steps_of(r):
    """Steps (bms) or rounds (boruvka). 0 is a real value, not 'missing'."""
    v = r.get("steps_actual")
    if v is None:
        v = r.get("rounds")
    return "" if v is None else v


def xi_full(r):
    """ξ values of the non-final steps/rounds (the final one is truncated)."""
    seq = r.get("xi_per_step") or r.get("xi_per_round") or []
    return list(seq[:-1])


def scan_per_edge(r):
    """
    Edge scans per input edge, a machine-independent work measure.
      bms      t · Σ M_i / m, where M_i is the edge list size entering Phase B
               of step i. Upper bound: a step's rounds can stop early and
               each round drops internal edges. Phase A's activation scan
               (O(m) in total) is not included.
      boruvka  rounds, since every round scans all m edges.
    """
    m = r.get("m") or 0
    if not m:
        return None
    if r["algo"] == "bms":
        mt, t = r.get("M_trace") or [], r.get("t")
        return t * sum(mt) / m if mt and t else None
    rounds = r.get("rounds")
    return float(rounds) if rounds is not None else None


def geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def fmt_range(vals, fmt="{}"):
    """'3' if all equal, '2–3' otherwise, '' if empty."""
    vals = [v for v in vals if v is not None and v != ""]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if lo == hi else f"{fmt.format(lo)}–{fmt.format(hi)}"


def xi_summary(xi_rows, tag, algo):
    """
    Aggregate one (case, algorithm) over instances and repeats:
      steps     range of actual step/round counts
      P         theory step count (bms only)
      full_gm   mean over instances of the geometric mean of non-final ξ
      full_min  smallest non-final ξ seen in any instance
      theory    ξ_theory (2^t for bms, 2 for boruvka)
      t         the bms t parameter
      scan      mean edge scans per input edge (see scan_per_edge)
      carry     largest m'_i (edges carried into the next super-step), bms
      carry_c   largest m'_i / A_i, the constant c of Condition (H), bms
    """
    rs = [r for r in xi_rows if r["tag"] == tag and r["algo"] == algo]
    if not rs:
        return None
    gms  = [g for g in (geomean(xi_full(r)) for r in rs) if g is not None]
    mins = [min(xi_full(r)) for r in rs if xi_full(r)]
    work = [w for w in (scan_per_edge(r) for r in rs) if w is not None]
    carried = [c for r in rs for c in (r.get("carry_trace") or [])]
    ratios  = [c / a for r in rs
               for c, a in zip(r.get("carry_trace") or [], r.get("carry_comps") or [])
               if a > 0]
    return {
        "steps":    fmt_range([steps_of(r) for r in rs]),
        "P":        fmt_range([r.get("P") for r in rs]),
        "full_gm":  statistics.mean(gms) if gms else None,
        "full_min": min(mins) if mins else None,
        "theory":   rs[0].get("xi_theory"),
        "t":        rs[0].get("t", ""),
        "scan":     statistics.mean(work) if work else None,
        "carry":    max(carried) if carried else None,
        "carry_c":  max(ratios) if ratios else None,
    }


def is_sparse(tag):
    return tag in SPARSE_SERIES




# ── t̂ calculation ─────────────────────────────────────────────────────────────
def t_hat(mean_ms, n, m, label):
    """
    Normalised throughput = θ₀(n, m) / T_mean   [ops / ms]

    θ₀ definitions (matching the paper):
      boruvka / par_T*:  θ₀ = m · log₂(n)              [O(m log n) bound]
      kruskal / filter_kruskal / prim: same m · log₂(n), their usual bound
      bms:               θ₀ = m · (log₂ n)^(2/3)        [O(m log^{2/3} n) bound]

    Note: the exponent 2/3 is applied to the entire log₂(n), i.e.
      (log₂ n)^(2/3)   NOT   log₂(n^(2/3))
    """
    log2n = math.log2(n) if n > 1 else 1.0
    if label == "bms":
        theta = m * (log2n ** (2.0 / 3.0))
    else:
        theta = m * log2n
    return theta / mean_ms if mean_ms > 0 else 0.0


# ── Build ─────────────────────────────────────────────────────────────────────
def build_all(par_threads):
    log("Compiling binaries …")
    jobs = [
        (["g++"] + COMPILE_FLAGS +
         [str(SOURCES["boruvka"]), "-o", str(BIN_DIR / "boruvka")],
         "boruvka"),
        (["g++"] + COMPILE_FLAGS + ["-fopenmp",
         str(SOURCES["parallel"]), "-o", str(BIN_DIR / "parallel_boruvka")],
         "parallel_boruvka"),
        (["g++"] + COMPILE_FLAGS +
         [str(SOURCES["bms"]),    "-o", str(BIN_DIR / "bms")],
         "bms"),
        (["g++"] + COMPILE_FLAGS +
         [str(SOURCES["kruskal"]), "-o", str(BIN_DIR / "kruskal")],
         "kruskal"),
        (["g++"] + COMPILE_FLAGS +
         [str(SOURCES["filter_kruskal"]), "-o", str(BIN_DIR / "filter_kruskal")],
         "filter_kruskal"),
        (["g++"] + COMPILE_FLAGS +
         [str(SOURCES["prim"]), "-o", str(BIN_DIR / "prim")],
         "prim"),
        (["g++"] + COMPILE_FLAGS +
         ["-DBMS_XI", str(SOURCES["bms_xi"]), "-o", str(BIN_DIR / "bms_xi")],
         "bms_xi"),
        (["g++"] + COMPILE_FLAGS +
         [str(SOURCES["boruvka_xi"]), "-o", str(BIN_DIR / "boruvka_xi")],
         "boruvka_xi"),
        (["g++", "-O2",
         str(SOURCES["gen"]),    "-o", str(BIN_DIR / "gen")],
         "gen"),
    ]
    for cmd, name in jobs:
        log(f"  {name}")
        rc, _, err = run_cmd(cmd, capture_err=True)
        if rc != 0:
            log(f"  FAILED: {err}", "ERROR")
            sys.exit(1)
    log("Build complete.")


# ── Data generation ───────────────────────────────────────────────────────────
def generate_data(cases):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gen_bin = str(BIN_DIR / "gen")
    for tag, n, m, extra in cases:
        for seed, p in instances(tag):
            if p.exists():
                log(f"  {p.name} already exists, skipping")
                continue
            cmd = [gen_bin, str(n), str(m), "--seed", str(seed)]
            if tag in FORCE_CONNECTED:
                cmd.append("--connected")
            cmd += extra
            log(f"  Generating {p.name}  (n={n:,} m={m:,} d̄={2*m/n:.1f} "
                f"seed={seed}{' connected' if tag in FORCE_CONNECTED else ''})")
            with open(p, "w") as fout:
                if subprocess.run(cmd, stdout=fout, stderr=subprocess.DEVNULL).returncode:
                    log(f"  gen failed for {tag} seed={seed}", "ERROR")
                    p.unlink(missing_ok=True)
                    sys.exit(1)
    log("Data generation complete.")


# ── Algorithm list ─────────────────────────────────────────────────────────────
def make_timing_bins(par_threads, include_par=True):
    """
    Returns list of (label, cmd, env_overrides).
    par_T2, par_T4, … set OMP_NUM_THREADS accordingly.
    Set include_par=False to omit parallel Borůvka (e.g. on single-core machines).
    """
    # --quiet suppresses the per-edge MST dump. The "Total weight = ..." line
    # is still printed, so the correctness check is unaffected, but we no longer
    # pay to format n-1 lines of text on every single trial.
    bins = [
        ("boruvka",        [str(BIN_DIR / "boruvka"),        "--quiet"], {}),
        ("kruskal",        [str(BIN_DIR / "kruskal"),        "--quiet"], {}),
        ("filter_kruskal", [str(BIN_DIR / "filter_kruskal"), "--quiet"], {}),
        ("prim",           [str(BIN_DIR / "prim"),           "--quiet"], {}),
        ("bms",            [str(BIN_DIR / "bms"),            "--quiet"], {}),
    ]
    if include_par:
        for t in par_threads:
            bins.append((
                f"par_T{t}",
                [str(BIN_DIR / "parallel_boruvka"), "--quiet"],
                {"OMP_NUM_THREADS": str(t)},
            ))
    return bins


# ── Correctness verification ───────────────────────────────────────────────────
def verify_all(cases, bins):
    log("Correctness check …")
    failures = 0
    every_instance = [(tag, seed, p) for tag, *_ in cases
                      for seed, p in instances(tag)]
    for tag, seed, p in every_instance:
        if not p.exists():
            continue
        name = tag if len(SEEDS) == 1 else f"{tag} s{seed}"
        weights = {label: get_weight(cmd, p, env) for label, cmd, env in bins}
        if len(set(weights.values())) == 1:
            log(f"  OK   {name:15s}  weight = {list(weights.values())[0]}")
        else:
            # Separate "this one broke" from "these disagree" — they need very
            # different investigation, and lumping them into one dict dump made
            # the cause hard to see.
            broken = {l: w for l, w in weights.items() if w and w.startswith("<")}
            agreed = {l: w for l, w in weights.items() if l not in broken}
            log(f"  FAIL {name}", "ERROR")
            for label, why in broken.items():
                log(f"         {label:15s} {why}", "ERROR")
            if len(set(agreed.values())) > 1:
                log(f"         disagreement among the rest: {agreed}", "ERROR")
            elif agreed:
                log(f"         the rest agree on {list(agreed.values())[0]}", "ERROR")
            failures += 1
    if failures:
        log(f"{failures} correctness failure(s). Aborting.", "ERROR")
        sys.exit(1)
    log("All algorithms agree.")


# ── Probe + trials calculation ─────────────────────────────────────────────────
def probe_once(cases, bins):
    """
    Run each (case, algorithm) pair twice; take the second run as the probe time.
    (First run discarded as warm-up.)
    """
    log("Probe runs (warm-up + one timed run each) …")
    probe = {}
    for tag, *_ in cases:
        p = data_path(tag)
        if not p.exists():
            continue
        for label, cmd, env in bins:
            time_run(cmd, p, env)                     # warm-up — discarded
            algo, wall_ms = time_run(cmd, p, env)     # probe
            # Budget on the algorithm time: that is what each extra in-process
            # repeat costs. Parsing is paid once per (case, algorithm), not per
            # trial, so it is accounted for separately in calc_trials.
            algo_ms = algo[-1] if algo else wall_ms
            probe[(tag, label)] = {"algo": algo_ms, "wall": wall_ms}
            log(f"  {tag:15s}  {label:10s}  wall={wall_ms:.0f} ms  algo={algo_ms:.2f} ms")
    return probe


def calc_trials(probe, cases, bins, target_ms, min_t, max_t):
    """
    trials[tag, algo] = max(min_t, min(max_t, floor((T/k − parse) / algo)))

    T      = target_ms  (total budget for this size)
    k      = len(bins)  (number of algorithms)
    parse  = per-process overhead for THIS algorithm (spawn + read the graph
             + print + any per-repeat copy of the input), paid once per
             (case, algorithm)
    algo   = per-repeat algorithm time for THIS algorithm

    Because repeats happen inside one process, the graph is parsed once and
    each extra trial costs only `algo`. Before --repeat existed, every trial
    paid the full parse, which capped the 1m case at the 3-trial minimum.

    One count per (case, algorithm), not one per case. Each algorithm gets
    T/k, the same share as before, and spends it on itself. The previous
    version sized a single count for the whole case by the slowest algorithm
    and the largest overhead, so adding one slow algorithm to the suite cut
    the trial count for every other algorithm at that size. That is how
    logn_1m fell from 42-49 trials to 4 when prim joined, biasing bms by 42%
    (issue #11).

    Total time is bounded as before: k shares of T/k. The old scheme came in
    under budget for every algorithm faster than the slowest, and that unspent
    time is what now becomes trials.
    """
    trials = {}
    k = len(bins)
    for tag, *_ in cases:
        if not data_path(tag).exists():
            continue
        per_algo_budget = target_ms / k
        floored = []
        for label, _, _ in bins:
            e = probe.get((tag, label))
            if e is None:
                continue
            algo_ms = e["algo"]
            # Per-process overhead ≈ whole process minus the single algorithm
            # run it contained (the probe uses repeat=1). Per algorithm: the
            # algorithms that copy their input pay more of it than the ones
            # that do not, and charging all of them the largest understates
            # what the cheap ones can afford.
            overhead_ms = e["wall"] - algo_ms
            usable = per_algo_budget - overhead_ms
            raw = int(usable // algo_ms) if algo_ms > 0 else max_t
            t = max(min_t, min(max_t, raw))
            trials[(tag, label)] = t
            if raw < min_t:
                floored.append((label, raw))
            log(f"  {tag:15s}  {label:10s}  overhead≈{overhead_ms:.0f} ms"
                f"  algo={algo_ms:.2f} ms  budget={per_algo_budget:.0f} ms"
                f"  → {t} trials")
        if floored:
            # The floor binding is not a tidy clamp: it means the budget never
            # reached min_t trials, so the run is quietly spending more than
            # --target-sec and the counts below are not what was asked for.
            # Silence here is how 3- and 4-trial runs came to look healthy.
            detail = ", ".join(f"{lbl} (budget allows {raw})"
                               for lbl, raw in floored)
            log(f"  {tag}: --min-trials floor of {min_t} is what set the "
                f"count for {detail}; raise --target-sec or drop algorithms "
                f"to measure this size within budget", "WARN")
    return trials


# ── Main timing loop ───────────────────────────────────────────────────────────
def run_timing(cases, bins, trials):
    """
    Time every algorithm on every graph instance of every case.

    Each (case, algorithm) record pools the timed repeats from all instances,
    so its mean is the mean over instances (every instance gets the same
    number of trials). `seed_means` keeps one mean per instance; their spread
    (σ_inst) is the variation across random graphs, which the within-run σ
    cannot show.
    """
    results = {}
    total = sum(1 for tag, *_ in cases if data_path(tag).exists())
    done  = 0
    for tag, n, m, _ in cases:
        if not data_path(tag).exists():
            continue
        done += 1
        case_t = [trials.get((tag, label), MIN_TRIALS)
                  for label, _, _ in bins]
        span = (f"{min(case_t)}" if min(case_t) == max(case_t)
                else f"{min(case_t)}–{max(case_t)}")
        log(f"[{done}/{total}] {tag}  n={n:,} m={m:,}  trials={span}"
            f"  instances={len(SEEDS)}")
        for label, cmd, env in bins:
            t = trials.get((tag, label), MIN_TRIALS)
            rec = {"algo": [], "wall": [], "seed_means": [],
                   "overhead_ms": 0.0, "wall_total": 0.0}
            for seed, p in instances(tag):
                # One process, t+1 in-process repeats; the first is the
                # warm-up and is discarded.
                all_algo, wall_ms = time_run(cmd, p, env, repeat=t + 1)
                timed = all_algo[1:] if len(all_algo) > 1 else all_algo
                rec["algo"].extend(timed)
                # Fallback series for a binary built without bench_harness.h.
                if not timed:
                    rec["wall"].append(wall_ms)
                rec["seed_means"].append(
                    statistics.mean(timed) if timed else wall_ms)
                rec["wall_total"] += wall_ms / len(SEEDS)
                # Everything the process did that was NOT inside a timed
                # region: spawning, loading the binary, parsing the graph,
                # printing, and — for the algorithms that mutate their input —
                # the per-repeat copy of the edge vector. It is NOT parse cost
                # alone, so do not read it as one: it varies between algorithms
                # on the same input for exactly that reason. Averaged over
                # instances.
                rec["overhead_ms"] += (wall_ms - sum(all_algo)) / len(SEEDS)
            results[(tag, label)] = rec

            times = primary_times(rec)
            mu  = statistics.mean(times)
            sig = statistics.stdev(times) if len(times) > 1 else 0.0
            inst = (f"  σ_inst={sigma_inst(rec):5.2f}"
                    if len(SEEDS) > 1 else "")
            th  = t_hat(mu, n, m, label)
            log(f"    {label:10s}  {mu:8.2f} ms  σ={sig:5.2f}{inst}  t̂={th:9.1f} ops/ms"
                f"  [min={min(times):.2f} max={max(times):.2f}]"
                f"  ({t} trials, overhead {rec['overhead_ms']:.0f} ms, "
                f"once per instance)")
    return results


def sigma_inst(rec):
    """Std dev of per-instance means; 0 with a single instance."""
    sm = rec.get("seed_means", [])
    return statistics.stdev(sm) if len(sm) > 1 else 0.0


# ── ξ data collection ──────────────────────────────────────────────────────────
def collect_xi(cases, n_repeats=3):
    """
    Run bms_xi and boruvka_xi, parse JSON from stderr.
    Returns list of row dicts.

    xi_geomean is the binaries' own geometric mean over ALL steps, which is
    n^(1/steps) by construction; the report uses non-final steps instead
    (see the module docstring).
    (Note: do NOT use subscript t — 't' is the algorithm parameter.)
    """
    log("Collecting ξ (shrinkage factor per step) …")
    rows = []
    bms_bin = str(BIN_DIR / "bms_xi")
    bor_bin = str(BIN_DIR / "boruvka_xi")

    for tag, n, m, _ in cases:
        if not data_path(tag).exists():
            continue
        log(f"  {tag}  (n={n:,}, instances={len(SEEDS)})")

        for seed, p in instances(tag):
            for rep in range(n_repeats):
                # ── BMS ──────────────────────────────────────────────────────────
                _, _, err = run_cmd([bms_bin, "--quiet"], stdin=p, capture_err=True, timeout=300)
                steps, summary = [], {}
                for line in err.splitlines():
                    try:
                        obj = json.loads(line)
                        if obj["type"] == "step":
                            steps.append(obj)
                        elif obj["type"] == "summary":
                            summary = obj
                    except Exception:
                        pass
                if summary:
                    rows.append({
                        "tag":          tag,
                        "n":            n,
                        "m":            m,
                        "algo":         "bms",
                        "seed":         seed,
                        "rep":          rep,
                        "P":            summary.get("P"),
                        "t":            summary.get("t"),
                        "steps_actual": summary.get("steps_actual"),
                        "xi_geomean":   summary.get("xi_geomean"),   # ξ_μ
                        "xi_theory":    summary.get("xi_theory"),     # 2^t
                        "C_trace":      summary.get("C_trace", []),
                        "M_trace":      summary.get("M_trace", []),
                        "carry_trace":  summary.get("carry_trace", []),
                        "carry_comps":  summary.get("carry_comps", []),
                        "xi_per_step":  [s["xi"] for s in steps],
                    })

                # ── Boruvka ───────────────────────────────────────────────────────
                _, _, err = run_cmd([bor_bin], stdin=p, capture_err=True, timeout=300)
                rounds, summary = [], {}
                for line in err.splitlines():
                    try:
                        obj = json.loads(line)
                        if obj["type"] == "round":
                            rounds.append(obj)
                        elif obj["type"] == "summary":
                            summary = obj
                    except Exception:
                        pass
                if summary:
                    rows.append({
                        "tag":           tag,
                        "n":             n,
                        "m":             m,
                        "algo":          "boruvka",
                        "seed":          seed,
                        "rep":           rep,
                        "rounds":        summary.get("rounds"),
                        "xi_geomean":    summary.get("xi_geomean"),  # ξ_μ
                        "xi_theory":     summary.get("xi_theory"),   # 2.0
                        "C_trace":       [r["C_before"] for r in rounds],
                        "xi_per_round":  [r["xi"]       for r in rounds],
                    })

        # Log averaged summary for this size
        for algo in ["bms", "boruvka"]:
            subset = [r for r in rows if r["tag"] == tag and r["algo"] == algo]
            if not subset:
                continue
            sm = xi_summary(rows, tag, algo)
            gm = f"{sm['full_gm']:.2f}" if sm["full_gm"] is not None else "N/A"
            mn = f"{sm['full_min']:.2f}" if sm["full_min"] is not None else "N/A"
            if algo == "bms":
                extra = f"  steps={sm['steps']} (P={sm['P']})  t={sm['t']}"
            else:
                extra = f"  rounds={sm['steps']}"
            log(f"    {algo:8s}  ξ_full={gm}  min ξ_full={mn}  "
                f"ξ_theory={sm['theory']}{extra}")
    return rows


# ── Output ─────────────────────────────────────────────────────────────────────
def write_outputs(cases, bins, timing_results, trials, xi_rows, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Timing CSV ────────────────────────────────────────────────────────────
    timing_csv = out_dir / "bench_timing.csv"
    with open(timing_csv, "w", newline="") as f:
        w = csv.writer(f)
        # mean_ms is MST construction only. wall_mean_ms is the whole process
        # including parsing the graph file — reported for reference, not for
        # comparing algorithms.
        w.writerow([
            "tag", "n", "m", "instances", "trials", "algo",
            "mean_ms", "min_ms", "max_ms", "sigma_ms", "sigma_inst_ms",
            "overhead_ms", "wall_total_ms",
            "t_hat_ops_per_ms", "vs_boruvka", "vs_bms",
        ])
        for tag, n, m, _ in cases:
            if not data_path(tag).exists():
                continue
            bor_t = primary_times(timing_results.get((tag, "boruvka"), {}))
            bms_t = primary_times(timing_results.get((tag, "bms"),     {}))
            bor_mu = statistics.mean(bor_t) if bor_t else None
            bms_mu = statistics.mean(bms_t) if bms_t else None
            for label, _, _ in bins:
                rec   = timing_results.get((tag, label), {})
                times = primary_times(rec)
                if not times:
                    continue
                t_val = trials.get((tag, label), "?")
                mu  = statistics.mean(times)
                sig = statistics.stdev(times) if len(times) > 1 else 0.0
                th  = f"{t_hat(mu, n, m, label):.2f}"
                w.writerow([
                    tag, n, m, len(SEEDS), t_val, label,
                    f"{mu:.3f}", f"{min(times):.3f}", f"{max(times):.3f}",
                    f"{sig:.3f}", f"{sigma_inst(rec):.3f}",
                    f"{rec.get('overhead_ms', 0.0):.1f}",
                    f"{rec.get('wall_total', 0.0):.1f}",
                    th,
                    f"{bor_mu / mu:.4f}" if bor_mu and label != "boruvka" else "",
                    f"{bms_mu / mu:.4f}" if bms_mu and label != "bms"     else "",
                ])
    log(f"Timing CSV    → {timing_csv}")

    # ── ξ CSV ─────────────────────────────────────────────────────────────────
    xi_csv = out_dir / "bench_xi.csv"
    with open(xi_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "tag", "n", "m", "algo", "seed", "rep",
            "xi_full_geomean", "xi_full_min", "xi_theory",
            "steps_or_rounds", "steps_theory_P", "t",
            "xi_geomean_all_steps", "xi_sequence",
            "M_sequence", "scan_per_edge",
            "carry_sequence", "carry_comps_sequence",
        ])
        for r in xi_rows:
            steps = steps_of(r)
            t_val = r.get("t", "")
            seq   = r.get("xi_per_step") or r.get("xi_per_round", [])
            full  = xi_full(r)
            gm    = geomean(full)
            w.writerow([
                r["tag"], r["n"], r["m"], r["algo"], r.get("seed", ""), r["rep"],
                f"{gm:.4f}" if gm is not None else "",
                f"{min(full):.4f}" if full else "",
                f"{r['xi_theory']:.2f}"  if r.get("xi_theory")  else "",
                steps, r.get("P", ""), t_val,
                # = n^(1/steps) by construction; kept for reference only
                f"{r['xi_geomean']:.4f}" if r.get("xi_geomean") else "",
                json.dumps([round(x, 4) for x in seq]),
                json.dumps(r.get("M_trace", [])) if r["algo"] == "bms" else "",
                f"{scan_per_edge(r):.3f}" if scan_per_edge(r) is not None else "",
                json.dumps(r.get("carry_trace", [])) if r["algo"] == "bms" else "",
                json.dumps(r.get("carry_comps", [])) if r["algo"] == "bms" else "",
            ])
    log(f"Xi CSV        → {xi_csv}")

    # ── Markdown report ────────────────────────────────────────────────────────
    md = []
    A = md.append

    A("# MST Benchmark Report\n")
    A(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    A("## Metric Definitions\n")
    A("### ξ — Component Shrinkage Factor\n")
    A("```")
    A("ξ_i = C_i / C_{i+1}  (ratio of component counts before/after step i)")
    A("")
    A("boruvka  per round:      theory lower bound  ξ ≥ 2")
    A("BMS      per super-step: theory value        ξ = 2^t")
    A("")
    A("The final step is excluded: it always ends at C = 1, so it is truncated,")
    A("and including it makes ∏ξ_i = n, i.e. the geometric mean over k steps")
    A("is exactly n^(1/k) regardless of the shrinkage pattern.")
    A("")
    A("Steps        actual vs. theory P = ⌈log₂ n / t⌉ (bms)")
    A("ξ_full       geometric mean of the non-final ξ_i, vs. ξ_theory")
    A("min ξ_full   smallest non-final ξ_i (the ξ ≥ 2 test for boruvka)")
    A("N/A          only one step, so no full step to measure")
    A("Scans/edge   bms: t · Σ M_i / m  (M_i = edges entering step i; upper bound)")
    A("             boruvka: rounds     (each round scans all m edges)")
    A("Carried      bms: largest m'_i, edges carried from a super-step into the")
    A("             next after compression; c = largest m'_i / A_i, A_i = the")
    A("             components those edges touch. Condition (H) of the analysis")
    A("             asks m'_i <= c * A_i for a constant c; 0 carried satisfies it.")
    A("```\n")

    A("### t̂ — Normalised Throughput (ops/ms)\n")
    A("```")
    A("t̂ = θ₀(n, m) / T_mean")
    A("")
    A("T_mean = MST construction time only, measured inside each binary with")
    A("         steady_clock after parsing and before printing. It does NOT")
    A("         include reading the graph file or writing the MST out.")
    A("")
    A("boruvka / par_T*:  θ₀ = m · log₂(n)              [O(m log n)]")
    A("bms:               θ₀ = m · (log₂ n)^(2/3)        [O(m log^{2/3} n)]")
    A("")
    A("Note: (log₂ n)^(2/3) means the whole log₂(n) raised to power 2/3,")
    A("      NOT log₂(n^(2/3)).")
    A("")
    A("t̂ → constant as n increases  ⟹  bound is empirically tight.")
    A("")
    A("Both θ₀ carry the m term, so t̂ is comparable across densities.")
    A("```\n")

    A("### Trials formula\n")
    A("```")
    A("trials = max(min_trials, min(max_trials, floor((T/k − parse) / algo)))")
    A("")
    A("T     = total target time (ms) for this size")
    A("k     = number of algorithms compared")
    A("parse = fixed cost of reading the graph, paid ONCE per (size, algorithm)")
    A("algo  = per-repeat MST construction time (ms) for THIS algorithm")
    A("")
    A("Trials are in-process repeats (--repeat), so the graph is parsed once")
    A("and each extra trial costs only `algo`. The first repeat is discarded")
    A("as a warm-up.")
    A("")
    A("Both `parse` and `algo` are measured for the algorithm being sized, so")
    A("the count is per (size, algorithm) and the trials column varies down")
    A("each size block. Until issue #11 one count was shared by the whole")
    A("size, taken from the slowest algorithm and the largest overhead, so")
    A("adding a slow algorithm to the suite cut everyone else's trials.")
    A(f"Defaults: min_trials = {MIN_TRIALS}, max_trials = {MAX_TRIALS}")
    A("```\n")

    A("## ξ Results (Shrinkage Factor)\n")
    A("*Ranges (e.g. 2–3) mean the value differed between graph instances. "
      "ξ_full is averaged over instances; min ξ_full is the smallest seen. "
      "Scans/edge is edge work per input edge: t·ΣM_i/m for bms (an upper "
      "bound; M_i is the edge list entering step i), rounds for boruvka "
      "(each round scans all m edges). Carried is the largest number of edges "
      "carried into a following super-step (bms), c the largest carried/"
      "components ratio. Like ξ these depend only on the graph.*\n")
    A("| Size | n | m | algo | Steps | Steps (theory P) | ξ_full | min ξ_full | ξ_theory | t | Scans/edge | Carried | c |")
    A("|------|---|---|------|-------|------------------|--------|------------|----------|---|------------|---------|---|")

    def _f(x):
        return f"{x:.2f}" if isinstance(x, (int, float)) else "N/A"

    for tag, n, m, _ in cases:
        if not data_path(tag).exists():
            continue
        for algo in ["bms", "boruvka"]:
            sm = xi_summary(xi_rows, tag, algo)
            if sm is None:
                continue
            th = sm["theory"]
            th_s = f"{th:.1f}" if isinstance(th, (int, float)) else str(th or "")
            carry_s   = "" if sm["carry"]   is None else f"{sm['carry']:,}"
            carry_c_s = "" if sm["carry_c"] is None else f"{sm['carry_c']:.2f}"
            A(f"| {tag} | {n:,} | {m:,} | {algo} | {sm['steps']} "
              f"| {sm['P'] or '—'} | **{_f(sm['full_gm'])}** "
              f"| {_f(sm['full_min'])} | {th_s} | {sm['t']} | {_f(sm['scan'])} "
              f"| {carry_s} | {carry_c_s} |")
        A("| | | | | | | | | | | | | |")

    A("\n## t̂ and Timing Results\n")
    A("*Mean (ms) is MST construction only, measured inside each binary with "
      "steady_clock after parsing and before printing. Overhead (ms) is "
      "everything the process did outside the timed region — spawning, loading "
      "the binary, parsing the graph, printing, and for the algorithms that "
      "mutate their input, the per-repeat copy of the edge vector. It is paid "
      "once per (size, algorithm), is excluded from the comparison, and is NOT "
      "parse cost alone — which is why it differs between algorithms on the "
      "same input.*\n")
    A(f"*Graph instances per size: {len(SEEDS)} (seeds {SEEDS[0]}…{SEEDS[-1]}). "
      "Mean pools all instances. σ is the spread of individual runs; σ_inst is "
      "the standard deviation of the per-instance means, i.e. variation "
      "across random graphs (0 with a single instance).*\n")
    A("*vs boruvka = boruvka mean / algo mean; "
      "vs bms = bms mean / algo mean. Ratios > 1 indicate the algorithm is "
      "faster than the reference.*\n")
    A("| Size | n | m | trials | algo | Mean (ms) | σ | σ_inst | Overhead (ms) | t̂ (ops/ms) | vs boruvka | vs bms |")
    A("|------|---|---|--------|------|-----------|---|--------|---------------|-----------|-----------|--------|")
    for tag, n, m, _ in cases:
        if not data_path(tag).exists():
            continue
        bor_t = primary_times(timing_results.get((tag, "boruvka"), {}))
        bms_t = primary_times(timing_results.get((tag, "bms"),     {}))
        bor_mu = statistics.mean(bor_t) if bor_t else None
        bms_mu = statistics.mean(bms_t) if bms_t else None
        for label, _, _ in bins:
            rec   = timing_results.get((tag, label), {})
            times = primary_times(rec)
            if not times:
                continue
            t_val = trials.get((tag, label), "?")
            mu  = statistics.mean(times)
            sig = statistics.stdev(times) if len(times) > 1 else 0.0
            th  = f"{t_hat(mu, n, m, label):.0f}"
            vs_bor = f"{bor_mu / mu:.2f}×" if bor_mu and label != "boruvka" else "—"
            vs_bms = f"{bms_mu / mu:.2f}×" if bms_mu and label != "bms"     else "—"
            A(f"| {tag} | {n:,} | {m:,} | {t_val} | {label} "
              f"| {mu:.2f} | {sig:.2f} | {sigma_inst(rec):.2f} "
              f"| {rec.get('overhead_ms', 0.0):.0f} "
              f"| **{th}** | {vs_bor} | {vs_bms} |")
        A("| | | | | | | | | | | | |")

    # Convergence table (sparse series only)
    A("\n## Convergence Analysis (Sparse series: " + ", ".join(SPARSE_SERIES) + ")\n")
    A("t̂ stabilising → complexity bound is tight. ξ_full (non-final steps "
      "only) is compared against 2^t for bms; min ξ_full ≥ 2 is the Borůvka "
      "bound.\n")
    A("| n | steps bms (P) | ξ_full (bms) | 2^t | min ξ_full (boruvka) | t̂_bms | t̂_boruvka |")
    A("|---|---------------|--------------|-----|----------------------|-------|----------|")
    for tag, n, m, _ in cases:
        if not is_sparse(tag):
            continue
        if not data_path(tag).exists():
            continue
        sb = xi_summary(xi_rows, tag, "bms")
        so = xi_summary(xi_rows, tag, "boruvka")
        if sb is None or so is None:
            continue
        bms_t_vals = primary_times(timing_results.get((tag, "bms"),     {}))
        bor_t_vals = primary_times(timing_results.get((tag, "boruvka"), {}))
        th_bms = t_hat(statistics.mean(bms_t_vals), n, m, "bms")     if bms_t_vals else 0
        th_bor = t_hat(statistics.mean(bor_t_vals), n, m, "boruvka") if bor_t_vals else 0
        th = sb["theory"]
        th_s = f"{th:.1f}" if isinstance(th, (int, float)) else str(th or "")
        A(f"| {n:,} | {sb['steps']} ({sb['P']}) | {_f(sb['full_gm'])} | {th_s} "
          f"| {_f(so['full_min'])} | {th_bms:.0f} | {th_bor:.0f} |")

    md_path = out_dir / "bench_report.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    log(f"Report        → {md_path}")
    return timing_csv, xi_csv, md_path


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--build",        action="store_true",
                   help="Compile all binaries before running")
    p.add_argument("--gen",          action="store_true",
                   help="Generate test data before running")
    p.add_argument("--target-sec",   type=float, default=60.0,
                   help="Total timing budget per size in seconds (default 60)")
    p.add_argument("--min-trials",   type=int,   default=MIN_TRIALS,
                   help=f"Minimum timed trials per algorithm "
                        f"(default {MIN_TRIALS})")
    p.add_argument("--max-trials",   type=int,   default=MAX_TRIALS,
                   help=f"Maximum timed trials per algorithm "
                        f"(default {MAX_TRIALS})")
    p.add_argument("--par-threads",  type=str,   default="2,4",
                   help="Comma-separated thread counts for parallel_boruvka (default 2,4)")
    p.add_argument("--output-dir",   type=str,   default="results",
                   help="Output directory (default ./results)")
    p.add_argument("--sizes",        type=str,   default=None,
                   help="Comma-separated size tags to run (default: all)")
    p.add_argument("--skip-verify",  action="store_true",
                   help="Skip correctness verification")
    p.add_argument("--xi-only",      action="store_true",
                   help="Collect ξ data only; skip multi-trial timing")
    p.add_argument("--xi-repeats",   type=int,   default=3,
                   help="Number of ξ collection repeats per size (default 3)")
    p.add_argument("--seed",         type=int,   default=42,
                   help="Random seed for gen (default 42)")
    p.add_argument("--n-seeds",      type=int,   default=1,
                   help="Number of independent graph instances per (n,m) config (default 1). "
                        "Seeds used: seed, seed+1, ..., seed+n_seeds-1. "
                        "Every algorithm is timed on every instance; means pool all "
                        "instances and σ_inst reports the spread across them. "
                        "The --target-sec budget applies per instance.")
    p.add_argument("--no-par",       action="store_true",
                   help="Exclude parallel Borůvka from timing (useful on single-core machines)")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    target_ms   = args.target_sec * 1000.0
    par_threads = [int(x) for x in args.par_threads.split(",")]
    out_dir     = Path(args.output_dir)
    if args.n_seeds < 1:
        log("--n-seeds must be at least 1", "ERROR")
        sys.exit(1)
    SEEDS[:] = [args.seed + i for i in range(args.n_seeds)]

    cases = TEST_CASES
    if args.sizes:
        # Reject unknown tags by name. Silently dropping them meant a typo in
        # one tag of a --sizes list ran the rest and produced a report that
        # looked complete, with the mistake visible only in the Sizes line of
        # the log.
        known   = {c[0] for c in TEST_CASES}
        wanted  = [s for s in (t.strip() for t in args.sizes.split(",")) if s]
        unknown = [s for s in wanted if s not in known]
        if not wanted:
            log("--sizes lists no tags", "ERROR")
            sys.exit(1)
        if unknown:
            log(f"Unknown --sizes tag(s): {', '.join(unknown)}", "ERROR")
            log(f"Known tags: {', '.join(c[0] for c in TEST_CASES)}", "ERROR")
            sys.exit(1)
        cases = [c for c in TEST_CASES if c[0] in set(wanted)]

    bins = make_timing_bins(par_threads, include_par=not args.no_par)

    log("=" * 64)
    log("MST Benchmark  ─  ξ (shrinkage)  +  t̂ (normalised throughput)")
    log(f"  Sizes   : {[c[0] for c in cases]}")
    log(f"  Algos   : {[l for l, _, _ in bins]}")
    log(f"  Seeds   : {SEEDS}")
    log(f"  Target  : {args.target_sec}s / size  "
        f"trials=[{args.min_trials}, {args.max_trials}]")
    log("=" * 64)

    if args.build:
        build_all(par_threads)

    if args.gen:
        generate_data(cases)

    missing = [p.name for c in cases for _, p in instances(c[0])
               if not p.exists()]
    if missing:
        log(f"Missing data files: {missing}. Re-run with --gen.", "ERROR")
        sys.exit(1)

    if not args.skip_verify and not args.xi_only:
        verify_all(cases, bins)

    xi_rows = collect_xi(cases, n_repeats=args.xi_repeats)

    timing_results, trials = {}, {}
    if not args.xi_only:
        probe_ms = probe_once(cases, bins)
        trials   = calc_trials(
            probe_ms, cases, bins,
            target_ms, args.min_trials, args.max_trials,
        )
        log("")
        log("Main timing …")
        log("")
        timing_results = run_timing(cases, bins, trials)

    write_outputs(cases, bins, timing_results, trials, xi_rows, out_dir)
    log("\nAll done.")

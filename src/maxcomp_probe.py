#!/usr/bin/env python3
"""Is `t` large enough to contract the giant component in one super-step?

Background
----------
BMSBoruvka runs t Boruvka rounds per super-step, with
t = ceil((log2 n)^(2/3)) and P = ceil(log2 n / t) super-steps. Super-step 1
activates the k = m/P lightest edges, which at the logn_* densities is a
subgraph of mean degree well below the ln n connectivity threshold: a giant
component plus stragglers, not a connected graph.

If t rounds are enough to contract that giant component to a single node,
almost every edge in the next activation batch is intra-component and gets
filtered, so super-step 2 sees a few hundred edges. If t rounds fall short,
the giant component is still in two or three pieces, a large fraction of
batch 2 spans components, and total edge work rises sharply.

C_trace cannot see the difference — the component *count* is much the same
either way. maxcomp_trace (added for this probe) can.

What this measures
------------------
For each (size, seed): the largest component after super-step 1 at the
default t, and again at t+1 and t+2 when the default leaves it incomplete.
Then wall-clock for the clean (uninstrumented) binary at t and t+1, to see
whether raising t pays for itself.

Run it from src/ (the sbatch wrapper does this):

    python3 maxcomp_probe.py --build --sizes logn_300k,logn_1m --n-seeds 20
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BIN_DIR = SCRIPT_DIR / "bin_probe"

# tag -> (n, m) with m = int(n ln n). Mean degree is 2 ln n, matching
# TEST_CASES Group A.
#
# The four sizes outside the benchmark suite are there to test the sawtooth.
# Job 12398241 found super-step 1 failing to contract the giant component on
# 40% of logn_300k instances but only 5% of logn_1m ones, and the proposed
# explanation is the ceiling in t = ceil(x), x = (log2 n)^(2/3): a size whose
# x sits just below an integer gets almost nothing from the ceiling, and one
# whose x sits just above gets nearly a whole round. x crosses an integer at
# n = 2^(k^1.5), i.e. at 26,559 and 375,970. So pairs straddling each:
#
#   tag          n        x      t  ceil(x)-x   predicted
#   logn_26k     26,000   5.992  6    0.008     fails often
#   logn_30k     30,000   6.048  7    0.952     clean
#   logn_360k   360,000   6.984  7    0.016     fails often, worse than 300k
#   logn_400k   400,000   7.022  8    0.977     clean, though n is larger
#
# A failure rate that breaks at those two n, and is non-monotone in n across
# them, is hard to get from anything but the rounding.
SIZES = {
    "logn_26k":  (26_000, 264_312),
    "logn_30k":  (30_000, 309_268),
    "logn_100k": (100_000, 1_151_292),
    "logn_300k": (300_000, 3_783_461),
    "logn_360k": (360_000, 4_605_789),
    "logn_400k": (400_000, 5_159_687),
    "logn_1m":   (1_000_000, 13_815_510),
}

# How many instances to name when several tie for the largest c.
NAME_LIMIT = 6

# Largest component at or above this fraction of n counts as "contracted".
# The remainder is always a handful of stragglers that no t will absorb.
COMPLETE = 0.99


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compute_t(n: int) -> int:
    """Mirror of computeT() in BMSBoruvka.cpp."""
    if n <= 4:
        return 1
    return max(1, math.ceil(math.pow(math.log2(n), 2.0 / 3.0)))


def build() -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    flags = ["-O2", "-std=c++17"]
    jobs = [
        (["g++"] + flags + [str(SCRIPT_DIR / "BMSBoruvka.cpp"),
                            "-o", str(BIN_DIR / "bms")], "bms"),
        (["g++"] + flags + ["-DBMS_XI", str(SCRIPT_DIR / "BMSBoruvka.cpp"),
                            "-o", str(BIN_DIR / "bms_xi")], "bms_xi"),
        (["g++", "-O2", str(SCRIPT_DIR / "gen.cpp"),
          "-o", str(BIN_DIR / "gen")], "gen"),
    ]
    for cmd, name in jobs:
        log(f"  compiling {name}")
        if subprocess.run(cmd).returncode:
            sys.exit(f"build failed: {name}")
    log("Build complete.")


def generate(n: int, m: int, seed: int, dest: Path) -> None:
    with open(dest, "w") as fout:
        r = subprocess.run([str(BIN_DIR / "gen"), str(n), str(m),
                            "--seed", str(seed)],
                           stdout=fout, stderr=subprocess.DEVNULL)
    if r.returncode:
        dest.unlink(missing_ok=True)
        sys.exit(f"gen failed for n={n} m={m} seed={seed}")


def _run(binary: str, graph: Path, t: int | None, repeat: int = 1) -> str:
    cmd = [str(BIN_DIR / binary), "--quiet"]
    if repeat > 1:
        cmd += ["--repeat", str(repeat)]
    if t is not None:
        cmd.append(f"--t={t}")
    with open(graph) as fin:
        r = subprocess.run(cmd, stdin=fin, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, text=True)
    if r.returncode:
        sys.exit(f"{binary} failed on {graph.name}:\n{r.stderr[:800]}")
    return r.stderr


def structural(graph: Path, t: int | None) -> dict:
    """Trace counters from the instrumented binary."""
    for line in _run("bms_xi", graph, t).splitlines():
        line = line.strip()
        if line.startswith("{") and '"maxcomp_trace"' in line:
            return json.loads(line)
    sys.exit(f"no summary line from bms_xi on {graph.name} (t={t})")


def timings(graph: Path, t: int, repeat: int) -> list[float]:
    """Per-repeat MST construction times, warm-up discarded."""
    ms = [json.loads(l)["ms"]
          for l in _run("bms", graph, t, repeat).splitlines()
          if l.strip().startswith("{") and '"timing"' in l]
    if len(ms) < 2:
        sys.exit(f"bms gave {len(ms)} timings on {graph.name} (t={t})")
    return ms[1:]


def probe_one(tag: str, n: int, m: int, seed: int, workdir: Path,
              repeat: int) -> dict:
    graph = workdir / f"probe_{tag}_{seed}.txt"
    generate(n, m, seed, graph)
    try:
        t0 = compute_t(n)
        s = structural(graph, None)
        mx = s["maxcomp_trace"]
        Mt = s["M_trace"]
        carry = s.get("carry_trace") or []
        comps = s.get("carry_comps") or []

        row = {
            "tag": tag, "n": n, "m": m, "seed": seed,
            "t_default": t0,
            "steps": len(s["C_trace"]),
            "C_after_1": s["C_trace"][1] if len(s["C_trace"]) > 1 else 1,
            "maxcomp_after_1": mx[0] if mx else 0,
            "M_2": Mt[1] if len(Mt) > 1 else 0,
            "carry_1": carry[0] if carry else 0,
            # Condition (H) bounds the carried edges m'_i against the active
            # component count A_i, so the edge count alone cannot produce the
            # ratio. bms_xi reports both; record both.
            "carry_comps_1": comps[0] if comps else 0,
            "scan_per_edge": s.get("scan_per_edge", ""),
        }
        row["contracted"] = row["maxcomp_after_1"] >= COMPLETE * n

        # Raising t: how far must it go before super-step 1 finishes?
        row["t_fix"] = ""
        if not row["contracted"]:
            for t in (t0 + 1, t0 + 2, t0 + 3):
                s2 = structural(graph, t)
                mx2 = s2["maxcomp_trace"]
                if mx2 and mx2[0] >= COMPLETE * n:
                    row["t_fix"] = t
                    row["maxcomp_fixed"] = mx2[0]
                    row["M_2_fixed"] = (s2["M_trace"][1]
                                        if len(s2["M_trace"]) > 1 else 0)
                    break

        # Cost of the extra round, on the uninstrumented binary.
        for label, t in (("t0", t0), ("t1", t0 + 1)):
            ms = timings(graph, t, repeat)
            row[f"{label}_min"] = min(ms)
            row[f"{label}_mean"] = statistics.mean(ms)
        return row
    finally:
        graph.unlink(missing_ok=True)


def report(rows: list[dict], out: Path, repeat: int) -> None:
    lines: list[str] = []
    add = lines.append
    add("# Is `t` large enough to contract the giant component?\n")
    add(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    add(f"`t` is the per-super-step Boruvka round count, "
        f"`ceil((log2 n)^(2/3))`. A super-step is counted as having "
        f"contracted the giant component when the largest component holds "
        f"at least {COMPLETE:.0%} of n; the rest is always stragglers.\n")
    add(f"Timings are from the uninstrumented binary, {repeat} in-process "
        f"repeats with the first discarded. `min` is quoted alongside the "
        f"mean because it is the estimate least contaminated by interference "
        f"— noise only ever adds.\n")

    for tag in dict.fromkeys(r["tag"] for r in rows):
        sel = [r for r in rows if r["tag"] == tag]
        n = sel[0]["n"]
        t0 = sel[0]["t_default"]
        short = [r for r in sel if not r["contracted"]]
        add(f"\n## {tag} — n = {n:,}, m = {sel[0]['m']:,}, default t = {t0}\n")
        add(f"Super-step 1 left the giant component incomplete in "
            f"**{len(short)} of {len(sel)}** instances.\n")
        add("| seed | C after 1 | largest after 1 | % of n | M entering 2 | "
            "carry m'₁ | comps A₁ | contracted | t needed |")
        add("|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for r in sorted(sel, key=lambda r: r["seed"]):
            add(f"| {r['seed']} | {r['C_after_1']:,} | "
                f"{r['maxcomp_after_1']:,} | "
                f"{100 * r['maxcomp_after_1'] / r['n']:.2f}% | "
                f"{r['M_2']:,} | {r['carry_1']} | "
                f"{r['carry_comps_1'] or '—'} | "
                f"{'yes' if r['contracted'] else '**no**'} | "
                f"{r['t_fix'] or '—'} |")

        if short:
            add(f"\nRaising t for the {len(short)} incomplete instances:\n")
            add("| seed | t | largest after 1 | % of n | M entering 2 |")
            add("|---|---:|---:|---:|---:|")
            for r in sorted(short, key=lambda r: r["seed"]):
                if r["t_fix"]:
                    add(f"| {r['seed']} | {r['t_fix']} | "
                        f"{r['maxcomp_fixed']:,} | "
                        f"{100 * r['maxcomp_fixed'] / r['n']:.2f}% | "
                        f"{r['M_2_fixed']:,} |")
                else:
                    add(f"| {r['seed']} | — | not fixed by t+3 | | |")

        add(f"\n### Cost of the extra round (t = {t0} vs {t0 + 1})\n")
        add("| group | instances | t min (ms) | t+1 min (ms) | change | "
            "t mean (ms) | t+1 mean (ms) | change |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, group in (("incomplete at default t", short),
                             ("contracted at default t",
                              [r for r in sel if r["contracted"]]),
                             ("all", sel)):
            if not group:
                continue
            a = statistics.mean(r["t0_min"] for r in group)
            b = statistics.mean(r["t1_min"] for r in group)
            c = statistics.mean(r["t0_mean"] for r in group)
            d = statistics.mean(r["t1_mean"] for r in group)
            add(f"| {label} | {len(group)} | {a:.1f} | {b:.1f} | "
                f"{100 * (b - a) / a:+.1f}% | {c:.1f} | {d:.1f} | "
                f"{100 * (d - c) / c:+.1f}% |")

    carry_report(rows, add)

    out.write_text("\n".join(lines) + "\n")
    log(f"Report written to {out}")


def carry_report(rows: list[dict], add) -> None:
    """Condition (H) across every instance in the run.

    (H) asks for a constant c with m'_i <= c * A_i. Both quantities are per
    instance, so the only honest summary is the distribution of the pair and
    the largest ratio in it — an average over instances would not be a bound.
    """
    add("\n## Carry-over and Condition (H)\n")

    carried = [r for r in rows if r["carry_1"]]
    add(f"{len(carried)} of {len(rows)} instances carried an edge into "
        f"super-step 2.\n")

    if not carried:
        add("No instance carried anything, so this run says nothing about c.")
        return

    pairs: dict[tuple[int, int], list[dict]] = {}
    for r in carried:
        pairs.setdefault((r["carry_1"], r["carry_comps_1"]), []).append(r)

    add("| carried m'₁ | components A₁ | c = m'₁/A₁ | instances |")
    add("|---:|---:|---:|---:|")
    for (m1, a1), group in sorted(pairs.items()):
        ratio = f"{m1 / a1:.3f}" if a1 else "—"
        add(f"| {m1} | {a1 or '—'} | {ratio} | {len(group)} |")

    ratios = [r["carry_1"] / r["carry_comps_1"] for r in carried
              if r["carry_comps_1"]]
    if not ratios:
        add("\nNo instance reported a component count, so c is not "
            "determined by this run.")
        return

    worst = max(ratios)
    at_worst = sorted((r for r in carried
                       if r["carry_comps_1"] and
                       r["carry_1"] / r["carry_comps_1"] == worst),
                      key=lambda r: (r["tag"], r["seed"]))
    shown = [f"{r['tag']} seed {r['seed']}" for r in at_worst[:NAME_LIMIT]]
    where = ", ".join(shown)
    if len(at_worst) > NAME_LIMIT:
        where += f" and {len(at_worst) - NAME_LIMIT} more"
    add(f"\nLargest ratio observed: **c = {worst:.3f}**, "
        f"at {len(at_worst)} instance{'' if len(at_worst) == 1 else 's'} "
        f"— {where}.\n")

    # Whether the caveat applies is a property of the sizes actually run, not
    # of the sizes this script shipped with. d̄ = 2m/n against the ln n
    # connectivity threshold.
    sparsest = min((2 * r["m"] / r["n"]) / math.log(r["n"]) for r in rows)
    add("This is the largest value seen in this run, not a proven bound.")
    if sparsest > 1.5:
        add(f"\nEvery size here runs at d̄ of at least {sparsest:.1f} ln n, "
            "well above the connectivity threshold, where super-step 1 "
            "usually contracts the giant component outright and carry stays "
            "at zero. A group at or below d̄ = ln n should be expected to "
            "move c, and nothing in this run bears on what it would move to.")
    else:
        add(f"\nThe sparsest size here runs at d̄ = {sparsest:.1f} ln n, at or "
            "below the connectivity threshold, so this run does exercise the "
            "regime (H) is about.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", action="store_true", help="compile first")
    p.add_argument("--sizes", default="logn_300k,logn_1m",
                   help=f"comma-separated, from {','.join(SIZES)}")
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--seed", type=int, default=42, help="first seed")
    p.add_argument("--repeats", type=int, default=10,
                   help="in-process timing repeats (first discarded)")
    p.add_argument("--output-dir", default="results/maxcomp_probe")
    p.add_argument("--workdir", default=os.environ.get("TMPDIR", "/tmp"),
                   help="where graphs are written, one at a time")
    args = p.parse_args()

    tags = [s.strip() for s in args.sizes.split(",") if s.strip()]
    for tag in tags:
        if tag not in SIZES:
            sys.exit(f"unknown size '{tag}'; known: {', '.join(SIZES)}")

    if args.build:
        build()
    for b in ("bms", "bms_xi", "gen"):
        if not (BIN_DIR / b).exists():
            sys.exit(f"missing {BIN_DIR / b}; run with --build")

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(workdir).free / 2**30
    log(f"Workdir {workdir} ({free_gb:.1f} GB free)")

    outdir = Path(args.output_dir)
    if not outdir.is_absolute():
        outdir = SCRIPT_DIR / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    seeds = range(args.seed, args.seed + args.n_seeds)
    rows: list[dict] = []
    for tag in tags:
        n, m = SIZES[tag]
        log(f"{tag}: n={n:,} m={m:,} d̄={2 * m / n:.1f} "
            f"default t={compute_t(n)}, seeds {seeds.start}–{seeds.stop - 1}")
        for seed in seeds:
            r = probe_one(tag, n, m, seed, workdir, args.repeats)
            rows.append(r)
            note = "" if r["contracted"] else \
                f"  -> incomplete, needs t={r['t_fix'] or '>t+3'}"
            pct = 100 * r["maxcomp_after_1"] / n
            log(f"  seed {seed}: largest after 1 = "
                f"{r['maxcomp_after_1']:,} ({pct:.2f}%), "
                f"M_2 = {r['M_2']:,}, carry = {r['carry_1']}{note}")

    import csv
    csv_path = outdir / "maxcomp_probe.csv"
    cols = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    log(f"CSV written to {csv_path}")

    report(rows, outdir / "maxcomp_probe.md", args.repeats)


if __name__ == "__main__":
    main()

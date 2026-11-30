#!/usr/bin/env python3
"""P7-0c decision 3 (2026-10-28): late arm_servo cycles against the Gazebo real time factor.

    python3 analyze_p70c_timing.py logs/p70d_*.timing.npz [--out results/p70d_timing.json] [--png results/p70d_timing.png]

Input: aerial_manip_ws tools/timing_probe.py (wall arrival time of /clock, /servo/command, gz world stats).
Per run, over the commands of the run (the first 2 s of streaming dropped):
  late cycle        /servo/command interval > 30 ms in sim time (header stamps)
  wall interval     the same interval in wall time (arrival at the probe)
  local RTF         d sim / d wall of /clock over the 0.2 s (wall) before the late command's arrival
  gz RTF            gz stats real_time_factor nearest in wall time
  clock gap         the largest wall gap between /clock messages in that 0.2 s
Reading: late cycles where the local RTF drops -> the simulation slowed / stalled (sim artefact); late cycles at a
normal RTF with a long wall interval -> arm_servo (its process) was late.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def run(f):
    d = np.load(f)
    wc, sc = d["wall_clock"], d["sim_clock"]
    wk, sk = d["wall_cmd"], d["sim_cmd"]
    ws, rtf = d["wall_stats"], d["rtf"]
    out = {"name": Path(f).name.replace(".timing.npz", ""), "cycles": 0}
    if len(sk) < 100 or len(sc) < 100:
        return out
    gaps = np.flatnonzero(np.diff(sk) > 1.0)  # streaming sessions (arm_servo streams during a task only)
    keep = np.ones(len(sk), bool)
    for s in np.split(np.arange(len(sk)), gaps + 1):
        keep[s[sk[s] < sk[s[0]] + 2.0]] = False
    k = np.flatnonzero(keep[1:] & keep[:-1]) + 1  # interval k-1 -> k inside a session
    dsim, dwall = sk[k] - sk[k - 1], wk[k] - wk[k - 1]
    late = dsim > 0.03

    def local(t):
        m = (wc > t - 0.2) & (wc <= t)
        if m.sum() < 3:
            return np.nan, np.nan
        return (sc[m][-1] - sc[m][0]) / (wc[m][-1] - wc[m][0]), float(np.diff(wc[m]).max())

    loc = np.array([local(t) for t in wk[k]])
    g = np.array([rtf[np.argmin(np.abs(ws - t))] if len(ws) else np.nan for t in wk[k]])
    rtf_all = (sc[-1] - sc[0]) / (wc[-1] - wc[0])
    slow = loc[:, 0] < 0.8 * np.nanmedian(loc[:, 0])
    out.update({
        "cycles": int(len(k)), "late": int(late.sum()), "late_share": float(late.mean()),
        "rtf_run": float(rtf_all), "rtf_local_median": float(np.nanmedian(loc[:, 0])),
        "rtf_local_late_median": float(np.nanmedian(loc[late, 0])) if late.any() else None,
        "rtf_local_ontime_median": float(np.nanmedian(loc[~late, 0])),
        "gz_rtf_late_median": float(np.nanmedian(g[late])) if late.any() else None,
        "gz_rtf_ontime_median": float(np.nanmedian(g[~late])),
        "late_in_slow": int((late & slow).sum()), "slow_cycles": int(slow.sum()),
        "late_given_slow": float(late[slow].mean()) if slow.any() else None,
        "late_given_normal": float(late[~slow].mean()),
        "wall_interval_late_ms": [float(np.median(1e3 * dwall[late])), float(np.max(1e3 * dwall[late]))]
        if late.any() else None,
        "wall_interval_ontime_p99_ms": float(np.percentile(1e3 * dwall[~late], 99)),
        "clock_gap_late_median_ms": float(np.nanmedian(1e3 * loc[late, 1])) if late.any() else None,
        "clock_gap_ontime_median_ms": float(np.nanmedian(1e3 * loc[~late, 1])),
        "clock_rate_hz": float(len(wc) / (wc[-1] - wc[0])),
    })
    out["_series"] = (wk[k] - wk[k][0], loc[:, 0], dsim * 1e3, late)
    return out


def ms(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "-"
    return f"{np.mean(v):.3g} ± {np.std(v, ddof=1):.2g}" if len(v) > 1 else f"{v[0]:.3g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--out", default="results/p70d_timing.json")
    ap.add_argument("--png")
    a = ap.parse_args()
    res = [run(f) for f in a.npz]
    Path(a.out).write_text(json.dumps([{k: v for k, v in r.items() if k != "_series"} for r in res], indent=1))
    rows = [("late cycles / cycles", lambda r: f"{r['late']}/{r['cycles']}"),
            ("RTF over the run", lambda r: f"{r['rtf_run']:.3f}"),
            ("local RTF (0.2 s), on-time cycles, median", lambda r: f"{r['rtf_local_ontime_median']:.3f}"),
            ("local RTF (0.2 s), late cycles, median", lambda r: f"{r['rtf_local_late_median'] or 0:.3f}"),
            ("gz stats RTF on-time / late, median", lambda r: f"{r['gz_rtf_ontime_median']:.3f} / "
                                                              f"{r['gz_rtf_late_median'] or 0:.3f}"),
            ("P(late | local RTF < 0.8 median) / P(late | normal)", lambda r: f"{r['late_given_slow'] or 0:.2f} / "
                                                                             f"{r['late_given_normal']:.3f}"),
            ("late cycles in slow windows", lambda r: f"{r['late_in_slow']}/{r['late']}"),
            ("wall interval of late cycles median / max [ms]", lambda r: "{:.0f} / {:.0f}".format(
                *r["wall_interval_late_ms"]) if r["wall_interval_late_ms"] else "-"),
            ("wall interval on-time p99 [ms]", lambda r: f"{r['wall_interval_ontime_p99_ms']:.0f}"),
            ("largest /clock wall gap, on-time / late, median [ms]",
             lambda r: f"{r['clock_gap_ontime_median_ms']:.1f} / {r['clock_gap_late_median_ms'] or 0:.1f}"),
            ("/clock rate [Hz]", lambda r: f"{r['clock_rate_hz']:.0f}")]
    rs = [r for r in res if r["cycles"]]
    print("| | " + " | ".join(r["name"][-15:] for r in rs) + " |\n|---|" + "---|" * len(rs))
    for name, f in rows:
        print(f"| {name} | " + " | ".join(f(r) for r in rs) + " |")
    print(f"\nlate share {ms([100 * r['late_share'] for r in rs])} %, "
          f"late in slow windows {ms([r['late_in_slow'] / max(r['late'], 1) for r in rs])}")
    if a.png and rs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(rs), 1, figsize=(11, 2.6 * len(rs)), squeeze=False)
        for ax, r in zip(axes[:, 0], rs):
            t, rtf, dsim, late = r["_series"]
            ax.plot(t, rtf, color="#1f5fa8", lw=1.0, label="local RTF (/clock, 0.2 s)")
            ax.set_ylabel("RTF")
            ax.set_ylim(0, 1.5)
            ax2 = ax.twinx()
            ax2.plot(t[late], dsim[late], "o", ms=4, color="#d9822b", label="late cycle: sim interval [ms]")
            ax2.set_ylabel("sim interval [ms]")
            ax2.set_ylim(0, 80)
            ax.set_title(r["name"], fontsize=9)
            ax.grid(alpha=0.3)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
        axes[-1, 0].set_xlabel("wall time from the first command [s]")
        fig.tight_layout()
        fig.savefig(a.png, dpi=85)


if __name__ == "__main__":
    main()

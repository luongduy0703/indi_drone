#!/usr/bin/env python3
"""PID vs INDI overlays and tables per Phase 5 program.

    python3 plot_compare.py logs/p5_*.ulg       -> results/p5_<program>_compare.png, _events.png, _events.csv

Overlay: attitude error roll / pitch / yaw, horizontal and vertical position deviation (ground truth) and the
motor commands range, all runs (thin) of both controllers on the time since the first disturbance; shaded:
the disturbance events of the first run. Events: max attitude error and recovery time per event label,
mean +- std over the runs (from analyze_disturbance.analyze). Variants (pulse, manip_low, manip_high): PID, INDI and
the INDI parameter variants (J x0.7 / x1.3, DTN_MAX 1.0) per event -> results/p5_<program>_variants.png.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analyze_disturbance as ad  # noqa: E402
import analyze_flight as af  # noqa: E402

COLORS = {"pid": "tab:blue", "indi": "tab:red"}


def load_run(path):
    d = af.load(path)
    d["att_err"] = af.attitude_error(d)
    evs = ad.events_of(path)
    if evs:
        t_ref = evs[0]["t0"] - d["t0_us"] * 1e-6
    else:  # payload: start of the measurement window
        w = ad.payload_window(d)
        t_ref = w[0] if w else (d["t_liftoff"] or 0.0) + 5.0
    return d, evs, t_ref


def overlay(program, runs, out):
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
    labels = ["roll err [°]", "pitch err [°]", "yaw err [°]", "pos dev [m]", "motors min / max"]
    shaded = False
    # end of the plot: last disturbance end + 6 s of the first run (before the landing), whole flight without events
    _, (d_first, evs_first, t_ref_first) = next(iter(runs.values()))[0]
    t_last = np.inf
    if not evs_first:
        w = ad.payload_window(d_first)
        t_last = (w[1] - t_ref_first) if w else np.inf
    else:
        t0_log = d_first["t0_us"] * 1e-6
        t_last = max((e["t1"] if e["t1"] is not None else e["t0"]) - t0_log - t_ref_first for e in evs_first) + 6.0
    for ctrl, items in runs.items():
        for k, (path, (d, evs, t_ref)) in enumerate(items):
            c = COLORS[ctrl]
            lab = ctrl.upper() if k == 0 else None
            t = d["t_att"] - t_ref
            v = (t > -3.0) & (t < t_last)
            for i in range(3):
                axes[i].plot(t[v], np.degrees(d["att_err"][i, v]), color=c, lw=0.6, alpha=0.7, label=lab)
            tg = d["t_gt"] - t_ref
            vg = (tg > -3.0) & (tg < t_last)
            # position reference: 2 s before the first disturbance, first 5 s of the hover window without events
            before = (tg >= -2.0) & (tg < 0.0) if evs else (tg >= 0.0) & (tg < 5.0)
            if before.sum() > 3:
                ref = d["pos_gt"][:, before].mean(axis=1)
                dev = d["pos_gt"] - ref[:, None]
                axes[3].plot(tg[vg], np.hypot(dev[0, vg], dev[1, vg]), color=c, lw=0.8, alpha=0.7,
                             label=lab and f"{lab} xy")
                axes[3].plot(tg[vg], dev[2, vg], color=c, lw=0.6, ls="--", alpha=0.7, label=lab and f"{lab} z (down)")
            tm = d["t_mot"] - t_ref
            vm = (tm > -3.0) & (tm < t_last)
            axes[4].plot(tm[vm], d["motors"][:, vm].min(axis=0), color=c, lw=0.5, alpha=0.6, label=lab)
            axes[4].plot(tm[vm], d["motors"][:, vm].max(axis=0), color=c, lw=0.5, alpha=0.6)
            if not shaded and evs:
                shaded = True
                t0_log = d["t0_us"] * 1e-6
                for e in evs:
                    a = e["t0"] - t0_log - t_ref
                    b = (e["t1"] - t0_log - t_ref) if e["t1"] is not None else None
                    for ax in axes:
                        if b is not None and b > a:
                            ax.axvspan(a, b, color="0.85", zorder=0)
                        else:
                            ax.axvline(a, color="0.6", lw=0.6, zorder=0)
                    axes[0].text(a, 1.0, e["label"], rotation=90, fontsize=6, va="top",
                                 transform=axes[0].get_xaxis_transform())
    for ax, lab in zip(axes, labels):
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[3].legend(loc="upper right", fontsize=7, ncol=2)
    axes[4].set_xlabel("time since the first disturbance [s]" if evs_first else "time in the payload hover window [s]")
    axes[4].set_ylim(-0.05, 1.05)
    axes[0].set_xlim(-3.0 if evs_first else 0.0, t_last if np.isfinite(t_last) else None)
    fig.suptitle(f"{ad.PREFIX} {program}: PID (blue) vs INDI (red), {sum(len(v) for v in runs.values())} runs")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def event_bars(program, results, out_png, out_csv):
    """results: ctrl -> list of analyze() outputs"""
    labels = []
    for ctrl in ("pid", "indi"):
        for r in results.get(ctrl, []):
            for e in r["events"]:
                if e["label"] not in labels:
                    labels.append(e["label"])
    if not labels:
        return
    rows = []
    stats = defaultdict(dict)
    for label in labels:
        for ctrl in ("pid", "indi"):
            evs = [e for r in results.get(ctrl, []) for e in r["events"] if e["label"] == label]
            if not evs:
                continue
            att = np.array([max(e["att_err_max_deg"]) for e in evs])
            rec = [e.get("recovery_s", e.get("recovery_after_s")) for e in evs]
            rec_v = np.array([x for x in rec if x is not None], dtype=float)
            pos = np.array([e["pos_dev_max_m"][0] for e in evs if "pos_dev_max_m" in e])
            sd = lambda v: float(v.std(ddof=1)) if len(v) > 1 else 0.0  # noqa: E731
            stats[label][ctrl] = (att.mean(), sd(att))
            rows.append({"event": label, "ctrl": ctrl, "n": len(evs),
                         "att_err_max_deg_mean": round(float(att.mean()), 3), "att_err_max_deg_std": round(sd(att), 3),
                         "recovery_s_mean": round(float(rec_v.mean()), 3) if len(rec_v) else "",
                         "recovery_s_std": round(sd(rec_v), 3) if len(rec_v) else "",
                         "recovery_missing": len(rec) - len(rec_v),
                         "pos_dev_xy_m_mean": round(float(pos.mean()), 3) if len(pos) else "",
                         "pos_dev_xy_m_std": round(sd(pos), 3) if len(pos) else "",
                         "delta_limited_mean": (round(float(np.mean([e["delta_limited"] for e in evs
                                                                     if e.get("delta_limited") is not None])), 1)
                                                if ctrl == "indi" and any(e.get("delta_limited") is not None for e in evs)
                                                else ""),
                         "motor_sat_pct_mean": round(100 * float(np.mean([e["motor_sat_frac"] for e in evs])), 2)})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(labels) + 2), 4.5))
    x = np.arange(len(labels))
    for k, ctrl in enumerate(("pid", "indi")):
        m = [stats[l].get(ctrl, (np.nan, 0))[0] for l in labels]
        s = [stats[l].get(ctrl, (np.nan, 0))[1] for l in labels]
        ax.bar(x + (k - 0.5) * 0.4, m, 0.4, yerr=s, capsize=3, color=COLORS[ctrl], label=ctrl.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("max attitude error (any axis) [°]")
    ax.set_title(f"{ad.PREFIX} {program}: max attitude error per event, mean ± std")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


VARIANTS = [("", "pid", "PID", "tab:blue"), ("", "indi", "INDI", "tab:red"), ("_J0.7", "indi", "INDI J×0.7", "tab:orange"),
            ("_J1.3", "indi", "INDI J×1.3", "tab:purple"), ("_dtn1", "indi", "INDI DTN_MAX 1.0", "tab:green")]


def variant_bars(program, results_by_group, out_png):
    """max attitude error per event: PID, INDI and the INDI parameter variants (run_phase5.sh e, f)"""
    series = []
    for suffix, ctrl, name, color in VARIANTS:
        rs = results_by_group.get(program + suffix, {}).get(ctrl, [])
        if rs:
            series.append((name, color, rs))
    if len(series) < 3:
        return
    labels = []
    for _, _, rs in series:
        for r in rs:
            for e in r["events"]:
                if e["label"] not in labels and e["label"] != "abort":
                    labels.append(e["label"])
    fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(labels) + 2), 4.8))
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    for k, (name, color, rs) in enumerate(series):
        m, sd = [], []
        for label in labels:
            v = np.array([max(e["att_err_max_deg"]) for r in rs for e in r["events"] if e["label"] == label])
            m.append(v.mean() if len(v) else np.nan)
            sd.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        ax.bar(x + (k - (len(series) - 1) / 2) * w, m, w, yerr=sd, capsize=2, color=color, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("max attitude error (any axis) [°]")
    ax.set_title(f"{ad.PREFIX} {program}: PID, INDI and INDI parameter variants, mean ± std")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--prefix", default=ad.PREFIX, help="log tag prefix (campaign), also the output prefix")
    args = parser.parse_args()
    ad.PREFIX = args.prefix
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted(args.logs):
        program, ctrl = ad.group_name(Path(path).stem)
        if ctrl in COLORS:
            groups[program][ctrl].append(path)
    ad.RESULTS_DIR.mkdir(exist_ok=True)
    all_results = {}
    for program, by_ctrl in sorted(groups.items()):
        runs = {ctrl: [(p, load_run(p)) for p in paths] for ctrl, paths in by_ctrl.items()}
        out = ad.RESULTS_DIR / f"{ad.PREFIX}_{program}_compare.png"
        overlay(program, runs, out)
        results = {ctrl: [ad.analyze(p) for p in paths] for ctrl, paths in by_ctrl.items()}
        all_results[program] = results
        event_bars(program, results, ad.RESULTS_DIR / f"{ad.PREFIX}_{program}_events.png",
                   ad.RESULTS_DIR / f"{ad.PREFIX}_{program}_events.csv")
        print(out)
    for program in ("pulse", "manip_low", "manip_high"):
        if program in all_results:
            out = ad.RESULTS_DIR / f"{ad.PREFIX}_{program}_variants.png"
            variant_bars(program, all_results, out)
            print(out)


if __name__ == "__main__":
    main()

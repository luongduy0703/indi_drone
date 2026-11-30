#!/usr/bin/env python3
"""Phase 6 B decision 4: timeline of a "drone thrown" event in a pick flight: arm contacts (table / drone), motor
saturation, tilt and horizontal displacement (truth), arm joints.

    python3 plot_throw.py <ulog> <t0> <t1> [<ulog> <t0> <t1> ...] --out results/phase6b_throws.png
The bag is found next to the ULog (logs/bags/<tag>_<stamp>, as analyze_phase6b_pick.py).
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from pyulog import ULog

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analyze_contacts as ac  # noqa: E402
import analyze_phase6b_pick as pick  # noqa: E402

KIND_COLOR = {"table": "#d1495b", "drone": "#2e86ab", "ball": "#8ab17d"}


def panel(axs, ulg, t0, t1):
    bag = pick.bag_for(ulg)
    tr = pick.Truth(bag)
    u = ULog(ulg, ["actuator_motors"])
    am = u.get_dataset("actuator_motors").data
    ta = am["timestamp"] * 1e-6
    M = np.c_[[am[f"control[{c}]"] for c in range(4)]].T
    m = (ta >= t0) & (ta <= t1)
    eps = [e for e in ac.episodes(ac.load_contacts(bag)) if e["start"] <= t1 and e["start"] + e["duration"] >= t0]
    ax = axs[0]
    rows = {}
    for e in eps:
        key = f"{e['kind']}: {e['arm_link'].replace('_Pinion_Gear_1', '').replace('_1', '')}"
        y = rows.setdefault(key, len(rows))
        ax.broken_barh([(e["start"], max(e["duration"], 0.05))], (y - 0.35, 0.7), color=KIND_COLOR.get(e["kind"], "0.5"))
    ax.set_yticks(list(rows.values()), list(rows.keys()), fontsize=7)
    ax.set_title(Path(ulg).stem, fontsize=9)
    ax = axs[1]
    for c in range(4):
        ax.plot(ta[m], M[m, c], lw=0.8, label=f"motor {c + 1}")
    ax.set_ylabel("motor command")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=6, ncol=4, loc="lower left")
    k = (tr.t_d >= t0) & (tr.t_d <= t1)
    q = tr.q_d[k]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
    ax = axs[2]
    ax.plot(tr.t_d[k], tilt, color="k", lw=1.2, label="tilt [deg]")
    ax.set_ylabel("tilt [deg]")
    ax = axs[3]
    p0 = tr.p_d[k][0]
    ax.plot(tr.t_d[k], 100 * np.hypot(*(tr.p_d[k][:, :2] - p0[:2]).T), color="#2e86ab", lw=1.2, label="xy")
    ax.plot(tr.t_d[k], 100 * (tr.p_d[k][:, 2] - p0[2]), color="#d1495b", lw=1.2, label="z")
    ax.set_ylabel("drone moved [cm]")
    ax.legend(fontsize=7)
    ax = axs[4]
    j = (tr.t_j >= t0) & (tr.t_j <= t1)
    for n in ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4"):
        ax.plot(tr.t_j[j], [tr.q[i].get(n, np.nan) for i in np.flatnonzero(j)], lw=1, label=n.replace("Revolute_Joint_", "J"))
    ax.set_ylabel("joint [rad]")
    ax.set_xlabel("sim time [s]")
    ax.legend(fontsize=7, ncol=4)
    for a in axs:
        a.grid(alpha=0.3)
        a.set_xlim(t0, t1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", nargs="+")
    ap.add_argument("--out", default="results/phase6b_throws.png")
    a = ap.parse_args()
    ev = [(a.events[i], float(a.events[i + 1]), float(a.events[i + 2])) for i in range(0, len(a.events), 3)]
    fig, axs = plt.subplots(5, len(ev), figsize=(7 * len(ev), 12), sharex="col", squeeze=False,
                            gridspec_kw={"height_ratios": [1.3, 1, 1, 1, 1]})
    for c, (ulg, t0, t1) in enumerate(ev):
        panel(axs[:, c], ulg, t0, t1)
    fig.suptitle("arm contacts (red table, blue drone), motors, tilt and drift (truth), joints", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(a.out)


if __name__ == "__main__":
    main()

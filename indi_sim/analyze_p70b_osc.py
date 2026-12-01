#!/usr/bin/env python3
"""P7-0b decision 4 (2026-10-27): the ~12 Hz oscillation of the motor commands during the approach (P7-0 6.3).

    python3 analyze_p70b_osc.py logs/p70b_osc_*.ulg [--png results/p70b_osc.png] [--out results/p70b_osc.json]

Group = tag (p70b_osc_db<1|0>_comp<gt|none>). Windows (sim time, bag / ULog):
  hover     over_table -> the first task_state RETURNING (arm still at rest: the drone and INDI alone)
  approach  the first RETURNING -> the gripper starts closing (Revolute_Joint_Active +0.1 rad from where it was)
Signals, Welch PSD (1 s segments), band 8-16 Hz:
  motor     actuator_motors split into the mixer patterns (roll, pitch, yaw), 250 Hz
  J2 react  inertia about J2 (joint_limits workspace maximum) x J2 acceleration from /joint_states (100 Hz grid)
  J2 mdl react  the same from the modelled servo shaft (/servo_model/state position), 200 Hz grid
  J2 cmd    the command the modelled servos act on (/servo_model/state effort), 200 Hz grid
  J2 gz-mdl gz joint - modelled servo shaft (/servo_model/state position): how gz follows the model
Per window: peak frequency 5-30 Hz and RMS in 8-16 Hz of each signal; mean ± std per group.
Reading: a band in the motors and the J2 reaction with a flat J2 command -> servo / gz tracking (servo_model);
also in the J2 command with comp on only -> the compensation loop (drone pose -> IK -> arm -> drone); in the motors
in the hover window -> INDI itself.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyulog import ULog
from scipy.integrate import trapezoid
from scipy.signal import welch

from analyze_phase6b import bag_for, ev_time, mission, read_bag

MIX = np.array([[-1, 1, 1, -1], [1, -1, 1, -1], [1, 1, -1, -1]], float) / 4  # roll, pitch, yaw (quad X CA_ROTOR signs, 4022_gz_f450_arm)
I2 = 0.0179  # kg m^2, J2 inertia, workspace maximum (aerial_manip_sim joint_limits)
BAND = (8.0, 16.0)
SIGNALS = ("motor roll", "motor pitch", "motor yaw", "J2 react", "J2 mdl react", "J2 cmd", "J2 gz-mdl")


def psd(t, x, fs):
    """Welch PSD of x(t) resampled at fs"""
    if len(t) < 2 or t[-1] - t[0] < 1.0:
        return None
    g = np.arange(t[0], t[-1], 1.0 / fs)
    y = np.interp(g, t, x)
    f, p = welch(y - y.mean(), fs=fs, nperseg=int(fs), detrend="linear")
    return f, p


def summary(fp):
    if fp is None:
        return None
    f, p = fp
    m = (f >= 5) & (f <= 30)
    b = (f >= BAND[0]) & (f <= BAND[1])
    return {"peak_hz": float(f[m][np.argmax(p[m])]), "band_rms": float(np.sqrt(trapezoid(p[b], f[b])))}


def run(ulg):
    from sensor_msgs.msg import JointState
    ev = mission(ulg)["events"]
    bag = bag_for(ulg)
    t_over = ev_time(ev, "over_table")
    st = [(e["t"], e["state"]) for e in ev if e["event"] == "task_state"]
    t_ret = next((t for t, s in st if s.startswith("RETURNING") and "attempt" in s and t > t_over), None)
    stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # noqa: E731
    js = [(stamp(m), dict(zip(m.name, m.position))) for _, m in read_bag(bag, "/joint_states", JointState)]
    tj = np.array([t for t, _ in js])
    q2 = np.array([q.get("Revolute_Joint_2", np.nan) for _, q in js])
    grip = np.array([q.get("Revolute_Joint_Active", np.nan) for _, q in js])
    t_close = None
    if t_ret is not None:
        k0 = np.searchsorted(tj, t_ret)
        moved = np.flatnonzero((tj > t_ret) & (grip > grip[min(k0, len(grip) - 1)] + 0.1))
        t_close = float(tj[moved[0]]) if len(moved) else None
    sm = read_bag(bag, "/servo_model/state", JointState)
    ts = np.array([stamp(m) for _, m in sm])
    i2 = list(sm[0][1].name).index("Revolute_Joint_2") if sm else None
    shaft = np.array([m.position[i2] for _, m in sm]) if sm else np.zeros(0)
    cmd = np.array([m.effort[i2] for _, m in sm]) if sm else np.zeros(0)
    u = ULog(str(ulg), ["actuator_motors"]).data_list[0].data
    tm = u["timestamp"] * 1e-6
    M = np.c_[[u[f"control[{c}]"] for c in range(4)]].T @ MIX.T
    out = {"name": Path(ulg).stem, "t_over": t_over, "t_returning": t_ret, "t_close": t_close,
           "verdict": next((e for e in ev if e["event"] == "pick_done"), {}).get("ok"), "windows": {}, "psd": {}}
    for name, (a, b) in {"hover": (t_over, t_ret), "approach": (t_ret, t_close)}.items():
        if a is None or b is None or b - a < 1.5:
            continue
        sig = {}
        mm = (tm >= a) & (tm <= b)
        for k, ax in enumerate(("roll", "pitch", "yaw")):
            sig[f"motor {ax}"] = psd(tm[mm], M[mm, k], 250.0)
        mj = (tj >= a) & (tj <= b)
        g = np.arange(a, b, 0.01)
        if mj.sum() > 10:
            q = np.interp(g, tj[mj], q2[mj])
            acc = np.gradient(np.gradient(q, 0.01), 0.01)
            sig["J2 react"] = psd(g, I2 * acc, 100.0)
        ms = (ts >= a) & (ts <= b)
        if ms.sum() > 10:
            gs = np.arange(a, b, 0.005)
            qs = np.interp(gs, ts[ms], shaft[ms])
            sig["J2 mdl react"] = psd(gs, I2 * np.gradient(np.gradient(qs, 0.005), 0.005), 200.0)
            sig["J2 cmd"] = psd(ts[ms], cmd[ms], 200.0)
            sig["J2 gz-mdl"] = psd(g, np.interp(g, tj, q2) - np.interp(g, ts, shaft), 100.0)
        out["windows"][name] = {"dur": float(b - a), **{k: summary(v) for k, v in sig.items()}}
        out["psd"][name] = {k: [v[0].tolist(), v[1].tolist()] for k, v in sig.items() if v is not None}
    return out


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return f"{np.mean(v):.3g} ± {np.std(v, ddof=1):.2g}" if len(v) > 1 else f"{v[0]:.3g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--out", default="results/p70b_osc.json")
    ap.add_argument("--png")
    a = ap.parse_args()
    res = [run(u) for u in a.ulogs]
    for r in res:
        r["group"] = re.sub(r"_\d{8}_\d{6}$", "", r["name"])
    Path(a.out).write_text(json.dumps([{k: v for k, v in r.items() if k != "psd"} for r in res], indent=1))
    groups = defaultdict(list)
    for r in res:
        groups[r["group"]].append(r)
    for w in ("hover", "approach"):
        print(f"\n### {w}: RMS in {BAND[0]:g}-{BAND[1]:g} Hz (peak 5-30 Hz) per group, mean ± std\n")
        print("| group | n | " + " | ".join(SIGNALS) + " |\n|---|---|" + "---|" * len(SIGNALS))
        for g, rs in sorted(groups.items()):
            cells = []
            for s in SIGNALS:
                vals = [r["windows"].get(w, {}).get(s) for r in rs]
                vals = [v for v in vals if v]
                cells.append(f"{ms([v['band_rms'] for v in vals])} ({ms([v['peak_hz'] for v in vals])} Hz)"
                             if vals else "-")
            print(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sigs = ("motor pitch", "motor yaw", "J2 react", "J2 mdl react", "J2 cmd", "J2 gz-mdl")
        fig, axes = plt.subplots(2, len(sigs), figsize=(4 * len(sigs), 7), squeeze=False)
        colors = ("#1f5fa8", "#d9822b", "#2a9d5c", "#8e5cc2")
        for row, w in zip(axes, ("hover", "approach")):
            for ax, s in zip(row, sigs):
                for c, (g, rs) in zip(colors, sorted(groups.items())):
                    ps = [r["psd"].get(w, {}).get(s) for r in rs]
                    ps = [p for p in ps if p]
                    if not ps:
                        continue
                    f = np.array(ps[0][0])
                    p = np.mean([np.array(x[1]) for x in ps], axis=0)
                    ax.semilogy(f, p, color=c, lw=1.6, label=g.replace("p70b_osc_", ""))
                ax.axvspan(*BAND, color="0.85", zorder=0)
                ax.set_xlim(0, 40)
                ax.set_title(f"{w}: {s}", fontsize=9)
                ax.set_xlabel("Hz")
                ax.grid(alpha=0.3)
            row[0].set_ylabel("PSD (mean of runs)")
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.png, dpi=85)


if __name__ == "__main__":
    main()

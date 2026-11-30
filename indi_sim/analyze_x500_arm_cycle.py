#!/usr/bin/env python3
"""Phase 6 A1: takeoff / landing cycles on the arm stand (x500_arm_sitl.py cycle logs + <ulog>.arm.json).

    python3 analyze_x500_arm_cycle.py logs/a1_nom_r*_pid_*.ulg logs/a1_nom_r*_indi_*.ulg [--plot out.png]

Per run (ground truth, stand frame: x along the skids, y across, origin = stand centre):
  touchdown   first ground truth sample after COMMIT within 1 cm of the rest height (the skids on the pads),
              lateral position there and at the end of the log (the difference is the wall correction)
  seated      end of the log within 5 mm of the rest height and tilt < 1 deg (both skids on the pads)
  takeoff     max estimated tilt from liftoff to the arm unlock (AIRBORNE)
  impact      max body rate from COMMIT to the end
  contacts    arm link contacts (contact sensors), split takeoff (before AIRBORNE) / landing (after ARM_HOMING)
Groups: the tag without run index and date (a1_nom_r2_pid_<date> -> a1_nom_pid), mean +- std per group.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from pyulog import ULog

import analyze_flight as af

STAND_DESIGN = Path(__file__).resolve().parent / "gz" / "models" / "arm_stand" / "design.json"


def gt_attitude(path):
    att = af.topic(ULog(str(path), ["vehicle_attitude_groundtruth"]), "vehicle_attitude_groundtruth")
    return att["timestamp"], af.quat_to_euler(np.vstack([att[f"q[{i}]"] for i in range(4)]))


def to_stand(n, e, pose):
    """local NED (origin = world origin) -> stand frame; gz world ENU: x = e, y = n"""
    x, y = e - pose[0], n - pose[1]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return c * x + s * y, -s * x + c * y


def metrics(path, design):
    d = af.load(path)
    ev = json.loads(Path(path).with_suffix(".arm.json").read_text())
    t0 = d["t0_us"] * 1e-6  # event times are sim time = ULog absolute time
    seq = {e["to"]: e["t"] - t0 for e in ev["sequence"]}
    m = {"offset": ev.get("land_offset_stand", [0, 0])}
    m["realign"] = sum(e["to"] == "REALIGN" for e in ev["sequence"])
    m["retries"] = ev.get("failed_attempts", 0)
    m["aborted"] = bool(ev.get("landing_aborted", False))
    if "ARM_HOMING" in seq and "COMMIT" in seq:
        m["approach_s"] = seq["COMMIT"] - seq["ARM_HOMING"]
    m["landed"] = "LANDED" in seq
    z = d["pos_gt"][2]
    z_rest = np.median(z[d["t_gt"] < d["t_gt"][0] + 2.0])
    xs, ys = to_stand(d["pos_gt"][0], d["pos_gt"][1], design["pose"])
    if "COMMIT" in seq:
        j = np.searchsorted(d["t_gt"], seq["COMMIT"])
        m["commit_x"], m["commit_y"] = float(xs[j]), float(ys[j])
        after = np.flatnonzero((d["t_gt"] > seq["COMMIT"]) & (z > z_rest - 0.01))
        if len(after):
            i = after[0]
            m["td_x"], m["td_y"] = float(xs[i]), float(ys[i])
            m["td_err"] = float(np.hypot(xs[i], ys[i]))
        m["rate_max_land"] = float(np.degrees(np.abs(d["rate"][:, d["t_rate"] > seq["COMMIT"]])).max())
        m["commit_s"] = seq.get("LANDED", np.nan) - seq["COMMIT"]
    m["end_x"], m["end_y"] = float(xs[-1]), float(ys[-1])
    m["end_err"] = float(np.hypot(xs[-1], ys[-1]))
    t_att, eul = gt_attitude(path)
    tilt_end = np.degrees(np.hypot(*eul[:2, -1]))
    m["tilt_end"] = float(tilt_end)
    m["yaw_end"] = float(np.degrees(np.angle(np.exp(1j * (eul[2, -1] - eul[2, 0])))))
    m["dz_end"] = float(z[-1] - z_rest)
    m["seated"] = bool(abs(m["dz_end"]) < 0.005 and tilt_end < 1.0)
    if d["t_liftoff"] is not None and "AIRBORNE" in seq:
        to = (d["t_att"] >= d["t_liftoff"]) & (d["t_att"] <= seq["AIRBORNE"])
        m["takeoff_tilt"] = float(np.degrees(np.abs(d["euler"][:2, to])).max())
    c_to = [c for c in ev.get("contacts", []) if c["first"] - t0 < seq.get("AIRBORNE", np.inf)]
    c_land = [c for c in ev.get("contacts", []) if c["last"] - t0 > seq.get("ARM_HOMING", np.inf)]
    m["contacts_takeoff"] = len(c_to)
    m["contacts_landing"] = len(c_land)
    m["contact_pairs"] = sorted({(c["arm"].split("::")[1], c["other"].split("::")[-1])
                                 for c in ev.get("contacts", [])})
    if d["has_indi"]:
        active = d["mode"] == 1
        m["delta_limited"] = int(np.sum((d["delta_limited"] > 0) & active))
        m["fault"] = int(np.any(d["fault"] > 0))
    return m


ROWS = [("td_err", "lateral error at touchdown [cm]", 100, "{:.1f}"),
        ("end_err", "lateral error at rest (end) [cm]", 100, "{:.1f}"),
        ("yaw_end", "yaw at rest - yaw before takeoff [deg]", 1, "{:.1f}"),
        ("tilt_end", "tilt at rest [deg]", 1, "{:.2f}"),
        ("takeoff_tilt", "max tilt, liftoff to arm unlock [deg]", 1, "{:.2f}"),
        ("rate_max_land", "max body rate after COMMIT [deg/s]", 1, "{:.1f}"),
        ("commit_s", "COMMIT -> disarmed [s]", 1, "{:.1f}"),
        ("realign", "REALIGN events", 1, "{:.1f}"),
        ("retries", "failed alignment attempts (timeout -> climb)", 1, "{:.1f}"),
        ("approach_s", "landing request -> COMMIT [s]", 1, "{:.1f}"),
        ("contacts_takeoff", "arm contact pairs, takeoff", 1, "{:.0f}"),
        ("contacts_landing", "arm contact pairs, landing", 1, "{:.0f}"),
        ("delta_limited", "INDI delta_limited samples", 1, "{:.0f}"),
        ("fault", "INDI fault", 1, "{:.0f}")]


def group_of(path):
    return re.sub(r"_r\d+(?=_)", "", re.sub(r"_\d{8}_\d{6}$", "", Path(path).stem))


def plot(runs, design, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    cx, cy, fy = design["capture_x"], design["capture_y"], design["offset_free"]
    ax.plot([-cx, cx, cx, -cx, -cx], [-cy, -cy, cy, cy, -cy], color="0.4", lw=1, ls="--",
            label=f"skid capture (design) ±{100 * cx:.1f} / ±{100 * cy:.1f} cm")
    ax.axhspan(-fy, fy, color="tab:green", alpha=0.08, lw=0, label=f"arm clear of the pads |y| < {100 * fy:.1f} cm")
    cats = [("nom_pid", "nominal PID", "tab:blue"), ("nom_indi", "nominal INDI", "tab:orange"),
            ("off5", "offset 5 cm (INDI)", "tab:purple"), ("off10", "offset 10 cm (INDI)", "tab:red")]
    for key, label, color in cats:
        rs = [r for r in runs if key in r["group"] and "commit_x" in r]
        if not rs:
            continue
        for r in rs:
            ax.annotate("", (r["end_x"], r["end_y"]), (r["commit_x"], r["commit_y"]),
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.8, alpha=0.7))
            ax.plot(*r["offset"], "+", color=color, ms=8, mew=1.2)
        ok = [r for r in rs if r["seated"]]
        bad = [r for r in rs if not r["seated"]]
        ax.plot([r["commit_x"] for r in ok], [r["commit_y"] for r in ok], "o", color=color, ms=6,
                label=f"{label}: seated {len(ok)}/{len(rs)}")
        if bad:
            ax.plot([r["commit_x"] for r in bad], [r["commit_y"] for r in bad], "o", mfc="none", color=color,
                    ms=7, mew=1.5)
    ax.plot([], [], "o", mfc="none", color="k", label="not seated")
    ax.plot([], [], "+", color="k", ms=8, label="landing setpoint")
    ax.set_aspect("equal")
    ax.set_xlim(-0.30, 0.30)
    ax.set_ylim(-0.18, 0.18)
    ax.set_xlabel("stand x, along the skids [m]")
    ax.set_ylabel("stand y [m]")
    ax.set_title("A1: drone centre (ground truth) at COMMIT -> at rest")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--plot")
    args = ap.parse_args()
    design = json.loads(STAND_DESIGN.read_text())
    runs = []
    for p in args.logs:
        m = metrics(p, design)
        m["group"], m["name"] = group_of(p), Path(p).stem
        runs.append(m)
    print("| run | offset [cm] | touchdown x / y [cm] | rest x / y [cm] | yaw [deg] | tilt [deg] | seated | "
          "realign / retries | arm contacts |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        td = f"{100 * r['td_x']:+.1f} / {100 * r['td_y']:+.1f}" if "td_x" in r else "–"
        pairs = "; ".join(f"{a}–{b}" for a, b in r["contact_pairs"]) or "none"
        print(f"| {r['name']} | {100 * r['offset'][0]:+.0f} / {100 * r['offset'][1]:+.0f} | {td} | "
              f"{100 * r['end_x']:+.1f} / {100 * r['end_y']:+.1f} | {r['yaw_end']:+.1f} | {r['tilt_end']:.2f} | "
              f"{'ABORTED' if r['aborted'] else 'yes' if r['seated'] else 'NO'} | {r['realign']} / {r['retries']} | {pairs} |")
    groups = sorted({r["group"] for r in runs}, key=lambda g: [r["group"] for r in runs].index(g))
    print()
    print("| metric | " + " | ".join(f"{g} (n={sum(r['group'] == g for r in runs)})" for g in groups) + " |")
    print("|---|" + "---|" * len(groups))
    for key, label, k, f in ROWS:
        cells = []
        for g in groups:
            v = np.array([r[key] * k for r in runs if r["group"] == g and key in r], float)
            cells.append("–" if not len(v) else f.format(v[0]) if len(v) == 1
                         else f"{f.format(v.mean())} ± {f.format(v.std(ddof=1))}")
        print(f"| {label} | " + " | ".join(cells) + " |")
    print("| landing aborted | " + " | ".join(
        f"{sum(r['aborted'] for r in runs if r['group'] == g)}" for g in groups) + " |")
    print("| seated on the pads | " + " | ".join(
        f"{sum(r['seated'] for r in runs if r['group'] == g)}/{sum(r['group'] == g for r in runs)}"
        for g in groups) + " |")
    if args.plot:
        plot(runs, design, args.plot)
        print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 6 A: f450_arm takeoff / hover metrics (f450_arm_sitl.py hover logs), mean +- std per controller.

    python3 analyze_f450_arm.py logs/a_f450_arm_hover_r*_pid_*.ulg logs/a_f450_arm_hover_r*_indi_*.ulg

Hover window: from 2 s after reaching the median hover altitude - 0.03 m to 1 s before the landing descent. Takeoff: liftoff (ground truth)
to the hover window. Landing: ground truth position at the end of the log (on the test stand: z within 1 cm of
the spawn height).
"""

import argparse
import re
from pathlib import Path

import numpy as np

import analyze_flight as af

SPAWN_Z = -0.157  # ground truth z of the model on the test stand (NED, base_link above the stand)


def metrics(path, target):
    d = af.load(path)
    hw = af.hover_window(d)
    hover_alt = np.median(d["alt"][af.window_mask(d["t_pos"], hw)])  # PX4 holds a bit below the takeoff altitude
    t_reach = d["t_pos"][np.flatnonzero(d["alt"] > hover_alt - 0.03)[0]]
    win = (t_reach + 2.0, hw[1])
    m = {}
    mot = d["motors"][:, af.window_mask(d["t_mot"], win)]
    m["u_hover"] = float(mot.mean())
    err = np.degrees(af.attitude_error(d))[:, af.window_mask(d["t_att"], win)]
    m["att_rms_rp"] = float(np.sqrt(np.mean(err[:2] ** 2)))
    m["att_max_rp"] = float(np.abs(err[:2]).max())
    to = (d["t_att"] >= d["t_liftoff"]) & (d["t_att"] < win[0])
    m["takeoff_tilt_max"] = float(np.degrees(np.abs(d["euler"][:2, to])).max())
    gw = af.window_mask(d["t_gt"], win)
    xy = d["pos_gt"][:2, gw]
    m["xy_dev_max"] = float(np.hypot(*(xy - xy.mean(1, keepdims=True))).max())
    alt_gt = -(d["pos_gt"][2, gw] - d["pos_gt"][2, 0])
    m["alt_err_rms"] = float(np.sqrt(np.mean((alt_gt - target) ** 2)))
    m["alt_gt_mean"] = float(alt_gt.mean())
    m["land_xy"] = float(np.hypot(*d["pos_gt"][:2, -1]))
    m["on_stand"] = bool(abs(d["pos_gt"][2, -1] - SPAWN_Z) < 0.01)
    if d["has_indi"]:
        active = d["mode"] == 1
        flight = d["t_indi"] < win[1]
        m["delta_limited"] = int(np.sum((d["delta_limited"] > 0) & active & flight))
        m["delta_limited_land"] = int(np.sum((d["delta_limited"] > 0) & active & ~flight))
        m["fault"] = int(np.any(d["fault"] > 0))
    return m


ROWS = [("u_hover", "hover motor command u", "{:.3f}"), ("att_rms_rp", "attitude error RMS roll/pitch [deg]", "{:.3f}"),
        ("att_max_rp", "attitude error max roll/pitch [deg]", "{:.2f}"),
        ("takeoff_tilt_max", "max tilt during takeoff [deg]", "{:.2f}"),
        ("xy_dev_max", "max xy deviation in hover [m]", "{:.3f}"),
        ("alt_err_rms", "altitude error RMS (ground truth, to --altitude) [m]", "{:.3f}"),
        ("alt_gt_mean", "mean hover altitude above the takeoff point (ground truth) [m]", "{:.3f}"),
        ("land_xy", "landing xy offset from the stand centre [m]", "{:.3f}"),
        ("delta_limited", "delta_limited samples, takeoff + hover", "{:.0f}"),
        ("delta_limited_land", "delta_limited samples, descent + touchdown", "{:.0f}"), ("fault", "INDI fault", "{:.0f}")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--altitude", type=float, default=1.33, help="hover altitude above the takeoff point [m]")
    args = ap.parse_args()
    groups = {}
    for p in args.logs:
        ctrl = re.search(r"_(pid|indi)_\d{8}", Path(p).name).group(1)
        groups.setdefault(ctrl, []).append(metrics(p, args.altitude))
    ctrls = [c for c in ("pid", "indi") if c in groups]
    print("| metric | " + " | ".join(f"{c.upper()} (n={len(groups[c])})" for c in ctrls) + " |")
    print("|---|" + "---|" * len(ctrls))
    for key, label, f in ROWS:
        cells = []
        for c in ctrls:
            v = np.array([m[key] for m in groups[c] if key in m], float)
            cells.append(f"{f.format(v.mean())} ± {f.format(v.std(ddof=1))}" if len(v) > 1 else "–")
        print(f"| {label} | " + " | ".join(cells) + " |")
    print("| landed on the stand | " + " | ".join(
        f"{sum(m['on_stand'] for m in groups[c])}/{len(groups[c])}" for c in ctrls) + " |")


if __name__ == "__main__":
    main()

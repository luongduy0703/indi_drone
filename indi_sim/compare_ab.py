#!/usr/bin/env python3
"""INDI parameter A/B: hover vibration, roll / yaw doublet step response and rate lag, mean +- std over the runs.
Step response: only the steps with a full 1.5 s window (the last step of each doublet, back to 0), the 0.4 s
doublet steps do not reach 90 %.

    python3 compare_ab.py NAME=GLOB [NAME=GLOB ...]       e.g. base='logs/p4_r*_indi' ir36='logs/ab_ir36_r*_indi'
GLOB is the log prefix, the script appends _hover_*.ulg, _doublet_*.ulg, _yaw_doublet_*.ulg.
"""

import glob
import sys

import numpy as np

import analyze_flight as af


def ms(values, digits=2):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return "–"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{digits}f}"


def per_run_steps(paths, axis, key):
    """mean over the settled-start steps of each run"""
    out = []
    for p in paths:
        m = af.compute_metrics(af.load(p))
        steps = [s for s in m["roll_steps" if axis == 0 else "yaw_steps"] if s["settled_start"] and s[key] is not None]
        out.append(np.mean([s[key] for s in steps]) if steps else None)
    return out


def config_rows(name, prefix):
    hover = sorted(glob.glob(f"{prefix}_hover_*.ulg"))
    roll = sorted(glob.glob(f"{prefix}_doublet_*.ulg"))
    yaw = sorted(glob.glob(f"{prefix}_yaw_doublet_*.ulg"))
    hm = [af.compute_metrics(af.load(p)) for p in hover]
    rm = [af.compute_metrics(af.load(p)) for p in roll]
    ym = [af.compute_metrics(af.load(p)) for p in yaw]

    def steps(ms_, key, field):
        out = []
        for m in ms_:
            s = [x[field] for x in m[key] if x["window_s"] >= 1.0 and x[field] is not None]
            out.append(float(np.mean(s)) if s else None)
        return out

    row = {
        "n": f"{len(hover)}/{len(roll)}/{len(yaw)}",
        "hover diff RMS roll": ms([m["hover_motor_diff_rms_rpyt"][0] for m in hm], 5),
        "hover diff RMS yaw": ms([m["hover_motor_diff_rms_rpyt"][2] for m in hm], 5),
        "hover diff RMS total": ms([max(m["hover_motor_diff_rms"]) for m in hm], 5),
        "hover att RMS r/p/y [°]": " / ".join(ms([m[f"hover_att_err_rms_deg_{a}"] for m in hm], 3) for a in af.AXES),
        "roll overshoot [%]": ms(steps(rm, "roll_steps", "overshoot_pct"), 1),
        "roll rise [s]": ms(steps(rm, "roll_steps", "rise_10_90_s"), 3),
        "roll rate lag [ms]": ms([m["rate_tracking"].get("roll", {}).get("lag_ms") for m in rm], 1),
        "roll rate err RMS [°/s]": ms([m.get("hover_rate_err_rms_dps_roll") for m in rm], 2),
        "yaw overshoot [%]": ms(steps(ym, "yaw_steps", "overshoot_pct"), 1),
        "yaw rise [s]": ms(steps(ym, "yaw_steps", "rise_10_90_s"), 3),
        "yaw rate lag [ms]": ms([m["rate_tracking"].get("yaw", {}).get("lag_ms") for m in ym], 1),
        "yaw doublet diff RMS yaw": ms([m["hover_motor_diff_rms_rpyt"][2] for m in ym], 5),
        "delta_limited (yaw doublet)": ms([m.get("delta_limited_samples") for m in ym], 0),
        "fault": sum(bool(m.get("fault")) for m in hm + rm + ym),
    }
    return name, row


def main():
    configs = [config_rows(*a.split("=", 1)) for a in sys.argv[1:]]
    keys = list(configs[0][1])
    print("| metric | " + " | ".join(n for n, _ in configs) + " |")
    print("|---" * (len(configs) + 1) + "|")
    for k in keys:
        print(f"| {k} | " + " | ".join(str(r[k]) for _, r in configs) + " |")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P7-1 decision 2026-10-29 item 4: why INDI recovers slowly (~1.5 s instead of ~0.4 s) after the 0.74 N m step torque
is removed in 1 of 5 runs per axis (p71c3_disturb_indi_*, results/p71c3_pidcmp.json recovery_off).

recovery_off (analyze_disturbance.settle_time): time after the removal until |attitude error| < 0.5 deg on ALL three
axes (roll, pitch, yaw) for the rest of the 4 s window. Per step event and run, in [removal, removal + 4 s]: which axis
is the last one out of the band and when, the max error per axis, INDI flags (delta_limited, hold_limited,
landed_hold, fault), motor saturation (any motor >= 0.99 or <= 0.01), the attitude setpoint change (the position loop),
xy from the position setpoint, yaw rate and the yaw torque command.

usage: python3 investigate_indi_recovery.py --out results/p71i_recovery 'logs/p71c3_disturb_indi_*.ulg'
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from pyulog import ULog

import analyze_flight as af
from analyze_disturbance import BAND_DEG, events_of, settle_time

AX = ("roll", "pitch", "yaw")


def settle_band(t, err_deg, t_from, t_to, band):
    """analyze_disturbance.settle_time with another band"""
    m = (t >= t_from) & (t < t_to)
    out = np.flatnonzero(np.max(np.abs(err_deg[:, m]), axis=0) > band)
    if len(out) == 0:
        return 0.0
    return None if out[-1] + 1 >= m.sum() else float(t[m][out[-1] + 1] - t_from)


def ulog_topic(u, name):
    try:
        return u.get_dataset(name).data
    except (KeyError, IndexError, ValueError):
        return None


def one(path):
    d = af.load(path)
    d["att_err"] = af.attitude_error(d)
    off = d["t0_us"] * 1e-6
    u = ULog(str(path), ["indi_status", "trajectory_setpoint", "vehicle_local_position"])
    ind, sp, lp = (ulog_topic(u, n) for n in ("indi_status", "trajectory_setpoint", "vehicle_local_position"))
    ti = (ind["timestamp"].astype(np.int64) - d["t0_us"]) * 1e-6
    tsp = (sp["timestamp"].astype(np.int64) - d["t0_us"]) * 1e-6
    tlp = (lp["timestamp"].astype(np.int64) - d["t0_us"]) * 1e-6
    err = np.degrees(d["att_err"])
    t = d["t_att"]
    rows = []
    for ev in events_of(path):
        if ev.get("type") != "pulse":
            continue
        t1 = ev["t1"] - off
        w = (t >= t1) & (t < t1 + 4.0)
        rec = settle_time(t, err, t1, t1 + 4.0)
        rec_ax = {a: settle_time(t, err[i:i + 1], t1, t1 + 4.0) for i, a in enumerate(AX)}
        i_ax = 0 if "roll" in ev["label"] else 1
        late = (t >= t1 + 0.8) & (t < t1 + 4.0)  # after the first return into the band: outer loop overshoot
        overshoot = float(np.max(np.abs(err[i_ax, late])))
        t_os = float(t[late][np.argmax(np.abs(err[i_ax, late]))] - t1)
        rec_b = {b: settle_band(t, err, t1, t1 + 4.0, b) for b in (0.6, 1.0)}
        last_ax = max(rec_ax, key=lambda a: rec_ax[a] if rec_ax[a] is not None else 99.0)
        mi = (ti >= t1) & (ti < t1 + 4.0)
        mm = (d["t_mot"] >= t1) & (d["t_mot"] < t1 + 4.0)
        sat = np.any((d["motors"][:, mm] >= 0.99) | (d["motors"][:, mm] <= 0.01), axis=0)
        ws = (d["t_att_sp"] >= t1) & (d["t_att_sp"] < t1 + 4.0)
        eul_sp = np.degrees(d["euler_sp"][:, ws])
        # xy from the position setpoint
        spx = np.interp(tlp, tsp, sp["position[0]"])
        spy = np.interp(tlp, tsp, sp["position[1]"])
        ml = (tlp >= t1) & (tlp < t1 + 4.0)
        xy = np.hypot(lp["x"][ml] - spx[ml], lp["y"][ml] - spy[ml])
        mr = (d["t_rate"] >= t1) & (d["t_rate"] < t1 + 4.0)
        rows.append({
            "log": Path(path).stem, "event": ev["label"].replace("manip_high_", ""),
            "recovery_off": rec, "recovery_band_0.6": rec_b[0.6], "recovery_band_1.0": rec_b[1.0],
            "overshoot_late_deg": overshoot, "overshoot_t_s": t_os, "recovery_per_axis": rec_ax, "last_axis": last_ax,
            "err_max_after": {a: float(np.max(np.abs(err[i, w]))) for i, a in enumerate(AX)},
            "yaw_err_at_removal": float(np.interp(t1, t, err[2])),
            "yaw_rate_max_dps": float(np.degrees(np.max(np.abs(d["rate"][2, mr])))),
            "tau_n_cmd_yaw_max": float(np.max(np.abs(ind["tau_n_cmd[2]"][mi]))),
            "delta_limited": int(np.sum(ind["delta_limited"][mi] != 0)),
            "hold_limited": int(np.sum(ind["hold_limited"][mi] != 0)),
            "landed_hold": int(np.sum(ind["landed_hold"][mi] != 0)),
            "fault": int(np.sum(ind["fault"][mi] != 0)),
            "motor_sat_frac": float(np.mean(sat)) if sat.size else 0.0,
            "att_sp_range_deg": [float(np.ptp(eul_sp[i])) if eul_sp.shape[1] else 0.0 for i in range(3)],
            "xy_from_sp_max": float(np.max(xy)) if xy.size else None,
            "_trace": {"t": (t[w] - t1).tolist()[::4], "err": [err[i, w].tolist()[::4] for i in range(3)]},
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for g in a.globs for f in sorted(glob.glob(g)) for r in one(f)]
    f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    lines = ["# INDI recovery after the step torque removal (P7-1 2026-10-29 item 4)", "",
             f"Generated by `indi_sim/investigate_indi_recovery.py`; band {BAND_DEG} deg on all axes, window 4 s.", "",
             "| run | event | recovery_off [s] | band 0.6 / 1.0 deg [s] | late overshoot [deg] at [s] | per axis r / p / y [s] | last axis | max err after r / p / y [deg] | "
             "yaw err at removal [deg] | yaw rate max [deg/s] | delta_limited | hold_limited | landed_hold | "
             "motor sat | att sp range r / p [deg] | xy from sp max [m] |", "|" + "---|" * 16]
    for r in rows:
        if "step" not in r["event"]:
            continue
        pa = r["recovery_per_axis"]
        lines.append(f"| {r['log'][-15:]} | {r['event']} | {f(r['recovery_off'])} | "
                     f"{f(r['recovery_band_0.6'])} / {f(r['recovery_band_1.0'])} | "
                     f"{f(r['overshoot_late_deg'])} at {f(r['overshoot_t_s'])} | {f(pa['roll'])} / {f(pa['pitch'])} / {f(pa['yaw'])} | {r['last_axis']} | "
                     + " / ".join(f(r['err_max_after'][x]) for x in AX) + f" | {f(r['yaw_err_at_removal'])} | "
                     f"{f(r['yaw_rate_max_dps'])} | {r['delta_limited']} | {r['hold_limited']} | {r['landed_hold']} | "
                     f"{f(r['motor_sat_frac'])} | {f(r['att_sp_range_deg'][0])} / {f(r['att_sp_range_deg'][1])} | "
                     f"{f(r['xy_from_sp_max'])} |")
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    Path(a.out + ".json").write_text(json.dumps(rows, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (name, i) in zip(axs, (("roll_step", 0), ("pitch_step", 1))):
        for r in (r for r in rows if r["event"] == name):
            slow = (r["recovery_off"] or 0) > 1.0
            ax.plot(r["_trace"]["t"], r["_trace"]["err"][i], lw=1.6 if slow else 0.9,
                    color="#d62728" if slow else "#1f5fa8", alpha=1.0 if slow else 0.6,
                    label=f"{r['log'][-6:]} ({f(r['recovery_off'])} s)")
        for b in (BAND_DEG, -BAND_DEG):
            ax.axhline(b, color="gray", ls="--", lw=0.8)
        ax.set_title(f"INDI {name}: {AX[i]} error after the torque removal", fontsize=10)
        ax.set_xlabel("time after the removal [s]")
        ax.set_xlim(0, 4)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, title="run (recovery_off)", title_fontsize=7)
    axs[0].set_ylabel("attitude error [deg] (dashed: 0.5 deg band)")
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=120)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

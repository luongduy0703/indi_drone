#!/usr/bin/env python3
"""P7-1 decision 2026-10-29 item 1: landing gear touching the table while hovering (SIM ONLY test, longer gear
gear_ext 0.155, aerial_manip_sim mission gear_touch, ground monitor log only).

    python3 analyze_p71_touch.py logs/p71t_touch_*.ulg [--out results/p71t_touch.json] [--png results/p71t_touch.png]

Group = tag (arm pose, controller). t_c = first gz contact of the gear (or the arm) with anything (mission event
touch); hold window [t_c, t_c + hold] (mission event touch_hold_end); before = [t_c - 2 s, t_c].
  land detector    vehicle_land_detected ground_contact / maybe_landed / landed: first time set after t_c (s) and
                   the fraction of the hold window
  landed hold      indi_status.landed_hold: first time after t_c, fraction of the hold window (INDI only)
  accumulation     INDI: tau_n_cmd roll / pitch (allocator units, -1..1) at t_c and its largest change from t_c in the
                   window; PID: rate_ctrl_status roll / pitch integrator, the same. Tilt (vehicle_attitude) max and at
                   the end of the hold; motor spread (max - min actuator_motors) max; collective thrust
                   (vehicle_thrust_setpoint) at t_c and min in the window
  truth            groundtruth z change from t_c to the end of the hold (cm, + = down)
  ground monitor   offboard_bridge "ground monitor (log only, SIM)" trip time after t_c (launch log)
  recovered        back up at the work height afterwards (mission event touch_up) and landed on the stand
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyulog import ULog

from analyze_p71_ev import topic
from analyze_phase6b import mission


def first_after(t, flag, t0, t1):
    k = np.flatnonzero((t >= t0) & (t <= t1) & flag)
    return round(float(t[k[0]] - t0), 2) if len(k) else None


def frac(t, flag, t0, t1):
    w = (t >= t0) & (t <= t1)
    return round(float(np.mean(flag[w])), 2) if w.any() else None


def tilt_deg(q):
    x, y = q[:, 1], q[:, 2]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def run(ulg):
    js = mission(ulg)
    ev = {e["event"]: e for e in js["events"]}
    out = {"name": Path(ulg).stem, "landed_on_stand": js.get("landed_on_stand"), "touch": js.get("touch")}
    if "touch" not in ev or ev["touch"].get("t") is None:
        return out
    tc = ev["touch"]["t"]
    t1 = ev["touch_hold_end"]["t"] if "touch_hold_end" in ev else tc + 3.0
    out["hold_s"] = round(t1 - tc, 2)
    out["gear_names"] = ev.get("touch_hold_end", {}).get("gear_names")
    out["arm_names"] = ev.get("touch_hold_end", {}).get("arm_names")
    out["touch_up"] = "touch_up" in ev
    u = ULog(str(ulg), ["vehicle_land_detected", "indi_status", "rate_ctrl_status", "vehicle_attitude",
                        "actuator_motors", "vehicle_thrust_setpoint", "vehicle_local_position_groundtruth"])
    ld = topic(u, "vehicle_land_detected")
    tl = ld["timestamp"] * 1e-6
    for k in ("ground_contact", "maybe_landed", "landed"):
        out[f"{k}_after_s"] = first_after(tl, ld[k].astype(bool), tc, t1)
        out[f"{k}_frac"] = frac(tl, ld[k].astype(bool), tc, t1)
    ind = topic(u, "indi_status")
    ti = ind["timestamp"] * 1e-6
    w = (ti >= tc) & (ti <= t1)
    indi = bool(np.median(ind["mode"][w]) == 1) if w.any() else None
    out["indi"] = indi
    if indi:
        out["landed_hold_after_s"] = first_after(ti, ind["landed_hold"].astype(bool), tc, t1)
        out["landed_hold_frac"] = frac(ti, ind["landed_hold"].astype(bool), tc, t1)
        acc = np.c_[ind["tau_n_cmd[0]"], ind["tau_n_cmd[1]"]]
        ta = ti
    else:
        rc = topic(u, "rate_ctrl_status")
        ta = rc["timestamp"] * 1e-6
        acc = np.c_[rc["rollspeed_integ"], rc["pitchspeed_integ"]]
    a0 = np.array([np.interp(tc, ta, acc[:, k]) for k in range(2)])
    wa = (ta >= tc) & (ta <= t1)
    d = acc[wa] - a0
    out["acc_at_touch"] = a0.round(3).tolist()
    out["acc_change_max"] = [round(float(d[np.argmax(np.abs(d[:, k])), k]), 3) for k in range(2)]
    out["acc_change_end"] = (acc[wa][-1] - a0).round(3).tolist()
    out["acc_abs_change_max"] = round(float(np.max(np.abs(d))), 3)
    at = topic(u, "vehicle_attitude")
    tt = at["timestamp"] * 1e-6
    q = np.c_[at["q[0]"], at["q[1]"], at["q[2]"], at["q[3]"]]
    tilt = tilt_deg(q)
    wt = (tt >= tc) & (tt <= t1)
    bt = (tt >= tc - 2) & (tt < tc)
    out["tilt_before_max_deg"] = round(float(tilt[bt].max()), 2)
    out["tilt_max_deg"] = round(float(tilt[wt].max()), 2)
    out["tilt_end_deg"] = round(float(tilt[wt][-1]), 2)
    am = topic(u, "actuator_motors")
    tm = am["timestamp"] * 1e-6
    mot = np.c_[[am[f"control[{k}]"] for k in range(4)]].T
    wm = (tm >= tc) & (tm <= t1)
    bm = (tm >= tc - 2) & (tm < tc)
    spread = mot.max(axis=1) - mot.min(axis=1)
    out["motor_spread_before_max"] = round(float(spread[bm].max()), 3)
    out["motor_spread_max"] = round(float(spread[wm].max()), 3)
    out["motor_sat_frac"] = round(float(np.mean(np.any((mot[wm] >= 0.999) | (mot[wm] <= 0.001), axis=1))), 3)
    th = topic(u, "vehicle_thrust_setpoint")
    tth = th["timestamp"] * 1e-6
    thz = -th["xyz[2]"]
    out["thrust_at_touch"] = round(float(np.interp(tc, tth, thz)), 3)
    wth = (tth >= tc) & (tth <= t1)
    out["thrust_min"] = round(float(thz[wth].min()), 3)
    gt = topic(u, "vehicle_local_position_groundtruth")
    tg = gt["timestamp"] * 1e-6
    out["truth_down_cm"] = round(100 * float(np.interp(t1, tg, gt["z"]) - np.interp(tc, tg, gt["z"])), 1)
    log = Path(str(ulg).replace(".ulg", ".launch.log"))
    txt = log.read_text(errors="replace") if log.exists() else ""
    m = re.search(r"ground monitor \(log only, SIM\): (.*?) at sim ([\d.]+) s", txt)
    out["monitor"] = None if not m else {"after_s": round(float(m.group(2)) - tc, 2), "why": m.group(1)}
    return out


def ms(vals, f="{:.2f}"):
    v = [x for x in vals if x is not None]
    if not v:
        return "–"
    s = f.format(np.mean(v)) + (f" ± {f.format(np.std(v))}" if len(v) > 1 else "")
    return s + (f" ({len(v)}/{len(vals)})" if len(v) < len(vals) else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--out", default="results/p71t_touch.json")
    ap.add_argument("--png")
    a = ap.parse_args()
    res = [run(x) for x in a.ulogs]
    groups = defaultdict(list)
    for r in res:
        r["group"] = re.sub(r"_\d{8}_\d{6}$", "", r["name"])
        groups[r["group"]].append(r)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    gs = sorted(groups)
    rows = [("contact: gear / arm", lambda r: None), ("hold [s]", "hold_s"),
            ("ground_contact (land detector) after [s]", "ground_contact_after_s"),
            ("ground_contact fraction of the hold", "ground_contact_frac"),
            ("maybe_landed after [s]", "maybe_landed_after_s"), ("maybe_landed fraction", "maybe_landed_frac"),
            ("landed after [s]", "landed_after_s"), ("landed fraction", "landed_frac"),
            ("INDI landed_hold after [s]", "landed_hold_after_s"), ("INDI landed_hold fraction", "landed_hold_frac"),
            ("accumulator change max |roll, pitch| (INDI tau_n_cmd / PID integrator)", "acc_abs_change_max"),
            ("tilt before, max [°]", "tilt_before_max_deg"), ("tilt in the hold, max [°]", "tilt_max_deg"),
            ("tilt at the end of the hold [°]", "tilt_end_deg"),
            ("motor spread before, max", "motor_spread_before_max"), ("motor spread in the hold, max", "motor_spread_max"),
            ("motor saturation fraction", "motor_sat_frac"), ("thrust at the contact", "thrust_at_touch"),
            ("thrust min in the hold", "thrust_min"), ("truth z down in the hold [cm]", "truth_down_cm")]
    print("| | " + " | ".join(f"{g} (n={len(groups[g])})" for g in gs) + " |\n|---|" + "---|" * len(gs))
    for lab, k in rows:
        if callable(k):
            print(f"| {lab} | " + " | ".join(
                f"{sum(bool((r.get('touch') or {}).get('gear')) for r in groups[g])} / "
                f"{sum(bool((r.get('touch') or {}).get('arm')) for r in groups[g])}" for g in gs) + " |")
            continue
        print(f"| {lab} | " + " | ".join(ms([r.get(k) for r in groups[g]]) for g in gs) + " |")
    print("| ground monitor trip after [s] | " + " | ".join(
        ms([(r.get("monitor") or {}).get("after_s") for r in groups[g]]) for g in gs) + " |")
    print("| back up / landed on the stand | " + " | ".join(
        f"{sum(bool(r.get('touch_up')) for r in groups[g])} / {sum(bool(r['landed_on_stand']) for r in groups[g])}"
        for g in gs) + " |")
    print()
    for r in res:
        print(f"  {r['name']}: first {(r.get('touch') or {}).get('first')}, gear {r.get('gear_names')}, "
              f"arm {r.get('arm_names')}, monitor {r.get('monitor')}, acc at touch {r.get('acc_at_touch')}, "
              f"change max {r.get('acc_change_max')}, end {r.get('acc_change_end')}")
    if a.png and gs:
        plot(a.ulogs, res, a.png)


def plot(ulogs, res, png):
    """per run: tilt and the roll / pitch accumulator around the contact"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    hold = max(r.get("hold_s", 3.0) for r in res)
    colors = {"home": "#1f5fa8", "extended": "#d9822b"}
    for ulg, r in zip(ulogs, res):
        if "hold_s" not in r:
            continue
        js = mission(ulg)
        tc = next(e["t"] for e in js["events"] if e["event"] == "touch")
        u = ULog(str(ulg), ["vehicle_attitude", "indi_status", "rate_ctrl_status"])
        at = topic(u, "vehicle_attitude")
        tt = at["timestamp"] * 1e-6 - tc
        tilt = tilt_deg(np.c_[at["q[0]"], at["q[1]"], at["q[2]"], at["q[3]"]])
        arm = "extended" if "extended" in r["name"] else "home"
        col = 0 if r.get("indi") else 1
        w = (tt > -3) & (tt < r["hold_s"] + 3)
        axes[0, col].plot(tt[w], tilt[w], color=colors[arm], lw=1, label=arm)
        if r.get("indi"):
            d = topic(u, "indi_status")
            ta, acc = d["timestamp"] * 1e-6 - tc, np.c_[d["tau_n_cmd[0]"], d["tau_n_cmd[1]"]]
        else:
            d = topic(u, "rate_ctrl_status")
            ta, acc = d["timestamp"] * 1e-6 - tc, np.c_[d["rollspeed_integ"], d["pitchspeed_integ"]]
        wa = (ta > -3) & (ta < r["hold_s"] + 3)
        axes[1, col].plot(ta[wa], acc[wa, 0], color=colors[arm], lw=1)
        axes[1, col].plot(ta[wa], acc[wa, 1], color=colors[arm], lw=1, ls="--")
    for col, name in enumerate(("INDI", "PID")):
        axes[0, col].set_title(f"{name}: tilt [deg]")
        axes[1, col].set_title(f"{name}: " + ("tau_n_cmd roll (—) / pitch (--)" if col == 0 else
                                               "rate integrator roll (—) / pitch (--)"))
        axes[1, col].set_xlabel(f"s from the first gear contact (shaded: held at / below the contact, {hold:.1f} s)")
        for ax in axes[:, col]:
            ax.axvspan(0, hold, color="#888", alpha=0.12)
            ax.grid(alpha=0.3)
        h, lab = axes[0, col].get_legend_handles_labels()
        axes[0, col].legend(dict(zip(lab, h)).values(), dict(zip(lab, h)).keys(), fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=120)


if __name__ == "__main__":
    main()

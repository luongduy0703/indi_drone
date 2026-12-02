#!/usr/bin/env python3
"""Thrust-to-weight of the real drone from its flight logs (ULog): hover thrust estimate and battery voltage.

    python3 ulog_tw_estimate.py LOG.ulg [LOG.ulg ...] [--log-mass 2.05] [--mass 2.5] [--since 2026-11-26]
                                [--volts 12.6 11.4 10.8] [--out results/ulog_tw_estimate.json]

Per log (in air, hover_thrust_estimate valid, the first 5 s of the estimate dropped):
  h      hover_thrust_estimate.hover_thrust (normalised collective thrust PX4 uses, 0..1)
  V, I   battery_status voltage_v / current_a at the same time (LOADED voltage, the pack under the hover current)
  PWM    actuator_outputs at hover (us), PWM_MAIN_MIN / MAX of the log
  motors actuator_motors median per motor at hover (PX4 quad X order 0 FR, 1 RL, 2 FL, 3 RR) and the trim:
           trim = most loaded / mean - 1, with the right-left, front-back and cw-ccw components (command units)
  R      pack + wiring resistance from the voltage drop at the spool-up (V = E - R I over the first 15 s of the flight)
  T/W    = 1 / h at the log mass (the user's formula). With THR_MDL_FAC 0 the collective is linear in PWM, the ESC +
           propeller thrust is convex in PWM: the true T/W is >= 1 / h (the formula is the conservative end).

Fit over the logs (--since: same configuration): T/W_log(V) = a V^k (log-log least squares), then at the voltages
--volts and scaled to --mass: T/W(mass) = T/W_log * log_mass / mass (thrust needed scales with the weight; with the
linear-in-PWM formula this is again the conservative end).

The log mass is NOT in the log: --log-mass is an assumption the user has to confirm.
"""

import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np
from pyulog import ULog

TOPICS = ["vehicle_land_detected", "hover_thrust_estimate", "battery_status", "actuator_outputs", "actuator_motors"]


def log_date(path):
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})-(\d{1,2})-(\d{1,2})-(\d{1,2})", Path(path).name)
    return datetime.datetime(*map(int, m.groups())) if m else None


def at(t_src, t_query):
    return np.clip(np.searchsorted(t_src, t_query, side="right") - 1, 0, len(t_src) - 1)


def analyse(path):
    u = ULog(str(path), TOPICS)
    d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    # PWM: the actuator_outputs instance that carries the motors (values in the PWM range; instance 0 can be unused)
    pwm = [x.data for x in u.data_list if x.name == "actuator_outputs" and 900 < np.median(x.data["output[0]"]) < 2100]
    p = u.initial_parameters
    out = {"log": Path(path).name, "hw": u.msg_info_dict.get("ver_hw"), "date": str(log_date(path)),
           "pwm_min": p.get("PWM_MAIN_MIN1"), "pwm_max": p.get("PWM_MAIN_MAX1"), "thr_mdl_fac": p.get("THR_MDL_FAC"),
           "bat_v_empty": p.get("BAT1_V_EMPTY"), "bat_r_internal": p.get("BAT1_R_INTERNAL")}
    if any(k not in d for k in TOPICS[:3]):
        out["status"] = "missing topics"
        return out
    ld, ht, bs = d["vehicle_land_detected"], d["hover_thrust_estimate"], d["battery_status"]
    t = ht["timestamp"]
    air = ld["landed"][at(ld["timestamp"], t)] == 0
    ok = ht["valid"].astype(bool) & air
    if ok.sum() < 20:
        out["status"] = "no hover"
        return out
    tv = t[ok]
    keep = tv > tv[0] + 5e6
    if keep.sum() < 10:
        out["status"] = "hover too short"
        return out
    tv, h = tv[keep], ht["hover_thrust"][ok][keep]
    bi = at(bs["timestamp"], tv)
    V, I = bs["voltage_v"][bi], bs["current_a"][bi]
    out.update(status="ok", hover_s=float((tv[-1] - tv[0]) / 1e6), h=float(np.median(h)),
               h_p10=float(np.percentile(h, 10)), h_p90=float(np.percentile(h, 90)), v=float(np.median(V)),
               v_min=float(V.min()), v_max=float(V.max()), i=float(np.median(I)), tw=float(1 / np.median(h)))
    if pwm:
        ao = pwm[0]
        ai = at(ao["timestamp"], tv)
        out["pwm_hover"] = float(np.median([np.median(ao[f"output[{k}]"][ai]) for k in range(4)]))
    if "actuator_motors" in d:
        am = d["actuator_motors"]
        mi = at(am["timestamp"], tv)
        m = np.array([np.median(am[f"control[{k}]"][mi]) for k in range(4)])
        out.update(motors=[float(x) for x in m], trim=float(m.max() / m.mean() - 1),
                   trim_rl=float((m[0] + m[3] - m[1] - m[2]) / 2), trim_fb=float((m[0] + m[2] - m[1] - m[3]) / 2),
                   trim_yaw=float((m[2] + m[3] - m[0] - m[1]) / 2))
    # resistance from the spool-up: V against I in the first 15 s after the first in-air sample
    t_air = ld["timestamp"][np.argmax(ld["landed"] == 0)] if np.any(ld["landed"] == 0) else None
    if t_air is not None:
        w = (bs["timestamp"] > t_air - 10e6) & (bs["timestamp"] < t_air + 15e6)
        if w.sum() > 20 and np.ptp(bs["current_a"][w]) > 5:
            slope = np.polyfit(bs["current_a"][w], bs["voltage_v"][w], 1)[0]
            out["r_ohm"] = float(-slope)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--log-mass", type=float, default=2.05, help="take-off mass of the logged flights [kg] (ASSUMED)")
    ap.add_argument("--mass", type=float, default=2.5, help="mass to scale to [kg]")
    ap.add_argument("--since", help="fit only logs from this date on (YYYY-MM-DD), e.g. the current PWM range")
    ap.add_argument("--volts", type=float, nargs="+", default=[12.6, 11.4, 10.8])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "ulog_tw_estimate.json"))
    args = ap.parse_args()

    rows = []
    for f in sorted(args.logs, key=lambda s: (log_date(s) or datetime.datetime.min)):
        try:
            rows.append(analyse(f))
        except Exception as e:  # a corrupt log must not stop the survey
            rows.append({"log": Path(f).name, "status": f"error {e}"})
    # 3S only (the early logs are the 6S drone), at least 15 s of hover
    good = [r for r in rows if r.get("status") == "ok" and r["hover_s"] >= 15 and r["v_max"] < 3 * 4.35]
    if args.since:
        good = [r for r in good if r["date"] >= args.since]

    print("| log | hover s | h (p10..p90) | V loaded (min..max) | I [A] | PWM range | PWM hover | R [ohm] | T/W = 1/h "
          "| motors 0..3 | trim | R-L / F-B / cw-ccw |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r.get("status") != "ok":
            continue
        if r["v_max"] > 3 * 4.35:
            continue  # not the 3S F450
        mark = "" if r in good else " (not fitted)"
        print(f"| {r['log'][:8]}{mark} | {r['hover_s']:.0f} | {r['h']:.3f} ({r['h_p10']:.3f}..{r['h_p90']:.3f}) | "
              f"{r['v']:.2f} ({r['v_min']:.2f}..{r['v_max']:.2f}) | {r['i']:.1f} | {r['pwm_min']}-{r['pwm_max']} | "
              f"{r.get('pwm_hover', float('nan')):.0f} | {r.get('r_ohm', float('nan')):.3f} | {r['tw']:.2f} | "
              f"{' '.join(f'{x:.2f}' for x in r.get('motors', []))} | {r.get('trim', float('nan')):.2f} | "
              f"{r.get('trim_rl', float('nan')):+.2f} / {r.get('trim_fb', float('nan')):+.2f} / "
              f"{r.get('trim_yaw', float('nan')):+.2f} |")
    skipped = [r["log"] for r in rows if r.get("status") != "ok"]
    print(f"\n{len(skipped)} logs without a usable hover (bench, ground tests, no hover estimate)")

    res = {"log_mass_assumed": args.log_mass, "mass": args.mass, "since": args.since, "logs": rows}
    if len(good) >= 3:
        lv, ltw = np.log([r["v"] for r in good]), np.log([r["tw"] for r in good])
        k, la = np.polyfit(lv, ltw, 1)
        resid = ltw - (la + k * lv)
        s = float(np.std(resid, ddof=2))
        r_ohm = [r["r_ohm"] for r in good if "r_ohm" in r]
        trims = [r["trim"] for r in good if "trim" in r]
        fit = {"n": len(good), "k": float(k), "a": float(np.exp(la)), "rel_scatter": s,
               "r_ohm_median": float(np.median(r_ohm)) if r_ohm else None,
               "hover_trim_median": float(np.median(trims)) if trims else None,
               "hover_trim_max": float(np.max(trims)) if trims else None,
               "i_hover_median": float(np.median([r["i"] for r in good])), "at": {}}
        print(f"\nfit over {len(good)} logs: T/W_log = {np.exp(la):.3f} V^{k:.2f} (scatter {100 * s:.1f} %), "
              f"R {fit['r_ohm_median']:.3f} ohm, hover trim median {fit['hover_trim_median']:.2f} "
              f"(max {fit['hover_trim_max']:.2f})")
        print(f"| V loaded | T/W at {args.log_mass} kg (log) | T/W at {args.mass} kg | T/W at {args.mass} kg, V^2 |")
        print("|---|---|---|---|")
        v_ref = float(np.exp(np.mean(lv)))
        tw_ref = float(np.exp(la) * v_ref ** k)
        for v in args.volts:
            tw = float(np.exp(la) * v ** k)
            tw2 = tw_ref * (v / v_ref) ** 2 * args.log_mass / args.mass
            fit["at"][str(v)] = {"tw_log_mass": tw, "tw_mass": tw * args.log_mass / args.mass, "tw_mass_v2": tw2}
            print(f"| {v:.1f} | {tw:.2f} | {tw * args.log_mass / args.mass:.2f} | {tw2:.2f} |")
        res["fit"] = fit
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(args.out)


if __name__ == "__main__":
    main()

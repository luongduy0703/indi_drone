#!/usr/bin/env python3
"""Phase 5 disturbance metrics per event, mean +- std over runs, PID vs INDI.

    python3 analyze_disturbance.py logs/p5_*.ulg            -> results/phase5_summary.md + .json

Per disturbance event (logs/<ulog>.events.json from phase5.py, times = ULog time):
- att_err_max: max |attitude error| (setpoint vs actual) per axis from the start to the end of the window
- recovery: time until the attitude error stays within +-0.5 deg on all axes
    pulses and wind changes: from the start; step / ramp: during the disturbance ("on", rejection) and after
    its removal ("off"); sines: after the end only
- pos_dev_max: max horizontal / vertical deviation (ground truth) from the mean over 1 s before the event
- att_err_rms: rms attitude error per axis over the disturbance (pulses: start + 2 s)
- delta_limited: INDI increment limit samples in the window (only when INDI flies)
- motor_sat: fraction of motor samples at 0 or 1 in the window
- yaw_sp_change: peak to peak yaw setpoint in the window (> 1 deg: the setpoint followed the heading)
Window: event start to min(next event start, end + 4 s). Wind events: from the wind change to the next change
(last event: 4 s, before the landing).
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_flight as af

RESULTS_DIR = Path(__file__).resolve().parent / "results"
BAND_DEG = 0.5
POST_S = 4.0


def settle_time(t, err_deg, t_from, t_to):
    """time after t_from until |err| < band on all axes for the rest of [t_from, t_to], None if never"""
    m = (t >= t_from) & (t < t_to)
    if m.sum() < 5:
        return None
    out = np.flatnonzero(np.max(np.abs(err_deg[:, m]), axis=0) > BAND_DEG)
    if len(out) == 0:
        return 0.0
    if out[-1] + 1 >= m.sum():
        return None
    return float(t[m][out[-1] + 1] - t_from)


def events_of(ulog_path):
    path = Path(ulog_path).with_suffix(".events.json")
    events = json.loads(path.read_text()) if path.exists() else []
    starts = [e for e in events if e["kind"] in ("start", "wind")]
    ends = {e["id"]: e["t_us"] for e in events if e["kind"] == "end"}
    out = []
    for e in sorted(starts, key=lambda x: x["t_us"]):
        t0 = e["t_us"] * 1e-6
        t1 = ends.get(e["id"], e["t_us"]) * 1e-6 if e["kind"] == "start" else None
        out.append({**e, "t0": t0, "t1": t1})
    return out


def event_metrics(d, ev, t_next, mode_indi):
    t0 = ev["t0"] - d["t0_offset"]
    t1 = (ev["t1"] - d["t0_offset"]) if ev["t1"] is not None else None
    if ev["kind"] == "wind":
        w_end = t_next
        active_end = t_next
    else:
        w_end = min(t_next, t1 + POST_S)
        active_end = t1
    err = np.degrees(d["att_err"])
    t = d["t_att"]
    win = (t >= t0) & (t < w_end)
    m = {"label": ev["label"], "type": ev.get("type", "wind")}
    m["att_err_max_deg"] = [float(np.max(np.abs(err[i, win]))) for i in range(3)]
    if ev["kind"] == "wind" or ev.get("type") == "sine":
        rms_win = (t >= t0) & (t < active_end)
    elif ev.get("duration", 0) <= 0.5 and ev.get("type") == "pulse":
        rms_win = (t >= t0) & (t < t0 + 2.0)
    else:
        rms_win = (t >= t0) & (t < active_end)
    m["att_err_rms_deg"] = [float(np.sqrt(np.mean(err[i, rms_win] ** 2))) for i in range(3)]

    pulse = ev.get("type") == "pulse" and ev.get("duration", 0) <= 0.5
    if pulse:
        m["recovery_s"] = settle_time(t, err, t0, w_end)
    elif ev["kind"] == "start" and ev.get("type") in ("pulse", "ramp"):
        m["recovery_during_s"] = settle_time(t, err, t0, active_end)
        m["recovery_after_s"] = settle_time(t, err, active_end, w_end)
    elif ev["kind"] == "start" and ev.get("type") == "sine":
        m["recovery_after_s"] = settle_time(t, err, active_end, w_end)
    elif ev["kind"] == "wind":
        m["recovery_s"] = settle_time(t, err, t0, w_end)

    # position deviation (ground truth NED) from the mean over 1 s before
    tg = d["t_gt"]
    before = (tg >= t0 - 1.0) & (tg < t0)
    gwin = (tg >= t0) & (tg < w_end)
    if before.sum() > 3 and gwin.sum() > 3:
        ref = d["pos_gt"][:, before].mean(axis=1)
        dev = d["pos_gt"][:, gwin] - ref[:, None]
        m["pos_dev_max_m"] = [float(np.max(np.hypot(dev[0], dev[1]))), float(np.max(np.abs(dev[2])))]

    # yaw setpoint change in the window: > 1 deg means the setpoint followed the heading (no yaw hold)
    ms_ = (d["t_att_sp"] >= t0) & (d["t_att_sp"] < w_end)
    ysp = np.degrees(np.unwrap(d["euler_sp"][2, ms_]))
    m["yaw_sp_change_deg"] = float(np.ptp(ysp)) if len(ysp) else None

    mm = (d["t_mot"] >= t0) & (d["t_mot"] < w_end)
    mot = d["motors"][:, mm]
    m["motor_sat_frac"] = float(np.mean(np.any((mot >= 0.999) | (mot <= 0.001), axis=0))) if mot.size else None
    if d["has_indi"]:
        mi = (d["t_indi"] >= t0) & (d["t_indi"] < w_end)
        m["delta_limited"] = int(np.sum(d["delta_limited"][mi] != 0)) if mode_indi else None
        m["fault"] = bool(np.any(d["fault"][mi]))
    return m


def payload_window(d):
    """payload hover: the last 20 s of the hover window (phase5.py: 8 s settling after the takeoff, 20 s hover)"""
    w = af.hover_window(d)
    return (max(w[0], w[1] - 20.0), w[1]) if w else None


def analyze(path):
    d = af.load(path)
    d["att_err"] = af.attitude_error(d)
    # event times are absolute sim time = ULog time [us], af.load returns seconds since the log start
    d["t0_offset"] = d["t0_us"] * 1e-6
    meta_path = Path(path).with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    mode_indi = meta.get("mode") == 1
    evs = events_of(path)
    out = {"log": Path(path).stem, "meta": meta, "events": []}
    for k, ev in enumerate(evs):
        if k + 1 < len(evs):
            t_next = evs[k + 1]["t0"] - d["t0_offset"]
        else:  # last event: POST_S after its end (before the landing)
            t_next = (ev["t1"] if ev["t1"] is not None else ev["t0"]) - d["t0_offset"] + POST_S
        out["events"].append(event_metrics(d, ev, t_next, mode_indi))
    # whole flight
    out["fault"] = bool(np.any(d["fault"])) if d["has_indi"] else None
    flight = af.compute_metrics(d)
    out["flight"] = {k: flight.get(k) for k in ("takeoff_att_err_max_deg", "hold_release_after_liftoff_s",
                                                "takeoff_release_reason", "torque_sp_max_before_liftoff",
                                                "hover_window_s")}
    if meta.get("program") == "payload" and flight.get("hover_window_s"):
        w = payload_window(d)
        out["flight"]["payload_window_s"] = [round(w[0], 2), round(w[1], 2)]
        win = af.window_mask(d["t_att"], (w[0], w[1]))
        err = np.degrees(d["att_err"])
        out["flight"]["hover_att_err_rms_deg"] = [float(np.sqrt(np.mean(err[i, win] ** 2))) for i in range(3)]
        out["flight"]["hover_motor_diff_rms"] = max(flight["hover_motor_diff_rms"])
        out["flight"]["hover_motor_mean"] = flight["hover_motor_mean"]
        mt = af.window_mask(d["t_mot"], (w[0], w[1]))
        mot = d["motors"][:, mt]
        out["flight"]["motor_sat_frac"] = float(np.mean(np.any((mot >= 0.999) | (mot <= 0.001), axis=0)))
        if d["has_indi"]:
            mi = af.window_mask(d["t_indi"], (w[0], w[1]))
            out["flight"]["delta_limited"] = int(np.sum(d["delta_limited"][mi] != 0)) if mode_indi else None
        tg = d["t_gt"]
        gw = (tg >= w[0]) & (tg < w[1])
        pos = d["pos_gt"][:, gw]
        out["flight"]["pos_dev_max_m"] = [float(np.max(np.hypot(pos[0] - pos[0].mean(), pos[1] - pos[1].mean()))),
                                          float(np.max(np.abs(pos[2] - pos[2].mean())))]
    return out


def fmt(values, digits=2):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return "–"
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"


PREFIX = "p5"  # campaign: p5 (first campaign), p5b (MC_INDI_DTN_MAX 1.0, fixed yaw setpoint)


def group_name(log):
    """<prefix>_<program>[_<variant>]_r<i>_<pid|indi>_<date>_<time> -> (program[_variant], controller)"""
    m = re.match(PREFIX + r"_(.+)_r\d+_(pid|indi)_\d{8}_\d{6}$", log)
    return (m.group(1), m.group(2)) if m else (log, "?")


def summarize(results):
    groups = defaultdict(lambda: defaultdict(list))
    for r in results:
        program, ctrl = group_name(r["log"])
        groups[program][ctrl].append(r)
    lines = []
    for program in sorted(groups):
        if not any(r["events"] or "hover_att_err_rms_deg" in r["flight"]
                   for rs in groups[program].values() for r in rs):
            continue  # no disturbance (e.g. the hover reference flights of run_phase5.sh f)
        lines.append(f"\n## {program}\n")
        lines.append("| event | ctrl | n | att err max r/p/y [°] | recovery [s] | pos dev max xy / z [m] | "
                     "att err RMS r/p/y [°] | delta_limited | motor sat [%] | fault |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        labels = []
        for ctrl in ("pid", "indi"):
            for r in groups[program].get(ctrl, []):
                for e in r["events"]:
                    if e["label"] not in labels:
                        labels.append(e["label"])
        for label in labels:
            for ctrl in ("pid", "indi"):
                evs = [e for r in groups[program].get(ctrl, []) for e in r["events"] if e["label"] == label]
                if not evs:
                    continue
                att = " / ".join(fmt([e["att_err_max_deg"][i] for e in evs]) for i in range(3))
                if "recovery_s" in evs[0]:
                    rec = fmt([e.get("recovery_s") for e in evs])
                    never = sum(e.get("recovery_s") is None for e in evs)
                elif "recovery_during_s" in evs[0]:
                    rec = (f"on {fmt([e.get('recovery_during_s') for e in evs])}, "
                           f"off {fmt([e.get('recovery_after_s') for e in evs])}")
                    never = sum(e.get("recovery_during_s") is None for e in evs)
                else:  # sine: only after the end
                    rec = f"off {fmt([e.get('recovery_after_s') for e in evs])}"
                    never = sum(e.get("recovery_after_s") is None for e in evs)
                if never:
                    rec += f" ({never}/{len(evs)} not within ±{BAND_DEG}°)"
                pos = " / ".join(fmt([e.get("pos_dev_max_m", [None, None])[i] for e in evs]) for i in range(2))
                rms = " / ".join(fmt([e["att_err_rms_deg"][i] for e in evs]) for i in range(3))
                dl = fmt([e.get("delta_limited") for e in evs], 1) if ctrl == "indi" else "–"
                sat = fmt([100 * e["motor_sat_frac"] for e in evs if e.get("motor_sat_frac") is not None], 1)
                fault = sum(bool(e.get("fault")) for e in evs)
                moved = sum((e.get("yaw_sp_change_deg") or 0.0) > 1.0 for e in evs)
                if moved:
                    label_txt = f"{label} (yaw sp moved in {moved})"
                else:
                    label_txt = label
                lines.append(f"| {label_txt} | {ctrl.upper()} | {len(evs)} | {att} | {rec} | {pos} | {rms} | {dl} | "
                             f"{sat} | {fault}/{len(evs)} |")
        # whole flight (payload hover, takeoff)
        flights = [(ctrl, r) for ctrl in ("pid", "indi") for r in groups[program].get(ctrl, [])]
        if any("hover_att_err_rms_deg" in r["flight"] for _, r in flights):
            lines.append("\n| ctrl | n | hover att err RMS r/p/y [°] | pos dev max xy / z [m] | motor diff RMS | "
                         "motor mean 0..3 | motor sat [%] | delta_limited | takeoff att err max r/p [°] |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for ctrl in ("pid", "indi"):
                rs = [r["flight"] for r in groups[program].get(ctrl, []) if "hover_att_err_rms_deg" in r["flight"]]
                if not rs:
                    continue
                rms = " / ".join(fmt([f["hover_att_err_rms_deg"][i] for f in rs]) for i in range(3))
                pos = " / ".join(fmt([f["pos_dev_max_m"][i] for f in rs]) for i in range(2))
                mean = " / ".join(fmt([f["hover_motor_mean"][i] for f in rs], 3) for i in range(4))
                to = " / ".join(fmt([f["takeoff_att_err_max_deg"][i] for f in rs if f.get("takeoff_att_err_max_deg")])
                                for i in range(2))
                dl = fmt([f.get("delta_limited") for f in rs], 1) if ctrl == "indi" else "–"
                lines.append(f"| {ctrl.upper()} | {len(rs)} | {rms} | {pos} | {fmt([f['hover_motor_diff_rms'] for f in rs], 4)} | "
                             f"{mean} | {fmt([100 * f['motor_sat_frac'] for f in rs], 1)} | {dl} | {to} |")
    return "\n".join(lines) + "\n"


def main():
    global PREFIX
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--out", default="phase5_summary")
    parser.add_argument("--prefix", default=PREFIX, help="log tag prefix (campaign)")
    args = parser.parse_args()
    PREFIX = args.prefix
    results = []
    for path in args.logs:
        r = analyze(path)
        results.append(r)
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / f"{r['log']}_disturbance.json").write_text(json.dumps(r, indent=1))
    text = summarize(results)
    (RESULTS_DIR / f"{args.out}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline replay of the PX4 INDI oscillation detector (mc_rate_control updateIndiOscillationDetector, MC_INDI_OSC_*)
on ULogs, to choose the default threshold:
  - no false alarm on the real PID flights (~/Downloads/Flight_logs, the detector would run while INDI flies: the PID logs
    give the rate error level of normal flight on this airframe, gusts, takeoff, landing, offboard steps included)
  - trips on the SITL divergences (calib_indi_j2.0_*: fixed INDI with J x2, arm out diagonally) before the vehicle
    tilts, and not on the stable SITL calibration sweeps

    python3 osc_detector_check.py [--real DIR] [--sitl logs/calib_*.ulg] [--out results/osc_detector_check.json]

Detector (same discretisation as PX4, run at the logged gyro rate, setpoint held between samples):
  e = rate_sp - rate (roll, pitch), e_hp first order high-pass at fc and second order Butterworth low-pass at lp
  (MC_INDI_OSC_LP: the real gyro carries 55-60 % of the rate error energy above 40 Hz, motor vibration ~95 Hz, while
  the INDI divergences of SITL oscillate at 12.7 Hz), m = exponential mean of |e_hp|^2 with time
  constant win, rms = sqrt(m); trip when rms > thr continuously for t_min. Only while airborne
  (vehicle_land_detected landed and maybe_landed false, 1 s after takeoff), like the landed / takeoff hold gate of PX4.

A trip on a real log is a FALSE ALARM if it happens in normal flight: more than 1 s before the first time the tilt
exceeds 30 deg (crash / flip / tip-over onset; logs without such an event: any trip). A trip within 1 s before or
after that onset belongs to the event (the PID logs contain crashes, flips on takeoff and landing tip-overs).
"""

import argparse
import glob
import itertools
import json
import os
from pathlib import Path

import numpy as np
from pyulog import ULog
from scipy import signal

HERE = Path(__file__).resolve().parent
TOPICS = ["vehicle_angular_velocity", "vehicle_rates_setpoint", "vehicle_land_detected", "vehicle_attitude",
          "vehicle_local_position", "vehicle_status"]


GROUND_CONTACT = True   # gate also on vehicle_land_detected.ground_contact (touchdown, before maybe_landed)
TAKEOFF_GRACE = 1.0     # [s] after the land detector cleared
H_MIN = 0.0             # [m] above the arming altitude (MC_INDI_OSC_HMIN, local position z)


def load(path):
    u = ULog(str(path), TOPICS)
    d = {x.name: x.data for x in u.data_list}
    if "vehicle_angular_velocity" not in d or "vehicle_rates_setpoint" not in d:
        return None
    av, sp = d["vehicle_angular_velocity"], d["vehicle_rates_setpoint"]
    t = av["timestamp_sample"] * 1e-6 if "timestamp_sample" in av else av["timestamp"] * 1e-6
    w = np.vstack([av["xyz[0]"], av["xyz[1]"]]).T
    ts = sp["timestamp"] * 1e-6
    k = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 1)
    wsp = np.vstack([sp["roll"][k], sp["pitch"][k]]).T
    wsp[t < ts[0]] = 0.0
    air = np.zeros(len(t), bool)
    if "vehicle_land_detected" in d:
        ld = d["vehicle_land_detected"]
        tl = ld["timestamp"] * 1e-6
        landed = ld["landed"].astype(bool) | ld["maybe_landed"].astype(bool)
        if GROUND_CONTACT:
            landed |= ld["ground_contact"].astype(bool)
        kl = np.clip(np.searchsorted(tl, t, side="right") - 1, 0, len(tl) - 1)
        air = ~landed[kl] & (t >= tl[0])
        # 1 s after each takeoff (INDI takeoff hold / spool up)
        rise = np.flatnonzero(np.diff(air.astype(int)) == 1) + 1
        for r in rise:
            air[r:np.searchsorted(t, t[r] + TAKEOFF_GRACE)] = False
    if H_MIN > 0 and "vehicle_local_position" in d and "vehicle_status" in d:
        lp, vs = d["vehicle_local_position"], d["vehicle_status"]
        tz = lp["timestamp"] * 1e-6
        kz = np.clip(np.searchsorted(tz, t, side="right") - 1, 0, len(tz) - 1)
        z = lp["z"][kz]
        # z at each arming (arming_state 2 = armed)
        tv = vs["timestamp"] * 1e-6
        armed = vs["arming_state"] == 2
        arm_t = tv[np.flatnonzero(np.diff(armed.astype(int)) == 1) + 1]
        if armed[0]:
            arm_t = np.r_[tv[0], arm_t]
        z_arm = np.full(len(t), np.nan)
        for ta in arm_t:
            z_arm[t >= ta] = lp["z"][min(np.searchsorted(tz, ta), len(tz) - 1)]
        air &= np.nan_to_num(z_arm - z, nan=0.0) > H_MIN
    tilt = None
    if "vehicle_attitude" in d:
        at = d["vehicle_attitude"]
        q = np.vstack([at[f"q[{i}]"] for i in range(4)]).T
        roll = np.arctan2(2 * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        pitch = np.arcsin(np.clip(2 * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1]), -1, 1))
        ta = at["timestamp"] * 1e-6
        ka = np.clip(np.searchsorted(ta, t, side="right") - 1, 0, len(ta) - 1)
        tilt = np.degrees(np.maximum(np.abs(roll), np.abs(pitch)))[ka]
    mode = u.initial_parameters.get("MC_RATE_MODE", 0)
    rate_hz = float(1 / np.median(np.diff(t)))
    return {"t": t, "e": wsp - w, "w": w, "air": air, "tilt": tilt, "mode": int(mode), "rate_hz": rate_hz}


def rms_trace(t, e, fc, win, lp=0.0):
    """band-pass (first order high-pass fc, second order Butterworth low-pass lp as math::LowPassFilter2p; lp 0:
    off) of the rate error, exponential mean of the squared norm; run at the median sample rate of the log"""
    dt = np.clip(np.diff(t, prepend=t[0] - np.median(np.diff(t))), 1e-4, 0.02)
    h = float(np.median(dt))
    rc = 1 / (2 * np.pi * fc)
    a = rc / (rc + h)
    x = e - e[0]
    hp = signal.lfilter([a, -a], [1, -a], x, axis=0)
    if lp > 0 and lp < 0.45 / h:
        b, aa = signal.butter(2, lp, fs=1 / h)
        hp = signal.lfilter(b, aa, hp, axis=0)
    g = 1 - np.exp(-h / win)
    m = signal.lfilter([g], [1, -(1 - g)], np.sum(hp ** 2, axis=1))
    return np.sqrt(np.maximum(m, 0)), dt


def trip(t, rms, dt, air, thr, t_min):
    """first trip time or None, longest continuous time above thr while airborne"""
    above = 0.0
    longest = 0.0
    for i in range(len(t)):
        above = above + dt[i] if (air[i] and rms[i] > thr) else 0.0
        longest = max(longest, above)
        if above > t_min:
            return t[i], longest
    return None, longest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", default=os.path.expanduser("~/Downloads/Flight_logs"))
    ap.add_argument("--sitl", nargs="*", default=sorted(glob.glob(str(HERE / "logs" / "calib_*.ulg"))))
    ap.add_argument("--fc", type=float, nargs="+", default=[1.0, 2.0, 5.0])
    ap.add_argument("--win", type=float, nargs="+", default=[0.3])
    ap.add_argument("--lp", type=float, nargs="+", default=[0.0, 30.0])
    ap.add_argument("--thr", type=float, nargs="+", default=[0.15, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--tmin", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--no-ground-contact", action="store_true", help="gate on landed / maybe_landed only")
    ap.add_argument("--takeoff-grace", type=float, default=1.0)
    ap.add_argument("--hmin", type=float, default=0.0, help="gate: height above the arming altitude [m]")
    ap.add_argument("--out", default=str(HERE / "results" / "osc_detector_check.json"))
    a = ap.parse_args()
    global GROUND_CONTACT, TAKEOFF_GRACE
    global H_MIN
    GROUND_CONTACT, TAKEOFF_GRACE, H_MIN = not a.no_ground_contact, a.takeoff_grace, a.hmin

    real = sorted(glob.glob(os.path.join(a.real, "**", "*.ulg"), recursive=True))
    logs = {}
    for f in real + list(a.sitl):
        try:
            d = load(f)
        except Exception as ex:  # noqa: BLE001
            print(f"skip {Path(f).name}: {ex}")
            continue
        if d is None or (f in real and d["air"].sum() < 100):
            continue
        d["real"] = f in real
        logs[Path(f).name] = d
    n_real = sum(d["real"] for d in logs.values())
    n_low = sum(d["real"] and d["rate_hz"] < 200 for d in logs.values())
    print(f"{n_real} real logs with airborne data ({n_low} with the gyro logged below 200 Hz: 95 Hz motor vibration "
          f"aliased into the band, low-pass not applicable, replay only indicative), {len(logs) - n_real} SITL logs")

    res = {"grid": [], "per_log": {}}
    for fc, win, lp in itertools.product(a.fc, a.win, a.lp):
        traces = {k: rms_trace(d["t"], d["e"], fc, win, lp) for k, d in logs.items()}
        for k, d in logs.items():
            rms, _ = traces[k]
            res["per_log"].setdefault(k, {})[f"fc{fc}_win{win}_lp{lp}"] = {
                "rms_max_air": float(rms[d["air"]].max()) if d["air"].any() else None,
                "rms_p99_air": float(np.percentile(rms[d["air"]], 99)) if d["air"].any() else None}
        for thr, t_min in itertools.product(a.thr, a.tmin):
            false_trips, event_trips, sitl = [], [], {}
            for k, d in logs.items():
                rms, dt = traces[k]
                tt, longest = trip(d["t"], rms, dt, d["air"], thr, t_min)
                if d["real"]:
                    if tt is not None:
                        onset = None
                        if d["tilt"] is not None:
                            ev = np.flatnonzero(d["air"] & (d["tilt"] > 30.0))
                            onset = float(d["t"][ev[0]]) if len(ev) else None
                        if onset is None or tt < onset - 1.0:
                            false_trips.append(k)
                        else:
                            event_trips.append(k)
                    continue
                # divergence: first |rate| > 2 rad/s while airborne
                # (not gated by the airborne mask: a diverging vehicle drops, the land detector may set)
                t_air0 = d["t"][np.argmax(d["air"])] if d["air"].any() else np.inf
                big = np.flatnonzero((d["t"] > t_air0) & (np.abs(d["w"]).max(axis=1) > 2.0))
                t_div = float(d["t"][big[0]]) if len(big) else None
                tilt = None
                if tt is not None and d["tilt"] is not None:
                    tilt = float(d["tilt"][np.searchsorted(d["t"], tt)])
                sitl[k] = {"trip": tt, "divergence": t_div, "lead_s": (t_div - tt) if (tt and t_div) else None,
                           "tilt_at_trip": tilt}
            res["grid"].append({"fc": fc, "win": win, "lp": lp, "thr": thr, "t_min": t_min, "false_trips_real": false_trips,
                                "event_trips_real": event_trips, "sitl": sitl})

    n_event = sum(1 for d in logs.values() if d["real"] and d["tilt"] is not None and (d["air"] & (d["tilt"] > 30)).any())
    print(f"real logs with a tilt > 30 deg event while airborne: {n_event}")
    print("\n| fc [Hz] | lp [Hz] | win [s] | thr [rad/s] | T [s] | false alarms (real, normal flight) | trips at a real crash event "
          "| SITL divergences caught (lead s, tilt deg) | stable SITL tripped |")
    print("|---|---|---|---|---|---|---|---|---|")
    for g in res["grid"]:
        div = {k: v for k, v in g["sitl"].items() if v["divergence"] is not None}
        stable = [k for k, v in g["sitl"].items() if v["divergence"] is None and v["trip"] is not None]
        low = [k for k in g["false_trips_real"] if logs[k]["rate_hz"] < 200]
        caught = ", ".join(f"{v['lead_s']:.2f} s / {v['tilt_at_trip']:.1f}" if v["lead_s"] is not None else "missed"
                           for v in div.values())
        print(f"| {g['fc']} | {g['lp']} | {g['win']} | {g['thr']} | {g['t_min']} | {len(g['false_trips_real'])} / {n_real} ({len(low)} low rate) | "
              f"{len(g['event_trips_real'])} / {n_event} | {caught} | {len(stable)} |")
    worst = sorted(((v[f"fc{a.fc[0]}_win{a.win[0]}_lp{a.lp[-1]}"]["rms_max_air"] or 0, k) for k, v in res["per_log"].items()
                    if logs[k]["real"]), reverse=True)[:5]
    print(f"\nreal logs, largest airborne RMS (fc {a.fc[0]}, win {a.win[0]}, lp {a.lp[-1]}): " +
          ", ".join(f"{k} {r:.3f}" for r, k in worst))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(a.out)


if __name__ == "__main__":
    main()

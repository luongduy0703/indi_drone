#!/usr/bin/env python3
"""Plots and metrics of a PID / INDI flight ULog.

    python3 analyze_flight.py logs/pid_hover_*.ulg logs/indi_hover_*.ulg

For every log: results/<log>_overview.png (attitude, rates, motors, mode / landed_hold),
results/<log>_indi.png (nu vs omega_dot_f, tau_f vs tau_cmd, normalized torques) and
results/<log>_metrics.json. A comparison table of all logs is printed (markdown).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pyulog import ULog  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
AXES = ("roll", "pitch", "yaw")
HOVER_MIN_ALT = 1.8  # [m] hover window: above this altitude (or 85 % of the max altitude if lower)
MOTOR_COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red")


def topic(ulog, name, instance=0):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == instance:
            return d.data
    return None


def quat_to_euler(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.vstack([roll, pitch, yaw])


def quat_conj_mult(a, b):
    """a^-1 * b for arrays of quaternions (4, N)"""
    aw, ax, ay, az = a[0], -a[1], -a[2], -a[3]
    bw, bx, by, bz = b
    return np.vstack([aw * bw - ax * bx - ay * by - az * bz,
                      aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx,
                      aw * bz + ax * by - ay * bx + az * bw])


def hold_previous(t_src, values, t_dst):
    """zero order hold resampling (setpoints)"""
    idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, len(t_src) - 1)
    return values[..., idx]


def spans(t, mask):
    """[(t_start, t_end)] of the True segments of mask"""
    out = []
    if len(t) == 0:
        return out
    m = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(m.astype(int)))
    starts = [0] + list(edges + 1)
    for s, e in zip(starts, list(edges) + [len(m) - 1]):
        if m[s]:
            out.append((t[s], t[e]))
    return out


def rising_edges(bitmask, bit):
    b = (np.asarray(bitmask).astype(int) >> bit) & 1
    return int(np.sum(np.diff(b) > 0) + (b[0] if len(b) else 0))


def load(path):
    ulog = ULog(str(path))
    t0 = ulog.start_timestamp
    sec = lambda ts: (ts.astype(np.int64) - t0) * 1e-6  # noqa: E731

    d = {"name": Path(path).stem, "t0_us": t0}
    att = topic(ulog, "vehicle_attitude")
    d["t_att"] = sec(att["timestamp"])
    d["q"] = np.vstack([att[f"q[{i}]"] for i in range(4)])
    d["euler"] = quat_to_euler(d["q"])

    att_sp = topic(ulog, "vehicle_attitude_setpoint")
    d["t_att_sp"] = sec(att_sp["timestamp"])
    d["q_sp"] = np.vstack([att_sp[f"q_d[{i}]"] for i in range(4)])
    d["euler_sp"] = quat_to_euler(d["q_sp"])

    rate = topic(ulog, "vehicle_angular_velocity")
    d["t_rate"] = sec(rate["timestamp_sample"])
    d["rate"] = np.vstack([rate[f"xyz[{i}]"] for i in range(3)])

    rate_sp = topic(ulog, "vehicle_rates_setpoint")
    d["t_rate_sp"] = sec(rate_sp["timestamp"])
    d["rate_sp"] = np.vstack([rate_sp["roll"], rate_sp["pitch"], rate_sp["yaw"]])

    mot = topic(ulog, "actuator_motors")
    d["t_mot"] = sec(mot["timestamp"])
    d["motors"] = np.vstack([mot[f"control[{i}]"] for i in range(4)])

    lpos = topic(ulog, "vehicle_local_position")
    d["t_pos"] = sec(lpos["timestamp"])
    d["alt"] = -lpos["z"]

    land = topic(ulog, "vehicle_land_detected")
    d["t_land"] = sec(land["timestamp"])
    d["landed"] = land["landed"].astype(bool)
    d["land_any"] = (land["landed"] | land["maybe_landed"] | land["ground_contact"]).astype(bool)

    # liftoff from the simulator ground truth (50 Hz): first sample 1 cm above the initial height
    gt = topic(ulog, "vehicle_local_position_groundtruth")
    d["t_liftoff"] = None
    if gt is not None:
        t_gt = sec(gt["timestamp"])
        h = -(gt["z"] - np.median(gt["z"][t_gt < t_gt[0] + 2.0]))
        above = np.flatnonzero(h > 0.01)
        d["t_liftoff"] = float(t_gt[above[0]]) if len(above) else None
        d["t_gt"] = t_gt
        d["pos_gt"] = np.vstack([gt["x"], gt["y"], gt["z"]])

    torque = topic(ulog, "vehicle_torque_setpoint")
    d["t_torque"] = sec(torque["timestamp"])
    d["torque_sp"] = np.vstack([torque[f"xyz[{i}]"] for i in range(3)])

    indi = topic(ulog, "indi_status")
    d["has_indi"] = indi is not None
    if indi is not None:
        d["t_indi"] = sec(indi["timestamp_sample"])
        for f in ("nu", "omega_dot_f", "tau_f", "tau_cmd", "tau_n_f", "tau_n_cmd"):
            d[f] = np.vstack([indi[f"{f}[{i}]"] for i in range(3)])
        for f in ("mode", "mode_requested", "delta_limited", "fault", "landed_hold", "actuator_age_us"):
            d[f] = indi[f]
        d["hold_limited"] = indi["hold_limited"] if "hold_limited" in indi else np.zeros_like(indi["mode"])
        d["takeoff_release_reason"] = indi.get("takeoff_release_reason", np.zeros_like(indi["mode"]))

    return d


def hover_window(d):
    """longest contiguous segment above HOVER_MIN_ALT, trimmed by 1 s"""
    segments = spans(d["t_pos"], d["alt"] > min(HOVER_MIN_ALT, 0.85 * np.max(d["alt"])))
    if not segments:
        return None
    s, e = max(segments, key=lambda x: x[1] - x[0])
    return (s + 1.0, e - 1.0) if e - s > 3.0 else (s, e)


def window_mask(t, window):
    return (t >= window[0]) & (t <= window[1])


def attitude_error(d):
    """attitude error angles [rad] (small angle, body frame) at attitude timestamps"""
    q_sp = hold_previous(d["t_att_sp"], d["q_sp"], d["t_att"])
    q_err = quat_conj_mult(q_sp, d["q"])
    q_err *= np.sign(q_err[0] + 1e-12)
    return 2.0 * q_err[1:]


def step_metrics(d, axis=0):
    """attitude setpoint steps (doublets) on roll (0) or yaw (2): 10-90 % rise time, overshoot, settling.

    The setpoint is logged at the offboard rate only (~20 Hz): the steps are detected on the setpoint samples,
    the response is evaluated on the attitude samples, over [step, min(next step, step + 1.5 s)].
    settled_start: the attitude was within 10 % of the previous setpoint at the step (doublet steps follow each
    other after 0.4 s, the overshoot of a step that starts unsettled is relative to a moving start).
    """
    sp = np.degrees(np.unwrap(d["euler_sp"][axis]))
    t_sp = d["t_att_sp"]
    t = d["t_att"]
    att = np.degrees(np.unwrap(d["euler"][axis]))
    jumps = np.flatnonzero(np.abs(np.diff(sp)) > 2.0)
    steps = []
    for n, k in enumerate(jumps):
        t0 = t_sp[k + 1]
        if d.get("t_liftoff") is None or t0 < d["t_liftoff"]:
            continue  # setpoint initialization on the ground
        y0, y1 = sp[k], sp[k + 1]
        if axis == 2:
            # same heading wrap as the setpoint
            att_k = att + 360.0 * np.round((sp[k + 1] - att) / 360.0)
        else:
            att_k = att
        t_end = min(t_sp[jumps[n + 1] + 1] if n + 1 < len(jumps) else np.inf, t0 + 1.5)
        mask = (t >= t0) & (t < t_end)
        sp_window = sp[(t_sp >= t0) & (t_sp < t_end)]
        if mask.sum() < 20 or np.max(np.abs(sp_window - y1)) > 0.2:
            continue  # not a clean step (e.g. landing setpoints)
        tt, y = t[mask] - t0, (att_k[mask] - y0) / (y1 - y0)  # normalized response 0 -> 1
        if axis == 2 and tt[-1] < 0.9:
            continue  # yaw: setpoint ramps (heading smoothing) show up as several small jumps
        i10, i90 = np.argmax(y >= 0.1), np.argmax(y >= 0.9)
        outside = np.flatnonzero(np.abs(y - 1.0) > 0.1)  # 10 % band: the steps last only 0.4 s
        steps.append({
            "t": round(float(t0), 2), "from_deg": round(float(y0), 1), "to_deg": round(float(y1), 1),
            "window_s": round(float(tt[-1]), 2),
            "settled_start": bool(abs(y[0]) < 0.1),
            "rise_10_90_s": round(float(tt[i90] - tt[i10]), 3) if y.max() >= 0.9 else None,
            "overshoot_pct": round(float(max(y.max() - 1.0, 0.0) * 100), 1),
            "settling_10pct_s": round(float(tt[outside[-1] + 1]), 3) if len(outside) and outside[-1] + 1 < len(tt)
            else (0.0 if not len(outside) else None),
        })
    return steps


def rate_step_metrics(d, axis=0, min_jump_dps=20.0):
    """rate setpoint steps (rate_doublet scenario): overshoot and 10-90 % rise time of the angular rate,
    window [step, min(next step, step + 0.5 s)]"""
    sp = np.degrees(d["rate_sp"][axis])
    t_sp = d["t_rate_sp"]
    t = d["t_rate"]
    y_all = np.degrees(d["rate"][axis])
    jumps = np.flatnonzero(np.abs(np.diff(sp)) > min_jump_dps)
    steps = []
    for n, k in enumerate(jumps):
        t0 = t_sp[k + 1]
        y0, y1 = sp[k], sp[k + 1]
        t_end = min(t_sp[jumps[n + 1] + 1] if n + 1 < len(jumps) else np.inf, t0 + 0.5)
        mask = (t >= t0) & (t < t_end)
        sp_window = sp[(t_sp >= t0) & (t_sp < t_end)]
        if mask.sum() < 20 or np.max(np.abs(sp_window - y1)) > 2.0:
            continue  # setpoint not constant (leveling after the doublet)
        tt, y = t[mask] - t0, (y_all[mask] - y0) / (y1 - y0)
        i10, i90 = np.argmax(y >= 0.1), np.argmax(y >= 0.9)
        steps.append({
            "t": round(float(t0), 3), "from_dps": round(float(y0), 1), "to_dps": round(float(y1), 1),
            "window_s": round(float(tt[-1]), 3), "settled_start": bool(abs(y[0]) < 0.1),
            "rise_10_90_s": round(float(tt[i90] - tt[i10]), 4) if y.max() >= 0.9 else None,
            "overshoot_pct": round(float(max(y.max() - 1.0, 0.0) * 100), 1),
        })
    return steps


def rate_tracking(d):
    """lag [ms] and gain of the rate response to the rate setpoint (cross-correlation) where the setpoint is excited"""
    out = {}
    for i, ax in enumerate(AXES):
        sp = np.interp(d["t_rate"], d["t_rate_sp"], d["rate_sp"][i])
        idx = np.flatnonzero(np.abs(sp) > np.radians(5.0))
        if len(idx) < 50:
            continue
        w = slice(max(idx[0] - 250, 0), idx[-1] + 250)
        x, y = sp[w] - sp[w].mean(), d["rate"][i, w] - d["rate"][i, w].mean()
        lags = np.arange(0, 40)
        c = [np.dot(x[:len(x) - lag], y[lag:]) for lag in lags]
        lag = int(lags[np.argmax(c)])
        gain = float(np.dot(x[:len(x) - lag], y[lag:]) / np.dot(x[:len(x) - lag], x[:len(x) - lag]))
        dt = float(np.median(np.diff(d["t_rate"])))
        out[ax] = {"lag_ms": round(lag * dt * 1e3, 1), "gain": round(gain, 3)}
    return out


# motor patterns of the quad X (CA_ROTOR order, 4026_gz_f450 / 4001_gz_x500): roll, pitch, yaw, collective
_PATTERNS = np.array([[-1, 1, 1, -1], [1, -1, 1, -1], [1, 1, -1, -1], [1, 1, 1, 1]]) / 4.0


def compute_metrics(d):
    m = {"log": d["name"]}
    window = hover_window(d)
    m["hover_window_s"] = [round(window[0], 2), round(window[1], 2)] if window else None

    err = attitude_error(d)
    rate_sp = hold_previous(d["t_rate_sp"], d["rate_sp"], d["t_rate"])
    rate_err = d["rate"] - rate_sp

    def stats(win, prefix):
        ma = window_mask(d["t_att"], win)
        mr = window_mask(d["t_rate"], win)
        mm = window_mask(d["t_mot"], win)
        if ma.sum() < 10:
            return
        for i, ax in enumerate(AXES):
            m[f"{prefix}att_err_rms_deg_{ax}"] = float(np.degrees(np.sqrt(np.mean(err[i, ma] ** 2))))
            m[f"{prefix}att_err_max_deg_{ax}"] = float(np.degrees(np.max(np.abs(err[i, ma]))))
            m[f"{prefix}rate_err_rms_dps_{ax}"] = float(np.degrees(np.sqrt(np.mean(rate_err[i, mr] ** 2))))
        motors = d["motors"][:, mm]
        m[f"{prefix}motor_p2p"] = [float(np.ptp(motors[i])) for i in range(4)]
        # high frequency content: rms of the sample to sample change
        m[f"{prefix}motor_diff_rms"] = [float(np.sqrt(np.mean(np.diff(motors[i]) ** 2))) for i in range(4)]
        m[f"{prefix}motor_mean"] = [float(np.mean(motors[i])) for i in range(4)]
        comp = np.linalg.lstsq(_PATTERNS.T, motors, rcond=None)[0]
        m[f"{prefix}motor_diff_rms_rpyt"] = [float(np.sqrt(np.mean(np.diff(c) ** 2))) for c in comp]

    if window:
        stats(window, "hover_")
    m["roll_steps"] = step_metrics(d, 0)
    m["yaw_steps"] = step_metrics(d, 2)
    m["rate_steps"] = rate_step_metrics(d, 0)
    m["rate_tracking"] = rate_tracking(d)

    if d["has_indi"]:
        in_air = ~d["landed_hold"].astype(bool)
        m["fault"] = bool(np.any(d["fault"]))
        m["delta_limited_events"] = {ax: rising_edges(d["delta_limited"][in_air], i) for i, ax in enumerate(AXES)}
        m["delta_limited_samples"] = int(np.sum(d["delta_limited"][in_air] != 0))
        m["hold_limited_samples"] = int(np.sum(d["hold_limited"] != 0))
        m["actuator_age_us"] = sorted(set(int(a) for a in np.unique(d["actuator_age_us"])))
        hold = spans(d["t_indi"], d["landed_hold"].astype(bool))
        m["landed_hold_spans_s"] = [[round(a, 2), round(b, 2)] for a, b in hold]
        sw = np.flatnonzero(np.diff(d["mode"].astype(int)) != 0)
        m["mode_switches"] = [{"t": round(float(d["t_indi"][i + 1]), 2), "to": "INDI" if d["mode"][i + 1] else "PID"}
                              for i in sw]

        # transient after each switch: max attitude error over 2 s after vs rms over 2 s before
        for s in m["mode_switches"]:
            after = window_mask(d["t_att"], (s["t"], s["t"] + 2.0))
            before = window_mask(d["t_att"], (s["t"] - 2.0, s["t"]))
            ma = window_mask(d["t_mot"], (s["t"] - 0.1, s["t"] + 0.5))
            s["att_err_max_after_deg"] = [round(float(np.degrees(np.max(np.abs(err[i, after])))), 3) for i in range(3)]
            s["att_err_rms_before_deg"] = [round(float(np.degrees(np.sqrt(np.mean(err[i, before] ** 2)))), 3)
                                           for i in range(3)]
            s["motor_jump_max"] = round(float(np.max(np.abs(np.diff(d["motors"][:, ma], axis=1)))), 4)

        # per mode segments in the air (switch scenario)
        if window:
            seg_mask = window_mask(d["t_indi"], window)
            for mode_value, mode_name in ((0, "pid"), (1, "indi")):
                segs = [s for s in spans(d["t_indi"], seg_mask & (d["mode"] == mode_value)) if s[1] - s[0] > 4.0]
                for k, (a, b) in enumerate(segs):
                    stats((a + 1.5, b), f"seg_{mode_name}{k}_")

        if hold:
            release = next((b for a, b in hold if b > 1.0), None)
            if release is not None:
                m["takeoff_hold_release_s"] = round(float(release), 2)
                if d["t_liftoff"] is not None:
                    m["hold_release_after_liftoff_s"] = round(float(release - d["t_liftoff"]), 3)
                    # takeoff hold timeout reference: landed, maybe_landed and ground_contact all cleared
                    before = np.flatnonzero(d["land_any"] & (d["t_land"] < d["t_liftoff"]))
                    if len(before) and before[-1] + 1 < len(d["t_land"]):
                        m["ground_released_s"] = round(float(d["t_land"][before[-1] + 1]), 2)
                        m["liftoff_after_ground_released_s"] = round(d["t_liftoff"] - m["ground_released_s"], 2)
                reasons = d["takeoff_release_reason"][d["t_indi"] > release]
                code = int(reasons[0]) if len(reasons) else 0
                m["takeoff_release_reason"] = "+".join(n for b, n in ((1, "altitude"), (2, "climb_rate"), (4, "timeout"))
                                                       if code & b) or "-"

    # takeoff (both modes): torque setpoint before liftoff, attitude error around liftoff
    if d["t_liftoff"] is not None:
        m["liftoff_s"] = round(d["t_liftoff"], 2)
        armed_torque = window_mask(d["t_torque"], (d["t_liftoff"] - 4.0, d["t_liftoff"]))
        m["torque_sp_max_before_liftoff"] = [round(float(np.max(np.abs(d["torque_sp"][i, armed_torque]))), 4)
                                             for i in range(3)]
        mt = window_mask(d["t_att"], (d["t_liftoff"] - 0.5, d["t_liftoff"] + 3.0))
        m["takeoff_att_err_max_deg"] = [round(float(np.degrees(np.max(np.abs(err[i, mt])))), 2) for i in range(3)]
    return m


def shade(ax, d):
    if not d["has_indi"]:
        return
    for a, b in spans(d["t_indi"], d["mode"] == 1):
        ax.axvspan(a, b, color="tab:green", alpha=0.08, lw=0)
    for a, b in spans(d["t_indi"], d["landed_hold"].astype(bool)):
        ax.axvspan(a, b, color="0.5", alpha=0.15, lw=0, hatch="//")
    for i in np.flatnonzero(np.diff(d["mode"].astype(int)) != 0):
        ax.axvline(d["t_indi"][i + 1], color="k", ls="--", lw=0.8)


def plot_overview(d, m, out):
    fig, axs = plt.subplots(8, 1, figsize=(14, 22), sharex=True)
    for i, ax_name in enumerate(AXES):
        ax = axs[i]
        ax.plot(d["t_att_sp"], np.degrees(d["euler_sp"][i]), "k--", lw=1, label="setpoint")
        ax.plot(d["t_att"], np.degrees(d["euler"][i]), lw=1, label="actual")
        ax.set_ylabel(f"{ax_name} [deg]")
        if ax_name == "yaw":
            ax.set_ylim(np.degrees(np.median(d["euler"][2])) + np.array([-20, 20]))
        else:
            ax.set_ylim(-12, 12)
        ax.legend(loc="upper right", fontsize=8)
    for i, ax_name in enumerate(AXES):
        ax = axs[3 + i]
        ax.plot(d["t_rate_sp"], np.degrees(d["rate_sp"][i]), "k--", lw=0.8, label="setpoint")
        ax.plot(d["t_rate"], np.degrees(d["rate"][i]), lw=0.8, label="actual")
        ax.set_ylabel(f"{ax_name} rate [deg/s]")
        ax.set_ylim(-60, 60)
        ax.legend(loc="upper right", fontsize=8)
    ax = axs[6]
    for i in range(4):
        ax.plot(d["t_mot"], d["motors"][i], lw=0.7, color=MOTOR_COLORS[i], label=f"motor {i}")
    ax.set_ylabel("actuator_motors")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax = axs[7]
    ax.plot(d["t_pos"], d["alt"], lw=1)
    ax.axhline(2.0, color="r", lw=0.8, ls=":")
    ax.set_ylabel("altitude [m]")
    ax.set_xlabel("time [s]")
    for ax in axs:
        shade(ax, d)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{d['name']}  (green: INDI active, hatched: landed_hold, dashed: mode switch)")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def plot_indi(d, out):
    if not d["has_indi"]:
        return
    fig, axs = plt.subplots(9, 1, figsize=(14, 24), sharex=True)
    t = d["t_indi"]
    for i, ax_name in enumerate(AXES):
        ax = axs[i]
        ax.plot(t, d["nu"][i], lw=0.7, label="nu")
        ax.plot(t, d["omega_dot_f"][i], lw=0.7, label="omega_dot_f")
        ax.set_ylabel(f"{ax_name} [rad/s^2]")
        lim = max(1.0, np.percentile(np.abs(d["omega_dot_f"][i]), 99.5) * 1.5)
        ax.set_ylim(-lim, lim)
        ax.legend(loc="upper right", fontsize=8)
    for i, ax_name in enumerate(AXES):
        ax = axs[3 + i]
        ax.plot(t, d["tau_cmd"][i], lw=0.7, label="tau_cmd")
        ax.plot(t, d["tau_f"][i], lw=0.7, label="tau_f")
        ax.set_ylabel(f"{ax_name} torque [Nm]")
        lim = max(0.05, np.percentile(np.abs(d["tau_cmd"][i]), 99.5) * 1.5)
        ax.set_ylim(-lim, lim)
        ax.legend(loc="upper right", fontsize=8)
    for i, ax_name in enumerate(AXES):
        ax = axs[6 + i]
        ax.plot(t, d["tau_n_cmd"][i], lw=0.7, label="tau_n_cmd (INDI output)")
        ax.plot(t, d["tau_n_f"][i], lw=0.7, label="tau_n_f (achieved)")
        lim_mask = ((d["delta_limited"].astype(int) >> i) & 1).astype(bool)
        if lim_mask.any():
            ax.plot(t[lim_mask], d["tau_n_cmd"][i][lim_mask], "r.", ms=3, label="delta_limited")
        ax.set_ylabel(f"{ax_name} normalized")
        ax.set_ylim(-0.5, 0.5)
        ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("time [s]")
    for ax in axs:
        shade(ax, d)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{d['name']} INDI internals (computed in both modes, applied in green spans)")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def table(metrics):
    rows = ["| log | att RMS r/p/y [deg] | att max r/p/y [deg] | rate RMS r/p/y [deg/s] | motor p2p | "
            "motor diff RMS | delta_limited | fault |",
            "|---|---|---|---|---|---|---|---|"]
    for m in metrics:
        if "hover_att_err_rms_deg_roll" not in m:
            continue
        f = lambda key: "/".join(f"{m[f'hover_{key}_{a}']:.2f}" for a in AXES)  # noqa: E731
        rows.append(f"| {m['log']} | {f('att_err_rms_deg')} | {f('att_err_max_deg')} | {f('rate_err_rms_dps')} | "
                    f"{max(m['hover_motor_p2p']):.3f} | {max(m['hover_motor_diff_rms']):.4f} | "
                    f"{m.get('delta_limited_samples', '-')} | {m.get('fault', '-')} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    all_metrics = []
    for path in args.logs:
        d = load(path)
        m = compute_metrics(d)
        plot_overview(d, m, RESULTS_DIR / f"{d['name']}_overview.png")
        plot_indi(d, RESULTS_DIR / f"{d['name']}_indi.png")
        (RESULTS_DIR / f"{d['name']}_metrics.json").write_text(json.dumps(m, indent=2))
        all_metrics.append(m)
        print(f"{d['name']}: {RESULTS_DIR / (d['name'] + '_overview.png')}")
    print()
    print(table(all_metrics))


if __name__ == "__main__":
    main()

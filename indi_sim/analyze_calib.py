#!/usr/bin/env python3
"""Calibration sweeps (f450_arm_sitl.py calib): per reach level the static loop eigenvalues of fixed INDI and the
measured oscillation, to calibrate the static criterion |1 - lambda| < 1 (lambda of G G_hat^-1, ideal 1, bound 2).

    python3 analyze_calib.py logs/calib_*.ulg [--out results/calib_summary.json]

Per level (hold window, first 1 s skipped; the .arm.json next to the ULog):
  lambda   eig(G G_hat^-1) at the pose: G with the full inertia tensor, CoM and hover thrusts of f450_arm at that
           pose (aindi_projection.Plant), the plant's motor curve (SIM_GZ_EC_MAX: landing voltage runs); G_hat as
           fixed INDI builds it (diagonal MC_INDI_J*, rotor arms about the frame centre, MC_INDI_WMAX)
  rate RMS roll / pitch body rate, mean removed [rad/s]
  motor    vibration (RMS of the sample-to-sample change of the motor commands, mean of 4), dominant frequency
           and amplitude of the roll / pitch rate above 2 Hz, saturation (share of samples with a motor >= 0.99)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyulog import ULog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aindi_projection as ap  # noqa: E402


def windows(events):
    """[(level, t0, t1)] hold windows in sim seconds, the stop reason if any"""
    out, stop = [], None
    hold = [e for e in events if e["event"] in ("hold", "stop", "phase")]
    for k, e in enumerate(hold):
        if e["event"] == "hold":
            nxt = next((x for x in hold[k + 1:] if x["event"] in ("phase", "stop")), None)
            if nxt:
                out.append((e["pose"], e["t_sim"] + 1.0, nxt["t_sim"]))
        if e["event"] == "stop":
            stop = (e["pose"], e["reason"])
            prev = next((x for x in reversed(hold[:k]) if x["event"] == "phase"), None)
            if prev and not any(w[0] == e["pose"] for w in out):
                out.append((e["pose"], prev["t_sim"], e["t_sim"]))
    return out, stop


def dominant(t, x, f_min=2.0):
    if len(t) < 64:
        return np.nan, np.nan
    dt = np.median(np.diff(t))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) * 4 / len(x)
    f = np.fft.rfftfreq(len(x), dt)
    m = f >= f_min
    k = np.argmax(spec[m])
    return float(f[m][k]), float(spec[m][k])


def loop_lambda(plant, p, q_deg):
    pos, direction = ap.rotor_geometry(p)
    mix = ap.mix_torque(pos, direction)
    kf, km = p["MC_INDI_KF"], p["MC_INDI_KM"]
    w_min = p["MC_INDI_WMIN"]
    w_max_model = p["MC_INDI_WMAX"]
    w_max_true = p.get("SIM_GZ_EC_MAX1", w_max_model)
    J_hat = np.array([p["MC_INDI_JXX"], p["MC_INDI_JYY"], p["MC_INDI_JZZ"]])
    q = dict(zip(ap.JOINTS, np.radians(q_deg)))
    m, c, I = plant.mass_properties(q, 0.0)
    cog, I = ap.FLU_TO_FRD @ c, ap.FLU_TO_FRD @ I @ ap.FLU_TO_FRD
    T = ap.hover_thrusts(pos, direction, km, m, cog)
    w = np.sqrt(T / kf)
    G = np.linalg.solve(I, ap.torque_jacobian(pos, direction, km, 2 * kf * w * (w_max_true - w_min), cog) @ mix)
    u = (w - w_min) / (w_max_true - w_min)                         # the command the plant needs
    w_model = w_min + u * (w_max_model - w_min)                    # the speed INDI's motor model thinks it has
    Gh = np.diag(1 / J_hat) @ ap.torque_jacobian(pos, direction, km, 2 * kf * w_model * (w_max_model - w_min)) @ mix
    lam = np.linalg.eigvals(G @ np.linalg.inv(Gh))
    return lam, float(u.max())


def analyse(path, plant):
    u = ULog(str(path), ["vehicle_angular_velocity", "actuator_motors"])
    p = u.initial_parameters
    info = json.loads(Path(path).with_suffix(".arm.json").read_text())
    av = u.get_dataset("vehicle_angular_velocity").data
    am = u.get_dataset("actuator_motors").data
    ta, tm = av["timestamp"] / 1e6, am["timestamp"] / 1e6
    mot = np.vstack([am[f"control[{k}]"] for k in range(4)]).T
    levels = {lv["name"]: lv["q_deg"] for lv in info.get("levels", [])}
    wins, stop = windows(info["arm"])
    rows = []
    for name, t0, t1 in wins:
        sa, sm = (ta >= t0) & (ta < t1), (tm >= t0) & (tm < t1)
        if sa.sum() < 20 or sm.sum() < 20:
            continue
        rp = np.vstack([av["xyz[0]"][sa], av["xyz[1]"][sa]])
        rms = float(np.sqrt(np.mean(np.sum((rp - rp.mean(axis=1, keepdims=True)) ** 2, axis=0))))
        fr, ar = dominant(ta[sa], av["xyz[0]"][sa])
        fp, apm = dominant(ta[sa], av["xyz[1]"][sa])
        f, a = (fr, ar) if (ar if np.isfinite(ar) else 0) >= (apm if np.isfinite(apm) else 0) else (fp, apm)
        mw = mot[sm]
        vib = float(np.mean(np.sqrt(np.mean(np.diff(mw, axis=0) ** 2, axis=0))))
        sat = float(np.mean(mw.max(axis=1) >= 0.99))
        lam, u_hover_max = loop_lambda(plant, p, levels[name])
        rows.append({"level": name, "q_deg": levels[name], "lambda_max_abs_1m": float(np.max(np.abs(1 - lam))),
                     "lambda_re_max": float(lam.real.max()), "lambda_re_min": float(lam.real.min()),
                     "rate_rms": rms, "osc_freq_hz": f, "osc_amp": a, "motor_vib": vib, "sat": sat,
                     "motor_mean": float(mw.mean()), "motor_max": float(mw.max(axis=1).mean()),
                     "u_hover_max_model": u_hover_max})
    return {"log": Path(path).name, "mode": int(p.get("MC_RATE_MODE", 0)),
            "J": [p.get("MC_INDI_JXX"), p.get("MC_INDI_JYY"), p.get("MC_INDI_JZZ")],
            "ec_max": p.get("SIM_GZ_EC_MAX1"), "stopped": stop, "levels": rows}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("logs", nargs="+")
    a.add_argument("--out", default=str(HERE / "results" / "calib_summary.json"))
    args = a.parse_args()
    plant = ap.Plant(str(HERE / "config" / "f450_arm.yaml"))
    res = []
    for f in args.logs:
        r = analyse(f, plant)
        res.append(r)
        mode = "INDI" if r["mode"] == 1 else "PID"
        print(f"\n## {r['log']} ({mode}, MC_INDI_J {r['J']}, SIM_GZ_EC_MAX {r['ec_max']}), stop: {r['stopped']}\n")
        print("| level | lambda Re max | max abs(1 - lambda) | rate RMS [rad/s] | osc [Hz] / amp [rad/s] "
              "| motor vib | sat | motor max (mean) |")
        print("|---|---|---|---|---|---|---|---|")
        for x in r["levels"]:
            print(f"| {x['level']} | {x['lambda_re_max']:.2f} | {x['lambda_max_abs_1m']:.2f} | {x['rate_rms']:.3f} | "
                  f"{x['osc_freq_hz']:.1f} / {x['osc_amp']:.3f} | {x['motor_vib']:.4f} | {100 * x['sat']:.1f} % | "
                  f"{x['motor_max']:.2f} |")
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    print(args.out)


if __name__ == "__main__":
    main()

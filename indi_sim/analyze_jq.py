#!/usr/bin/env python3
"""J(q) / adaptive INDI SITL matrix (run_jq_matrix.sh): per calibration sweep the disturbance rejection while the arm
moves out over the reach levels, the J(q) state, the adaptive estimate and the oscillation detector.

    python3 analyze_jq.py logs/jq_*.ulg [--out results/jq_matrix.json]

Per log (sweep = first arm move .. the end of the last hold):
  rate RMS hold   roll / pitch rate RMS in the hold windows (first 1 s skipped), largest level
  peak rate move  largest |roll / pitch rate| while the arm moves (phase -> hold)
  tilt max        largest roll / pitch angle during the sweep [deg]
  pos err max     largest horizontal distance from the position setpoint during the sweep [m]
  att err rms     roll / pitch attitude error (setpoint - estimate) RMS during the sweep [deg]
  stale           J(q) STALE episodes after the first VALID (count, durations); s / eta range in the sweep;
                  updates = estimator updates in the sweep (counter increments, it restarts at a reset)
  osc             detector RMS max, trip time (s after the sweep start) and the fault flag
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyulog import ULog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_calib import windows  # noqa: E402


def euler_rp(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch


def ds(u, name):
    try:
        return u.get_dataset(name).data
    except (KeyError, IndexError, ValueError):
        return None


def analyse(path):
    u = ULog(str(path), ["vehicle_angular_velocity", "vehicle_attitude", "vehicle_attitude_setpoint",
                         "vehicle_local_position", "vehicle_local_position_setpoint", "trajectory_setpoint",
                         "indi_status", "indi_adapt_status"])
    p = u.initial_parameters
    info = json.loads(Path(path).with_suffix(".arm.json").read_text())
    ev = info["arm"]
    phases = [e for e in ev if e["event"] == "phase" and e["phase"].startswith("L")]
    if not phases:
        return {"log": Path(path).name, "error": "no sweep"}
    t_start = phases[0]["t_sim"]
    t_end = next((e["t_sim"] for e in ev if e["event"] == "phase" and e["phase"] == "home_after"), ev[-1]["t_sim"])
    stop = next((e for e in ev if e["event"] == "stop"), None)
    if stop is not None:
        t_end = stop["t_sim"] + 6.0

    av = ds(u, "vehicle_angular_velocity")
    ta = av["timestamp"] / 1e6
    w = np.vstack([av["xyz[0]"], av["xyz[1]"]])
    wins, _ = windows(ev)
    hold_rms = {}
    for name, t0, t1 in wins:
        m = (ta >= t0) & (ta < t1)
        if m.sum() > 20:
            x = w[:, m] - w[:, m].mean(axis=1, keepdims=True)
            hold_rms[name.split()[0]] = float(np.sqrt(np.mean(np.sum(x ** 2, axis=0))))
    moves = []
    for e in ev:
        if e["event"] == "phase" and e["phase"].startswith("L"):
            h = next((x for x in ev if x["event"] in ("hold", "stop") and x["t_sim"] > e["t_sim"]), None)
            if h:
                moves.append((e["t_sim"], h["t_sim"]))
    peak_move = max((float(np.max(np.abs(w[:, (ta >= a) & (ta < b)]))) for a, b in moves
                     if ((ta >= a) & (ta < b)).sum() > 0), default=np.nan)

    att = ds(u, "vehicle_attitude")
    tt = att["timestamp"] / 1e6
    r, pch = euler_rp([att[f"q[{k}]"] for k in range(4)])
    sw = (tt >= t_start) & (tt <= t_end)
    tilt = float(np.degrees(np.max(np.maximum(np.abs(r[sw]), np.abs(pch[sw]))))) if sw.any() else np.nan
    asp = ds(u, "vehicle_attitude_setpoint")
    att_err = np.nan
    if asp is not None:
        ts = asp["timestamp"] / 1e6
        rs, ps = euler_rp([asp[f"q_d[{k}]"] for k in range(4)])
        rsi, psi = np.interp(tt[sw], ts, rs), np.interp(tt[sw], ts, ps)
        att_err = float(np.degrees(np.sqrt(np.mean((rsi - r[sw]) ** 2 + (psi - pch[sw]) ** 2))))

    lp, sp = ds(u, "vehicle_local_position"), ds(u, "trajectory_setpoint")
    pos_err = np.nan
    if lp is not None and sp is not None:
        tl, tsp = lp["timestamp"] / 1e6, sp["timestamp"] / 1e6
        m = (tl >= t_start) & (tl <= t_end)
        sx, sy = sp["position[0]"], sp["position[1]"]
        ok = np.isfinite(sx) & np.isfinite(sy)
        if ok.sum() > 2 and m.any():
            ex = lp["x"][m] - np.interp(tl[m], tsp[ok], sx[ok])
            ey = lp["y"][m] - np.interp(tl[m], tsp[ok], sy[ok])
            pos_err = float(np.max(np.hypot(ex, ey)))

    st = ds(u, "indi_status")
    osc = {}
    if st is not None and "osc_rms" in st:
        ti = st["timestamp"] / 1e6
        m = (ti >= t_start) & (ti <= t_end)
        trip = np.where(st["osc_fault"] > 0)[0]
        osc = {"osc_rms_max": float(np.max(st["osc_rms"][m])) if m.any() else np.nan,
               "osc_trip_s": round(float(ti[trip[0]] - t_start), 2) if len(trip) else None,
               "fault": bool(np.any(st["fault"][m] > 0)) if m.any() else False}

    a = ds(u, "indi_adapt_status")
    adapt = {}
    if a is not None:
        tq = a["timestamp"] / 1e6
        js = a["jq_state"]
        first_valid = np.argmax(js == 1) if np.any(js == 1) else len(js)
        stale = (js[first_valid:] == 2)
        edges = np.diff(np.r_[0, stale.astype(int), 0])
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        dts = [float(tq[first_valid + min(e, len(stale) - 1)] - tq[first_valid + s]) for s, e in zip(starts, ends)]
        m = (tq >= t_start) & (tq <= t_end)
        adapt = {"jq_valid": bool(np.any(js == 1)), "stale_n": len(dts), "stale_s": [round(x, 2) for x in dts],
                 "s_range": [[round(float(a[f"s[{k}]"][m].min()), 3), round(float(a[f"s[{k}]"][m].max()), 3)]
                             for k in range(3)] if m.any() else None,
                 "eta_range": [round(float(min(a[f"eta[{k}]"][m].min() for k in range(4))), 3),
                               round(float(max(a[f"eta[{k}]"][m].max() for k in range(4))), 3)] if m.any() else None,
                 "updates": int(np.clip(np.diff(a["updates"][m].astype(int)), 0, None).sum()) if m.any() else 0,
                 "eta_abnormal": int(np.max(a["eta_abnormal"])) if len(a["eta_abnormal"]) else 0}
    return {"log": Path(path).name, "mode": int(p.get("MC_RATE_MODE", 0)), "jq_en": int(p.get("MC_INDI_JQ_EN", 0)),
            "ad_en": int(p.get("MC_INDI_AD_EN", 0)), "act_dly": p.get("MC_INDI_ACT_DLY", 0.0),
            "ec_max": p.get("SIM_GZ_EC_MAX1"), "J": [p.get("MC_INDI_JXX"), p.get("MC_INDI_JYY")],
            "stopped": [stop["pose"], stop["reason"]] if stop else None,
            "hold_rms": hold_rms, "hold_rms_max": max(hold_rms.values(), default=np.nan),
            "peak_rate_move": peak_move, "tilt_max_deg": tilt, "att_err_rms_deg": att_err,
            "pos_err_max_m": pos_err, **osc, **adapt}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default=str(HERE / "results" / "jq_matrix.json"))
    args = ap.parse_args()
    rows = [analyse(Path(f)) for f in args.logs]
    print("| log | hold RMS max [rad/s] | peak rate move | tilt max [deg] | att err RMS [deg] | pos err max [m] | "
          "osc RMS max / trip | J(q) stale | s range | eta range | updates | stopped |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['log']} | {r['error']} |")
            continue
        f = lambda v, n=3: "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{n}f}"  # noqa
        stale = f"{r['stale_n']} ({', '.join(map(str, r['stale_s']))} s)" if r.get("jq_valid") else "-"
        print(f"| {r['log'].rsplit('_2026', 1)[0]} | {f(r['hold_rms_max'])} | {f(r['peak_rate_move'])} | "
              f"{f(r['tilt_max_deg'], 1)} | {f(r['att_err_rms_deg'], 2)} | {f(r['pos_err_max_m'])} | "
              f"{f(r.get('osc_rms_max'))} / {r.get('osc_trip_s')} | {stale} | {r.get('s_range') or '-'} | "
              f"{r.get('eta_range') or '-'} | {r.get('updates', '-')} | {r['stopped'] or '-'} |")
    Path(args.out).write_text(json.dumps(rows, indent=1, default=float))
    print(args.out)


if __name__ == "__main__":
    main()

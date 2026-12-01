#!/usr/bin/env python3
"""Actuator identification from a flight ULog (PID, real drone or SITL): transport delay, motor time
constants (up / down) and control effectiveness, for the INDI motor model (MC_INDI_ACT_DLY, MC_INDI_TAU_M/MD).

    python3 identify_actuator.py logs/flight.ulg                    # whole flight in the air (or autotune phases)
    python3 identify_actuator.py logs/flight.ulg --window 30 75     # only the excitation [s since log start]
    python3 identify_actuator.py logs/flight.ulg --fix-delay-ms 6   # delay measured on the bench: fit tau only
    python3 identify_actuator.py logs/flight.ulg --gyro sensor_gyro --no-voltage

Excitation (best first):
- chirp: rate log sine sweeps, roll then pitch (scenarios.py chirp; on the real drone the same from the companion,
  or a sweep in the RC rate setpoint). Wide band: delay and time constant separate well.
- PX4 system identification: mc_autotune_attitude_control (MC_AT_EN 1, MC_AT_APPLY 0 to keep the gains). With
  --excitation auto (default) the roll / pitch / yaw excitation phases of autotune_attitude_control_status are
  used if they are in the log (log that topic), also the only way to excite yaw.
- doublets (attitude +-5..10 deg): narrow band, delay and tau_up trade off (+-2 ms).

Same method as measure_delay.py (gz F450 model constants only), but everything comes from the log, so it works for any frame:
- geometry CA_ROTOR*, motor model MC_INDI_KF/KM/WMIN/WMAX/IR/V_NOM, THR_MDL_FAC, inertia MC_INDI_JXX/JYY/JZZ,
  gyro filters IMU_GYRO_CUTOFF / NF0 / NF1 are read from the ULog parameters (override with --param NAME=VALUE).
- input: actuator_motors (timestamp_sample = gyro sample of the step that allocated it, the time the INDI motor model
  applies it from) -> transport delay d -> rotor speed command w = (WMIN + (WMAX - WMIN) s(u)) * V / V_NOM
  (inverse THR_MDL_FAC, voltage scale only with battery_status and --voltage) -> first order motor (tau_up,
  tau_down) on a 0.5 ms grid -> torque from the geometry (thrust KF w^2, yaw drag KM T + rotor inertia IR dw/dt).
- measurement: angular acceleration, backward difference of the gyro: raw sensor_gyro if it is logged fast enough,
  else vehicle_angular_velocity (filtered: the gyro filters of the parameters are applied to the model as well, the
  same mirror as INDI, so the delay found is the delay INDI sees).
- fit: per axis acc = a * torque / J + b by least squares, grid over d and tau_up (tau_down = ratio * tau_up),
  then tau_down separately. a is the control effectiveness ratio measured / model (1 = KF, geometry and J
  consistent; a = 0.8: the motors produce 20 % less angular acceleration than INDI assumes, e.g. KF too large or
  J too small: INDI uses J / a for the same result).
d is the value for MC_INDI_ACT_DLY (0 = the model timing of INDI without delay; negative not possible).
Rates: the log needs the rate loop topics at full rate (SDLOG_PROFILE high rate, or indi_sim config/logger_topics.txt).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pyulog import ULog  # noqa: E402
from scipy import signal as sps  # noqa: E402

from measure_delay import fit  # noqa: E402  (scale + offset least squares, residual ratio)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
H = 0.0005  # motor model integration step [s]
AXES = ("roll", "pitch", "yaw")

PARAM_DEFAULTS = {
    "MC_INDI_KF": 8.54858e-06, "MC_INDI_KM": 0.016, "MC_INDI_WMIN": 150.0, "MC_INDI_WMAX": 1000.0,
    "MC_INDI_IR": 0.0, "MC_INDI_JXX": 0.02389, "MC_INDI_JYY": 0.02389, "MC_INDI_JZZ": 0.044,
    "MC_INDI_V_NOM": 0.0, "MC_INDI_TAU_M": 0.016, "MC_INDI_TAU_MD": 0.032, "MC_INDI_ACT_DLY": 0.0,
    "THR_MDL_FAC": 0.0, "IMU_GYRO_CUTOFF": 0.0, "IMU_GYRO_NF0_FRQ": 0.0, "IMU_GYRO_NF0_BW": 20.0,
    "IMU_GYRO_NF1_FRQ": 0.0, "IMU_GYRO_NF1_BW": 20.0, "CA_ROTOR_COUNT": 0,
}


def topic(ulog, name, multi_id=0):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == multi_id:
            return d.data
    return None


def rate_hz(t_us):
    dt = np.diff(t_us.astype(np.int64))
    dt = dt[dt > 0]
    return 1e6 / np.median(dt) if len(dt) else 0.0


class Model:
    """INDI motor / torque model with the parameters of the log"""

    def __init__(self, p):
        self.p = p
        n = int(p["CA_ROTOR_COUNT"])
        if n <= 0:
            sys.exit("CA_ROTOR_COUNT missing in the log (use --param)")
        self.n = n
        pos = np.array([[p.get(f"CA_ROTOR{i}_P{a}", 0.0) for a in "XYZ"] for i in range(n)])
        axis = np.array([[p.get(f"CA_ROTOR{i}_A{a}", (0.0, 0.0, -1.0)["XYZ".index(a)]) for a in "XYZ"]
                         for i in range(n)])
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        direction = np.sign([p.get(f"CA_ROTOR{i}_KM", 0.05) for i in range(n)])
        # physical torque per Newton of rotor thrust: arm x axis - km dir axis (indi_rate_control rotorMoment)
        self.moment = np.cross(pos, axis) - p["MC_INDI_KM"] * direction[:, None] * axis   # (n, 3)
        self.inertia_moment = -p["MC_INDI_IR"] * direction[:, None] * axis               # per dw/dt
        self.J = np.array([p["MC_INDI_JXX"], p["MC_INDI_JYY"], p["MC_INDI_JZZ"]])

    def speed_command(self, u, vscale):
        """rotor speed command [rad/s], u (n, N) actuator controls (NaN / < 0: stopped)"""
        a = self.p["THR_MDL_FAC"]
        stopped = ~np.isfinite(u) | (u < -1e-6)
        s = np.clip(np.nan_to_num(u), 0, 1)
        if 0 < a <= 1:
            b = 1 - a
            s = np.where(s > 0, -b / (2 * a) + np.sqrt(b * b / (4 * a * a) + s / a), 0.0)
        w = (self.p["MC_INDI_WMIN"] + (self.p["MC_INDI_WMAX"] - self.p["MC_INDI_WMIN"]) * s) * vscale
        return np.where(stopped, 0.0, w)

    def torque(self, w_cmd, tau_up, tau_down):
        """rotor speeds by the first order model on the H grid, returns torque (3, N) and rotor speeds"""
        a_up = 1 - np.exp(-H / tau_up)
        a_down = 1 - np.exp(-H / tau_down)
        w = np.empty_like(w_cmd)
        w[:, 0] = w_cmd[:, 0]
        for k in range(1, w_cmd.shape[1]):
            diff = w_cmd[:, k - 1] - w[:, k - 1]
            w[:, k] = w[:, k - 1] + np.where(diff > 0, a_up, a_down) * diff
        thrust = self.p["MC_INDI_KF"] * w ** 2
        tau = self.moment.T @ thrust
        if self.p["MC_INDI_IR"] > 0:
            w_dot = np.gradient(w, H, axis=1)
            tau = tau + self.inertia_moment.T @ w_dot
        return tau, w


class GyroMirror:
    """IMU_GYRO_NF0 / NF1 / CUTOFF applied to a series at the measurement rate (like the INDI torque mirror)"""

    def __init__(self, p, fs):
        self.sos = []
        for f, bw in ((p["IMU_GYRO_NF0_FRQ"], p["IMU_GYRO_NF0_BW"]), (p["IMU_GYRO_NF1_FRQ"], p["IMU_GYRO_NF1_BW"])):
            if 0 < f < fs / 2:
                b, a = sps.iirnotch(f, f / max(bw, 1e-3), fs)
                self.sos.append(sps.tf2sos(b, a))
        fc = p["IMU_GYRO_CUTOFF"]
        if 0 < fc < fs / 2:
            self.sos.append(sps.butter(2, fc, fs=fs, output="sos"))
        self.active = bool(self.sos)

    def apply(self, x):
        for sos in self.sos:
            x = sps.sosfilt(sos, x, zi=sps.sosfilt_zi(sos) * x[0])[0]
        return x


def load(args):
    ulog = ULog(args.log)
    p = dict(PARAM_DEFAULTS)
    p.update({k: float(v) for k, v in ulog.initial_parameters.items()})
    for item in args.param:
        k, v = item.split("=")
        p[k] = float(v)

    mot = topic(ulog, "actuator_motors")
    if mot is None:
        sys.exit("actuator_motors not logged")

    gyro_name = args.gyro
    raw = topic(ulog, "sensor_gyro")
    if gyro_name == "auto":
        gyro_name = "sensor_gyro" if raw is not None and rate_hz(raw["timestamp_sample"]) >= 200 \
            else "vehicle_angular_velocity"
    g = topic(ulog, gyro_name)
    if g is None:
        sys.exit(f"{gyro_name} not logged")
    keys = ("x", "y", "z") if gyro_name == "sensor_gyro" else ("xyz[0]", "xyz[1]", "xyz[2]")
    t_g = g["timestamp_sample"].astype(np.int64)
    order = np.argsort(t_g)
    t_g = t_g[order]
    rate = np.vstack([g[k][order] for k in keys])
    keep = np.concatenate([[True], np.diff(t_g) > 0])
    t_g, rate = t_g[keep], rate[:, keep]

    t_m = mot["timestamp_sample"].astype(np.int64)
    n_rot = int(p["CA_ROTOR_COUNT"])
    u = np.vstack([mot[f"control[{i}]"] for i in range(n_rot)])

    bat = topic(ulog, "battery_status")
    land = topic(ulog, "vehicle_land_detected")
    return ulog, p, gyro_name, t_g, rate, t_m, u, bat, land


AUTOTUNE_PHASES = {3: "roll", 6: "pitch", 9: "yaw"}  # autotune_attitude_control_status STATE_ROLL / PITCH / YAW


def autotune_windows(ulog):
    """[(t0, t1, name)] of the mc_autotune excitation phases, empty if not logged"""
    st = topic(ulog, "autotune_attitude_control_status")
    if st is None:
        return []
    t = st["timestamp"].astype(np.int64)
    state = st["state"].astype(int)
    out = []
    i = 0
    while i < len(state):
        j = i
        while j + 1 < len(state) and state[j + 1] == state[i]:
            j += 1
        if state[i] in AUTOTUNE_PHASES:
            t_end = t[j + 1] if j + 1 < len(t) else t[j]
            if t_end - t[i] > 1_000_000:
                out.append((int(t[i]), int(t_end), AUTOTUNE_PHASES[state[i]]))
        i = j + 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log")
    parser.add_argument("--window", nargs=2, type=float, metavar=("T0", "T1"),
                        help="time window [s since log start], default: in the air minus 2 s at each end")
    parser.add_argument("--gyro", choices=("auto", "sensor_gyro", "vehicle_angular_velocity"), default="auto")
    parser.add_argument("--no-voltage", action="store_true", help="no battery voltage scale in the motor model")
    parser.add_argument("--excitation", choices=("auto", "air", "autotune"), default="auto",
                        help="samples used: autotune = the mc_autotune roll / pitch / yaw phases, air = in the air minus "
                        "2 s at each end, auto = autotune phases if logged else air (--window overrides)")
    parser.add_argument("--fix-delay-ms", type=float,
                        help="transport delay measured separately (bench): fit only tau_up / tau_down at this delay")
    parser.add_argument("--max-delay-ms", type=float, default=20.0)
    parser.add_argument("--param", action="append", default=[], help="override a parameter, NAME=VALUE")
    parser.add_argument("--inject-delay-ms", type=float, default=0.0,
                        help="validation: pretend the allocation was applied this much earlier (adds a known delay)")
    parser.add_argument("--out", help="output name (default: log name + _actid)")
    args = parser.parse_args()

    ulog, p, gyro_name, t_g, rate, t_m, u, bat, land = load(args)
    model = Model(p)
    t_m = t_m - int(args.inject_delay_ms * 1e3)
    fs = rate_hz(t_g)
    loop_hz = rate_hz(t_m)
    print(f"gyro: {gyro_name} {fs:.0f} Hz, actuator_motors {loop_hz:.0f} Hz, {model.n} rotors")
    if fs < 150 or loop_hz < 150:
        print("WARNING: topics logged below 150 Hz, the delay and the motor time constant cannot be resolved; "
              "log at full rate (SDLOG_PROFILE high rate)")

    t_start = ulog.start_timestamp
    windows = []
    excitation = "window" if args.window else args.excitation
    if not args.window and args.excitation in ("auto", "autotune"):
        windows = autotune_windows(ulog)
        if windows:
            excitation = "autotune"
        elif args.excitation == "autotune":
            sys.exit("no mc_autotune excitation phase in the log (autotune_attitude_control_status)")
        else:
            excitation = "air"
    if args.window:
        t0, t1 = (int(t_start + x * 1e6) for x in args.window)
    elif windows:
        t0, t1 = windows[0][0], windows[-1][1]
        for w0, w1, name in windows:
            print(f"autotune {name} excitation {(w0 - t_start) * 1e-6:.1f} .. {(w1 - t_start) * 1e-6:.1f} s")
    else:
        if land is None:
            sys.exit("vehicle_land_detected not logged, give --window")
        air = ~land["landed"].astype(bool)
        t_l = land["timestamp"].astype(np.int64)
        if not air.any():
            sys.exit("never in the air")
        i0 = np.flatnonzero(air)[0]
        i1 = np.flatnonzero(air)[-1]
        t0 = t_l[i0] + 2_000_000
        t1 = (t_l[i1 + 1] if i1 + 1 < len(t_l) else t_l[-1]) - 2_000_000
    t0 = max(t0, t_m[0] + 100_000, t_g[0])
    t1 = min(t1, t_m[-1], t_g[-1])
    if t1 - t0 < 2_000_000:
        sys.exit("less than 2 s of data in the window")
    print(f"window {(t0 - t_start) * 1e-6:.1f} .. {(t1 - t_start) * 1e-6:.1f} s")

    # fine grid, starting before the window by the longest delay plus motor settling
    pre = int((args.max_delay_ms * 1e-3 + 0.3) * 1e6)
    grid = np.arange(t0 - pre, t1 + int(H * 1e6), int(H * 1e6))

    # battery voltage scale
    vscale = np.ones(len(grid))
    voltage_info = "not used"
    if not p["MC_INDI_V_NOM"] > 0:
        voltage_info = "MC_INDI_V_NOM not set, not used"
    elif bat is not None and not args.no_voltage:
        v = bat["voltage_v"]
        ok = bat["connected"].astype(bool) & np.isfinite(v) & (v > 0.5 * p["MC_INDI_V_NOM"]) \
            & (v < 1.5 * p["MC_INDI_V_NOM"])
        if ok.sum() > 2:
            vscale = np.interp(grid, bat["timestamp"][ok].astype(np.int64), v[ok]) / p["MC_INDI_V_NOM"]
            voltage_info = f"V/V_NOM {vscale.min():.3f} .. {vscale.max():.3f} (V_NOM {p['MC_INDI_V_NOM']:.2f} V)"
        else:
            voltage_info = "battery_status invalid for MC_INDI_V_NOM, not used"
    print(f"battery voltage scale: {voltage_info}")

    # gyro samples in the window, measured acceleration over [k, k+1]
    sel = (t_g >= t0) & (t_g <= t1)
    tg = t_g[sel]
    acc = np.diff(rate[:, sel], axis=1) / (np.diff(tg) * 1e-6)
    # index of each gyro sample on the fine grid
    idx = np.searchsorted(grid, tg)
    # samples used by the fit: all of [t0, t1], or the excitation phases only
    use = np.ones(len(tg) - 1, bool)
    if windows:
        use[:] = False
        for w0, w1, _ in windows:
            use |= (tg[:-1] >= w0) & (tg[1:] <= w1)
    mirror = GyroMirror(p, fs) if gyro_name == "vehicle_angular_velocity" else None
    if mirror is not None and mirror.active:
        print("gyro filters mirrored on the model (vehicle_angular_velocity): "
              f"cutoff {p['IMU_GYRO_CUTOFF']:.0f} Hz, NF0 {p['IMU_GYRO_NF0_FRQ']:.0f} Hz, NF1 {p['IMU_GYRO_NF1_FRQ']:.0f} Hz")

    # zero order hold of the allocation applied from timestamp_sample (delay 0)
    k_zoh = np.searchsorted(t_m, grid, side="right") - 1
    u_grid = u[:, np.clip(k_zoh, 0, u.shape[1] - 1)]
    cache = {}

    def predict(delay_s, tau_up, tau_down, voltage=True):
        """model angular acceleration [rad/s^2] on the gyro intervals, (3, K)"""
        # the motor model is time invariant (the voltage scale changes slowly): simulate once per time constant
        # and shift the torque by the delay
        key = (round(tau_up, 6), round(tau_down, 6), voltage)
        if key not in cache:
            w_cmd = model.speed_command(u_grid, vscale if voltage else 1.0)
            cache[key] = model.torque(w_cmd, tau_up, tau_down)[0]
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        tau = cache[key]
        n = int(round(delay_s / H))
        if n > 0:
            tau = np.hstack([np.repeat(tau[:, :1], n, axis=1), tau[:, :-n]])
        csum = np.cumsum(tau, axis=1)
        mean = (csum[:, idx[1:]] - csum[:, idx[:-1]]) / np.maximum(idx[1:] - idx[:-1], 1)
        if mirror is not None and mirror.active:
            mean = np.vstack([mirror.apply(m) for m in mean])
        return mean / model.J[:, None]

    def score(pred, axes=(0, 1)):
        r = [fit(pred[a][use], acc[a][use]) for a in axes]
        return float(np.mean([x[0] for x in r])), [x[1] for x in r]

    # excitation check
    exc = predict(0.0, p["MC_INDI_TAU_M"], p["MC_INDI_TAU_MD"])
    exc = exc[:, use]
    print("model acceleration std [rad/s^2]: " + ", ".join(f"{AXES[a]} {exc[a].std():.1f}" for a in range(3))
          + f"  (std over the {use.sum() / fs:.0f} s used, including hover)")
    if max(exc[0].std(), exc[1].std()) < 0.3:
        print("WARNING: little roll / pitch excitation, fly doublets (attitude +-5..10 deg) or rate steps")

    # 1. delay x tau_up grid, tau_down = ratio of the parameters (roll / pitch)
    ratio = p["MC_INDI_TAU_MD"] / p["MC_INDI_TAU_M"] if p["MC_INDI_TAU_M"] > 0 else 2.0
    delays = np.arange(0.0, args.max_delay_ms + 1e-9, 1.0) * 1e-3
    taus = np.arange(0.006, 0.0805, 0.004)
    grid_res = np.zeros((len(delays), len(taus)))
    for i, d in enumerate(delays):
        for j, tu in enumerate(taus):
            grid_res[i, j] = score(predict(d, tu, ratio * tu))[0]
    i_best, j_best = np.unravel_index(np.argmin(grid_res), grid_res.shape)

    if args.fix_delay_ms is not None:
        # delay from the bench: only the time constants (the grid above stays for the plot)
        d_best = args.fix_delay_ms * 1e-3
        j_best = int(np.argmin([score(predict(d_best, tu, ratio * tu))[0] for tu in taus]))
        print(f"delay fixed at {args.fix_delay_ms:.2f} ms (--fix-delay-ms), the free fit gives "
              f"{delays[i_best] * 1e3:.0f} ms (1 ms grid)")
    else:
        # refine the delay (H = 0.5 ms) around the best, then tau_down separately
        d_fine = np.arange(max(delays[i_best] - 1e-3, 0), delays[i_best] + 1.0001e-3, H)
        res_fine = [score(predict(d, taus[j_best], ratio * taus[j_best]))[0] for d in d_fine]
        d_best = float(d_fine[int(np.argmin(res_fine))])
    tau_up_fine = np.arange(max(taus[j_best] - 0.004, 0.003), taus[j_best] + 0.0041, 0.002)
    taus_down = np.arange(0.006, 0.1205, 0.006)
    ud = np.array([[score(predict(d_best, tu, td))[0] for td in taus_down] for tu in tau_up_fine])
    ju, kd = np.unravel_index(np.argmin(ud), ud.shape)
    tau_up, tau_down = float(tau_up_fine[ju]), float(taus_down[kd])

    best = predict(d_best, tau_up, tau_down)
    res_rp, scale_rp = score(best)
    res_y, scale_y = score(best, axes=(2,))
    res_param, _ = score(predict(p["MC_INDI_ACT_DLY"] * 1e-3, p["MC_INDI_TAU_M"], p["MC_INDI_TAU_MD"]))
    # delay resolution: delays whose residual (best tau_up of each delay) is within 10 % of the minimum. Doublets
    # give a flat valley (delay and tau_up trade off), a chirp a narrow one
    curve = grid_res.min(axis=1)
    within = delays[curve <= 1.1 * curve.min()]
    delay_interval = (float(within.min()), float(within.max()))
    res_novolt = score(predict(d_best, tau_up, tau_down, voltage=False))[0] if voltage_info.startswith("V/V") else None

    result = {
        "log": Path(args.log).stem,
        "gyro_topic": gyro_name, "gyro_rate_hz": fs, "loop_rate_hz": loop_hz,
        "window_s": [(t0 - t_start) * 1e-6, (t1 - t_start) * 1e-6],
        "excitation": excitation,
        "excitation_windows_s": [[(w0 - t_start) * 1e-6, (w1 - t_start) * 1e-6, n] for w0, w1, n in windows],
        "delay_fixed": args.fix_delay_ms is not None,
        "transport_delay_ms": d_best * 1e3,
        "transport_delay_loop_cycles": d_best * loop_hz,
        "delay_interval_10pct_ms": [delay_interval[0] * 1e3, delay_interval[1] * 1e3],
        "tau_up_s": tau_up, "tau_down_s": tau_down,
        "residual_ratio_roll_pitch": res_rp,
        "residual_ratio_at_params": res_param,
        "residual_ratio_without_voltage_scale": res_novolt,
        "effectiveness_ratio": {"roll": scale_rp[0], "pitch": scale_rp[1], "yaw": scale_y[0]},
        "yaw_residual_ratio": res_y,
        "residual_vs_delay_ms_at_best_tau": {f"{d * 1e3:.0f}": float(grid_res[i, j_best]) for i, d in enumerate(delays)},
        "params_used": {k: p[k] for k in sorted(PARAM_DEFAULTS) if k in p},
        "suggested": {
            "MC_INDI_ACT_DLY": round(d_best * 1e3, 1),
            "MC_INDI_TAU_M": round(tau_up, 4),
            "MC_INDI_TAU_MD": round(tau_down, 4),
        },
        "voltage": voltage_info,
    }
    for a, name in enumerate(("MC_INDI_JXX", "MC_INDI_JYY", "MC_INDI_JZZ")):
        s = (scale_rp + scale_y)[a]
        result["suggested"][f"{name}_equivalent"] = round(model.J[a] / s, 5) if s > 0 else None

    print(json.dumps({k: v for k, v in result.items() if k not in ("params_used", "residual_vs_delay_ms_at_best_tau")},
                     indent=2))
    eff = result["effectiveness_ratio"]
    # an axis without excitation fits noise: its ratio shrinks towards 0 and says nothing
    low = [AXES[a] for a in range(3) if exc[a].std() < 0.5]
    result["low_excitation_axes"] = low
    if low:
        print(f"low excitation (model acceleration std < 0.5 rad/s^2), ratio not meaningful: {', '.join(low)}")
    warn = [a for a in ("roll", "pitch") if a not in low and not 0.8 <= eff[a] <= 1.25]
    print("control effectiveness roll / pitch: " + ("OK (within -20 / +25 %)" if not warn else
          f"CHECK {', '.join(warn)}: KF, geometry (CA_ROTOR*) or J differ from the airframe"))
    width = (delay_interval[1] - delay_interval[0]) * 1e3
    print(f"delay resolution: residual within 10 % of the minimum for {delay_interval[0] * 1e3:.0f} .. "
          f"{delay_interval[1] * 1e3:.0f} ms" + ("" if width <= 3 else
          "  -> delay poorly defined: excite wider band (chirp) or measure it on the bench (--fix-delay-ms)"))
    if res_rp > 0.5:
        print("WARNING: residual ratio > 0.5, the fit explains less than half of the acceleration variance "
              "(little excitation, vibration, or a model error): do not use the numbers")

    if args.inject_delay_ms:
        result["injected_delay_ms"] = args.inject_delay_ms
    RESULTS_DIR.mkdir(exist_ok=True)
    out = args.out or f"{result['log']}_actid"
    (RESULTS_DIR / f"{out}.json").write_text(json.dumps(result, indent=2))

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
    for i in range(0, len(delays), max(1, len(delays) // 8)):
        axs[0].plot(taus * 1e3, grid_res[i], label=f"d={delays[i] * 1e3:.0f} ms")
    axs[0].set_xlabel("tau_up [ms] (tau_down = %.1f tau_up)" % ratio)
    axs[0].set_ylabel("residual / variance (roll, pitch)")
    axs[0].legend(fontsize=7)
    axs[1].plot(delays * 1e3, grid_res[:, j_best], "o-")
    axs[1].set_xlabel("transport delay [ms]")
    axs[1].set_title(f"best d = {d_best * 1e3:.2f} ms, tau {tau_up * 1e3:.0f} / {tau_down * 1e3:.0f} ms")
    tt = (tg[:-1] - t_start) * 1e-6
    k_peak = int(np.argmax(np.abs(best[0]) * use))
    seg = slice(max(k_peak - int(1.5 * fs), 0), min(k_peak + int(1.5 * fs), len(tt)))
    axs[2].plot(tt[seg], acc[0][seg], lw=0.7, label="measured")
    axs[2].plot(tt[seg], best[0][seg] * scale_rp[0], lw=0.9, label="model x effectiveness ratio")
    axs[2].set_xlabel("time [s]")
    axs[2].set_ylabel("roll acceleration [rad/s^2]")
    axs[2].legend(fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{out}.png", dpi=90)
    print(RESULTS_DIR / f"{out}.json")


if __name__ == "__main__":
    main()

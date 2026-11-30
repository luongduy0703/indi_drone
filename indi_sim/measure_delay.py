#!/usr/bin/env python3
"""Actuator -> angular acceleration delay identification from a flight ULog (e.g. roll doublets).

    python3 measure_delay.py logs/indi_doublet_*.ulg

Measured: angular acceleration from the raw gz IMU (sensor_gyro, 250 Hz, no PX4 filtering). The
groundtruth angular velocity of gz_bridge is not usable: Euler angle difference of the 50 Hz pose.
Model: actuator_motors (allocated at gyro sample k) -> transport delay d samples -> first order
motor (tau_up, tau_down = 2 tau_up as in the x500 SDF) -> torque from the x500 SDF constants.
d = 0 is what the INDI motor model assumes (the allocation of sample k acts from t_k on).

1. cross-correlation of the commanded torque (no motor model) with the measured acceleration
2. least squares fit over (d, tau_up), the scale factor absorbs inertia / thrust coefficient errors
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
DT = 0.004

# x500: Tools/simulation/gz/models/x500/model.sdf, airframe 4001_gz_x500 (FRD positions)
KF = 8.54858e-06
W_MIN, W_MAX = 150.0, 1000.0
POS_X = np.array([0.174, -0.174, 0.174, -0.174])
POS_Y = np.array([0.174, -0.174, -0.174, 0.174])
INERTIA = np.array([0.02389, 0.02389])
# yaw: drag torque km * T and rotor inertia reaction I_r * dw/dt, spin direction sign(CA_ROTORn_KM)
KM = 0.016
J_ZZ = 0.044
ROTOR_DIR = np.array([1.0, 1.0, -1.0, -1.0])
# rotor_n link izz 2.6499e-05 / rotorVelocitySlowdownSim 10 (the joint spins 10x slower than the modelled rotor)
I_ROTOR_SDF = 2.649858234714004e-05 / 10


def topic(ulog, name):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == 0:
            return d.data
    raise KeyError(name)


def to_grid(t_us, t0_us):
    return np.round((t_us.astype(np.int64) - t0_us) / (DT * 1e6)).astype(int)


def rotor_speeds(u, delay, tau_up, tau_down):
    n = u.shape[1]
    u_applied = np.empty_like(u)
    u_applied[:, delay:] = u[:, :n - delay] if delay > 0 else u
    u_applied[:, :delay] = u[:, :1]
    w_cmd = W_MIN + (W_MAX - W_MIN) * np.clip(u_applied, 0, 1)
    a_up = 1 - np.exp(-DT / tau_up)
    a_down = 1 - np.exp(-DT / tau_down)
    w = np.empty_like(w_cmd)
    w[:, 0] = w_cmd[:, 0]
    for k in range(1, n):
        diff = w_cmd[:, k - 1] - w[:, k - 1]
        w[:, k] = w[:, k - 1] + np.where(diff > 0, a_up, a_down) * diff
    return w


def yaw_fit(u, acc_z, valid, delay, tau_up, tau_down):
    """acc_z = a * drag torque / Jzz + b * sum(dir dw/dt) / Jzz + c: a = drag effectiveness ratio, b = I_r [kg m^2]"""
    w = rotor_speeds(u, delay, tau_up, tau_down)
    drag = (KM * KF * ROTOR_DIR[:, None] * w ** 2).sum(0)
    drag_mean = 0.5 * (drag[:-1] + drag[1:])            # mean over [k, k+1]
    w_dot = (ROTOR_DIR[:, None] * np.diff(w, axis=1)).sum(0) / DT  # mean over [k, k+1]
    y = acc_z[valid]
    var = np.sum((y - y.mean()) ** 2)
    out = {}
    a1 = np.vstack([drag_mean[valid] / J_ZZ, np.ones(valid.sum())]).T
    c1, *_ = np.linalg.lstsq(a1, y, rcond=None)
    out["drag_only"] = {"drag_scale": float(c1[0]), "residual_ratio": float(np.sum((y - a1 @ c1) ** 2) / var)}
    a2 = np.vstack([drag_mean[valid] / J_ZZ, w_dot[valid] / J_ZZ, np.ones(valid.sum())]).T
    c2, *_ = np.linalg.lstsq(a2, y, rcond=None)
    out["drag_and_rotor_inertia"] = {"drag_scale": float(c2[0]), "rotor_inertia": float(c2[1]),
                                     "residual_ratio": float(np.sum((y - a2 @ c2) ** 2) / var)}
    pred = drag_mean / J_ZZ + I_ROTOR_SDF * w_dot / J_ZZ
    c3, *_ = np.linalg.lstsq(np.vstack([pred[valid], np.ones(valid.sum())]).T, y, rcond=None)
    out["model_sdf_rotor_inertia"] = {"rotor_inertia": I_ROTOR_SDF, "scale": float(c3[0])}
    return out


def motor_torque(u, delay, tau_up, tau_down=None):
    """roll / pitch torque [Nm] at every grid sample k, u (4, N) in actuator units (tau_down default 2 tau_up)"""
    n = u.shape[1]
    u_applied = np.empty_like(u)
    u_applied[:, delay:] = u[:, :n - delay] if delay > 0 else u
    u_applied[:, :delay] = u[:, :1]
    w_cmd = W_MIN + (W_MAX - W_MIN) * np.clip(u_applied, 0, 1)
    a_up = 1 - np.exp(-DT / tau_up)
    a_down = 1 - np.exp(-DT / (tau_down if tau_down is not None else 2 * tau_up))
    w = np.empty_like(w_cmd)
    w[:, 0] = w_cmd[:, 0]
    for k in range(1, n):
        diff = w_cmd[:, k - 1] - w[:, k - 1]  # command of the interval [k-1, k]
        w[:, k] = w[:, k - 1] + np.where(diff > 0, a_up, a_down) * diff
    thrust = KF * w ** 2
    return np.vstack([-(POS_Y[:, None] * thrust).sum(0), (POS_X[:, None] * thrust).sum(0)])


def fit(pred, meas):
    """scale + offset least squares, returns (residual ratio, scale)"""
    a = np.vstack([pred, np.ones_like(pred)]).T
    coef, *_ = np.linalg.lstsq(a, meas, rcond=None)
    res = meas - a @ coef
    return float(np.sum(res ** 2) / np.sum((meas - meas.mean()) ** 2)), float(coef[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log")
    parser.add_argument("--max-delay", type=int, default=6)
    parser.add_argument("--yaw-delay", type=int, default=0, help="transport delay of the yaw fit [samples]")
    parser.add_argument("--tau-up", type=float, default=0.016, help="motor model of the yaw fit [s]")
    parser.add_argument("--tau-down", type=float, default=0.032, help="motor model of the yaw fit [s]")
    args = parser.parse_args()

    ulog = ULog(args.log)
    mot = topic(ulog, "actuator_motors")
    gyro = topic(ulog, "sensor_gyro")
    land = topic(ulog, "vehicle_land_detected")

    t0 = int(mot["timestamp_sample"][0])
    km = to_grid(mot["timestamp_sample"], t0)
    kg = to_grid(gyro["timestamp_sample"], t0)
    n = int(min(km.max(), kg.max())) + 1

    u = np.full((4, n), np.nan)
    for i in range(4):
        u[i, km[km < n]] = mot[f"control[{i}]"][km < n]
    rate = np.full((2, n), np.nan)
    rate[0, kg[kg < n]] = gyro["x"][kg < n]
    rate[1, kg[kg < n]] = gyro["y"][kg < n]
    rate_z = np.full(n, np.nan)
    rate_z[kg[kg < n]] = gyro["z"][kg < n]

    # in air only (motors far from idle, no ground contact)
    t_land = to_grid(land["timestamp"], t0)
    landed = np.ones(n, dtype=bool)
    for k0, k1, flag in zip(t_land, list(t_land[1:]) + [n], land["landed"]):
        landed[max(k0, 0):max(min(k1, n), 0)] = bool(flag)

    # measured mean acceleration over [k, k+1]
    acc = np.diff(rate, axis=1) / DT
    acc_z = np.diff(rate_z) / DT
    valid = (~landed[:-1]) & np.all(np.isfinite(u[:, :-1]), axis=0) & np.all(np.isfinite(acc), axis=0) \
        & np.isfinite(acc_z)
    for i in range(4):
        u[i] = np.where(np.isfinite(u[i]), u[i], 0.0)
    # skip 2 s after takeoff and before landing
    idx = np.flatnonzero(valid)
    valid[: idx[0] + 500] = False
    valid[max(idx[-1] - 500, 0):] = False
    print(f"samples used: {valid.sum()} ({valid.sum() * DT:.1f} s in air)")

    # 1. cross-correlation, commanded torque without motor model
    tau_cmd = motor_torque(u, 0, 1e-6)
    xc = {}
    for ax in range(2):
        x = tau_cmd[ax, :-1][valid] / INERTIA[ax]
        y = acc[ax][valid]
        x, y = x - x.mean(), y - y.mean()
        lags = np.arange(0, 15)
        c = [np.dot(x[: len(x) - lag], y[lag:]) / np.sqrt(np.dot(x, x) * np.dot(y, y)) for lag in lags]
        xc[ax] = (lags, np.array(c))
    lag_peak = {ax: int(xc[ax][0][np.argmax(xc[ax][1])]) for ax in range(2)}
    print(f"cross-correlation peak lag (command -> acceleration, includes motor lag): "
          f"roll {lag_peak[0]} samples, pitch {lag_peak[1]} samples ({DT * 1e3:.0f} ms/sample)")

    # 2. model fit over transport delay and motor time constant
    taus = np.arange(0.006, 0.0405, 0.0025)
    grid = np.zeros((args.max_delay + 1, len(taus)))
    scales = np.zeros_like(grid)
    for d in range(args.max_delay + 1):
        for j, tau in enumerate(taus):
            tau_model = motor_torque(u, d, tau)
            # mean torque over [k, k+1] (trapezoid) vs mean acceleration over the interval
            pred = 0.5 * (tau_model[:, :-1] + tau_model[:, 1:]) / INERTIA[:, None]
            r = [fit(pred[ax][valid], acc[ax][valid]) for ax in range(2)]
            grid[d, j] = np.mean([x[0] for x in r])
            scales[d, j] = np.mean([x[1] for x in r])

    d_best, j_best = np.unravel_index(np.argmin(grid), grid.shape)

    # 3. separate up / down time constants at the best transport delay
    taus_down = np.arange(0.006, 0.0605, 0.0025)
    grid_ud = np.zeros((len(taus), len(taus_down)))
    for j, tau_u in enumerate(taus):
        for k, tau_d in enumerate(taus_down):
            tau_model = motor_torque(u, int(d_best), tau_u, tau_d)
            pred = 0.5 * (tau_model[:, :-1] + tau_model[:, 1:]) / INERTIA[:, None]
            grid_ud[j, k] = np.mean([fit(pred[ax][valid], acc[ax][valid])[0] for ax in range(2)])
    ju, kd = np.unravel_index(np.argmin(grid_ud), grid_ud.shape)
    result = {
        "log": Path(args.log).stem,
        "best_transport_delay_samples": int(d_best),
        "best_transport_delay_ms": float(d_best * DT * 1e3),
        "best_tau_up_s": float(taus[j_best]),
        "residual_ratio": float(grid[d_best, j_best]),
        "separate_fit_tau_up_s": float(taus[ju]),
        "separate_fit_tau_down_s": float(taus_down[kd]),
        "separate_fit_residual_ratio": float(grid_ud[ju, kd]),
        "separate_fit_residual_at_tau_down_2x": float(grid[d_best, j_best]),
        "scale_factor": float(scales[d_best, j_best]),
        "residual_vs_delay_at_best_tau": {int(d): float(grid[d, j_best]) for d in range(args.max_delay + 1)},
        "best_tau_vs_delay": {int(d): float(taus[np.argmin(grid[d])]) for d in range(args.max_delay + 1)},
        "residual_at_sdf_tau_0.0125": {int(d): float(grid[d, np.argmin(np.abs(taus - 0.0125))])
                                        for d in range(args.max_delay + 1)},
        "xcorr_peak_lag_samples": lag_peak,
        "yaw": yaw_fit(u, acc_z, valid, args.yaw_delay, args.tau_up, args.tau_down),
    }
    print(json.dumps(result, indent=2))

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{result['log']}_delay.json").write_text(json.dumps(result, indent=2))

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax in range(2):
        axs[0].plot(xc[ax][0], xc[ax][1], "o-", label=("roll", "pitch")[ax])
    axs[0].set_xlabel("lag [samples of 4 ms]")
    axs[0].set_ylabel("normalized cross-correlation")
    axs[0].set_title("command torque vs measured acceleration")
    axs[0].legend()
    for d in range(args.max_delay + 1):
        axs[1].plot(taus * 1e3, grid[d], label=f"d={d}")
    axs[1].set_xlabel("motor tau_up [ms]")
    axs[1].set_ylabel("residual / variance")
    axs[1].set_title("model fit")
    axs[1].legend(fontsize=8)
    tau_model = motor_torque(u, int(d_best), taus[j_best])
    pred = 0.5 * (tau_model[0, :-1] + tau_model[0, 1:]) / INERTIA[0] * scales[d_best, j_best]
    k = np.flatnonzero(valid)
    seg = k[(k > k[0]) & (k < k[0] + 1500)]
    axs[2].plot(seg * DT, acc[0][seg], lw=0.7, label="measured (raw gyro)")
    axs[2].plot(seg * DT, pred[seg], lw=0.9, label=f"model d={d_best}, tau={taus[j_best] * 1e3:.1f} ms")
    axs[2].set_xlabel("time [s]")
    axs[2].set_ylabel("roll acceleration [rad/s^2]")
    axs[2].legend(fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out = RESULTS_DIR / f"{result['log']}_delay.png"
    fig.savefig(out, dpi=90)
    print(out)


if __name__ == "__main__":
    main()

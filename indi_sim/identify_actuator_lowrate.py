#!/usr/bin/env python3
"""identify_actuator.py for ULogs of the DEFAULT logging profile (SDLOG_PROFILE 1): ROUGH estimate only.

The default profile logs actuator_motors at 10 Hz and vehicle_angular_velocity at 50 Hz, too slow for
identify_actuator.py. This wrapper:
- rebuilds the motor commands from vehicle_torque_setpoint + vehicle_thrust_setpoint (50 Hz) with the allocation
  mix fitted (least squares) on the 10 Hz actuator_motors samples of the same rate loop step (same timestamp_sample),
- interpolates them linearly to 1 kHz (a 50 Hz zero order hold would add ~10 ms of apparent delay),
- uses the raw gyro of sensor_combined (~200 Hz, IMU_INTEG_RATE, no IMU_GYRO_* filters, so no filter mirror),
then runs the identify_actuator.py fit unchanged. Everything above ~10 Hz of the command is lost (50 Hz samples of
the setpoint), so the delay is only bounded and tau_up / tau_down have wide intervals: use the result to check the
control effectiveness ratio and the order of magnitude of tau, and replace it with a high rate log
(SDLOG_PROFILE with 'high rate' + 'system identification') before the INDI flight.

    python3 identify_actuator_lowrate.py logs/hw/log_847.ulg --params-file config/hw_f450_indi_initial.params \
        [--lowpass 8] [identify_actuator.py options]

--params-file: QGC .params file whose values replace the log parameters (the FC that wrote the log may not have the
  MC_INDI_* parameters or the real rotor geometry). --param NAME=VALUE still wins.
--lowpass HZ: causal 2nd order Butterworth on the raw gyro (the backward difference of a 200 Hz raw gyro is mostly
  vibration); the same filter is applied to the model (identify_actuator filter mirror via IMU_GYRO_CUTOFF), so the
  delay is not biased.
"""

import sys

import numpy as np

import identify_actuator as ia

UPSAMPLE_US = 1000
OPTS = {"params_file": None, "lowpass": 8.0}


def pop_option(name, cast):
    if name in sys.argv:
        i = sys.argv.index(name)
        OPTS[name[2:].replace("-", "_")] = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]


def read_params_file(path):
    out = {}
    for line in open(path):
        f = line.split("\t")
        if line.startswith("#") or len(f) < 4:
            continue
        out[f[2]] = float(f[3])
    return out


def load_lowrate(args):
    ulog = ia.ULog(args.log)
    p = dict(ia.PARAM_DEFAULTS)
    p.update({k: float(v) for k, v in ulog.initial_parameters.items()})
    if OPTS["params_file"]:
        p.update(read_params_file(OPTS["params_file"]))
    for item in args.param:
        k, v = item.split("=")
        p[k] = float(v)
    n_rot = int(p["CA_ROTOR_COUNT"])

    mot = ia.topic(ulog, "actuator_motors")
    trq = ia.topic(ulog, "vehicle_torque_setpoint")
    thr = ia.topic(ulog, "vehicle_thrust_setpoint")
    sc = ia.topic(ulog, "sensor_combined")
    if any(x is None for x in (mot, trq, thr, sc)):
        sys.exit("needs actuator_motors, vehicle_torque_setpoint, vehicle_thrust_setpoint, sensor_combined")

    # setpoints of the same rate loop step: torque and thrust share timestamp_sample
    t_s = trq["timestamp_sample"].astype(np.int64)
    k_thr = np.searchsorted(thr["timestamp_sample"].astype(np.int64), t_s)
    k_thr = np.clip(k_thr, 0, len(thr["timestamp_sample"]) - 1)
    same = thr["timestamp_sample"].astype(np.int64)[k_thr] == t_s
    t_s, k_thr = t_s[same], k_thr[same]
    x = np.vstack([trq["xyz[0]"][same], trq["xyz[1]"][same], trq["xyz[2]"][same], -thr["xyz[2]"][k_thr],
                   np.ones(same.sum())])                                     # (5, N): roll pitch yaw thrust 1

    # allocation mix from the 10 Hz actuator_motors of the same steps (unsaturated samples only)
    t_m = mot["timestamp_sample"].astype(np.int64)
    u_m = np.vstack([mot[f"control[{i}]"] for i in range(n_rot)])
    k = np.searchsorted(t_s, t_m)
    k = np.clip(k, 0, len(t_s) - 1)
    match = (t_s[k] == t_m) & np.all(np.isfinite(u_m), axis=0) & np.all((u_m > 0.02) & (u_m < 0.98), axis=0)
    if match.sum() < 50:
        sys.exit(f"only {match.sum()} actuator_motors samples matched to the setpoints")
    mix, *_ = np.linalg.lstsq(x[:, k[match]].T, u_m[:, match].T, rcond=None)  # (5, n)
    resid = u_m[:, match] - (x[:, k[match]].T @ mix).T
    print(f"allocation mix fitted on {match.sum()} matched samples, residual RMS {resid.std():.4f} "
          f"(u range {u_m[:, match].min():.2f} .. {u_m[:, match].max():.2f})")
    print("mix (rows roll pitch yaw thrust const):\n" + np.array2string(mix, precision=3, suppress_small=True))

    # motor commands at 50 Hz, linear interpolation to 1 kHz
    u50 = np.clip((x.T @ mix).T, 0, 1)
    t_up = np.arange(t_s[0], t_s[-1], UPSAMPLE_US)
    u = np.vstack([np.interp(t_up, t_s, u50[i]) for i in range(n_rot)])

    # raw gyro, mean rate over the integration interval (gyro_integral_dt) ending at timestamp
    t_g = sc["timestamp"].astype(np.int64) - sc["gyro_integral_dt"].astype(np.int64) // 2
    rate = np.vstack([sc[f"gyro_rad[{i}]"] for i in range(3)])
    keep = np.concatenate([[True], np.diff(t_g) > 0])
    t_g, rate = t_g[keep], rate[:, keep]
    gyro_name = "sensor_gyro"                     # raw gyro: identify_actuator applies no filter mirror
    if OPTS["lowpass"] > 0:
        fs = ia.rate_hz(t_g)
        sos = ia.sps.butter(2, OPTS["lowpass"], fs=fs, output="sos")
        rate = np.vstack([ia.sps.sosfilt(sos, r, zi=ia.sps.sosfilt_zi(sos) * r[0])[0] for r in rate])
        # same filter on the model: the mirror of identify_actuator (vehicle_angular_velocity path) with only the cutoff
        p.update({"IMU_GYRO_CUTOFF": OPTS["lowpass"], "IMU_GYRO_NF0_FRQ": 0.0, "IMU_GYRO_NF1_FRQ": 0.0})
        gyro_name = "vehicle_angular_velocity"
        print(f"raw gyro {fs:.0f} Hz low pass {OPTS['lowpass']:.1f} Hz, mirrored on the model")

    bat = ia.topic(ulog, "battery_status")
    land = ia.topic(ulog, "vehicle_land_detected")
    return ulog, p, gyro_name, t_g, rate, t_up, u, bat, land


ia.load = load_lowrate
if __name__ == "__main__":
    pop_option("--params-file", str)
    pop_option("--lowpass", float)
    if not any(a.startswith("--out") for a in sys.argv):
        sys.argv += ["--out", sys.argv[1].rsplit("/", 1)[-1].replace(".ulg", "") + "_lowrate_actid"]
    ia.main()

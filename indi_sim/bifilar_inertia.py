#!/usr/bin/env python3
"""Inertia of the F450 + arm from a bifilar (two wire) pendulum, compared with J(q) of the companion mass model
(aerial_manip_sim indi_arm_model: `fixed` composite + CoVip URDF). Hardware checklist: 3 poses (folded = arm.home
of config/f450_arm.yaml, neutral = all joints 0, extended = J2 +90 deg), 3 axes each, target error <= 10 %.

    python3 bifilar_inertia.py --template > bifilar.yaml      # measurement sheet to fill in
    python3 bifilar_inertia.py bifilar.yaml [--model-config ...indi_arm_model.yaml] [--out results/bifilar.json]
    python3 bifilar_inertia.py --selftest

Method (small angles, wires vertical and parallel, rotation axis = the midline between the wires):
    J_axis = m g D^2 T^2 / (16 pi^2 L)       m hung mass, D wire separation, L wire length, T period
  - the rig (bar, clamps) is hung alone first: its J from its own period; J_vehicle = J_total(m_vehicle + m_rig)
    - J_rig
  - the vehicle CoM must lie on the midline (balance it: hanging level with the wires equidistant from the CoM);
    a residual horizontal offset e is removed with the parallel axis theorem: J_com = J_axis - m e^2
  - roll / pitch: hang the vehicle with that body axis vertical; the arm servos must hold the pose under the
    sideways gravity load: record the joint angles actually measured (field q), the model is evaluated there
  - amplitude <= 10 deg (J error < 0.5 % from the wire geometry, see --selftest), count >= 20 cycles, 3 repetitions
  - the period comes from a stopwatch (cycles: n, time), from typed periods, or from the Pixhawk gyro in a ULog
    (ulog: path, t0, t1): zero crossings of the vertical body rate with hysteresis, linear interpolation

Relative uncertainty: u_J / J = sqrt((2 u_D / D)^2 + (2 u_T / T)^2 + (u_L / L)^2 + (u_m / m)^2), plus the rig.
Model comparison: the absolute error and the pose differences (J_extended - J_folded ...): the differences remove
the `fixed` composite and check the arm part of J(q) alone.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM.parent / "aerial_manip_ws" / "src" / "aerial_manip_sim"))

AXES = {"x": 0, "y": 1, "z": 2}
JOINTS = ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4")
G = 9.80665

TEMPLATE = """\
# Bifilar pendulum sheet (bifilar_inertia.py). Lengths m, masses kg, times s, joint angles deg (measured).
g: 9.80665
uncertainty: {wire_length: 0.005, separation: 0.002, mass: 0.005, period_rel: 0.002}
rig:
  wire_length: 1.500        # L, pivot to attachment, both wires equal
  separation: 0.300         # D, between the wires
  mass: 0.000               # bar + clamps + anything that swings with the vehicle
  periods: []               # rig alone, same wires (or cycles: {n: 20, time: ...}); empty and mass 0: no rig
measurements:
  - {pose: folded,   axis: z, q: [0, 30, -90, 0], mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: folded,   axis: x, q: [0, 30, -90, 0], mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: folded,   axis: y, q: [0, 30, -90, 0], mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: neutral,  axis: z, q: [0, 0, 0, 0],    mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: neutral,  axis: x, q: [0, 0, 0, 0],    mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: neutral,  axis: y, q: [0, 0, 0, 0],    mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: extended, axis: z, q: [0, 90, 0, 0],   mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: extended, axis: x, q: [0, 90, 0, 0],   mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
  - {pose: extended, axis: y, q: [0, 90, 0, 0],   mass: 0.000, com_offset: 0.0, cycles: {n: 20, time: 0.0}}
# per measurement instead of cycles: periods: [..] or ulog: {path: ..., t0: .., t1: ..} (Pixhawk on the vehicle)
"""


def bifilar_j(m, d, length, t, g=G):
    return m * g * d ** 2 * t ** 2 / (16 * np.pi ** 2 * length)


def period_from_gyro(t, w, hyst=0.3):
    """mean period from the zero crossings of the detrended rate: a crossing counts only after the rate has left
    the band +-hyst * amplitude since the last one (gyro noise makes many crossings per sample near zero), the
    crossing time is the linear interpolation of the last sign change before leaving the band"""
    w = w - np.mean(w)
    amp = np.percentile(np.abs(w), 95)
    band = hyst * amp
    tc = []
    state = 0          # sign of the last excursion beyond the band
    last_change = None
    for k in range(1, len(w)):
        if np.signbit(w[k]) != np.signbit(w[k - 1]):
            last_change = k
        s = 1 if w[k] > band else (-1 if w[k] < -band else 0)
        if s != 0 and s != state:
            if state != 0 and last_change is not None:
                i = last_change - 1
                tc.append(t[i] - w[i] * (t[i + 1] - t[i]) / (w[i + 1] - w[i]))
            state = s
    if len(tc) < 5:
        raise ValueError("fewer than 5 zero crossings")
    half = np.diff(tc)
    return 2 * float(np.mean(half)), 2 * float(np.std(half) / np.sqrt(len(half)))


def period_of(entry):
    """(period, its standard uncertainty or None)"""
    if entry.get("periods"):
        p = np.asarray(entry["periods"], float)
        return float(p.mean()), (float(p.std(ddof=1) / np.sqrt(len(p))) if len(p) > 1 else None)
    if entry.get("cycles") and entry["cycles"].get("time", 0) > 0:
        c = entry["cycles"]
        return float(c["time"]) / float(c["n"]), None
    if entry.get("ulog"):
        from pyulog import ULog
        u = entry["ulog"]
        d = ULog(u["path"], ["vehicle_angular_velocity"]).get_dataset("vehicle_angular_velocity").data
        tt = d["timestamp"] / 1e6
        m = (tt >= u["t0"]) & (tt <= u["t1"])
        return period_from_gyro(tt[m], d[f"xyz[{AXES[entry['axis']]}]"][m])
    return None, None


def model_inertia(cfg_path, q_deg):
    """mass and J about the CoM (body FRD) of the companion mass model at the joint angles q (deg); the same
    computation as aerial_manip_sim.indi_arm_model.MassModel.properties (that module needs px4_msgs)"""
    from aerial_manip_sim.arm_model import ArmModel, composite, rot_axis
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    arm = ArmModel(Path(cfg["urdf"]).expanduser().read_text())
    r_m, t_m = rot_axis([0, 0, 1], float(cfg["mount"]["yaw"])), np.array(cfg["mount"]["xyz"], float)
    f = cfg["fixed"]
    bodies = [(float(f["mass"]), np.array(f["com"], float), np.array(f["inertia"], float))]
    q = dict(zip(JOINTS, np.radians(np.asarray(q_deg, float))))
    bodies += [(m, t_m + r_m @ c, r_m @ i @ r_m.T) for m, c, i in arm.bodies(q)]
    m, _, inertia = composite(bodies)
    flu_to_frd = np.diag([1.0, -1.0, -1.0])
    return m, flu_to_frd @ inertia @ flu_to_frd


def evaluate(sheet, model_config):
    g = float(sheet.get("g", G))
    unc = sheet.get("uncertainty", {})
    rig = sheet["rig"]
    length, d = float(rig["wire_length"]), float(rig["separation"])
    m_rig = float(rig.get("mass", 0.0))
    t_rig, _ = period_of(rig)
    j_rig = bifilar_j(m_rig, d, length, t_rig, g) if (m_rig > 0 and t_rig) else 0.0
    rows = []
    for e in sheet["measurements"]:
        t, ut = period_of(e)
        if not t:
            continue
        m_v = float(e["mass"])
        j_total = bifilar_j(m_v + m_rig, d, length, t, g)
        j = j_total - j_rig - m_v * float(e.get("com_offset", 0.0)) ** 2
        rel_t = max(float(unc.get("period_rel", 0.0)), (ut / t) if ut else 0.0)
        rel = np.sqrt((2 * unc.get("separation", 0.0) / d) ** 2 + (2 * rel_t) ** 2
                      + (unc.get("wire_length", 0.0) / length) ** 2 + (unc.get("mass", 0.0) / (m_v + m_rig)) ** 2)
        u_j = rel * j_total  # the rig term has the same geometry error, conservative
        m_model, j_model = model_inertia(model_config, e["q"])
        jm = float(j_model[AXES[e["axis"]], AXES[e["axis"]]])
        rows.append(dict(pose=e["pose"], axis=e["axis"], q=e["q"], period=t, mass=m_v, mass_model=m_model,
                         j=j, u_j=u_j, j_model=jm, err=(jm - j) / j))
    return dict(j_rig=j_rig, rows=rows, deltas=deltas(rows))


def deltas(rows):
    """pose differences per axis relative to the folded pose: the arm part of J(q) without the fixed composite"""
    out = []
    by = {(r["pose"], r["axis"]): r for r in rows}
    for axis in AXES:
        ref = by.get(("folded", axis))
        if ref is None:
            continue
        for pose in ("neutral", "extended"):
            r = by.get((pose, axis))
            if r is None:
                continue
            dm, dmod = r["j"] - ref["j"], r["j_model"] - ref["j_model"]
            out.append(dict(axis=axis, pose=pose, delta=dm, u_delta=float(np.hypot(r["u_j"], ref["u_j"])),
                            delta_model=dmod, err_of_total=(dmod - dm) / r["j"]))
    return out


def selftest():
    """synthetic swings: nonlinear bifilar dynamics (exact wire geometry), gyro at 400 Hz with noise, 10 deg"""
    rng = np.random.default_rng(1)
    length, d, m, j_true = 1.5, 0.30, 2.5, 0.031
    a = d / 2
    ok = True
    for amp_deg in (5.0, 10.0, 20.0):
        # J th'' = -m g a^2 sin(th) / sqrt(L^2 - 2 a^2 (1 - cos th)) (vertical rise of the bar), RK4
        dt, n = 1e-4, 300000
        th, om = np.radians(amp_deg), 0.0
        ts, ws = [], []

        def acc(x):
            return -m * G * a ** 2 * np.sin(x) / (j_true * np.sqrt(length ** 2 - 2 * a ** 2 * (1 - np.cos(x))))
        for k in range(n):
            if k % 25 == 0:
                ts.append(k * dt)
                ws.append(om + 0.002 * rng.standard_normal())
            k1 = (om, acc(th))
            k2 = (om + 0.5 * dt * k1[1], acc(th + 0.5 * dt * k1[0]))
            k3 = (om + 0.5 * dt * k2[1], acc(th + 0.5 * dt * k2[0]))
            k4 = (om + dt * k3[1], acc(th + dt * k3[0]))
            th += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            om += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        t, _ = period_from_gyro(np.array(ts), np.array(ws))
        j = bifilar_j(m, d, length, t)
        err = (j - j_true) / j_true
        print(f"amplitude {amp_deg:4.1f} deg: T {t:.4f} s, J {j:.5f} (true {j_true}), error {100 * err:+.2f} %")
        ok &= (amp_deg > 10.0) or abs(err) < 0.005
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", nargs="?")
    ap.add_argument("--model-config", default=str(SIM.parent / "aerial_manip_ws" / "src" / "aerial_manip_sim"
                                                  / "config" / "indi_arm_model.yaml"))
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--out")
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.template:
        print(TEMPLATE, end="")
        return 0
    if args.selftest:
        return 0 if selftest() else 1
    if not args.sheet:
        ap.error("measurement sheet required (or --template / --selftest)")
    res = evaluate(yaml.safe_load(Path(args.sheet).read_text()), args.model_config)
    print(f"rig J about the midline: {res['j_rig']:.5f} kg m^2\n")
    print("| pose | axis | T [s] | mass meas / model [kg] | J meas [kg m^2] | J(q) model | error | <= tol |")
    print("|---|---|---|---|---|---|---|---|")
    for r in res["rows"]:
        print(f"| {r['pose']} | {r['axis']} | {r['period']:.4f} | {r['mass']:.3f} / {r['mass_model']:.3f} | "
              f"{r['j']:.5f} ± {r['u_j']:.5f} | {r['j_model']:.5f} | {100 * r['err']:+.1f} % | "
              f"{'ok' if abs(r['err']) <= args.tol else 'NO'} |")
    if res["deltas"]:
        print("\n| axis | pose - folded | ΔJ meas | ΔJ model | (model - meas) / J |")
        print("|---|---|---|---|---|")
        for d in res["deltas"]:
            print(f"| {d['axis']} | {d['pose']} | {d['delta']:+.5f} ± {d['u_delta']:.5f} | {d['delta_model']:+.5f} | "
                  f"{100 * d['err_of_total']:+.1f} % |")
    bad = [r for r in res["rows"] if abs(r["err"]) > args.tol]
    print(f"\n{len(res['rows']) - len(bad)} / {len(res['rows'])} within {100 * args.tol:.0f} %")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""F450 thrust-to-weight budget: T/W, hover command, torque capacity at hover thrust, the arm's static moment per pose
and the reaction budget left, the reach limit, the landing voltage. Inputs and their sources: config/f450_tw.yaml.

    python3 tw_budget.py [--config config/f450_tw.yaml] [--out results/f450_tw_budget.json]

Model (see aerial_manip_sim/joint_limits.py ThrustBudget, the same code the planner and arm_servo use):
  T_max(V) = T_max(v_ref) (V / v_ref)^2, T/W = 4 T_max / (m g), hover thrust share = 1 / (T/W)
  per motor margin dT = min(T_max - T_hover, T_hover - T_min); capacity keeping the hover thrust (quad X, one axis at
  a time): roll = pitch = 4 dT a, yaw = 4 dT km; one motor carries all three: |r| / C_rp + |p| / C_rp + |y| / C_y <= 1
  static moment = weight of arm + object x horizontal offset of their CoM from the thrust centre; share u_static of
  the margin (+ the hover trim of the real drone, most loaded motor / mean - 1, from the flight logs)
  reaction budget left per axis = C (1 - u_static)
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "aerial_manip_ws" / "src" / "aerial_manip_sim"))
from aerial_manip_sim.joint_limits import G0, JointLimits  # noqa: E402

J = ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4")
D = np.radians
POSES = {  # name -> J1..J4 [rad]
    "home (stand rest)": [0, D(30), D(-90), 0],
    "rest (flight, task.yaml)": [0, 0, -1.2, 0],
    "neutral (hanging)": [0, 0, 0, 0],
    "work: J2 30, J3 -60": [0, D(30), D(-60), 0],
    "work: J2 45, J3 -45": [0, D(45), D(-45), 0],
    "work: J2 60, J3 -60": [0, D(60), D(-60), 0],
    "work: J2 60, J3 -30": [0, D(60), D(-30), 0],
    "forward horizontal (J2 90)": [0, D(90), 0, 0],
    "diagonal horizontal (J1 45, J2 90)": [D(45), D(90), 0, 0],
    "sideways horizontal (J1 90, J2 90)": [D(90), D(90), 0, 0],
}


def thrust_cfg(cfg, t_max_n, v_ref, v, trim=0.0, object_mass=None):
    return {"mass": cfg["mass"], "t_max": t_max_n, "v_ref": v_ref, "v_land": v, "t_min": cfg["t_min"],
            "rotor_xy": cfg["rotor_xy"], "km": cfg["km"], "mount_yaw": cfg["arm"]["mount_yaw"],
            "mount_xy": cfg["arm"].get("mount_xy", [0.0, 0.0]),
            "object_mass": cfg["arm"]["object_mass"] if object_mass is None else object_mass, "hover_trim": trim}


def limits(urdf, cfg, *a, **k):
    base = {"budget": 0.5, "rise_time": 0.035, "servo_speed": 6.98, "joints": {}, "workspace": {},
            "thrust": thrust_cfg(cfg, *a, **k)}
    return JointLimits(urdf, base)


def reach(lim, static_max):
    """largest J2 [deg] with the arm straight (J3 0) and with the forearm at -45, per J1; share of the workspace grid
    (J1 -90..90, J2 0..90, J3 -90..0, 10 deg) within the limit"""
    out = {}
    for j1 in (0, 45, 90):
        for j3 in (0, -45):
            best = None
            for j2 in np.arange(0, 90.01, 1.0):
                if lim.static_utilisation([D(j1), D(j2), D(j3), 0]) <= static_max:
                    best = float(j2)
                else:
                    break
            out[f"J1 {j1}, J3 {j3}"] = best
    grid = list(itertools.product(range(-90, 91, 10), range(0, 91, 10), range(-90, 1, 10)))
    ok = sum(lim.static_utilisation([D(a), D(b), D(c), 0]) <= static_max for a, b, c in grid)
    out["workspace share"] = ok / len(grid)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config" / "f450_tw.yaml"))
    ap.add_argument("--out", default=str(HERE / "results" / "f450_tw_budget.json"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    urdf = (HERE / cfg["arm"]["urdf"]).read_text()
    m, volts, v_land = cfg["mass"], cfg["voltages"], cfg["land_voltage"]
    res = {"config": cfg, "sources": {}, "poses": {}, "landing": {}}

    # T_max sources: config values + the flight logs
    sources = {k: (v["kgf"] * G0, v["v_ref"], v["source"]) for k, v in cfg["t_max"].items()}
    logs = json.loads((HERE / cfg["logs"]["json"]).read_text())
    fit = logs.get("fit")
    trim_real, r_ohm, i_hover = 0.0, None, None
    if fit:
        lm = cfg["logs"]["log_mass"]
        v_ref = 10.8
        tw_log = fit["a"] * v_ref ** fit["k"]  # T/W at the log mass, the user's formula 1 / h
        sources["logs"] = (tw_log * lm * G0 / 4, v_ref,
                           f"{fit['n']} flight logs, T/W = 1/h = {tw_log:.2f} at {v_ref} V loaded, log mass {lm} kg "
                           f"(ASSUMED), linear in PWM (conservative)")
        trim_real, r_ohm = fit["hover_trim_median"], fit["r_ohm_median"]
        i_hover = fit["i_hover_median"] * (m / lm) ** cfg["current_scale_hover"]

    print(f"# F450 T/W budget, mass {m} kg (arm included), loaded voltages {volts}\n")
    print("| T_max source | V | T_max [kgf] | T/W | hover thrust share | margin dT [N] | C roll = pitch [N m] "
          "| C yaw [N m] | class |")
    print("|---|---|---|---|---|---|---|---|---|")
    lo, hi = cfg["classes"]
    for name, (t, vr, src) in sources.items():
        res["sources"][name] = {"t_max_n": t, "v_ref": vr, "source": src, "at": {}}
        for v in volts:
            th = limits(urdf, cfg, t, vr, v).thrust
            cls = "stop" if th.tw < lo else ("restricted" if th.tw < hi else "normal")
            res["sources"][name]["at"][str(v)] = {"tw": th.tw, "hover_share": 1 / th.tw, "margin_n": th.margin,
                                                  "capacity": th.capacity, "class": cls}
            print(f"| {name} | {v} | {th.t_max / G0:.3f} | **{th.tw:.2f}** | {1 / th.tw:.2f} | {th.margin:.2f} | "
                  f"{th.capacity['roll']:.2f} | {th.capacity['yaw']:.3f} | {cls} |")
    for name, (t, vr, src) in sources.items():
        print(f"- {name}: {src}")

    # static moment per pose, central source (datasheet) at each voltage, with and without the real drone's trim
    t, vr, _ = sources["datasheet"]
    print(f"\n## Arm static moment (arm {limits(urdf, cfg, t, vr, v_land).fk.mass:.3f} kg + object "
          f"{cfg['arm']['object_mass']} kg), T_max datasheet; share of the per motor margin u_static\n")
    head = " | ".join(f"u {v} V" for v in volts)
    print(f"| pose | roll [N m] | pitch [N m] | {head} | u {v_land} V + real trim {trim_real:.2f} | "
          f"left roll / pitch / yaw at {v_land} V [N m] |")
    print("|---|---|---|" + "---|" * len(volts) + "---|---|")
    lims = {v: limits(urdf, cfg, t, vr, v) for v in volts}
    lim_trim = limits(urdf, cfg, t, vr, v_land, trim=trim_real)
    for name, q in POSES.items():
        qd = dict(zip(J, q))
        r, p = lims[v_land].thrust.static_moment(qd)
        us = {v: lims[v].static_utilisation(q) for v in volts}
        ut = lim_trim.static_utilisation(q)
        cap = lims[v_land].capacity
        left = {k: c * max(0.0, 1 - us[v_land]) for k, c in cap.items()}
        res["poses"][name] = {"q_deg": np.degrees(q).round(1).tolist(), "roll_nm": r, "pitch_nm": p,
                              "u": {str(v): x for v, x in us.items()}, "u_trim": ut, "left_nm": left}
        print(f"| {name} | {r:.3f} | {p:.3f} | " + " | ".join(f"{100 * us[v]:.0f} %" for v in volts) +
              f" | {100 * ut:.0f} % | {left['roll']:.2f} / {left['pitch']:.2f} / {left['yaw']:.3f} |")

    # reach limit per class
    print(f"\n## Reach limit at {v_land} V (T_max datasheet): largest J2 [deg] within static_max, workspace share\n")
    res["reach"] = {}
    for trim in (0.0, trim_real):
        for smax in (0.35, 0.5):
            lim = limits(urdf, cfg, t, vr, v_land, trim=trim)
            rr = reach(lim, smax)
            res["reach"][f"trim {trim:.2f}, static_max {smax}"] = rr
            print(f"- trim {trim:.2f}, static_max {smax}: " +
                  ", ".join(f"{k}: {v if v is None or isinstance(v, float) and k != 'workspace share' else v}"
                            if k != "workspace share" else f"workspace {100 * v:.0f} %" for k, v in rr.items()))

    # landing voltage: loaded voltage where T/W = classes, per source; PX4 battery thresholds
    print("\n## Landing voltage (loaded) for T/W 1.35 / 1.25\n")
    for name, (t, vr, _) in sources.items():
        tw_at = lambda v: 4 * t * (v / vr) ** 2 / (m * G0)  # noqa: E731
        v135 = vr * np.sqrt(1.35 / tw_at(vr))
        v125 = vr * np.sqrt(1.25 / tw_at(vr))
        res["landing"][name] = {"v_tw_135": v135, "v_tw_125": v125}
        print(f"- {name}: T/W 1.35 at {v135:.2f} V, 1.25 at {v125:.2f} V")
    if r_ohm and i_hover:
        print(f"\nhover current at {m} kg ~ {i_hover:.0f} A (log current x (m / log mass)^1.5), R {r_ohm:.3f} ohm:")
        for v in (10.8, 11.0, 11.2):
            vc = v + i_hover * r_ohm
            soc = (vc / 3 - 3.5) / (4.2 - 3.5)
            res["landing"][f"soc_at_{v}"] = {"v_compensated": vc, "cell": vc / 3, "soc_volt_based": soc}
            print(f"- {v} V loaded -> {vc:.2f} V at rest ({vc / 3:.2f} V / cell), PX4 volt-based state of charge "
                  f"{100 * soc:.0f} % (V_EMPTY 3.5, V_CHARGED 4.2)")
    res["hover_trim_real"], res["r_ohm"], res["i_hover"] = trim_real, r_ohm, i_hover
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    print(args.out)


if __name__ == "__main__":
    main()

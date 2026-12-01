#!/usr/bin/env python3
"""Phase 7 P7-0, decision 4: which axis saturates the motors while the arm moves fast, and which joint causes it.

    python3 analyze_p70_sat.py logs/p70_pick_*.ulg logs/c_pick_gt_indi_*.ulg [--out results/p70_sat.json]
        [--png results/p70_sat.png --example <ulog> --at <t>]   (figure: one episode, t +-0.6 s)

Window: over_table -> pick_done (as analyze_phase6c). Per run:
  saturation  samples with a motor command > 0.99 or < 0.01 (actuator_motors), grouped into episodes (gap < 0.2 s)
  axis        motor commands split into the quad X mixer patterns (4022_gz_f450_arm CA_ROTOR*, same signs as x500: roll [-+ + -],
              pitch [+ - + -], yaw [+ + - -]): the axis with the largest spread during the saturated samples; also
              control_allocator_status unallocated_torque (what the allocator dropped) and vehicle_torque_setpoint
  joint       /joint_states in the bag: joint speed and acceleration (finite differences on a 10 ms grid, 30 ms
              moving average) in the 0.3 s before each episode; the joint with the largest |acceleration| x inertia
              about its axis (reaction torque estimate) is the cause, the task step from /task/state
Reaction torque budget (proposal): arm inertia about J1 / J2 / J3 from the URDF (links distal of the joint, at the
pose of the episode) -> |qdd| limit for <= 50 % of the drone's torque capacity per axis (config/f450_arm.yaml numbers,
make_f450_arm.py report: roll / pitch 3.70 N m, yaw 0.419 N m at hover thrust; x500_arm: 3.00 / 0.276).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pyulog import ULog

from analyze_phase6b import bag_for, ev_time, mission, read_bag

AXES = ("roll", "pitch", "yaw")
JOINTS = ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3")
CAPACITY = {"roll": 3.70, "pitch": 3.70, "yaw": 0.419}   # N m at hover thrust (make_f450_arm.py report)
MIX = np.array([[-1, 1, 1, -1], [1, -1, 1, -1], [1, 1, -1, -1]], float) / 4  # roll, pitch, yaw patterns
MOUNT_YAW = np.pi / 2  # arm base yaw in base_link (config/f450_obstacles.yaml arm_mount)


def arm_inertia(model, urdf, q):
    """inertia of the links distal of J1, J2, J3 about each joint axis (kg m^2), arm base frame, pose q"""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(urdf)
    links = {}
    for l in root.findall("link"):
        i = l.find("inertial")
        if i is None:
            continue
        m = float(i.find("mass").get("value"))
        o = i.find("origin")
        c = np.array([float(v) for v in o.get("xyz", "0 0 0").split()]) if o is not None else np.zeros(3)
        it = i.find("inertia")
        I = np.array([[float(it.get("ixx")), float(it.get("ixy")), float(it.get("ixz"))],
                      [float(it.get("ixy")), float(it.get("iyy")), float(it.get("iyz"))],
                      [float(it.get("ixz")), float(it.get("iyz")), float(it.get("izz"))]])
        links[l.get("name")] = (m, c, I)

    def distal(joint):
        child = next(j.find("child").get("link") for j in root.findall("joint") if j.get("name") == joint)
        out, todo = [], [child]
        while todo:
            n = todo.pop()
            out.append(n)
            todo += [j.find("child").get("link") for j in root.findall("joint") if j.find("parent").get("link") == n]
        return out
    res = {}
    for jn in JOINTS:
        p, axis = model.joint_frame(jn, q)
        axis = axis / np.linalg.norm(axis)
        tot = 0.0
        for n in distal(jn):
            if n not in links:
                continue
            m, c, I = links[n]
            T = model.link_transform(n, q)
            cw = (T @ np.append(c, 1))[:3]
            R = T[:3, :3]
            r = cw - p
            d2 = float(r @ r - (r @ axis) ** 2)
            tot += float(axis @ (R @ I @ R.T) @ axis) + m * d2
        res[jn] = tot
    return res


def run(ulg):
    from aerial_manip_sim.assarm_task.kinematics import ArmModel
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    js_ev = mission(ulg)["events"]
    t0, t1 = ev_time(js_ev, "over_table"), ev_time(js_ev, "pick_done")
    u = ULog(str(ulg), ["actuator_motors", "control_allocator_status", "vehicle_torque_setpoint"])
    d = {x.name: x.data for x in u.data_list}
    am = d["actuator_motors"]
    tm = am["timestamp"] * 1e-6
    t1 = t1 if t1 is not None else tm[-1]
    M = np.c_[[am[f"control[{c}]"] for c in range(4)]].T
    w = (tm >= t0) & (tm <= t1)
    sat = w & np.any((M > 0.99) | (M < 0.01), axis=1)
    ca = d["control_allocator_status"]
    tc = ca["timestamp"] * 1e-6
    U = np.c_[[ca[f"unallocated_torque[{i}]"] for i in range(3)]].T
    ts = d["vehicle_torque_setpoint"]
    tt = ts["timestamp"] * 1e-6
    S = np.c_[[ts[f"xyz[{i}]"] for i in range(3)]].T
    # longest run of consecutive saturated samples (250 Hz: neighbours closer than 6 ms)
    longest, run_start, prev, dt_m = 0.0, None, None, float(np.median(np.diff(tm)))
    for t in tm[sat]:
        if prev is None or t - prev > 0.006:
            run_start = t
        longest = max(longest, t - run_start + dt_m)
        prev = t
    out = {"name": Path(ulg).stem, "window_s": float(t1 - t0), "sat_share": float(sat.sum() / max(w.sum(), 1)),
           "sat_longest_ms": 1000 * longest,
           "motors_high": [int(((M[sat] > 0.99)[:, i]).sum()) for i in range(4)],
           "motors_low": [int(((M[sat] < 0.01)[:, i]).sum()) for i in range(4)], "episodes": []}
    if not sat.any():
        return out
    idx = [int(np.argmin(np.abs(tc - t))) for t in tm[sat]]
    Us = np.abs(U[idx])
    out["unalloc_mean_abs"] = dict(zip(AXES, Us.mean(0).tolist()))
    out["unalloc_dominant_share"] = dict(zip(AXES, np.bincount(Us.argmax(1), minlength=3) / len(Us)))
    out["unalloc_window_rms"] = dict(zip(AXES, np.sqrt(np.mean(U[(tc >= t0) & (tc <= t1)] ** 2, axis=0)).tolist()))
    # episodes
    times = tm[sat]
    eps, start = [], times[0]
    for a, b in zip(times[:-1], times[1:]):
        if b - a > 0.2:
            eps.append((start, a))
            start = b
    eps.append((start, times[-1]))
    bag = bag_for(ulg)
    msgs = read_bag(bag, "/joint_states", JointState)
    st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # noqa: E731
    tj = np.array([st(m) for _, m in msgs])
    Q = np.array([[dict(zip(m.name, m.position)).get(j, np.nan) for j in JOINTS] for _, m in msgs])
    grid = np.arange(tj[0], tj[-1], 0.01)
    Qg = np.c_[[np.interp(grid, tj, Q[:, i]) for i in range(3)]].T
    k = np.ones(3) / 3
    V = np.c_[[np.convolve(np.gradient(Qg[:, i], 0.01), k, "same") for i in range(3)]].T
    A = np.c_[[np.convolve(np.gradient(V[:, i], 0.01), k, "same") for i in range(3)]].T
    from analyze_phase6b_pick import Truth
    tr = Truth(bag)
    model = ArmModel(tr.urdf)
    cmd = read_bag(bag, "/servo/command", JointState)
    tcmd = np.array([st(m) for _, m in cmd]) if cmd else np.zeros(0)
    C = np.array([[dict(zip(m.name, m.position))[j] for j in JOINTS] for _, m in cmd]) if cmd else np.zeros((0, 3))
    sst = [json.loads(m.data) for _, m in read_bag(bag, "/servo/state", String)]
    tsv = np.array([x["t"] for x in sst])
    comp = np.array([bool(x.get("comp")) for x in sst])
    wq = (tj >= t0) & (tj <= t1)
    out["j1_abs_max_deg"] = float(np.degrees(np.nanmax(np.abs(Q[wq, 0])))) if wq.any() else None
    Rm = np.array([[np.cos(MOUNT_YAW), -np.sin(MOUNT_YAW), 0], [np.sin(MOUNT_YAW), np.cos(MOUNT_YAW), 0], [0, 0, 1]])
    for a, b in eps:
        m = (grid >= a - 0.3) & (grid <= b)
        ms = sat & (tm >= a) & (tm <= b)
        spread = np.abs((M[ms] - M[ms].mean(1, keepdims=True)) @ MIX.T).mean(0)
        qd = {j: float(np.nanmax(np.abs(V[m, i]))) for i, j in enumerate(JOINTS)}
        qdd = {j: float(np.nanmax(np.abs(A[m, i]))) for i, j in enumerate(JOINTS)}
        q = tr.joints(a)
        inert = arm_inertia(model, tr.urdf, {j: q.get(j, 0.0) for j in (*JOINTS, "Revolute_Joint_4",
                                                                        "Revolute_Joint_Active")})
        tau = {j: inert[j] * qdd[j] for j in JOINTS}
        # reaction per body axis: sum of axis_i I_i qdd_i(t) on the grid, the largest |component| in the window
        qa = {j: q.get(j, 0.0) for j in (*JOINTS, "Revolute_Joint_4", "Revolute_Joint_Active")}
        ax_b = np.array([Rm @ (lambda f: f[1] / np.linalg.norm(f[1]))(model.joint_frame(j, qa)) for j in JOINTS])
        body = np.abs((A[m] * np.array([inert[j] for j in JOINTS])) @ ax_b).max(0)
        mc = (tcmd >= a - 0.3) & (tcmd <= b)
        jump = np.abs(np.diff(C[mc], axis=0)).max(0) if mc.sum() > 1 else np.zeros(3)
        mv = (tsv >= a - 0.3) & (tsv <= b)
        switches = int(np.abs(np.diff(comp[mv].astype(int))).sum()) if mv.sum() > 1 else 0
        i0 = [int(np.argmin(np.abs(tc - t))) for t in tm[sat & (tm >= a) & (tm <= b)]]
        ax = AXES[int(spread.argmax())]
        i1 = [int(np.argmin(np.abs(tt - t))) for t in tm[sat & (tm >= a) & (tm <= b)]]
        step = next((e["state"] for e in reversed(js_ev) if e["event"] == "task_state" and e["t"] <= a), None)
        out["episodes"].append({"t": float(a), "dur": float(b - a), "axis": ax,
                                "unalloc": dict(zip(AXES, np.abs(U[i0]).mean(0).round(4).tolist())),
                                "torque_sp": dict(zip(AXES, np.abs(S[i1]).max(0).round(3).tolist())),
                                "qd_max": qd, "qdd_max": qdd, "inertia": inert, "reaction_nm": tau,
                                # yaw: only J1 (vertical axis); roll / pitch: J2 / J3 (horizontal axes)
                                "cause": "Revolute_Joint_1" if ax == "yaw" else max(JOINTS[1:], key=tau.get),
                                "step": step,
                                "motor_spread": dict(zip(AXES, spread.round(3).tolist())),
                                "reaction_body_nm": dict(zip(AXES, body.round(3).tolist())),
                                "reaction_body_share": {k: float(v / CAPACITY[k]) for k, v in zip(AXES, body)},
                                "cmd_jump_rad": dict(zip(JOINTS, jump.round(3).tolist())),
                                "comp_switches": switches})
    return out


def window_metrics(ulg):
    """over the whole window (P7-0b verification): the largest reaction estimate per body axis (joint inertias at
    the pose every 0.1 s, aerial_manip_sim joint_limits) against the budget, and the smallest arm - drone clearance
    (the planner's obstacle model, config/f450_obstacles.yaml) on /joint_states"""
    import yaml
    from sensor_msgs.msg import JointState
    from aerial_manip_sim.joint_limits import JointLimits
    from aerial_manip_sim.obstacles import DroneObstacles
    from analyze_phase6b_pick import Truth
    cfg_dir = Path.home() / "INDI_drone/aerial_manip_ws/src/aerial_manip_sim/config"
    ev = mission(ulg)["events"]
    t0, t1 = ev_time(ev, "over_table"), ev_time(ev, "pick_done")
    bag = bag_for(ulg)
    tr = Truth(bag)
    t1 = t1 if t1 is not None else tr.t_j[-1]
    urdf = (Path(__file__).parent / "gz/models/f450_arm/arm_f450.urdf").read_text()  # rooted at the arm base
    lim = JointLimits(urdf, yaml.safe_load((cfg_dir / "joint_limits.yaml").read_text()))
    obs = DroneObstacles(urdf, yaml.safe_load((cfg_dir / "f450_obstacles.yaml").read_text()))
    msgs = read_bag(bag, "/joint_states", JointState)
    st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # noqa: E731
    tj = np.array([st(m) for _, m in msgs])
    Q = np.array([[dict(zip(m.name, m.position)).get(j, np.nan) for j in JOINTS] for _, m in msgs])
    grid = np.arange(max(t0 - 0.5, tj[0]), min(t1 + 0.5, tj[-1]), 0.01)
    Qg = np.c_[[np.interp(grid, tj, Q[:, i]) for i in range(3)]].T
    k = np.ones(3) / 3
    V = np.c_[[np.convolve(np.gradient(Qg[:, i], 0.01), k, "same") for i in range(3)]].T
    A = np.c_[[np.convolve(np.gradient(V[:, i], 0.01), k, "same") for i in range(3)]].T
    w = (grid >= t0) & (grid <= t1)
    Rm = np.array([[np.cos(MOUNT_YAW), -np.sin(MOUNT_YAW), 0], [np.sin(MOUNT_YAW), np.cos(MOUNT_YAW), 0], [0, 0, 1]])
    body = np.zeros((len(grid), 3))
    for i0 in range(0, len(grid), 10):  # inertias and axes every 0.1 s
        q = tr.joints(grid[i0])
        qa = {j: q.get(j, 0.0) for j in (*JOINTS, "Revolute_Joint_4", "Revolute_Joint_Active")}
        T = lim.fk.frames(qa)
        axes = []
        for j in JOINTS:
            R, _ = T[lim.joint_el[j].find("child").get("link")]
            axes.append(Rm @ R @ np.array([float(v) for v in lim.joint_el[j].find("axis").get("xyz").split()]))
        inert = np.array([lim.inertia(j, qa) for j in JOINTS])
        sl = slice(i0, i0 + 10)
        body[sl] = (A[sl] * inert) @ np.array(axes)
    peak = np.abs(body[w]).max(0)
    budget = {ax: 0.5 * CAPACITY[ax] for ax in AXES}
    clear = []
    for t, m in msgs[::4]:
        ts = st(m)
        if t0 <= ts <= t1:
            q = dict(zip(m.name, m.position))
            clear.append((obs(q)[0], ts, obs(q)[1], obs(q)[2]))
    cmin = min(clear) if clear else (np.nan, None, None, None)
    # arm_servo: command speed steps against the acceleration limit (projections at the drone clearance excluded),
    # compute time, late cycles (/servo/command interval > 1.5 periods)
    from std_msgs.msg import String
    cmd = read_bag(bag, "/servo/command", JointState)
    sv = {}
    if cmd:
        tc = np.array([st(m) for _, m in cmd])
        C = np.array([[dict(zip(m.name, m.position))[j] for j in (*JOINTS, "Revolute_Joint_4")] for _, m in cmd])
        states = [json.loads(m.data) for _, m in read_bag(bag, "/servo/state", String)]
        proj = np.array([s["t"] for s in states if s.get("obstacle")])
        comp_ms = np.array([s["compute_ms"] for s in states])
        # the command sequence at the nominal period (what the limiter bounds; late cycles reported apart):
        # |q[k+1] - 2 q[k] + q[k-1]| <= a_max dt^2
        dt, period = np.diff(tc), 0.02
        ratios, viol = [], 0
        cmd_body = np.zeros((len(C), 3))
        for k in range(1, len(C) - 1):
            if not (t0 <= tc[k] <= t1) or dt[k] > 0.03 or dt[k - 1] > 0.03:
                continue  # window only, consecutive periods only
            if len(proj) and np.min(np.abs(proj - tc[k + 1])) < 0.03:
                continue
            amax = lim.limits(C[k])[1]
            r = np.abs(C[k + 1] - 2 * C[k] + C[k - 1]) / (amax * period ** 2)
            ratios.append(float(np.nanmax(r[np.isfinite(r)])) if np.isfinite(r).any() else 0.0)
            viol += int(ratios[-1] > 1.1)
            # reaction of the commanded motion (P7-0c decision 2: the yaw criterion is on the command)
            qa = {j: float(v) for j, v in zip((*JOINTS, "Revolute_Joint_4"), C[k])}
            T = lim.fk.frames(qa)
            acc = (C[k + 1, :3] - 2 * C[k, :3] + C[k - 1, :3]) / period ** 2
            for j, aj in zip(JOINTS, acc):
                R, _ = T[lim.joint_el[j].find("child").get("link")]
                ax = Rm @ R @ np.array([float(v) for v in lim.joint_el[j].find("axis").get("xyz").split()])
                cmd_body[len(ratios) - 1] += lim.inertia(j, qa) * aj * ax
        wc = (tc >= t0) & (tc <= t1)
        cpeak = np.abs(cmd_body[:len(ratios)]).max(0) if ratios else np.zeros(3)
        sv = {"reaction_cmd_peak_nm": dict(zip(AXES, cpeak.round(3).tolist())),
              "reaction_cmd_budget_share": {ax: float(v / (0.5 * CAPACITY[ax])) for ax, v in zip(AXES, cpeak)},
              "cmd_accel_ratio_max": max(ratios) if ratios else None, "cmd_accel_violations": viol,
              "cmd_steps": len(ratios), "projections": int(len(proj)),
              "compute_p95_ms": float(np.percentile(comp_ms, 95)), "compute_p99_ms": float(np.percentile(comp_ms, 99)),
              "compute_over_20ms": int((comp_ms > 20).sum()), "cycles": int(wc.sum()),
              "late_cycles": int((np.diff(tc[wc]) > 0.03).sum()),
              "period_p99_ms": float(1000 * np.percentile(np.diff(tc[wc]), 99))}
    return {**sv, "reaction_peak_nm": dict(zip(AXES, peak.round(3).tolist())),
            "reaction_peak_budget_share": {ax: float(v / budget[ax]) for ax, v in zip(AXES, peak)},
            "reaction_p99_nm": dict(zip(AXES, np.percentile(np.abs(body[w]), 99, axis=0).round(3).tolist())),
            "clearance_min_mm": float(cmin[0] * 1000), "clearance_at": cmin[1:]}


def plot(ulg, t_at, png):
    """J1 command (arm_servo) and joint, reaction torque estimates per body axis, motor commands around t_at"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sensor_msgs.msg import JointState
    from aerial_manip_sim.assarm_task.kinematics import ArmModel
    from analyze_phase6b_pick import Truth
    bag = bag_for(ulg)
    st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # noqa: E731
    a, b = t_at - 0.6, t_at + 0.6
    cmd = [(st(m), dict(zip(m.name, m.position))) for _, m in read_bag(bag, "/servo/command", JointState)]
    js = [(st(m), dict(zip(m.name, m.position))) for _, m in read_bag(bag, "/joint_states", JointState)]
    tj = np.array([t for t, _ in js])
    Q = np.array([[q.get(j, np.nan) for j in JOINTS] for _, q in js])
    grid = np.arange(a - 0.2, b + 0.2, 0.01)
    Qg = np.c_[[np.interp(grid, tj, Q[:, i]) for i in range(3)]].T
    k = np.ones(3) / 3
    V = np.c_[[np.convolve(np.gradient(Qg[:, i], 0.01), k, "same") for i in range(3)]].T
    A = np.c_[[np.convolve(np.gradient(V[:, i], 0.01), k, "same") for i in range(3)]].T
    tr = Truth(bag)
    model = ArmModel(tr.urdf)
    q = tr.joints(t_at)
    qa = {j: q.get(j, 0.0) for j in (*JOINTS, "Revolute_Joint_4", "Revolute_Joint_Active")}
    inert = arm_inertia(model, tr.urdf, qa)
    Rm = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # MOUNT_YAW 90 deg
    ax_b = np.array([Rm @ (lambda f: f[1] / np.linalg.norm(f[1]))(model.joint_frame(j, qa)) for j in JOINTS])
    body = (A * np.array([inert[j] for j in JOINTS])) @ ax_b
    am = ULog(str(ulg), ["actuator_motors"]).data_list[0].data
    tm = am["timestamp"] * 1e-6
    M = np.c_[[am[f"control[{c}]"] for c in range(4)]].T
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    tc = np.array([t for t, _ in cmd])
    mc = (tc >= a) & (tc <= b)
    ax[0].step(tc[mc] - t_at, np.degrees([cmd[i][1]["Revolute_Joint_1"] for i in np.flatnonzero(mc)]), where="post",
               color="0.45", lw=2, label="J1 command (arm_servo, 50 Hz)")
    mj = (tj >= a) & (tj <= b)
    ax[0].plot(tj[mj] - t_at, np.degrees(Q[mj, 0]), color="#1f5fa8", lw=2, label="J1 joint")
    ax[0].set_ylabel("J1 [deg]")
    mg = (grid >= a) & (grid <= b)
    for i, (name, c) in enumerate(zip(AXES, ("#1f5fa8", "#d9822b", "#2a9d5c"))):
        ax[1].plot(grid[mg] - t_at, body[mg, i], color=c, lw=2, label=f"{name} (I q'' estimate)")
    for v, ls in ((CAPACITY["yaw"], "--"), (CAPACITY["yaw"] / 2, ":")):
        ax[1].axhline(v, color="#2a9d5c", ls=ls, lw=1)
        ax[1].axhline(-v, color="#2a9d5c", ls=ls, lw=1)
    ax[1].text(grid[mg][0] - t_at, CAPACITY["yaw"], f" yaw capacity {CAPACITY['yaw']:.3f} N m (dashed), 50 % budget (dotted)",
               fontsize=8, va="bottom", color="0.3")
    ax[1].set_ylabel("arm reaction, body axes [N m]")
    m = (tm >= a) & (tm <= b)
    for i, c in enumerate(("#1f5fa8", "#d9822b", "#2a9d5c", "#8e5cc2")):
        ax[2].plot(tm[m] - t_at, M[m, i], color=c, lw=1.5, label=f"motor {i + 1}")
    ax[2].axhline(1.0, color="0.3", lw=1, ls="--")
    ax[2].set_ylabel("motor command [-]")
    ax[2].set_xlabel(f"s from {t_at:.2f} s (sim)")
    for x in ax:
        x.grid(alpha=0.3)
        x.legend(fontsize=8, loc="upper right")
    ax[0].set_title(f"{Path(ulg).stem}: arm_servo command jump -> J1 at servo speed -> yaw saturation", fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--out", default="results/p70_sat.json")
    ap.add_argument("--window", action="store_true", help="also reaction peak per axis and the smallest clearance")
    ap.add_argument("--png")
    ap.add_argument("--example", help="ULog of the figure")
    ap.add_argument("--at", type=float, help="time of the figure (sim s)")
    a = ap.parse_args()
    if a.png:
        plot(a.example, a.at, a.png)
    res = [run(u) for u in a.ulogs]
    if a.window:
        for r, u in zip(res, a.ulogs):
            r.update(window_metrics(u))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    for r in res:
        print(f"\n### {r['name']}: saturated {100 * r['sat_share']:.2f} % of {r['window_s']:.0f} s, "
              f"motors high {r['motors_high']} low {r['motors_low']}, |J1| max {r.get('j1_abs_max_deg') or 0:.1f} deg")
        if "reaction_peak_nm" in r:
            print(f"reaction peak (r, p, y) {list(r['reaction_peak_nm'].values())} N m = "
                  f"{[round(v, 2) for v in r['reaction_peak_budget_share'].values()]} of the budget, "
                  f"clearance min {r['clearance_min_mm']:.1f} mm {r['clearance_at']}, "
                  f"longest saturation {r['sat_longest_ms']:.0f} ms")
            if r.get("cmd_steps"):
                print(f"arm_servo: command speed step / (a_max dt) max {r['cmd_accel_ratio_max']:.2f}, "
                      f"> 1.1: {r['cmd_accel_violations']}/{r['cmd_steps']}, projections {r['projections']}, "
                      f"compute p95 {r['compute_p95_ms']:.1f} p99 {r['compute_p99_ms']:.1f} ms "
                      f"(> 20 ms: {r['compute_over_20ms']}), late cycles {r['late_cycles']}/{r['cycles']}, "
                      f"period p99 {r['period_p99_ms']:.1f} ms")
                print(f"reaction of the command (r, p, y) {list(r['reaction_cmd_peak_nm'].values())} N m = "
                      f"{[round(v, 2) for v in r['reaction_cmd_budget_share'].values()]} of the budget")
        if "unalloc_mean_abs" in r:
            print("unallocated torque |mean| during saturation (r, p, y):",
                  ", ".join(f"{v:.4f}" for v in r["unalloc_mean_abs"].values()),
                  "| dominant share:", ", ".join(f"{v:.2f}" for v in r["unalloc_dominant_share"].values()))
        for e in r["episodes"]:
            print(f"  t {e['t']:.2f} +{e['dur']:.2f} s axis {e['axis']} spread {list(e['motor_spread'].values())} "
                  f"cause {e['cause'][-7:]} qd {[round(v, 1) for v in e['qd_max'].values()]} "
                  f"qdd {[round(v) for v in e['qdd_max'].values()]} I {[round(v, 4) for v in e['inertia'].values()]} "
                  f"body tau {list(e['reaction_body_nm'].values())} cmd jump {list(e['cmd_jump_rad'].values())} "
                  f"comp sw {e['comp_switches']}")


if __name__ == "__main__":
    main()

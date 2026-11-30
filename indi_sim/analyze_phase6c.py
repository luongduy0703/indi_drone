#!/usr/bin/env python3
"""Phase 6 C: pick flights, original pipeline vs base-motion compensation with the ground truth drone pose (arm_servo),
PID vs INDI, and the floor drag test of offboard_bridge's ground monitor (round 4 decision 3).

    python3 analyze_phase6c.py logs/c_pick_*.ulg [--floor logs/c_floor_*.ulg] [--out results/phase6c]
    python3 analyze_phase6c.py logs/c_pick_gt_indi_*.ulg logs/p70_pick_*.ulg --out results/p70_pick  (P7-0)
    python3 analyze_phase6c.py logs/p70_pick_gt_indi_db1_*.ulg logs/p70b_pick_*.ulg --out results/p70b_pick  (P7-0b)

Pick runs (tag c_pick_<none|gt>_<pid|indi>, P7-0: p70_pick_gt_indi_<db1|db0> with the servo model; group = tag;
nav:=gps, ball at task (0, -0.19), clearance 5 cm, hover +4 cm): per grasp attempt (task_manager "RETURNING: object
at (x, y), attempt k"), everything in the world frame with Gazebo truth:
  target      planner target (x, y, object_height): comp none = task frame of the arm at t_plan (the drone pose then),
              comp gt = table frame (arm_motion relay_frame table)
  tool        assarm_task tool point of the joints at t_close (gripper starts closing), arm base from the TRUE pose
  ee_err      tool - true ball at t_close (horizontal, vertical); input_err target - true ball at t_plan
  track_err   tool - target at t_close (horizontal): IK + joint tracking + uncompensated drone motion
  base_motion arm base world shift t_plan -> t_close (horizontal): what the compensation has to cancel
  hit         true ball rises >= 2 cm after t_close
Run: success = ball within 2 cm of home at the end AND no arm-table contact in the whole run (round 4 decision 2: every
contact is a failure) AND not flipped; landing verdict (drone data) vs truth.
Hover at the work position (over_table -> pick_done): truth position error to the setpoint (local NED -> world through
the takeoff point), attitude error to the setpoint (ULog), motor saturation.
Servo (comp gt): sample rate, truth age at the command, compute time, compensated share, actuation lag (cross
correlation of /servo/command with /joint_states, shift searched over 0-1.5 s; Part C first used 0-0.6 s).
Floor runs (c_floor_*): first ground contact from the range (skids < 8 cm) -> disarm (actuator_armed), tilt, the
bridge's reason (launch log).
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
from pyulog import ULog

from analyze_phase6b import bag_for, ev_time, mission, read_bag
from analyze_phase6b_pick import HOME_TABLE, LIFT, OBJECT_HEIGHT, SUCCESS_TOL, GRIP_OPEN_MAX, Truth, arm_base_world, \
    attempts, quat_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
ORDER = ["c_pick_none_pid", "c_pick_none_indi", "c_pick_gt_pid", "c_pick_gt_indi", "p70_pick_gt_indi_db1",
         "p70_pick_gt_indi_db0", "p70b_pick_gt_indi_db1", "p70c_pick_gt_indi_db1",
         "p70d_pick_gt_indi_db1", "p70e_pick_gt_indi_db1",
         "p71_pick_ev1cm_gt_indi_db1", "p71b_pick_ev1cm_gt_indi_db1", "p71b_pick_ev1cm_est_indi_db1",
         "p71b_pick_ev2cm_gt_indi_db1", "p71b_pick_ev2cm_est_indi_db1",
         "p71b_pick_ev1cm_d20ms_r15hz_gt_indi_db1", "p71b_pick_ev1cm_nobias_est_indi_db1",
         "p71c_pick_ev1cm_d100ms_r15hz_gt_indi_db1"]
LABEL = {"c_pick_none_pid": "original PID", "c_pick_none_indi": "original INDI", "c_pick_gt_pid": "comp (truth) PID",
         "c_pick_gt_indi": "comp (truth) INDI\nPart C", "p70_pick_gt_indi_db1": "comp INDI\nservo, dead band 1°",
         "p70_pick_gt_indi_db0": "comp INDI\nservo, no dead band",
         "p70b_pick_gt_indi_db1": "comp INDI, servo 1°\n+ joint limits (P7-0b)",
         "p70c_pick_gt_indi_db1": "P7-0b + hysteresis,\nlimiter fix, gripper home",
         "p70d_pick_gt_indi_db1": "P7-0c + limiter\nstop speed fix",
         "p70e_pick_gt_indi_db1": "P7-0d + discrete braking,\ntick executor",
         "p71_pick_ev1cm_gt_indi_db1": "P7-1 EV (fake MoCap 1 cm)",
         "p71b_pick_ev1cm_gt_indi_db1": "EV 1 cm, comp truth\n(pitch split)",
         "p71b_pick_ev1cm_est_indi_db1": "EV 1 cm, comp estimate",
         "p71b_pick_ev2cm_gt_indi_db1": "EV 2 cm, comp truth",
         "p71b_pick_ev2cm_est_indi_db1": "EV 2 cm, comp estimate",
         "p71b_pick_ev1cm_d20ms_r15hz_gt_indi_db1": "EV 1 cm 15 Hz,\ncomp truth",
         "p71b_pick_ev1cm_nobias_est_indi_db1": "EV 1 cm no bias,\ncomp estimate",
         "p71c_pick_ev1cm_d100ms_r15hz_gt_indi_db1": "EV 1 cm 100 ms 15 Hz,\ncomp truth"}
COLORS = ["#7fb3d5", "#1f618d", "#f0b27a", "#ba4a00", "#1e8449", "#7d3c98"]
GROUPS = []  # tags present, in ORDER (main)


def color(g):
    return COLORS[ORDER.index(g) % len(COLORS)] if g in ORDER else "0.4"


def group_label(g, sep=" "):
    return LABEL.get(g, g).replace("\n", sep)


def fmt(v, scale=100, f="{:.1f}"):
    v = np.array([x for x in v if x is not None], float) * scale
    if not len(v):
        return "-"
    return f"{f.format(v.mean())} ± {f.format(v.std(ddof=1) if len(v) > 1 else 0)} (n={len(v)})"


def table_T():
    info = json.load(open(HERE / "gz" / "worlds" / "indi_pick_place.json"))
    T = info["table_pose"]
    c, s = np.cos(T[3]), np.sin(T[3])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array(T[:3]), info


def ulog_hover(ulg, t0, t1):
    """controller residuals in [t0, t1] (sim s = ULog s): attitude error to the setpoint, position error estimate -
    setpoint, motor saturation share"""
    u = ULog(str(ulg), ["vehicle_attitude", "vehicle_attitude_setpoint", "vehicle_local_position",
                        "vehicle_local_position_setpoint", "actuator_motors"])
    d = {x.name: x.data for x in u.data_list}
    out = {}
    a, sp = d["vehicle_attitude"], d["vehicle_attitude_setpoint"]
    ta, ts = a["timestamp"] * 1e-6, sp["timestamp"] * 1e-6
    m = (ta >= t0) & (ta <= t1)
    if m.any():
        q = np.c_[[a[f"q[{i}]"] for i in range(4)]].T[m]
        k = np.clip(np.searchsorted(ts, ta[m]) - 1, 0, len(ts) - 1)
        qd = np.c_[[sp[f"q_d[{i}]"] for i in range(4)]].T[k]
        dot = np.abs(np.sum(q * qd, axis=1))
        err = np.degrees(2 * np.arccos(np.clip(dot, -1, 1)))
        out["att_err_max"], out["att_err_rms"] = float(err.max()), float(np.sqrt(np.mean(err ** 2)))
    lp, lsp = d["vehicle_local_position"], d["vehicle_local_position_setpoint"]
    tl, tsp = lp["timestamp"] * 1e-6, lsp["timestamp"] * 1e-6
    m = (tl >= t0) & (tl <= t1)
    if m.any():
        k = np.clip(np.searchsorted(tsp, tl[m]) - 1, 0, len(tsp) - 1)
        ex, ey, ez = lp["x"][m] - lsp["x"][k], lp["y"][m] - lsp["y"][k], lp["z"][m] - lsp["z"][k]
        ok = np.isfinite(ex) & np.isfinite(ez)
        exy = np.hypot(ex[ok], ey[ok])
        out["est_xy_rms"], out["est_xy_max"] = float(np.sqrt(np.mean(exy ** 2))), float(exy.max())
        out["est_z_rms"], out["est_z_max"] = float(np.sqrt(np.mean(ez[ok] ** 2))), float(np.abs(ez[ok]).max())
    am = d["actuator_motors"]
    tm = am["timestamp"] * 1e-6
    m = (tm >= t0) & (tm <= t1)
    if m.any():
        M = np.c_[[am[f"control[{c}]"] for c in range(4)]].T[m]
        out["motor_sat"] = float(np.mean(np.any((M > 0.99) | (M < 0.01), axis=1)))
    return out


def servo_stats(bag, active):
    """/servo/state and /servo/command against /joint_states"""
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    st = [json.loads(m.data) for _, m in read_bag(bag, "/servo/state", String)]
    if not st:
        return None
    t = np.array([s["t"] for s in st])
    out = {"samples": len(st), "compensated": float(np.mean([s["comp"] for s in st])),
           "why": {k: int(sum(s.get("why") == k for s in st)) for k in {s.get("why") for s in st} if k}}
    dt = np.diff(t)
    dt = dt[dt < 0.2]  # inside streaming windows
    out["rate_hz"] = float(1 / np.median(dt)) if len(dt) else None
    out["period_p95_ms"] = float(np.percentile(dt, 95) * 1e3) if len(dt) else None
    ages = np.array([s["truth_age"] for s in st if "truth_age" in s])
    out["truth_age_ms"] = [float(np.mean(ages) * 1e3), float(np.percentile(ages, 95) * 1e3)] if len(ages) else None
    comp = np.array([s["compute_ms"] for s in st])
    out["compute_ms"] = [float(comp.mean()), float(np.percentile(comp, 95))]
    dq = np.array([s["dq"] for s in st if "dq" in s])
    out["dq_max_rad"] = float(np.abs(dq).max()) if len(dq) else None
    stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # noqa: E731
    cmd = read_bag(bag, "/servo/command", JointState)
    js = read_bag(bag, "/joint_states", JointState)
    tc = np.array([stamp(m) for _, m in cmd])
    tj = np.array([stamp(m) for _, m in js])
    lags = []
    for j in ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3"):
        qc = np.array([dict(zip(m.name, m.position))[j] for _, m in cmd])
        qj = np.array([dict(zip(m.name, m.position)).get(j, np.nan) for _, m in js])
        grid = np.arange(tc[0], tc[-1], 0.005)
        grid = grid[np.interp(grid, tc[1:], np.diff(tc)) < 0.1]  # streaming windows only
        if len(grid) < 200 or np.ptp(qc) < 0.05:
            continue
        best = None
        for lag in np.arange(0.0, 1.5, 0.005):
            e = np.interp(grid - lag, tc, qc) - np.interp(grid, tj, qj)
            rms = float(np.sqrt(np.nanmean(e ** 2)))
            if best is None or rms < best[1]:
                best = (lag, rms)
        lags.append(best[0])
    out["actuation_lag_ms"] = float(np.mean(lags) * 1e3) if lags else None
    return out


def pick_run(ulg):
    from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, GRIPPER_JOINT, ArmModel
    from aerial_manip_sim.arm_motion import TASK_BASE_OFFSET
    js = mission(ulg)
    ev = js["events"]
    tag = Path(ulg).stem.rsplit("_", 2)[0]
    words = tag.split("_")
    comp = "gt" if "gt" in words else "none"
    bag = bag_for(ulg)
    tr = Truth(bag)
    Rt, tt, info = table_T()
    off = np.array(next((e["value"] for e in ev if e["event"] == "task_base_offset"), TASK_BASE_OFFSET), float)
    home_w = tt + Rt @ np.array([*HOME_TABLE, 0.0])

    def task_to_world(p, R, t):
        Rb, tb = arm_base_world(R, t)
        return Rb @ (np.asarray(p) - off) + tb
    model = ArmModel(tr.urdf)
    from analyze_contacts import episodes, load_contacts
    contacts = episodes(load_contacts(bag))
    run = {"name": Path(ulg).stem, "group": tag, "attempts": [],
           "pick_error": js.get("pick_error", js.get("error", ""))}
    verdict = next((e for e in reversed(ev) if e["event"] == "landing_verdict"), None)
    run["verdict_on_stand"] = bool(verdict and verdict["on_stand"])
    qd = tr.q_d
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qd[:, 1] ** 2 + qd[:, 2] ** 2), -1, 1)))
    run["max_tilt_deg"] = float(tilt.max())
    run["flipped"] = bool(tilt.max() > 60)
    run["final_from_start"] = float(np.hypot(*(tr.p_d[-1, :2] - tr.p_d[0, :2])))
    run["landed_truth"] = bool(not run["flipped"] and run["final_from_start"] < 0.05 and abs(tr.p_d[-1, 2] - tr.p_d[0, 2])
                               < 0.03)
    table = [c for c in contacts if c["kind"] == "table"]
    run["table_contacts"] = len(table)
    run["table_contact_s"] = round(sum(c["duration"] for c in table), 3)
    run["table_links"] = sorted({c["arm_link"] for c in table})
    for t_plan, obj, t_end in attempts(tr.states):
        a = {"t_plan": t_plan, "t_end": t_end}
        target = np.array([obj[0], obj[1], OBJECT_HEIGHT])
        R0, p0 = tr.drone(t_plan)
        target_w = tt + Rt @ target if comp == "gt" else task_to_world(target, R0, p0)
        a["input_err"] = float(np.hypot(*(target_w - tr.ball(t_plan))[:2]))
        k = [i for i in range(len(tr.t_j)) if t_plan <= tr.t_j[i] <= t_end]
        g = np.array([tr.q[i].get(GRIPPER_JOINT, 0.0) for i in k])
        opened = np.flatnonzero(g <= GRIP_OPEN_MAX)
        closing = [j for j in range(opened[0], len(g)) if g[j] > GRIP_OPEN_MAX] if len(opened) else []
        if closing:
            t_c = tr.t_j[k[closing[0] - 1]]
            a["t_close"] = t_c
            R1, p1 = tr.drone(t_c)
            q = tr.joints(t_c)
            tool_w = task_to_world(model.tool_point([q[j] for j in ARM_JOINTS]), R1, p1)
            ball_w = tr.ball(t_c)
            err = tool_w - ball_w
            a["ee_err_xy"], a["ee_err_z"] = float(np.hypot(*err[:2])), float(err[2])
            a["track_err"] = float(np.hypot(*(tool_w - target_w)[:2]))
            a["base_motion"] = float(np.hypot(*(arm_base_world(R1, p1)[1] - arm_base_world(R0, p0)[1])[:2]))
            zb = tr.p_b[(tr.t_b >= t_c) & (tr.t_b <= t_end), 2]
            a["hit"] = bool(len(zb) and zb.max() - ball_w[2] >= LIFT)
        else:
            a["hit"] = False
        eps = [c for c in table if t_plan <= c["start"] <= t_end]
        a["table_contacts"] = len(eps)
        run["attempts"].append(a)
    t_over = ev_time(ev, "over_table")
    t_done = ev_time(ev, "pick_done") or (run["attempts"][-1]["t_end"] if run["attempts"] else None)
    if t_over is not None and t_done is not None:
        run["hover"] = ulog_hover(ulg, t_over, t_done)
        m = (tr.t_d >= t_over) & (tr.t_d <= t_done)
        xy = tr.p_d[m, :2]
        run["hover"]["truth_xy_rms_about_mean"] = float(np.sqrt(np.mean(np.sum((xy - xy.mean(0)) ** 2, axis=1))))
        run["hover"]["truth_z_std"] = float(np.std(tr.p_d[m, 2]))
    ball = tr.ball(t_done if t_done else tr.t_b[-1])
    run["ball_final_home_err"] = float(np.hypot(*(ball[:2] - home_w[:2])))
    run["ball_home"] = run["ball_final_home_err"] <= SUCCESS_TOL
    run["success"] = run["ball_home"] and run["table_contacts"] == 0 and not run["flipped"]
    if comp == "gt":
        run["servo"] = servo_stats(bag, None)
    return run


def floor_run(ulg):
    js = mission(ulg)
    u = ULog(str(ulg), ["distance_sensor", "vehicle_attitude", "actuator_armed"])
    d = {x.name: x.data for x in u.data_list}
    r = d["distance_sensor"]
    tr, rng = r["timestamp"] * 1e-6, r["current_distance"]
    a = d["vehicle_attitude"]
    ta = a["timestamp"] * 1e-6
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (a["q[1]"] ** 2 + a["q[2]"] ** 2), -1, 1)))
    arm = d["actuator_armed"]
    tarm = arm["timestamp"] * 1e-6
    t_push = ev_time(js["events"], "floor_push")
    out = {"name": Path(ulg).stem, "ctrl": Path(ulg).stem.split("_")[2], "disarmed": js.get("disarmed"),
           "bridge_state": js.get("bridge_state"), "time_push_to_disarm": js.get("time_push_to_disarm")}
    if t_push is None:
        return out
    k = np.clip(np.searchsorted(ta, tr) - 1, 0, len(ta) - 1)
    h = np.where(np.isfinite(rng), rng * np.cos(np.radians(tilt[k])), np.inf) - 0.20
    m = (tr >= t_push) & (h < 0.08)
    t_contact = float(tr[m][0]) if m.any() else None
    disarm = tarm[(tarm >= t_push) & (arm["armed"] == 0)]
    t_disarm = float(disarm[0]) if len(disarm) else None
    out["t_contact_to_disarm"] = t_disarm - t_contact if t_contact is not None and t_disarm is not None else None
    w = (ta >= t_push) & (ta <= (t_disarm or ta[-1]))
    out["max_tilt_before_disarm"] = float(tilt[w].max()) if w.any() else None
    log = Path(ulg).with_suffix(".launch.log")
    reason = re.findall(r"ground monitor: (.*?) \(mode", log.read_text()) if log.exists() else []
    out["reason"] = reason[0] if reason else None
    return out


def tables(runs):
    by = {g: [r for r in runs if r["group"] == g] for g in GROUPS}
    alla = {g: [a for r in by[g] for a in r["attempts"]] for g in GROUPS}
    lines = ["| | " + " | ".join(group_label(g) for g in GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]

    def row(label, cells):
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    n = lambda g, f: f"{sum(bool(f(r)) for r in by[g])}/{len(by[g])}"  # noqa: E731
    row("**success** (ball home ≤ 2 cm, no table contact, no flip)", [n(g, lambda r: r["success"]) for g in GROUPS])
    row("ball back home ≤ 2 cm", [n(g, lambda r: r["ball_home"]) for g in GROUPS])
    row("runs with arm-table contact", [n(g, lambda r: r["table_contacts"]) for g in GROUPS])
    row("flipped", [n(g, lambda r: r["flipped"]) for g in GROUPS])
    row("landed on the stand: truth / verdict (drone data)",
        [f"{n(g, lambda r: r['landed_truth'])} / {n(g, lambda r: r['verdict_on_stand'])}" for g in GROUPS])
    row("attempts / run", [fmt([len(r["attempts"]) for r in by[g]], 1) for g in GROUPS])
    row("grasp hit, all attempts", [f"{sum(a['hit'] for a in alla[g])}/{len(alla[g])}" for g in GROUPS])
    for key, label in (("ee_err_xy", "end effector - true ball, horizontal [cm]"),
                       ("ee_err_z", "end effector - true ball, vertical [cm]"),
                       ("input_err", "planner target - true ball at plan [cm]"),
                       ("track_err", "end effector - planner target at grasp [cm]"),
                       ("base_motion", "arm base motion plan -> grasp [cm]")):
        row(label, [fmt([a.get(key) for a in alla[g]]) for g in GROUPS])
    for key, label, sc in (("truth_xy_rms_about_mean", "hover truth xy RMS about the mean [cm]", 100),
                           ("truth_z_std", "hover truth z std [cm]", 100),
                           ("est_xy_rms", "position tracking xy RMS (estimate - setpoint) [cm]", 100),
                           ("est_xy_max", "position tracking xy max [cm]", 100),
                           ("est_z_rms", "position tracking z RMS [cm]", 100),
                           ("est_z_max", "position tracking z max [cm]", 100),
                           ("att_err_rms", "attitude error RMS [deg]", 1),
                           ("att_err_max", "attitude error max [deg]", 1),
                           ("motor_sat", "motor saturation [% of samples]", 100)):
        row(label, [fmt([r["hover"].get(key) for r in by[g] if "hover" in r], sc, "{:.2f}") for g in GROUPS])
    return "\n".join(lines)


def servo_table(runs):
    gs = [g for g in GROUPS if any(r.get("servo") for r in runs if r["group"] == g)]
    if not gs:
        return ""
    by = {g: [r["servo"] for r in runs if r["group"] == g and r.get("servo")] for g in gs}
    lines = ["| servo | " + " | ".join(group_label(g) for g in gs) + " |", "|---" * (len(gs) + 1) + "|"]
    for lab, key, sc, f in servo_rows():
        lines.append(f"| {lab} | " + " | ".join(fmt([key(x) for x in by[g]], sc, f) for g in gs) + " |")
    return "\n".join(lines)


def servo_rows():
    t = lambda k, i: lambda x: x[k][i] if x.get(k) else None  # noqa: E731
    return [("sample rate [Hz]", lambda x: x["rate_hz"], 1, "{:.1f}"),
            ("period p95 [ms]", lambda x: x["period_p95_ms"], 1, "{:.1f}"),
            ("truth pose age at the command, mean [ms]", t("truth_age_ms", 0), 1, "{:.1f}"),
            ("truth pose age, p95 [ms]", t("truth_age_ms", 1), 1, "{:.1f}"),
            ("compute time, mean [ms]", t("compute_ms", 0), 1, "{:.2f}"),
            ("actuation lag command -> /joint_states [ms]", lambda x: x["actuation_lag_ms"], 1, "{:.0f}"),
            ("compensated samples [%]", lambda x: x["compensated"], 100, "{:.1f}"),
            ("largest correction [rad]", lambda x: x["dq_max_rad"], 1, "{:.3f}")]


def plot(runs, out, suptitle):
    fig, axes = plt.subplots(1, 3, figsize=(max(14, 3.3 * len(GROUPS) + 1), 4.4))
    for gi, g in enumerate(GROUPS):
        att = [a for r in runs if r["group"] == g for a in r["attempts"] if "ee_err_xy" in a]
        x = gi + np.linspace(-0.2, 0.2, max(len(att), 1))[:len(att)]
        for ax, key in zip(axes[:2], ("ee_err_xy", "base_motion")):
            for xi, a in zip(x, att):
                ax.scatter(xi, 100 * a[key], color=color(g), marker="o" if a["hit"] else "x", s=45, lw=1.5)
        rr = [r for r in runs if r["group"] == g]
        ok = sum(r["success"] for r in rr)
        axes[2].bar(gi, ok, color=color(g), width=0.6)
        axes[2].text(gi, ok + 0.05, f"{ok}/{len(rr)}", ha="center", fontsize=9)
    ticks = [group_label(g, "\n") for g in GROUPS]
    for ax, title in zip(axes, ("end effector - true ball at grasp [cm]", "arm base motion plan -> grasp [cm]",
                                "runs: ball home, no table contact, no flip")):
        ax.set_xticks(range(len(GROUPS)), ticks, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
        ax.set_ylim(bottom=0)
    axes[2].set_ylim(0, 3.5)
    axes[0].axhline(1.0, color="0.4", lw=1, ls="--")
    axes[0].text(len(GROUPS) - 0.55, 1.05, "~capture", fontsize=7, ha="right", color="0.3")
    axes[0].scatter([], [], color="0.4", marker="o", label="hit (ball carried)")
    axes[0].scatter([], [], color="0.4", marker="x", label="miss")
    axes[0].legend(fontsize=8)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="*")
    ap.add_argument("--floor", nargs="*", default=[])
    ap.add_argument("--out", default=str(HERE / "results" / "phase6c"))
    ap.add_argument("--title", default="Phase 6 C: original pipeline vs base-motion compensation with the ground truth "
                                       "pose (nav gps, ball task (0, -0.19))")
    a = ap.parse_args()
    out = {}
    if a.ulogs:
        runs = [pick_run(u) for u in a.ulogs]
        GROUPS[:] = sorted({r["group"] for r in runs}, key=lambda g: (ORDER.index(g) if g in ORDER else 99, g))
        print(tables(runs))
        print()
        print(servo_table(runs))
        plot(runs, Path(a.out + "_pick.png"), a.title)
        out["pick"] = runs
    if a.floor:
        fl = [floor_run(u) for u in a.floor]
        print("\n| run | disarmed | first contact -> disarm [s] | max tilt before [deg] | reason |\n|---|---|---|---|---|")
        for f in fl:
            c2d = f.get("t_contact_to_disarm")
            print(f"| {f['name']} | {f['disarmed']} | {c2d if c2d is None else round(c2d, 2)} | "
                  f"{f.get('max_tilt_before_disarm') and round(f['max_tilt_before_disarm'], 1)} | {f.get('reason')} |")
        out["floor"] = fl
    Path(a.out + ".json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

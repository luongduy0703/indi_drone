#!/usr/bin/env python3
"""Phase 6 B: pick-and-return flights (mission pick), per grasp attempt, against Gazebo ground truth.

    python3 analyze_phase6b_pick.py logs/b2_pick_*.ulg [--plot results/phase6b_pick.png]

Inputs per run: <stem>.mission.json, rosbag logs/bags/<tag>_<stamp> (bag time = sim time) with /truth/drone_pose,
/truth/ball_pose (arm_motion, Gazebo pose/info, world ENU), /joint_states, /task/state, /task/robot_description,
/arm/at_work. Group from the tag: b2_pick_<est|gt>_<pid|indi>.

Per attempt (task_manager "RETURNING: object at (x, y), attempt k" .. next state):
  t_plan  the RETURNING message; the planner target is (x, y, object_height) in the task frame
  t_close the gripper starts closing (Revolute_Joint_Active leaves the open position)
  tool point = assarm_task ArmModel.tool_point(arm at t_close, gripper closed) (what the IK places on the target)
  task frame -> world with the TRUE drone pose (arm_motion geometry: ARM_MOUNT, BASE_LINK_Z, TASK_BASE_OFFSET)
  ee_err      tool point - true ball centre at t_close (world), horizontal and vertical
  input_err   planner target - true ball in the true task frame at t_plan (estimate + perception), horizontal
  base_motion world shift of the planner target between t_plan and t_close (drone moved under the arm), horizontal
  track_err   tool point - planner target in the task frame (IK + joint tracking), horizontal
  hit         the true ball rises >= 2 cm after t_close (carried); success = ball within 2 cm of home at the end
  drift       true drone xy during the attempt: max distance from the start, RMS about the mean
  clearance   min arm - landing gear distance over the attempt (gz/x500_arm/gear_clearance.py, 5 Hz)
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

from analyze_phase6b import bag_for, ev_time, mission, read_bag

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "gz" / "x500_arm"))
HOME_TABLE = np.array([0.0, -0.12])  # assarm_task task.yaml home_xy (table frame)
OBJECT_HEIGHT = 0.025
GRIP_OPEN_MAX = 0.05
LIFT = 0.02
SUCCESS_TOL = 0.02
GROUPS = [("est", "pid"), ("est", "indi"), ("gt", "indi")]
COLORS = {("est", "pid"): "tab:blue", ("est", "indi"): "tab:red", ("gt", "indi"): "tab:orange"}


def quat_matrix(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Truth:
    """time series from the bag, sampled by nearest preceding message"""

    def __init__(self, bag):
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Bool, String
        stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9  # noqa: E731
        d = read_bag(bag, "/truth/drone_pose", PoseStamped)
        self.t_d = np.array([stamp(m) for _, m in d])
        self.p_d = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in d])
        self.q_d = np.array([[m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z]
                             for _, m in d])
        b = read_bag(bag, "/truth/ball_pose", PoseStamped)
        self.t_b = np.array([stamp(m) for _, m in b])
        self.p_b = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in b])
        js = read_bag(bag, "/joint_states", JointState)
        self.t_j = np.array([stamp(m) for _, m in js])
        self.q = [dict(zip(m.name, m.position)) for _, m in js]
        self.states = [(t, m.data) for t, m in read_bag(bag, "/task/state", String)]
        self.at_work = [(t, m.data) for t, m in read_bag(bag, "/arm/at_work", Bool)]
        desc = read_bag(bag, "/task/robot_description", String)
        self.urdf = desc[0][1].data if desc else None

    @staticmethod
    def idx(t_arr, t):
        return int(np.clip(np.searchsorted(t_arr, t, side="right") - 1, 0, len(t_arr) - 1))

    def drone(self, t):
        i = self.idx(self.t_d, t)
        return quat_matrix(*self.q_d[i]), self.p_d[i]

    def ball(self, t):
        return self.p_b[self.idx(self.t_b, t)]

    def joints(self, t):
        return self.q[self.idx(self.t_j, t)]


def arm_base_world(R, t):
    from aerial_manip_sim.arm_model import rot_axis
    from aerial_manip_sim.arm_motion import ARM_MOUNT, BASE_LINK_Z
    Rm, mt = rot_axis([0, 0, 1], ARM_MOUNT[3]), np.array(ARM_MOUNT[:3])
    return R @ Rm, t + R @ (mt + np.array([0, 0, BASE_LINK_Z]))


def task_to_world(p_task, R, t):
    from aerial_manip_sim.arm_motion import TASK_BASE_OFFSET
    Rb, tb = arm_base_world(R, t)
    return Rb @ (np.asarray(p_task) - np.array(TASK_BASE_OFFSET)) + tb


def world_to_task(p_w, R, t):
    from aerial_manip_sim.arm_motion import TASK_BASE_OFFSET
    Rb, tb = arm_base_world(R, t)
    return Rb.T @ (np.asarray(p_w) - tb) + np.array(TASK_BASE_OFFSET)


def attempts(states):
    """[(t_plan, (x, y), t_end)] from the task_manager state stream"""
    out = []
    for i, (t, s) in enumerate(states):
        m = re.match(r"RETURNING: object at \(([-+\d.]+), ([-+\d.]+)\), attempt (\d+)", s)
        if m:
            t_end = next((t2 for t2, s2 in states[i + 1:] if not s2.startswith("RETURNING")), states[-1][0])
            out.append((t, (float(m.group(1)), float(m.group(2))), t_end))
    return out


def run_metrics(ulg, gear):
    from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, GRIPPER_JOINT, ArmModel
    js = mission(ulg)
    ev = js["events"]
    tag = Path(ulg).stem.rsplit("_", 2)[0]
    src, ctrl = tag.split("_")[-2:]
    bag = bag_for(ulg)
    tr = Truth(bag)
    import json
    info = json.load(open(Path(__file__).parent / "gz" / "worlds" / "indi_pick_place.json"))
    T = info["table_pose"]
    c, s = np.cos(T[3]), np.sin(T[3])
    home_w = np.array([T[0] + c * HOME_TABLE[0] - s * HOME_TABLE[1], T[1] + s * HOME_TABLE[0] + c * HOME_TABLE[1]])
    model = ArmModel(tr.urdf)
    try:
        from analyze_contacts import episodes, load_contacts
        contacts = episodes(load_contacts(bag)) or None
    except Exception:  # noqa: BLE001  (no contact topic in round 2 bags)
        contacts = None
    run = {"name": Path(ulg).stem, "group": (src, ctrl), "landed_reported": js["landed_on_stand"],
           "pick_error": js.get("pick_error", js.get("error", "")), "attempts": []}
    # mission's "landed" is the bridge back in IDLE: after a flip the EKF can be far off and the bridge "lands"
    # somewhere else; judge with the truth: never tilted > 60 deg and back within 5 cm of the start (the stand)
    qd = tr.q_d
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qd[:, 1] ** 2 + qd[:, 2] ** 2), -1, 1)))
    run["max_tilt_deg"] = float(tilt.max())
    run["flipped"] = bool(tilt.max() > 60)
    run["t_flip"] = float(tr.t_d[np.argmax(tilt > 60)]) if run["flipped"] else None
    run["final_from_start"] = float(np.hypot(*(tr.p_d[-1, :2] - tr.p_d[0, :2])))
    run["landed"] = bool(js["landed_on_stand"] and not run["flipped"] and run["final_from_start"] < 0.05)
    for t_plan, obj, t_end in attempts(tr.states):
        a = {"t_plan": t_plan}
        target_task = np.array([obj[0], obj[1], OBJECT_HEIGHT])
        R0, p0 = tr.drone(t_plan)
        a["input_err"] = float(np.linalg.norm((target_task - world_to_task(tr.ball(t_plan), R0, p0))[:2]))
        # gripper closing: first rise above the open position after being open
        k = [i for i in range(len(tr.t_j)) if t_plan <= tr.t_j[i] <= t_end]
        g = np.array([tr.q[i].get(GRIPPER_JOINT, 0.0) for i in k])
        opened = np.flatnonzero(g <= GRIP_OPEN_MAX)
        closing = [j for j in range(opened[0], len(g)) if g[j] > GRIP_OPEN_MAX] if len(opened) else []
        if closing:
            t_c = tr.t_j[k[closing[0] - 1]]
            a["t_close"] = t_c
            R1, p1 = tr.drone(t_c)
            q = tr.joints(t_c)
            tool_task = model.tool_point([q[j] for j in ARM_JOINTS])
            tool_w = task_to_world(tool_task, R1, p1)
            ball_w = tr.ball(t_c)
            err = tool_w - ball_w
            a["ee_err_xy"], a["ee_err_z"] = float(np.hypot(*err[:2])), float(err[2])
            shift = (task_to_world(target_task, R1, p1) - task_to_world(target_task, R0, p0))[:2]
            a["base_motion"] = float(np.linalg.norm(shift))
            a["ee_err_vec"], a["base_motion_vec"] = err[:2].tolist(), shift.tolist()
            a["track_err"] = float(np.linalg.norm((tool_task - target_task)[:2]))
            zb = tr.p_b[(tr.t_b >= t_c) & (tr.t_b <= t_end), 2]
            a["hit"] = bool(len(zb) and zb.max() - ball_w[2] >= LIFT)
        else:
            a["hit"] = False
        a["ball_home_err"] = float(np.hypot(*(tr.ball(t_end + 1.0)[:2] - home_w)))
        a["success"] = a["ball_home_err"] <= SUCCESS_TOL
        m = (tr.t_d >= t_plan) & (tr.t_d <= t_end)
        xy = tr.p_d[m, :2]
        a["drift_max"] = float(np.hypot(*(xy - xy[0]).T).max())
        a["drift_rms"] = float(np.sqrt(np.mean(np.sum((xy - xy.mean(0)) ** 2, axis=1))))
        a["clearance"] = min(gear(tr.joints(t))[0] for t in np.arange(t_plan, t_end, 0.2))
        if contacts is not None:  # arm contact sensors (bags from round 3 on)
            eps = [e for e in contacts if t_plan <= e["start"] <= t_end]
            a["contacts"] = {k: round(sum(e["duration"] for e in eps if e["kind"] == k), 3)
                             for k in sorted({e["kind"] for e in eps})}
        run["attempts"].append(a)
    t_over, t_done = ev_time(ev, "over_table"), ev_time(ev, "pick_done") or max(e["t"] for e in ev)
    if t_over is not None:  # relay gate over the table
        ts = np.arange(t_over, t_done, 0.05)
        aw = [(t, v) for t, v in tr.at_work]
        state = [next((v for t2, v in reversed(aw) if t2 <= t), False) for t in ts]
        run["gate_open"] = float(np.mean(state))
        run["gate_opens"] = int(sum(1 for (_, a1), (t2, a2) in zip(aw, aw[1:]) if a2 and not a1 and t_over <= t2 <= t_done))
    run["ball_final_home_err"] = float(np.hypot(*(tr.ball(t_done)[:2] - home_w)))
    run["success"] = run["ball_final_home_err"] <= SUCCESS_TOL
    return run


def fmt(v, scale=100, f="{:.1f}"):
    v = np.array(v, float) * scale
    if not len(v):
        return "-"
    return f"{f.format(v.mean())} ± {f.format(v.std(ddof=1) if len(v) > 1 else 0)} (n={len(v)})"


def tables(runs):
    lines = ["| | " + " | ".join(f"{c.upper()} {s}" for s, c in GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    by = {g: [r for r in runs if r["group"] == g] for g in GROUPS}
    first = {g: [r["attempts"][0] for r in by[g] if r["attempts"]] for g in GROUPS}
    alla = {g: [a for r in by[g] for a in r["attempts"]] for g in GROUPS}

    def row(label, cells):
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    row("runs: ball back home (≤ 2 cm) at the end", [f"{sum(r['success'] for r in by[g])}/{len(by[g])}" for g in GROUPS])
    row("landed on the stand (truth: back within 5 cm, never flipped)",
        [f"{sum(r['landed'] for r in by[g])}/{len(by[g])}" for g in GROUPS])
    row("flipped (tilt > 60 deg)", [f"{sum(r['flipped'] for r in by[g])}/{len(by[g])}" for g in GROUPS])
    row("attempts / run", [fmt([len(r["attempts"]) for r in by[g]], 1) for g in GROUPS])
    row("grasp hit (ball carried), all attempts", [f"{sum(a['hit'] for a in alla[g])}/{len(alla[g])}" for g in GROUPS])
    row("first attempt: hit", [f"{sum(a['hit'] for a in first[g])}/{len(first[g])}" for g in GROUPS])
    for key, label in (("ee_err_xy", "end effector - true ball, horizontal, at gripper close [cm]"),
                       ("ee_err_z", "end effector - true ball, vertical [cm]"),
                       ("input_err", "  planner input error (estimate + perception) [cm]"),
                       ("base_motion", "  target shift by drone motion, plan -> close [cm]"),
                       ("track_err", "  arm tracking (tool point - target, arm frame) [cm]"),
                       ("drift_max", "drone drift during the attempt, max [cm]"),
                       ("drift_rms", "drone drift during the attempt, RMS [cm]"),
                       ("clearance", "min arm - landing gear clearance [cm]")):
        row(label + " (all attempts)", [fmt([a[key] for a in alla[g] if key in a]) for g in GROUPS])
    row("relay gate open over the table [% of time]", [fmt([r["gate_open"] for r in by[g] if "gate_open" in r]) for g in GROUPS])
    row("gate openings over the table", [fmt([r["gate_opens"] for r in by[g] if "gate_opens" in r], 1) for g in GROUPS])
    return "\n".join(lines)


def plot(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for gi, g in enumerate(GROUPS):
        att = [a for r in runs if r["group"] == g for a in r["attempts"] if "ee_err_xy" in a]
        x = gi + np.linspace(-0.15, 0.15, max(len(att), 1))[:len(att)]
        for ax, key in zip(axes, ("ee_err_xy", "base_motion", "drift_max")):
            for xi, a in zip(x, att):
                ax.scatter(xi, 100 * a[key], color=COLORS[g], marker="o" if a["hit"] else "x", s=40)
    for ax, title in zip(axes, ("end effector - ball at grasp [cm]", "target shift by drone motion [cm]",
                                "drone drift during attempt, max [cm]")):
        ax.set_xticks(range(len(GROUPS)), [f"{c.upper()}\n{s}" for s, c in GROUPS])
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
    axes[0].scatter([], [], color="0.4", marker="o", label="hit (ball carried)")
    axes[0].scatter([], [], color="0.4", marker="x", label="miss")
    axes[0].legend(fontsize=8)
    fig.suptitle("pick attempts (ground truth), est = pose from the EKF, gt = Gazebo pose", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--plot", default="results/phase6b_pick.png")
    ap.add_argument("--json", help="per run / attempt metrics (m) to this file")
    a = ap.parse_args()
    from gear_clearance import GearClearance
    gear = GearClearance()
    runs = [run_metrics(f, gear) for f in sorted(a.ulogs)]
    for r in runs:
        print(r["name"], "success" if r["success"] else "FAIL", f"final {100 * r['ball_final_home_err']:.1f} cm",
              f"landed {r['landed']} (reported {r['landed_reported']}), flipped {r['flipped']} at {r['t_flip']}",
              r["pick_error"][:80])
        for a_ in r["attempts"]:
            print("   ", {k: (round(v * 100, 1) if isinstance(v, float) and k not in ("t_plan", "t_close") else v)
                          for k, v in a_.items()})
    print(tables(runs))
    if a.json:
        import json
        Path(a.json).write_text(json.dumps(runs, indent=1, default=float))
    plot(runs, a.plot)
    print("plot:", a.plot)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P7-3 round 3 (2026-10-29): the onboard visual servoing pick runs (aerial_manip_ws tools/run_p71_campaign.sh servo:
comp:=vision, perception:=servo, EV 1 cm, no ground truth in the loop) against the ground truth of the bag.

Per run (sim time):
  close start   first time after the first RETURNING that the gripper joint (Revolute_Joint_Active) passes 0.05 rad
  pick          ball put back (task_manager "COOLDOWN: object put back"), the ball lifted >= 3 cm by the arm while
                RETURNING and held off the table (>= HOLD_DZ above its rest) for >= HOLD_S s without a break (round
                4, 2026-10-29: off the table it can only be in the gripper; ">= 3 cm for 2 s" would measure the task
                trajectory, which lifts 4-6 cm and starts lowering to the home point ~2 s later), and its final place
                within 3 cm of the home point (0, -0.12)
  slip          tool point - ball (z) at the closing end and at the highest ball, and the tool's own lift: a ball
                lifted less than the tool slid down in the fingers (round 6)
  closing       over the finger closing (close start .. + CLOSE_WIN): true tool point - ball (mean, max) and the
                peak-to-peak of the measured J2 / J3 angles (the plan is still there: what moves is the compensation)
  error         true tool point (closed-pad centre, assarm kinematics of /task/robot_description, true drone pose) -
                true ball centre, table frame, at the close start: horizontal and vertical
  measured [%]  approach + closing (RETURNING start .. close start + 1.2 s): images processed per rendered image
                (30 Hz), camera pose valid (>= 2 table markers), gripper marker residual, ball good sample (share >=
                0.8), LD06 height correction; arm_servo samples on the vision pose (the rest on the EV fallback)
  record        /vision/state rec at the close start: time of the last good ball sample before the gripper hid it,
                frozen or not; record - true ball (xy); the LD06 ball z fits behind its z
  drift         true base_link displacement from the record time to the close start (xy, z), and the EV estimate's
                error growth is not needed: the record is in the table marker frame
  servo         J1-J4 shaft - the command the servo acts on at the close start (/servo_model/state: position -
                effort), the dead band error, and the tool point it moves (FK, table frame); arm_servo's arm base - the
                true one at the close start (its pose error); the one-sided approach direction of arm_servo (round 6 (a))
  vision pose   base_link from /vision/drone_pose - truth (xy, z) over the approach + closing; gripper marker residual

usage: source ~/INDI_drone/aerial_manip_ws/install/setup.bash
       python3 analyze_servo.py --out results/p73s_servo 'logs/p73s_servo_pick_*.mission.json'
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "gz" / "x500_arm"))
import make_x500_arm as gen  # noqa: E402
from analyze_phase6b import read_bag  # noqa: E402
from aerial_manip_sim.arm_motion import ARM_MOUNT, BASE_LINK_Z, TASK_BASE_OFFSET  # noqa: E402
from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, ArmModel  # noqa: E402

WORLD_JSON = HERE / "gz" / "worlds" / "indi_pick_place_servo.json"
HOME = np.array([0.0, -0.12])
HOVER_UP = 0.04  # launch default (task_base_offset z)
HOLD_S, HOLD_DZ = 2.0, 0.01  # s, m: ball held off the table (round 4 pick criterion)
CLOSE_WIN = 0.8  # s, the fingers closing (the joint reaches about 0.9 rad in 0.8-1.0 s)


def quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def stamp(m):
    return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec


def poses(bag, topic):
    from geometry_msgs.msg import PoseStamped
    d = read_bag(bag, topic, PoseStamped)
    t = np.array([stamp(m) for _, m in d])
    p = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in d])
    R = [quat_R(m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z) for _, m in d]
    return t, p, R


def at(t_arr, t):
    return min(int(np.searchsorted(t_arr, t)), len(t_arr) - 1)


def run(js_path):
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    js = json.loads(Path(js_path).read_text())
    tag, day, hms = Path(js_path).name[:-len(".mission.json")].rsplit("_", 2)
    bags = sorted((HERE / "logs" / "bags").glob(f"{tag}_{day}_*"),
                  key=lambda b: abs(int(b.name.rsplit("_", 1)[1]) - int(hms)))
    bag = bags[0]
    info = json.loads(WORLD_JSON.read_text())
    T = info["table_pose"]
    Rt, tt = gen.rot_axis([0, 0, 1], T[3]), np.array(T[:3], float)
    R_m, t_m = gen.rot_axis([0, 0, 1], ARM_MOUNT[3]), np.array(ARM_MOUNT[:3], float)
    off = np.array(TASK_BASE_OFFSET, float) + [0, 0, HOVER_UP]
    model = ArmModel(read_bag(bag, "/task/robot_description", String)[0][1].data)
    td, pd, Rd = poses(bag, "/truth/drone_pose")
    tb, pb, _ = poses(bag, "/truth/ball_pose")
    tv, pv, Rv = poses(bag, "/vision/drone_pose")
    J = read_bag(bag, "/joint_states", JointState)
    tj = np.array([stamp(m) for _, m in J])
    qj = [dict(zip(m.name, m.position)) for _, m in J]
    vs = [json.loads(m.data) for _, m in read_bag(bag, "/vision/state", String)]
    ss = [json.loads(m.data) for _, m in read_bag(bag, "/servo/state", String)]

    def base_table(p, R):
        """base_link and arm base in the table frame from a model origin pose (world)"""
        bl = p + R @ [0, 0, BASE_LINK_Z]
        return Rt.T @ (bl - tt), Rt.T @ R
    states = [(e["t"], e.get("state", "")) for e in js["events"] if e["event"] == "task_state"]
    t_ret = next((t for t, s in states if s.startswith("RETURNING")), None)
    put_back = any(s.startswith("COOLDOWN: object put back") for _, s in states)
    out = {"run": bag.name, "put_back": put_back, "landed_on_stand": js.get("landed_on_stand"),
           "seed": (js.get("meta") or {}).get("seed")}  # run_mission.sh metadata (from 2026-10-29 round 5)
    if t_ret is None:
        return {**out, "pick": False, "why": "no RETURNING"}
    qa = np.array([q.get("Revolute_Joint_Active", 0.0) for q in qj])
    k = np.flatnonzero((tj > t_ret) & (qa > 0.05))
    if not len(k):
        return {**out, "pick": False, "why": "gripper never closed"}
    t_close = float(tj[k[0]])
    t_end = t_close + 1.2
    # pick: lifted and back home
    t_cool = next((t for t, s in states if s.startswith("COOLDOWN") and t > t_ret), tb[-1])
    wb = (tb >= t_ret) & (tb <= t_cool)
    z_rest = Rt.T @ (pb[at(tb, t_ret)] - tt)
    zb = (pb[wb] - tt) @ Rt[:, 2] - z_rest[2] if wb.any() else np.zeros(1)
    lifted = float(np.max(zb))
    up, held, t0 = tb[wb] if wb.any() else np.zeros(1), 0.0, None
    for t_, z_ in zip(up, zb):  # longest stretch off the table
        if z_ >= HOLD_DZ:
            t0 = t_ if t0 is None else t0
            held = max(held, t_ - t0)
        else:
            t0 = None
    final = Rt.T @ (pb[-1] - tt)
    out.update(lifted_m=lifted, held_s=float(held), final_from_home_m=float(np.linalg.norm(final[:2] - HOME)))
    out["pick"] = bool(put_back and lifted >= 0.03 and held >= HOLD_S and out["final_from_home_m"] < 0.03)

    def tool_true(t):
        i = at(td, t)
        bl, Rb = base_table(pd[i], Rd[i])
        Ra, ta = Rb @ R_m, bl + Rb @ t_m
        q = qj[at(tj, t)]
        return ta + Ra @ (model.tool_point([q[j] for j in ARM_JOINTS]) - off)

    ball_c = Rt.T @ (pb[at(tb, t_close)] - tt)
    e = tool_true(t_close) - ball_c
    out.update(t_ret=t_ret, t_close=t_close, err_xy_m=float(np.hypot(*e[:2])), err_z_m=float(e[2]),
               err_vec=[float(v) for v in e])
    # over the finger closing (0 .. CLOSE_WIN s after the close start): the tool point moves with the compensation
    ec = np.array([tool_true(t) - ball_c for t in np.arange(t_close, t_close + CLOSE_WIN, 0.02)])
    out["closing"] = {"xy_mean_m": float(np.mean(np.hypot(ec[:, 0], ec[:, 1]))),
                      "xy_max_m": float(np.max(np.hypot(ec[:, 0], ec[:, 1]))), "z_mean_m": float(np.mean(ec[:, 2]))}
    mc = (tj >= t_close) & (tj <= t_close + CLOSE_WIN)
    q23 = np.array([[q[j] for j in ARM_JOINTS[1:3]] for q, m in zip(qj, mc) if m])
    out["closing"]["q23_p2p_deg"] = float(np.degrees(np.max(np.ptp(q23, axis=0)))) if len(q23) else None
    tr = np.arange(-1.0, CLOSE_WIN, 0.02)
    out["trace"] = [[float(t), float(np.hypot(*(tool_true(t_close + t) - ball_c)[:2]))] for t in tr]
    # slip (round 6, low priority): tool point - ball, z, at the closing end and at the highest ball; the tool's lift
    if wb.any():
        t_top = float(up[int(np.argmax(zb))])
        rel = lambda t: float((tool_true(t) - Rt.T @ (pb[at(tb, t)] - tt))[2])  # noqa: E731
        t1 = t_close + CLOSE_WIN
        out["slip"] = {"t_top": t_top, "rel_z_close_m": rel(t1), "rel_z_top_m": rel(t_top),
                       "tool_lift_m": float(tool_true(t_top)[2] - tool_true(t1)[2])}
    # measured [%] over approach + closing
    w = [s for s in vs if t_ret <= s["t"] < t_end]
    dur = t_end - t_ret
    n = max(len(w), 1)
    out["meas"] = {"images_per_rendered": len(w) / (30.0 * dur),
                   "pose": sum(bool(s.get("pose")) for s in w) / n,
                   "grip_marker": sum("grip" in s and not s.get("grip_rejected") for s in w) / n,
                   "ball_good": sum(s.get("ball", [0, 0, 0])[2] >= 0.8 for s in w if "ball" in s) / n,
                   "lidar_dz": sum("dz" in s for s in w) / n,
                   "proc_ms": float(np.mean([s["ms"] for s in w if "ms" in s])) if w else None}
    sw = [s for s in ss if t_ret <= s["t"] < t_end and "pose" in s]
    # vision (round 3) / fused (round 4: odometry + vision offset, with a vision pose within vision_timeout)
    out["meas"]["servo_vision"] = sum(s["pose"] in ("vision", "fused") for s in sw) / max(len(sw), 1)
    ages = [s["truth_age"] for s in ss if t_ret <= s["t"] < t_end and "truth_age" in s]
    out["pose_age"] = {"mean_s": float(np.mean(ages)) if ages else None, "max_s": float(np.max(ages)) if ages else None,
                       "stale": sum("stale" in s.get("why", "") for s in ss if t_ret <= s["t"] < t_end) /
                       max(sum(t_ret <= s["t"] < t_end for s in ss), 1)}
    # record at the close start
    rec = next((s["rec"] for s in reversed([s for s in vs if s["t"] <= t_close]) if "rec" in s), None)
    if rec is not None:
        t_rec = rec[0]
        ball_rec_true = Rt.T @ (pb[at(tb, t_rec)] - tt)
        i0, i1 = at(td, t_rec), at(td, t_close)
        b0, _ = base_table(pd[i0], Rd[i0])
        b1, _ = base_table(pd[i1], Rd[i1])
        dev = np.array([base_table(pd[i], Rd[i])[0] for i in range(i0, i1 + 1)]) - b0 if i1 >= i0 else np.zeros((1, 3))
        out["record"] = {"t_rec": t_rec, "dt_to_close_s": t_close - t_rec, "frozen": rec[5], "z_fits": rec[4],
                         "rec_err_xy_m": float(np.hypot(rec[1] - ball_rec_true[0], rec[2] - ball_rec_true[1])),
                         "rec_z_err_m": float(rec[3] - ball_rec_true[2]),
                         "drift_xy_m": float(np.hypot(*(b1 - b0)[:2])), "drift_z_m": float((b1 - b0)[2]),
                         "drift_max_xy_m": float(np.max(np.hypot(dev[:, 0], dev[:, 1])))}
    # vision pose error (base_link) over approach + closing
    mv = (tv >= t_ret) & (tv < t_end)
    if mv.any():
        ev = []
        for i in np.flatnonzero(mv):
            bv, _ = base_table(pv[i], Rv[i])
            j = at(td, tv[i])
            bt, _ = base_table(pd[j], Rd[j])
            ev.append(bv - bt)
        ev = np.array(ev)
        out["vision_pose_err"] = {"xy_mean_m": float(np.mean(np.hypot(ev[:, 0], ev[:, 1]))),
                                  "xy_max_m": float(np.max(np.hypot(ev[:, 0], ev[:, 1]))),
                                  "z_mean_m": float(np.mean(ev[:, 2])), "z_std_m": float(np.std(ev[:, 2])),
                                  "z_jump_std_m": float(np.std(np.diff(ev[:, 2]))) if len(ev) > 2 else None}
    res = [s["grip"][1:3] for s in w if "grip" in s and not s.get("grip_rejected")]
    out["residual_xy_mean_m"] = float(np.mean(np.hypot(*np.array(res).T))) if res else None
    shifts = [s["shift"] for s in ss if t_ret <= s["t"] < t_end and "shift" in s]
    out["shift_at_close"] = next((s["shift"] for s in reversed([s for s in ss if s["t"] <= t_close]) if "shift" in s),
                                 None)
    out["n_shift_samples"] = len(shifts)
    # round 6 (a): J2 / J3 shaft - the command the servo acts on (servo_model, dead band) at the close start [deg];
    # arm_servo's one-sided approach direction there
    S = read_bag(bag, "/servo_model/state", JointState)
    if S:
        ts = np.array([stamp(m) for _, m in S])
        m = S[at(ts, t_close)][1]
        out["servo_err_deg"] = [float(np.degrees(m.position[k] - m.effort[k])) for k in range(4)]
        # tool point moved by the dead band (FK of the shafts - FK of the commands), table frame
        i = at(td, t_close)
        _, Rb = base_table(pd[i], Rd[i])
        dp = model.tool_point(list(m.position[:4])) - model.tool_point(list(m.effort[:4]))
        out["servo_tool_err"] = [float(v) for v in (Rb @ R_m) @ dp]
    # arm_servo's arm base (its pose: odometry + vision offset; z held while closing) - the true one, table frame, at
    # the close start: the tool error of the command from the pose is minus this
    sb = next((s for s in reversed([s for s in ss if s["t"] <= t_close]) if "base_offset" in s), None)
    if sb is not None:
        i = at(td, sb["t"])
        bl, Rb = base_table(pd[i], Rd[i])
        out["servo_base_err"] = [float(v) for v in np.array(sb["base_offset"]) - (bl + Rb @ t_m - off)]
    out["one_sided_d"] = next((s["one_sided_d"] for s in reversed([s for s in ss if s["t"] <= t_close])
                               if "one_sided_d" in s), None)
    return out


def ms(xs, f="{:.1f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    return (f + " ± " + f).format(np.mean(xs), np.std(xs, ddof=1) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("missions", nargs="+")
    ap.add_argument("--out", default="results/p73s_servo")
    a = ap.parse_args()
    runs = [run(f) for g in a.missions for f in sorted(glob.glob(g))]
    Path(a.out + ".json").write_text(json.dumps(runs, indent=1, default=float))
    ok = [r for r in runs if "t_close" in r]
    g = lambda r, *k: (lambda d: d)(r.get(k[0], {}).get(k[1]) if len(k) == 2 else r.get(k[0]))  # noqa: E731
    L = [f"# P7-3 visual servoing (SIM ONLY sensors, comp:=vision, EV 1 cm): {len(runs)} pick runs", "",
         "Generated by `indi_sim/analyze_servo.py`; mean ± std over the runs.", "",
         f"- picked (lifted >= 3 cm, held off the table >= {HOLD_S:.0f} s, put back within 3 cm of home): "
         f"**{sum(r['pick'] for r in runs)} / {len(runs)}**",
         f"- lifted [mm]: {ms([1000 * r['lifted_m'] for r in runs if 'lifted_m' in r])}, held off the table [s]: "
         f"{ms([r['held_s'] for r in runs if 'held_s' in r])}",
         f"- landed on the stand: {sum(bool(r['landed_on_stand']) for r in runs)} / {len(runs)}", "",
         "| quantity | value |", "|---|---|",
         f"| true tool point - ball at the close start, horizontal [mm] | "
         f"{ms([1000 * r['err_xy_m'] for r in ok])} (max {max([1000 * r['err_xy_m'] for r in ok], default=0):.1f}) |",
         f"| ... median / max [mm] | {np.median([1000 * r['err_xy_m'] for r in ok]):.1f} / "
         f"{max([1000 * r['err_xy_m'] for r in ok], default=0):.1f} |",
         f"| ... vertical [mm] | {ms([1000 * r['err_z_m'] for r in ok])} |",
         f"| J2 / J3 peak-to-peak over the closing, larger of the two [deg] | "
         f"{ms([g(r, 'closing', 'q23_p2p_deg') for r in ok])} (max "
         f"{max([g(r, 'closing', 'q23_p2p_deg') or 0 for r in ok], default=0):.1f}) |",
         f"| ... over the closing (0-{CLOSE_WIN} s): horizontal mean / max [mm] | "
         f"{ms([1000 * g(r, 'closing', 'xy_mean_m') for r in ok])} / {ms([1000 * g(r, 'closing', 'xy_max_m') for r in ok])} |",
         f"| ... vertical mean [mm] | {ms([1000 * g(r, 'closing', 'z_mean_m') for r in ok])} |",
         f"| pose age at the compensation, mean / max [ms] | {ms([1000 * g(r, 'pose_age', 'mean_s') for r in ok])} / "
         f"{ms([1000 * g(r, 'pose_age', 'max_s') for r in ok])} |",
         f"| compensation fading (pose stale) [%] | {ms([100 * g(r, 'pose_age', 'stale') for r in ok])} |",
         f"| images processed / rendered (30 Hz) [%] | {ms([100 * g(r, 'meas', 'images_per_rendered') for r in ok])} |",
         f"| camera pose valid (>= 2 table markers) [%] | {ms([100 * g(r, 'meas', 'pose') for r in ok])} |",
         f"| gripper marker residual [%] | {ms([100 * g(r, 'meas', 'grip_marker') for r in ok])} |",
         f"| ball fully visible [%] | {ms([100 * g(r, 'meas', 'ball_good') for r in ok])} |",
         f"| LD06 height correction [%] | {ms([100 * g(r, 'meas', 'lidar_dz') for r in ok])} |",
         f"| arm_servo on the vision (round 4: fused) pose [%] (rest: EV / held offset) | "
         f"{ms([100 * g(r, 'meas', 'servo_vision') for r in ok])} |",
         f"| processing per image [ms, wall] | {ms([g(r, 'meas', 'proc_ms') for r in ok])} |",
         f"| ball record -> close start [s] | {ms([g(r, 'record', 'dt_to_close_s') for r in ok], '{:.2f}')} |",
         f"| record frozen at the close start [runs] | {sum(bool(g(r, 'record', 'frozen')) for r in ok)} / {len(ok)} |",
         f"| record - true ball, horizontal [mm] | {ms([1000 * g(r, 'record', 'rec_err_xy_m') for r in ok if r.get('record')])} |",
         f"| record z (LD06 fits) - true [mm] | {ms([1000 * g(r, 'record', 'rec_z_err_m') for r in ok if r.get('record')])} |",
         f"| drone drift record -> close, xy [mm] (max within) | "
         f"{ms([1000 * g(r, 'record', 'drift_xy_m') for r in ok if r.get('record')])} "
         f"({ms([1000 * g(r, 'record', 'drift_max_xy_m') for r in ok if r.get('record')])}) |",
         f"| ... z [mm] | {ms([1000 * g(r, 'record', 'drift_z_m') for r in ok if r.get('record')])} |",
         f"| vision base_link - truth, xy mean [mm] | "
         f"{ms([1000 * g(r, 'vision_pose_err', 'xy_mean_m') for r in ok if r.get('vision_pose_err')])} |",
         f"| ... z mean (std) [mm] | {ms([1000 * g(r, 'vision_pose_err', 'z_mean_m') for r in ok if r.get('vision_pose_err')])} "
         f"({ms([1000 * g(r, 'vision_pose_err', 'z_std_m') for r in ok if r.get('vision_pose_err')])}) |",
         f"| ... z frame-to-frame jump std [mm] | "
         f"{ms([1000 * g(r, 'vision_pose_err', 'z_jump_std_m') for r in ok if r.get('vision_pose_err')])} |",
         f"| gripper marker residual, xy mean [mm] | {ms([1000 * r['residual_xy_mean_m'] for r in ok if r.get('residual_xy_mean_m') is not None])} |",
         "", "## Per run", "",
         "| run | pick | err xy / z [mm] | closing xy mean / max [mm] | record -> close [s] | drift xy / z [mm] | "
         "pose / grip / servo vision [%] |",
         "|---|---|---|---|---|---|---|"]
    for r in runs:
        if "t_close" not in r:
            L.append(f"| {r['run'][-15:]} | {r['pick']} ({r.get('why')}) | – | – | – | – | – |")
            continue
        rc = r.get("record") or {}
        L.append(f"| {r['run'][-15:]} | {r['pick']} | {1000 * r['err_xy_m']:.1f} / {1000 * r['err_z_m']:.1f} | "
                 f"{1000 * r['closing']['xy_mean_m']:.1f} / {1000 * r['closing']['xy_max_m']:.1f} | "
                 f"{rc.get('dt_to_close_s', float('nan')):.2f} | {1000 * rc.get('drift_xy_m', float('nan')):.1f} / "
                 f"{1000 * rc.get('drift_z_m', float('nan')):.1f} | {100 * r['meas']['pose']:.0f} / "
                 f"{100 * r['meas']['grip_marker']:.0f} / {100 * r['meas']['servo_vision']:.0f} |")
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    plot(ok, a.out + ".png")
    print("\n".join(L))


def plot(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not runs:
        return
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    x = np.arange(len(runs))
    lab = [r["run"][-6:] for r in runs]
    ax = axs[0]
    ax.bar(x - 0.2, [1000 * r["err_xy_m"] for r in runs], 0.38, color="#1f5fa8", label="horizontal")
    ax.bar(x + 0.2, [1000 * abs(r["err_z_m"]) for r in runs], 0.38, color="#d9822b", label="|vertical|")
    ax.set_title("true tool point - ball at the close start [mm]", fontsize=10)
    ax2 = axs[1]
    ax2.bar(x - 0.2, [1000 * (r.get("record") or {}).get("drift_xy_m", np.nan) for r in runs], 0.38,
            color="#1f5fa8", label="xy")
    ax2.bar(x + 0.2, [1000 * abs((r.get("record") or {}).get("drift_z_m", np.nan)) for r in runs], 0.38,
            color="#d9822b", label="|z|")
    ax2.set_title("drone drift, ball record -> close start [mm]", fontsize=10)
    ax3 = axs[2]
    ax3.bar(x, [(r.get("record") or {}).get("dt_to_close_s", np.nan) for r in runs], 0.5, color="#5a5a5a")
    ax3.set_title("ball record -> close start [s]", fontsize=10)
    ax4 = axs[3]
    for k, r in enumerate(runs):
        tr = np.array(r["trace"])
        ax4.plot(tr[:, 0], 1000 * tr[:, 1], lw=1.5, label=lab[k])
    ax4.axvline(0, color="#888", lw=1, ls="--")
    ax4.set_xlabel("t - close start [s]", fontsize=9)
    ax4.set_ylim(0, 60)
    ax4.set_title("true tool point - ball, horizontal [mm]", fontsize=10)
    ax4.legend(fontsize=7)
    ax4.grid(alpha=0.3)
    for a_ in axs[:3]:
        a_.set_xticks(x)
        a_.set_xticklabels(lab, fontsize=8)
        a_.grid(axis="y", alpha=0.3)
    axs[0].legend(fontsize=8)
    axs[1].legend(fontsize=8)
    fig.suptitle("P7-3 onboard visual servoing (comp:=vision, EV 1 cm, INDI): per run", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main()

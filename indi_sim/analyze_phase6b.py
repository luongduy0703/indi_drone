#!/usr/bin/env python3
"""Phase 6 B: flights through the aerial_manip_ws stack (tools/run_mission.sh), mean +- std per controller.

    python3 analyze_phase6b.py --script logs/b_script_*.ulg --pick logs/b_pick_*.ulg

Script runs (mission script --scenario reach_slow): ULog + <stem>.mission.json + rosbag logs/bags/<tag>_<stamp>.
  ULog time = sim time (PX4 runs on the Gazebo clock), so the mission events (sim s) index the ULog directly.
  pre-window: 5 s before scenario_start; scenario window: scenario_start .. scenario_end.
  Ground truth (vehicle_local_position_groundtruth) for position, ULog attitude error for roll/pitch.
  Landing: /offboard_bridge/land call to "landed"; realigns from /manip/state in the bag; true touchdown offset =
  ground truth xy at the end of the log minus at the start (spawned centred on the stand).
Pick runs: /task/object_position wobble over task_manager's settle window (max |p - latest| over settle_time),
  against /object/position (perception, table frame). Per-attempt ground truth: analyze_phase6b_pick.py.
Hover runs (mission cycle --hover 30): window hover_settled + 1 s .. landing request. Ground truth xy: RMS about
  the mean, task_manager's 1.5 s wobble statistic (max |p - p_latest| over 1.5 s), mean speed; EKF xy error to
  ground truth (mean bias removed: the EKF origin is not exactly the spawn point) and estimate - setpoint.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from pyulog import ULog

import analyze_flight as af

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"pid": "tab:blue", "indi": "tab:red"}  # same as plot_compare.py
SETTLE_TIME, SETTLE_TOL = 1.5, 0.004  # assarm_task config/task.yaml


def mission(ulg):
    return json.loads(Path(ulg).with_suffix(".mission.json").read_text())


def bag_for(ulg):
    """logs/bags/<tag>_<stamp>: the launch stamps its bag 0-2 s after run_mission.sh stamps its logs"""
    tag, day, hms = Path(ulg).stem.rsplit("_", 2)
    sec = lambda s: int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:])  # noqa: E731  HHMMSS
    best = None
    for b in (Path(ulg).parent / "bags").glob(f"{tag}_{day}_*"):
        dt = sec(b.name.rsplit("_", 1)[1]) - sec(hms)
        if 0 <= dt <= 5 and (best is None or dt < best[0]):
            best = (dt, b)
    return best[1] if best else None


def read_bag(bag, topic, msg_type):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    rd = rosbag2_py.SequentialReader()
    rd.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=""), rosbag2_py.ConverterOptions("", ""))
    rd.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    out = []
    while rd.has_next():
        _, raw, t_ns = rd.read_next()
        out.append((t_ns * 1e-9, deserialize_message(raw, msg_type)))
    return out


def ev_time(events, kind, **match):
    for e in events:
        if e["event"] == kind and all(e.get(k) == v for k, v in match.items()):
            return e["t"]
    return None


def script_metrics(ulg):
    d = af.load(ulg)
    js = mission(ulg)
    ev = js["events"]
    t0 = d["t0_us"] * 1e-6
    ts, te = ev_time(ev, "scenario_start") - t0, ev_time(ev, "scenario_end") - t0
    m = {"ctrl": "indi" if js["rate_mode"] == 1 else "pid", "name": d["name"], "landed": js["landed_on_stand"]}
    gt = d["pos_gt"]
    pre = af.window_mask(d["t_gt"], (ts - 5.0, ts))
    sc = af.window_mask(d["t_gt"], (ts, te))
    ref = gt[:, pre].mean(axis=1, keepdims=True)
    dev = gt - ref
    m["xy_dev_pre"] = float(np.hypot(*(gt[:2, pre] - ref[:2])).max())
    m["xy_dev_max"] = float(np.hypot(*dev[:2, sc]).max())
    # z against the setpoint (the climb is still settling in the pre-window); setpoint and estimate share the EKF
    # frame, ground truth is 2-4 cm off it (EKF bias), which stays in this number
    sp = af.topic(ULog(str(ulg), ["trajectory_setpoint"]), "trajectory_setpoint")
    z_sp = af.hold_previous((sp["timestamp"].astype(np.int64) - d["t0_us"]) * 1e-6, sp["position[2]"][None, :],
                            d["t_gt"])[0]
    dev[2] = gt[2] - gt[2, 0] - z_sp  # ground truth relative to the spawn point = EKF origin
    m["z_dev_max"] = float(np.abs(dev[2, sc]).max())
    err = np.degrees(af.attitude_error(d))
    am = af.window_mask(d["t_att"], (ts, te))
    m["att_max_rp"] = float(np.abs(err[:2, am]).max())
    m["att_rms_rp"] = float(np.sqrt(np.mean(err[:2, am] ** 2)))
    if d["has_indi"]:
        im = af.window_mask(d["t_indi"], (ts, te))
        m["indi_mode"] = sorted(set(int(v) for v in d["mode"][im]))
        m["delta_limited"] = int(np.sum(d["delta_limited"][im] > 0))
    t_land = next(e["t"] for e in ev if e["event"] == "service" and e["name"] == "/offboard_bridge/land")
    m["land_time"] = ev_time(ev, "landed") - t_land
    m["touchdown_xy"] = float(np.hypot(*(gt[:2, -1] - gt[:2, 0])))
    bag = bag_for(ulg)
    if bag is not None:
        from std_msgs.msg import String
        states = [msg.data for _, msg in read_bag(bag, "/manip/state", String)]
        m["realigns"] = sum(1 for a, b in zip(states, states[1:]) if b.endswith("REALIGN") and a != b)
    m["trace"] = (d["t_gt"][sc | pre] - ts, dev[:, sc | pre], d["t_att"][am] - ts, err[:2, am])
    return m


def wobble(t, p, t0, t1):
    w = []
    for i in np.flatnonzero((t >= t0 + SETTLE_TIME) & (t <= t1)):
        win = p[(t > t[i] - SETTLE_TIME) & (t <= t[i])]
        w.append(np.max(np.linalg.norm(win - p[i], axis=1)))
    return np.array(w)


def pick_metrics(ulg):
    from geometry_msgs.msg import PointStamped
    js = mission(ulg)
    ev = js["events"]
    m = {"name": Path(ulg).stem, "landed": js["landed_on_stand"], "error": js.get("error", ""),
         "task_states": [],
         "ball_final": js.get("ball_final_table_xy")}
    for e in ev:  # state sequence without repeats
        if e["event"] == "task_state" and (not m["task_states"] or m["task_states"][-1] != e["state"].split(":")[0]):
            m["task_states"].append(e["state"].split(":")[0])
    t_over, t_end = ev_time(ev, "over_table"), max(e["t"] for e in ev)
    bag = bag_for(ulg)
    if bag is None or t_over is None:
        return m
    for topic, key in (("/object/position", "wobble_perception"), ("/task/object_position", "wobble_task")):
        rows = read_bag(bag, topic, PointStamped)
        t = np.array([r[1].header.stamp.sec + r[1].header.stamp.nanosec * 1e-9 for r in rows])
        p = np.array([[r[1].point.x, r[1].point.y] for r in rows])
        w = wobble(t, p, t_over, t_end)
        m[key] = (float(np.median(w)), float(w.min()), float(np.mean(w < SETTLE_TOL))) if len(w) else None
    return m


ROWS = [("xy_dev_pre", "max xy deviation, 5 s hover before the scenario [cm]", 100, "{:.1f}"),
        ("xy_dev_max", "max xy deviation during reach_slow [cm]", 100, "{:.1f}"),
        ("z_dev_max", "max z error to the setpoint during reach_slow (ground truth) [cm]", 100, "{:.1f}"),
        ("att_max_rp", "max roll/pitch attitude error during reach_slow [deg]", 1, "{:.2f}"),
        ("att_rms_rp", "roll/pitch attitude error RMS during reach_slow [deg]", 1, "{:.3f}"),
        ("land_time", "landing request -> landed [s]", 1, "{:.1f}"),
        ("realigns", "realigns", 1, "{:.1f}"),
        ("touchdown_xy", "true touchdown offset from the spawn point [cm]", 100, "{:.1f}")]


def table(runs, rows=None):
    lines = ["| metric | PID | INDI |", "|---|---|---|"]
    for key, label, scale, fmt in rows or ROWS:
        cells = []
        for c in ("pid", "indi"):
            v = np.array([r[key] for r in runs if r["ctrl"] == c and key in r], float) * scale
            cells.append(f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1) if len(v) > 1 else 0)} (n={len(v)})"
                         if len(v) else "-")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    for c in ("pid", "indi"):
        rs = [r for r in runs if r["ctrl"] == c]
        lines.append(f"| landed on the stand, {c.upper()} | {sum(r['landed'] for r in rs)}/{len(rs)} | |")
    return "\n".join(lines)


def plot(runs, out):
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    seen = set()
    for r in runs:
        t, dev, ta, err = r["trace"]
        c = COLORS[r["ctrl"]]
        lab = None if r["ctrl"] in seen else r["ctrl"].upper()
        seen.add(r["ctrl"])
        axes[0].plot(t, 100 * np.hypot(dev[0], dev[1]), color=c, lw=1.0, alpha=0.8, label=lab)
        axes[1].plot(t, 100 * dev[2], color=c, lw=1.0, alpha=0.8, label=lab)
        axes[2].plot(ta, np.abs(err).max(axis=0), color=c, lw=0.6, alpha=0.7, label=lab)
    for ax in axes:  # reach_slow: hold 2 s, extend 2-4 s, hold extended 4-9 s, return 9-11 s, hold
        ax.axvspan(2, 4, color="0.9", zorder=0)
        ax.axvspan(4, 9, color="0.8", zorder=0)
        ax.axvspan(9, 11, color="0.9", zorder=0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("xy deviation [cm]")
    axes[1].set_ylabel("z - setpoint, down + [cm]")
    axes[2].set_ylabel("max |roll, pitch| error [deg]")
    axes[2].set_xlabel("time since scenario start [s] (grey: arm moving / extended)")
    axes[0].legend(loc="upper left")
    axes[0].set_title("reach_slow in hover through the aerial_manip_ws stack (ground truth position)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def hover_metrics(ulg):
    d = af.load(ulg)
    js = mission(ulg)
    ev = js["events"]
    t0 = d["t0_us"] * 1e-6
    t_land = next(e["t"] for e in ev if e["event"] == "service" and e["name"] == "/offboard_bridge/land")
    t_settled = ev_time(ev, "hover_settled") or ev_time(ev, "airborne") + 8.0  # older runs: no settle event
    win = (t_settled + 1.0 - t0, t_land - t0)
    u = ULog(str(ulg), ["vehicle_local_position", "vehicle_local_position_groundtruth", "trajectory_setpoint"])
    sec = lambda ts: (ts.astype(np.int64) - d["t0_us"]) * 1e-6  # noqa: E731
    gt, est, sp = (af.topic(u, n) for n in ("vehicle_local_position_groundtruth", "vehicle_local_position",
                                             "trajectory_setpoint"))
    tg = sec(gt["timestamp"])
    m = af.window_mask(tg, win)
    xy = np.vstack([gt["x"][m], gt["y"][m]]).T
    t = tg[m]
    mode = d["mode"][af.window_mask(d["t_indi"], win)]  # the controller running, not the mission argument
    m_ = {"ctrl": "indi" if np.mean(mode == 1) > 0.5 else "pid", "name": Path(ulg).stem, "landed": js["landed_on_stand"],
          "window": float(win[1] - win[0])}
    m_["xy_rms"] = float(np.sqrt(np.mean(np.sum((xy - xy.mean(0)) ** 2, axis=1))))
    w = wobble(t, xy, t[0], t[-1])
    if not len(w):
        raise ValueError(f"{Path(ulg).stem}: hover window {win[1] - win[0]:.1f} s, too short for 1.5 s windows")
    m_["wobble_med"], m_["wobble_p90"] = float(np.median(w)), float(np.percentile(w, 90))
    m_["wobble_share_4mm"] = float(np.mean(w < SETTLE_TOL))
    m_["speed"] = float(np.mean(np.hypot(gt["vx"][m], gt["vy"][m])))
    te = sec(est["timestamp"])
    e_xy = np.vstack([np.interp(t, te, est["x"]), np.interp(t, te, est["y"])]).T - xy
    m_["ekf_bias"] = float(np.hypot(*e_xy.mean(0)))
    m_["ekf_err_rms"] = float(np.sqrt(np.mean(np.sum((e_xy - e_xy.mean(0)) ** 2, axis=1))))
    ts_ = sec(sp["timestamp"])
    sp_xy = af.hold_previous(ts_, np.vstack([sp["position[0]"], sp["position[1]"]]), t).T
    m_["track_rms"] = float(np.sqrt(np.mean(np.sum((xy + e_xy - sp_xy) ** 2, axis=1))))
    return m_


HOVER_ROWS = [("window", "hover window [s]", 1, "{:.1f}"),
              ("xy_rms", "xy RMS about the mean (ground truth) [cm]", 100, "{:.2f}"),
              ("wobble_med", "xy wobble over 1.5 s, median (task_manager statistic) [cm]", 100, "{:.2f}"),
              ("wobble_p90", "xy wobble over 1.5 s, 90th percentile [cm]", 100, "{:.2f}"),
              ("wobble_share_4mm", "share of 1.5 s windows below 4 mm [%]", 100, "{:.0f}"),
              ("speed", "mean horizontal speed (ground truth) [cm/s]", 100, "{:.2f}"),
              ("ekf_err_rms", "EKF xy error to ground truth, RMS (bias removed) [cm]", 100, "{:.2f}"),
              ("ekf_bias", "EKF xy bias to ground truth [cm]", 100, "{:.2f}"),
              ("track_rms", "estimate - setpoint xy, RMS (what the position loop sees) [cm]", 100, "{:.2f}")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", nargs="*", default=[])
    ap.add_argument("--hover", nargs="*", default=[])
    ap.add_argument("--pick", nargs="*", default=[])
    ap.add_argument("--plot", default="results/phase6b_reach_slow.png")
    a = ap.parse_args()
    runs = [script_metrics(f) for f in sorted(a.script)]
    for r in runs:
        print(r["name"], {k: v for k, v in r.items() if k not in ("trace", "name")})
    if runs:
        print(table(runs))
        plot(runs, a.plot)
        print("plot:", a.plot)
    for f in sorted(a.pick):
        print(json.dumps(pick_metrics(f)))
    hov = [hover_metrics(f) for f in sorted(a.hover)]
    if hov:
        for r in hov:
            print(r)
        print(table(hov, HOVER_ROWS))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P7-3 round 5 item 2 (2026-10-29): the LD06 geometric filter (onboard_vision, step 4) offline on the servo bags.

Every /p73/ld06/scan of the bag goes to the table frame with the TRUE drone pose (the camera pose error left out:
this isolates the lidar processing), then, as onboard_vision does:
  angles     use_deg (-170 .. -10 deg) and valid ranges
  before     no box filter (round 3-4): table hits = inside the table extents, |z| < lidar_gate (6 cm), away from
             the ball; ball fit on the hits near the ball (vision_geom.ball_from_scan)
  after      hits inside the drone boxes (x500_obstacles.yaml) or the arm URDF collision boxes (FK of the measured
             joints) grown by the margin dropped first
Per phase (as analyze_vision_ev, phase_bounds): hits kept per scan, table hits per scan, table height (median of the table hits) - 0
(mean, std over the scans), ball centre z fit - true (mean, std), share of the scans with a fit. The sim LD06 has
sim_noise_std 1.5 cm.

usage: source ~/INDI_drone/aerial_manip_ws/install/setup.bash
       python3 analyze_ld06_filter.py --out results/p73_ld06_filter 'logs/p73s3_servo_pick_*.mission.json'
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import yaml

import analyze_servo as A
from analyze_phase6b import read_bag

HERE = Path(__file__).resolve().parent
PHASES = ("to_table", "approach", "closing", "carry")


def run(js_path, margin):
    from sensor_msgs.msg import JointState, LaserScan
    from std_msgs.msg import String
    from aerial_manip_sim.assarm_task.kinematics import ArmModel
    from aerial_manip_sim.vision_geom import (ball_from_scan, in_boxes, rpy_R, scan_points, table_offset,
                                              urdf_boxes)
    js = json.loads(Path(js_path).read_text())
    tag, day, hms = Path(js_path).name[:-len(".mission.json")].rsplit("_", 2)
    bag = sorted((HERE / "logs" / "bags").glob(f"{tag}_{day}_*"),
                 key=lambda b: abs(int(b.name.rsplit("_", 1)[1]) - int(hms)))[0]
    ev = {}
    for e in js["events"]:
        ev.setdefault(e["event"], []).append(e["t"])
    x5 = yaml.safe_load(open(HERE / "config" / "x500_arm.yaml"))["perception_servo"]
    lid = x5["lidar"]
    pick = yaml.safe_load(open(HERE / "config" / "pick_place.yaml"))
    drone = [(rpy_R(*b["rpy"]), np.array(b["xyz"], float), np.array(b["size"]) / 2) for b in yaml.safe_load(
        open(Path.home() / "INDI_drone/aerial_manip_ws/src/aerial_manip_sim/config/x500_obstacles.yaml"))["boxes"]
        .values()]
    urdf = read_bag(bag, "/task/robot_description", String)[0][1].data
    model, arm = ArmModel(urdf), urdf_boxes(urdf)
    T = json.loads(A.WORLD_JSON.read_text())["table_pose"]
    Rt, tt = A.gen.rot_axis([0, 0, 1], T[3]), np.array(T[:3], float)
    R_ba, t_ba = A.gen.rot_axis([0, 0, 1], A.ARM_MOUNT[3]), np.array(A.ARM_MOUNT[:3], float)
    R_bl, t_bl = A.gen.rot_axis([1, 0, 0], np.pi / 2), np.array(lid["xyz"], float)
    off = np.array(A.TASK_BASE_OFFSET, float) + [0, 0, A.HOVER_UP]
    td, pd, Rd = A.poses(bag, "/truth/drone_pose")
    tb, pb, _ = A.poses(bag, "/truth/ball_pose")
    J = read_bag(bag, "/joint_states", JointState)
    tj = np.array([A.stamp(m) for _, m in J])
    qj = [dict(zip(m.name, m.position)) for _, m in J]
    S = read_bag(bag, "/p73/ld06/scan", LaserScan)
    ph_b = phase_bounds(js, tj, qj)
    rows = {p: [] for p in PHASES}
    for _, m in S:
        t = A.stamp(m)
        ph = next((p for p, (a, b) in ph_b.items() if p in rows and a <= t < b), None)
        if ph is None:
            continue
        i = A.at(td, t)
        R_tb = Rt.T @ Rd[i]
        t_tb = Rt.T @ (pd[i] + Rd[i] @ [0, 0, A.BASE_LINK_Z] - tt)
        R_tl, o = R_tb @ R_bl, t_tb + R_tb @ t_bl
        pts, _ = scan_points(m.ranges, m.angle_min, m.angle_increment, m.range_min, m.range_max, lid["use_deg"])
        if not len(pts):
            continue
        pt = o + pts @ R_tl.T
        q = qj[A.at(tj, t)]
        boxes = [(R_tb @ R, t_tb + R_tb @ c, h) for R, c, h in drone]
        R_ta, t_ta = R_tb @ R_ba, t_tb + R_tb @ t_ba
        for link, R, c, h in arm:
            Tl = model.link_transform(link, q)
            boxes.append((R_ta @ Tl[:3, :3] @ R, t_ta + R_ta @ (Tl[:3, :3] @ c + Tl[:3, 3] - off), h))
        keep = ~in_boxes(pt, boxes, margin)
        ball = Rt.T @ (pb[A.at(tb, t)] - tt)
        r = {"n": len(pt), "kept": int(keep.sum())}
        for k, p in (("before", pt), ("after", pt[keep])):
            dz = table_offset(p, pick["table_extent_x"], pick["table_extent_y"], 0.06, exclude=ball[:2])
            r[f"table_{k}"] = (dz[0], dz[1]) if dz is not None else (None, 0)
            fit = ball_from_scan(p, o, R_tl[:, 0], R_tl[:, 1], ball[:2])
            r[f"ball_{k}"] = fit[0] - ball[2] if fit is not None else None
        rows[ph].append(r)
    out = {"run": bag.name, "seed": (js.get("meta") or {}).get("seed"), "phases": {}}
    for p, rs in rows.items():
        if not rs:
            continue
        d = {"scans": len(rs), "n": float(np.mean([r["n"] for r in rs])), "kept": float(np.mean([r["kept"] for r in rs]))}
        for k in ("before", "after"):
            h = [r[f"table_{k}"][0] for r in rs if r[f"table_{k}"][0] is not None]
            d[f"table_pts_{k}"] = float(np.mean([r[f"table_{k}"][1] for r in rs]))
            d[f"table_share_{k}"] = len(h) / len(rs)
            d[f"table_mean_{k}"] = float(np.mean(h)) if h else None
            d[f"table_std_{k}"] = float(np.std(h)) if len(h) > 1 else None
            z = [r[f"ball_{k}"] for r in rs if r[f"ball_{k}"] is not None]
            d[f"ball_share_{k}"] = len(z) / len(rs)
            d[f"ball_mean_{k}"] = float(np.mean(z)) if z else None
            d[f"ball_std_{k}"] = float(np.std(z)) if len(z) > 1 else None
        out["phases"][p] = d
    return out


def phase_bounds(js, tj, qj):
    ev = {}
    for e in js["events"]:
        ev.setdefault(e["event"], []).append(e["t"])
    first = lambda k: ev[k][0] if k in ev else None  # noqa: E731
    states = [(e["t"], e.get("state", "")) for e in js["events"] if e["event"] == "task_state"]
    t_ret = next((t for t, s in states if s.startswith("RETURNING")), None)
    qa = np.array([q.get("Revolute_Joint_Active", 0.0) for q in qj])
    k = np.flatnonzero((tj > (t_ret or 1e9)) & (qa > 0.05))
    tc = float(tj[k[0]]) if len(k) else None
    b = {"to_table": (first("airborne"), first("over_table")), "approach": (first("over_table"), tc),
         "closing": (tc, tc + 1.0 if tc else None), "carry": (tc + 1.0 if tc else None, first("pick_done"))}
    return {p: v for p, v in b.items() if v[0] is not None and v[1] is not None}


def ms(xs, f="{:.1f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    return (f + " ± " + f).format(np.mean(xs), np.std(xs, ddof=1) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("missions", nargs="+")
    ap.add_argument("--margin", type=float, default=0.02, help="box growth [m] (onboard_vision lidar_box_margin)")
    ap.add_argument("--out", default="results/p73_ld06_filter")
    a = ap.parse_args()
    runs = [run(f, a.margin) for g in a.missions for f in sorted(glob.glob(g))]
    Path(a.out + ".json").write_text(json.dumps(runs, indent=1))
    g = lambda p, k: [r["phases"][p].get(k) for r in runs if p in r["phases"]]  # noqa: E731
    cm = lambda xs: [100 * x if x is not None else None for x in xs]  # noqa: E731
    L = [f"# LD06 geometric filter (drone + arm boxes, margin {100 * a.margin:.0f} cm), offline, {len(runs)} runs", "",
         "Generated by `indi_sim/analyze_ld06_filter.py`; true drone pose (the lidar processing alone); mean ± std "
         "over the runs; per run the mean (std) over the scans of the phase. Sim LD06 noise 1.5 cm.", "",
         "| phase | hits in the kept angles / scan | after the boxes | table hits / scan before → after | "
         "table height - 0 [cm] before | after | std over scans [cm] before → after | ball z fit - true [cm] before "
         "| after | ball std [cm] before → after | scans with a ball fit [%] before → after |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in PHASES:
        if not g(p, "scans"):
            continue
        L.append(f"| {p} | {ms(g(p, 'n'))} | {ms(g(p, 'kept'))} | {ms(g(p, 'table_pts_before'))} → "
                 f"{ms(g(p, 'table_pts_after'))} | {ms(cm(g(p, 'table_mean_before')), '{:.2f}')} | "
                 f"{ms(cm(g(p, 'table_mean_after')), '{:.2f}')} | {ms(cm(g(p, 'table_std_before')), '{:.2f}')} → "
                 f"{ms(cm(g(p, 'table_std_after')), '{:.2f}')} | {ms(cm(g(p, 'ball_mean_before')), '{:.2f}')} | "
                 f"{ms(cm(g(p, 'ball_mean_after')), '{:.2f}')} | {ms(cm(g(p, 'ball_std_before')), '{:.2f}')} → "
                 f"{ms(cm(g(p, 'ball_std_after')), '{:.2f}')} | "
                 f"{ms([100 * x for x in g(p, 'ball_share_before')], '{:.0f}')} → "
                 f"{ms([100 * x for x in g(p, 'ball_share_after')], '{:.0f}')} |")
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

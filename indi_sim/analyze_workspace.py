#!/usr/bin/env python3
"""Usable workspace of the arm under the x500 (Phase 6 B, decision 2): where must the object lie relative to the
drone for task_manager to pick it and put it on its home point without the arm coming near the landing gear / body.

For every object position on a grid in the task_manager frame (same geometry as the pipeline: drone copy of
assarm_task, TASK_BASE_OFFSET, rest pose and home point of task.yaml), the full pick-and-place plan is made
  - without the drone check (the arm project's planner): fails = out of reach / table / no vertical path
  - with the drone check (aerial_manip_sim obstacles, config/x500_obstacles.yaml, 10 mm)
on a fine grid at the pipeline hover height, and on a coarse grid for table distances -10..+6 cm around it (choice
of the hover height). Results in the x500 body frame (base_link, x forward, y left).

    source ~/INDI_drone/aerial_manip_ws/install/setup.bash
    python3 analyze_workspace.py [--step 0.01] [--out results/phase6b_workspace] [--link-clearance 0.02]
                                 [--obstacles gz/models_lg/x500_arm/x500_obstacles.yaml]

--obstacles: the drone boxes (default config/x500_obstacles.yaml of aerial_manip_sim); P7-1 decision 2026-10-28: the
longer landing gear variant of make_x500_arm.py --gear-ext writes its own next to the model. The summary then also
gives the skid bottom height above the table (skid_above_table_cm) for every hover height of the sweeps.

--link-clearance (round 4, decision 2): the drone copy of the planner also keeps every arm link but the fingers this
far above the table along every move (obstacles.ArmTableClearance), "usable" then needs that too. The plot adds the
usable area against this clearance at the pipeline hover height.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
URDF = HERE / "gz" / "models" / "x500_arm" / "arm_x500.urdf"
TASK_YAML = Path.home() / "realtime-object-detection-for-robotic-arm-applications/ros2_ws/src/assarm_task/config/task.yaml"
OBST = [Path.home() / "INDI_drone/aerial_manip_ws/src/aerial_manip_sim/config/x500_obstacles.yaml"]  # main: --obstacles
OFFSET = [0.0, 0.0, -0.17]  # arm_motion TASK_BASE_OFFSET
CLASSES = ["out of reach / table", "hits the drone (or a link near the table)", "usable"]

_W = {}


LINK_CLEARANCE = [0.0]  # set in main (worker processes inherit it through fork)


def _init(dz=0.0):
    """planner set-up with the table dz closer to the drone (arm base dz further below the task frame origin)"""
    if dz in _W:
        return _W[dz]
    from aerial_manip_sim.arm_model import ArmModel as FK
    from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, GRIPPER_JOINT, ArmModel
    from aerial_manip_sim.assarm_task.planner import PlanParams
    from aerial_manip_sim.obstacles import ArmTableClearance, DroneObstacles
    raw = URDF.read_text()
    off = [OFFSET[0], OFFSET[1], OFFSET[2] - dz]
    urdf = FK(raw).with_world_root(raw, off)
    tp = yaml.safe_load(open(TASK_YAML))["task_manager"]["ros__parameters"]
    obs = DroneObstacles(urdf, yaml.safe_load(open(OBST[0])), off)
    kw = dict(rest=tp["rest"], gripper_open=tp["gripper_open"], gripper_closed=tp["gripper_closed"],
              gripper_release=tp["gripper_release"], approach_height=tp["approach_height"],
              joint_speed=tp["joint_speed"])
    with_obs = PlanParams(**kw)
    with_obs.obstacle = lambda a, g: obs({**dict(zip(ARM_JOINTS, a)), GRIPPER_JOINT: g})
    with_obs.obstacle_clearance = obs.min_clearance
    table = ArmTableClearance(urdf)
    with_obs.table_links = lambda a, g: table({**dict(zip(ARM_JOINTS, a)), GRIPPER_JOINT: g})
    with_obs.link_clearance = LINK_CLEARANCE[0]
    _W[dz] = dict(model=ArmModel(urdf, gripper_closed=tp["gripper_closed"]), plain=PlanParams(**kw), obs=with_obs,
                  home=tp["home_xy"], h=tp["object_height"])
    return _W[dz]


def classify(args):
    from aerial_manip_sim.assarm_task.planner import PlanError, plan_pick_and_place
    x, y, dz = args[:3]
    w = _init(dz)
    w["obs"].link_clearance = args[3] if len(args) > 3 else LINK_CLEARANCE[0]
    z = w["h"]
    home = [*w["home"], z]
    try:
        plan_pick_and_place(w["model"], [x, y, z], home, w["plain"])
    except PlanError as e:
        return 0, str(e)
    try:
        plan_pick_and_place(w["model"], [x, y, z], home, w["obs"])
    except PlanError as e:
        return 1, str(e)
    return 2, ""


def task_to_body(p):
    """task_manager frame -> x500 base_link (FLU)"""
    cfg = yaml.safe_load(open(OBST[0]))
    x, y, z, yaw = cfg["arm_mount"]
    c, s = np.cos(yaw), np.sin(yaw)
    Rm = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (np.asarray(p) - OFFSET) @ Rm.T + [x, y, z]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=float, default=0.01, help="grid of the map at the hover height [m]")
    ap.add_argument("--out", default=str(HERE / "results" / "phase6b_workspace"))
    ap.add_argument("--link-clearance", type=float, default=0.0, help="arm links above the table [m] (round 4)")
    ap.add_argument("--obstacles", help="drone boxes yaml (default config/x500_obstacles.yaml)")
    args = ap.parse_args()
    LINK_CLEARANCE[0] = args.link_clearance
    if args.obstacles:
        OBST[0] = Path(args.obstacles)
    w = _init()
    h = w["h"]
    # 1. map at the pipeline's geometry (task_manager always plans at object_height: this is what it sees)
    xs = np.arange(-0.25, 0.25 + 1e-9, args.step)
    ys = np.arange(-0.34, 0.16 + 1e-9, args.step)
    jobs = [(x, y, 0.0) for y in ys for x in xs]
    # 2. table distance below the drone (hover height choice): usable area on a 2 cm grid, + = table closer
    xs2, ys2 = np.arange(-0.25, 0.25 + 1e-9, 0.02), np.arange(-0.34, 0.06 + 1e-9, 0.02)
    dzs = list(np.round(np.arange(-0.10, 0.061, 0.01), 3))
    jobs2 = [(x, y, dz) for dz in dzs for y in ys2 for x in xs2]
    # 3. usable area against the link clearance (fingers in transit and every other link above the table) and the
    # drone flying higher than the pipeline hover (the clearance has to come from somewhere), 2 cm grid
    lcs = [0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.085]
    ups = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
    jobs3 = [(x, y, -up, lc) for lc in lcs for up in ups for y in ys2 for x in xs2]
    with ProcessPoolExecutor(initializer=_init) as ex:
        res = list(ex.map(classify, jobs + jobs2 + jobs3, chunksize=64))
    res, res2, res3 = res[:len(jobs)], res[len(jobs):len(jobs) + len(jobs2)], res[len(jobs) + len(jobs2):]
    grid3 = np.array([r[0] for r in res3]).reshape(len(lcs), len(ups), len(ys2), len(xs2))
    grid = np.array([r[0] for r in res]).reshape(len(ys), len(xs))
    grid2 = np.array([r[0] for r in res2]).reshape(len(dzs), len(ys2), len(xs2))
    reasons, fails = {}, {}
    for c, msg in res:
        if c == 1:
            part = msg.split("(")[-1].rstrip(")")
            reasons[part] = reasons.get(part, 0) + 1
        elif c == 0:
            key = msg.split(" at ")[0].split('"')[-1].strip() if "out of reach" not in msg else "out of reach"
            fails[key] = fails.get(key, 0) + 1
    X, Y = np.meshgrid(xs, ys)
    pts = task_to_body(np.stack([X, Y, np.full_like(X, h)], axis=-1))
    bx, by = pts[..., 0], pts[..., 1]
    home_body = task_to_body([*w["home"], h])
    table_z = float(task_to_body([0, 0, 0])[2])
    skid = min(b["xyz"][2] - b["size"][2] / 2 for k, b in yaml.safe_load(open(OBST[0]))["boxes"].items()
               if k.startswith("skid"))  # lowest skid bottom, base_link z
    usable = grid == 2
    summary = {"step": args.step, "link_clearance": args.link_clearance, "table_below_base_link": round(-table_z, 4),
               "home_body_xy": home_body[:2].round(4).tolist(),
               "cells_cm2": {CLASSES[c]: round(float((grid == c).sum() * args.step ** 2 * 1e4), 1) for c in range(3)},
               "usable_x_body": [round(float(bx[usable].min()), 3), round(float(bx[usable].max()), 3)]
               if usable.any() else None,
               "usable_y_body": [round(float(by[usable].min()), 3), round(float(by[usable].max()), 3)]
               if usable.any() else None,
               "drone_hits_by_part": reasons, "plan_failures_without_drone": fails,
               "skid_bottom_z": round(skid, 4), "skid_above_table_cm": round(100 * (skid - table_z), 1),
               "height_sweep": [{"table_below_base_link": round(float(-table_z - dz), 3),
                                 "drone_shift_cm": round(float(dz * 100), 1),
                                 "skid_above_table_cm": round(100 * (skid - table_z - dz), 1),
                                 "usable_cm2": round(float((grid2[k] == 2).sum() * 4.0), 0),
                                 "reachable_cm2": round(float((grid2[k] > 0).sum() * 4.0), 0)}
                                for k, dz in enumerate(dzs)],
               "link_clearance_sweep": [{"link_clearance_cm": round(lc * 100, 1), "drone_up_cm": round(up * 100, 1),
                                         "skid_above_table_cm": round(100 * (skid - table_z + up), 1),
                                         "usable_cm2": round(float((grid3[k, j] == 2).sum() * 4.0), 0)}
                                        for k, lc in enumerate(lcs) for j, up in enumerate(ups)]}
    cfg = yaml.safe_load(open(OBST[0]))
    fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [1.25, 1, 0.8]})
    cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#d1495b", "#2e86ab"])
    ax.pcolormesh(by, bx, grid, cmap=cmap, vmin=-0.5, vmax=2.5, shading="nearest")
    for name, b in cfg["boxes"].items():  # landing gear, top view
        if name == "body":
            continue
        cx, cy = b["xyz"][0], b["xyz"][1]
        hx, hy = b["size"][0] / 2, b["size"][1] / 2 + abs(np.sin(b["rpy"][0])) * b["size"][2] / 2
        ax.add_patch(plt.Rectangle((cy - hy, cx - hx), 2 * hy, 2 * hx, fill=False, ec="k", lw=1.2))
    ax.plot(home_body[1], home_body[0], "w*", ms=14, mec="k")
    ax.plot(0, 0, "k+", ms=12)
    ax.set_title(f"table {-table_z * 100:.1f} cm below base_link (pipeline hover)", fontsize=10)
    ax.set_xlabel("y body, left + [m]")
    ax.set_ylabel("x body, forward + [m]")
    ax.invert_xaxis()
    ax.set_aspect("equal")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#d9d9d9", "#d1495b", "#2e86ab")]
    ax.legend(handles + [plt.Line2D([], [], marker="*", color="w", mec="k", ms=12, ls=""),
                         plt.Line2D([], [], marker="+", color="k", ms=10, ls="")],
              CLASSES + ["home point", "base_link (drone centre)"], loc="lower left", fontsize=8)
    hs = summary["height_sweep"]
    d = [r["table_below_base_link"] * 100 for r in hs]
    ax2.plot(d, [r["reachable_cm2"] for r in hs], "o-", color="#7f7f7f", lw=2, ms=6, label="plan feasible without gear check")
    ax2.plot(d, [r["usable_cm2"] for r in hs], "o-", color="#2e86ab", lw=2, ms=6, label="usable (clear of the drone)")
    ax2.axvline(-table_z * 100, color="k", lw=1, ls="--")
    ax2.text(-table_z * 100, ax2.get_ylim()[1] * 0.95, " pipeline hover", fontsize=8, va="top")
    ax2.set_xlabel("table distance below base_link [cm] (drone height above the table)")
    ax2.set_ylabel("object area [cm²] (2 cm grid)")
    ax2.set_title("full pick-and-place plan vs table distance", fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    ls = summary["link_clearance_sweep"]
    blues = plt.cm.Blues(np.linspace(0.35, 1.0, len(lcs)))
    for k, lc in enumerate(lcs):
        rows = [r for r in ls if r["link_clearance_cm"] == round(lc * 100, 1)]
        ax3.plot([r["drone_up_cm"] for r in rows], [r["usable_cm2"] for r in rows], "o-", color=blues[k], lw=2, ms=5,
                 label=f"clearance {lc * 100:.1f} cm" + (" (chosen)" if abs(lc - args.link_clearance) < 1e-9 else ""))
    ax3.set_xlabel("drone above the pipeline hover height [cm]")
    ax3.set_ylabel("usable object area [cm²] (2 cm grid)")
    ax3.set_title("usable area: link clearance (fingers in transit and\nevery other link) vs hover height", fontsize=10)
    ax3.legend(fontsize=7)
    ax3.grid(alpha=0.3)
    fig.suptitle("Where the object must lie for the arm under the x500 (top view, black = landing gear), "
                 f"links >= {args.link_clearance * 100:.1f} cm above the table")
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out.with_suffix(".png"), dpi=120)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

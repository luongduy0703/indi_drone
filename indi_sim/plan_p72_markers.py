#!/usr/bin/env python3
"""P7-2 planning (2026-11-09, P7-3 round 6 item 4): marker map for the camera pose as EV, offline Monte Carlo only.

The approved servo camera (x500_arm.yaml perception_servo: 1280 x 720, 102 x 67 deg, pinhole, looking down) over a
flat marker layout at a height h: random camera xy over the layout's central area, yaw uniform, tilt up to TILT_DEG
(hover attitude); a marker counts as detected when its 4 corners are inside the image with EDGE_PX margin and its
mean side >= MIN_PX pixels (DICT_4X4: 6 x 6 cells incl. the border, ~4 px per cell). The detected corners get
Gaussian noise sigma_px and the pose is solved as onboard_vision does (vision_geom.solve_pose: IPPE for one marker,
iterative + LM refine for more). Output per layout and height: markers seen (min / median), share of poses with >= 2
markers, pose error std x / y / z [cm] and yaw [deg].

Calibration: the table layout of the servo world at 0.45 m (sim: sigma 0.1 / 0.1 / 0.3 cm, P73_R5_REPORT item 3)
gives the corner noise the sim rendering corresponds to; real cameras: 0.5 and 1 px (blur, rolling shutter, light).

usage: PYTHONPATH=~/INDI_drone/aerial_manip_ws/src/aerial_manip_sim \
       python3 plan_p72_markers.py --out results/p72_marker_plan
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from aerial_manip_sim.vision_geom import marker_corners, solve_pose

HERE = Path(__file__).resolve().parent
TILT_DEG, EDGE_PX, MIN_PX = 5.0, 10.0, 25.0
HEIGHTS = (0.25, 0.4, 0.6, 0.8, 1.0, 1.3, 1.5)


def camera():
    c = yaml.safe_load(open(HERE / "config" / "x500_arm.yaml"))["perception_servo"]["camera"]
    fx = c["width"] / 2 / math.tan(math.radians(c["hfov_deg"]) / 2)
    fy = c["height"] / 2 / math.tan(math.radians(c["vfov_deg"]) / 2)
    return np.array([[fx, 0, c["width"] / 2], [0, fy, c["height"] / 2], [0, 0, 1.0]]), c["width"], c["height"]


def grid(size, spacing, half=2.0):
    """square grid of markers of `size` every `spacing` over +-half m (floor frame)"""
    xs = np.arange(-half, half + 1e-9, spacing)
    return {k: marker_corners(x, y, 0.0, size) for k, (x, y) in enumerate((x, y) for x in xs for y in xs)}


def table_layout():
    """the servo world's table markers (ids 0-3 of the arm project, 4-7), table frame"""
    w = json.loads((HERE / "gz" / "worlds" / "indi_pick_place_servo.json").read_text())
    m = {i: marker_corners(x, y, math.radians(-90), 0.05) for i, x, y in
         zip((0, 1, 2, 3), (-0.20, 0.20, 0.20, -0.20), (-0.02, -0.02, -0.24, -0.24))}
    m.update({int(i): marker_corners(x, y, math.radians(-90), w["table_marker_size"])
              for i, x, y in w["table_markers"]})
    return m


def rot(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def trial(markers, K, W, H, h, sigma_px, rng, area, centre=(0.0, 0.0)):
    """one random camera pose -> (n seen, error xyz [m], yaw error [rad]) or (n, None, None)"""
    # camera looking down (OpenCV: z = view): R_wc columns = camera axes in the world
    yaw = rng.uniform(-math.pi, math.pi)
    R = rot([0, 0, 1], yaw) @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    tilt_axis = np.array([math.cos(rng.uniform(0, 2 * math.pi)), math.sin(rng.uniform(0, 2 * math.pi)), 0.0])
    R = rot(tilt_axis, math.radians(rng.uniform(0, TILT_DEG))) @ R
    t = np.array([centre[0] + rng.uniform(-area, area), centre[1] + rng.uniform(-area, area), h])
    corners, ids = [], []
    for i, P in markers.items():
        pc = (P - t) @ R  # world -> camera
        if np.any(pc[:, 2] <= 0.05):
            continue
        uv = (pc[:, :2] / pc[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        if np.any(uv[:, 0] < EDGE_PX) or np.any(uv[:, 0] > W - EDGE_PX) or np.any(uv[:, 1] < EDGE_PX) or \
                np.any(uv[:, 1] > H - EDGE_PX):
            continue
        if np.mean(np.linalg.norm(uv - np.roll(uv, 1, axis=0), axis=1)) < MIN_PX:
            continue
        corners.append((uv + rng.normal(0, sigma_px, uv.shape)).reshape(1, 4, 2).astype(np.float32))
        ids.append(i)
    if not ids:
        return 0, None, None
    sol = solve_pose(corners, np.array(ids), markers, K)
    if sol is None:
        return len(ids), None, None
    R_e, t_e = sol[0], sol[1]
    dR = R_e @ R.T
    return len(ids), t_e - t, math.atan2(dR[1, 0], dR[0, 0])


def evaluate(markers, K, W, H, h, sigma_px, n, area, seed=1, centre=(0.0, 0.0)):
    rng = np.random.default_rng(seed)
    seen, err, yaw = [], [], []
    for _ in range(n):
        k, e, y = trial(markers, K, W, H, h, sigma_px, rng, area, centre)
        seen.append(k)
        if e is not None and k >= 2:
            err.append(e)
            yaw.append(y)
    err = np.array(err) if err else np.zeros((0, 3))
    return {"h": h, "sigma_px": sigma_px, "seen_min": int(np.min(seen)), "seen_med": float(np.median(seen)),
            "ge2": float(np.mean(np.array(seen) >= 2)),
            "std_cm": [float(100 * v) for v in err.std(0)] if len(err) > 2 else None,
            "yaw_std_deg": float(np.degrees(np.std(yaw))) if len(yaw) > 2 else None}


def fmt(r):
    return " / ".join(f"{v:.2f}" for v in r["std_cm"]) if r["std_cm"] else "–"


def yaw(r):
    return f"{r['yaw_std_deg']:.2f}" if r["yaw_std_deg"] is not None else "–"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/p72_marker_plan")
    ap.add_argument("-n", type=int, default=400)
    a = ap.parse_args()
    K, W, H = camera()
    out = {"K": K.tolist(), "calibration": [], "floor": []}
    L = ["# P7-2 marker map planning: pose noise vs height (offline Monte Carlo)", "",
         f"Generated by `indi_sim/plan_p72_markers.py`; camera 1280 x 720, 102 x 67 deg (fx {K[0, 0]:.0f}, fy "
         f"{K[1, 1]:.0f} px), tilt <= {TILT_DEG:.0f} deg, detection: corners {EDGE_PX:.0f} px inside, side >= "
         f"{MIN_PX:.0f} px; n = {a.n} poses per cell; std over the poses with >= 2 markers.", "",
         "## Calibration: the servo world's table markers at 0.45 m (sim measured 0.1 / 0.1 / 0.3 cm)", "",
         "| corner noise [px] | markers seen min / median | std x / y / z [cm] | yaw [deg] |", "|---|---|---|---|"]
    tab = table_layout()
    for s in (0.1, 0.2, 0.3, 0.5, 1.0):
        r = evaluate(tab, K, W, H, 0.45, s, a.n, area=0.05, centre=(0.0, -0.19))
        out["calibration"].append(r)
        L.append(f"| {s} | {r['seen_min']} / {r['seen_med']:.0f} | {fmt(r)} | {yaw(r)} |")
    L += ["", "## Floor grid (size, spacing) vs camera height above it", "",
          "| marker [m] | spacing [m] | h [m] | seen min / median | >= 2 seen [%] | std x / y / z [cm] at 0.5 px | "
          "at 1 px | yaw [deg] at 1 px |", "|---|---|---|---|---|---|---|---|"]
    for size, spacing in ((0.10, 0.4), (0.15, 0.5), (0.20, 0.5), (0.20, 0.6)):
        mk = grid(size, spacing)
        for h in HEIGHTS:
            r5 = evaluate(mk, K, W, H, h, 0.5, a.n, area=1.0)
            r1 = evaluate(mk, K, W, H, h, 1.0, a.n, area=1.0)
            out["floor"].append({"size": size, "spacing": spacing, "p05": r5, "p1": r1})
            L.append(f"| {size:.2f} | {spacing:.1f} | {h:.2f} | {r5['seen_min']} / {r5['seen_med']:.0f} | "
                     f"{100 * r5['ge2']:.0f} | {fmt(r5)} | {fmt(r1)} | {yaw(r1)} |")
    L += ["", "## Stand patch: small markers in a dense grid under the camera, camera within +-5 cm of the seated "
          "pose (+-30 cm above 0.6 m)", "",
          "| marker [m] | spacing [m] | patch [m] | h [m] | seen min / median | >= 2 seen [%] | std x / y / z [cm] "
          "at 1 px | yaw [deg] at 1 px |", "|---|---|---|---|---|---|---|---|"]
    out["stand"] = []
    for size, spacing, half in ((0.06, 0.12, 0.30), (0.08, 0.16, 0.32)):
        mk = grid(size, spacing, half)
        for h in HEIGHTS:
            r1 = evaluate(mk, K, W, H, h, 1.0, a.n, area=0.05 if h < 0.6 else 0.3)
            out["stand"].append({"size": size, "spacing": spacing, "half": half, "p1": r1})
            L.append(f"| {size:.2f} | {spacing:.2f} | {2 * half:.2f} | {h:.2f} | {r1['seen_min']} / "
                     f"{r1['seen_med']:.0f} | {100 * r1['ge2']:.0f} | {fmt(r1)} | {yaw(r1)} |")
    Path(a.out + ".json").write_text(json.dumps(out, indent=1))
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

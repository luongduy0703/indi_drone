#!/usr/bin/env python3
"""P7-3 perception study (SIM ONLY): camera mount sweep and LD06-like lidar geometry check from the p73 pick runs
(aerial_manip_ws tools/run_p71_campaign.sh p73: probe <tag>_<stamp>.p73.npz, rosbag, mission.json).

Phases (sim time): hover = hover_settled .. over_table (hover height, flight to the table), picking = over_table ..
pick_done, approach = first task_state RETURNING .. gripper close start (Revolute_Joint_Active > 0.05 rad), closing =
close start .. 90 % of the close travel + 0.3 s, landing = locked .. landed.

Camera, per mount (rendered images, probe detections, truth from the bag):
  ball in frame    >= 50 % of the analytic ball disc (ray / sphere test per pixel) inside the image
  ball visible     in frame and the orange pixels >= 50 % of the in-frame disc (not hidden by the arm)
  marker visible   per gripper ArUco (16 mm; A top of the gripper, B / C flags on the plate edges) detected;
                   marker in frame from the arm FK (centre inside the image, facing the camera)
  mm / px          ball depth along the optical axis / f at the start of the close, for the 2304x1296 mode
                   (f 982 px; the 1536x864 crop mode has the same pixel scale), and from the detected marker size
  ArUco            detected table (ids 0-3, 50 mm) and floor (ids 10.., 120 mm) markers per image
  LD06 body       offline (the sim sensor has no visual): image pixels behind the LD06 box [%] (static, base_link),
                   ball rays through the box [%] of the images with the ball in frame, box gap to the camera board
Lidar, per scan (gz gpu_lidar, no noise in the sim): each beam classified against the truth geometry (table box,
ball sphere, floor; tol 1 cm): table / ball / floor / blocked (shorter: arm, gear, body) / other. Reported: fraction
of the 450 beams on the table top (hits on the table sides counted apart), table points per s, scans with >= 3 table points per s, scans with a ball beam,
the scan plane cutting the ball (ball centre within r of the plane; meaningful in approach / closing, when
the ball is under the drone: the plane extends forward); with the datasheet-like noise added offline
(noise_std): table height and ball top from one scan (median of the table hits, max z of the ball hits) vs truth.

usage: source ~/INDI_drone/aerial_manip_ws/install/setup.bash
       python3 analyze_p73.py --out results/p73_perception logs/p73_*_p73_pick_*.p73.npz
"""
import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "gz" / "f450_arm"))
import make_f450_arm as gen  # noqa: E402
from analyze_phase6b import read_bag  # noqa: E402
from aerial_manip_sim.vision_geom import ball_from_scan  # noqa: E402

MODEL = HERE / "gz" / "models_p73" / "f450_arm"
WORLD_JSON = HERE / "gz" / "worlds" / "indi_pick_place_p73.json"
BASE_LINK_Z = gen.BASE_LINK_HEIGHT  # F450 base_link above the model origin (truth pose = model origin; x500 bags: 0.24)
BALL_R = 0.025
F_FULL_MODE = 982.0       # px, 2304x1296 (and 1536x864 crop) mode: 1964 px at 4608 / 2
TABLE_IDS = {0, 1, 2, 3}
OLD_MARKERS = [{"id": 40, "name": "A_top", "xyz": [0.0225, 0.0, 0.0025]}]  # probe meta without gripper_markers
PHASES = ("hover", "picking", "approach", "closing", "landing")
SIGMAS = (0.015, 0.03)    # m, LD06 range noise added offline: datasheet 30 mm typ. as 2 sigma / as 1 sigma (pessimistic)
# LD06 body (datasheet 38.59 x 38.59 x 33.30 mm, the 33.3 mm height along the sensor z = body y after the +90 deg roll),
# half sizes in base_link, centred on the optical window (approximation: the sim sensor has no visual)
LD06_HALF = np.array([0.0193, 0.01665, 0.0193])
CAM_BOARD_HALF = np.array([0.0125, 0.012, 0.0058])  # Camera Module 3: 25 x 24 mm board, 11.5 mm with the lens


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def sensor_poses():
    """{link name: (R, t)} of the sensor links in base_link, from the generated model"""
    sdf = ET.parse(MODEL / "model.sdf").getroot()
    out = {}
    for link in sdf.iter("link"):
        p = link.find("pose")
        if p is not None and p.get("relative_to") == "base_link" and link.get("name").endswith("_link"):
            v = gen.vec(p.text)
            out[link.get("name")[:-5]] = (gen.rpy_matrix(v[3:]), v[:3])
    fr = gen.vec(sdf.find(".//frame[@name='arm_mount']/pose").text)
    return out, (gen.rot_axis([0, 0, 1], fr[5]), fr[:3])


class Truth:
    def __init__(self, bag):
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState
        st = lambda m: m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec  # noqa: E731
        d = read_bag(bag, "/truth/drone_pose", PoseStamped)
        self.td = np.array([st(m) for _, m in d])
        self.pd = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in d])
        self.qd = np.array([[m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z]
                            for _, m in d])
        b = read_bag(bag, "/truth/ball_pose", PoseStamped)
        self.tb = np.array([st(m) for _, m in b])
        self.pb = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in b])
        j = read_bag(bag, "/joint_states", JointState)
        self.tj = np.array([st(m) for _, m in j])
        self.qj = [dict(zip(m.name, m.position)) for _, m in j]

    def base(self, t):
        i = min(np.searchsorted(self.td, t), len(self.td) - 1)
        R = quat_R(self.qd[i])
        return R, self.pd[i] + R @ np.array([0, 0, BASE_LINK_Z])

    def ball(self, t):
        i = min(np.searchsorted(self.tb, t), len(self.tb) - 1)
        return self.pb[i]

    def joints(self, t):
        i = min(np.searchsorted(self.tj, t), len(self.tj) - 1)
        return self.qj[i]


def phases(js, truth):
    ev = {}
    for e in js["events"]:
        ev.setdefault(e["event"], []).append(e)
    t = lambda k: ev[k][0]["t"] if k in ev else None  # noqa: E731
    t_ret = next((e["t"] for e in ev.get("task_state", []) if str(e.get("state", "")).startswith("RETURNING")), None)
    out = {"hover": (t("hover_settled"), t("over_table")), "picking": (t("over_table"), t("pick_done")),
           "landing": (t("locked"), t("landed"))}
    if t_ret is not None:
        qa = np.array([q.get("Revolute_Joint_Active", 0.0) for q in truth.qj])
        k0 = np.flatnonzero((truth.tj > t_ret) & (qa > 0.05))
        if len(k0):
            t0 = truth.tj[k0[0]]
            w = (truth.tj >= t0) & (truth.tj < t0 + 3.0)
            k1 = np.flatnonzero(w & (qa >= 0.9 * qa[w].max()))
            out["approach"] = (t_ret, t0)
            out["closing"] = (t0, truth.tj[k1[0]] + 0.3)
    return {k: v for k, v in out.items() if v[0] is not None and v[1] is not None}


def ball_disc(c_cam, fx, w, h):
    """pixels of the analytic ball disc (camera frame: x axis, y left, z up) -> (in image, total)"""
    X = c_cam[0]
    if X <= BALL_R:
        return 0, 0
    cx, cy = (w - 1) / 2, (h - 1) / 2
    u0, v0 = cx - fx * c_cam[1] / X, cy - fx * c_cam[2] / X
    rad = fx * BALL_R / math.sqrt(max(X * X - BALL_R ** 2, 1e-9)) * 1.6 + 2  # bbox margin for off-axis stretch
    us = np.arange(math.floor(u0 - rad), math.ceil(u0 + rad) + 1)
    vs = np.arange(math.floor(v0 - rad), math.ceil(v0 + rad) + 1)
    U, V = np.meshgrid(us, vs)
    d = np.stack([np.ones_like(U, float), -(U - cx) / fx, -(V - cy) / fx], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    proj = d @ c_cam
    hit = (proj > 0) & (c_cam @ c_cam - proj ** 2 <= BALL_R ** 2)
    inside = (U >= 0) & (U < w) & (V >= 0) & (V < h)
    return int((hit & inside).sum()), int(hit.sum())


def table_box(info):
    """(R, centre, half sizes) of the table box in the world (table frame extents, config pick_place.yaml)"""
    cfg = yaml.safe_load(open(HERE / "config" / "pick_place.yaml"))
    T = info["table_pose"]
    (x0, x1), (y0, y1) = cfg["table_extent_x"], cfg["table_extent_y"]
    R = gen.rot_axis([0, 0, 1], T[3])
    c = np.array(T[:3]) + R @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, -T[2] / 2])
    return R, c, np.array([(x1 - x0) / 2, (y1 - y0) / 2, T[2] / 2])


def ray_box(o, d, box):
    R, c, h = box
    ol, dl = (o - c) @ R, d @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-h - ol) / dl, (h - ol) / dl
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    return np.where((tmax >= tmin) & (tmax > 0), np.maximum(tmin, 0), np.inf)


def ray_sphere(o, d, c, r):
    oc = c - o
    p = d @ oc
    q = oc @ oc - p ** 2
    return np.where((p > 0) & (q <= r * r), p - np.sqrt(np.maximum(r * r - q, 0)), np.inf)


def run(npz, noise_std, rng):
    tag_stamp = Path(npz).name[:-len(".p73.npz")]
    tag, day, hms = tag_stamp.rsplit("_", 2)
    logs = Path(npz).parent
    js_path = min(logs.glob(f"{tag}_{day}_*.mission.json"),
                  key=lambda p: abs(int(p.stem.split("_")[-1].split(".")[0]) - int(hms)))
    js = json.loads(js_path.read_text())
    truth = Truth(logs / "bags" / tag_stamp)
    ph = phases(js, truth)
    z = np.load(npz, allow_pickle=False)
    images = json.loads(str(z["images"]))
    meta = json.loads(str(z["meta"]))
    pc = yaml.safe_load(open(HERE / "config" / "f450_arm.yaml"))["perception_p73"]
    cc = pc["camera"]
    w, h = cc["width"], cc["height"]
    fx = (w / 2) / (cc["full_width"] / 2 / cc["focal_px_full"])
    poses, (R_m, t_m) = sensor_poses()
    root = ET.parse(MODEL / "arm_f450.urdf").getroot()
    fk = gen.ArmFK(root, MODEL / "meshes", "arm_base_link")
    ids = meta.get("gripper_markers")
    gms = [m for m in pc["gripper_markers"] if m["id"] in ids] if ids else OLD_MARKERS
    # runs before the texture URI fix (no gripper_marker_uri in the meta) rendered the markers untextured
    markers_valid = str(meta.get("gripper_marker_uri") or "").startswith("file://")
    gsize = pc["gripper_marker_size"]
    glink = pc["gripper_marker_link"]
    info = json.loads(WORLD_JSON.read_text())
    floor_ids = {m[0] for m in info["floor_markers"]}

    def phase_of(t):
        return [k for k, (a, b) in ph.items() if a <= t < b]

    ld_box = (np.eye(3), np.array(pc["lidar"]["xyz"], float), LD06_HALF)
    ld06 = {}
    U, V = np.meshgrid(np.arange(0, w, 8), np.arange(0, h, 8))
    d_px = np.stack([np.ones_like(U, float), -(U - (w - 1) / 2) / fx, -(V - (h - 1) / 2) / fx], -1).reshape(-1, 3)
    d_px /= np.linalg.norm(d_px, axis=1, keepdims=True)
    for c in [m["name"] for m in cc["mounts"]]:
        Rc, tc = poses[c]
        gap = np.maximum(np.abs(tc - ld_box[1]) - LD06_HALF - CAM_BOARD_HALF, 0.0)
        ld06[c] = {"px_blocked_pct": float(100 * np.isfinite(ray_box(tc, d_px @ Rc.T, ld_box)).mean()),
                   "board_gap_m": float(np.linalg.norm(gap)), "board_overlap": bool(np.all(gap == 0))}

    cams = {c: {p: {"n": 0, "ball_in": 0, "ball_vis": 0, "ball_ld06": 0, "vis_frac": [], "table": [], "floor": [],
                    **{f"mk_in_{m['name']}": 0 for m in gms}, **{f"mk_det_{m['name']}": 0 for m in gms},
                    "mk_det_any": 0, "mk_side_px": []} for p in PHASES}
            for c in dict.fromkeys(meta["cams"] + [m["name"] for m in cc["mounts"]])}  # mounts added later: n 0
    mmpx = {}
    t_close = ph.get("closing", (None,))[0]
    for t, cam, ball, aru in images:
        pp = phase_of(t)
        if not pp:
            continue
        Rb, tb = truth.base(t)
        Rc, tc = poses[cam]
        Rw, tw = Rb @ Rc, tb + Rb @ tc
        c_cam = Rw.T @ (truth.ball(t) - tw)
        n_in, n_all = ball_disc(c_cam, fx, w, h)
        ball_in = n_all > 0 and n_in >= 0.5 * n_all
        ball_vis = ball_in and ball[0] >= 0.5 * n_in
        b_base = Rb.T @ (truth.ball(t) - tb)
        db = b_base - tc
        ball_ld06 = bool(ball_in and ray_box(tc, db / np.linalg.norm(db), ld_box) < np.linalg.norm(db))
        q = truth.joints(t)
        Tf = fk.frames({k: v for k, v in q.items() if not k.endswith("_mimic")})
        Rp, tp = Tf[glink]
        nrm_w = Rb @ R_m @ Rp[:, 2]
        mk_in = {}
        for gm in gms:
            mk_w = tb + Rb @ (R_m @ (tp + Rp @ np.array(gm["xyz"], float)) + t_m)
            m_cam = Rw.T @ (mk_w - tw)
            mk_in[gm["name"]] = bool(m_cam[0] > 0.02 and 0 <= (w - 1) / 2 - fx * m_cam[1] / m_cam[0] < w and
                                     0 <= (h - 1) / 2 - fx * m_cam[2] / m_cam[0] < h and nrm_w @ (tw - mk_w) > 0)
        ids = [a[0] for a in aru]
        det_ids = {gm["name"]: any(a[0] == gm["id"] for a in aru) for gm in gms}
        det = [a for a in aru if a[0] in {gm["id"] for gm in gms}]
        for p in pp:
            s = cams[cam][p]
            s["n"] += 1
            s["ball_in"] += ball_in
            s["ball_vis"] += ball_vis
            s["ball_ld06"] += ball_ld06
            if ball_in and n_in > 0:
                s["vis_frac"].append(min(ball[0] / n_in, 1.5))
            for k, v in mk_in.items():
                s[f"mk_in_{k}"] += v
                s[f"mk_det_{k}"] += det_ids[k]
            s["mk_det_any"] += bool(det)
            s["table"].append(sum(i in TABLE_IDS for i in ids))
            s["floor"].append(sum(i in floor_ids for i in ids))
            if det:
                c4 = np.array(det[0][1:]).reshape(4, 2)
                s["mk_side_px"].append(float(np.mean(np.linalg.norm(c4 - np.roll(c4, 1, 0), axis=1))))
        if t_close is not None and abs(t - t_close) < 0.06 and cam not in mmpx:
            side = None
            if det:
                c4 = np.array(det[0][1:]).reshape(4, 2)
                side = float(np.mean(np.linalg.norm(c4 - np.roll(c4, 1, 0), axis=1)))
            mmpx[cam] = {"ball_depth_m": float(c_cam[0]), "mm_per_px_2304": 1000 * c_cam[0] / F_FULL_MODE,
                         "marker_side_px_render": side,
                         "mm_per_px_2304_marker": None if side is None else gsize * 1000 / (side * 2304 / w)}
    # lidar
    lid = {p: {"n": 0, "table_frac": [], "table_pts": [], "ball_hit": 0, "ball_pts": [], "cut": 0, "blocked": [],
               "side": [], "h_err": [], "top_err": [], "blocked_kept": [],
               **{f"{k}_{s}": [] for k in ("h", "fit", "max") for s in SIGMAS}} for p in PHASES}
    sm = meta["scan"]
    if sm and len(z["scans"]):
        Rl, tl = poses[pc["lidar"]["name"]]
        a = sm["angle_min"] + sm["angle_increment"] * np.arange(sm["n"])
        d_l = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1)
        box = table_box(info)
        top = info["table_top"]
        use = pc["lidar"].get("use_deg") or yaml.safe_load(open(HERE / "config" / "f450_arm.yaml"))[
            "perception_servo"]["lidar"]["use_deg"]
        ad = np.degrees(np.arctan2(np.sin(a), np.cos(a)))
        keep = (ad >= use[0]) & (ad <= use[1])  # the lower half: the upper beams hit the body plate
        Tt = info["table_pose"]
        Rtab, ttab = gen.rot_axis([0, 0, 1], Tt[3]), np.array(Tt[:3], float)
        for t, r in zip(z["scan_t"], z["scans"]):
            pp = phase_of(t)
            if not pp:
                continue
            Rb, tb = truth.base(t)
            o = tb + Rb @ tl
            D = d_l @ (Rb @ Rl).T
            bc = truth.ball(t)
            r_tab = ray_box(o, D, box)
            r_ball = ray_sphere(o, D, bc, BALL_R)
            with np.errstate(divide="ignore"):
                r_fl = np.where(D[:, 2] < 0, -o[2] / D[:, 2], np.inf)
            exp = np.minimum(np.minimum(r_tab, r_ball), r_fl)
            r = np.where(np.isfinite(r), r, np.inf)
            ok = np.abs(r - exp) < 0.01
            is_ball = ok & (r_ball <= exp + 1e-9) & np.isfinite(r_ball)
            hit_z = o[2] + np.where(np.isfinite(r), r, 0.0) * D[:, 2]
            is_tab = ok & ~is_ball & (r_tab <= exp + 1e-9) & np.isfinite(r_tab) & (np.abs(hit_z - top) < 0.01)
            is_side = ok & ~is_ball & ~is_tab & (r_tab <= exp + 1e-9) & np.isfinite(r_tab)
            blocked = r < exp - 0.01
            n_y = Rb @ Rl[:, 2]  # scan plane normal (sensor z)
            cut = abs((bc - o) @ n_y) < BALL_R
            # offline noise: table height from the median of the table hits, ball top from the highest ball hit
            rn = r + rng.normal(0, noise_std, r.shape)
            hz = o[2] + rn * D[:, 2]
            # round 3: the kept angles only; table height = median of the hits over the table, ball centre z = circle
            # fit of the known radius (vision_geom.ball_from_scan, hits near the ball from every kept beam) vs the
            # highest ball hit, each with sigma 1.5 / 3 cm
            est = {}
            o_t, e1, e2 = Rtab.T @ (o - ttab), Rtab.T @ (Rb @ Rl[:, 0]), Rtab.T @ (Rb @ Rl[:, 1])
            bc_t = Rtab.T @ (bc - ttab)
            for sg in SIGMAS:
                rs = r + rng.normal(0, sg, r.shape)
                P = (o + np.where(np.isfinite(rs), rs, 0.0)[:, None] * D)
                Pt = (P - ttab) @ Rtab
                fin = np.isfinite(rs) & keep
                tab_k = is_tab & keep
                est[f"h_{sg}"] = float(np.median(Pt[tab_k, 2])) if tab_k.sum() >= 3 else None
                fit = ball_from_scan(Pt[fin], o_t, e1, e2, bc_t[:2])
                est[f"fit_{sg}"] = None if fit is None else fit[0] - bc_t[2]
                bk = is_ball & keep
                est[f"max_{sg}"] = float(Pt[bk, 2].max() - (bc_t[2] + BALL_R)) if bk.any() else None
            for p in pp:
                s = lid[p]
                s["n"] += 1
                s["blocked_kept"].append(int((blocked & keep).sum()))
                for k, v in est.items():
                    if v is not None:
                        s[k].append(v)
                s["table_frac"].append(float(is_tab.mean()))
                s["table_pts"].append(int(is_tab.sum()))
                s["ball_hit"] += bool(is_ball.any())
                s["ball_pts"].append(int(is_ball.sum()))
                s["cut"] += bool(cut)
                s["blocked"].append(int(blocked.sum()))
                s["side"].append(int(is_side.sum()))
                if is_tab.sum() >= 3:
                    s["h_err"].append(float(np.median(hz[is_tab]) - top))
                if is_ball.any():
                    s["top_err"].append(float(hz[is_ball].max() - (bc[2] + BALL_R)))
    return {"run": tag_stamp, "markers": [m["name"] for m in gms] if markers_valid else [], "phases": {k: [round(v[0], 2), round(v[1], 2)] for k, v in ph.items()},
            "cams": cams, "mmpx": mmpx, "ld06_body": ld06, "lidar": lid, "scan_rate": pc["lidar"]["rate"],
            "pick_success": any(str(e.get("state", "")).startswith("COOLDOWN: object put back")
                                for e in js["events"] if e["event"] == "task_state"),
            "landed_on_stand": js.get("landed_on_stand")}


def summarize(x):
    """the per-image / per-scan lists as n / mean / std (results json)"""
    if isinstance(x, dict):
        return {k: summarize(v) for k, v in x.items()}
    if isinstance(x, list) and len(x) > 20 and all(isinstance(v, (int, float)) for v in x):
        return {"n": len(x), "mean": float(np.mean(x)), "std": float(np.std(x))}
    return [summarize(v) for v in x] if isinstance(x, list) else x


def ms(xs, f="{:.1f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    return (f + " ± " + f).format(np.mean(xs), np.std(xs, ddof=1) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--out", default="results/p73_perception")
    a = ap.parse_args()
    pc = yaml.safe_load(open(HERE / "config" / "f450_arm.yaml"))["perception_p73"]
    rng = np.random.default_rng(0)
    runs = [run(f, pc["lidar"]["noise_std"], rng) for f in a.npz]
    Path(a.out + ".json").write_text(json.dumps(summarize(runs), indent=1, default=float))
    cams = [m["name"] for m in pc["camera"]["mounts"]]
    pct = lambda s, k: 100.0 * s[k] / s["n"] if s["n"] else None  # noqa: E731
    L = [f"# P7-3 perception study (SIM ONLY): {len(runs)} pick runs, picked and put back "
         f"{sum(r['pick_success'] for r in runs)} / {len(runs)}, landed on the stand "
         f"{sum(bool(r['landed_on_stand']) for r in runs)} / {len(runs)}", "",
         "Generated by `indi_sim/analyze_p73.py`; per-run values, then mean ± std over the runs. Rendered "
         f"{pc['camera']['width']}x{pc['camera']['height']} at {pc['camera']['rate']:g} Hz per camera.", "",
         "## Camera: ball (approach / closing)", "",
         "| mount | ball in frame [%] approach / closing | ball visible (not occluded) [%] approach / closing | "
         "visible part of the in-frame disc [%] approach / closing | "
         "mm/px at the grasp (2304 mode, depth) | mm/px from a gripper marker |", "|" + "---|" * 6]
    for c in cams:
        cell = lambda k, p, rs=runs: ms([pct(r["cams"][c][p], k) for r in rs if r["cams"][c][p]["n"]])  # noqa
        L.append(f"| {c} | {cell('ball_in', 'approach')} / {cell('ball_in', 'closing')} | "
                 f"{cell('ball_vis', 'approach')} / {cell('ball_vis', 'closing')} | "
                 + " / ".join(ms([100 * np.mean(np.minimum(r["cams"][c][p]["vis_frac"], 1.0))
                                  for r in runs if r["cams"][c][p]["vis_frac"]]) for p in ("approach", "closing")) + " | "
                 f"{ms([r['mmpx'].get(c, {}).get('mm_per_px_2304') for r in runs], '{:.2f}')} | "
                 f"{ms([r['mmpx'].get(c, {}).get('mm_per_px_2304_marker') for r in runs], '{:.2f}')} |")
    L += ["", "## Camera vs the LD06 body (offline: box 38.6 x 33.3 x 38.6 mm at the lidar position; Camera Module 3 "
          "board 25 x 24 x 11.5 mm)", "",
          "| mount | image pixels behind the LD06 [%] | ball rays through the LD06 [%] approach / closing | "
          "gap camera board - LD06 [mm] |", "|---|---|---|---|"]
    for c in cams:
        lb = runs[-1]["ld06_body"].get(c, {}) if runs else {}
        cell = lambda p, rs=runs: ms([100.0 * r["cams"][c][p]["ball_ld06"] / r["cams"][c][p]["ball_in"]  # noqa
                                      for r in rs if r["cams"][c][p].get("ball_in")])
        L.append(f"| {c} | {lb.get('px_blocked_pct', float('nan')):.1f} | {cell('approach')} / {cell('closing')} | "
                 f"{1000 * lb.get('board_gap_m', float('nan')):.0f}{' (overlap)' if lb.get('board_overlap') else ''} |")
    names = [m["name"] for m in pc["gripper_markers"]]
    L += ["", "## Camera: gripper markers, detected [%] approach / closing (in frame from the FK [%] approach / "
          "closing); runs that had the marker: " + ", ".join(f"{n} {sum(n in r['markers'] for r in runs)}"
                                                          for n in names), "",
          "| mount | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c in cams:
        cells = []
        for n in names:
            rs = [r for r in runs if n in r["markers"]]
            cell = lambda k, p: ms([pct(r["cams"][c][p], k) for r in rs if r["cams"][c][p]["n"]], "{:.0f}")  # noqa
            cells.append(f"{cell('mk_det_' + n, 'approach')} / {cell('mk_det_' + n, 'closing')} "
                         f"({cell('mk_in_' + n, 'approach')} / {cell('mk_in_' + n, 'closing')})")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## Camera: ArUco markers detected per image (table ids 0-3 / floor ids 10+)", "",
          "| mount | hover table / floor | picking table / floor | landing table / floor |", "|---|---|---|---|"]
    for c in cams:
        cell = lambda k, p: ms([np.mean(r["cams"][c][p][k]) if r["cams"][c][p][k] else None for r in runs])  # noqa
        L.append(f"| {c} | " + " | ".join(f"{cell('table', p)} / {cell('floor', p)}"
                                         for p in ("hover", "picking", "landing")) + " |")
    L += ["", "## Lidar (LD06-like, scan plane body x-z)", "",
          "| phase | scans | table beams [% of 450] | table points / s | scans with >= 3 table points / s | "
          "scans with a ball beam [%] | ball beams / scan (when hit) | plane cuts the ball [%] | "
          "blocked beams / scan | table height from 1 scan, noise σ [cm] | ball top from 1 scan [cm] |",
          "|" + "---|" * 11]
    for p in PHASES:
        def lc(f):
            return [f(r["lidar"][p]) for r in runs if r["lidar"][p]["n"]]
        rate = runs[0]["scan_rate"] if runs else 10.0
        L.append(f"| {p} | {ms(lc(lambda s: s['n']), '{:.0f}')} | "
                 f"{ms(lc(lambda s: 100 * np.mean(s['table_frac'])))} | "
                 f"{ms(lc(lambda s: rate * np.mean(s['table_pts'])), '{:.0f}')} | "
                 f"{ms(lc(lambda s: rate * np.mean(np.array(s['table_pts']) >= 3)), '{:.1f}')} | "
                 f"{ms(lc(lambda s: 100 * s['ball_hit'] / s['n']))} | "
                 f"{ms(lc(lambda s: np.mean([x for x in s['ball_pts'] if x]) if s['ball_hit'] else None))} | "
                 f"{ms(lc(lambda s: 100 * s['cut'] / s['n']))} | "
                 f"{ms(lc(lambda s: np.mean(s['blocked'])))} | "
                 f"{ms(lc(lambda s: 100 * np.mean(s['h_err']) if s['h_err'] else None), '{:.2f}')} "
                 f"(std {ms(lc(lambda s: 100 * np.std(s['h_err']) if s['h_err'] else None), '{:.2f}')}) | "
                 f"{ms(lc(lambda s: 100 * np.mean(s['top_err']) if s['top_err'] else None), '{:.2f}')} "
                 f"(std {ms(lc(lambda s: 100 * np.std(s['top_err']) if s['top_err'] else None), '{:.2f}')}) |")
    L += ["", "## Lidar, round 3: kept angles -170..-10 deg only, LD06 noise σ 1.5 / 3 cm (offline)", "",
          "Table height = median of the table hits of one scan; ball centre z = circle of the known radius (25 mm) "
          "cut by the scan plane, fitted to the hits within 5 cm of the ball (`vision_geom.ball_from_scan`); "
          "'max' = highest ball hit - ball top (round 2 method). Error vs truth, mean (std) over the scans, then ± "
          "over the runs. Fits [% of scans] = scans with a fit.", "",
          "| phase | blocked beams / scan (kept angles) | table height σ1.5 [cm] | table height σ3 [cm] | "
          "ball z fit σ1.5 [cm] | fits σ1.5 [%] | ball z fit σ3 [cm] | fits σ3 [%] | max σ1.5 [cm] | max σ3 [cm] |",
          "|" + "---|" * 10]
    for p in PHASES:
        def lc(f):
            return [f(r["lidar"][p]) for r in runs if r["lidar"][p]["n"]]

        def me(k):
            return (f"{ms(lc(lambda s: 100 * np.mean(s[k]) if s[k] else None), '{:.2f}')} "
                    f"({ms(lc(lambda s: 100 * np.std(s[k]) if s[k] else None), '{:.2f}')})")
        L.append(f"| {p} | {ms(lc(lambda s: np.mean(s['blocked_kept']) if s['blocked_kept'] else None))} | "
                 f"{me('h_0.015')} | {me('h_0.03')} | {me('fit_0.015')} | "
                 f"{ms(lc(lambda s: 100 * len(s['fit_0.015']) / s['n']))} | {me('fit_0.03')} | "
                 f"{ms(lc(lambda s: 100 * len(s['fit_0.03']) / s['n']))} | {me('max_0.015')} | {me('max_0.03')} |")
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    plot(runs, cams, a.out + ".png")
    print("\n".join(L))


def plot(runs, cams, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(cams))
    new = [r for r in runs if len(r["markers"]) > 1] or runs  # marker panel: runs with all candidate markers
    for ax, (key, title, rs) in zip(axs, (("ball_vis", "ball visible (in frame, not occluded) [%]", runs),
                                          ("mk_det_any", "any gripper marker (A / B / C) detected [%]", new))):
        for k, (p, col) in enumerate((("approach", "#1f5fa8"), ("closing", "#d9822b"))):
            v = [[100.0 * r["cams"][c][p][key] / r["cams"][c][p]["n"] if r["cams"][c][p]["n"] else np.nan
                  for r in rs] for c in cams]
            m = [np.nanmean(a) for a in v]
            e = [np.nanstd(a, ddof=1) if len(a) > 1 else 0 for a in v]
            ax.bar(x + (k - 0.5) * 0.38, m, 0.36, yerr=e, color=col, label=p, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("cam_", "") for c in cams], rotation=45, fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    ax = axs[2]
    for k, (p, col) in enumerate((("hover", "#8a8a8a"), ("picking", "#1f5fa8"), ("landing", "#d9822b"))):
        v = [[np.mean(r["cams"][c][p]["table"]) + np.mean(r["cams"][c][p]["floor"]) if r["cams"][c][p]["n"]
              else np.nan for r in runs] for c in cams]
        ax.bar(x + (k - 1) * 0.27, [np.nanmean(a) for a in v], 0.25, color=col, label=p)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("cam_", "") for c in cams], rotation=45, fontsize=8)
    ax.set_title("ArUco markers detected per image (table + floor)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle("Camera mount sweep (x offset 0 / 5 / 10 / 15 cm, y05 / y10: +5 / +10 cm lateral; wx: image width along "
                 "body x, wy: along y)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main()

"""Geometry of the onboard visual servoing (P7-3 round 3, 2026-10-29): table markers, camera pose, ball, LD06 scan.

Frames: table frame of the arm project (table top z = 0, the task frame of a drone exactly at its work position);
camera = OpenCV optical frame (x right, y down, z along the view); LD06 sensor frame (scan in its x-y plane, angle 0
= sensor x).
Table markers lie flat on the table, corners TL, TR, BR, BL as the arm project (assarm_perception.vision
marker_corners_world): local (-h, h), (h, h), (h, -h), (-h, -h) turned by the marker yaw.
"""

import math
from collections import deque

import cv2
import numpy as np

BALL_R = 0.025  # m, the 50 mm ball


def marker_corners(x, y, yaw, size, z=0.0):
    """table xyz of the four corners (TL, TR, BR, BL) of a flat marker"""
    h = size / 2.0
    local = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
    c, s = math.cos(yaw), math.sin(yaw)
    xy = local @ np.array([[c, -s], [s, c]]).T + [x, y]
    return np.hstack([xy, np.full((4, 1), z)])


def solve_pose(corners, ids, markers, K, dist=None):
    """camera pose in the table frame from the detected table markers: (R_tc, t_tc, rms_px, ids used) or None.
    markers: {id: (corners 4x3 table)}"""
    if ids is None:
        return None
    obj, img, used = [], [], []
    for c, i in zip(corners, np.asarray(ids).ravel()):
        if int(i) in markers:
            obj.append(markers[int(i)])
            img.append(np.asarray(c, float).reshape(4, 2))
            used.append(int(i))
    if not used:
        return None
    obj, img = np.vstack(obj).astype(float), np.vstack(img).astype(float)
    dist = np.zeros(5) if dist is None else dist
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE if len(used) == 1 else
                                  cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    if len(used) > 1:
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    R_ct = cv2.Rodrigues(rvec)[0]  # table -> camera
    return R_ct.T, (-R_ct.T @ tvec).ravel(), rms, used


def marker_center_camera(corners, size, K, dist=None):
    """centre of one small marker (e.g. on the gripper) in the camera frame, IPPE"""
    h = size / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    ok, _, tvec = cv2.solvePnP(obj, np.asarray(corners, float).reshape(4, 2), K,
                               np.zeros(5) if dist is None else dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return tvec.ravel() if ok else None


def find_ball(bgr, hsv_lo, hsv_hi, min_area=30.0):
    """largest blob in the HSV range: (u, v, area px, circularity) or None"""
    mask = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), tuple(hsv_lo), tuple(hsv_hi))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < min_area:
        return None
    m = cv2.moments(c)
    per = cv2.arcLength(c, True)
    return m["m10"] / m["m00"], m["m01"] / m["m00"], area, 4 * math.pi * area / max(per * per, 1e-9)


def ray_plane(u, v, K, R_tc, t_tc, z):
    """table point where the camera ray through pixel (u, v) meets the plane z (table), or None"""
    ray = R_tc @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    if abs(ray[2]) < 1e-9:
        return None
    s = (z - t_tc[2]) / ray[2]
    return t_tc + s * ray if s > 0 else None


def ball_area_px(K, R_tc, t_tc, p, r=BALL_R):
    """expected image area [px] of a ball of radius r centred at table point p (small-angle disc)"""
    d = float(np.linalg.norm(p - t_tc))
    return math.pi * (K[0, 0] * r / d) * (K[1, 1] * r / d) if d > r else 0.0


def scan_points(ranges, angle_min, angle_inc, rmin, rmax, use_deg):
    """LD06 hits in the sensor frame (n x 3) and their angles [deg], only the angles within use_deg (the beams to the
    drone's own body left out) and the valid ranges"""
    r = np.asarray(ranges, float)
    a = angle_min + angle_inc * np.arange(len(r))
    ad = np.degrees(np.arctan2(np.sin(a), np.cos(a)))
    keep = (ad >= use_deg[0]) & (ad <= use_deg[1]) & np.isfinite(r) & (r >= rmin) & (r <= rmax)
    return np.stack([r[keep] * np.cos(a[keep]), r[keep] * np.sin(a[keep]), np.zeros(keep.sum())], -1), ad[keep]


def urdf_boxes(urdf_xml):
    """<collision><box> of every URDF link: [(link, R in the link, centre in the link, half size)]"""
    import xml.etree.ElementTree as ET
    out = []
    for link in ET.fromstring(urdf_xml).findall("link"):
        for c in link.findall("collision"):
            box = c.find("geometry/box")
            if box is None:
                continue
            o = c.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            out.append((link.get("name"), rpy_R(*rpy), np.array(xyz), np.array([float(v) for v in
                                                                                 box.get("size").split()]) / 2))
    return out


def rpy_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def in_boxes(p, boxes, margin=0.0):
    """mask of the points p (n x 3) inside any box (R, centre, half size; same frame as p) grown by margin"""
    p = np.asarray(p, float)
    m = np.zeros(len(p), bool)
    for R, c, h in boxes:
        m |= np.all(np.abs((p - c) @ R) <= h + margin, axis=1)
    return m


def table_offset(pts_table, extent_x, extent_y, gate, margin=0.03, exclude=None, exclude_r=0.05, min_pts=10):
    """height of the table top in the table frame seen by the scan (0 if the camera pose is right): median z of the
    hits over the table (inside the extents less margin, |z| < gate, away from `exclude` xy) -> (dz, n) or None"""
    p = np.asarray(pts_table, float)
    if len(p) == 0:
        return None
    m = (p[:, 0] > extent_x[0] + margin) & (p[:, 0] < extent_x[1] - margin) & \
        (p[:, 1] > extent_y[0] + margin) & (p[:, 1] < extent_y[1] - margin) & (np.abs(p[:, 2]) < gate)
    if exclude is not None:
        m &= np.hypot(p[:, 0] - exclude[0], p[:, 1] - exclude[1]) > exclude_r
    if m.sum() < min_pts:
        return None
    return float(np.median(p[m, 2])), int(m.sum())


def fit_circle_known_r(q, r, c0, iters=20):
    """centre of a circle of known radius r through the 2D points q (Gauss-Newton on |q - c| - r from c0) ->
    (centre, rms) or None"""
    q = np.asarray(q, float)
    if len(q) < 3:
        return None
    c = np.asarray(c0, float).copy()
    for _ in range(iters):
        d = q - c
        n = np.linalg.norm(d, axis=1)
        if np.any(n < 1e-9):
            return None
        res = n - r
        J = -d / n[:, None]
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c += step
        if np.linalg.norm(step) < 1e-7:
            break
    res = np.linalg.norm(q - c, axis=1) - r
    return c, float(np.sqrt(np.mean(res ** 2)))


def ball_from_scan(pts_table, o, e1, e2, ball_xy, r=BALL_R, near=0.05, z_lo=0.01, z_hi=0.08):
    """ball centre z (table) from the scan hits on the ball: circle of the known radius cut by the scan plane
    (origin o, in-plane axes e1, e2, all table frame) fitted to the hits within `near` of ball_xy (horizontal) and
    between z_lo and z_hi above the table -> (z, n points, rms) or None"""
    p = np.asarray(pts_table, float)
    if len(p) == 0:
        return None
    m = (np.hypot(p[:, 0] - ball_xy[0], p[:, 1] - ball_xy[1]) < near) & (p[:, 2] > z_lo) & (p[:, 2] < z_hi)
    if m.sum() < 3:
        return None
    n = np.cross(e1, e2)
    c_guess = np.array([ball_xy[0], ball_xy[1], r])
    d = float((c_guess - o) @ n)  # ball centre from the scan plane (ball xy from the camera)
    if abs(d) >= 0.9 * r:
        return None
    r_cut = math.sqrt(r * r - d * d)
    q = np.stack([(p[m] - o) @ e1, (p[m] - o) @ e2], -1)
    fit = fit_circle_known_r(q, r_cut, [(c_guess - o) @ e1, (c_guess - o) @ e2])
    if fit is None:
        return None
    c2, rms = fit
    c = o + c2[0] * e1 + c2[1] * e2 + d * n
    return float(c[2]), int(m.sum()), rms


class BallRecorder:
    """ball position in the table frame recorded before the gripper hides it: good samples (fully visible) are kept
    for `window` s; record() is their median; freeze() keeps the record from then on (occlusion started)"""

    def __init__(self, window=1.0):
        self.window = window
        self.good = deque()
        self.frozen = None

    def reset(self):
        self.good.clear()
        self.frozen = None

    def add(self, t, p):
        if self.frozen is not None:
            return
        self.good.append((t, np.asarray(p, float)))
        while self.good and t - self.good[0][0] > self.window:
            self.good.popleft()

    def freeze(self):
        if self.frozen is None and self.good:
            self.frozen = self.record()

    def record(self):
        """(t of the last good sample, median position) or None"""
        if self.frozen is not None:
            return self.frozen
        if not self.good:
            return None
        return self.good[-1][0], np.median(np.array([p for _, p in self.good]), axis=0)

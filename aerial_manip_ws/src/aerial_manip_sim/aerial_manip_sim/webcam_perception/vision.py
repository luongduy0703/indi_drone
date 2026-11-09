"""ROS-free vision maths: ArUco detection, camera pose from the table markers, pixel -> table point.

Conventions
-----------
* World frame: table surface is z = 0 (same as assarm_description).
* Camera frame: OpenCV optical frame (x right, y down, z forward).
* A marker's yaw is the world angle of its own x axis, i.e. the direction of the right-hand edge of
  the printed marker image (OpenCV corner order TL, TR, BR, BL).
"""
from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------- ArUco

def make_aruco_detector(dictionary_name='DICT_4X4_50', pixels_per_cell=8):
    """Return detect(gray) -> (corners, ids) for both the OpenCV >= 4.7 API and the 4.5 API (Pi)."""
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary_name))
    # Far, steeply viewed markers decode unreliably with the default 4 px per cell.
    if hasattr(aruco, 'ArucoDetector'):
        params = aruco.DetectorParameters()
    else:
        params = aruco.DetectorParameters_create()
    params.perspectiveRemovePixelPerCell = pixels_per_cell
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

    if hasattr(aruco, 'ArucoDetector'):
        detector = aruco.ArucoDetector(dictionary, params)

        def detect(gray):
            corners, ids, _ = detector.detectMarkers(gray)
            return corners, ids
    else:
        def detect(gray):
            corners, ids, _ = aruco.detectMarkers(gray, dictionary, parameters=params)
            return corners, ids
    return detect


@dataclass
class TableMarker:
    marker_id: int
    x: float
    y: float
    yaw: float  # rad


def marker_corners_world(marker, size):
    """World xyz of the four corners (TL, TR, BR, BL) of a marker lying flat on the table."""
    h = size / 2.0
    local = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
    c, s = np.cos(marker.yaw), np.sin(marker.yaw)
    rot = np.array([[c, -s], [s, c]])
    xy = local @ rot.T + np.array([marker.x, marker.y])
    return np.hstack([xy, np.zeros((4, 1))])


# --------------------------------------------------------------------------- camera pose

@dataclass
class CameraPose:
    rotation: np.ndarray      # 3x3, camera axes expressed in world (R_world_camera)
    position: np.ndarray      # camera centre in world
    reprojection_px: float    # RMS reprojection error of the marker corners
    markers_used: int


def solve_camera_pose(corners, ids, markers, size, camera_matrix, dist_coeffs):
    """Camera pose in the world from every detected table marker (4 corners each). None if < 1 marker."""
    if ids is None:
        return None
    by_id = {m.marker_id: m for m in markers}
    obj, img, used = [], [], 0
    for c, i in zip(corners, np.asarray(ids).ravel()):
        if int(i) not in by_id:
            continue
        obj.append(marker_corners_world(by_id[int(i)], size))
        img.append(np.asarray(c, dtype=np.float64).reshape(4, 2))
        used += 1
    if not used:
        return None
    obj = np.vstack(obj).astype(np.float64)
    img = np.vstack(img).astype(np.float64)

    # A single marker is a 4-point planar problem; IPPE is the stable solver for that case.
    flags = cv2.SOLVEPNP_IPPE if used == 1 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, dist_coeffs, flags=flags)
    if not ok:
        return None
    if used > 1:
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, camera_matrix, dist_coeffs, rvec, tvec)

    proj, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))

    r_cw = cv2.Rodrigues(rvec)[0]           # world -> camera
    rotation = r_cw.T                       # camera -> world
    position = (-r_cw.T @ tvec).ravel()
    return CameraPose(rotation, position, rms, used)


class PoseFilter:
    """Exponential smoothing for a fixed camera; rotation averaged through quaternions."""

    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.position = None
        self.quat = None

    def update(self, pose):
        q = matrix_to_quaternion(pose.rotation)
        if self.position is None:
            self.position, self.quat = pose.position.copy(), q
        else:
            if np.dot(q, self.quat) < 0:
                q = -q
            self.position = (1 - self.alpha) * self.position + self.alpha * pose.position
            self.quat = (1 - self.alpha) * self.quat + self.alpha * q
            self.quat /= np.linalg.norm(self.quat)
        return self.position, self.quat


# --------------------------------------------------------------------------- geometry

def matrix_to_quaternion(r):
    """Rotation matrix -> quaternion (x, y, z, w)."""
    t = np.trace(r)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quaternion_to_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pixel_to_plane(u, v, camera_matrix, dist_coeffs, rotation, position, plane_z):
    """Intersect the camera ray through pixel (u, v) with the horizontal plane z = plane_z (world)."""
    pt = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), camera_matrix, dist_coeffs)
    ray = rotation @ np.array([pt[0, 0, 0], pt[0, 0, 1], 1.0])
    if abs(ray[2]) < 1e-9:
        return None
    t = (plane_z - position[2]) / ray[2]
    if t <= 0:
        return None
    return position + t * ray


def project_world_point(p, camera_matrix, dist_coeffs, rotation, position):
    """World point -> pixel (for drawing)."""
    r_cw = rotation.T
    tvec = -r_cw @ position
    px, _ = cv2.projectPoints(np.asarray(p, dtype=np.float64).reshape(1, 3),
                              cv2.Rodrigues(r_cw)[0], tvec, camera_matrix, dist_coeffs)
    return px.reshape(2)


# --------------------------------------------------------------------------- object detection

@dataclass
class Blob:
    u: float
    v: float
    radius_px: float
    area_px: float
    contour: np.ndarray


def find_colour_blob(bgr, hsv_lower, hsv_upper, min_area_px=30.0, min_circularity=0.4):
    """Largest roughly round blob inside an HSV range. Hue may wrap (lower H > upper H, e.g. red)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo, hi = np.array(hsv_lower), np.array(hsv_upper)
    if lo[0] <= hi[0]:
        mask = cv2.inRange(hsv, lo, hi)
    else:
        mask = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]])) | \
            cv2.inRange(hsv, np.array([0, lo[1], lo[2]]), hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area_px:
            continue
        perimeter = cv2.arcLength(c, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        if circularity < min_circularity:
            continue
        if best is None or area > best.area_px:
            m = cv2.moments(c)
            (_, _), r = cv2.minEnclosingCircle(c)
            best = Blob(m['m10'] / m['m00'], m['m01'] / m['m00'], r, area, c)
    return best


# --------------------------------------------------------------------------- sensor_msgs/Image

def image_to_bgr(height, width, encoding, step, data):
    """Convert raw Image fields to a BGR array without cv_bridge (avoids clashing OpenCV builds)."""
    buf = np.frombuffer(data, dtype=np.uint8)
    if encoding in ('rgb8', 'bgr8'):
        img = buf.reshape(height, step)[:, :width * 3].reshape(height, width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if encoding == 'rgb8' else img.copy()
    if encoding in ('mono8', '8UC1'):
        img = buf.reshape(height, step)[:, :width]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if encoding in ('yuv422', 'yuyv', 'yuv422_yuy2'):
        img = buf.reshape(height, step)[:, :width * 2].reshape(height, width, 2)
        return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)
    raise ValueError(f'unsupported image encoding: {encoding}')

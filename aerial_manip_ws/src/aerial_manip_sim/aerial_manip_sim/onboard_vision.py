"""onboard_vision: the downward camera and the LD06 of the drone, anchored to the table markers (P7-3 round 3,
decision 2026-10-29). Replaces the arm project's fixed webcam (object position) and the drone pose of arm_servo.

Every image (camera config perception_servo of indi_sim/config/f450_arm.yaml, OpenCV K from its FOV):
  1. ArUco DICT_4X4_50: table markers (ids 0-3 of the arm project, 4-7 around the ball area, the world json) -> camera
     pose in the table frame (PnP on every corner, >= min_markers markers, RMS <= max_rms_px)
  2. -> base_link and arm base in the table frame (the camera mount); z corrected by the LD06 table height (below)
     -> /vision/drone_pose (PoseStamped, world ENU of the model origin through table_pose: a fixed placement, the
     same frame arm_servo works in; no Gazebo / PX4 pose is used)
  3. ball (HSV blob) -> table point on the plane z = object_height through the pixel ray; visible share = blob area /
     expected disc area. Share >= pub_share: /object/position (table frame, as the arm project's object_localizer,
     for task_manager through arm_motion). Share >= good_share and round: a good sample for the ball record.
     The record (median of the good samples of the last record_window s) is frozen at the first image without a good
     sample while task_manager is RETURNING (the gripper starts hiding the ball) and released when RETURNING ends:
     the ball position recorded before the gripper hides it, in the table marker frame (not the image, not the EKF).
     /vision/ball_record (PointStamped, table frame, stamp = last good sample; z = LD06 table height + ball radius,
     round 6 (c): the ball rests on the table, and the LD06 ball fits sat 5-8 mm high).
  4. gripper markers (A main, B backup; Plate_1 frame, config) in the same image: measured (IPPE of the small
     marker, camera -> table with the pose of 1.) minus predicted (arm FK of the measured joints with the arm base of
     2.) = /vision/grasp_residual (Vector3Stamped, table frame): what the base pose + FK chain gets wrong at the
     gripper, measured against the table markers, so independent of the drone drift. arm_servo removes it.
Every scan (LD06, angles use_deg only: the upper half hits the body plate):
  - hits -> table frame with the latest raw camera pose; table top hits (inside the table extents, |z| < gate, away
    from the ball) -> median z = error of the camera height dz of the camera pose used for the scan, so camera z - dz
    = the base_link height measured by the LD06 alone (the camera z noise cancels, the tilt does not); round 4 step 3:
    the pose z (step 2) is the median of these LD06 heights over the scans of the last lidar_timeout s (the camera z
    without a fresh scan)
  - round 5 step 4: hits inside the drone's boxes (landing gear, body: drone_obstacles, base_link) or the arm's URDF
    collision boxes (FK of the measured joints, fingers included), each grown by lidar_box_margin, are dropped first;
    the table height uses the hits within +-lidar_gate of the table plane (the expected table height band)
  - hits near the ball (horizontal < 5 cm from it, 1-8 cm above the table) -> circle of the known ball radius cut by
    the scan plane -> ball centre z, a confirmation only (count and median z in /vision/state "rec"); the record's
    z is the median table height of the scans in the pose frame (median - this scan's LD06 base height) + radius
/vision/state (String JSON per image): markers, RMS, pose, LD06 dz, ball share, record, gripper marker, residual,
processing time. snap_dir: a JPEG every snap_period s and every marker detection with its corners (detections.jsonl).
SIM ONLY in this form (gz image topics); the same steps run on the companion with the real camera / LD06 drivers.
"""

import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PointStamped, PoseStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState, LaserScan
from std_msgs.msg import String

from aerial_manip_sim.arm_model import rot_axis
from aerial_manip_sim.arm_motion import ARM_MOUNT, BASE_LINK_Z, TASK_BASE_OFFSET
from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, ArmModel
from aerial_manip_sim.vision_geom import (BALL_R, BallRecorder, ball_area_px, ball_from_scan, find_ball, in_boxes,
                                          marker_center_camera, marker_corners, ray_plane, rpy_R, scan_points,
                                          solve_pose, table_offset, urdf_boxes)

SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
# the 2.7 MB images go over UDP in fragments (larger than the FastDDS shared memory segment): best effort lost whole
# frames with any fragment (P7-3 round 4 step 1: gz renders 30 Hz, 11.6-13 Hz arrived); reliable resends the fragments
IMAGE_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SIM = Path.home() / "INDI_drone" / "indi_sim"


def camera_matrix(c):
    """K of the servo camera config (fx / fy from the horizontal / vertical FOV, as the gz lens projection)"""
    fx = c["width"] / 2 / math.tan(math.radians(c["hfov_deg"]) / 2)
    fy = c["height"] / 2 / math.tan(math.radians(c["vfov_deg"]) / 2)
    return np.array([[fx, 0, c["width"] / 2], [0, fy, c["height"] / 2], [0, 0, 1.0]])


def camera_mount_R(wide):
    """OpenCV camera axes in base_link for a downward camera (make_f450_arm.perception_elements: gz sensor x = view,
    y = image left, z = image up; wide x: image width along body x)"""
    xs = np.array([0.0, 0.0, -1.0])
    ys = np.array([1.0, 0.0, 0.0]) if wide == "x" else np.array([0.0, 1.0, 0.0])
    zs = np.cross(xs, ys)
    return np.column_stack([-ys, -zs, xs])


def quat_of(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


class OnboardVision(Node):
    def __init__(self):
        super().__init__("onboard_vision")
        p = self.declare_parameter
        p("f450_arm_config", str(SIM / "config" / "f450_arm.yaml"))
        p("pick_config", str(SIM / "config" / "pick_place.yaml"))
        p("world_json", str(SIM / "gz" / "worlds" / "indi_pick_place_servo.json"))
        # the arm project's table markers (assarm_perception config/perception_sim.yaml)
        p("old_marker_ids", [0, 1, 2, 3])
        p("old_marker_x", [-0.20, 0.20, 0.20, -0.20])
        p("old_marker_y", [-0.02, -0.02, -0.24, -0.24])
        p("old_marker_yaw_deg", [-90.0, -90.0, -90.0, -90.0])
        p("old_marker_size", 0.05)
        p("new_marker_yaw_deg", -90.0)          # table_markers_servo (make_pick_world.py tiles, the arm project's
                                                # corner convention; checked on the smoke images, RMS 0.5 px)
        p("table_pose", [0.0, 0.0, 0.0, 0.0])   # world x y z yaw of the table frame (fixed placement)
        p("task_base_offset", TASK_BASE_OFFSET)
        p("object_height", 0.025)               # m, ball centre above the table (task.yaml)
        p("hsv_lo", [5, 150, 80])               # orange ball (p73_probe: the stand wedges excluded)
        p("hsv_hi", [16, 255, 255])
        p("min_markers", 2)
        p("max_rms_px", 3.0)
        p("pub_share", 0.5)                     # visible share of the ball disc to publish /object/position
        p("good_share", 0.8)                    # ... to be a good sample of the record
        p("min_circularity", 0.7)
        p("record_window", 1.0)                 # s
        p("lidar_gate", 0.06)                   # m, |table hit z| for the height check
        p("lidar_timeout", 0.35)                # s, LD06 height correction age
        p("max_residual", 0.03)                 # m, gripper marker residual larger = rejected
        p("drone_obstacles", "")                # config/f450_obstacles.yaml (drone boxes, base_link); "" = none
        p("lidar_box_margin", 0.02)             # m, drone / arm boxes grown by this for the LD06 hits (~ its noise)
        p("snap_dir", "")                       # "" = no snapshots
        p("snap_period", 5.0)                   # s (sim)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        cfg = yaml.safe_load(open(g("f450_arm_config")))["perception_servo"]
        pick = yaml.safe_load(open(g("pick_config")))
        world = json.loads(Path(g("world_json")).read_text())
        self.cam, self.lid = cfg["camera"], cfg["lidar"]
        self.K = camera_matrix(self.cam)
        self.R_bc, self.t_bc = camera_mount_R(self.cam["wide"]), np.array(self.cam["xyz"], float)
        self.R_bl, self.t_bl = rot_axis([1, 0, 0], math.pi / 2), np.array(self.lid["xyz"], float)
        self.R_ba, self.t_ba = rot_axis([0, 0, 1], ARM_MOUNT[3]), np.array(ARM_MOUNT[:3], float)
        self.use_deg = self.lid["use_deg"]
        tp = g("table_pose")
        self.R_wt, self.t_wt = rot_axis([0, 0, 1], tp[3]), np.array(tp[:3], float)
        self.off = np.array(g("task_base_offset"), float)
        self.obj_h = g("object_height")
        self.ext_x, self.ext_y = pick["table_extent_x"], pick["table_extent_y"]
        self.markers = {}
        for i, x, y, yd in zip(g("old_marker_ids"), g("old_marker_x"), g("old_marker_y"), g("old_marker_yaw_deg")):
            self.markers[int(i)] = marker_corners(x, y, math.radians(yd), g("old_marker_size"))
        for i, x, y in world.get("table_markers", []):
            self.markers[int(i)] = marker_corners(x, y, math.radians(g("new_marker_yaw_deg")),
                                                  world["table_marker_size"], z=0.0005)
        self.grip = {int(m["id"]): (m["name"], np.array(m["xyz"], float)) for m in cfg["gripper_markers"]}
        self.grip_order = [int(m["id"]) for m in cfg["gripper_markers"]]
        self.grip_size, self.grip_link = cfg["gripper_marker_size"], cfg["gripper_marker_link"]
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), prm)
        self.hsv_lo, self.hsv_hi = g("hsv_lo"), g("hsv_hi")
        self.min_markers, self.max_rms = g("min_markers"), g("max_rms_px")
        self.pub_share, self.good_share, self.min_circ = g("pub_share"), g("good_share"), g("min_circularity")
        self.gate, self.lidar_timeout, self.max_res = g("lidar_gate"), g("lidar_timeout"), g("max_residual")
        self.rec = BallRecorder(g("record_window"))
        self.box_margin = g("lidar_box_margin")
        self.drone_boxes = []                   # (R, centre, half) in base_link
        if g("drone_obstacles"):
            for b in yaml.safe_load(open(g("drone_obstacles")))["boxes"].values():
                self.drone_boxes.append((rpy_R(*b["rpy"]), np.array(b["xyz"], float), np.array(b["size"]) / 2))
        self.arm_boxes = []                     # (link, R, centre, half) in the link (URDF collision boxes)
        self.scan_stats = None                  # (kept angles, kept after the boxes, table hits) of the last scan
        self.snap_dir = Path(g("snap_dir")) if g("snap_dir") else None
        self.snap_period, self.t_snap = g("snap_period"), -1e9
        if self.snap_dir is not None:
            self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.ball_z = deque()                   # (t, z) LD06 ball fits while the record is open (confirmation only)
        self.table_h = deque()                  # (t, table height in the LD06-anchored pose frame) of the scans
        self.raw = None                         # (t, R_tc, t_tc) latest camera pose (no LD06 correction)
        self.dz = None                          # (t, dz, n) LD06 table height error of the camera pose
        self.z_lidar = deque()                  # (t, base_link z by the LD06) of the scans within lidar_timeout
        self.ball_xy = None                     # latest ball estimate (table xy)
        self.model = None
        self.q = {}
        self.task_state = ""
        self.counts = {"images": 0, "pose": 0, "ball": 0, "grip": 0, "scans": 0, "lidar_z": 0, "ball_fit": 0}

        sub = self.create_subscription
        sub(Image, f"/p73/{self.cam['name']}/image", self.on_image, IMAGE_QOS)
        sub(LaserScan, f"/p73/{self.lid['name']}/scan", self.on_scan, SENSOR_QOS)
        sub(JointState, "/joint_states", lambda m: self.q.update(zip(m.name, m.position)), 10)
        sub(String, "/task/robot_description", self.on_description, LATCHED)
        sub(String, "/task/state", self.on_task_state, 10)
        self.pub_pose = self.create_publisher(PoseStamped, "/vision/drone_pose", 10)
        self.pub_obj = self.create_publisher(PointStamped, "/object/position", 10)
        self.pub_rec = self.create_publisher(PointStamped, "/vision/ball_record", 10)
        self.pub_res = self.create_publisher(Vector3Stamped, "/vision/grasp_residual", 10)
        self.pub_state = self.create_publisher(String, "/vision/state", 50)
        self.get_logger().info(f"onboard vision (SIM ONLY topics): {len(self.markers)} table markers, K fx "
                               f"{self.K[0, 0]:.1f} fy {self.K[1, 1]:.1f}, gripper markers {self.grip_order}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_description(self, m):
        if self.model is None:
            self.model = ArmModel(m.data)
            self.arm_boxes = urdf_boxes(m.data)

    def on_task_state(self, m):
        state = m.data.split(":")[0]
        if state != "RETURNING" and self.task_state == "RETURNING":
            self.rec.reset()
            self.ball_z.clear()
            self.table_h.clear()
        self.task_state = state

    # ------------------------------------------------------------------ LD06
    def on_scan(self, m):
        self.counts["scans"] += 1
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if self.raw is None or abs(t - self.raw[0]) > 0.2:
            return
        _, R_tc, t_tc = self.raw
        R_tb = R_tc @ self.R_bc.T
        t_tb = t_tc - R_tb @ self.t_bc
        R_tl, o = R_tb @ self.R_bl, t_tb + R_tb @ self.t_bl
        pts, _ = scan_points(m.ranges, m.angle_min, m.angle_increment, m.range_min, m.range_max, self.use_deg)
        if not len(pts):
            return
        pt = o + pts @ R_tl.T
        n_angles = len(pt)
        boxes = self.body_boxes(R_tb, t_tb)
        if boxes:
            pt = pt[~in_boxes(pt, boxes, self.box_margin)]
        rec = self.rec.record()
        ball_xy = rec[1][:2] if rec is not None else self.ball_xy
        dz = table_offset(pt, self.ext_x, self.ext_y, self.gate, exclude=ball_xy)
        self.scan_stats = (n_angles, len(pt), dz[1] if dz is not None else 0)
        if dz is not None:
            self.dz = (t, *dz)
            self.z_lidar.append((t, t_tb[2] - dz[0]))
            while self.z_lidar and t - self.z_lidar[0][0] > self.lidar_timeout:
                self.z_lidar.popleft()
            # the pose z is the median LD06 base height (on_image), so the table sits at median - this scan's base z;
            # kept as the ball record (frozen once the gripper hides the ball)
            if self.rec.frozen is None:
                self.table_h.append((t, float(np.median([z for _, z in self.z_lidar])) - self.z_lidar[-1][1]))
                while self.table_h and t - self.table_h[0][0] > 2.0:
                    self.table_h.popleft()
            self.counts["lidar_z"] += 1
        if ball_xy is not None and self.rec.frozen is None:
            fit = ball_from_scan(pt - [0, 0, self.dz[1] if self.dz is not None and t - self.dz[0] < 0.2 else 0.0],
                                 o, R_tl[:, 0], R_tl[:, 1], ball_xy)
            if fit is not None:
                self.ball_z.append((t, fit[0]))
                self.counts["ball_fit"] += 1
                while self.ball_z and t - self.ball_z[0][0] > 2.0:
                    self.ball_z.popleft()

    def body_boxes(self, R_tb, t_tb):
        """the drone's and the arm's boxes in the table frame (R, centre, half) for a base_link pose"""
        out = [(R_tb @ R, t_tb + R_tb @ c, h) for R, c, h in self.drone_boxes]
        if self.model is not None and self.arm_boxes and all(j in self.q for j in ARM_JOINTS):
            R_ta, t_ta = R_tb @ self.R_ba, t_tb + R_tb @ self.t_ba
            for link, R, c, h in self.arm_boxes:
                T = self.model.link_transform(link, self.q)  # task frame (arm base at task_base_offset)
                out.append((R_ta @ T[:3, :3] @ R, t_ta + R_ta @ (T[:3, :3] @ c + T[:3, 3] - self.off), h))
        return out

    # ------------------------------------------------------------------ camera
    def on_image(self, m):
        c0 = time.perf_counter()
        self.counts["images"] += 1
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if m.encoding.lower().startswith("rgb") else img
        corners, ids, _ = self.det.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        st = {"t": round(t, 3)}
        if self.snap_dir is not None and t - self.t_snap >= self.snap_period:
            self.t_snap = t
            cv2.imwrite(str(self.snap_dir / f"{t:07.2f}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            with open(self.snap_dir / "detections.jsonl", "a") as f:
                f.write(json.dumps({"t": t, "markers": [] if ids is None else [
                    [int(i), *np.asarray(c, float).ravel().round(2).tolist()]
                    for c, i in zip(corners, np.asarray(ids).ravel())]}) + "\n")
        pose = solve_pose(corners, ids, self.markers, self.K)
        ok = pose is not None and len(pose[3]) >= self.min_markers and pose[2] <= self.max_rms
        if pose is not None:
            st.update(ids=pose[3], rms=round(pose[2], 3))
        if not ok:
            st["pose"] = False
            self.pub_state.publish(String(data=json.dumps(st)))
            self.track_ball_lost()
            return
        self.counts["pose"] += 1
        R_tc, t_tc = pose[0], pose[1]
        self.raw = (t, R_tc, t_tc)
        R_tb = R_tc @ self.R_bc.T
        t_tb = t_tc - R_tb @ self.t_bc
        zs = [z for tz, z in self.z_lidar if t - tz < self.lidar_timeout]
        if zs:
            dz = float(t_tb[2] - np.median(zs))  # camera height error against the LD06
            t_tb = t_tb - [0, 0, dz]
            t_tc = t_tc - [0, 0, dz]
            st["dz"] = round(dz, 4)
            st["dz_n"] = len(zs)
        st["pose"] = True
        if self.scan_stats is not None:
            st["scan"] = list(self.scan_stats)
        st["base"] = [round(float(v), 4) for v in t_tb]
        # drone model origin in the world through the table placement (arm_servo's frame)
        R_w = self.R_wt @ R_tb
        t_w = self.t_wt + self.R_wt @ t_tb - R_w @ [0, 0, BASE_LINK_Z]
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = m.header.stamp, "world"
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in t_w)
        (msg.pose.orientation.w, msg.pose.orientation.x, msg.pose.orientation.y,
         msg.pose.orientation.z) = quat_of(R_w)
        self.pub_pose.publish(msg)
        self.ball(m, t, bgr, R_tc, t_tc, st)
        self.gripper(m, corners, ids, R_tc, t_tc, R_tb, t_tb, st)
        st["ms"] = round((time.perf_counter() - c0) * 1e3, 1)
        self.pub_state.publish(String(data=json.dumps(st)))

    def track_ball_lost(self):
        if self.task_state == "RETURNING":
            self.rec.freeze()

    def ball(self, m, t, bgr, R_tc, t_tc, st):
        b = find_ball(bgr, self.hsv_lo, self.hsv_hi)
        p = None if b is None else ray_plane(b[0], b[1], self.K, R_tc, t_tc, self.obj_h)
        share = 0.0
        if p is not None:
            share = b[2] / max(ball_area_px(self.K, R_tc, t_tc, p), 1e-9)
            st["ball"] = [round(float(p[0]), 4), round(float(p[1]), 4), round(share, 3), round(b[3], 3)]
        good = p is not None and share >= self.good_share and b[3] >= self.min_circ
        if p is not None and share >= self.pub_share:
            self.counts["ball"] += 1
            self.ball_xy = p[:2]
            out = PointStamped()
            out.header.stamp, out.header.frame_id = m.header.stamp, "world"
            out.point.x, out.point.y, out.point.z = float(p[0]), float(p[1]), float(p[2])
            self.pub_obj.publish(out)
        if good:
            self.rec.add(t, p)
        elif self.task_state == "RETURNING":
            self.rec.freeze()
        rec = self.rec.record()
        if rec is not None and self.task_state == "RETURNING":
            # ball resting on the table: centre = LD06 table height + radius (P7-3 round 6 (c)); the LD06 fits on the
            # ball sat 5-8 mm high (fit geometry, round 5), they only confirm the ball (count, z) in /vision/state
            hs = [h for _, h in self.table_h]
            z = float(np.median(hs)) + BALL_R if len(hs) >= 3 else self.obj_h
            zs = [zf for _, zf in self.ball_z]
            out = PointStamped()
            out.header.frame_id = "world"
            out.header.stamp.sec, out.header.stamp.nanosec = int(rec[0]), int(round((rec[0] % 1) * 1e9)) % 1000000000
            out.point.x, out.point.y, out.point.z = float(rec[1][0]), float(rec[1][1]), z
            self.pub_rec.publish(out)
            st["rec"] = [round(rec[0], 3), round(float(rec[1][0]), 4), round(float(rec[1][1]), 4), round(z, 4),
                         len(zs), self.rec.frozen is not None, len(hs),
                         round(float(np.median(zs)), 4) if zs else None]

    def gripper(self, m, corners, ids, R_tc, t_tc, R_tb, t_tb, st):
        if ids is None or self.model is None or not all(j in self.q for j in ARM_JOINTS):
            return
        found = {int(i): c for c, i in zip(corners, np.asarray(ids).ravel()) if int(i) in self.grip}
        mid = next((i for i in self.grip_order if i in found), None)
        if mid is None:
            return
        pc = marker_center_camera(found[mid], self.grip_size, self.K)
        if pc is None:
            return
        meas = t_tc + R_tc @ pc
        T = self.model.link_transform(self.grip_link, {j: self.q[j] for j in ARM_JOINTS})
        mk_task = (T @ np.append(self.grip[mid][1], 1.0))[:3]
        R_ta, t_ta = R_tb @ self.R_ba, t_tb + R_tb @ self.t_ba
        pred = t_ta + R_ta @ (mk_task - self.off)
        res = meas - pred
        st["grip"] = [mid, *[round(float(v), 4) for v in res]]
        if np.linalg.norm(res[:2]) > self.max_res:
            st["grip_rejected"] = True
            return
        self.counts["grip"] += 1
        out = Vector3Stamped()
        out.header.stamp, out.header.frame_id = m.header.stamp, "table"
        out.vector.x, out.vector.y, out.vector.z = (float(v) for v in res)
        self.pub_res.publish(out)


def main():
    rclpy.init()
    node = OnboardVision()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.get_logger().info(f"counts {node.counts}")
        node.destroy_node()
        rclpy.try_shutdown()

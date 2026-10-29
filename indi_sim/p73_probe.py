#!/usr/bin/env python3
"""P7-3 perception study probe (SIM ONLY, started by sim.launch.py perception:=p73): reads the rendered images of
every camera mount (/p73/<cam>/image via ros_gz_bridge) and the LD06-like scans (/p73/<lidar>/scan), and keeps per
image: sim stamp, orange ball pixels (count, centroid, bounding box; HSV threshold of the ball material 0.9 0.35 0.1),
ArUco DICT_4X4_50 detections (id, corners in px); per scan: stamp and ranges. Written to <out>.npz on exit (and
every 20 s). Analysis with truth (drone, ball, joints from the rosbag): analyze_p73.py.

    python3 p73_probe.py --out logs/<tag>_<stamp>.p73     (use_sim_time)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, LaserScan

CFG = Path(__file__).resolve().parent / "config" / "x500_arm.yaml"
MODEL_SDF = Path(__file__).resolve().parent / "gz" / "models_p73" / "x500_arm" / "model.sdf"
HSV_LO, HSV_HI = (5, 150, 80), (16, 255, 255)  # orange ball (rendered hue 14 on OpenCV 0-180, S 162; the stand wedges: H 18 S 120)


class Probe(Node):
    def __init__(self, out, snap):
        super().__init__("p73_probe", parameter_overrides=[Parameter("use_sim_time", value=True)])
        pc = yaml.safe_load(open(CFG))["perception_p73"]
        self.out = Path(out)
        self.cams = [m["name"] for m in pc["camera"]["mounts"]]
        self.lidar = pc["lidar"]["name"]
        self.markers = [m["id"] for m in pc.get("gripper_markers", [])]
        # texture URI of the gripper markers in the model of this run (the first p73 runs had model://x500_arm, which
        # resolves to gz/models without the textures: plain white tiles, no detection possible)
        sdf = MODEL_SDF.read_text() if MODEL_SDF.exists() else ""
        i = sdf.find("aruco_4")
        self.marker_uri = sdf[sdf.rfind(">", 0, i) + 1:i].rsplit("/", 1)[0] if i >= 0 else None
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                           cv2.aruco.DetectorParameters())
        self.images, self.scans = [], []
        self.scan_meta = None
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        for c in self.cams:
            self.create_subscription(Image, f"/p73/{c}/image", lambda m, c=c: self.on_image(c, m), qos)
        self.create_subscription(LaserScan, f"/p73/{self.lidar}/scan", self.on_scan, qos)
        self.t_flush = time.time()
        self.snap, self.t_snap = snap, {}  # one JPEG per camera every `snap` sim s (visual check)
        self.get_logger().info(f"P7-3 probe (SIM ONLY): {len(self.cams)} cameras, lidar {self.lidar} -> {out}.npz")

    def on_image(self, cam, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if m.encoding.lower().startswith("rgb") else img
        mask = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), HSV_LO, HSV_HI)
        ys, xs = np.nonzero(mask)
        ball = [len(xs), float(xs.mean()) if len(xs) else -1.0, float(ys.mean()) if len(ys) else -1.0,
                int(xs.min()) if len(xs) else -1, int(ys.min()) if len(ys) else -1,
                int(xs.max()) if len(xs) else -1, int(ys.max()) if len(ys) else -1]
        corners, ids, _ = self.det.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        aru = [] if ids is None else [[int(i)] + c.reshape(-1).round(1).tolist() for i, c in zip(ids.ravel(), corners)]
        self.images.append((t, cam, ball, aru))
        if self.snap > 0 and t - self.t_snap.get(cam, -1e9) >= self.snap:
            self.t_snap[cam] = t
            d = self.out.parent / (self.out.name + "_snaps")
            d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / f"{cam}_{t:07.2f}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if time.time() - self.t_flush > 20.0:
            self.flush()

    def on_scan(self, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if self.scan_meta is None:
            self.scan_meta = {"angle_min": m.angle_min, "angle_increment": m.angle_increment,
                              "range_min": m.range_min, "range_max": m.range_max, "n": len(m.ranges)}
        self.scans.append((t, np.asarray(m.ranges, np.float32)))

    def flush(self):
        self.t_flush = time.time()
        tmp = self.out.with_name(self.out.name + ".tmp.npz")
        np.savez_compressed(tmp, images=np.array(json.dumps(self.images)),
                            scan_t=np.array([s[0] for s in self.scans]),
                            scans=np.array([s[1] for s in self.scans]) if self.scans else np.zeros((0, 0)),
                            meta=np.array(json.dumps({"cams": self.cams, "lidar": self.lidar, "gripper_markers": self.markers,
                                                      "gripper_marker_uri": self.marker_uri,
                                                      "scan": self.scan_meta})))
        tmp.replace(self.out.with_name(self.out.name + ".npz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap", type=float, default=5.0, help="sim s between saved JPEGs per camera (0 = none)")
    a, _ = ap.parse_known_args()
    rclpy.init()
    node = Probe(a.out, a.snap)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.flush()
        node.get_logger().info(f"{len(node.images)} images, {len(node.scans)} scans")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

"""fake_mocap: a motion capture system from the Gazebo pose, as external vision for EKF2 (Phase 7 P7-1, SIM ONLY).

The drone pose (gz /world/<gz_world>/pose/info, model gz_model) every gz message, plus
  white noise   position: noise_pos (m, standard deviation per axis); attitude: noise_att (rad, small rotation)
  slow bias     position, per axis: first-order Gauss-Markov, standard deviation bias_std (m), time constant
                bias_tau (s)
  delay         published delay (s) after the sample, stamped with the publishing time (timestamp_sample too): as a
                real MoCap -> ROS -> uXRCE pipeline that does not know its latency, EKF2_EV_DELAY compensates it.
                Published from the gz callback (no timer): the samples due at the time of the newest gz message, so
                the delay is rounded up to the gz pose period
-> px4_msgs/VehicleOdometry on /fmu/in/vehicle_visual_odometry: pose_frame NED, position from origin_enu (the spawn
point on the stand: the PX4 local frame of the GNSS / flow airframes, offboard_bridge module doc), attitude FRD -> NED,
velocities NaN, position variance noise_pos^2 (EKF2_EV_NOISE_MD 0: EKF2_EVP_NOISE is the lower bound, minimum 1 cm).
Also /mocap/pose (geometry_msgs/PoseStamped, world ENU, the noisy pose as sent) for the bag.

Airframe 4024_gz_x500_arm_ev (EKF2_EV_CTRL position + yaw, EKF2_HGT_REF vision, no magnetometer, no GNSS / flow).
"""

import collections
import math
import os
import threading

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from px4_msgs.msg import VehicleOdometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from aerial_manip_sim.px4_topics import px4_topic

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
ENU_TO_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])


def quat_matrix(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_quat(R):
    """rotation matrix -> (w, x, y, z), w >= 0"""
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(1 + t)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def enu_to_ned_pose(p_enu, R_enu_flu, origin_enu):
    """world ENU position / body FLU attitude -> NED position from origin_enu, body FRD attitude in NED"""
    return ENU_TO_NED @ (np.asarray(p_enu, float) - origin_enu), ENU_TO_NED @ R_enu_flu @ FLU_TO_FRD


def small_rotation(v):
    """rotation matrix of the rotation vector v (rad)"""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class GaussMarkov:
    """first-order Gauss-Markov process per axis: stationary standard deviation std, time constant tau"""

    def __init__(self, std, tau, rng, n=3):
        self.std, self.tau, self.rng = std, tau, rng
        self.x = rng.normal(0.0, std, n) if std > 0 else np.zeros(n)

    def step(self, dt):
        if self.std <= 0 or dt <= 0:
            return self.x
        a = math.exp(-dt / self.tau)
        self.x = a * self.x + self.std * math.sqrt(1 - a * a) * self.rng.normal(0.0, 1.0, len(self.x))
        return self.x


class FakeMocap(Node):
    def __init__(self):
        super().__init__("fake_mocap")
        p = self.declare_parameter
        p("gz_world", "indi_pick_place")
        p("gz_model", "x500_arm_0")
        p("origin_enu", [0.0, 0.0, 0.0])    # world ENU of the PX4 local origin (the spawn point, on the stand)
        p("noise_pos", 0.01)                # m, white, per axis (sweep 0.005 / 0.01 / 0.02 / 0.04)
        p("noise_att", 0.0035)              # rad, white (0.2 deg)
        p("bias_std", 0.005)                # m, slow bias per axis
        p("bias_tau", 30.0)                 # s
        p("delay", 0.02)                    # s, sample -> publish (EKF2_EV_DELAY 20 ms in airframe 4024)
        p("seed", 0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.origin = np.array(g("origin_enu"), float)
        self.noise_pos, self.noise_att, self.delay = g("noise_pos"), g("noise_att"), g("delay")
        self.rng = np.random.default_rng(g("seed"))
        self.bias = GaussMarkov(g("bias_std"), g("bias_tau"), self.rng)
        self.model = g("gz_model")
        self.queue = collections.deque()    # (sample time, position ENU, R ENU-FLU), noisy
        self.lock = threading.Lock()
        self.t_last = None
        self.pub = self.create_publisher(VehicleOdometry, px4_topic(VehicleOdometry, "/fmu/in/vehicle_visual_odometry"),
                                         PX4_QOS)
        self.pub_pose = self.create_publisher(PoseStamped, "/mocap/pose", 10)
        self.counts = {"samples": 0, "sent": 0}
        self._gz_subscribe(g("gz_world"))
        self.get_logger().warn(f"FAKE MoCap from the Gazebo pose (SIM ONLY): noise {self.noise_pos * 100:.1f} cm, "
                               f"bias {g('bias_std') * 100:.1f} cm / {g('bias_tau'):.0f} s, delay "
                               f"{self.delay * 1000:.0f} ms, origin {self.origin.round(3).tolist()}")

    def _gz_subscribe(self, world):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node as GzNode

        def cb(msg):
            t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
            for ps in msg.pose:
                if ps.name != self.model:
                    continue
                o, q = ps.position, ps.orientation
                with self.lock:
                    if self.t_last is not None and t <= self.t_last:
                        return
                    dt = 0.0 if self.t_last is None else t - self.t_last
                    self.t_last = t
                    p = np.array([o.x, o.y, o.z]) + self.bias.step(dt) + self.rng.normal(0.0, self.noise_pos, 3)
                    R = small_rotation(self.rng.normal(0.0, self.noise_att, 3)) @ quat_matrix(q.w, q.x, q.y, q.z)
                    self.queue.append((t, p, R))
                    self.counts["samples"] += 1
                    out = None
                    while self.queue and self.queue[0][0] + self.delay <= t + 1e-6:
                        out = self.queue.popleft()  # the newest due sample (older due ones are skipped)
                if out is not None and rclpy.ok():  # gz keeps calling back while rclpy shuts down
                    self.send(msg.header.stamp, out)
                return
        self._gz = GzNode()
        if not self._gz.subscribe(Pose_V, f"/world/{world}/pose/info", cb):
            raise RuntimeError(f"cannot subscribe to /world/{world}/pose/info")

    def send(self, stamp, sample):
        """sample (sample time, position ENU, R ENU-FLU) at the sim time stamp (gz time = PX4 time in SITL)"""
        _, p, R = sample
        pn, Rn = enu_to_ned_pose(p, R, self.origin)
        us = stamp.sec * 1000000 + stamp.nsec // 1000
        m = VehicleOdometry(timestamp=us, timestamp_sample=us, pose_frame=VehicleOdometry.POSE_FRAME_NED)
        m.position = [float(v) for v in pn]
        m.q = [float(v) for v in matrix_quat(Rn)]
        m.velocity_frame = VehicleOdometry.VELOCITY_FRAME_UNKNOWN
        m.velocity = [math.nan] * 3
        m.angular_velocity = [math.nan] * 3
        m.position_variance = [self.noise_pos ** 2] * 3
        m.orientation_variance = [self.noise_att ** 2] * 3
        m.velocity_variance = [math.nan] * 3
        self.pub.publish(m)
        ps = PoseStamped()
        ps.header.stamp.sec, ps.header.stamp.nanosec = stamp.sec, stamp.nsec
        ps.header.frame_id = "world"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in p)
        w, x, y, z = matrix_quat(R)
        ps.pose.orientation.w, ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z = w, x, y, z
        self.pub_pose.publish(ps)
        self.counts["sent"] += 1


def main():
    rclpy.init()
    node = FakeMocap()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f"{node.counts}")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

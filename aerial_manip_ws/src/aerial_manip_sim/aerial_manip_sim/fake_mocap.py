"""fake_mocap: a motion capture system from the Gazebo pose, as external vision for EKF2 (Phase 7 P7-1, SIM ONLY).

The drone pose (gz /world/<gz_world>/pose/info, model gz_model), plus
  white noise   position: noise_pos (m, standard deviation per axis); attitude: noise_att (rad, small rotation)
  slow bias     position, per axis: first-order Gauss-Markov, standard deviation bias_std (m), time constant
                bias_tau (s)
  delay         published delay (s) after the sample, stamped with the publishing time (timestamp_sample too): as a
                real MoCap -> ROS -> uXRCE pipeline that does not know its latency, EKF2_EV_DELAY compensates it
  rate          samples every 1 / rate (Hz), the true pose interpolated at the sample time (gz pose/info: 50 Hz);
                timing from the gz clock (every 4 ms physics step, no ROS timer): delay to the next 4 ms
  dropout       parameter: set to S > 0 (SetParameters), no output for S seconds from then (EV loss test, P7-1)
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


def ned_to_enu_pose(p_ned, R_ned_frd, origin_enu):
    """the inverse of enu_to_ned_pose: PX4 local NED position / body FRD attitude -> world ENU / body FLU"""
    return np.asarray(origin_enu, float) + ENU_TO_NED @ np.asarray(p_ned, float), ENU_TO_NED @ R_ned_frd @ FLU_TO_FRD


def small_rotation(v):
    """rotation matrix of the rotation vector v (rad)"""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def interpolate(poses, t):
    """true pose at t from time-ordered (time, position, quaternion w x y z): linear / normalised linear between the
    two around t (the newest at or before t if t is past the last), None before the first"""
    if not poses or t < poses[0][0] - 1e-9:
        return None
    for k in range(len(poses) - 1, -1, -1):
        if poses[k][0] <= t + 1e-9:
            break
    t0, p0, q0 = poses[k]
    if k + 1 >= len(poses):
        return p0.copy(), quat_matrix(*q0)
    t1, p1, q1 = poses[k + 1]
    s = (t - t0) / (t1 - t0)
    q1 = q1 if q0 @ q1 >= 0 else -q1
    q = (1 - s) * q0 + s * q1
    return p0 + s * (p1 - p0), quat_matrix(*(q / np.linalg.norm(q)))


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
        p("delay", 0.02)                    # s, sample -> publish (EKF2_EV_DELAY, launch mocap_delay sets both)
        p("rate", 50.0)                     # Hz, samples (gz pose/info comes at 50 Hz: interpolated in between)
        p("seed", 0)
        p("dropout", 0.0)                   # s: setting it (SetParameters) stops the output that long from now
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.origin = np.array(g("origin_enu"), float)
        self.noise_pos, self.noise_att, self.delay = g("noise_pos"), g("noise_att"), g("delay")
        self.period = 1.0 / g("rate")
        self.rng = np.random.default_rng(g("seed"))
        self.bias = GaussMarkov(g("bias_std"), g("bias_tau"), self.rng)
        self.model = g("gz_model")
        self.poses = collections.deque(maxlen=200)  # (gz time, position ENU, quaternion w x y z), true
        self.t_next = None                  # time of the next sample
        self.drop_until = -math.inf
        self.t_clock = 0.0
        self.lock = threading.Lock()
        self.pub = self.create_publisher(VehicleOdometry, px4_topic(VehicleOdometry, "/fmu/in/vehicle_visual_odometry"),
                                         PX4_QOS)
        self.pub_pose = self.create_publisher(PoseStamped, "/mocap/pose", 10)
        self.counts = {"samples": 0, "sent": 0, "dropped": 0}
        self.add_on_set_parameters_callback(self.on_params)
        self._gz_subscribe(g("gz_world"))
        self.get_logger().warn(f"FAKE MoCap from the Gazebo pose (SIM ONLY): noise {self.noise_pos * 100:.1f} cm, "
                               f"bias {g('bias_std') * 100:.1f} cm / {g('bias_tau'):.0f} s, delay "
                               f"{self.delay * 1000:.0f} ms, rate {g('rate'):.0f} Hz, "
                               f"origin {self.origin.round(3).tolist()}")

    def on_params(self, params):
        from rcl_interfaces.msg import SetParametersResult
        for prm in params:
            if prm.name == "dropout" and prm.value > 0:
                with self.lock:
                    self.drop_until = self.t_clock + float(prm.value)
                self.get_logger().warn(f"EV dropout {prm.value:.1f} s from sim {self.t_clock:.2f}")
        return SetParametersResult(successful=True)

    def _gz_subscribe(self, world):
        """gz pose/info (the true pose, 50 Hz) into a buffer; gz clock (every physics step, 4 ms) drives the output:
        each sample (every 1 / rate) is the true pose interpolated at its time, sent delay later"""
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        from gz.msgs10.clock_pb2 import Clock
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node as GzNode

        def on_pose(msg):
            t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
            for ps in msg.pose:
                if ps.name == self.model:
                    o, q = ps.position, ps.orientation
                    with self.lock:
                        if not self.poses or t > self.poses[-1][0]:
                            self.poses.append((t, np.array([o.x, o.y, o.z]), np.array([q.w, q.x, q.y, q.z])))
                    return

        def on_clock(msg):
            t = msg.sim.sec + msg.sim.nsec * 1e-9
            out = []
            with self.lock:
                self.t_clock = t
                if self.t_next is None and self.poses:
                    self.t_next = self.poses[-1][0]
                # due samples whose true pose is known (a pose at or after the sample time has arrived)
                while self.t_next is not None and self.t_next + self.delay <= t + 1e-6 and \
                        self.poses and self.poses[-1][0] >= self.t_next - 1e-9:
                    pose = interpolate(self.poses, self.t_next)
                    t_due = self.t_next + self.delay
                    self.t_next += self.period
                    if pose is None:
                        continue
                    pos, R = pose
                    pos = pos + self.bias.step(self.period) + self.rng.normal(0.0, self.noise_pos, 3)
                    R = small_rotation(self.rng.normal(0.0, self.noise_att, 3)) @ R
                    self.counts["samples"] += 1
                    if t < self.drop_until:
                        self.counts["dropped"] += 1
                        continue
                    out.append((t_due, pos, R))
            if out and rclpy.ok():  # gz keeps calling back while rclpy shuts down
                self.send(*out[-1])  # several due at once (a stalled clock): the newest

        self._gz = GzNode()
        if not self._gz.subscribe(Pose_V, f"/world/{world}/pose/info", on_pose):
            raise RuntimeError(f"cannot subscribe to /world/{world}/pose/info")
        if not self._gz.subscribe(Clock, f"/world/{world}/clock", on_clock):
            raise RuntimeError(f"cannot subscribe to /world/{world}/clock")

    def send(self, t_due, p, R):
        """sample (position ENU, R ENU-FLU) stamped t_due = its time + delay, exactly (sim time = PX4 time in SITL; the
        gz clock comes in 4 ms steps or coarser: stamping with the clock added up to a step to the delay)"""
        pn, Rn = enu_to_ned_pose(p, R, self.origin)
        us = int(round(t_due * 1e6))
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
        ps.header.stamp.sec, ps.header.stamp.nanosec = int(us // 1000000), int(us % 1000000) * 1000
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

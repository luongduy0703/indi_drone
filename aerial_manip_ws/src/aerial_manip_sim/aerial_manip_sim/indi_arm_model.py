"""J(q) feed-forward of PX4 INDI (MC_INDI_JQ_EN): full inertia and CoM of drone + arm (+ grasped object) from the arm
URDF and the joint angles, published as px4_msgs/IndiArmModel on /fmu/in/indi_arm_model.

    ros2 run aerial_manip_sim indi_arm_model --ros-args -p model_config:=<indi_arm_model.yaml>

Joint angles: `measured_topic` (sensor_msgs/JointState; servo potentiometer ADC on the hardware, /joint_states of
Gazebo in SITL) while it is fresh (< `measured_timeout`), otherwise `commanded_topic` (JointState of the commanded
angles, '' = none). Neither fresh: nothing is published (PX4 falls back to its safe inertia after MC_INDI_JQ_TOUT).

Grasped object: parameter `payload_mass` [kg] (or std_msgs/Float32 on ~/payload_mass from the task manager), at the
midpoint of the finger pads unless `payload_xyz` (arm root frame) is set. A heavier object than reported is NOT
compensated by the adaptive INDI (its s >= 1 never raises the inertia): report the mass before lifting.

arm_moving: a joint faster than `moving_speed` [rad/s] (finite difference of the joint angles, low-pass 0.1 s) or a
commanded angle more than `moving_error` [rad] from the measured one; kept `moving_hold` [s] after the motion (the
estimator window and the servo settling).

The model (yaml, indi_sim/export_arm_mass_model.py): fixed composite of the frame (mass, com, inertia; base_link FLU
about its com), arm mount (yaw, xyz of the arm root in base_link) and the URDF. Output in body FRD, CoM from the frame
centre (base_link origin = rotor plane centre).

Test hook: std_msgs/Bool on ~/suspend (true) stops publishing, as a lost companion link (SITL J(q) dropout tests).
"""

import math
import os

import numpy as np
import rclpy
import yaml
from px4_msgs.msg import IndiArmModel
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32

from aerial_manip_sim.arm_model import ArmModel, composite, rot_axis

FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])
JOINTS = ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4")


class MassModel:
    """f450_arm mass properties as a function of the joint angles (the companion side of J(q))"""

    def __init__(self, cfg, urdf_xml=None):
        self.arm = ArmModel(urdf_xml if urdf_xml is not None else open(os.path.expanduser(cfg["urdf"])).read())
        self.R_m = rot_axis([0, 0, 1], float(cfg["mount"]["yaw"]))
        self.t_m = np.array(cfg["mount"]["xyz"], float)
        f = cfg["fixed"]
        self.fixed = (float(f["mass"]), np.array(f["com"], float), np.array(f["inertia"], float))
        self.pads = {k: np.array(v, float) for k, v in cfg.get("payload_pads", {}).items()}

    def pad_point(self, q):
        """midpoint of the finger pads in the arm root frame"""
        fr = self.arm.frames(q)
        return np.mean([fr[link][1] + fr[link][0] @ p for link, p in self.pads.items()], axis=0)

    def properties(self, q, payload_mass=0.0, payload_xyz=None):
        """(mass, com, inertia about the com, payload position) in body FRD, com / payload from the frame centre"""
        bodies = [self.fixed]
        bodies += [(m, self.t_m + self.R_m @ c, self.R_m @ i @ self.R_m.T) for m, c, i in self.arm.bodies(q)]
        p_body = None
        if payload_mass > 0:
            p_arm = np.asarray(payload_xyz, float) if payload_xyz is not None else self.pad_point(q)
            p_body = self.t_m + self.R_m @ p_arm
            bodies.append((payload_mass, p_body, np.zeros((3, 3))))
        m, c, inertia = composite(bodies)
        return (m, FLU_TO_FRD @ c, FLU_TO_FRD @ inertia @ FLU_TO_FRD,
                FLU_TO_FRD @ p_body if p_body is not None else np.zeros(3))


class IndiArmModelNode(Node):
    def __init__(self):
        super().__init__("indi_arm_model")
        p = self.declare_parameter
        p("model_config", "")
        p("measured_topic", "/joint_states")
        p("commanded_topic", "")
        p("measured_timeout", 0.2)
        p("rate_hz", 50.0)
        p("payload_mass", 0.0)
        p("payload_xyz", [0.0])          # [x, y, z] in the arm root frame, [0.0] = finger pads
        p("moving_speed", 0.05)
        p("moving_error", 0.03)
        p("moving_hold", 0.3)
        p("output_topic", "/fmu/in/indi_arm_model")
        cfg_path = self.get_parameter("model_config").value
        if not cfg_path:
            from ament_index_python.packages import get_package_share_directory
            cfg_path = os.path.join(get_package_share_directory("aerial_manip_sim"), "config", "indi_arm_model.yaml")
        self.model = MassModel(yaml.safe_load(open(cfg_path)))
        self.get_logger().info(f"mass model {cfg_path}: arm {self.model.arm.mass:.3f} kg, "
                               f"fixed {self.model.fixed[0]:.3f} kg")
        self.q_meas, self.t_meas = None, None
        self.q_cmd, self.t_cmd = None, None
        self.q_prev, self.t_prev = None, None
        self.speed_f = 0.0
        self.t_moving = -1e9
        self.payload_topic = None
        sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(JointState, self.get_parameter("measured_topic").value, self.on_measured, sensor)
        if self.get_parameter("commanded_topic").value:
            self.create_subscription(JointState, self.get_parameter("commanded_topic").value, self.on_commanded, 10)
        self.create_subscription(Float32, "~/payload_mass", self.on_payload, 10)
        self.suspended = False
        self.create_subscription(Bool, "~/suspend", lambda m: setattr(self, "suspended", bool(m.data)), 10)
        px4 = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(IndiArmModel, self.get_parameter("output_topic").value, px4)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.tick)

    @staticmethod
    def _angles(msg):
        q = dict(zip(msg.name, msg.position))
        return {j: q[j] for j in JOINTS if j in q} if all(j in q for j in JOINTS) else None

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_measured(self, msg):
        q = self._angles(msg)
        if q is not None:
            self.q_meas, self.t_meas = q, self.now()

    def on_commanded(self, msg):
        q = self._angles(msg)
        if q is not None:
            self.q_cmd, self.t_cmd = q, self.now()

    def on_payload(self, msg):
        self.payload_topic = float(msg.data)

    def tick(self):
        t = self.now()
        timeout = float(self.get_parameter("measured_timeout").value)
        measured = self.t_meas is not None and t - self.t_meas < timeout
        commanded = self.t_cmd is not None and t - self.t_cmd < 1.0
        if measured:
            q, source, t_sample = self.q_meas, IndiArmModel.SOURCE_MEASURED, self.t_meas
        elif commanded:
            q, source, t_sample = self.q_cmd, IndiArmModel.SOURCE_COMMANDED, self.t_cmd
        else:
            return

        # arm motion: joint speed (low-pass 0.1 s) or a command not reached yet
        if self.q_prev is not None and t > self.t_prev:
            dt = t - self.t_prev
            speed = max(abs(q[j] - self.q_prev[j]) for j in JOINTS) / dt
            self.speed_f += (1 - math.exp(-dt / 0.1)) * (speed - self.speed_f)
        self.q_prev, self.t_prev = dict(q), t
        moving = self.speed_f > float(self.get_parameter("moving_speed").value)
        if measured and commanded:
            moving |= max(abs(self.q_cmd[j] - self.q_meas[j]) for j in JOINTS) > \
                float(self.get_parameter("moving_error").value)
        if moving:
            self.t_moving = t
        moving = t - self.t_moving < float(self.get_parameter("moving_hold").value)

        payload = self.payload_topic if self.payload_topic is not None else float(
            self.get_parameter("payload_mass").value)
        xyz = list(self.get_parameter("payload_xyz").value)
        m, c, inertia, p_obj = self.model.properties(q, payload, xyz if len(xyz) == 3 else None)

        msg = IndiArmModel()
        msg.timestamp = int(t * 1e6)
        msg.timestamp_sample = int(t_sample * 1e6)
        msg.inertia = [float(inertia[0, 0]), float(inertia[1, 1]), float(inertia[2, 2]),
                       float(inertia[0, 1]), float(inertia[0, 2]), float(inertia[1, 2])]
        msg.cog = [float(v) for v in c]
        msg.mass = float(m)
        msg.payload_mass = float(payload)
        msg.payload_position = [float(v) for v in p_obj]
        msg.source = source
        msg.arm_moving = bool(moving)
        if not self.suspended:
            self.pub.publish(msg)


def main():
    rclpy.init()
    node = IndiArmModelNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

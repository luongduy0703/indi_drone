"""arm_motion: the arm side of x500_arm (Phase 6 B).

Always:
  - home pose (indi_sim/config/x500_arm.yaml arm.home) on /arm/home_pose (latched), max joint error to it on
    /arm/home_error (offboard_bridge / sequencer: landing waits for it)
  - arm lock from offboard_bridge: /manip/arm_home_request true -> running motions stop and the arm goes home;
    nothing may leave home unless /manip/arm_unlocked is true (A1: on the stand and during takeoff)
  - arm CoM by forward kinematics on /arm/com (PointStamped, x500 base_link frame, FLU) + /arm/com_offset
    (lateral distance from the J1 axis, m)
  - /arm/events (String, JSON with sim time): scenario start / end, lock, home, relay state

mode "script" (1): ~/run (std_srvs/Trigger) plays the scenario named by the `scenario` parameter from
  config/arm_scenarios.yaml as one arm + one gripper trajectory (FollowJointTrajectory, same start time);
  ~/stop cancels and goes home.
mode "pipeline" (2): the original pick-and-place pipeline (assarm_perception + assarm_task, launched unchanged)
  runs next to this node. The camera is fixed in the world and the perception works in the table frame
  ("world" of the arm project). task_manager assumes its arm hangs 0.17 m under that frame's origin
  (assarm.urdf.xacro world_to_base). This node
    - publishes /task/robot_description: the drone's arm URDF with that world root (remapped for task_manager),
      only once the arm is unlocked: task_manager waits for it before moving
    - re-expresses each /object/position (table frame) in that virtual frame with the drone pose
      (pose_source: "estimate" = /fmu/out/vehicle_odometry, "groundtruth" = Gazebo pose), on
      /task/object_position (remapped for task_manager). task_manager only uses x, y; z is its object_height
      parameter, and home_xy stays fixed: both errors are left in on purpose (Phase 6 C(c) measures them)
    - stops relaying when the arm is locked, waits until task_manager is not moving, then sends the arm home
"""

import json
import math
import os
import threading

import numpy as np
import rclpy
import yaml
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PointStamped
from px4_msgs.msg import VehicleOdometry
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from aerial_manip_sim.px4_topics import px4_topic
from aerial_manip_sim.arm_model import ArmModel, rot_axis
from aerial_manip_sim.scenarios import ARM_JOINTS, GRIPPER_JOINT, ScenarioError, build, check_limits

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
R_ENU_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
R_FRD_FLU = np.diag([1.0, -1.0, -1.0])
MOVING = ("RETURNING", "MOVING_TO_REST")


def quat_matrix(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def duration(t):
    from builtin_interfaces.msg import Duration
    return Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)) % 1000000000)


class ArmMotion(Node):
    def __init__(self):
        super().__init__("arm_motion")
        p = self.declare_parameter
        p("mode", "script")                         # script | pipeline | idle
        p("scenarios_file", "")
        p("scenario", "reach_slow")
        p("x500_arm_config", os.path.expanduser("~/INDI_drone/indi_sim/config/x500_arm.yaml"))
        p("home_tolerance", 0.03)                   # rad
        p("home_time", 2.0)                         # s for the move home
        p("arm_mount", [-0.010795, 0.0, -0.5955, 1.570796])  # arm_base_link in x500 base_link: x y z yaw
        p("base_link_z", 0.24)                      # x500 base_link above the model origin (PX4 body point)
        p("spawn_enu", [0.0, 0.0, 0.0])             # world ENU of the PX4 local origin
        p("pose_source", "estimate")                # estimate | groundtruth
        p("gz_world", "indi_pick_place")
        p("gz_model", "x500_arm_0")
        p("table_pose", [0.0, 0.0, 0.0, 0.0])       # world ENU x y z yaw of the perception / task "world" frame
        p("task_base_offset", [0.0, 0.0, -0.17])    # arm base in the task world frame (assarm.urdf.xacro)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.mode = g("mode")
        self.home_tol, self.home_time = g("home_tolerance"), g("home_time")
        cfg = yaml.safe_load(open(g("x500_arm_config")))
        self.home = {j: float(cfg["arm"]["home"].get(j, 0.0)) for j in ARM_JOINTS}
        sc = yaml.safe_load(open(g("scenarios_file"))) if g("scenarios_file") else {"poses": {}, "scenarios": {}}
        self.poses = {**sc.get("poses", {}), "home": self.home}
        self.scenarios = sc.get("scenarios", {})
        m = g("arm_mount")
        self.mount_t, self.mount_R = np.array(m[:3]), rot_axis([0, 0, 1], m[3])
        self.base_link_z = g("base_link_z")
        self.spawn = np.array(g("spawn_enu"), float)
        tp = g("table_pose")
        self.T_table = (rot_axis([0, 0, 1], tp[3]), np.array(tp[:3], float))
        self.task_offset = np.array(g("task_base_offset"), float)
        self.pose_source = g("pose_source")

        self.q = {}
        self.model = None
        self.urdf = None
        self.unlocked = False
        self.home_requested = True
        self.task_state = ""
        self.drone = None                   # (R world<-model, t world) of the model origin
        self.goals = []
        self.running = None                 # scenario name
        self.homing_since = None
        self.task_desc_sent = False
        self.lock = threading.Lock()

        cb = ReentrantCallbackGroup()
        self.arm_ac = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory",
                                   callback_group=cb)
        self.grip_ac = ActionClient(self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory",
                                    callback_group=cb)
        self.pub_err = self.create_publisher(Float64, "/arm/home_error", 10)
        self.pub_com = self.create_publisher(PointStamped, "/arm/com", 10)
        self.pub_com_off = self.create_publisher(Float64, "/arm/com_offset", 10)
        self.pub_ev = self.create_publisher(String, "/arm/events", 50)
        self.pub_home = self.create_publisher(JointState, "/arm/home_pose", LATCHED)
        self.pub_task_desc = self.create_publisher(String, "/task/robot_description", LATCHED)
        self.pub_task_obj = self.create_publisher(PointStamped, "/task/object_position", 10)
        sub = self.create_subscription
        sub(JointState, "/joint_states", self.on_joints, 10)
        sub(String, "/robot_description", self.on_description, LATCHED)
        sub(Bool, "/manip/arm_unlocked", self.on_unlocked, LATCHED)
        sub(Bool, "/manip/arm_home_request", self.on_home_request, LATCHED)
        if self.mode == "pipeline":
            sub(String, "/task/state", self.on_task_state, 10)
            sub(PointStamped, "/object/position", self.on_object, 10)
            if self.pose_source == "estimate":
                sub(VehicleOdometry, px4_topic(VehicleOdometry, "/fmu/out/vehicle_odometry"), self.on_odometry, PX4_QOS)
            else:
                self._gz_pose_subscribe(g("gz_world"), g("gz_model"))
        self.create_service(Trigger, "~/run", self.srv_run, callback_group=cb)
        self.create_service(Trigger, "~/stop", self.srv_stop, callback_group=cb)
        self.pub_home.publish(JointState(name=list(self.home), position=list(self.home.values())))
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f"mode {self.mode}, {len(self.scenarios)} scenarios, pose source {self.pose_source}")

    # ------------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def event(self, kind, **info):
        self.pub_ev.publish(String(data=json.dumps({"t": round(self.now(), 3), "event": kind, **info})))
        self.get_logger().info(f"{kind} {info if info else ''}")

    def home_error(self):
        if not all(j in self.q for j in ARM_JOINTS):
            return math.inf
        return max(abs(self.q[j] - self.home[j]) for j in ARM_JOINTS)

    def send(self, client, joints, times, positions):
        traj = JointTrajectory(joint_names=joints)
        for t, q in zip(times, positions):
            if t <= 0.0:
                continue  # the controller starts from the current state
            traj.points.append(JointTrajectoryPoint(positions=[float(v) for v in q], time_from_start=duration(t)))
        goal = FollowJointTrajectory.Goal(trajectory=traj)
        fut = client.send_goal_async(goal)
        fut.add_done_callback(lambda f: self.goals.append(f.result()) if f.result().accepted else
                              self.get_logger().error(f"{joints[0]}: goal rejected"))
        return fut

    def cancel_all(self):
        for h in self.goals:
            h.cancel_goal_async()
        self.goals = []

    def go_home(self, why):
        self.cancel_all()
        self.running = None
        self.homing_since = self.now()
        self.send(self.arm_ac, ARM_JOINTS, [self.home_time], [[self.home[j] for j in ARM_JOINTS]])
        self.event("home", reason=why)

    # ------------------------------------------------------------------ inputs
    def on_joints(self, m):
        self.q.update(zip(m.name, m.position))

    def on_description(self, m):
        if self.model is None:
            self.urdf, self.model = m.data, ArmModel(m.data)
            self.get_logger().info(f"arm model: root {self.model.root}, {self.model.mass:.3f} kg")

    def on_unlocked(self, m):
        if m.data != self.unlocked:
            self.unlocked = m.data
            self.event("unlocked" if m.data else "locked")

    def on_home_request(self, m):
        self.home_requested = m.data

    def on_task_state(self, m):
        self.task_state = m.data.split(":")[0]

    def on_odometry(self, m):
        # PX4 local NED (origin = spawn), q body FRD -> NED; model frame FLU, ENU world
        p_ned = np.array(m.position, float)
        R_ned_frd = quat_matrix(*m.q)
        self.drone = (R_ENU_NED @ R_ned_frd @ R_FRD_FLU, self.spawn + R_ENU_NED @ p_ned)

    def _gz_pose_subscribe(self, world, model):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node as GzNode

        def cb(msg):
            for ps in msg.pose:
                if ps.name == model:
                    o, p = ps.orientation, ps.position
                    self.drone = (quat_matrix(o.w, o.x, o.y, o.z), np.array([p.x, p.y, p.z]))
                    return
        self._gz = GzNode()
        if not self._gz.subscribe(Pose_V, f"/world/{world}/pose/info", cb):
            raise RuntimeError(f"cannot subscribe to /world/{world}/pose/info")

    def arm_base_world(self):
        """(R, t) of arm_base_link in the world, from the drone pose"""
        R, t = self.drone
        p_model = self.mount_t + np.array([0, 0, self.base_link_z])
        return R @ self.mount_R, t + R @ p_model

    def on_object(self, m):
        if not (self.unlocked and self.task_desc_sent) or self.drone is None:
            return
        Rt, tt = self.T_table
        p_world = tt + Rt @ np.array([m.point.x, m.point.y, m.point.z])
        Rb, tb = self.arm_base_world()
        p_base = Rb.T @ (p_world - tb)
        p_task = p_base + self.task_offset  # task world frame, rotation-free like world_to_base
        out = PointStamped()
        out.header.stamp, out.header.frame_id = m.header.stamp, "world"
        out.point.x, out.point.y, out.point.z = (float(v) for v in p_task)
        self.pub_task_obj.publish(out)

    # ------------------------------------------------------------------ services
    def srv_run(self, req, resp):
        name = self.get_parameter("scenario").value
        if self.mode != "script":
            resp.success, resp.message = False, f"mode is {self.mode}"
        elif not self.unlocked:
            resp.success, resp.message = False, "arm locked (on the stand / takeoff / landing)"
        elif name not in self.scenarios:
            resp.success, resp.message = False, f"unknown scenario {name}"
        elif self.running:
            resp.success, resp.message = False, f"{self.running} still running"
        else:
            try:
                t, arm, tg, grip = build(self.scenarios[name], self.poses, self.q,
                                         grip_start=self.q.get(GRIPPER_JOINT, 0.0))
                if self.model is not None:
                    limits = {}
                    for j in self.model.joints:
                        lim = j.find("limit")
                        if lim is not None and j.get("type") == "revolute":
                            limits[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
                    check_limits(arm, limits)
            except (ScenarioError, KeyError) as e:
                resp.success, resp.message = False, f"scenario {name}: {e}"
                return resp
            self.cancel_all()
            self.running, self.run_end = name, self.now() + t[-1]
            self.send(self.arm_ac, ARM_JOINTS, t, arm)
            if len(tg) > 2 or grip[-1] != grip[0]:
                self.send(self.grip_ac, [GRIPPER_JOINT], tg, [[g] for g in grip])
            self.event("scenario_start", name=name, duration=round(t[-1], 3))
            resp.success, resp.message = True, f"{name}: {t[-1]:.1f} s"
        return resp

    def srv_stop(self, req, resp):
        self.go_home("stop service")
        resp.success, resp.message = True, "going home"
        return resp

    # ------------------------------------------------------------------ loop
    def tick(self):
        err = self.home_error()
        self.pub_err.publish(Float64(data=float(err)))
        if self.model is not None and all(j in self.q for j in ARM_JOINTS):
            c_arm = self.model.com(self.q)
            c = self.mount_t + self.mount_R @ c_arm
            msg = PointStamped()
            msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "base_link"
            msg.point.x, msg.point.y, msg.point.z = (float(v) for v in c)
            self.pub_com.publish(msg)
            self.pub_com_off.publish(Float64(data=float(np.hypot(*(c - self.mount_t)[:2]))))
        if self.running and self.now() > self.run_end + 0.5:
            self.event("scenario_end", name=self.running)
            self.running = None
            self.goals = []
        if self.mode == "pipeline" and self.unlocked and not self.task_desc_sent and self.urdf is not None:
            self.pub_task_desc.publish(String(data=self.model.with_world_root(self.urdf, self.task_offset)))
            self.task_desc_sent = True
            self.event("task_description_sent")
        # lock: stop motions and go home (pipeline: once task_manager is not in the middle of a move)
        if self.home_requested and not self.unlocked:
            busy = self.mode == "pipeline" and self.task_state in MOVING
            stale = self.homing_since is not None and self.now() - self.homing_since > self.home_time + 3.0
            if err > self.home_tol and not busy and (self.homing_since is None or stale):
                self.go_home("lock" if self.homing_since is None else "retry")
        elif self.homing_since is not None and err <= self.home_tol:
            self.homing_since = None
        if self.unlocked:
            self.homing_since = None


def main():
    rclpy.init()
    node = ArmMotion()
    from rclpy.executors import MultiThreadedExecutor
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

"""arm_servo: base-motion compensation of the pick-and-place arm with the ground truth drone pose (Phase 6 C).

SIM ONLY: the drone pose is Gazebo's (/truth/drone_pose, arm_motion, <= 100 Hz). The real drone has no such pose;
it needs a direct object / gripper measurement (Phase 7).

task_manager (aerial_manip_sim copy, parameter arm_action) sends its arm trajectories here instead of the arm
controller, planned in a frame fixed to the table: arm_motion relays the object in the table frame (relay_frame
"table"), which is the task frame of a drone exactly at its work position (arm base at task_base_offset under the
table frame origin, no rotation). At `rate` Hz this node
  1. samples the planned trajectory (linear between the points, as the joint trajectory controller with positions
     only),
  2. takes the tool point of that plan (assarm_task kinematics, the task_manager model) in the table frame,
  3. expresses it in the frame of the arm base where it really is (true drone pose, arm mount),
  4. solves the IK there (position only, J4 from the plan: a 4-DOF arm cannot correct the tool roll / pitch),
  5. streams the result to the arm controller (/arm_controller/joint_trajectory, one point, 2 periods ahead).
The correction is full while the planned tool point is at most z_full above the table (approach, grasp, lift, place)
and fades out linearly up to z_none: the transits (elbow folded, rest) pass high above the table, close to the J1 axis
and to the J3 limit, where a few cm of base offset need large joint moves or have no IK solution (first test flight:
fallbacks to the plan at the grasp put the fingers 3 cm into the table).
The base offset from the nominal pose must stay within max_offset / max_angle (else, e.g. at the unlock over the stand
or while flying to the table, the plan is passed through uncompensated). If the IK fails or moves a joint more than
max_jump from the plan, half the correction is tried, then none (counted in /servo/state).
After the last point the final pose stays compensated while task_manager is RETURNING / MOVING_TO_REST (the gripper
closes / opens with the arm goal finished). Nothing is streamed while the arm is locked / homing (arm_motion moves it).

/servo/state (String JSON, every sample): t, truth age, compute time, compensated or why not, base offset
/servo/command (JointState): the joints sent (latency analysis against /joint_states)
"""

import json
import math
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from aerial_manip_sim.arm_model import rot_axis
from aerial_manip_sim.arm_motion import ARM_MOUNT, BASE_LINK_Z, TASK_BASE_OFFSET, duration, quat_matrix
from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, ArmModel

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
ACTIVE_TASK = ("RETURNING", "MOVING_TO_REST")


def rotation_angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def compensate_joints(model, q_plan, Ra, ta, off, weight=1.0):
    """joints putting the tool point of q_plan (planned with the arm base at off, no rotation, in the table frame)
    where it was planned, with the arm base really at (Ra, ta) in the table frame; weight < 1 corrects only that
    share of the offset; None if out of reach"""
    p = model.tool_point(list(q_plan))
    q = model.inverse(p + weight * (Ra.T @ (p - ta) + off - p))
    return None if q is None else np.array([q[0], q[1], q[2], q_plan[3]])


def weight_for_height(z, z_full, z_none):
    """full compensation with the planned tool point at or below z_full above the table, none above z_none"""
    return float(np.clip((z_none - z) / (z_none - z_full), 0.0, 1.0))


class Plan:
    """a FollowJointTrajectory goal from t0 (sim s), linear between start and the points"""

    def __init__(self, t0, start, traj):
        idx = [list(traj.joint_names).index(j) for j in ARM_JOINTS]
        self.t0 = t0
        self.times = [0.0] + [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in traj.points]
        self.q = [np.asarray(start, float)] + [np.array([p.positions[i] for i in idx]) for p in traj.points]
        self.end = t0 + self.times[-1]

    def sample(self, t):
        s = t - self.t0
        if s >= self.times[-1]:
            return self.q[-1]
        k = max(0, int(np.searchsorted(self.times, s, side="right")) - 1)
        a = (s - self.times[k]) / max(self.times[k + 1] - self.times[k], 1e-9)
        return self.q[k] + a * (self.q[k + 1] - self.q[k])


class ArmServo(Node):
    def __init__(self):
        super().__init__("arm_servo")
        p = self.declare_parameter
        p("rate", 50.0)                         # Hz (>= 50, Phase 6 C decision)
        p("table_pose", [0.0, 0.0, 0.0, 0.0])   # world ENU x y z yaw of the table frame
        p("task_base_offset", TASK_BASE_OFFSET)
        p("arm_mount", ARM_MOUNT)
        p("base_link_z", BASE_LINK_Z)
        p("max_offset", 0.15)                   # m, arm base from its nominal pose
        p("max_angle", 15.0)                    # deg
        p("max_jump", 1.0)                      # rad, compensated joints from the plan
        p("z_full", 0.09)                       # m above the table: full correction (approach 0.075 m)
        p("z_none", 0.15)                       # m: no correction
        p("truth_timeout", 0.1)                 # s
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.dt = 1.0 / g("rate")
        tp = g("table_pose")
        self.Rt, self.tt = rot_axis([0, 0, 1], tp[3]), np.array(tp[:3], float)
        self.off = np.array(g("task_base_offset"), float)
        m = g("arm_mount")
        self.mount_R, self.mount_t = rot_axis([0, 0, 1], m[3]), np.array(m[:3], float) + [0, 0, g("base_link_z")]
        self.max_offset, self.max_angle, self.max_jump = g("max_offset"), g("max_angle"), g("max_jump")
        self.truth_timeout = g("truth_timeout")
        self.z_full, self.z_none = g("z_full"), g("z_none")
        self.model = None
        self.drone = None                       # (R, t, stamp) model origin, world
        self.q_meas = {}
        self.task_state = ""
        self.unlocked, self.home_req = False, True
        self.plan, self.plan_id = None, 0
        self.streaming = False
        self.lock = threading.Lock()
        self.counts = {"sent": 0, "compensated": 0}

        sub = self.create_subscription
        inputs = MutuallyExclusiveCallbackGroup()
        sub(String, "/task/robot_description", self.on_description, LATCHED, callback_group=inputs)
        sub(PoseStamped, "/truth/drone_pose", self.on_truth, 10, callback_group=inputs)
        sub(JointState, "/joint_states", lambda msg: self.q_meas.update(zip(msg.name, msg.position)), 10,
            callback_group=inputs)
        sub(String, "/task/state", lambda msg: setattr(self, "task_state", msg.data.split(":")[0]), 10,
            callback_group=inputs)
        sub(Bool, "/manip/arm_unlocked", lambda msg: setattr(self, "unlocked", msg.data), LATCHED, callback_group=inputs)
        sub(Bool, "/manip/arm_home_request", lambda msg: setattr(self, "home_req", msg.data), LATCHED,
            callback_group=inputs)
        self.pub_traj = self.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self.pub_state = self.create_publisher(String, "/servo/state", 50)
        self.pub_cmd = self.create_publisher(JointState, "/servo/command", 50)
        self.server = ActionServer(self, FollowJointTrajectory, "~/follow_joint_trajectory", self.execute,
                                   goal_callback=lambda _: GoalResponse.ACCEPT,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=ReentrantCallbackGroup())
        self.create_timer(self.dt, self.tick, callback_group=MutuallyExclusiveCallbackGroup())
        self.get_logger().warn(f"base-motion compensation with the GROUND TRUTH drone pose at {1 / self.dt:.0f} Hz "
                               "(SIM ONLY)")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_description(self, m):
        if self.model is None:
            self.model = ArmModel(m.data)
            self.get_logger().info("arm model from /task/robot_description")

    def on_truth(self, m):
        o, q = m.pose.position, m.pose.orientation
        self.drone = (quat_matrix(q.w, q.x, q.y, q.z), np.array([o.x, o.y, o.z]),
                      m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)

    # ------------------------------------------------------------------ action
    def execute(self, goal_handle):
        traj = goal_handle.request.trajectory
        with self.lock:
            if self.streaming and self.plan is not None:
                start = self.plan.sample(self.now())
            else:
                start = [self.q_meas.get(j, 0.0) for j in ARM_JOINTS]
            self.plan = Plan(self.now(), start, traj)
            self.plan_id += 1
            my_id, end = self.plan_id, self.plan.end
        result = FollowJointTrajectory.Result()
        while self.now() < end + 2 * self.dt:
            if goal_handle.is_cancel_requested:
                with self.lock:  # hold where the arm is (task_manager retracts with the next goal)
                    if self.plan_id == my_id:
                        self.plan = Plan(self.now(), self.plan.sample(self.now()), JointTrajectory(joint_names=ARM_JOINTS))
                goal_handle.canceled()
                return result
            if self.plan_id != my_id:
                goal_handle.abort()
                return result
            time.sleep(self.dt / 2)
        goal_handle.succeed()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return result

    # ------------------------------------------------------------------ loop
    def compensate(self, q_plan):
        """-> (joints to send, info dict)"""
        info = {}
        if self.model is None or self.drone is None:
            return q_plan, {"why": "no model / truth"}
        R, t, stamp = self.drone
        info["truth_age"] = round(self.now() - stamp, 4)
        if info["truth_age"] > self.truth_timeout:
            return q_plan, {**info, "why": "truth stale"}
        Rb, tb = R @ self.mount_R, t + R @ self.mount_t
        Ra, ta = self.Rt.T @ Rb, self.Rt.T @ (tb - self.tt)  # arm base in the table frame
        dev, ang = ta - self.off, rotation_angle(Ra)
        info["base_offset"] = [round(float(v), 4) for v in dev]
        info["base_angle"] = round(ang, 2)
        if np.linalg.norm(dev) > self.max_offset or ang > self.max_angle:
            return q_plan, {**info, "why": "far from the work pose"}
        w = weight_for_height(self.model.tool_point(list(q_plan))[2], self.z_full, self.z_none)
        info["weight"] = w
        if w == 0.0:
            return q_plan, {**info, "why": "transit"}
        for k, wk in enumerate((w, w / 2)):
            q = compensate_joints(self.model, q_plan, Ra, ta, self.off, wk)
            if q is not None and np.max(np.abs(q - q_plan)) <= self.max_jump:
                info["dq"] = [round(float(v), 4) for v in q - q_plan]
                if k:
                    info["weight"], info["reduced"] = wk, True
                return q, info
        return q_plan, {**info, "why": "IK failed" if q is None else "jump"}

    def tick(self):
        t = self.now()
        with self.lock:
            plan = self.plan
            active = plan is not None and self.unlocked and not self.home_req and \
                (t < plan.end + 2 * self.dt or self.task_state in ACTIVE_TASK)
            self.streaming = active
            if not active:
                return
            q_plan = plan.sample(t)
        c0 = time.perf_counter()
        q, info = self.compensate(q_plan)
        info["compute_ms"] = round((time.perf_counter() - c0) * 1e3, 3)
        msg = JointTrajectory(joint_names=ARM_JOINTS)
        msg.points.append(JointTrajectoryPoint(positions=[float(v) for v in q], time_from_start=duration(2 * self.dt)))
        self.pub_traj.publish(msg)
        cmd = JointState(name=ARM_JOINTS, position=[float(v) for v in q])
        cmd.header.stamp = self.get_clock().now().to_msg()
        self.pub_cmd.publish(cmd)
        self.counts["sent"] += 1
        self.counts["compensated"] += "why" not in info
        self.pub_state.publish(String(data=json.dumps({"t": round(t, 3), "comp": "why" not in info, **info})))


def main():
    rclpy.init()
    node = ArmServo()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f"samples {node.counts}")
        node.destroy_node()
        rclpy.try_shutdown()

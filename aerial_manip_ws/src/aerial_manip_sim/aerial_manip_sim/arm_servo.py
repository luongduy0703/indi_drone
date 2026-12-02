"""arm_servo: base-motion compensation of the pick-and-place arm with the drone pose (Phase 6 C, P7-1).

pose_source groundtruth (SIM ONLY): Gazebo's pose (/truth/drone_pose, arm_motion, <= 100 Hz).
pose_source estimate (P7-1 decision 2a, 2026-10-28): PX4's estimate (/fmu/out/vehicle_odometry, local NED / body
FRD) in the world frame through origin_enu (the world ENU of the PX4 local origin: the spawn point, which is the EV
origin of fake_mocap and the boot position of the GNSS airframe), what the real drone has with motion capture.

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

P7-0 decisions 2 / 4 (2026-10-27): the jumps of the command (up to 1 rad in one sample when the IK switched between
failed / half / full correction) drove J1 at servo speed and saturated the drone's yaw; the compensation brought the
arm 2.4 mm from the landing gear. Now:
  - the correction weight moves towards its target (height weight, 0 without a usable pose) by at most
    dt / blend_time per sample (fades in and out over blend_time); if the IK fails (or moves a joint more than
    max_jump from the plan) the last command is held and the weight decreases each sample until the IK succeeds:
    never a jump back to the plan; without a fresh pose the last correction fades out
  - hysteresis (P7-0b decision): after an IK failure the weight may rise again only blend_time later (it holds or
    falls until then); without it the weight chattered at the reach boundary (fail, hold, lower, succeed, raise,
    fail: 12-24 switches in 0.3 s, J3 targets jumping 0.13 rad)
  - the command passes the joint speed / acceleration limiter of the reaction torque budget (joint_limits, the
    planner's limits, aerial_manip_sim.joint_limits.RateLimiter)
  - then the drone clearance check of the planner (drone_obstacles, its min_clearance, 10 mm): a command closer to the
    drone is moved back along the step from the last command to the closest valid point, and the limiter stops there
    (a speed step within the speed limit, the limit's own definition)

pose_source vision (P7-3 round 3, 2026-10-29): onboard_vision's /vision/drone_pose (the camera pose from the table
markers, LD06 height), anchored to the table, no Gazebo / EKF pose; while it is stale the PX4 estimate (EV) is used
(counted: "pose" in /servo/state). With it, near the grasp (the planned tool point within grasp_radius of the planned
object xy, task_manager's "object at (x, y)") the target moves to the ball recorded before the gripper hid it
(/vision/ball_record - planned object, xy, and its z - object_height; round 6 (c): that z is the LD06 table height +
the ball radius), and everywhere near the table the gripper
marker residual (/vision/grasp_residual: measured - predicted gripper marker, xy, low-passed) is subtracted: the
gripper-to-ball error then depends on the image (gripper and table markers together), not on the drone drift.

P7-3 round 4 step 2 (2026-10-29), complementary pose for the compensation (pose_source vision): the latest vision pose
(stamp = the image capture) plus the PX4 odometry change since that capture; the vision only pulls the absolute
offset (vision - odometry at the capture) slowly, first order with fusion_tau. The odometry (100 Hz, its own drift and
bias) carries the motion between and after the images, so the pose is as fresh as the odometry (odom_delay: the
odometry at its arrival is the state that much earlier, measured 50 ms against the truth in SITL; the PX4 sample stamps
are Unix time, not the sim clock). No low-pass on the vision pose itself. Before the first vision pose: the raw
odometry ("ev" in /servo/state), then "fused" (vision within vision_timeout) or "odom_hold" (the last offset held).

P7-3 round 4 step 3: during the finger closing (the measured gripper joint past close_start while RETURNING, until
task_manager's next arm goal: the lift) the z of the arm base in the table frame is held at its value of the close
start and only x / y are servoed (the compensation of z noise moved J2 / J3 by up to 0.5 rad there in round 3);
outside it z follows the fused pose, anchored slowly (fusion_tau) by the LD06 table height in the vision pose.

P7-3 round 6 (a), one_sided (pose_source vision): near the grasp (record shift on, RETURNING, until the lift) J2 and J3
reach every command from the same side (OneSidedApproach: overshoot against d then back along d), so the dead band of
the servos leaves a repeatable offset instead of +-half a band; one_sided_offset_deg removes it. d is chosen at the
start so that the overshoot raises the tool point; while the fingers close only the offset is applied (no overshoot).

INDI oscillation fault (2026-12-02): PX4 sets indi_status.osc_fault when its oscillation detector switched the rate
control from INDI to PID (MC_INDI_OSC_*). The arm then takes over from the plan: held where it is for osc_hold s
(moving the CoM while the controller changes adds a disturbance; in SITL a 2 s arm move during the oscillation tipped
the drone to 47-61 deg), then moved home linearly in osc_home_time s through the joint limiter, and held there until
the fault clears (PX4 clears it at disarm). The plan of task_manager is ignored meanwhile.

/servo/state (String JSON, every sample): t, truth age, compute time, compensated or why not, base offset, weight,
held (IK failed), limited (rad, largest limiter cut), clearance_mm and obstacle (projected)
/servo/command (JointState): the joints sent (latency analysis against /joint_states)
"""

import json
import math
import threading
import time
from collections import deque

import numpy as np
import rclpy
import yaml
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PointStamped, PoseStamped, Vector3Stamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from px4_msgs.msg import IndiStatus, VehicleOdometry
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from aerial_manip_sim.arm_model import rot_axis
from aerial_manip_sim.arm_motion import ARM_MOUNT, BASE_LINK_Z, TASK_BASE_OFFSET, duration, quat_matrix
from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, GRIPPER_JOINT, ArmModel
from aerial_manip_sim.fake_mocap import ned_to_enu_pose
from aerial_manip_sim.joint_limits import JointLimits, RateLimiter
from aerial_manip_sim.obstacles import DroneObstacles
from aerial_manip_sim.px4_topics import px4_topic

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
# m, no point of the arm is farther from any joint axis (J1 to the finger tips ~0.45 m): a joint move dq moves every
# point by at most REACH * sum |dq|, so the clearance cannot drop by more (skips the full check far from the drone)
REACH = 0.5
ACTIVE_TASK = ("RETURNING", "MOVING_TO_REST")


def rotation_angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def rot_log(R):
    """rotation vector of R"""
    a = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rot_exp(v):
    a = float(np.linalg.norm(v))
    return np.eye(3) if a < 1e-12 else rot_axis(v / a, a)


class PoseFusion:
    """pose = odometry now + offset; offset (translation, world rotation) = vision - odometry at the image capture,
    followed with time constant tau over the image stamps (module doc, step 2)"""

    def __init__(self, tau, horizon=2.0):
        self.tau, self.horizon = tau, horizon
        self.odo = deque()                      # (t, R, p) odometry at its sample time
        self.pending = deque()                  # vision poses newer than the latest odometry (it lags odom_delay)
        self.dp, self.dR, self.t_meas = None, None, None
        self.meas = None                        # last raw offset (dp, rotation angle deg) for the state

    def add_odometry(self, t, R, p):
        self.odo.append((t, R, p))
        while self.odo and t - self.odo[0][0] > self.horizon:
            self.odo.popleft()
        while self.pending and self.pending[0][0] <= t:
            self.add_vision(*self.pending.popleft())

    def odometry_at(self, t):
        """(R, p) interpolated at t (nearest R), None outside the buffer"""
        if len(self.odo) < 2 or not self.odo[0][0] <= t <= self.odo[-1][0]:
            return None
        k = next(i for i in range(1, len(self.odo)) if self.odo[i][0] >= t)
        (t0, R0, p0), (t1, R1, p1) = self.odo[k - 1], self.odo[k]
        a = (t - t0) / max(t1 - t0, 1e-9)
        return (R0 if a < 0.5 else R1), p0 + a * (p1 - p0)

    def add_vision(self, t, R, p):
        """take a vision pose (stamp t = image capture): True if used now, False if dropped or queued until the
        odometry reaches t"""
        if self.t_meas is not None and t <= self.t_meas:
            return False
        if self.odo and t > self.odo[-1][0]:
            self.pending.append((t, R, p))
            while self.pending and t - self.pending[0][0] > self.horizon:
                self.pending.popleft()
            return False
        o = self.odometry_at(t)
        if o is None:
            return False
        dp, dR = p - o[1], R @ o[0].T
        self.meas = (dp, math.degrees(np.linalg.norm(rot_log(dR))))
        if self.dp is None:
            self.dp, self.dR = dp, dR
        else:
            a = 1.0 - math.exp(-(t - self.t_meas) / self.tau)
            self.dp = self.dp + a * (dp - self.dp)
            self.dR = rot_exp(a * rot_log(dR @ self.dR.T)) @ self.dR
        self.t_meas = t
        return True

    def pose(self):
        """(R, p, t) now: the latest odometry with the offset, None before the first vision pose"""
        if self.dp is None or not self.odo:
            return None
        t, R, p = self.odo[-1]
        return self.dR @ R, p + self.dp, t


def compensate_joints(model, q_plan, Ra, ta, off, weight=1.0, shift=None):
    """joints putting the tool point of q_plan (planned with the arm base at off, no rotation, in the table frame)
    where it was planned (+ shift, table frame), with the arm base really at (Ra, ta) in the table frame; weight < 1
    corrects only that share of the offset; None if out of reach"""
    p = model.tool_point(list(q_plan))
    ps = p if shift is None else p + shift
    q = model.inverse(p + weight * (Ra.T @ (ps - ta) + off - p))
    return None if q is None else np.array([q[0], q[1], q[2], q_plan[3]])


def weight_for_height(z, z_full, z_none):
    """full compensation with the planned tool point at or below z_full above the table, none above z_none"""
    return float(np.clip((z_none - z) / (z_none - z_full), 0.0, 1.0))


def blend_weight(w, target, failing, since_fail, step, hold):
    """next correction weight: towards target by at most step; towards 0 while the IK fails; no rise within hold s
    of the last failure (hysteresis)"""
    goal = 0.0 if failing else min(target, w) if since_fail < hold else target
    return min(goal, w + step) if w < goal else max(goal, w - step)


class OneSidedApproach:
    """P7-3 round 6 (a): the servos (no feedback) stop as soon as the command is within half their dead band, so the
    shaft ends half a band short of the command on the side it came from: +-half a band, random with the direction of
    the last move. Near the grasp the shaped joints always reach their command moving the same way (d, +-1 per joint):
    when the command has to go back (against d, by more than eps from the farthest command along d), or when the
    shaping starts, the command first goes overshoot past the target against d, stays there until the limited
    command reached it plus settle s (stream lead, PWM delay, servo travel), then comes back along d. The shaft then
    stops a repeatable distance short of the command, removed by the fixed offset (along d, measured). hold(): the
    offset only, no overshoot (the fingers closing)."""

    def __init__(self, joints, overshoot, offset, eps, settle=0.1):
        self.j = list(joints)
        self.overshoot, self.eps, self.settle = overshoot, eps, settle
        self.offset = np.asarray(offset, float)
        self.d = None
        self.mode, self.ref, self.t_reached = [], [], []

    def start(self, d):
        self.d = np.asarray(d, float)
        self.mode, self.ref, self.t_reached = ["back"] * len(self.j), [None] * len(self.j), [None] * len(self.j)

    def stop(self):
        self.d = None

    def step(self, t, q_des, q_sent, hold=False):
        """shaped joints for the desired q_des (all joints); q_sent: the last command after the limiter"""
        q = np.array(q_des, float)
        for k, j in enumerate(self.j):
            d = self.d[k]
            goal = q_des[j] + d * self.offset[k]
            back = goal - d * self.overshoot
            if hold:
                q[j] = goal
                continue
            if self.mode[k] == "track" and self.ref[k] is not None and (goal - self.ref[k]) * d < -self.eps:
                self.mode[k], self.t_reached[k] = "back", None
            if self.mode[k] == "back":
                if self.t_reached[k] is None and abs(q_sent[j] - back) < 1e-3:
                    self.t_reached[k] = t
                if self.t_reached[k] is None or t - self.t_reached[k] < self.settle:
                    q[j] = back
                    continue
                self.mode[k], self.ref[k] = "track", goal
            if (goal - self.ref[k]) * d > 0:  # the farthest command along d
                self.ref[k] = goal
            q[j] = goal
        return q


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
        p("truth_timeout", 0.1)                 # s, pose age (either source)
        p("pose_source", "groundtruth")         # groundtruth (SIM ONLY) | estimate (PX4 vehicle_odometry)
        p("origin_enu", [0.0, 0.0, 0.0])        # pose_source estimate: world ENU of the PX4 local origin
        p("blend_time", 0.25)                   # s, correction weight 0 <-> 1 (P7-0 decision 2026-10-27)
        p("vision_timeout", 0.2)                # s, pose_source vision: pose age before the EV fallback
        p("grasp_radius", 0.04)                 # m, planned tool point to planned object: ball record shift
        p("max_shift", 0.02)                    # m, per correction (record shift, residual)
        p("osc_hold", 2.0)                      # s, INDI oscillation fault: arm held still
        p("osc_home_time", 4.0)                 # s, then moved home in this time
        p("osc_home", [0.0, 0.523599, -1.570796, 0.0])  # rad, home (rest on the drone)
        p("residual_alpha", 0.3)                # low-pass of the gripper marker residual
        p("object_height", 0.025)               # m, task_manager's
        p("fusion_tau", 0.5)                    # s, pose_source vision: the vision pulls the odometry offset (step 2)
        p("odom_delay", 0.05)                   # s, odometry arrival -> its state (measured in SITL, module doc)
        p("close_start", 0.05)                  # rad, gripper joint: the fingers started closing (step 3)
        p("joint_limits", "")                   # config/joint_limits.yaml ("" = no limiter)
        p("drone_obstacles", "")                # config/f450_obstacles.yaml ("" = no clearance check)
        # round 6 (a), pose_source vision: one-sided approach of J2 / J3 near the grasp (OneSidedApproach)
        p("one_sided", False)
        p("one_sided_overshoot_deg", 2.0)       # past the target against d (> the 1 deg dead band)
        p("one_sided_offset_deg", [0.0, 0.0])   # J2, J3 along d: where the shaft stops short of the command
        p("one_sided_eps_deg", 0.2)             # a command going back less than this is passed as is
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
        self.blend_time = g("blend_time")
        self.blend_step = self.dt / self.blend_time
        self.limits_cfg = yaml.safe_load(open(g("joint_limits"))) if g("joint_limits") else None
        self.obstacles_cfg = yaml.safe_load(open(g("drone_obstacles"))) if g("drone_obstacles") else None
        self.limiter, self.obstacles = None, None
        self.w, self.failing = 0.0, False       # correction weight (blended), IK failing
        self.t_fail = -math.inf                 # last IK failure (hysteresis)
        self.dq, self.w_dq = np.zeros(4), 0.0   # last correction and its weight
        self.q_out = None                       # last command sent
        self.checked = None                     # (joints + gripper, clearance) of the last full clearance check
        self.model = None
        self.drone = None                       # (R, t, stamp) model origin, world
        self.q_meas = {}
        self.task_state = ""
        self.unlocked, self.home_req = False, True
        self.plan, self.plan_id = None, 0
        self.streaming = False
        self.lock = threading.Lock()
        self.counts = {"sent": 0, "compensated": 0, "fused": 0, "odom_hold": 0, "ev": 0}
        self.vision = g("pose_source") == "vision"
        self.ev = None                          # pose_source vision: the EV fallback pose
        self.vision_timeout, self.grasp_r, self.max_shift = g("vision_timeout"), g("grasp_radius"), g("max_shift")
        self.res_alpha, self.obj_h = g("residual_alpha"), g("object_height")
        self.plan_obj = None                    # task_manager's object xy of the running return
        self.ball_rec = None                    # (xy, z) /vision/ball_record
        self.residual = None                    # low-passed gripper marker residual (xy, table)
        self.fusion = PoseFusion(g("fusion_tau")) if self.vision else None
        self.odom_delay = g("odom_delay")
        self.close_start = g("close_start")
        self.close_plan, self.close_done = None, False  # step 3: plan id while the fingers close, closing over
        self.z_hold = None                      # arm base z (table) held during the closing
        self.one_sided = OneSidedApproach(
            [1, 2], math.radians(g("one_sided_overshoot_deg")), np.radians(g("one_sided_offset_deg")),
            math.radians(g("one_sided_eps_deg"))) if self.vision and g("one_sided") else None

        sub = self.create_subscription
        inputs = MutuallyExclusiveCallbackGroup()
        sub(String, "/task/robot_description", self.on_description, LATCHED, callback_group=inputs)
        if g("pose_source") in ("estimate", "vision"):
            self.origin = np.array(g("origin_enu"), float)
            sub(VehicleOdometry, px4_topic(VehicleOdometry, "/fmu/out/vehicle_odometry"), self.on_odometry, PX4_QOS,
                callback_group=inputs)
        if g("pose_source") == "vision":
            sub(PoseStamped, "/vision/drone_pose", self.on_vision, 10, callback_group=inputs)
            sub(PointStamped, "/vision/ball_record", self.on_ball_record, 10, callback_group=inputs)
            sub(Vector3Stamped, "/vision/grasp_residual", self.on_residual, 10, callback_group=inputs)
        elif g("pose_source") != "estimate":
            sub(PoseStamped, "/truth/drone_pose", self.on_truth, 10, callback_group=inputs)
        sub(JointState, "/joint_states", lambda msg: self.q_meas.update(zip(msg.name, msg.position)), 10,
            callback_group=inputs)
        sub(String, "/task/state", self.on_task_state, 10, callback_group=inputs)
        self.osc_t0, self.osc_q0 = None, None
        sub(IndiStatus, px4_topic(IndiStatus, "/fmu/out/indi_status"), self.on_indi_status, PX4_QOS,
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
        what = {"groundtruth": "the GROUND TRUTH drone pose (SIM ONLY)", "estimate": "the PX4 estimate",
                "vision": "the onboard vision pose (table markers + LD06), PX4 estimate fallback"}[g("pose_source")]
        self.get_logger().warn(f"base-motion compensation with {what} at {1 / self.dt:.0f} Hz")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_description(self, m):
        if self.model is None:
            self.model = ArmModel(m.data)
            self.get_logger().info("arm model from /task/robot_description")
            if self.limits_cfg is not None:
                self.limiter = RateLimiter(JointLimits(m.data, self.limits_cfg))
                self.get_logger().info("joint limiter on the output (reaction budget, joint_limits)")
            if self.obstacles_cfg is not None:
                self.obstacles = DroneObstacles(m.data, self.obstacles_cfg, list(self.off))
                self.get_logger().info(f"drone clearance check {self.obstacles.min_clearance * 1000:.0f} mm")

    def on_truth(self, m):
        o, q = m.pose.position, m.pose.orientation
        self.drone = (quat_matrix(q.w, q.x, q.y, q.z), np.array([o.x, o.y, o.z]),
                      m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)

    def on_vision(self, m):
        o, q = m.pose.position, m.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        with self.lock:
            self.fusion.add_vision(t, quat_matrix(q.w, q.x, q.y, q.z), np.array([o.x, o.y, o.z]))

    def on_odometry(self, m):
        if m.pose_frame != VehicleOdometry.POSE_FRAME_NED or not all(math.isfinite(v) for v in (*m.position, *m.q)):
            return
        t, R = ned_to_enu_pose(m.position, quat_matrix(*m.q), self.origin)
        # the /fmu/out stamps are in the uXRCE agent's time (Unix), not this node's (sim) clock: the age is taken
        # from the arrival (the transport delay, ~80 ms sim in SITL, is not seen; P7-1 2a)
        if self.vision:
            self.ev = (R, t, self.now() - self.odom_delay)
            with self.lock:
                self.fusion.add_odometry(self.now() - self.odom_delay, R, t)
        else:
            self.drone = (R, t, self.now())

    def on_task_state(self, msg):
        self.task_state = msg.data.split(":")[0]
        if self.task_state != "RETURNING":
            self.plan_obj, self.ball_rec, self.residual = None, None, None
            self.close_plan, self.close_done, self.z_hold = None, False, None
        elif "object at (" in msg.data:  # "RETURNING: object at (+0.001, -0.190), attempt 1"
            try:
                xy = msg.data.split("object at (")[1].split(")")[0].split(",")
                self.plan_obj = np.array([float(xy[0]), float(xy[1])])
            except (IndexError, ValueError):
                pass

    def on_ball_record(self, m):
        if self.task_state == "RETURNING":
            self.ball_rec = (np.array([m.point.x, m.point.y]), m.point.z)

    def on_residual(self, m):
        if self.task_state != "RETURNING":
            return
        r = np.array([m.vector.x, m.vector.y])
        self.residual = r if self.residual is None else self.residual + self.res_alpha * (r - self.residual)

    def closing(self):
        """step 3: the fingers are closing (from the gripper joint past close_start while RETURNING to the next
        arm goal)"""
        if self.close_done or self.task_state != "RETURNING":
            return False
        if self.close_plan is None:
            if self.q_meas.get(GRIPPER_JOINT, 0.0) <= self.close_start:
                return False
            self.close_plan = self.plan_id
        if self.plan_id != self.close_plan:
            self.close_done, self.z_hold = True, None
            return False
        return True

    def vision_shift(self, p_plan, info):
        """table-frame shift of the planned tool point (module doc, pose_source vision)"""
        shift = np.zeros(3)
        if self.residual is not None:
            shift[:2] -= np.clip(self.residual, -self.max_shift, self.max_shift)
            info["residual"] = [round(float(v), 4) for v in self.residual]
        if self.plan_obj is not None and self.ball_rec is not None and \
                np.linalg.norm(p_plan[:2] - self.plan_obj) < self.grasp_r:
            shift[:2] += np.clip(self.ball_rec[0] - self.plan_obj, -self.max_shift, self.max_shift)
            shift[2] += float(np.clip(self.ball_rec[1] - self.obj_h, -self.max_shift / 2, self.max_shift / 2))
            info["record_shift"] = True
        info["shift"] = [round(float(v), 4) for v in shift]
        return shift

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
        """-> (joints to send or None = hold the last command, info dict)"""
        info, target, pose = {}, 0.0, None
        drone = self.drone
        if self.vision:  # odometry + the vision offset (step 2), the raw odometry before the first vision pose
            with self.lock:
                fused = self.fusion.pose()
                meas = self.fusion.meas
            if fused is None:
                drone = self.ev
                info["pose"] = "ev"
            else:
                drone = fused
                age = self.now() - self.fusion.t_meas  # the last vision pose taken (its capture)
                info["pose"] = "fused" if age <= self.vision_timeout else "odom_hold"
                info["vision_age"] = round(age, 4)
                info["offset_raw"] = [round(float(v), 4) for v in meas[0]]
        if self.model is None or drone is None:
            info["why"] = "no model / truth"
        else:
            R, t, stamp = drone
            info["truth_age"] = round(self.now() - stamp, 4)
            Rb, tb = R @ self.mount_R, t + R @ self.mount_t
            Ra, ta = self.Rt.T @ Rb, self.Rt.T @ (tb - self.tt)  # arm base in the table frame
            if self.closing():
                if self.z_hold is None:
                    self.z_hold = float(ta[2])
                ta = np.array([ta[0], ta[1], self.z_hold])
                info["z_hold"] = round(self.z_hold, 4)
            dev, ang = ta - self.off, rotation_angle(Ra)
            info["base_offset"] = [round(float(v), 4) for v in dev]
            info["base_angle"] = round(ang, 2)
            if info["truth_age"] > self.truth_timeout:
                info["why"] = "truth stale"
            elif np.linalg.norm(dev) > self.max_offset or ang > self.max_angle:
                info["why"] = "far from the work pose"
            else:
                target = weight_for_height(self.model.tool_point(list(q_plan))[2], self.z_full, self.z_none)
                pose = (Ra, ta)
                if target == 0.0:
                    info["why"] = "transit"
        self.w = blend_weight(self.w, target, self.failing, self.now() - self.t_fail, self.blend_step,
                              self.blend_time)
        info["weight"] = round(self.w, 3)
        if self.w <= 0.0:
            self.dq, self.w_dq, self.failing = np.zeros(4), 0.0, False
            return q_plan, {**info, "why": info.get("why", "faded out")}
        if pose is None:  # no usable pose: fade the last correction out
            return q_plan + self.dq * (self.w / self.w_dq if self.w_dq > 0 else 0.0), \
                {**info, "why": info.get("why", "") + ", fading"}
        shift = self.vision_shift(self.model.tool_point(list(q_plan)), info) if self.vision else None
        q = compensate_joints(self.model, q_plan, *pose, self.off, self.w, shift)
        if q is None or np.max(np.abs(q - q_plan)) > self.max_jump:
            self.failing, self.t_fail = True, self.now()
            return None, {**info, "why": "IK failed" if q is None else "jump", "held": True}
        self.failing = False
        self.dq, self.w_dq = q - q_plan, self.w
        info["dq"] = [round(float(v), 4) for v in self.dq]
        return q, info

    def shape_one_sided(self, t, q, info):
        """round 6 (a): near the grasp (record shift on) until the lift; d chosen at the start so that the overshoot
        (against d) raises the tool point: d = -sign(dz / dq) there"""
        os_ = self.one_sided
        if q is None:  # IK hold: the last (shaped) command stays
            return q
        if not (info.get("record_shift") and self.task_state == "RETURNING" and not self.close_done):
            os_.stop()
            return q
        if os_.d is None:
            p0 = self.model.tool_point(list(q))
            d = []
            for j in os_.j:
                dq = np.zeros(4)
                dq[j] = 1e-4
                d.append(-1.0 if self.model.tool_point(list(q + dq))[2] > p0[2] else 1.0)
            os_.start(d)
        closing = self.closing()
        q = os_.step(t, q, self.q_out, hold=closing)
        info["one_sided"] = ["hold" if closing else m for m in os_.mode]
        info["one_sided_d"] = [int(v) for v in os_.d]
        return q

    def clear_of_drone(self, q_prev, q, info):
        """q, or the point closest to it on the step from q_prev that keeps the drone clearance"""
        if self.obstacles is None:
            return q, False
        grip = self.q_meas.get(GRIPPER_JOINT, 0.0)
        dist = lambda x: self.obstacles({**dict(zip(ARM_JOINTS, x)), GRIPPER_JOINT: grip})[0]  # noqa: E731
        clr = self.obstacles.min_clearance
        x = np.append(q, grip)
        checked = getattr(self, "checked", None)
        if checked is not None:
            bound = checked[1] - REACH * float(np.sum(np.abs(x - checked[0])))
            if bound >= 2 * clr:  # surely clear: no full check
                info["clearance_bound_mm"] = round(bound * 1000, 1)
                return q, False
        d = dist(q)
        self.checked = (x, d)
        info["clearance_mm"] = round(d * 1000, 1)
        if d >= clr:
            return q, False
        d0 = dist(q_prev)
        if d0 < clr:  # already too close (should not happen): only moves that do not come closer
            return (q, False) if d >= d0 else (q_prev, True)
        lo, hi = 0.0, 1.0
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            if dist(q_prev + mid * (q - q_prev)) >= clr:
                lo = mid
            else:
                hi = mid
        q = q_prev + lo * (q - q_prev)
        self.checked = None
        return q, True

    def on_indi_status(self, msg):
        if msg.osc_fault and self.osc_t0 is None:
            self.osc_t0 = self.now()
            self.get_logger().error("INDI oscillation fault (PX4 fell back to PID): arm held, then home")
        elif not msg.osc_fault and self.osc_t0 is not None:
            self.osc_t0, self.osc_q0 = None, None
            self.get_logger().info("INDI oscillation fault cleared")

    def osc_reaction(self, t):
        """hold the arm still, then home (linear, through the limiter); returns the joints sent"""
        if self.osc_q0 is None:
            q_now = self.q_out if self.q_out is not None else \
                np.array([self.q_meas.get(j, h) for j, h in zip(ARM_JOINTS, self.get_parameter("osc_home").value)])
            self.osc_q0 = np.array(q_now, float)
            if self.limiter is not None:
                self.limiter.reset(self.osc_q0)
        hold, move = float(self.get_parameter("osc_hold").value), float(self.get_parameter("osc_home_time").value)
        s = min(max((t - self.osc_t0 - hold) / move, 0.0), 1.0) if move > 0 else float(t - self.osc_t0 >= hold)
        q_des = self.osc_q0 + s * (np.array(self.get_parameter("osc_home").value, float) - self.osc_q0)
        q = self.limiter.step(q_des, self.dt) if self.limiter is not None else q_des
        self.q_out = q
        msg = JointTrajectory(joint_names=ARM_JOINTS)
        msg.points.append(JointTrajectoryPoint(positions=[float(v) for v in q], time_from_start=duration(2 * self.dt)))
        self.pub_traj.publish(msg)
        self.pub_state.publish(String(data=json.dumps({"t": round(t, 3), "comp": False, "why": "indi_osc",
                                                       "osc_phase": "hold" if s <= 0 else "home"})))

    def tick(self):
        t = self.now()
        if self.osc_t0 is not None:
            self.osc_reaction(t)
            return
        with self.lock:
            plan = self.plan
            active = plan is not None and self.unlocked and not self.home_req and \
                (t < plan.end + 2 * self.dt or self.task_state in ACTIVE_TASK)
            started = active and not self.streaming
            self.streaming = active
            if not active:
                return
            q_plan = plan.sample(t)
        c0 = time.perf_counter()
        if started or self.q_out is None:  # from where the arm is
            q0 = np.array([self.q_meas.get(j, v) for j, v in zip(ARM_JOINTS, q_plan)])
            self.q_out = q0
            self.w, self.failing, self.dq, self.w_dq = 0.0, False, np.zeros(4), 0.0
            if self.limiter is not None:
                self.limiter.reset(q0)
        q, info = self.compensate(q_plan)
        if self.one_sided is not None:
            q = self.shape_one_sided(t, q, info)
        q_des = self.q_out if q is None else q
        if self.limiter is not None:
            q = self.limiter.step(q_des, self.dt)
            info["limited"] = round(float(np.max(np.abs(q - q_des))), 4)
        else:
            q = np.array(q_des, float)
        # reach limit of the thrust budget: no step further out than the limit (moving back in is always allowed)
        lim = self.limiter.lim if self.limiter is not None else None
        if lim is not None and lim.thrust is not None and not lim.reach_ok(q) and \
                lim.static_utilisation(q) > lim.static_utilisation(self.q_out):
            info["reach"] = round(lim.static_utilisation(q), 3)
            q = np.array(self.q_out, float)
            self.limiter.reset(q)
        q, projected = self.clear_of_drone(self.q_out, q, info)
        if projected:
            info["obstacle"] = True
            if self.limiter is not None:
                self.limiter.reset(q)
        self.q_out = q
        info["compute_ms"] = round((time.perf_counter() - c0) * 1e3, 3)
        msg = JointTrajectory(joint_names=ARM_JOINTS)
        msg.points.append(JointTrajectoryPoint(positions=[float(v) for v in q], time_from_start=duration(2 * self.dt)))
        self.pub_traj.publish(msg)
        cmd = JointState(name=ARM_JOINTS, position=[float(v) for v in q])
        cmd.header.stamp = self.get_clock().now().to_msg()
        self.pub_cmd.publish(cmd)
        self.counts["sent"] += 1
        self.counts["compensated"] += "why" not in info
        if "pose" in info:
            self.counts[info["pose"]] += 1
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

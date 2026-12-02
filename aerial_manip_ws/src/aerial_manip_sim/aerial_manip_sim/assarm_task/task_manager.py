"""Watch the object; when it has been moved off the home point and is lying still, put it back.

States: STARTING -> IDLE -> SETTLING -> RETURNING -> COOLDOWN -> IDLE
Perception is ignored while the arm is moving (the gripper hides or carries the object).

Drone copy (aerial_manip_sim): drone_obstacles (path of config/f450_obstacles.yaml, "" = off) and
task_base_offset (arm base in this node's "world" frame, arm_motion TASK_BASE_OFFSET): the planner keeps every move
clear of the landing gear / body (planner.PlanParams.obstacle).
Round 4: table_link_clearance (m, 0 = off): every arm link stays this far above the table along the transits, outside
the grasp phase (planner.PlanParams.table_links), sized from the drone's height error. sim_table_contact_stop (SIM ONLY, the
MG996R servos have no force / current feedback): Gazebo contacts of the arm with the table (/f450_arm/arm_contacts)
outside the grasp phase (a finger during the steps of GRASP_STEPS) stop the arm (goal cancelled), fold the elbow and
go to rest; the attempt counts as failed.
Part C: arm_action (default the arm controller): arm_servo's action for the base-motion compensation.
P7-0 decision 4: joint_limits (path of config/joint_limits.yaml, "" = off): every arm move is sent as a trapezoidal
speed profile through its waypoints, sampled every 20 ms, within the joint speed / acceleration limits of the reaction
torque budget (aerial_manip_sim.joint_limits, the same limits as arm_servo's output); never faster than the plan's
own timing (joint_speed). The move starts from the last commanded arm target (the measured joints before the first
move, after a failed one, or when the arm is more than 0.5 rad away from it).
"""
import threading
from collections import deque

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration as DurationMsg
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PointStamped
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, GRIPPER_JOINT, ArmModel
from aerial_manip_sim.assarm_task.planner import PlanError, PlanParams, plan_pick_and_place
from aerial_manip_sim.joint_limits import JointLimits, profile
from aerial_manip_sim.obstacles import FINGERS, ArmTableClearance, DroneObstacles

# steps in which the fingers may touch the table (sim_table_contact_stop)
GRASP_STEPS = ('down to object', 'close gripper', 'lift object', 'down to home point', 'release', 'back off')


class TaskManager(Node):
    def __init__(self):
        super().__init__('task_manager')
        self.declare_parameter('home_xy', [0.0, -0.12])
        self.declare_parameter('object_height', 0.025)
        self.declare_parameter('displaced_threshold', 0.03)   # m from home before acting
        self.declare_parameter('settle_time', 1.5)            # s the object must stay still
        self.declare_parameter('settle_tolerance', 0.004)     # m of allowed wobble while settling
        self.declare_parameter('stale_timeout', 0.5)          # s without detections = object not visible
        self.declare_parameter('cooldown', 2.0)               # s after a move before trusting perception
        self.declare_parameter('max_attempts', 3)             # failed returns in a row before giving up
        self.declare_parameter('rest', [0.0, 0.0, -1.2, 0.0])
        self.declare_parameter('gripper_open', 0.0)
        self.declare_parameter('gripper_closed', 1.0)
        self.declare_parameter('gripper_release', 0.5)
        self.declare_parameter('approach_height', 0.05)
        self.declare_parameter('joint_speed', 0.8)
        self.declare_parameter('drone_obstacles', '')             # drone copy: config/f450_obstacles.yaml
        self.declare_parameter('task_base_offset', [0.0, 0.0, -0.17])
        self.declare_parameter('table_link_clearance', 0.0)       # drone copy: m, 0 = off
        self.declare_parameter('sim_table_contact_stop', False)   # drone copy, SIM ONLY (Gazebo contacts)
        self.declare_parameter('arm_action', '/arm_controller/follow_joint_trajectory')  # drone copy: arm_servo
        self.declare_parameter('joint_limits', '')                # drone copy: config/joint_limits.yaml

        p = lambda name: self.get_parameter(name).value
        self.home = np.array(list(p('home_xy')))
        self.object_height = float(p('object_height'))
        self.threshold = float(p('displaced_threshold'))
        self.settle_time = float(p('settle_time'))
        self.settle_tol = float(p('settle_tolerance'))
        self.stale = float(p('stale_timeout'))
        self.cooldown = float(p('cooldown'))
        self.max_attempts = int(p('max_attempts'))
        self.plan_params = PlanParams(rest=list(p('rest')), gripper_open=float(p('gripper_open')),
                                      gripper_closed=float(p('gripper_closed')),
                                      gripper_release=float(p('gripper_release')),
                                      approach_height=float(p('approach_height')),
                                      joint_speed=float(p('joint_speed')))
        self.obstacles_cfg = yaml.safe_load(open(p('drone_obstacles'))) if p('drone_obstacles') else None
        self.task_base_offset = list(p('task_base_offset'))
        self.link_clearance = float(p('table_link_clearance'))
        self.limits_cfg = yaml.safe_load(open(p('joint_limits'))) if p('joint_limits') else None
        self.limits = None             # JointLimits, from robot_description
        self.last_arm = None           # last commanded arm target (start of the next profile)
        self.step_label = ''           # step being executed (sim_table_contact_stop)
        self.goal_handle = None
        self.contact_stop = None       # reason, set by on_contacts
        self.joints = {}

        self.model = None
        self.state = 'STARTING'
        self.history = deque()         # (time, xy) detections
        self.cooldown_until = 0.0
        self.attempts = 0
        self.skip_xy = None            # an unreachable spot we already reported
        self.worker = None
        # The worker thread and the executor both touch the state; tick() also takes ~0.3 s to plan,
        # so it must never run twice at once (that once started two interleaved motions).
        self.lock = threading.RLock()

        actions = ReentrantCallbackGroup()       # action callbacks complete while the worker waits
        logic = MutuallyExclusiveCallbackGroup()  # timer + inputs run one at a time
        self.arm_client = ActionClient(self, FollowJointTrajectory, p('arm_action'), callback_group=actions)
        self.gripper_client = ActionClient(self, FollowJointTrajectory,
                                           '/gripper_controller/follow_joint_trajectory', callback_group=actions)
        self.state_pub = self.create_publisher(String, 'task/state', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, 'robot_description', self.on_description, latched,
                                 callback_group=logic)
        self.create_subscription(PointStamped, 'object/position', self.on_object, 10, callback_group=logic)
        self.create_timer(0.1, self.tick, callback_group=logic)
        from sensor_msgs.msg import JointState
        self.create_subscription(JointState, '/joint_states', lambda m: self.joints.update(zip(m.name, m.position)),
                                 10, callback_group=actions)
        if p('sim_table_contact_stop'):
            from ros_gz_interfaces.msg import Contacts
            self.create_subscription(Contacts, '/f450_arm/arm_contacts', self.on_contacts, 50, callback_group=actions)
            self.get_logger().warn('sim_table_contact_stop: Gazebo table contacts stop the arm (SIM ONLY)')

    # ------------------------------------------------------------------ inputs
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_description(self, msg):
        if self.model is None:
            self.model = ArmModel(msg.data, gripper_closed=self.plan_params.gripper_closed)
            self.get_logger().info('Arm model loaded from robot_description')
            if self.obstacles_cfg is not None:
                obs = DroneObstacles(msg.data, self.obstacles_cfg, self.task_base_offset)
                self.plan_params.obstacle = lambda arm, grip: obs({**dict(zip(ARM_JOINTS, arm)), GRIPPER_JOINT: grip})
                self.plan_params.obstacle_clearance = obs.min_clearance
                self.get_logger().info(f'drone obstacles: {[b[0] for b in obs.boxes]}, '
                                       f'clearance {obs.min_clearance * 1000:.0f} mm')
            if self.limits_cfg is not None:
                self.limits = JointLimits(msg.data, self.limits_cfg)
                self.get_logger().info(f'joint limits (reaction budget {self.limits.budget:.0%}): '
                                       f'J2 / J3 inertia {[round(v, 4) for v in self.limits.fixed.values()]} kg m2, '
                                       'J1 at the pose')
            if self.link_clearance > 0:
                table = ArmTableClearance(msg.data)
                self.plan_params.table_links = \
                    lambda arm, grip: table({**dict(zip(ARM_JOINTS, arm)), GRIPPER_JOINT: grip})
                self.plan_params.link_clearance = self.link_clearance
                self.get_logger().info(f'arm links (fingers excepted) >= {self.link_clearance * 1000:.0f} mm above '
                                       'the table along every move')

    def on_contacts(self, msg):
        """sim only: an arm-table contact outside the grasp phase stops the arm"""
        if self.state not in ('RETURNING', 'MOVING_TO_REST') or self.contact_stop is not None:
            return
        for c in msg.contacts:
            names = (c.collision1.name, c.collision2.name)
            table = [n for n in names if '::' in n and n.split('::')[0] == 'table']
            arm = [n for n in names if 'f450_arm' in n]
            if not table or not arm:
                continue
            link = arm[0].split('::')[1]
            if link in FINGERS and self.step_label in GRASP_STEPS:
                continue
            self.contact_stop = f'{link} touched the table during "{self.step_label}"'
            self.get_logger().error(f'table contact: {self.contact_stop}: stopping the arm')
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
            return

    def on_object(self, msg):
        with self.lock:
            if self.state in ('RETURNING', 'MOVING_TO_REST', 'STARTING'):
                return
            self.history.append((self.now(), np.array([msg.point.x, msg.point.y])))

    # ------------------------------------------------------------------ state machine
    def set_state(self, state, note=''):
        if state != self.state:
            self.get_logger().info(f'{self.state} -> {state}{": " + note if note else ""}')
        self.state = state
        self.state_pub.publish(String(data=state if not note else f'{state}: {note}'))

    def tick(self):
        with self.lock:
            self._tick()

    def _tick(self):
        t = self.now()
        while self.history and t - self.history[0][0] > max(self.settle_time, self.stale) + 1.0:
            self.history.popleft()

        if self.state == 'STARTING':
            if self.model is None or not self.arm_client.server_is_ready() \
                    or not self.gripper_client.server_is_ready():
                return
            self.set_state('MOVING_TO_REST')
            self.start_worker(self.go_to_rest)
            return
        if self.state in ('RETURNING', 'MOVING_TO_REST'):
            return
        if self.state == 'COOLDOWN':
            if t >= self.cooldown_until:
                self.history.clear()
                self.set_state('IDLE')
            return
        if self.state == 'GAVE_UP':
            latest = self.latest(t)
            if latest is not None and np.linalg.norm(latest - self.home) < self.threshold:
                self.attempts = 0
                self.set_state('IDLE', 'object is back home')
            return

        latest = self.latest(t)
        if latest is None:
            self.set_state('IDLE', 'object not visible')
            return
        if np.linalg.norm(latest - self.home) < self.threshold:
            self.attempts = 0
            self.skip_xy = None
            self.set_state('IDLE')
            return
        if self.skip_xy is not None and np.linalg.norm(latest - self.skip_xy) < 0.01:
            return  # already reported as unreachable; wait until someone moves it

        recent = [(ts, xy) for ts, xy in self.history if t - ts <= self.settle_time]
        window = np.array([xy for _, xy in recent])
        watched_for = t - recent[0][0]
        if watched_for < 0.9 * self.settle_time or \
                np.max(np.linalg.norm(window - latest, axis=1)) > self.settle_tol:
            self.set_state('SETTLING', f'object at ({latest[0]:+.3f}, {latest[1]:+.3f}), waiting for it to stop')
            return

        obj = np.mean(window, axis=0)
        self.set_state('RETURNING', f'planning for object at ({obj[0]:+.3f}, {obj[1]:+.3f})')
        try:
            steps = plan_pick_and_place(self.model, [obj[0], obj[1], self.object_height],
                                        [self.home[0], self.home[1], self.object_height], self.plan_params)
        except PlanError as e:
            self.skip_xy = obj
            self.get_logger().warn(f'Cannot return the object: {e}')
            self.set_state('IDLE', 'object out of reach')
            return
        self.attempts += 1
        self.set_state('RETURNING', f'object at ({obj[0]:+.3f}, {obj[1]:+.3f}), attempt {self.attempts}')
        self.start_worker(lambda: self.execute(steps))

    def latest(self, t):
        if not self.history or t - self.history[-1][0] > self.stale:
            return None
        return self.history[-1][1]

    # ------------------------------------------------------------------ motion (worker thread)
    def start_worker(self, fn):
        self.worker = threading.Thread(target=fn, daemon=True)
        self.worker.start()

    def go_to_rest(self):
        self.step_label = 'rest'
        ok = self.send('gripper', [self.plan_params.gripper_open], 1.0) and \
            self.send('arm', self.plan_params.rest, 3.0)
        self.finish(ok, 'at rest')

    def execute(self, steps):
        ok = True
        self.contact_stop = None
        for step in steps:
            self.step_label = step.label
            self.get_logger().info(f'  {step.label}')
            if not self.send(step.group, step.positions, step.duration, step.via) or self.contact_stop is not None:
                ok = False  # drone copy: a cancelled goal (contact stop) ends the plan
                break
        note = 'object put back on the home point' if ok else 'motion failed'
        if self.contact_stop is not None:
            note = f'stopped, {self.contact_stop}'
            self.retract()
        self.finish(ok, note)

    def retract(self):
        """after a table contact (sim only): fold the elbow where the arm stands (the wrist goes up), then rest"""
        q = [self.joints.get(j) for j in ARM_JOINTS]
        if None not in q:
            self.step_label = 'retract (fold elbow)'
            self.send('arm', [q[0], q[1], self.plan_params.fold_j3, q[3]], 1.5)
        self.step_label = 'rest'
        self.send('arm', self.plan_params.rest, 3.0)
        self.contact_stop = None

    def finish(self, ok, note):
        with self.lock:
            self._finish(ok, note)

    def _finish(self, ok, note):
        if not ok:
            self.get_logger().error(note)
        if self.attempts >= self.max_attempts:
            self.get_logger().error(f'{self.attempts} attempts in a row; waiting for the object to be put back')
            self.cooldown_until = self.now() + self.cooldown
            self.history.clear()
            self.set_state('GAVE_UP')
            return
        self.cooldown_until = self.now() + self.cooldown
        self.set_state('COOLDOWN', note)

    def send(self, group, positions, duration, via=()):
        client, joints = (self.arm_client, ARM_JOINTS) if group == 'arm' else (self.gripper_client, [GRIPPER_JOINT])
        targets = list(via) + [positions]
        measured = [self.joints.get(j) for j in ARM_JOINTS]
        start = self.last_arm
        # the measured joints if there is no last target or it is far from them (the arm was moved meanwhile, e.g.
        # homed by arm_motion); not otherwise: with arm_servo the joints carry the compensation, the plan does not
        if start is None or (None not in measured and np.max(np.abs(np.subtract(start, measured))) > 0.5):
            start = measured
        if group == 'arm' and self.limits is not None:
            # reach limit of the thrust budget (joint_limits thrust.static_max): the path is piecewise linear in the
            # joints, its ends and middles are checked (the same points as the speed limits)
            pts = ([start] if None not in start else []) + targets
            checks = pts + [list((np.array(a) + np.array(b)) / 2) for a, b in zip(pts, pts[1:])]
            far = [q for q in checks if not self.limits.reach_ok(q)]
            if far:
                u = max(self.limits.static_utilisation(q) for q in far)
                self.get_logger().error(f'arm move refused: out of reach (static moment {u:.0%} of the motor '
                                        f'margin > {self.limits.thrust.static_max:.0%}, joint_limits thrust)')
                return False
        if group == 'arm' and self.limits is not None and None not in start:
            times, targets = profile(self.limits, [start] + targets, dt=0.02, min_time=duration)
            duration = times[-1]
        else:
            times = [duration * i / len(targets) for i in range(1, len(targets) + 1)]
        points = []
        for t, target in zip(times, targets):
            points.append(JointTrajectoryPoint(positions=[float(v) for v in target],
                                               time_from_start=DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))))
        goal = FollowJointTrajectory.Goal(trajectory=JointTrajectory(joint_names=joints, points=points))
        done = threading.Event()
        result = {}

        def on_result(future):
            res = future.result()
            # drone copy: a cancelled goal reports error_code 0 (SUCCESSFUL) too: check the goal status
            result['code'] = res.result.error_code if res.status == GoalStatus.STATUS_SUCCEEDED else \
                f'status {res.status}'
            done.set()

        def on_goal(future):
            handle = future.result()
            self.goal_handle = handle
            if not handle.accepted:
                result['code'] = 'rejected'
                done.set()
                return
            handle.get_result_async().add_done_callback(on_result)

        client.send_goal_async(goal).add_done_callback(on_goal)
        # wall-clock timeout, generous because sim time may run slower than real time
        if group == 'arm':
            self.last_arm = None  # until the move succeeds: the next one starts from the measured joints
        if not done.wait(timeout=duration * 5 + 10):
            self.get_logger().error(f'{group} move timed out')
            return False
        if result.get('code') != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error(f'{group} move failed: {result.get("code")}')
            return False
        if group == 'arm':
            self.last_arm = [float(v) for v in positions]
        return True


def main():
    rclpy.init()
    node = TaskManager()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

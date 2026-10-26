"""Watch the object; when it has been moved off the home point and is lying still, put it back.

States: STARTING -> IDLE -> SETTLING -> RETURNING -> COOLDOWN -> IDLE
Perception is ignored while the arm is moving (the gripper hides or carries the object).

Drone copy (aerial_manip_sim): drone_obstacles (path of config/x500_obstacles.yaml, "" = off) and
task_base_offset (arm base in this node's "world" frame, arm_motion TASK_BASE_OFFSET): the planner keeps every move
clear of the landing gear / body (planner.PlanParams.obstacle).
"""
import threading
from collections import deque

import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Duration as DurationMsg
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
from aerial_manip_sim.obstacles import DroneObstacles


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
        self.declare_parameter('drone_obstacles', '')             # drone copy: config/x500_obstacles.yaml
        self.declare_parameter('task_base_offset', [0.0, 0.0, -0.17])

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
        self.arm_client = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory',
                                       callback_group=actions)
        self.gripper_client = ActionClient(self, FollowJointTrajectory,
                                           '/gripper_controller/follow_joint_trajectory', callback_group=actions)
        self.state_pub = self.create_publisher(String, 'task/state', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, 'robot_description', self.on_description, latched,
                                 callback_group=logic)
        self.create_subscription(PointStamped, 'object/position', self.on_object, 10, callback_group=logic)
        self.create_timer(0.1, self.tick, callback_group=logic)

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
        ok = self.send('gripper', [self.plan_params.gripper_open], 1.0) and \
            self.send('arm', self.plan_params.rest, 3.0)
        self.finish(ok, 'at rest')

    def execute(self, steps):
        ok = True
        for step in steps:
            self.get_logger().info(f'  {step.label}')
            if not self.send(step.group, step.positions, step.duration, step.via):
                ok = False
                break
        self.finish(ok, 'object put back on the home point' if ok else 'motion failed')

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
        points = []
        for i, target in enumerate(targets, start=1):
            t = duration * i / len(targets)
            points.append(JointTrajectoryPoint(positions=[float(v) for v in target],
                                               time_from_start=DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))))
        goal = FollowJointTrajectory.Goal(trajectory=JointTrajectory(joint_names=joints, points=points))
        done = threading.Event()
        result = {}

        def on_result(future):
            result['code'] = future.result().result.error_code
            done.set()

        def on_goal(future):
            handle = future.result()
            if not handle.accepted:
                result['code'] = 'rejected'
                done.set()
                return
            handle.get_result_async().add_done_callback(on_result)

        client.send_goal_async(goal).add_done_callback(on_goal)
        # wall-clock timeout, generous because sim time may run slower than real time
        if not done.wait(timeout=duration * 5 + 10):
            self.get_logger().error(f'{group} move timed out')
            return False
        if result.get('code') != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error(f'{group} move failed: {result.get("code")}')
            return False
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

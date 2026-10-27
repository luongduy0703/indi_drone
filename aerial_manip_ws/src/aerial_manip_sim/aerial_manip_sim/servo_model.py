"""Hobby servo model of the arm joints (Phase 7 P7-0, launch arm_actuator:=servo), in place of the JTC arm_controller.

Why: with the JTC on gz_ros2_control's position interface (position_proportional_gain 0.1 at 100 Hz: joint velocity
= 10 1/s x error, a 0.1 s first order lag) the arm followed arm_servo's 50 Hz stream 0.5-0.8 s late (Part C), far
from a hobby servo (P7-0 step tests, results/P70_REPORT.md).

Chain per joint, as the real arm (PCA9685 PWM, servos without feedback):
  trajectory (FollowJointTrajectory goal / joint_trajectory topic, linear between the points, from the last command,
  as the open loop JTC of the real arm) sampled at the PWM rate (50 Hz)
  -> command delay (cmd_delay, 20 ms: one PWM period)
  -> servo: moves at max_speed towards the delayed command while the error is outside the dead band (width
     deadband_deg: stops as soon as the error is within +-deadband_deg / 2), infinite acceleration
  -> q_servo. Sent to gz through position_controllers/JointGroupPositionController as
     q_gz = q_servo(t + lead) + (dq_servo(t + lead) + track_gain e) / (gz_gain * gz_rate), so that gz_ros2_control's
     velocity command gz_gain * gz_rate * (q_gz - q) is the servo velocity plus a correction of the error:
       - lead: the command reaches gz one controller period or so later; the servos' next cmd_delay is already
         decided (queued PWM pulses), so the model is run ahead by lead <= cmd_delay
       - e = q_servo at the /joint_states stamp - measured q
     The gz joint then follows q_servo instead of lagging with gz's own 0.1 s (P7-0 step tests: the plain feedforward
     left the 0.1 s tail, a correction on the late measurement overshot 30-45 %). The gz joint velocity limit is
     10 rad/s (indi_sim config arm.joint_velocity_limit).

Default numbers (MG996R, TowerPro datasheet): 0.17 s/60 deg at 4.8 V, 0.14 s/60 deg at 6 V -> 0.15 s/60 deg
= 6.98 rad/s; dead band width 5 us, i.e. 0.45-0.9 deg for 2000-1000 us over 180 deg, plus gear backlash -> 1 deg
(decision of 2026-10-27); 50 Hz PWM -> 20 ms. Replace them with the bench measurements of the real servos.
The gripper keeps its JTC (gripper_controller).
"""

import copy
import math
import threading
from collections import deque

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory

from aerial_manip_sim.scenarios import ARM_JOINTS


def secs(d):
    return d.sec + d.nanosec * 1e-9


class Trajectory:
    """linear between (0, start) and the points, holds the last point"""

    def __init__(self, t0, start, times, points):
        self.t0 = t0
        self.times = np.array([0.0] + list(times))
        self.q = np.array([start] + list(points), float)

    @property
    def end(self):
        return self.t0 + self.times[-1]

    def sample(self, t):
        s = t - self.t0
        return np.array([np.interp(s, self.times, self.q[:, i]) for i in range(self.q.shape[1])])


class ServoBank:
    """servos without feedback (pure python, unit tested): PWM sampled command, delay, dead band, speed limit"""

    def __init__(self, q0, max_speed=6.98, deadband_deg=1.0, cmd_delay=0.02):
        self.q = np.array(q0, float)           # servo shafts
        self.dq = np.zeros_like(self.q)
        self.max_speed, self.half_band = max_speed, math.radians(deadband_deg) / 2
        self.cmd_delay = cmd_delay
        self.pwm = deque()                     # (time the pulse acts, command)
        self.cmd = self.q.copy()               # command the servos act on
        self.t = None

    def pulse(self, t, cmd):
        """PWM pulse with cmd at t (call at the PWM rate), acts after cmd_delay"""
        self.pwm.append((t + self.cmd_delay, np.array(cmd, float)))

    def step(self, t):
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        while self.pwm and self.pwm[0][0] <= t:
            self.cmd = self.pwm.popleft()[1]
        e = self.cmd - self.q
        # drives at max_speed while the error is outside the dead band, stops as soon as it is inside
        step = np.where(np.abs(e) > self.half_band, np.clip(e, -self.max_speed * dt, self.max_speed * dt), 0.0)
        self.q = self.q + step
        self.dq = step / dt if dt > 0 else np.zeros_like(self.q)
        return self.q


class ServoModel(Node):
    def __init__(self):
        super().__init__("servo_model")
        p = self.declare_parameter
        p("max_speed", 6.98)       # rad/s (0.15 s/60 deg)
        p("deadband_deg", 1.0)     # deg, dead band width (servo stops within +-half)
        p("cmd_delay", 0.02)       # s, command delay (one PWM period)
        p("pwm_rate", 50.0)        # Hz
        p("rate", 200.0)           # Hz, servo integration and gz command rate
        p("gz_gain", 0.1)          # gz_ros2_control position_proportional_gain (default)
        p("gz_rate", 100.0)        # Hz, controller_manager update_rate (controllers.yaml)
        p("track_gain", 10.0)      # 1/s, correction of the gz joint towards q_servo (not part of the servo)
        p("lead", 0.015)           # s, model run ahead for the command path to gz (<= cmd_delay)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.cfg = {n: g(n) for n in ("max_speed", "deadband_deg", "cmd_delay", "pwm_rate", "rate", "gz_gain",
                                      "gz_rate", "track_gain", "lead")}
        self.hist = deque(maxlen=200)  # (t, q_servo)
        self.meas = None               # (stamp, q)
        self.lock = threading.Lock()
        self.bank, self.traj, self.goal, self.q_meas = None, None, None, None
        self.t_pwm = None
        cb = ReentrantCallbackGroup()
        self.pub = self.create_publisher(Float64MultiArray, "/arm_position_controller/commands", 10)
        self.pub_state = self.create_publisher(JointState, "/servo_model/state", 50)
        self.create_subscription(JointState, "/joint_states", self.on_js, 50, callback_group=cb)
        self.create_subscription(JointTrajectory, "/arm_controller/joint_trajectory", self.on_traj, 10,
                                 callback_group=cb)
        ActionServer(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory", self.execute,
                     goal_callback=self.on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=cb)
        self.create_timer(1.0 / self.cfg["rate"], self.tick, callback_group=cb)
        self.get_logger().info(f"MG996R servo model {self.cfg}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_js(self, m):
        q = dict(zip(m.name, m.position))
        if all(j in q for j in ARM_JOINTS):
            self.q_meas = np.array([q[j] for j in ARM_JOINTS])
            self.meas = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, self.q_meas)

    def command(self):
        """the command the PWM sends now (last trajectory sample, or the servos' own position at the start)"""
        return self.traj.sample(self.now()) if self.traj is not None else self.bank.q.copy()

    def set_traj(self, names, points):
        idx = [list(names).index(j) for j in ARM_JOINTS]
        with self.lock:
            if self.bank is None:
                return None
            t0 = self.now()
            self.traj = Trajectory(t0, self.command(), [secs(pt.time_from_start) for pt in points],
                                   [[pt.positions[i] for i in idx] for pt in points])
            return self.traj

    def on_traj(self, m):
        if m.points and set(ARM_JOINTS) <= set(m.joint_names):
            self.goal = None  # a streamed trajectory preempts the action goal, as in the JTC
            self.set_traj(m.joint_names, m.points)

    def on_goal(self, req):
        ok = req.trajectory.points and set(ARM_JOINTS) <= set(req.trajectory.joint_names) and self.bank is not None
        return GoalResponse.ACCEPT if ok else GoalResponse.REJECT

    def execute(self, handle):
        traj = self.set_traj(handle.request.trajectory.joint_names, handle.request.trajectory.points)
        self.goal = handle
        res = FollowJointTrajectory.Result()
        while rclpy.ok():
            if handle.is_cancel_requested:
                with self.lock:  # hold the current command
                    self.traj = Trajectory(self.now(), self.command(), [0.0], [self.command()])
                handle.canceled()
                return res
            if self.goal is not handle or self.traj is not traj:
                res.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                res.error_string = "preempted"
                handle.abort()
                return res
            if self.now() >= traj.end:  # goal_time 0, no tolerances (servos without feedback, controllers.yaml)
                handle.succeed()
                return res
            self.get_clock().sleep_for(rclpy.duration.Duration(seconds=0.01))
        return res

    def tick(self):
        t = self.now()
        with self.lock:
            if self.bank is None:
                if self.q_meas is None:
                    return
                c = self.cfg
                self.bank = ServoBank(self.q_meas, c["max_speed"], c["deadband_deg"], c["cmd_delay"])
            if self.t_pwm is None or t >= self.t_pwm:
                self.bank.pulse(t, self.command())
                self.t_pwm = (self.t_pwm or t) + 1.0 / self.cfg["pwm_rate"]
                if self.t_pwm < t:  # sim time jumped
                    self.t_pwm = t + 1.0 / self.cfg["pwm_rate"]
            q = self.bank.step(t)
            self.hist.append((t, q.copy()))
            ahead = copy.deepcopy(self.bank)
            q_lead = ahead.step(t + self.cfg["lead"])
            corr = 0.0
            if self.meas is not None and len(self.hist) > 1:
                ts = np.array([h[0] for h in self.hist])
                if ts[0] <= self.meas[0] <= ts[-1]:
                    qs = np.array([np.interp(self.meas[0], ts, [h[1][i] for h in self.hist]) for i in range(len(q))])
                    corr = self.cfg["track_gain"] * (qs - self.meas[1])
            q_gz = q_lead + (ahead.dq + corr) / (self.cfg["gz_gain"] * self.cfg["gz_rate"])
        self.pub.publish(Float64MultiArray(data=[float(v) for v in q_gz]))
        st = JointState(name=list(ARM_JOINTS), position=[float(v) for v in q],
                        velocity=[float(v) for v in self.bank.dq],
                        effort=[float(v) for v in self.bank.cmd])  # effort field: the command the servos act on
        st.header.stamp = self.get_clock().now().to_msg()
        self.pub_state.publish(st)


def main():
    rclpy.init()
    node = ServoModel()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass

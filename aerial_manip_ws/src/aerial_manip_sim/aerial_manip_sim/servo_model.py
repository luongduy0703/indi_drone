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

Per joint (2026-11-09, CoVip integration; real arm: J1 TD8120MG, J2 RDS3120MG, J3 / J4 MG995): max_speed_joint /
deadband_deg_joint override the scalars for each joint (0 = use the scalar; defaults all 0, i.e. unchanged until the
bench measurements, arm_hw/README.md). Options (launch servo_firmware / servo_sag, defaults off):
  firmware: the ESP32 stage between the PWM command and the servo, run once per PWM period (arm_hw firmware):
    covip_old  CoVip firmware as flashed: ramp 1 deg / 20 ms (50 deg/s), output rounded to 1 servo degree
               (write((int)round(deg)))
    covip_new  arm_hw firmware: ramp 150 deg/s, output in whole microseconds over the calibrated pulse range
               (FW_PULSE_US, arm_hw/covip_config.py: 0.089-0.094 deg per us)
  sag_deg: steady offset of the loaded shaft from the command (feedback - command), per joint; covip = J2 +0.6,
    J3 +1.8, J4 +1.4 deg (CoVip baseline_benchmark.csv, holding the object, std <= 0.4 deg). Applied while the gripper
    holds (Revolute_Joint_Active in /joint_states >= SAG_GRIP_RAD), 0 with the gripper open; posture independent
    (assumptions: the real sag follows the gravity torque and the load; the bench measurement sag vs load replaces
    it). A first version applied it always: the arm then never came within the landing gate's home tolerance
    (J3 0.031 rad, offboard_bridge "arm not home"), logs/aborted/fw_const_sag.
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


# ESP32 firmware variants (module doc): ramp [deg/s], output quantisation
FIRMWARES = {"none": None, "covip_old": (50.0, "deg"), "covip_new": (150.0, "us")}
FW_PULSE_US = [(490, 2520), (510, 2440), (500, 2500), (500, 2500)]  # J1-J4 pulse at 0 / 180 servo deg (covip_config)
SAG_DEG = {"none": [0.0, 0.0, 0.0, 0.0], "covip": [0.0, 0.6, 1.8, 1.4]}
SAG_GRIP_RAD = 0.5  # gripper joint at or above: holding (ball 50 mm: ~0.9 rad closed, open 0)


class Firmware:
    """ESP32 stage at the PWM rate: ramp towards the command, then the output quantisation. Servo degrees are
    deg(q) + 90 (CoVip convention), so rounding to whole servo degrees is rounding deg(q)."""

    def __init__(self, q0, kind):
        self.vmax = math.radians(FIRMWARES[kind][0])
        self.quant = FIRMWARES[kind][1]
        self.actual = np.array(q0, float)
        self.t = None

    def output(self):
        d = np.degrees(self.actual) + 90.0
        if self.quant == "deg":
            d = np.round(d)
        else:
            lo = np.array([p[0] for p in FW_PULSE_US][:len(d)], float)
            hi = np.array([p[1] for p in FW_PULSE_US][:len(d)], float)
            d = (np.round(lo + d * (hi - lo) / 180.0) - lo) * 180.0 / (hi - lo)
        return np.radians(d - 90.0)

    def update(self, t, cmd):
        dt = 0.02 if self.t is None else min(max(t - self.t, 0.0), 0.05)
        self.t = t
        e = np.asarray(cmd, float) - self.actual
        self.actual = self.actual + np.clip(e, -self.vmax * dt, self.vmax * dt)
        return self.output()


def per_joint(n, scalar, values):
    """per-joint array: values[i] where > 0, else the scalar"""
    v = np.full(n, float(scalar))
    for i, x in enumerate(list(values if values is not None else [])[:n]):
        if x > 0:
            v[i] = float(x)
    return v


class ServoBank:
    """servos without feedback (pure python, unit tested): PWM sampled command, [firmware stage,] delay, dead band,
    speed limit, [load sag]; max_speed / deadband_deg scalar or per joint"""

    def __init__(self, q0, max_speed=6.98, deadband_deg=1.0, cmd_delay=0.02, firmware="none", sag_deg=None):
        self.q = np.array(q0, float)           # servo shafts
        self.dq = np.zeros_like(self.q)
        n = len(self.q)
        self.max_speed = per_joint(n, 0.0, np.broadcast_to(max_speed, (n,)))
        self.half_band = np.radians(per_joint(n, 0.0, np.broadcast_to(deadband_deg, (n,)))) / 2
        self.cmd_delay = cmd_delay
        self.fw = Firmware(self.q, firmware) if FIRMWARES[firmware] else None
        self.sag = np.radians(np.array(sag_deg if sag_deg is not None else np.zeros(n), float)[:n])
        self.load = 1.0                        # sag factor (the node sets 0 / 1 from the gripper)
        self.pwm = deque()                     # (time the pulse acts, command)
        self.cmd = self.q.copy()               # command the servos act on (after the firmware stage)
        self.t = None

    def pulse(self, t, cmd):
        """PWM pulse with cmd at t (call at the PWM rate), acts after cmd_delay"""
        cmd = np.array(cmd, float)
        if self.fw is not None:
            cmd = self.fw.update(t, cmd)
        self.pwm.append((t + self.cmd_delay, cmd))

    def step(self, t):
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        while self.pwm and self.pwm[0][0] <= t:
            self.cmd = self.pwm.popleft()[1]
        e = self.cmd + self.load * self.sag - self.q  # loaded servo settles at cmd + sag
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
        p("max_speed_joint", [0.0, 0.0, 0.0, 0.0])      # rad/s per joint, 0 = max_speed (module doc)
        p("deadband_deg_joint", [0.0, 0.0, 0.0, 0.0])   # deg per joint, 0 = deadband_deg
        p("firmware", "none")      # none | covip_old | covip_new (module doc)
        p("sag", "none")           # none | covip (module doc)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.cfg = {n: g(n) for n in ("max_speed", "deadband_deg", "cmd_delay", "pwm_rate", "rate", "gz_gain",
                                      "gz_rate", "track_gain", "lead", "max_speed_joint", "deadband_deg_joint",
                                      "firmware", "sag")}
        if self.cfg["firmware"] not in FIRMWARES or self.cfg["sag"] not in SAG_DEG:
            raise ValueError(f"firmware {self.cfg['firmware']} / sag {self.cfg['sag']}")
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
        self.get_logger().info(f"servo model {self.cfg}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_js(self, m):
        q = dict(zip(m.name, m.position))
        if all(j in q for j in ARM_JOINTS):
            self.q_meas = np.array([q[j] for j in ARM_JOINTS])
            if self.bank is not None and "Revolute_Joint_Active" in q:
                self.bank.load = 1.0 if q["Revolute_Joint_Active"] >= SAG_GRIP_RAD else 0.0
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
                self.bank = ServoBank(self.q_meas, per_joint(4, c["max_speed"], c["max_speed_joint"]),
                                      per_joint(4, c["deadband_deg"], c["deadband_deg_joint"]), c["cmd_delay"],
                                      c["firmware"], SAG_DEG[c["sag"]])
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

"""Arm joint response test (Phase 7, P7-0): steps and streamed references on the arm controller, in hover.

Runs next to `mission cycle` (sim.launch.py mode:=idle): waits until the arm is unlocked (drone airborne), then
from the pose the arm holds (home):
  1. steps: J2, J3, J1 by 2, 10 and 60 deg (one point goal, 20 ms) through /arm_controller/follow_joint_trajectory,
     hold, back, hold
  2. ramp: J2 0.6 rad at 0.8 rad/s (task_manager's joint speed) as one multi point goal (the round 1-3 pipeline)
  3. streamed: J2 ramp at 0.8 rad/s and sines 0.2 rad at 0.5 / 1 Hz on /arm_controller/joint_trajectory, one point
     2 periods ahead at 50 Hz (as arm_servo)
and writes the reference and /joint_states (sim time) to --out (JSON) for analyze_p70.py (indi_sim).
The interfaces are the same with the MG996R servo model (servo_model), so the test runs unchanged on both.
"""

import argparse
import json
import math
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from aerial_manip_sim.scenarios import ARM_JOINTS

LATCHED = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
STEPS_DEG = (2.0, 10.0, 60.0)
# step direction per joint from home (away from the landing gear / body: J2 forward, J3 opening, J1 to the left)
STEP_JOINTS = (("Revolute_Joint_2", -1.0), ("Revolute_Joint_3", 1.0), ("Revolute_Joint_1", 1.0))


def duration(s):
    return Duration(sec=int(s), nanosec=int((s - int(s)) * 1e9))


class StepTest(Node):
    def __init__(self):
        super().__init__("joint_step_test", parameter_overrides=[rclpy.parameter.Parameter(
            "use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        self.q, self.unlocked = {}, False
        self.js, self.ref, self.segments, self.model = [], [], [], []
        self.create_subscription(JointState, "/joint_states", self.on_js, 50)
        # servo_model (arm_actuator:=servo): the modelled servo shafts, to separate the model from the gz tracking
        self.create_subscription(JointState, "/servo_model/state", lambda m: self.model.append(
            [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9] + list(m.position)), 50)
        self.create_subscription(Bool, "/manip/arm_unlocked", lambda m: setattr(self, "unlocked", m.data), LATCHED)
        self.ac = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self.pub = self.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_js(self, m):
        self.q.update(zip(m.name, m.position))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.js.append([t] + [self.q.get(j, math.nan) for j in ARM_JOINTS])

    def spin_for(self, s):
        t_end = self.now() + s
        while rclpy.ok() and self.now() < t_end:
            rclpy.spin_once(self, timeout_sec=0.005)

    def wait(self, cond, timeout, what):
        t_end = time.monotonic() + timeout
        while rclpy.ok() and not cond():
            if time.monotonic() > t_end:
                raise RuntimeError(f"timeout waiting for {what}")
            rclpy.spin_once(self, timeout_sec=0.05)

    def goal(self, times, points, label):
        """one FollowJointTrajectory goal; the reference (start + points, linear) goes to self.ref"""
        traj = JointTrajectory(joint_names=list(ARM_JOINTS))
        for t, p in zip(times, points):
            traj.points.append(JointTrajectoryPoint(positions=[float(v) for v in p], time_from_start=duration(t)))
        t0 = self.now()
        fut = self.ac.send_goal_async(FollowJointTrajectory.Goal(trajectory=traj))
        self.wait(fut.done, 10, "goal acceptance")
        start = [self.q[j] for j in ARM_JOINTS]
        self.ref += [[t0] + start] + [[t0 + t] + list(p) for t, p in zip(times, points)]
        self.segments.append({"kind": "goal", "label": label, "t0": t0, "t1": t0 + times[-1]})
        res = fut.result().get_result_async()
        self.wait(res.done, times[-1] + 30, "goal result")

    def stream(self, fn, length, label, dt=0.02):
        """fn(t from start) -> joint vector, one point 2 periods ahead every dt (arm_servo's interface)"""
        t0 = self.now()
        self.segments.append({"kind": "stream", "label": label, "t0": t0, "t1": t0 + length})
        nxt = t0
        while rclpy.ok() and self.now() < t0 + length:
            t = self.now()
            if t >= nxt:
                q = fn(t - t0)
                msg = JointTrajectory(joint_names=list(ARM_JOINTS))
                msg.points.append(JointTrajectoryPoint(positions=[float(v) for v in q],
                                                       time_from_start=duration(2 * dt)))
                self.pub.publish(msg)
                self.ref.append([t] + [float(v) for v in q])
                nxt += dt
            rclpy.spin_once(self, timeout_sec=0.002)

    def run(self, hold):
        self.wait(lambda: self.ac.wait_for_server(timeout_sec=0.1), 300, "arm controller")
        self.wait(lambda: self.unlocked, 600, "arm unlocked (drone airborne)")
        self.spin_for(3.0)
        base = [self.q[j] for j in ARM_JOINTS]
        self.get_logger().info(f"base pose {[round(v, 3) for v in base]}")
        for j, sign in STEP_JOINTS:
            i = ARM_JOINTS.index(j)
            for a in STEPS_DEG:
                p = list(base)
                p[i] += sign * math.radians(a)
                self.goal([0.02], [p], f"step {j} {a:g} deg")
                self.spin_for(hold)
                self.goal([0.02], [base], f"step back {j} {a:g} deg")
                self.spin_for(hold)
        i2 = ARM_JOINTS.index("Revolute_Joint_2")
        p = list(base)
        p[i2] -= 0.6
        n = 10
        self.goal([0.75 * (k + 1) / n for k in range(n)],
                  [[b + (pv - b) * (k + 1) / n for b, pv in zip(base, p)] for k in range(n)], "ramp goal J2 0.8 rad/s")
        self.spin_for(hold)
        self.goal([0.75], [base], "ramp goal back")
        self.spin_for(hold)

        def ramp(t):
            q = list(base)
            q[i2] -= min(0.8 * t, 0.6)
            return q
        self.stream(ramp, 0.75 + hold, "stream ramp J2 0.8 rad/s")
        self.goal([0.75], [base], "stream ramp back")
        self.spin_for(hold)
        for f in (0.5, 1.0):
            def sine(t, f=f):
                q = list(base)
                q[i2] -= 0.3 + 0.2 * math.sin(2 * math.pi * f * t)
                return q
            self.goal([0.5], [sine(0.0)], f"to sine start {f:g} Hz")
            self.spin_for(1.0)
            self.stream(sine, 6.0, f"stream sine J2 0.2 rad {f:g} Hz")
            self.spin_for(hold)
        self.goal([0.75], [base], "back to base")
        self.spin_for(hold)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold", type=float, default=2.0, help="s after each step")
    args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = StepTest()
    err = None
    try:
        node.run(args.hold)
    except RuntimeError as e:
        err = str(e)
        node.get_logger().error(err)
    json.dump({"joints": list(ARM_JOINTS), "js": node.js, "ref": node.ref, "model": node.model,
               "segments": node.segments, "error": err}, open(args.out, "w"))
    node.get_logger().info(f"wrote {args.out}")
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(1 if err else 0)

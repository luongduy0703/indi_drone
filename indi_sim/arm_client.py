"""ROS 2 client of the f450_arm manipulator for the flight scripts (rclpy spun in a background thread).

Commands the arm through the arm project's own interface (arm_controller FollowJointTrajectory action), reads
/joint_states and records events with the simulation time (/clock, = PX4 / ULog time: gz_bridge sets the PX4
clock from the Gazebo clock), so the arm phases can be cut out of the ULog.
"""

import json
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

ARM_JOINTS = ["Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4"]
# poses [J1, J2, J3, J4] rad; home = rest pose on the drone (config/f450_arm.yaml arm.home)
POSES = {
    "home": [0.0, 0.523599, -1.570796, 0.0],
    "extended": [0.0, 1.570796, 0.0, 0.0],
}


class ArmClient:
    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("f450_arm_flight", parameter_overrides=[
            Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.positions = {}
        self.events = []
        self._lock = threading.Lock()
        self.node.create_subscription(JointState, "/joint_states", self._joint_states, 20)
        self._action = ActionClient(self.node, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def enable_indi(self):
        """/fmu/out/indi_status (osc_fault) and the indi_arm_model suspend hook (needs the uXRCE-DDS agent)"""
        from px4_msgs.msg import IndiStatus
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from std_msgs.msg import Bool
        self.osc_fault, self.osc_rms, self.indi_fault = False, 0.0, False
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

        def on_status(m):
            self.osc_fault, self.osc_rms, self.indi_fault = bool(m.osc_fault), float(m.osc_rms), bool(m.fault)
        self.node.create_subscription(IndiStatus, "/fmu/out/indi_status", on_status, qos)
        self._suspend = self.node.create_publisher(Bool, "/indi_arm_model/suspend", 10)
        self._Bool = Bool

    def suspend_jq(self, on):
        self._suspend.publish(self._Bool(data=bool(on)))
        self.event("jq_suspend", on=bool(on))

    def _joint_states(self, msg):
        with self._lock:
            self.positions.update(zip(msg.name, msg.position))

    def sim_time(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def event(self, name, **data):
        self.events.append({"t_sim": round(self.sim_time(), 4), "event": name, **data})

    def wait_ready(self, timeout=60.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self._action.server_is_ready() and all(j in self.positions for j in ARM_JOINTS) \
                    and self.sim_time() > 0:
                return
            time.sleep(0.2)
        raise RuntimeError("arm_controller / joint_states not available")

    def joint_error(self, pose):
        """max |q - pose| over the arm joints [rad]"""
        with self._lock:
            return max(abs(self.positions[j] - q) for j, q in zip(ARM_JOINTS, POSES[pose]))

    def move(self, pose, duration):
        """send a 2-point trajectory (current -> pose in 'duration' s), returns immediately"""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        p = JointTrajectoryPoint(positions=list(POSES[pose]), velocities=[0.0] * 4)
        p.time_from_start = Duration(sec=int(duration), nanosec=int((duration % 1) * 1e9))
        goal.trajectory.points = [p]
        self._action.send_goal_async(goal)
        self.event("move", pose=pose, duration=duration)

    def wait_at(self, pose, tol=0.03, timeout=10.0):
        """block until every arm joint is within tol [rad] of pose, returns the final error"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            err = self.joint_error(pose)
            if err < tol:
                self.event("at", pose=pose, err=round(err, 4))
                return err
            time.sleep(0.05)
        err = self.joint_error(pose)
        self.event("timeout", pose=pose, err=round(err, 4))
        return err

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.events, f, indent=1)

    def close(self):
        self._executor.shutdown()
        self.node.destroy_node()

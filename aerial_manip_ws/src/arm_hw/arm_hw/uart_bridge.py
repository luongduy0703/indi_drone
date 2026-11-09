"""arm_servo joint commands -> ESP32 UART (firmware/esp32_dualcore_controller), ADC feedback -> measured joints.

NOT RUN ON HARDWARE YET (2026-11-09). Real arm only; in the sim servo_model stands in for servos + firmware.

    ros2 run arm_hw uart_bridge --ros-args -p port:=/dev/ttyUSB0
    (port "" = dry run: no serial port, the lines that would be sent are counted and logged at debug level)

Chain: arm_servo publishes /servo/command (sensor_msgs/JointState, Revolute_Joint_1..4 [rad], 50 Hz while it works)
-> each message becomes one line "SET d1 d2 d3 d4 [dG]" with servo degrees d = sign * deg(q) + offset (CoVip
convention: offset 90 for J1-J4, gripper deg(q) with offset 0), 2 decimals (the firmware converts to us, ~0.1 deg
per us); the gripper value is added once a gripper goal arrived.
Gripper: FollowJointTrajectory action /gripper_controller/follow_joint_trajectory (task_manager's client, served by
gz_ros2_control in the sim): the last point's Revolute_Joint_Active is the target, the goal succeeds after its
time_from_start plus the travel at the firmware's gripper speed limit (no gripper sensor).
Watchdog: no /servo/command for > watchdog_s (0.2 s) after the first one -> "HOLD" once (the firmware stops its
ramp where it is; it would otherwise keep driving to the last target); the next command resumes. A missing
/servo/command stream while arm_servo is idle (arm at rest) triggers it too, harmlessly.
Feedback: each "FB ..." line -> /arm_hw/joint_states (JointState, J1-J4 measured from the ADC [rad], inverse of the
command mapping; stamp = receive time) and /arm_hw/status (std_msgs/String JSON: adc_mv, t_ms, n_cmd, n_sent, hold,
fb_age). Startup: "VMAX <vmax_dps> ..." and "FBHZ <fb_hz>".
"""
import json
import math
import threading
import time

ARM_JOINTS = ["Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4"]
GRIPPER_JOINT = "Revolute_Joint_Active"


class BridgeCore:
    """ROS- and serial-free part (unit tested): mapping, line formats, watchdog"""

    def __init__(self, sign=(1, 1, 1, 1), offset_deg=(90, 90, 90, 90), grip_sign=1.0, grip_offset_deg=0.0,
                 watchdog_s=0.2):
        self.sign = [float(s) for s in sign]
        self.offset = [float(o) for o in offset_deg]
        self.grip_sign, self.grip_offset = float(grip_sign), float(grip_offset_deg)
        self.watchdog_s = watchdog_s
        self.grip = None        # gripper target [rad], None until a gripper goal
        self.q_last = None
        self.t_last = None      # time of the last arm command
        self.hold = False       # HOLD sent, waiting for the next command

    def to_servo_deg(self, q):
        return [s * math.degrees(v) + o for s, v, o in zip(self.sign, q, self.offset)]

    def to_joint_rad(self, deg):
        return [math.radians((d - o) / s) for s, d, o in zip(self.sign, deg, self.offset)]

    def grip_deg(self, q):
        return self.grip_sign * math.degrees(q) + self.grip_offset

    def set_line(self, q4):
        d = self.to_servo_deg(q4)
        if any(not 0.0 <= v <= 180.0 for v in d):
            raise ValueError(f"servo angle out of 0..180 deg: {d}")
        s = "SET " + " ".join(f"{v:.2f}" for v in d)
        if self.grip is not None:
            s += f" {min(max(self.grip_deg(self.grip), 0.0), 180.0):.2f}"
        return s

    def command(self, t, q4):
        """an arm command at time t -> the line to send"""
        self.q_last, self.t_last, self.hold = list(q4), t, False
        return self.set_line(q4)

    def gripper(self, q):
        """new gripper target -> the line to send (needs an arm command first: SET carries all joints)"""
        self.grip = float(q)
        return self.set_line(self.q_last) if self.q_last is not None and not self.hold else None

    def tick(self, t):
        """watchdog: 'HOLD' once when the commands stopped for more than watchdog_s"""
        if self.t_last is not None and not self.hold and t - self.t_last > self.watchdog_s:
            self.hold = True
            return "HOLD"
        return None

    def parse(self, line):
        """'FB d1 d2 d3 d4 dG | ADC m1..m4 | T ms n [| CMD ...]' -> dict, None for other lines"""
        if not line.startswith("FB "):
            return None
        seg = [s.split() for s in line.split("|")]
        try:
            deg = [float(v) for v in seg[0][1:5]]
            out = {"q": self.to_joint_rad(deg), "deg": deg, "grip_deg": float(seg[0][5])}
            for s in seg[1:]:
                if s and s[0] == "ADC":
                    out["adc_mv"] = [int(v) for v in s[1:5]]
                elif s and s[0] == "T":
                    out["t_ms"], out["n_cmd"] = int(s[1]), int(s[2])
                elif s and s[0] == "CMD":
                    out["cmd_us"] = [int(v) for v in s[1:]]
        except (ValueError, IndexError):
            return None
        return out


def main():
    import rclpy
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    class UartBridge(Node):
        def __init__(self):
            super().__init__("arm_uart_bridge")
            p = self.declare_parameter
            p("port", "")                       # "" = dry run
            p("baud", 115200)
            p("cmd_topic", "/servo/command")
            p("watchdog_s", 0.2)
            p("vmax_dps", 150.0)                # firmware ceiling, J1-J4 (the arm limit is arm_servo's)
            p("vmax_grip_dps", 100.0)
            p("fb_hz", 100)
            p("joint_sign", [1.0, 1.0, 1.0, 1.0])
            p("joint_offset_deg", [90.0, 90.0, 90.0, 90.0])
            p("grip_sign", 1.0)
            p("grip_offset_deg", 0.0)
            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.core = BridgeCore(g("joint_sign"), g("joint_offset_deg"), g("grip_sign"), g("grip_offset_deg"),
                                   g("watchdog_s"))
            self.vmax_grip = g("vmax_grip_dps")
            self.lock = threading.Lock()
            self.n_sent, self.last_fb = 0, None
            self.ser = None
            if g("port"):
                import serial
                self.ser = serial.Serial(g("port"), g("baud"), timeout=0.05)
                threading.Thread(target=self.reader, daemon=True).start()
            else:
                self.get_logger().warn("dry run (port empty): nothing is sent")
            v = g("vmax_dps")
            self.send(f"VMAX {v:g} {v:g} {v:g} {v:g} {self.vmax_grip:g}")
            self.send(f"FBHZ {int(g('fb_hz'))}")
            cb = ReentrantCallbackGroup()
            self.pub_js = self.create_publisher(JointState, "/arm_hw/joint_states", 50)
            self.pub_status = self.create_publisher(String, "/arm_hw/status", 10)
            self.create_subscription(JointState, g("cmd_topic"), self.on_cmd, 50, callback_group=cb)
            self.create_timer(0.02, self.on_timer, callback_group=cb)
            ActionServer(self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory",
                         self.grip_execute, goal_callback=lambda g: GoalResponse.ACCEPT,
                         cancel_callback=lambda g: CancelResponse.ACCEPT, callback_group=cb)

        def send(self, line):
            with self.lock:
                self.n_sent += 1
                if self.ser is not None:
                    self.ser.write((line + "\n").encode("ascii"))
                else:
                    self.get_logger().debug(f"dry run: {line}")

        def on_cmd(self, m):
            pos = dict(zip(m.name, m.position))
            if not all(j in pos for j in ARM_JOINTS):
                return
            try:
                self.send(self.core.command(time.monotonic(), [pos[j] for j in ARM_JOINTS]))
            except ValueError as e:
                self.get_logger().error(str(e), throttle_duration_sec=1.0)

        def on_timer(self):
            line = self.core.tick(time.monotonic())
            if line:
                self.send(line)
                self.get_logger().warn(f"no {self.get_parameter('cmd_topic').value} for > "
                                       f"{self.core.watchdog_s} s: HOLD")
            fb_age = None if self.last_fb is None else round(time.monotonic() - self.last_fb[0], 3)
            st = {"n_sent": self.n_sent, "hold": self.core.hold, "fb_age": fb_age}
            if self.last_fb is not None:
                st.update({k: self.last_fb[1].get(k) for k in ("adc_mv", "t_ms", "n_cmd", "cmd_us")})
            self.pub_status.publish(String(data=json.dumps(st)))

        def reader(self):
            while rclpy.ok():
                raw = self.ser.readline()
                if not raw:
                    continue
                line = raw.decode("ascii", errors="ignore").strip()
                fb = self.core.parse(line)
                if fb is None:
                    if line.startswith("ERR"):
                        self.get_logger().error(f"firmware: {line}")
                    continue
                self.last_fb = (time.monotonic(), fb)
                js = JointState(name=ARM_JOINTS, position=fb["q"])
                js.header.stamp = self.get_clock().now().to_msg()
                self.pub_js.publish(js)

        def grip_execute(self, goal):
            traj = goal.request.trajectory
            if GRIPPER_JOINT not in traj.joint_names or not traj.points:
                goal.abort()
                return FollowJointTrajectory.Result(error_code=FollowJointTrajectory.Result.INVALID_JOINTS)
            k = traj.joint_names.index(GRIPPER_JOINT)
            q = traj.points[-1].positions[k]
            last = traj.points[-1].time_from_start
            prev = self.core.grip if self.core.grip is not None else q
            line = self.core.gripper(q)
            if line:
                self.send(line)
            else:
                self.get_logger().warn("gripper goal before any arm command: sent with the next arm command")
            time.sleep(last.sec + last.nanosec * 1e-9 + abs(math.degrees(q - prev)) / self.vmax_grip)
            goal.succeed()
            return FollowJointTrajectory.Result(error_code=FollowJointTrajectory.Result.SUCCESSFUL)

    import signal

    def on_term(*_):  # SIGTERM (systemd, timeout) like Ctrl-C: HOLD on the way out
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    rclpy.init()
    node = UartBridge()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.send("HOLD")
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

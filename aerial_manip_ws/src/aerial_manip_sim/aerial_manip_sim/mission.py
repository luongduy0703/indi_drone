"""mission: scripted test flights through offboard_bridge / arm_motion (stands in for the "mighty" planner).

    ros2 run aerial_manip_sim mission cycle  [--hover 20]          takeoff from the stand, hover, land on it
    ros2 run aerial_manip_sim mission script [--scenario reach_slow]  ... + one arm_motion scenario in the hover
    ros2 run aerial_manip_sim mission pick   [--ball X Y]          fly to the table, move the ball off the home point
                                                                   (Gazebo set_pose), wait for task_manager to put it
                                                                   back, fly back, land on the stand
    ros2 run aerial_manip_sim mission hover_table [--hover 30]     (mode:=pipeline) fly to the pick position over the
                                                                   table, hover with the arm at rest, fly back, land
    ros2 run aerial_manip_sim mission dropout                       hover, offboard stream stopped 2 s (failsafe test,
                                                                   sim_test_services), ~/hold if PX4 stays out of
                                                                   offboard, land
    ros2 run aerial_manip_sim mission homing_fail                   (mode:=script) arm out, arm_motion killed, land
                                                                   request: the bridge must hover (HOMING_FAILED);
                                                                   ends with the drone hovering (stop the sim)
    ros2 run aerial_manip_sim mission flip [--motor 1]              hover, one motor failed in Gazebo (MotorFailureSystem):
                                                                   the drone flips, PX4's failure detector must
                                                                   terminate (motors off); ends on the floor
    ros2 run aerial_manip_sim mission floor                         (mode:=script) SITL: hover 1 m beside the stand, then
                                                                   setpoints 5 cm into the floor, moving away 1 m: the
                                                                   drone drags on the floor (round 4 slide, run 005842);
                                                                   offboard_bridge's ground monitor must disarm it
    ros2 run aerial_manip_sim mission refuse --indi                 takeoff check test: MC_RATE_MODE reset to 0 behind
                                                                   the bridge (px4-param) and INDI made unavailable
                                                                   (CA_ROTOR_COUNT 0): both takeoffs must be refused;
                                                                   parameters restored, then a normal cycle
    [--indi | --pid]  MC_RATE_MODE through offboard_bridge before the takeoff
    [--ev-drop S --ev-drop-at hover|work]  (nav:=ev, P7-1 decision 2b) fake_mocap stops for S s: hover_table 5 s into
                                           the hover (arm at home), pick 1 s after task_manager starts RETURNING
                                           (arm moving to the object); event ev_drop. offboard_bridge's EV loss
                                           handler (P7-1 decision 1) takes over when it detects the loss: the
                                           hover / pick stops (event ev_loss); EV back (bridge FOLLOW): fly over the
                                           stand and land on it (event ev_recovered); no EV: the bridge's slow descent
                                           and disarm (event ev_loss_landed, not on the stand)
    ros2 run aerial_manip_sim mission gear_touch [--arm home|extended]  (SIM ONLY test, P7-1 2026-10-29: gear_ext > 0,
                                                   world:=pick, monitor_log_only:=true) at the work position over the
                                                   table, the height setpoint goes down at --touch-speed until the
                                                   landing gear touches (gz contact sensors /f450_arm/gear_contacts,
                                                   or an arm contact), is held there --touch-hold s, back up, land
    ros2 run aerial_manip_sim mission autotune --pid  (px4_params:=MC_AT_EN=1) hover, PX4 attitude autotune
                                                   (VEHICLE_CMD_DO_AUTOTUNE_ENABLE), land; MC_AT_APPLY 1 applies the
                                                   gains at the disarm; gains before / after in the summary
    ros2 run aerial_manip_sim mission disturb          hover, manipulator torque disturbances from the IndiDisturbance gz
                                                   plugin (Phase 5 manip_high: 0.74 N m roll / pitch, step 5 s and
                                                   sine 0.5 Hz 8 s), land; events in <out>.events.json (sim time,
                                                   indi_sim analyze_disturbance.py)
    [--ev-predrop S]  hover_table: an EV dropout of S s first (event ev_predrop); the bridge homes the arm and keeps it
                      home after the recovery; 10 s later the --ev-drop test with the arm already home
Prints a JSON summary (events with sim time) at the end; exit code 0 = landed on the stand.
Landed on the stand (landing_verdict): drone data only, stand_verdict.verdict (P7-1 decision 2026-10-29 item 2,
replaces the single-reading check of round 4 decision 3): attitude (land detector, disarmed, upright, never flipped)
decides alone; on the stand vs beside it from two votes, the median distance sensor reading (1 s before the takeoff,
1.5 s after the touchdown) against the known on / off stand readings and the estimate (xy from the stand, z vs the
takeoff); off the stand only when the votes with an opinion agree (the long gear's beam reads the wall top or the
floor beside the stand at random, 7 / 12 single-reading verdicts were right, 12 / 12 now).
"""

import argparse
import collections
import json
import math
import re
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from px4_msgs.msg import (DistanceSensor, IndiStatus, TrajectorySetpoint, VehicleAttitude, VehicleLandDetected, VehicleLocalPosition,
                          VehicleCommand, VehicleStatus)
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from aerial_manip_sim.px4_topics import px4_topic
from aerial_manip_sim.stand_verdict import median, verdict

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
NAN = float("nan")


class EvLost(Exception):
    """offboard_bridge's EV loss handler took over (state EV_LOSS)"""


class Mission(Node):
    def __init__(self):
        super().__init__("mission", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.state = ""
        self.task_state = ""
        self.pos = None
        self.stand = None
        self.events = []
        self.create_subscription(String, "/manip/state", self._on_state, LATCHED)
        self.create_subscription(String, "/task/state", self._on_task, 10)
        self.create_subscription(String, "/arm/events", lambda m: self.events.append(json.loads(m.data)), 50)
        self.create_subscription(VehicleLocalPosition, px4_topic(VehicleLocalPosition, "/fmu/out/vehicle_local_position"),
                                 lambda m: setattr(self, "pos", m), PX4_QOS)
        self.indi = None
        self.create_subscription(IndiStatus, px4_topic(IndiStatus, "/fmu/out/indi_status"),
                                 self._on_indi, PX4_QOS)
        self.nav_state = None
        self.armed = False
        # landing verdict from what the drone itself knows (land detector, attitude, estimate), no ground truth
        self.tilt, self.max_tilt, self.land_detected = 0.0, 0.0, None
        self.create_subscription(VehicleAttitude, px4_topic(VehicleAttitude, "/fmu/out/vehicle_attitude"),
                                 self._on_att, PX4_QOS)
        self.create_subscription(VehicleLandDetected, px4_topic(VehicleLandDetected, "/fmu/out/vehicle_land_detected"),
                                 lambda m: setattr(self, "land_detected", m.landed), PX4_QOS)
        self.create_subscription(VehicleStatus, px4_topic(VehicleStatus, "/fmu/out/vehicle_status"), self._on_status,
                                 PX4_QOS)
        self.create_subscription(PoseStamped, "/manip/stand", lambda m: setattr(self, "stand", m), LATCHED)
        self.range, self.range_stand = None, None  # distance sensor now, on the stand before the takeoff (median)
        self.range_hist = collections.deque(maxlen=400)  # (sim time, reading)
        self.create_subscription(DistanceSensor, px4_topic(DistanceSensor, "/fmu/out/distance_sensor"),
                                 self._on_range, PX4_QOS)
        self.origin = None  # PX4 local NED of the takeoff point (offboard_bridge ~/local_origin, set at ~/takeoff)
        self.create_subscription(PointStamped, "/offboard_bridge/local_origin",
                                 lambda m: setattr(self, "origin", (m.point.x, m.point.y, m.point.z)), LATCHED)
        self.pub_sp = self.create_publisher(TrajectorySetpoint, "/manip/setpoint", 10)
        self.contacts = {"gear": [], "arm": []}  # (sim time, [collision names touched]) from the gz contact sensors
        try:
            from ros_gz_interfaces.msg import Contacts

            def on_contacts(kind):
                return lambda m: self.contacts[kind].append((self.now(), sorted(
                    {f"{c.collision1.name.split('::')[-1]}|{c.collision2.name.split('::')[0]}" for c in m.contacts})))
            self.create_subscription(Contacts, "/f450_arm/gear_contacts", on_contacts("gear"), 50)
            self.create_subscription(Contacts, "/f450_arm/arm_contacts", on_contacts("arm"), 50)
        except ImportError:
            pass
        self.px4_sp = None  # what the bridge sends to PX4
        self.create_subscription(TrajectorySetpoint, px4_topic(TrajectorySetpoint, "/fmu/in/trajectory_setpoint"),
                                 lambda m: setattr(self, "px4_sp", m), PX4_QOS)  # the bridge publishes best effort

    def _on_state(self, m):
        if m.data != self.state:
            self.log(f"bridge: {m.data}")
            self.event("bridge_state", state=m.data)
        self.state = m.data

    def _on_indi(self, m):
        self.indi, self.t_indi = m, time.time()

    def _on_att(self, m):
        w, x, y, _ = m.q
        self.tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        if self.armed:
            self.max_tilt = max(self.max_tilt, self.tilt)

    def _on_status(self, m):
        self.armed = m.arming_state == VehicleStatus.ARMING_STATE_ARMED
        if m.nav_state != self.nav_state:
            self.log(f"PX4 nav_state {m.nav_state} (failsafe {m.failsafe})")
            self.event("nav_state", nav_state=int(m.nav_state), failsafe=bool(m.failsafe))
        self.nav_state = m.nav_state

    def _on_task(self, m):
        if m.data != self.task_state:
            self.log(f"task_manager: {m.data}")
            self.event("task_state", state=m.data)
        self.task_state = m.data

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def log(self, text):
        print(f"[{time.strftime('%H:%M:%S')} | sim {self.now():7.2f}] {text}", flush=True)

    def event(self, kind, **info):
        self.events.append({"t": round(self.now(), 3), "event": kind, **info})

    def spin_for(self, seconds, every=None):
        t_end = time.time() + seconds
        while time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if every:
                every()

    def wait(self, cond, timeout, what, every=None):
        t_end = time.time() + timeout
        while not cond():
            if time.time() > t_end:
                raise TimeoutError(f"timeout waiting for {what} (bridge {self.state}, task {self.task_state})")
            rclpy.spin_once(self, timeout_sec=0.05)
            if every:
                every()

    def call(self, srv_type, name, req=None, timeout=10.0):
        cli = self.create_client(srv_type, name)
        if not cli.wait_for_service(timeout_sec=timeout):
            raise TimeoutError(f"service {name} not available")
        fut = cli.call_async(req or srv_type.Request())
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        res = fut.result()
        self.log(f"{name}: {getattr(res, 'message', '')}")
        self.event("service", name=name, ok=bool(getattr(res, "success", True)))
        if res is None or not getattr(res, "success", True):
            raise RuntimeError(f"{name} failed: {getattr(res, 'message', '')}")
        return res

    # ------------------------------------------------------------------ flight pieces
    def setup(self, rate_mode):
        self.wait(lambda: self.pos is not None and self.stand is not None and self.state.startswith("IDLE"), 180,
                  "PX4 position, stand pose and offboard_bridge")
        self.wait(lambda: self.pos.xy_valid and self.pos.z_valid, 120, "position estimate")
        if rate_mode is not None:
            self.call(SetBool, "/offboard_bridge/set_indi", SetBool.Request(data=rate_mode == 1))
            self.wait(lambda: self.indi is not None and self.indi.mode_requested == rate_mode, 20,
                      f"indi_status.mode_requested == {rate_mode}")
        self.event("rate_mode", value=rate_mode)
        self.spin_for(1.0)
        self.range_stand = self.range_median(1.0)
        self.event("range_on_stand", range=self.range_stand)

    def takeoff(self):
        for attempt in range(30):
            try:
                self.call(Trigger, "/offboard_bridge/takeoff")
                break
            except RuntimeError:
                if attempt == 29:
                    raise
                self.spin_for(2.0)
        self.wait(lambda: self.state.startswith("FOLLOW"), 60, "takeoff")
        self.wait(lambda: self.state == "FOLLOW / AIRBORNE", 30, "arm unlock")
        self.event("airborne")
        self.settle_z()

    def settle_z(self, tol=0.03, hold=2.0, timeout=30.0):
        """the bridge switches to FOLLOW 0.1 m short of the hover height; wait for |z - setpoint| < tol for hold sim s
        (estimate) so the arm scenarios start from a settled hover"""
        t_in = [None]

        def settled():
            if self.px4_sp is None or math.isnan(self.px4_sp.position[2]):
                return False
            if abs(self.pos.z - self.px4_sp.position[2]) > tol:
                t_in[0] = None
                return False
            t_in[0] = t_in[0] or self.now()
            return self.now() - t_in[0] >= hold
        try:
            self.wait(settled, timeout, "altitude settled")
            self.event("hover_settled")
        except TimeoutError as e:
            self.log(f"{e}: going on")
            self.event("hover_not_settled")

    def land(self):
        self.call(Trigger, "/offboard_bridge/land")
        self.wait(lambda: self.state.startswith("IDLE") or "ABORTED" in self.state or "HOMING_FAILED" in self.state,
                  240, "landing")
        self.event("landed" if self.state.startswith("IDLE") else
                   "arm_homing_failed" if "HOMING_FAILED" in self.state else "landing_aborted")
        if not self.state.startswith("IDLE"):
            return False
        self.spin_for(2.0)  # disarm after the touchdown
        return self.landing_verdict()["on_stand"]

    def _on_range(self, m):
        self.range = float(m.current_distance) if math.isfinite(m.current_distance) else None
        self.range_hist.append((self.now(), self.range))

    def range_median(self, window):
        t = self.now()
        return median([r for tr, r in self.range_hist if t - tr <= window])

    def landing_verdict(self, flip_deg=60.0, upright_deg=10.0):
        """landed on the stand, judged with the drone's own data only (module doc, stand_verdict): attitude (land
        detector, disarmed, upright now, never tilted beyond flip_deg (FD_FAIL_R / P), no flight termination) and the
        location votes (median distance sensor, estimate)"""
        sp = self.stand.pose.position
        o = self.origin or (0.0, 0.0, 0.0)
        err = math.hypot(self.pos.x - o[0], self.pos.y - o[1])  # stand centre = takeoff point (spawned on it)
        terminated = any(e.get("event") == "nav_state" and e.get("nav_state") == VehicleStatus.NAVIGATION_STATE_TERMINATION
                         for e in self.events)
        dz = self.pos.z - o[2] if self.origin is not None else None  # + = lower than the takeoff point
        r_med = self.range_median(1.5)
        v = {"land_detected": bool(self.land_detected), "disarmed": not self.armed, "tilt_deg": round(self.tilt, 1),
             "max_tilt_deg": round(self.max_tilt, 1), "terminated": terminated, "est_xy_from_stand": round(err, 4),
             "est_dz": None if dz is None else round(dz, 4), "range": self.range, "range_median": r_med,
             "range_on_stand": self.range_stand}
        v.update(verdict(v["land_detected"], v["disarmed"], self.tilt, self.max_tilt, terminated, r_med,
                         self.range_stand, sp.z, err if self.origin is not None else None, dz, flip_deg, upright_deg))
        self.event("landing_verdict", **v)
        self.log(f"landing verdict (drone data only): {v} (stand pad at {sp.z:.3f} m)")
        return v

    def track_deviation(self, p0):
        """max |estimate - p0| (xy, z) while spinning"""
        dev = {"xy": 0.0, "z": 0.0}

        def upd():
            dev["xy"] = max(dev["xy"], math.hypot(self.pos.x - p0[0], self.pos.y - p0[1]))
            dev["z"] = max(dev["z"], abs(self.pos.z - p0[2]))
        return dev, upd

    def fly_to(self, n, e, d, speed=0.3, settle=3.0):
        """straight line at `speed`, setpoints at 20 Hz through /manip/setpoint, then hold `settle` s there"""
        p0 = (self.pos.x, self.pos.y, self.pos.z)
        dist = math.dist(p0, (n, e, d))
        t0 = time.time()
        dur = dist / speed

        def send():
            s = min(1.0, (time.time() - t0) / dur) if dur > 0 else 1.0
            sp = TrajectorySetpoint()
            sp.position = [p0[0] + (n - p0[0]) * s, p0[1] + (e - p0[1]) * s, p0[2] + (d - p0[2]) * s]
            sp.velocity = [NAN] * 3
            sp.acceleration = [NAN] * 3
            sp.yaw = NAN
            sp.yawspeed = NAN
            self.pub_sp.publish(sp)
        self.spin_for(dur + settle, every=send)
        self._hold = send
        return send

    def hover_up(self):
        """work height above the table frame's hover: arm_motion's task_base_offset (launch hover_up)"""
        from rcl_interfaces.srv import GetParameters

        from aerial_manip_sim.arm_motion import TASK_BASE_OFFSET
        res = self.call(GetParameters, "/arm_motion/get_parameters", GetParameters.Request(names=["task_base_offset"]))
        off = list(res.values[0].double_array_value)
        self.event("task_base_offset", value=off)
        return off[2] - TASK_BASE_OFFSET[2]

    def to_table(self):
        """fly to the working position over the table (mode pipeline world), hold there; -> (world info, hold)"""
        info = json.load(open(f"{__import__('os').path.expanduser('~')}/INDI_drone/indi_sim/gz/worlds/"
                              "indi_pick_place.json"))
        hx, hy, hh = info["hover"]
        up = self.hover_up()
        hh += up
        info["work_height"] = self.work_height = hh
        n, e, d = self.world_to_ned(hx, hy, hh + 0.1)  # approach 0.1 m higher (arm over the table edge)
        self.log(f"to the table: NED ({n:+.2f}, {e:+.2f}, {d:+.2f}), work height {hh:.3f} m (+{up:.3f})")
        self.fly_to(n, e, d)
        hold = self.fly_to(*self.world_to_ned(hx, hy, hh), speed=0.1, settle=5.0)
        self.event("over_table")
        return info, hold

    def guard(self, every):
        """every() for spin_for / wait that stops on an EV loss (EvLost)"""
        def f():
            every()
            if self.state.startswith("EV_LOSS"):
                raise EvLost(self.state)
        return f

    def after_ev_loss(self):
        """EV back: fly over the stand and land on it -> landed on the stand; no EV: the bridge descends and
        disarms -> False"""
        self.event("ev_loss", state=self.state)
        self.log(f"EV loss handler took over ({self.state})")
        self.wait(lambda: self.state.startswith("FOLLOW") or self.state.startswith("EV_LANDED")
                  or not self.armed, 60, "EV loss outcome")
        if not self.state.startswith("FOLLOW"):
            self.event("ev_loss_landed", state=self.state)
            self.spin_for(3.0)
            return False
        self.event("ev_recovered")
        self.spin_for(1.0)
        n, e, d = self.world_to_ned(self.stand.pose.position.x, self.stand.pose.position.y, self.work_height + 0.1)
        self.fly_to(n, e, d, settle=2.0)
        return self.land()

    def ev_drop(self, seconds, kind="ev_drop"):
        """fake_mocap: no external vision for seconds (SIM ONLY)"""
        req = SetParameters.Request(parameters=[Parameter("dropout", value=float(seconds)).to_parameter_msg()])
        self.call(SetParameters, "/fake_mocap/set_parameters", req)
        self.event(kind, seconds=float(seconds))
        self.log(f"EV dropout {seconds:.1f} s")

    def world_to_ned(self, x, y, h):
        """world ENU point, height above the floor -> PX4 local NED (the spawn point on the stand is the takeoff
        point, at offboard_bridge's local origin)"""
        sp = self.stand.pose.position
        o = self.origin or (0.0, 0.0, 0.0)
        return o[0] + y - sp.y, o[1] + x - sp.x, o[2] - (h - sp.z)


GAINS = ["MC_ROLLRATE_K", "MC_ROLLRATE_P", "MC_ROLLRATE_I", "MC_ROLLRATE_D", "MC_ROLL_P", "MC_PITCHRATE_K",
         "MC_PITCHRATE_P", "MC_PITCHRATE_I", "MC_PITCHRATE_D", "MC_PITCH_P", "MC_YAWRATE_K", "MC_YAWRATE_P",
         "MC_YAWRATE_I", "MC_YAWRATE_D", "MC_YAW_P"]
# Phase 5 manip_high (indi_sim phase5.py manipulator()): 0.5 kg x 0.15 m x g; (label, IndiDisturbance spec, gap s)
MANIP = 0.5 * 9.81 * 0.15
DISTURB = [(f"manip_high_{ax}_{kind}", dict(type=typ, torque_frd=tq, duration=dur, freq=f), gap)
           for ax, tq in (("roll", (MANIP, 0.0, 0.0)), ("pitch", (0.0, MANIP, 0.0)))
           for kind, typ, dur, f, gap in (("step", "pulse", 5.0, 0.0, 6.0), ("sin0.5", "sine", 8.0, 0.5, 6.0))]


def px4_shell(*cmd):
    bin_dir = f"{__import__('os').path.expanduser('~')}/INDI_drone/PX4-Autopilot/build/px4_sitl_default/bin"
    return subprocess.run([f"{bin_dir}/px4-{cmd[0]}", *cmd[1:]], capture_output=True, text=True, timeout=10).stdout


def px4_gains():
    out = {}
    for name in GAINS:
        m = re.search(rf"{name} \[[^\]]*\] : ([-0-9.e]+)", px4_shell("param", "show", name))
        out[name] = float(m.group(1)) if m else None
    return out


def px4_param(name, value):
    """set a parameter through the PX4 SITL shell (behind offboard_bridge's back)"""
    bin_dir = f"{__import__('os').path.expanduser('~')}/INDI_drone/PX4-Autopilot/build/px4_sitl_default/bin"
    out = subprocess.run([f"{bin_dir}/px4-param", "set", name, str(value)], capture_output=True, text=True, timeout=10)
    return out.returncode == 0


def gz_set_pose(world, name, x, y, z):
    req = f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}'
    out = subprocess.run(["gz", "service", "-s", f"/world/{world}/set_pose", "--reqtype", "gz.msgs.Pose",
                          "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", req],
                         capture_output=True, text=True)
    return "true" in out.stdout


def gz_get_xyz(name):
    """world position of a model (gz model -p), None if not found"""
    out = subprocess.run(["gz", "model", "-m", name, "-p"], capture_output=True, text=True, timeout=20).stdout
    m = re.search(r"Pose[^\n]*\n\s*\[([^\]]+)\]", out)
    return [float(v) for v in m.group(1).split()] if m else None


def world_to_table(T, x, y):
    """world xy -> table frame xy (T = table_pose x, y, z, yaw)"""
    c, s = math.cos(T[3]), math.sin(T[3])
    dx, dy = x - T[0], y - T[1]
    return c * dx + s * dy, -s * dx + c * dy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cycle", "script", "pick", "hover_table", "dropout", "homing_fail", "refuse",
                                     "flip", "floor", "gear_touch", "autotune", "disturb"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--indi", action="store_const", const=1, dest="rate_mode")
    g.add_argument("--pid", action="store_const", const=0, dest="rate_mode")
    ap.add_argument("--hover", type=float, default=10.0, help="s of hover (cycle, hover_table)")
    ap.add_argument("--scenario", default="reach_slow")
    ap.add_argument("--ball", type=float, nargs=2, default=[0.10, -0.05], help="table frame x y")
    ap.add_argument("--pick-timeout", type=float, default=240.0, help="s for all attempts (wall clock)")
    ap.add_argument("--motor", type=int, default=1, help="flip: motor failed in Gazebo (1-4)")
    ap.add_argument("--gz-model", default="f450_arm_0", help="flip: Gazebo model name")
    ap.add_argument("--out", help="write the JSON summary here")
    ap.add_argument("--ev-drop", type=float, default=0.0, help="s of EV dropout (nav:=ev, fake_mocap)")
    ap.add_argument("--arm", choices=["home", "extended"], default="home", help="gear_touch: arm pose")
    ap.add_argument("--touch-speed", type=float, default=0.02, help="gear_touch: setpoint descent [m/s]")
    ap.add_argument("--touch-press", type=float, default=0.0,
                    help="gear_touch: after the contact the setpoint goes on down this much [m] before the hold")
    ap.add_argument("--touch-hold", type=float, default=3.0, help="gear_touch: s held at the contact setpoint")
    ap.add_argument("--ev-predrop", type=float, default=0.0,
                    help="hover_table: s of a first EV dropout before the test one (the arm is home after it)")
    ap.add_argument("--ev-drop-at", choices=["hover", "work"], default="hover",
                    help="hover: hover_table, 5 s into the hover; work: pick, 1 s into RETURNING")
    args = ap.parse_args(sys.argv[1:] if len(sys.argv) > 1 else None)
    rclpy.init()
    m = Mission()
    summary = {"what": args.what, "rate_mode": args.rate_mode}
    ok = False
    try:
        m.setup(args.rate_mode)
        if args.what == "refuse":
            summary["refusals"] = []

            def expect_refusal(label, cond):
                m.wait(cond, 20, f"indi_status for {label}")
                m.spin_for(1.0)
                try:
                    m.call(Trigger, "/offboard_bridge/takeoff")
                    summary["refusals"].append({"case": label, "refused": False})
                except RuntimeError as e:
                    summary["refusals"].append({"case": label, "refused": True, "message": str(e)})
                m.spin_for(2.0)
                summary["refusals"][-1]["state_after"] = m.state
            m.spin_for(5.0)  # the bridge's PARAM_SET (asynchronous) must be done before changing it behind its back
            px4_param("MC_RATE_MODE", 0)  # INDI asked through the bridge, PID set behind its back
            expect_refusal("MC_RATE_MODE 0, INDI asked", lambda: m.indi.mode_requested == 0)
            px4_param("MC_RATE_MODE", 1)
            m.wait(lambda: m.indi.mode_requested == 1 and m.indi.mode == 1, 20, "INDI again")
            px4_param("CA_ROTOR_COUNT", 0)  # INDI geometry invalid -> PX4 runs PID, indi_status keeps coming, mode PID
            expect_refusal("INDI unavailable (CA_ROTOR_COUNT 0)", lambda: m.indi.mode == 0 and m.indi.mode_requested == 1
                           and time.time() - m.t_indi < 0.5)
            px4_param("CA_ROTOR_COUNT", 4)
            m.wait(lambda: m.indi.mode == 1, 20, "INDI running again")
            m.spin_for(2.0)
            m.log(f"refusals: {summary['refusals']}")
        m.takeoff()
        if args.what in ("cycle", "refuse"):
            m.spin_for(args.hover)
        elif args.what == "script":
            req = SetParameters.Request(parameters=[Parameter("scenario", value=args.scenario).to_parameter_msg()])
            m.call(SetParameters, "/arm_motion/set_parameters", req)
            m.call(Trigger, "/arm_motion/run")
            m.wait(lambda: any(e.get("event") == "scenario_end" for e in m.events), 120, "scenario end")
            m.spin_for(3.0)
        elif args.what == "flip":
            m.spin_for(5.0)
            # gz MotorFailureSystem (PX4 plugin, on the model): the motor joint is held at 0 rad/s, PX4 not told
            ok_cmd = subprocess.run(["gz", "topic", "-t", f"/model/{args.gz_model}/motor_failure/motor_number",
                                     "-m", "gz.msgs.Int32", "-p", f"data: {args.motor}"],
                                    capture_output=True, text=True, timeout=10).returncode == 0
            m.event("motor_failure", motor=args.motor, ok=ok_cmd)
            m.log(f"motor {args.motor} failed (gz): {ok_cmd}")
            t_fail = m.now()
            m.wait(lambda: m.nav_state == VehicleStatus.NAVIGATION_STATE_TERMINATION or not m.armed, 15,
                   "flight termination / disarm")
            summary["terminated"] = m.nav_state == VehicleStatus.NAVIGATION_STATE_TERMINATION
            summary["time_to_termination"] = round(m.now() - t_fail, 3)
            m.event("terminated", nav_state=int(m.nav_state), armed=m.armed)
            m.log(f"nav_state {m.nav_state}, armed {m.armed}, {summary['time_to_termination']} s after the failure")
            m.spin_for(5.0)
            summary["armed_5s_later"] = m.armed
            ok = summary["terminated"]
            raise StopIteration
        elif args.what == "floor":
            sp = m.stand.pose.position
            m.fly_to(*m.world_to_ned(sp.x + 1.0, sp.y, 0.5), settle=3.0)  # 1 m beside the stand, skids 0.5 m up
            m.event("floor_push")
            t_push = m.now()
            m.log("setpoints 5 cm into the floor, moving away at 0.3 m/s")
            p0 = (m.pos.x, m.pos.y, m.pos.z)
            n, e, d = m.world_to_ned(sp.x + 2.0, sp.y, -0.05)
            t0, dur = time.time(), math.dist(p0, (n, e, d)) / 0.3

            def push():
                s = min(1.0, (time.time() - t0) / dur)
                tsp = TrajectorySetpoint()
                tsp.position = [p0[0] + (n - p0[0]) * s, p0[1] + (e - p0[1]) * s, p0[2] + (d - p0[2]) * s]
                tsp.velocity, tsp.acceleration = [NAN] * 3, [NAN] * 3
                tsp.yaw, tsp.yawspeed = NAN, NAN
                m.pub_sp.publish(tsp)
            try:
                m.wait(lambda: not m.armed, 40, "disarm by the ground monitor", every=push)
            except TimeoutError as e:
                m.log(str(e))
            summary["disarmed"] = not m.armed
            summary["bridge_state"] = m.state
            summary["time_push_to_disarm"] = round(m.now() - t_push, 3) if not m.armed else None
            summary["max_tilt_deg"] = round(m.max_tilt, 1)
            m.event("floor_end", armed=m.armed, bridge=m.state)
            m.log(f"armed {m.armed}, bridge {m.state}, {summary['time_push_to_disarm']} s after the push")
            ok = summary["disarmed"] and m.state.startswith("KILLED")
            raise StopIteration
        elif args.what == "dropout":
            m.spin_for(5.0)
            p0 = (m.pos.x, m.pos.y, m.pos.z)
            dev, upd = m.track_deviation(p0)
            m.call(Trigger, "/offboard_bridge/test_drop_setpoints")
            m.spin_for(12.0, every=upd)
            summary["auto_back_to_offboard"] = m.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
            if not summary["auto_back_to_offboard"]:
                m.call(Trigger, "/offboard_bridge/hold")
                m.wait(lambda: m.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD, 10, "offboard again", every=upd)
            m.spin_for(5.0, every=upd)
            summary["deviation"] = {k: round(v, 4) for k, v in dev.items()}
            m.log(f"max deviation from the pre-drop position: {summary['deviation']}")
        elif args.what == "homing_fail":
            req = SetParameters.Request(parameters=[Parameter("scenario", value="reach_slow").to_parameter_msg()])
            m.call(SetParameters, "/arm_motion/set_parameters", req)
            m.call(Trigger, "/arm_motion/run")
            m.spin_for(6.0)  # reach_slow: extended from 4 s to 9 s
            subprocess.run(["pkill", "-f", "[a]rm_motion --ros-args"])
            m.event("arm_motion_killed")
            m.log("arm_motion killed with the arm out")
            m.spin_for(2.0)
            p0 = (m.pos.x, m.pos.y, m.pos.z)
            dev, upd = m.track_deviation(p0)
            m.call(Trigger, "/offboard_bridge/land")
            m.wait(lambda: "HOMING_FAILED" in m.state, 20, "HOMING_FAILED", every=upd)
            m.event("homing_failed")
            m.spin_for(15.0, every=upd)
            summary["state_after_15s"] = m.state
            summary["deviation"] = {k: round(v, 4) for k, v in dev.items()}
            m.log(f"still {m.state} after 15 s, max deviation {summary['deviation']}")
            ok = "HOMING_FAILED" in m.state and m.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
            raise StopIteration
        elif args.what == "hover_table":
            info, hold = m.to_table()
            if args.ev_predrop > 0:  # a first loss homes the arm (it stays home after the recovery), then the test
                m.spin_for(5.0, every=hold)
                m.ev_drop(args.ev_predrop, "ev_predrop")
                m.wait(lambda: m.state.startswith("EV_LOSS"), 5.0, "EV loss (pre-drop)", every=hold)
                m.wait(lambda: m.state.startswith("FOLLOW"), 30.0, "EV recovered (pre-drop)")
                m.event("ev_predrop_recovered")
                m.spin_for(10.0)  # the bridge holds the recovered position, the arm home
            hold = m.guard(hold if args.ev_predrop <= 0 else lambda: None)
            if args.ev_drop > 0 and args.ev_drop_at == "hover":
                m.spin_for(5.0, every=hold)
                m.ev_drop(args.ev_drop)
                m.spin_for(max(args.hover - 5.0, args.ev_drop + 15.0), every=hold)
            else:
                m.spin_for(args.hover, every=hold)
            m.event("table_hover_end")
            n, e, d = m.world_to_ned(m.stand.pose.position.x, m.stand.pose.position.y, info["work_height"] + 0.1)
            m.fly_to(n, e, d, settle=2.0)
        elif args.what == "autotune":
            summary["gains_before"] = px4_gains()
            m.spin_for(5.0)
            cmd = VehicleCommand(command=VehicleCommand.VEHICLE_CMD_DO_AUTOTUNE_ENABLE, param1=1.0, param2=0.0,
                                 target_system=1, target_component=1, source_system=1, source_component=1,
                                 from_external=True)
            pub = m.create_publisher(VehicleCommand, px4_topic(VehicleCommand, "/fmu/in/vehicle_command"), PX4_QOS)
            states = []
            t0 = m.now()
            while m.now() - t0 < 240:
                cmd.timestamp = int(m.get_clock().now().nanoseconds / 1000)
                if not states or states[-1][1] == 0:
                    pub.publish(cmd)
                m.spin_for(1.0)
                st = re.search(r"\bstate: (\d+)", px4_shell("listener", "autotune_attitude_control_status", "-n", "1"))
                st = int(st.group(1)) if st else -1
                if not states or states[-1][1] != st:
                    states.append((round(m.now() - t0, 1), st))
                    m.log(f"autotune state {st}")
                    m.event("autotune_state", state=st)
                if st in (14, 15, 16):  # complete, fail, wait for disarm
                    break
            summary["autotune_states"] = states
            summary["autotune_ok"] = bool(states) and states[-1][1] in (14, 16)
            m.spin_for(3.0)
        elif args.what == "disturb":
            import os
            sys.path.insert(0, os.path.expanduser("~/INDI_drone/indi_sim"))
            from disturbance import GzDisturbance
            topics = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, timeout=20).stdout
            world = re.search(r"/world/([^/]+)/clock", topics).group(1)
            gz = GzDisturbance(world)
            m.spin_for(8.0)
            for label, spec, gap in DISTURB:
                gz.apply(label, **spec)
                m.event("disturbance", label=label)
                m.log(f"disturbance {label}")
                m.spin_for(spec["duration"] + gap)
            if args.out:
                open(args.out.replace(".mission.json", ".events.json"), "w").write(json.dumps(gz.events, indent=1))
            summary["disturbances"] = len(gz.events)
        elif args.what == "gear_touch":
            info, hold = m.to_table()
            m.spin_for(3.0, every=hold)
            if args.arm == "extended":  # mode script, scenario reach_hold: extended in 2 s, held
                req = SetParameters.Request(parameters=[Parameter("scenario", value="reach_hold").to_parameter_msg()])
                m.call(SetParameters, "/arm_motion/set_parameters", req)
                m.call(Trigger, "/arm_motion/run")
                m.event("arm_reach")
                m.spin_for(5.0, every=hold)
            n, e, d0 = m.world_to_ned(*info["hover"][:2], m.work_height)
            m.contacts = {"gear": [], "arm": []}
            t0, d = m.now(), d0
            m.event("touch_descent", speed=args.touch_speed, d0=d0)

            def send_d():
                sp = TrajectorySetpoint()
                sp.position = [n, e, d]
                sp.velocity, sp.acceleration = [NAN] * 3, [NAN] * 3
                sp.yaw = sp.yawspeed = NAN
                m.pub_sp.publish(sp)

            def touched():
                nonlocal d
                d = d0 + args.touch_speed * (m.now() - t0)
                send_d()
                return bool(m.contacts["gear"] or m.contacts["arm"]) or d - d0 > 0.30
            m.wait(touched, 60, "gear contact")
            first = (m.contacts["gear"] or m.contacts["arm"] or [(None, [])])[0]
            summary["touch"] = {"t": first[0], "setpoint_down": round(d - d0, 4), "est_z": m.pos.z,
                                "gear": bool(m.contacts["gear"]), "arm": bool(m.contacts["arm"]), "first": first[1]}
            m.event("touch", **summary["touch"])
            m.log(f"touch {summary['touch']}")
            if args.touch_press > 0:  # the setpoint goes on down below the contact (a height estimate error)
                d_c = d
                t_p = m.now()

                def press():
                    nonlocal d
                    d = min(d_c + args.touch_press, d_c + args.touch_speed * (m.now() - t_p))
                    send_d()
                    return d >= d_c + args.touch_press - 1e-6
                m.wait(press, 30, "press setpoint")
                m.event("touch_pressed", setpoint_down=round(d - d0, 4))
            m.spin_for(args.touch_hold, every=send_d)
            m.event("touch_hold_end", gear_names=sorted({c for _, cs in m.contacts["gear"] for c in cs}),
                    arm_names=sorted({c for _, cs in m.contacts["arm"] for c in cs}))
            m.fly_to(n, e, d0, speed=0.1, settle=3.0)
            m.event("touch_up")
            if args.arm == "extended":
                m.call(Trigger, "/arm_motion/stop")
                m.spin_for(4.0)
            n, e, d = m.world_to_ned(m.stand.pose.position.x, m.stand.pose.position.y, m.work_height + 0.1)
            m.fly_to(n, e, d, settle=2.0)
        elif args.what == "pick":
            info, hold = m.to_table()
            hold = m.guard(hold)
            hh = info["work_height"]
            T = info["table_pose"]
            try:  # a failed pick is a result: still fly back and land
                # plain "IDLE" = object seen at home (the relay runs only at the working position)
                m.wait(lambda: m.task_state == "IDLE", 90, "task_manager IDLE (object seen at home)", every=hold)
                bx, by = args.ball
                c, s = math.cos(T[3]), math.sin(T[3])
                ok_set = gz_set_pose(info["world"], "ball", T[0] + c * bx - s * by, T[1] + s * bx + c * by,
                                     T[2] + 0.0234)
                m.event("ball_moved", table_xy=[bx, by], ok=ok_set)
                m.log(f"ball moved to table ({bx:+.2f}, {by:+.2f}): {ok_set}")
                m.wait(lambda: m.task_state.startswith("RETURNING"), 60, "task_manager RETURNING", every=hold)
                if args.ev_drop > 0 and args.ev_drop_at == "work":
                    m.spin_for(1.0, every=hold)
                    m.ev_drop(args.ev_drop)
                # done = task_manager quiet (IDLE / GAVE_UP) for 8 s: a missed grasp brings it back to SETTLING ->
                # RETURNING for another attempt (max_attempts 3), cooldown 2 s + settle 1.5 s in between
                quiet = [None]

                def done():
                    if m.task_state.split(":")[0] in ("IDLE", "GAVE_UP"):
                        quiet[0] = quiet[0] if quiet[0] is not None else m.now()
                        return m.now() - quiet[0] >= 8.0
                    quiet[0] = None
                    return False
                m.wait(done, args.pick_timeout, "task_manager done (IDLE / GAVE_UP for 8 s)", every=hold)
                m.event("pick_done", task_state=m.task_state)
            except TimeoutError as e:
                m.log(f"pick failed: {e}")
                summary["pick_error"] = str(e)
            summary["task_result"] = m.task_state
            ball = gz_get_xyz("ball")  # true pose, compared with task.yaml home_xy offline
            summary["ball_final_table_xy"] = list(world_to_table(T, ball[0], ball[1])) if ball else None
            m.log(f"ball (truth) in the table frame: {summary['ball_final_table_xy']}")
            n, e, d = m.world_to_ned(m.stand.pose.position.x, m.stand.pose.position.y, hh + 0.1)
            m.fly_to(n, e, d, settle=2.0)
        ok = m.land()
        if args.what == "autotune":  # MC_AT_APPLY 1: autotune writes the gains at the disarm
            m.spin_for(3.0)
            summary["gains_after"] = px4_gains()
            summary["autotune_final"] = px4_shell("listener", "autotune_attitude_control_status", "-n", "1")
    except EvLost:
        try:
            if args.what == "pick":
                ball = gz_get_xyz("ball")
                summary["ball_final_table_xy"] = list(world_to_table(info["table_pose"], *ball[:2])) if ball else None
            ok = m.after_ev_loss()
        except Exception as e:  # noqa: BLE001
            m.log(f"ERROR: {e}")
            summary["error"] = str(e)
        summary["ev_loss_landed"] = m.state.startswith("EV_LANDED")
    except StopIteration:  # homing_fail: the drone stays in the air, flip / floor: on the floor, no landing
        pass
    except Exception as e:  # noqa: BLE001
        m.log(f"ERROR: {e}")
        summary["error"] = str(e)
    summary["ok" if args.what in ("homing_fail", "flip", "floor") else "landed_on_stand"] = ok
    summary["events"] = m.events
    text = json.dumps(summary, indent=1)
    if args.out:
        open(args.out, "w").write(text)
    print(text if not args.out else f"summary: {args.out}")
    m.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if ok else 1)

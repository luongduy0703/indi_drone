"""offboard_bridge: one entry point to PX4 for everything above the rate loop (Phase 6 B).

Setpoints: px4_msgs/TrajectorySetpoint on /manip/setpoint (local NED, the PX4 field conventions: NaN = not
controlled). They are forwarded to /fmu/in/trajectory_setpoint while the bridge is in FOLLOW, with
OffboardControlMode (position, or velocity if the position is NaN) at 20 Hz. A planner ("mighty") only
publishes there. Without a new setpoint for setpoint_timeout the bridge holds the last position.

Takeoff and landing on the stand run the A1 sequence (sequence.Sequencer): the stand pose comes from
/manip/stand (stand_publisher, latched), the arm home error from /arm/home_error (arm_motion); the bridge
publishes /manip/arm_unlocked and /manip/arm_home_request for arm_motion and /manip/state for logging.

Services (std_srvs/Trigger): ~/takeoff (arm in offboard, climb to the hover height, then FOLLOW, holding the
position), ~/land (stand landing sequence), ~/land_here (PX4 Land), ~/disarm, ~/hold (FOLLOW, hold the current
position). ~/set_indi (std_srvs/SetBool): MC_RATE_MODE 1 / 0.

MC_RATE_MODE: PX4 handles no VehicleCommand that sets a parameter (VEHICLE_CMD_DO_SET_PARAMETER is defined but
not implemented), so it goes over MAVLink PARAM_SET (pymavlink, mavlink_url). See the Part B report.
sim_fake_gcs_heartbeat (default false, sim.launch.py sets true): the same MAVLink link sends a GCS heartbeat at
1 Hz, because PX4 refuses to arm without a GCS connection (NAV_DLL_ACT > 0, rcAndDataLinkCheck.cpp); MAVSDK did
this in the earlier flight scripts. NEVER on the real drone: a fake GCS defeats the GCS-loss failsafe (QGC is the GCS).

sim_test_services (default false, sim.launch.py sets true): ~/test_drop_setpoints stops the offboard stream for
test_drop_time s (offboard loss failsafe test). If PX4 leaves offboard while flying (failsafe), the bridge logs it
and keeps streaming; ~/hold switches PX4 back to offboard at the current position.
sim_monitor_log_only (default false, sim.launch.py launch argument monitor_log_only): the ground monitor logs its
trip (with the sim time) and does not disarm. SITL test of the gear touching the table only; NEVER on the real drone.

Local origin: the PX4 local NED frame starts where the EKF puts it, which depends on the height reference. GNSS / baro
(EKF2_HGT_REF 0, 1): the boot position, i.e. the drone on the stand. Range finder (EKF2_HGT_REF 2, the indoor
configuration of airframe 4022): z = 0 is the floor under the distance sensor, so the drone on the stand is at
z = -(its height). The bridge takes the estimate on the stand at ~/takeoff as the origin of the stand / height
geometry (stand_ne, floor_to_d, the landing sequence frame) and publishes it on ~/local_origin (latched,
geometry_msgs/PointStamped, PX4 local NED) for the nodes that convert world <-> local (mission, arm_motion).
Setpoints on /manip/setpoint stay in the PX4 local frame.

Ground contact monitor (round 4 decision 3, ground_monitor.GroundMonitor, parameters monitor.*): second layer behind
PX4's failure detector (and, on the real drone, the RC kill switch): armed in FOLLOW or hovering in the landing sequence
before the alignment (ARM_HOMING, HOMING_FAILED, ABORTED), ground contact (land detector or distance sensor) for > 1 s,
or tilt > 20 deg for > 2 s below 0.5 m -> forced disarm (VehicleCommand ARM_DISARM, param2 21196), mode KILLED (a new
flight needs a restart of the bridge). The takeoff (the drone starts on the stand) and the landing from ALIGN on are
the "landing phase" and not monitored. In FOLLOW (hovering, decision 2026-10-29 (a)) the first contact makes the
drone climb monitor.contact_climb m (all FOLLOW setpoints raised, reset at the next takeoff / landing) and the disarm
only follows if the contact is still there monitor.climb_time s later. /fmu/out/distance_sensor: airframe 4022 (fused) and 4023 (read, not fused).

EV loss handler (P7-1 decision 1, ev_loss.EvLossHandler, parameters ev_loss.*; active once a sample arrived on
/fmu/in/vehicle_visual_odometry, i.e. nav:=ev): external vision missing or stale for > ev_loss.timeout while flying
(TAKEOFF, FOLLOW, LANDING before PX4 Land) -> mode EV_LOSS: the arm goes home at once (arm lock, the pick stops), the
height is held (raised by up to max_climb when the distance sensor sees a surface closer than safe_range, never above
max_height; at once while picking, i.e. /task/state SETTLING or RETURNING, else after 1 s without EV), first in
offboard position (PX4 dead reckoning), then in offboard attitude (level, heading kept, thrust
from ev_loss.AltitudeHold on the PX4 height and the hover thrust estimate) before PX4 invalidates the horizontal
position (EKF2_NOAID_TOUT, airframe 4024: 2 s). EV back within ev_loss.wait: FOLLOW, holding the current position,
the arm stays home until ~/hold or ~/land. Otherwise a slow descent (attitude mode) until contact, then disarm (mode
EV_LANDED, a new flight needs a restart of the bridge). The ground monitor keeps only its tilt rule in EV_LOSS.

~/takeoff is refused unless the rate controller PX4 is running (indi_status.mode) is the one asked through
~/set_indi (or MC_RATE_MODE if nothing was asked) and INDI has no latched fault (checks.rate_mode_check).
"""

import math
import struct
import threading

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from px4_msgs.msg import (DistanceSensor, EstimatorStatusFlags, FailsafeFlags, HoverThrustEstimate, IndiStatus, OffboardControlMode,
                          TrajectorySetpoint, VehicleAttitude, VehicleAttitudeSetpoint, VehicleCommand,
                          VehicleLandDetected, VehicleLocalPosition, VehicleOdometry, VehicleStatus)
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import SetBool, Trigger

from aerial_manip_sim.checks import rate_mode_check
from aerial_manip_sim.ev_loss import AltitudeHold, EvLossHandler
from aerial_manip_sim.ground_monitor import GroundMonitor
from aerial_manip_sim.px4_topics import px4_topic
from aerial_manip_sim.sequence import Sequencer

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
# task_manager (/task/state, first word) states of the pick, from the settle check to the end of the grasp motion; the
# rest pose (IDLE, COOLDOWN, MOVING_TO_REST) is not picking
PICK_STATES = ("SETTLING", "RETURNING")
NAN = float("nan")
MONITORED_LANDING = ("ARM_HOMING", "HOMING_FAILED", "ABORTED")  # landing sequence states hovering before the alignment


def enu_to_local_ned(p_enu, origin_enu):
    """world ENU point -> NED from origin_enu (the spawn point on the stand = the takeoff point, see the module doc)"""
    de, dn, du = (p_enu[i] - origin_enu[i] for i in range(3))
    return dn, de, -du


class OffboardBridge(Node):
    def __init__(self):
        super().__init__("offboard_bridge")
        p = self.declare_parameter
        p("hover_height", 1.3)              # m above the floor (indoor limit 1.5)
        p("max_height", 1.5)                # m above the floor, every setpoint is clamped to it
        p("climb_speed", 0.5)               # m/s, offboard takeoff ramp
        p("setpoint_timeout", 0.5)          # s without /manip/setpoint in FOLLOW -> hold the last position
        p("spawn_enu", [0.0, 0.0, 0.0])     # world ENU of the PX4 local origin (the spawn point, on the stand)
        p("mavlink_url", "udpin:0.0.0.0:14540")
        p("sim_fake_gcs_heartbeat", False)  # SITL only, see the module doc
        p("sim_test_services", False)       # SITL only: ~/test_drop_setpoints
        p("sim_monitor_log_only", False)    # SITL only: the ground monitor logs its trip, no forced disarm
        p("test_drop_time", 2.0)            # s
        p("stand_wall_top", 0.220)          # m above the pad top (gz/models/arm_stand/design.json wall_height)
        landing = (("tolerance_xy", 0.02), ("settle_time", 1.0), ("descent_speed", 0.3), ("commit_margin", 0.10),
                   ("arm_home_tolerance", 0.03), ("arm_home_timeout", 10.0), ("arm_unlock_margin", 0.30),
                   ("align_timeout", 15.0), ("retry_climb", 0.30), ("max_attempts", 3))
        for k, v in landing:
            p(f"landing.{k}", v)
        # ground monitor; ground_range: the range on the stand (F450: 0.362 m, the sensor sees the floor beside it) minus
        # the pad height (0.177 m), i.e. the reading with the drone level on the floor (x500: 0.355 - 0.158 = 0.20)
        monitor = (("contact_time", 1.0), ("tilt_deg", 20.0), ("tilt_time", 2.0), ("low_height", 0.5),
                   ("ground_range", 0.185), ("contact_margin", 0.08), ("contact_climb", 0.08), ("climb_time", 1.0))
        for k, v in monitor:
            p(f"monitor.{k}", v)
        ev_loss = (("timeout", 0.3), ("wait", 3.0), ("max_climb", 0.25), ("safe_range", 0.65),
                   ("descent_speed", 0.3), ("recover_time", 0.5))
        for k, v in ev_loss:
            p(f"ev_loss.{k}", v)
        p("ev_loss.enabled", True)
        p("hover_thrust", 0.6)              # until PX4's hover thrust estimate arrives (airframe 4022 MPC_THR_HOVER)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.hover_height, self.max_height = g("hover_height"), g("max_height")
        self.climb_speed, self.sp_timeout = g("climb_speed"), g("setpoint_timeout")
        self.spawn_enu = list(g("spawn_enu"))
        self.mavlink_url = g("mavlink_url")
        self.fake_gcs = g("sim_fake_gcs_heartbeat")
        self.monitor_log_only, self._monitor_logged = g("sim_monitor_log_only"), False
        self.indi = None
        self.rate_mode_req = None           # asked through ~/set_indi (a failed PARAM_SET then refuses the takeoff)
        self.wall_top = g("stand_wall_top")
        self.landing_cfg = {k: g(f"landing.{k}") for k, _ in landing}
        self.landing_cfg["max_attempts"] = int(self.landing_cfg["max_attempts"])
        self.monitor = GroundMonitor(**{k: float(g(f"monitor.{k}")) for k, _ in monitor})
        self.tilt, self.range, self.ground_contact = 0.0, None, False
        self.ev_cfg = {k: float(g(f"ev_loss.{k}")) for k, _ in ev_loss}
        self.ev_enabled = g("ev_loss.enabled")
        self.ev_loss = EvLossHandler(**self.ev_cfg)
        self.alt_hold = AltitudeHold()
        self.t_ev = None                    # arrival of the last EV sample (None: no EV, handler off)
        self.hover_thrust = g("hover_thrust")
        self.ev_lock = False                # arm kept home after an EV loss until ~/hold or ~/land
        self.ev_heading = 0.0
        self.pos_invalid = False            # PX4 failsafe flag local_position_invalid

        self.pos = None                     # VehicleLocalPosition
        self.yaw_aligned = False            # EKF yaw alignment (heading_good_for_control stays false on ground)
        self.status = None
        self.landed = True
        self.indi_released = False
        self.arm_err, self.t_arm_err = math.inf, -math.inf
        self.task_state = ""
        self._drop_until = -math.inf        # ~/test_drop_setpoints
        self._offboard_lost_logged = False
        self._termination_logged = False
        self.stand = None                   # (n, e) from the takeoff point, wall_top, pad top height above the floor
        self.origin = (0.0, 0.0, 0.0)       # PX4 local NED of the takeoff point (estimate on the stand at ~/takeoff)
        self.mode = "IDLE"                  # IDLE, TAKEOFF, FOLLOW, LANDING, LAND_HERE
        self.seq = None
        self.heading = None
        self.hold = None                    # (n, e, d) position held in FOLLOW
        self.climb_dz = 0.0                 # m NED (< 0 = up), added in FOLLOW after a contact while hovering
        self.ext_sp, self.t_ext_sp = None, 0.0
        self.z_ramp = None

        self.pub_ocm = self.create_publisher(OffboardControlMode, px4_topic(OffboardControlMode, "/fmu/in/offboard_control_mode"), PX4_QOS)
        self.pub_tsp = self.create_publisher(TrajectorySetpoint, px4_topic(TrajectorySetpoint, "/fmu/in/trajectory_setpoint"), PX4_QOS)
        self.pub_att = self.create_publisher(VehicleAttitudeSetpoint,
                                             px4_topic(VehicleAttitudeSetpoint, "/fmu/in/vehicle_attitude_setpoint"),
                                             PX4_QOS)
        self.pub_cmd = self.create_publisher(VehicleCommand, px4_topic(VehicleCommand, "/fmu/in/vehicle_command"), PX4_QOS)
        self.pub_state = self.create_publisher(String, "/manip/state", LATCHED)
        self.pub_unlock = self.create_publisher(Bool, "/manip/arm_unlocked", LATCHED)
        self.pub_home = self.create_publisher(Bool, "/manip/arm_home_request", LATCHED)
        self.pub_origin = self.create_publisher(PointStamped, "~/local_origin", LATCHED)
        sub = self.create_subscription
        sub(VehicleLocalPosition, px4_topic(VehicleLocalPosition, "/fmu/out/vehicle_local_position"), self.on_pos, PX4_QOS)
        sub(VehicleStatus, px4_topic(VehicleStatus, "/fmu/out/vehicle_status"), self.on_status, PX4_QOS)
        sub(VehicleLandDetected, px4_topic(VehicleLandDetected, "/fmu/out/vehicle_land_detected"), self.on_land, PX4_QOS)
        sub(IndiStatus, px4_topic(IndiStatus, "/fmu/out/indi_status"), self.on_indi, PX4_QOS)
        sub(VehicleAttitude, px4_topic(VehicleAttitude, "/fmu/out/vehicle_attitude"), self.on_att, PX4_QOS)
        sub(DistanceSensor, px4_topic(DistanceSensor, "/fmu/out/distance_sensor"), self.on_range, PX4_QOS)
        sub(EstimatorStatusFlags, px4_topic(EstimatorStatusFlags, "/fmu/out/estimator_status_flags"),
            lambda m: setattr(self, "yaw_aligned", m.cs_yaw_align), PX4_QOS)
        sub(VehicleOdometry, px4_topic(VehicleOdometry, "/fmu/in/vehicle_visual_odometry"),
            lambda m: setattr(self, "t_ev", self.now()), PX4_QOS)
        sub(FailsafeFlags, px4_topic(FailsafeFlags, "/fmu/out/failsafe_flags"),
            lambda m: setattr(self, "pos_invalid", m.local_position_invalid), PX4_QOS)
        sub(HoverThrustEstimate, px4_topic(HoverThrustEstimate, "/fmu/out/hover_thrust_estimate"), self.on_hte, PX4_QOS)
        sub(TrajectorySetpoint, "/manip/setpoint", self.on_setpoint, 10)
        sub(Float64, "/arm/home_error", self.on_arm_err, 10)
        sub(String, "/task/state", self.on_task_state, 10)
        sub(PoseStamped, "/manip/stand", self.on_stand, LATCHED)
        srv = self.create_service
        srv(Trigger, "~/takeoff", self.srv_takeoff)
        srv(Trigger, "~/land", self.srv_land)
        srv(Trigger, "~/land_here", self.srv_land_here)
        srv(Trigger, "~/disarm", self.srv_disarm)
        srv(Trigger, "~/hold", self.srv_hold)
        srv(SetBool, "~/set_indi", self.srv_set_indi)
        if g("sim_test_services"):
            self.drop_time = g("test_drop_time")
            srv(Trigger, "~/test_drop_setpoints", self.srv_test_drop)
        self._unlocked = self._home_req = self._state_txt = None
        self._t_cmd = 0.0
        self.create_timer(0.05, self.tick)
        self._mav = None
        self._mav_lock = threading.Lock()
        if self.fake_gcs:
            self.get_logger().warn("sim_fake_gcs_heartbeat: sending a fake GCS heartbeat (SITL only)")
            threading.Thread(target=self._heartbeat, daemon=True).start()

    # ------------------------------------------------------------------ inputs
    def on_pos(self, m):
        self.pos = m

    def on_status(self, m):
        self.status = m

    def on_land(self, m):
        self.landed = m.landed
        self.ground_contact = m.ground_contact

    def on_att(self, m):
        _, x, y, _ = m.q
        self.tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))

    def on_range(self, m):
        ok = math.isfinite(m.current_distance) and m.min_distance <= m.current_distance <= m.max_distance
        self.range = float(m.current_distance) if ok else None

    def on_indi(self, m):
        self.indi_released = not m.landed_hold and not m.takeoff_hold
        self.indi_mode = m.mode  # the controller running, not only the parameter
        self.indi = m
        self.t_indi = self.now()

    def on_arm_err(self, m):
        self.arm_err, self.t_arm_err = m.data, self.now()

    def on_task_state(self, m):
        self.task_state = m.data

    def on_stand(self, m):
        n, e, _ = enu_to_local_ned((m.pose.position.x, m.pose.position.y, m.pose.position.z), self.spawn_enu)
        self.stand = (n, e, self.wall_top, m.pose.position.z)
        self.get_logger().info(f"stand at ({n:+.3f}, {e:+.3f}) from the takeoff point, pad top {m.pose.position.z:.3f} m "
                               "above the floor")

    def on_hte(self, m):
        if m.valid and 0.1 <= m.hover_thrust <= 0.9 and not self.ev_loss.active:  # frozen while the handler flies
            self.hover_thrust = float(m.hover_thrust)

    def on_setpoint(self, m):
        self.ext_sp, self.t_ext_sp = m, self.now()

    # ------------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def armed(self):
        return self.status is not None and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED

    def released(self):
        indi = getattr(self, "indi_mode", 0) == 1
        return self.indi_released if indi else not self.landed

    def floor_to_d(self, h):
        """height above the floor -> PX4 local NED d (the takeoff point on the pad is at origin d)"""
        pad = self.stand[3] if self.stand else 0.0
        return self.origin[2] - (h - pad)

    def set_origin(self):
        """the estimate on the stand = takeoff point (see the module doc)"""
        self.origin = (float(self.pos.x), float(self.pos.y), float(self.pos.z))
        m = PointStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "px4_local_ned"
        m.point.x, m.point.y, m.point.z = self.origin
        self.pub_origin.publish(m)
        self.get_logger().info("local origin (takeoff point) at PX4 local NED "
                               f"({self.origin[0]:+.3f}, {self.origin[1]:+.3f}, {self.origin[2]:+.3f})")

    def clamp_d(self, d):
        return max(d, self.floor_to_d(self.max_height))

    def command(self, cmd, p1=0.0, p2=0.0, p7=0.0):
        m = VehicleCommand()
        m.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        m.command, m.param1, m.param2, m.param7 = cmd, float(p1), float(p2), float(p7)
        m.target_system, m.target_component, m.source_system, m.source_component = 1, 1, 1, 1
        m.from_external = True
        self.pub_cmd.publish(m)

    def send(self, n, e, d, yaw, vel=None):
        if self.now() < self._drop_until:
            return
        ts = int(self.get_clock().now().nanoseconds / 1000)
        ocm = OffboardControlMode()
        ocm.timestamp = ts
        ocm.position = not math.isnan(n)
        ocm.velocity = vel is not None and not ocm.position
        self.pub_ocm.publish(ocm)
        sp = TrajectorySetpoint()
        sp.timestamp = ts
        sp.position = [float(n), float(e), float(self.clamp_d(d)) if not math.isnan(d) else NAN]
        sp.velocity = [float(v) for v in vel] if vel is not None else [NAN] * 3  # numpy float32 from a message
        sp.acceleration = [NAN] * 3
        sp.yaw = float(yaw)
        sp.yawspeed = NAN
        self.pub_tsp.publish(sp)

    def send_attitude(self, yaw, thrust):
        """offboard attitude: level, heading yaw, collective thrust (EV loss handler)"""
        ts = int(self.get_clock().now().nanoseconds / 1000)
        ocm = OffboardControlMode()
        ocm.timestamp = ts
        ocm.attitude = True
        self.pub_ocm.publish(ocm)
        sp = VehicleAttitudeSetpoint()
        sp.timestamp = ts
        sp.q_d = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        sp.thrust_body = [0.0, 0.0, -float(thrust)]
        sp.yaw_sp_move_rate = NAN
        self.pub_att.publish(sp)

    def publish_flags(self, unlocked, home_req):
        state = f"{self.mode}" + (f" / {self.ev_loss.state}" if self.mode == "EV_LOSS" else
                                  f" / {self.seq.state}" if self.seq else "")
        for val, last, pub in ((unlocked, "_unlocked", self.pub_unlock), (home_req, "_home_req", self.pub_home)):
            if getattr(self, last) != val:
                pub.publish(Bool(data=val))
                setattr(self, last, val)
        if state != self._state_txt:
            self.pub_state.publish(String(data=state))
            self.get_logger().info(f"state {state}")
            self._state_txt = state

    def new_sequencer(self):
        """the sequencer works in the takeoff point frame (local NED - origin)"""
        n, e, wall_top, _ = self.stand
        return Sequencer(stand_ne=(n, e), wall_top=wall_top, **self.landing_cfg)

    def to_seq(self, p):
        return tuple(v - o for v, o in zip(p, self.origin))

    def from_seq(self, p):
        return tuple(v + o for v, o in zip(p, self.origin))

    # ------------------------------------------------------------------ services
    def _ready(self, resp):
        if self.pos is None or self.status is None or self.stand is None:
            resp.success, resp.message = False, "no PX4 position / status or no stand pose yet"
            return False
        return True

    def srv_takeoff(self, req, resp):
        if not self._ready(resp):
            return resp
        if self.armed() or self.mode != "IDLE":
            resp.success, resp.message = False, f"already {self.mode}"
            return resp
        if not self.yaw_aligned or not self.pos.xy_valid:
            resp.success, resp.message = False, "EKF yaw not aligned / position not valid yet"
            return resp
        ok, msg = rate_mode_check(self.indi, self.rate_mode_req, self.now() - getattr(self, "t_indi", 0.0))
        if not ok:
            self.get_logger().error(f"takeoff refused: {msg}")
            resp.success, resp.message = False, f"takeoff refused: {msg}"
            return resp
        self.heading = self.pos.heading  # landing heading = heading on the stand (A1 lesson)
        self.set_origin()
        self.hold = (self.pos.x, self.pos.y, self.pos.z)
        self.z_ramp = self.pos.z
        self.climb_dz = 0.0
        self.seq = self.new_sequencer()
        self.seq.takeoff(self.now())
        self.mode = "TAKEOFF"
        self._t_mode = self.now()
        resp.success, resp.message = True, f"takeoff to {self.hover_height:.2f} m above the floor"
        return resp

    def srv_land(self, req, resp):
        if not self._ready(resp):
            return resp
        if self.mode not in ("FOLLOW", "TAKEOFF", "LANDING") or self.seq is None:
            resp.success, resp.message = False, f"cannot land on the stand from {self.mode}"
            return resp
        if self.seq.state == "ABORTED":  # new landing after an abort: fresh attempt counter
            self.seq = self.new_sequencer()
            self.seq.state = "AIRBORNE"
        elif self.mode == "LANDING" and self.seq.state != "HOMING_FAILED":  # HOMING_FAILED: home the arm again
            resp.success, resp.message = False, f"already landing ({self.seq.state})"
            return resp
        self.seq.request_landing(self.now())
        self.climb_dz = 0.0
        self.mode = "LANDING"
        resp.success, resp.message = True, "landing on the stand"
        return resp

    def srv_land_here(self, req, resp):
        self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.mode = "LAND_HERE"
        resp.success, resp.message = True, "PX4 Land"
        return resp

    def srv_disarm(self, req, resp):
        self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)
        resp.success, resp.message = True, "disarm sent"
        return resp

    def srv_hold(self, req, resp):
        if not self._ready(resp) or not self.armed():
            resp.success, resp.message = False, "not armed"
            return resp
        if self.mode in ("EV_LOSS", "EV_LANDED", "KILLED"):
            resp.success, resp.message = False, f"no hold in {self.mode}"
            return resp
        self.hold = (self.pos.x, self.pos.y, self.pos.z)
        self.ext_sp = None
        self.mode = "FOLLOW"
        self.ev_lock = False
        resp.success, resp.message = True, "holding the current position"
        if self.status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD:  # e.g. after a failsafe Hold
            self.send(*self.hold, self.heading)
            self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            self._offboard_lost_logged = False
            resp.message += ", offboard requested"
        return resp

    def srv_test_drop(self, req, resp):
        self._drop_until = self.now() + self.drop_time
        self.get_logger().warn(f"TEST: offboard setpoint stream stopped for {self.drop_time:.1f} s")
        resp.success, resp.message = True, f"setpoints dropped for {self.drop_time:.1f} s"
        return resp

    def srv_set_indi(self, req, resp):
        self.rate_mode_req = 1 if req.data else 0
        threading.Thread(target=self._set_rate_mode, args=(1 if req.data else 0,), daemon=True).start()
        resp.success, resp.message = True, f"MC_RATE_MODE <- {1 if req.data else 0} (MAVLink PARAM_SET)"
        return resp

    def _link(self):
        from pymavlink import mavutil
        with self._mav_lock:
            if self._mav is None:
                self._mav = mavutil.mavlink_connection(self.mavlink_url, source_system=250)
            return self._mav

    def _heartbeat(self):
        """GCS heartbeat 1 Hz (wall clock: the link is outside the sim)"""
        import time

        from pymavlink import mavutil
        mav = self._link()
        while rclpy.ok() and mav.wait_heartbeat(timeout=5) is None:  # udpin learns the PX4 address here
            pass
        while rclpy.ok():
            try:
                mav.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            except OSError:  # no peer address yet (udpin learns it from the first PX4 packet)
                pass
            time.sleep(1.0)

    def _set_rate_mode(self, value):
        from pymavlink import mavutil
        try:
            mav = self._link()
            if mav.wait_heartbeat(timeout=10) is None:
                raise RuntimeError("no MAVLink heartbeat")
            # PX4 encodes INT32 parameters bytewise: the int32 bits travel in the float field
            as_float = struct.unpack("<f", struct.pack("<i", value))[0]
            for _ in range(3):
                mav.mav.param_set_send(mav.target_system, mav.target_component, b"MC_RATE_MODE", as_float,
                                       mavutil.mavlink.MAV_PARAM_TYPE_INT32)
                ack = mav.recv_match(type="PARAM_VALUE", blocking=True, timeout=2)
                if ack is not None and ack.param_id == "MC_RATE_MODE" and \
                        struct.unpack("<i", struct.pack("<f", ack.param_value))[0] == value:
                    self.get_logger().info(f"MC_RATE_MODE = {value} ({'INDI' if value else 'PID'})")
                    return
            raise RuntimeError("no PARAM_VALUE echo")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"MC_RATE_MODE <- {value} failed: {e}")

    # ------------------------------------------------------------------ loop
    def tick(self):
        if self.pos is None:
            return
        t = self.now()
        unlocked, home_req = False, True
        if self.seq is not None and self.mode in ("TAKEOFF", "FOLLOW", "LANDING"):
            arm_err = self.arm_err if t - self.t_arm_err < 0.5 else math.inf  # arm_motion silent: not home
            cmd = self.seq.update(t, self.to_seq((self.pos.x, self.pos.y, self.pos.z)), self.released(), self.armed(),
                                  arm_err)
            unlocked, home_req = cmd.arm_unlocked, cmd.arm_home or not cmd.arm_unlocked
        else:
            cmd = None
        if self.ev_step(t, cmd):
            unlocked, home_req = False, True
        elif self.ev_lock and self.mode == "FOLLOW":
            unlocked, home_req = False, True

        if self.mode in ("EV_LOSS", "EV_LANDED"):
            pass
        elif self.mode == "TAKEOFF":
            target = self.clamp_d(self.floor_to_d(self.hover_height))
            self.z_ramp = max(target, self.z_ramp - self.climb_speed * 0.05)
            self.send(self.hold[0], self.hold[1], self.z_ramp, self.heading)
            if not self.armed() and t - self._t_mode > 0.5 and t - self._t_cmd > 1.0:
                # setpoints stream for 0.5 s first, then offboard + arm (repeated at 1 Hz until armed)
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                self._t_cmd = t
            if self.z_ramp == target and abs(self.pos.z - target) < 0.1:
                self.hold = (self.hold[0], self.hold[1], target)
                self.mode = "FOLLOW"
        elif self.mode == "FOLLOW":
            sp = self.ext_sp if self.ext_sp is not None and t - self.t_ext_sp < self.sp_timeout else None
            if sp is not None:
                yaw = sp.yaw if not math.isnan(sp.yaw) else self.heading
                self.send(sp.position[0], sp.position[1], self.clamp_d(sp.position[2] + self.climb_dz), yaw,
                          vel=sp.velocity)
                if not math.isnan(sp.position[0]):
                    self.hold = tuple(float(v) for v in sp.position)
            else:
                if self.ext_sp is not None:  # timed out: hold where we are
                    self.hold, self.ext_sp = (self.pos.x, self.pos.y, self.pos.z - self.climb_dz), None
                    self.get_logger().warn("setpoint timeout, holding the position")
                self.send(self.hold[0], self.hold[1], self.clamp_d(self.hold[2] + self.climb_dz), self.heading)
        elif self.mode == "LANDING":
            if cmd.land:
                if self.status.nav_state != VehicleStatus.NAVIGATION_STATE_AUTO_LAND and t - self._t_cmd > 1.0:
                    self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                    self._t_cmd = t
            else:
                # no setpoint from the sequencer (ARM_HOMING: waiting for the arm) = hold the last position; the
                # offboard stream must never stop (COM_OF_LOSS_T 1 s -> failsafe RTL / land with the arm out)
                self.send(*(self.from_seq(cmd.setpoint) if cmd.setpoint is not None else self.hold), self.heading)
            if self.seq.state == "LANDED":
                self.mode, self.seq = "IDLE", None
            elif self.seq.state == "ABORTED" and self._state_txt != "LANDING / ABORTED":
                self.get_logger().error(f"landing aborted after {self.seq.failed_attempts} failed alignment "
                                        "attempts: hovering over the stand, call ~/land again or ~/land_here")
            elif self.seq.state == "HOMING_FAILED" and self._state_txt != "LANDING / HOMING_FAILED":
                self.get_logger().error(f"arm not home after {self.seq.arm_home_timeout:.0f} s (last /arm/home_error "
                                        f"{self.arm_err:.3f} rad, {t - self.t_arm_err:.1f} s old): hovering in "
                                        "place, no descent; call ~/land to home the arm again or ~/hold")
        elif self.mode == "LAND_HERE" and not self.armed():
            self.mode, self.seq = "IDLE", None
        if self.status is not None and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_TERMINATION \
                and not self._termination_logged:
            # PX4's failure detector (roll / pitch beyond FD_FAIL_R / FD_FAIL_P): motors off. Logged only, PX4 acts.
            self.get_logger().error("PX4 flight termination (failure detector: attitude beyond FD_FAIL_R / P), "
                                    "motors off; reboot PX4 before the next flight")
            self._termination_logged = True
            self.mode, self.seq = "IDLE", None
        self.ground_check(t)
        if self.mode in ("FOLLOW", "LANDING") and self.armed() and not (cmd is not None and cmd.land) \
                and self.status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD and not self._offboard_lost_logged:
            self.get_logger().error(f"PX4 left offboard (nav_state {self.status.nav_state}, failsafe "
                                    f"{self.status.failsafe}): PX4 holds the vehicle, call ~/hold to resume")
            self._offboard_lost_logged = True
        self.publish_flags(unlocked, home_req)

    def ev_step(self, t, cmd):
        """EV loss handler (module doc); True while it flies the drone (the caller locks the arm)"""
        if not self.ev_enabled or self.t_ev is None or self.mode in ("EV_LANDED", "KILLED"):
            return False
        landing = self.mode == "LANDING" and self.seq.state != "COMMIT" and not (cmd is not None and cmd.land)
        flying = self.mode == "EV_LOSS" or (self.armed() and self.released()
                                            and (self.mode in ("TAKEOFF", "FOLLOW") or landing))
        h = self.ev_loss
        before = h.state
        rng = self.range
        # touchdown: land detector, or the skids within 2 cm of the surface under the distance sensor (the ground
        # monitor's 8 cm margin disarmed 6 cm over the table in the first test)
        h_rng = self.monitor.range_height(rng, self.tilt)
        contact = self.landed or self.ground_contact or (h_rng is not None and h_rng < 0.02)
        pos_ok = bool(self.pos.xy_valid) and not self.pos_invalid
        # the last /task/state, without a timeout: task_manager publishes at 10 Hz but is silent while it executes the
        # pick motion (blocking); a task_manager dead in a pick state counts as picking (the climb is bounded)
        picking = self.task_state.split(":")[0].split(" ")[0] in PICK_STATES
        state = h.update(t, flying, t - self.t_ev, pos_ok, float(self.pos.z), rng, contact,
                         z_min=self.floor_to_d(self.max_height), picking=picking)
        if state != before:
            self.get_logger().warn(f"EV loss handler: {before} -> {state} (EV {t - self.t_ev:.2f} s old, xy_valid "
                                   f"{self.pos.xy_valid}, position invalid flag {self.pos_invalid}, z {self.pos.z:+.2f}, z_sp {h.z_sp:+.2f}, range {rng}, "
                                   f"hover thrust {self.hover_thrust:.3f})")
        if before in ("OK", "RECOVERED") and h.active:
            self.ev_mode_before = self.mode
            self.mode = "EV_LOSS"
            self.ev_heading = float(self.pos.heading)
            self.hold = (self.pos.x, self.pos.y, h.z_sp)
            self.alt_hold.reset()
        if state == "RECOVERED" and self.mode == "EV_LOSS":
            self.hold, self.ext_sp = (self.pos.x, self.pos.y, self.pos.z), None
            self.mode, self.ev_lock = "FOLLOW", True
            if self.seq is not None and self.seq.state != "AIRBORNE":
                self.seq._go(t, "AIRBORNE", ev_recovered=True)  # a later ~/land starts a fresh landing
            self.send(*self.hold, self.heading)
            return False
        if state == "LANDED" and self.mode == "EV_LOSS":
            self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)
            self._t_cmd = t
            self.mode, self.seq = "EV_LANDED", None
            return True
        if self.mode == "EV_LANDED":
            if self.armed() and t - self._t_cmd > 1.0:
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0)
                self._t_cmd = t
            return True
        if not h.active:
            return False
        if state == "HOLD_POS":
            self.send(self.hold[0], self.hold[1], h.z_sp, self.ev_heading)
        else:
            dt = 0.05  # the tick
            thrust = self.alt_hold.update(dt, float(self.pos.z), float(self.pos.vz), h.z_sp, self.hover_thrust,
                                          vz_ff=h.descent_speed if state == "DESCEND" else 0.0)
            self.send_attitude(self.ev_heading, thrust)
        return True

    def ground_check(self, t):
        """second layer behind PX4's failure detector (module doc): forced disarm on ground contact / low tilt"""
        if self.mode == "KILLED":
            if self.armed() and t - self._t_cmd > 1.0:
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0, 21196.0)
                self._t_cmd = t
            return
        active = self.armed() and (self.mode in ("FOLLOW", "EV_LOSS") or (
            self.mode == "LANDING" and self.seq is not None and self.seq.state in MONITORED_LANDING))
        pad = self.stand[3] if self.stand else 0.0
        est_h = pad + (self.origin[2] - self.pos.z)  # above the floor
        ev = self.mode == "EV_LOSS"  # contact is the handler's landing there: tilt rule only
        why = self.monitor.update(t, active, (self.landed or self.ground_contact) and not ev,
                                  None if ev else self.range, self.tilt, est_h, hovering=self.mode == "FOLLOW")
        if self.monitor.climb_request > 0:  # contact while hovering (decision 2026-10-29 (a)): climb, then judge
            self.climb_dz -= self.monitor.climb_request
            self.get_logger().warn(f"ground monitor: contact while hovering at sim {t:.2f} s (est {est_h:.3f} m above "
                                   f"the floor): climbing {self.monitor.climb_request:.2f} m, disarm if the contact "
                                   "stays")
            self.monitor.climb_request = 0.0
        if why is None:
            return
        if self.monitor_log_only:  # SITL test only: report the (latched) trip once, keep flying
            if not self._monitor_logged:
                self.get_logger().error(f"ground monitor (log only, SIM): {why} at sim {t:.2f} s (mode {self.mode}): "
                                        "no disarm")
                self._monitor_logged = True
            return
        self.get_logger().error(f"ground monitor: {why} (mode {self.mode}"
                                f"{' / ' + self.seq.state if self.seq else ''}): forced disarm")
        self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0, 21196.0)
        self._t_cmd = t
        self.mode, self.seq = "KILLED", None


def main():
    rclpy.init()
    node = OffboardBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

"""Takeoff / landing sequence of f450_arm with the landing stand (Phase 6 A1), pure logic (no ROS, no MAVSDK).

Used by offboard_bridge (Part B) and by indi_sim/f450_arm_flight.py (MAVSDK test flights, through the
indi_sim/manip_sequence.py shim).
Frame: PX4 local NED, origin = takeoff point = stand pad top (the drone starts on the stand).

States
  GROUND       on the stand, arm locked at home (pick-and-place locked)
  TAKEOFF      climbing, arm locked
  AIRBORNE     arm unlocked: above pad top + arm_unlock_margin AND takeoff hold released (INDI) / in air (PID)
  ARM_HOMING   landing requested: arm locked, commanded home, wait until every joint is within tolerance
  HOMING_FAILED arm not home within arm_home_timeout: no setpoint (the caller holds the position, hover), arm
               still commanded home, no descent; the caller reports the error and waits for a new landing request
  ALIGN        hold the stand setpoint at the current altitude until |xy error| < tolerance for settle_time
  DESCEND      lower the setpoint at descent_speed; |xy error| > tolerance -> REALIGN (stop, hold altitude)
  REALIGN      hold altitude over the stand setpoint until back inside the tolerance (-> ALIGN)
               ALIGN / REALIGN not done within align_timeout (one attempt): climb retry_climb (not above the
               altitude the landing started at) and align again; max_attempts failed attempts -> ABORTED
  ABORTED      landing given up: hold the last setpoint (hover), arm at home; the caller reports the error
  COMMIT       below wall top + commit_margin: PX4 Land, the stand walls guide the skids (no more checks: the
               walls push the drone, a tolerance check here would bounce it off the stand)
  LANDED       disarmed
"""

import math
from dataclasses import dataclass, field


@dataclass
class Command:
    arm_unlocked: bool = False     # arm / pick-and-place may leave home
    arm_home: bool = False         # command the arm home now
    setpoint: tuple = None         # (n, e, d) local NED position setpoint, None = keep the current mode
    land: bool = False             # switch to PX4 Land


@dataclass
class Sequencer:
    stand_ne: tuple                # stand setpoint (n, e) in local NED (stand centre + test offset)
    wall_top: float                # wall top above the pad top [m]
    tolerance_xy: float = 0.05
    settle_time: float = 1.0
    descent_speed: float = 0.3
    commit_margin: float = 0.10
    arm_home_tolerance: float = 0.03
    arm_home_timeout: float = 10.0
    arm_unlock_margin: float = 0.30
    align_timeout: float = 15.0
    retry_climb: float = 0.30
    max_attempts: int = 3
    failed_attempts: int = 0
    state: str = "GROUND"
    events: list = field(default_factory=list)
    _t_state: float = 0.0
    _t_inside: float = None
    _z_sp: float = 0.0
    _t_last: float = None
    _t_align: float = 0.0          # start of the current alignment attempt
    _z_top: float = 0.0            # altitude (NED d) the landing started at: retries never climb above it

    def _go(self, t, state, **info):
        self.events.append({"t": round(t, 3), "from": self.state, "to": state, **info})
        self.state = state
        self._t_state = t

    @property
    def commit_height(self):
        """height above the pad top below which the descent is committed"""
        return self.wall_top + self.commit_margin

    def takeoff(self, t):
        if self.state == "GROUND":
            self._go(t, "TAKEOFF")

    def request_landing(self, t):
        if self.state in ("TAKEOFF", "AIRBORNE", "HOMING_FAILED"):
            self._go(t, "ARM_HOMING")

    def update(self, t, pos_ned, takeoff_released, armed, arm_err_home):
        """pos_ned: estimated position; takeoff_released: INDI takeoff hold released (PID: in air);
        arm_err_home: max joint error to the home pose [rad]. Returns a Command."""
        n, e, d = pos_ned
        height = -d  # above the pad top
        err = math.hypot(n - self.stand_ne[0], e - self.stand_ne[1])
        dt = 0.0 if self._t_last is None else t - self._t_last
        self._t_last = t
        cmd = Command()
        s = self.state
        if s == "GROUND":
            pass
        elif s == "TAKEOFF":
            if height >= self.arm_unlock_margin and takeoff_released:
                self._go(t, "AIRBORNE", height=round(height, 3))
        elif s == "AIRBORNE":
            cmd.arm_unlocked = True
        elif s == "ARM_HOMING":
            cmd.arm_home = True
            if arm_err_home < self.arm_home_tolerance:
                self._z_sp = self._z_top = d
                self._t_inside = None
                self._t_align = t
                self._go(t, "ALIGN", arm_err=round(arm_err_home, 4), height=round(height, 3))
            elif t - self._t_state > self.arm_home_timeout:
                self._go(t, "HOMING_FAILED", arm_err=round(arm_err_home, 4), height=round(height, 3))
        elif s in ("ALIGN", "REALIGN") and t - self._t_align > self.align_timeout:
            self.failed_attempts += 1
            self._t_inside = None
            self._t_align = t
            if self.failed_attempts >= self.max_attempts:
                self._go(t, "ABORTED", err=round(err, 4), height=round(height, 3), attempts=self.failed_attempts)
            else:
                self._z_sp = max(self._z_sp - self.retry_climb, self._z_top)
                self._go(t, "ALIGN", err=round(err, 4), height=round(height, 3), attempts=self.failed_attempts,
                         retry_height=round(-self._z_sp, 3))
            cmd.setpoint = (*self.stand_ne, self._z_sp)
        elif s in ("ALIGN", "REALIGN"):
            cmd.setpoint = (*self.stand_ne, self._z_sp)
            if err < self.tolerance_xy:
                self._t_inside = self._t_inside if self._t_inside is not None else t
                if s == "REALIGN":
                    self._go(t, "ALIGN", err=round(err, 4))
                elif t - self._t_inside >= self.settle_time:
                    self._go(t, "DESCEND", err=round(err, 4), height=round(height, 3))
            else:
                self._t_inside = None
        elif s == "DESCEND":
            if err > self.tolerance_xy:
                self._z_sp = d  # stop and hold the altitude reached
                self._t_inside = None
                self._t_align = t
                self._go(t, "REALIGN", err=round(err, 4), height=round(height, 3))
                cmd.setpoint = (*self.stand_ne, self._z_sp)
            elif height <= self.commit_height:
                self._go(t, "COMMIT", err=round(err, 4), height=round(height, 3))
                cmd.land = True
            else:
                self._z_sp = min(self._z_sp + self.descent_speed * dt, -self.commit_height + 0.02)
                cmd.setpoint = (*self.stand_ne, self._z_sp)
        elif s == "ABORTED":
            cmd.setpoint = (*self.stand_ne, self._z_sp)
        elif s == "COMMIT":
            cmd.land = True
            if not armed:
                self._go(t, "LANDED")
        if s in ("ARM_HOMING", "HOMING_FAILED", "ALIGN", "REALIGN", "DESCEND", "COMMIT", "LANDED", "ABORTED"):
            cmd.arm_home = True
        return cmd

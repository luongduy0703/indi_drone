"""Loss of external vision handler of offboard_bridge (P7-1 decision 1, 2026-10-28), pure python (unit tested).

Without vision PX4 dead-reckons the horizontal position on the IMU, and after EKF2_NOAID_TOUT (airframe 4024: 2 s)
reports it invalid; offboard position control then cannot run and PX4 falls back to Descend (no horizontal hold, P7-1
2b: 1.1 m drift, fell onto the table / floor). The handler, active while the drone flies:
  1. EV missing or stale for > timeout (0.3 s): LOST. The bridge homes the arm and stops the pick at once (arm lock).
     Height: the height at the detection, raised by up to max_climb when the distance sensor sees a surface closer
     than safe_range (arm near the table); never above the bridge's max_height (indoors, no position: no climbing).
     The climb (decision 2026-10-28): at once if picking and the range is short, otherwise only once EV has been
     missing for > LATE_CLIMB s (a short gap: the arm homes, the height stays). EV back (with a valid position) while
     waiting for the recovery cancels the late climb: the setpoint returns to the height at the detection (decision
     2026-10-29; the picking climb stays, the arm may still be near the table).
  2. HOLD_POS while PX4 still has a horizontal position (dead reckoning) for at most POS_HOLD s: offboard position
     hold, then HOLD_ALT: offboard attitude, level, heading kept, the thrust from AltitudeHold on the PX4 height
     (barometer without vision). The switch comes before PX4 invalidates the position (1.5 s after the last sample).
  3. EV back for recover_time with a valid PX4 position (pos_ok: xy_valid and the failsafe flag
     local_position_invalid cleared, which comes later than xy_valid), at most `wait` s after the detection:
     RECOVERED (the bridge holds the current position, the arm stays home).
  4. Otherwise DESCEND: the height setpoint goes down at descent_speed (attitude mode, level) until contact (land
     detector or the distance sensor) for CONTACT_TIME s: LANDED (the bridge disarms).
EV coming back during DESCEND still recovers (the descent stops and the drone holds there).
"""

import math
from dataclasses import dataclass, field

G = 9.81
# s after the detection in position hold at most: PX4 flagged the position invalid 1.5 s after the last EV sample in
# SITL (EKF2_NOAID_TOUT 2 s), the detection comes at 0.3 s
POS_HOLD = 0.5
LATE_CLIMB = 1.0     # s of EV missing before the climb when not picking at the detection
CONTACT_TIME = 0.5   # s of contact before LANDED


@dataclass
class AltitudeHold:
    """height loop for offboard attitude mode, PX4 local NED (z down): z -> vz setpoint (P) -> vertical acceleration
    (PI, the PX4 multicopter defaults MPC_Z_P 1, MPC_Z_VEL_P_ACC 4, MPC_Z_VEL_I_ACC 2) -> collective thrust with the
    hover thrust (PX4 hover thrust estimate) as feed-forward. Level attitude: no tilt correction."""
    kp: float = 1.0
    kv: float = 4.0
    ki: float = 2.0
    vz_max: float = 0.5        # m/s
    thrust_min: float = 0.1
    thrust_max: float = 0.9
    integ: float = 0.0
    vz_sp: float = field(default=0.0, init=False)

    def reset(self):
        self.integ = 0.0

    def update(self, dt, z, vz, z_sp, hover_thrust, vz_ff=0.0):
        """-> normalised collective thrust (positive up, PX4 thrust_body[2] = -thrust)"""
        self.vz_sp = max(-self.vz_max, min(self.vz_max, self.kp * (z_sp - z) + vz_ff))
        e = self.vz_sp - vz
        acc_down = self.kv * e + self.integ
        thrust = hover_thrust * (1.0 - acc_down / G)
        # no wind-up: at a thrust limit integrate only back toward the range (e < 0: more thrust)
        if not (thrust >= self.thrust_max and e < 0) and not (thrust <= self.thrust_min and e > 0):
            self.integ += self.ki * e * dt
        return max(self.thrust_min, min(self.thrust_max, thrust))


@dataclass
class EvLossHandler:
    timeout: float = 0.3         # s without EV -> LOST
    wait: float = 3.0            # s from the detection for EV to come back before DESCEND
    max_climb: float = 0.25      # m
    safe_range: float = 0.65     # m, distance sensor reading below which the arm is near a surface (climb)
    descent_speed: float = 0.3   # m/s
    recover_time: float = 0.5    # s of EV back (and a valid PX4 position) before RECOVERED
    state: str = "OK"
    t_lost: float = None
    z_sp: float = None           # PX4 local NED height setpoint
    _t_back: float = None
    _t_contact: float = None
    _t_last: float = None
    _z_hold: float = None        # height at the detection
    _climbed: bool = False
    _late: bool = False          # the climb came late (not picking): cancelled when EV comes back

    def climb(self, rng):
        """climb [m] for a distance sensor reading (None: no reading, no climb)"""
        if rng is None or not math.isfinite(rng):
            return 0.0
        return max(0.0, min(self.max_climb, self.safe_range - rng))

    def update(self, t, flying, ev_age, pos_ok, z, rng=None, contact=False, z_min=-math.inf, picking=False):
        """t: s; flying: armed and airborne under the bridge; ev_age: s since the last EV sample (inf: none);
        pos_ok: PX4 horizontal position usable (xy_valid, not local_position_invalid); z: PX4 local NED height;
        rng: distance sensor [m]; contact: land detector / distance sensor contact; z_min: the most negative z
        allowed (max_height); picking: the pick phase (the arm moving to the object). -> state"""
        dt = 0.0 if self._t_last is None else t - self._t_last
        self._t_last = t
        if self.state == "LANDED":
            return self.state
        if self.state in ("OK", "RECOVERED"):
            if not flying or ev_age <= self.timeout:
                return self.state
            self.state, self.t_lost = "HOLD_POS", t
            self._z_hold, self._climbed, self._late = z, False, False
            self.z_sp = z
            if picking and self.climb(rng) > 0.0:
                self.z_sp, self._climbed = max(z_min, z - self.climb(rng)), True
            self._t_back = self._t_contact = None
        back = ev_age <= self.timeout and pos_ok
        self._t_back = (self._t_back if self._t_back is not None else t) if back else None
        if self._t_back is not None and t - self._t_back >= self.recover_time:
            self.state = "RECOVERED"
            return self.state
        if self.state in ("HOLD_POS", "HOLD_ALT") and self._t_back is not None:
            if self._late:  # EV back while waiting for the recovery: cancel the late climb
                self.z_sp, self._climbed, self._late = self._z_hold, False, False
        elif self.state in ("HOLD_POS", "HOLD_ALT") and not self._climbed and ev_age > LATE_CLIMB:
            self.z_sp, self._climbed = max(z_min, self._z_hold - self.climb(rng)), True
            self._late = self.z_sp != self._z_hold
        if self.state == "HOLD_POS" and (not pos_ok or t - self.t_lost >= POS_HOLD):
            self.state = "HOLD_ALT"
        if self.state in ("HOLD_POS", "HOLD_ALT") and t - self.t_lost >= self.wait:
            self.state = "DESCEND"
        if self.state == "DESCEND":
            self.z_sp += self.descent_speed * dt
            self._t_contact = (self._t_contact if self._t_contact is not None else t) if contact else None
            if self._t_contact is not None and t - self._t_contact >= CONTACT_TIME:
                self.state = "LANDED"
        return self.state

    @property
    def active(self):
        return self.state in ("HOLD_POS", "HOLD_ALT", "DESCEND")

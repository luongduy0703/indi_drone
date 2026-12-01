"""Ground contact / crash monitor of offboard_bridge (Phase 6 B round 4, decision 3), pure python (unit tested).

Second layer only: PX4's failure detector (FD_FAIL_R / P, flight termination, airframe 4022) is the first one, and on
the real drone the RC kill switch comes before both. The failure detector misses a drone that fell and slides on the
floor below its 60 deg (round 4, run b4_nav_flow_pid 005842: 13 s on the floor at ~22 deg with the motors running).

While the monitor is active (the caller: armed and outside the takeoff and the landing phase), it asks for a forced
disarm when
  - contact: the land detector (landed / ground_contact) or the distance sensor (tilt corrected range below
    ground_range + contact_margin, i.e. the skids within contact_margin of a surface) says ground for > contact_time
  - tilt: tilt > tilt_deg for > tilt_time while the height (range or estimate, the lower) is < low_height
Both conditions must hold without a break; the first trip latches.
Hovering (the caller: offboard_bridge FOLLOW, decision 2026-10-29 (a)): the first contact asks for a climb instead
(climb_request = contact_climb m, read and cleared by the caller): a contact while hovering comes from a height
estimate error, not from a landing. The contact rule then disarms only if the contact is still there climb_time s
later and lasts contact_time more (one climb per active period).
"""

import math
from dataclasses import dataclass


@dataclass
class GroundMonitor:
    contact_time: float = 1.0      # s
    tilt_deg: float = 20.0         # deg
    tilt_time: float = 2.0         # s
    low_height: float = 0.5        # m above the surface under the drone
    ground_range: float = 0.185    # m, range with the drone level on a flat surface (sensor height above the skids, F450)
    contact_margin: float = 0.08   # m
    contact_climb: float = 0.08    # m, climb on the first contact while hovering (0 = off)
    climb_time: float = 1.0        # s for the climb before the contact rule counts again
    climb_request: float = 0.0     # m, set on the contact while hovering, cleared by the caller
    _climbed: bool = False
    tripped: str = None            # reason of the trip (latched)
    _t_contact: float = None
    _t_tilt: float = None

    def range_height(self, rng, tilt_deg):
        """skid height above the surface under the sensor from the range (None if no valid range)"""
        if rng is None or not math.isfinite(rng) or rng <= 0.0:
            return None
        return rng * math.cos(math.radians(min(tilt_deg, 89.0))) - self.ground_range

    def update(self, t, active, landed, rng, tilt_deg, est_height=None, hovering=False):
        """t: s; active: armed, outside takeoff / landing; landed: land detector landed or ground_contact;
        rng: distance sensor reading [m] (None / inf = no reading); est_height: estimated height above the floor;
        hovering: holding a position in flight (climb first, module doc). -> reason (str) once tripped, else None"""
        if self.tripped is not None:
            return self.tripped
        if not active:
            self._t_contact = self._t_tilt = None
            self._climbed = False
            return None
        h_rng = self.range_height(rng, tilt_deg)
        contact = landed or (h_rng is not None and h_rng < self.contact_margin)
        if contact and hovering and self.contact_climb > 0 and not self._climbed:
            self._climbed, self.climb_request = True, self.contact_climb
            self._t_contact = t + self.climb_time  # the contact time counts after the climb
        elif contact:
            self._t_contact = self._t_contact if self._t_contact is not None else t
            if t - self._t_contact > self.contact_time:
                src = "land detector" if landed else f"range {rng:.3f} m"
                self.tripped = f"ground contact for > {self.contact_time:.1f} s in flight ({src})"
                return self.tripped
        else:
            self._t_contact = None
        heights = [h for h in (h_rng, est_height) if h is not None and math.isfinite(h)]
        low = bool(heights) and min(heights) < self.low_height
        if low and tilt_deg > self.tilt_deg:
            self._t_tilt = self._t_tilt if self._t_tilt is not None else t
            if t - self._t_tilt > self.tilt_time:
                self.tripped = (f"tilt {tilt_deg:.0f} deg > {self.tilt_deg:.0f} deg for > {self.tilt_time:.1f} s at "
                                f"{min(heights):.2f} m")
                return self.tripped
        else:
            self._t_tilt = None
        return None

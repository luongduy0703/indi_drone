"""Landed-on-the-stand verdict from the drone's own data (P7-1 decision 2026-10-29 item 2), shared by mission.py and the
offline re-check (indi_sim/recheck_stand_verdict.py).

One distance sensor reading is not enough: with the long gear (gear_ext 0.155) the beam passes the stand wall edge and
reads 0.107 m (wall top) or 0.510 m (floor beside the stand) depending on mm of xy / yaw at the touchdown, constant
for the whole landing (12 gear_touch logs 2026-10-29: 7 / 5). The verdict combines:
  attitude   land detector, disarmed, upright now, never flipped (beyond flip_deg) or terminated: decides alone, as
             before (a flipped drone can have an estimate next to the stand, round 3)
  location   two votes, each "on" / "off" / None (no opinion):
             range  median over >= 1 s vs the known readings: on the stand = the median before the takeoff or the
                    floor beside the stand (r_floor + stand_z, r_floor: the reading level on the floor with the standard
                    gear = monitor.ground_range 0.20, stand_z = pad + gear_ext from /manip/stand); beside it on the floor
                    = r_floor + stand_z - pad
             ev     the estimate (EV / mocap fused): xy from the stand centre and z vs the takeoff point (on the floor
                    the drone sits pad lower)
             off the stand only when every vote with an opinion says "off" (and one does); a disagreement or no opinion
             is "uncertain" (reported, not a failure)
"""
import math

PAD = 0.15809        # m, gz/models/arm_stand/design.json pad_height
R_FLOOR = 0.20       # m, distance sensor level on the floor, standard gear (offboard_bridge monitor.ground_range)


def median(xs):
    xs = sorted(x for x in xs if x is not None and math.isfinite(x))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def range_vote(r_med, r_stand_med, stand_z, tol=0.04, pad=PAD, r_floor=R_FLOOR):
    """'on' / 'off' / None from the median reading after the touchdown"""
    if r_med is None:
        return None
    on = [r for r in (r_stand_med, r_floor + stand_z if stand_z is not None else None) if r is not None]
    off = r_floor + stand_z - pad if stand_z is not None else None
    if any(abs(r_med - r) < tol for r in on):
        return "on"
    if off is not None and abs(r_med - off) < tol:
        return "off"
    return None


def ev_vote(xy_from_stand, dz_down, xy_on=0.10, xy_off=0.25, pad=PAD):
    """'on' / 'off' / None; dz_down: estimate z now - z at the takeoff (NED, + = lower)"""
    if xy_from_stand is None or dz_down is None:
        return None
    if xy_from_stand > xy_off or dz_down > 0.5 * pad:
        return "off"
    if xy_from_stand < xy_on and abs(dz_down) < 0.5 * pad:
        return "on"
    return None


def verdict(land_detected, disarmed, tilt_deg, max_tilt_deg, terminated, r_med, r_stand_med, stand_z,
            xy_from_stand, dz_down, flip_deg=60.0, upright_deg=10.0, tol_range=0.04):
    """-> dict (module doc); on_stand: attitude ok and not every location vote 'off'"""
    flipped = max_tilt_deg > flip_deg or tilt_deg > flip_deg or bool(terminated)
    attitude_ok = bool(land_detected) and bool(disarmed) and not flipped and tilt_deg < upright_deg
    votes = {"range": range_vote(r_med, r_stand_med, stand_z, tol_range), "ev": ev_vote(xy_from_stand, dz_down)}
    said = [v for v in votes.values() if v is not None]
    off_stand = bool(said) and all(v == "off" for v in said)
    return {"attitude_ok": attitude_ok, "flipped": flipped, "votes": votes, "off_stand": off_stand,
            "uncertain": not said or len(set(said)) > 1, "on_stand": attitude_ok and not off_stand}

"""Pre-takeoff checks of offboard_bridge, pure python (unit tested).

rate_mode_check: the rate controller PX4 is running (indi_status.mode, not only the MC_RATE_MODE parameter in
mode_requested) must be the one asked for, and INDI must not be latched in fault. mc_rate_control publishes
indi_status every rate loop, mode PID when the INDI rotor geometry is invalid (round 4; before, it stopped publishing
and the last message still said INDI). The status must still be fresh: a stale one means the link or PX4 failed.
"""

MODE_NAMES = {0: "PID", 1: "INDI"}


def rate_mode_check(indi, expected, age=0.0, max_age=0.5):
    """indi: last IndiStatus (or None), expected: 0 / 1 asked through ~/set_indi, None = whatever MC_RATE_MODE says,
    age: s since it was received. -> (ok, message)"""
    if indi is None:
        return False, "no indi_status from PX4"
    if age > max_age:
        return False, f"indi_status {age:.1f} s old (PX4 publishes it every rate loop: link or PX4 problem)"
    if indi.fault:
        return False, "INDI fault latched (PX4 falls back to PID until disarm)"
    want = indi.mode_requested if expected is None else expected
    if indi.mode_requested != want:
        return False, (f"MC_RATE_MODE is {indi.mode_requested}, asked {want} ({MODE_NAMES.get(want, want)}): "
                       "parameter not applied")
    if indi.mode != want:
        return False, (f"rate controller running {MODE_NAMES.get(indi.mode, indi.mode)}, "
                       f"asked {MODE_NAMES.get(want, want)}")
    return True, f"rate controller {MODE_NAMES.get(want, want)}"

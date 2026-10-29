import math

from aerial_manip_sim.ground_monitor import GroundMonitor


def run(mon, samples, dt=0.05):
    """samples: list of (active, landed, range, tilt, est_height) per step -> first trip time, reason"""
    for k, s in enumerate(samples):
        r = mon.update(k * dt, *s)
        if r is not None:
            return k * dt, r
    return None, None


def test_hover_over_the_table_does_not_trip():
    # work position: range to the table top ~0.42 m, estimate 1.34 m above the floor
    assert run(GroundMonitor(), [(True, False, 0.42, 3.0, 1.34)] * 200) == (None, None)


def test_floor_slide_trips_on_range_contact():
    # round 4 run 005842: 0.249 m at 22 deg on the floor, land detector silent
    t, why = run(GroundMonitor(), [(True, False, 0.249, 22.0, 0.0)] * 100)
    assert t is not None and 1.0 < t <= 1.1 and "range" in why


def test_land_detector_contact_trips():
    t, why = run(GroundMonitor(), [(True, True, None, 2.0, 0.5)] * 100)
    assert 1.0 < t <= 1.1 and "land detector" in why


def test_short_contact_does_not_trip():
    s = ([(True, False, 0.2, 0.0, 0.0)] * 15 + [(True, False, 0.6, 0.0, 0.6)]) * 10
    assert run(GroundMonitor(), s) == (None, None)


def test_inactive_never_trips_and_resets():
    s = [(False, True, 0.2, 30.0, 0.0)] * 100 + [(True, False, 0.6, 0.0, 0.6)] * 10
    assert run(GroundMonitor(), s) == (None, None)


def test_tilt_low_trips_after_tilt_time():
    # no range, 0.3 m up, 25 deg: contact rule silent, tilt rule after 2 s
    t, why = run(GroundMonitor(), [(True, False, math.inf, 25.0, 0.3)] * 100)
    assert 2.0 < t <= 2.1 and "tilt" in why


def test_tilt_high_up_does_not_trip():
    assert run(GroundMonitor(), [(True, False, math.inf, 25.0, 1.3)] * 100) == (None, None)


def test_trip_latches():
    mon = GroundMonitor()
    run(mon, [(True, True, None, 0.0, 0.0)] * 30)
    assert mon.update(10.0, False, False, None, 0.0, 1.0) is not None


def test_contact_while_hovering_climbs_first_then_trips_if_still_in_contact():
    mon = GroundMonitor(contact_margin=0.03, ground_range=0.355)
    assert mon.update(0.0, True, False, 0.37, 0.0, 1.0, hovering=True) is None
    assert mon.climb_request == 0.08
    mon.climb_request = 0.0
    t = 0.0
    while t < 1.9:  # climb time + contact time (2 s): still no trip
        t += 0.05
        assert mon.update(t, True, False, 0.37, 0.0, 1.0, hovering=True) is None
    assert mon.update(2.1, True, False, 0.37, 0.0, 1.0, hovering=True) is not None
    assert mon.climb_request == 0.0  # one climb only


def test_climb_clears_the_contact_no_trip():
    mon = GroundMonitor(contact_margin=0.03, ground_range=0.355)
    s = [(True, False, 0.37, 0.0, 1.0)] * 5 + [(True, False, 0.45, 0.0, 1.1)] * 100
    for k, x in enumerate(s):
        assert mon.update(k * 0.05, *x, hovering=True) is None
    assert mon.climb_request == 0.08


def test_no_climb_outside_the_hover():
    mon = GroundMonitor()
    t, why = run(mon, [(True, False, 0.249, 22.0, 0.0)] * 100)
    assert mon.climb_request == 0.0 and why is not None

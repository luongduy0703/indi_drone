import math

from aerial_manip_sim.ev_loss import CONTACT_TIME, POS_HOLD, AltitudeHold, EvLossHandler

DT = 0.05


def run(h, t0, t1, **kw):
    t, states = t0, []
    while t < t1 - 1e-9:
        states.append(h.update(t, **kw))
        t += DT
    return t, states


def test_short_gap_does_nothing():
    h = EvLossHandler()
    _, s = run(h, 0.0, 1.0, flying=True, ev_age=0.25, pos_ok=True, z=-1.3)
    assert set(s) == {"OK"}


def test_not_flying_does_nothing():
    h = EvLossHandler()
    _, s = run(h, 0.0, 5.0, flying=False, ev_age=math.inf, pos_ok=False, z=0.0)
    assert set(s) == {"OK"}


def test_lost_holds_position_then_altitude_then_descends_and_lands():
    h = EvLossHandler()
    t, s = run(h, 0.0, POS_HOLD - 0.01, flying=True, ev_age=1.0, pos_ok=True, z=-1.3)
    assert set(s) == {"HOLD_POS"} and h.z_sp == -1.3
    t, s = run(h, t, h.wait - 0.01, flying=True, ev_age=2.0, pos_ok=True, z=-1.3)
    assert s[-1] == "HOLD_ALT"
    t, s = run(h, t, h.wait + 1.0, flying=True, ev_age=4.0, pos_ok=False, z=-1.3)
    assert s[-1] == "DESCEND" and -1.3 < h.z_sp < -0.9  # 1 s at 0.3 m/s
    t, s = run(h, t, t + CONTACT_TIME - 0.1, flying=True, ev_age=5.0, pos_ok=False, z=-0.2, contact=True)
    assert s[-1] == "DESCEND"
    _, s = run(h, t, t + 0.2, flying=True, ev_age=5.0, pos_ok=False, z=-0.2, contact=True)
    assert s[-1] == "LANDED"
    assert h.update(100.0, flying=True, ev_age=0.0, pos_ok=True, z=-0.2) == "LANDED"


def test_position_invalid_switches_to_altitude_hold_at_once():
    h = EvLossHandler()
    h.update(0.0, flying=True, ev_age=0.5, pos_ok=True, z=-1.3)
    assert h.update(0.1, flying=True, ev_age=0.6, pos_ok=False, z=-1.3) == "HOLD_ALT"


def test_climb_at_once_when_picking_near_a_surface_capped_and_below_max_height():
    h = EvLossHandler()
    h.update(0.0, flying=True, ev_age=0.5, pos_ok=True, z=-1.3, rng=0.42, picking=True)
    assert abs(h.z_sp - (-1.3 - 0.23)) < 1e-9
    h = EvLossHandler()
    h.update(0.0, flying=True, ev_age=0.5, pos_ok=True, z=-1.3, rng=0.1, picking=True)
    assert abs(h.z_sp - (-1.55)) < 1e-9  # max_climb
    h = EvLossHandler()
    h.update(0.0, flying=True, ev_age=0.5, pos_ok=True, z=-1.3, rng=0.1, z_min=-1.5, picking=True)
    assert h.z_sp == -1.5
    h = EvLossHandler()
    h.update(0.0, flying=True, ev_age=0.5, pos_ok=True, z=-1.3, rng=1.2, picking=True)  # over the floor: no climb
    assert h.z_sp == -1.3


def test_not_picking_climbs_only_after_one_second_without_ev():
    h = EvLossHandler()
    h.update(0.0, flying=True, ev_age=0.35, pos_ok=True, z=-1.3, rng=0.42)  # not picking: hold the height
    assert h.z_sp == -1.3
    h.update(0.6, flying=True, ev_age=0.95, pos_ok=True, z=-1.31, rng=0.42)
    assert h.z_sp == -1.3
    h.update(0.7, flying=True, ev_age=1.05, pos_ok=True, z=-1.31, rng=0.42)  # > 1 s: climb from the held height
    assert abs(h.z_sp - (-1.3 - 0.23)) < 1e-9
    h.update(0.8, flying=True, ev_age=1.15, pos_ok=True, z=-1.4, rng=0.5)  # once only
    assert abs(h.z_sp - (-1.3 - 0.23)) < 1e-9


def test_ev_back_cancels_the_late_climb_but_not_the_picking_climb():
    h = EvLossHandler()
    t, _ = run(h, 0.0, 1.0, flying=True, ev_age=1.1, pos_ok=True, z=-1.3, rng=0.42)  # late climb
    assert abs(h.z_sp - (-1.3 - 0.23)) < 1e-9
    t, s = run(h, t, t + 0.2, flying=True, ev_age=0.0, pos_ok=True, z=-1.35, rng=0.45)  # EV back, waiting
    assert s[-1] == "HOLD_ALT" and h.z_sp == -1.3
    t, s = run(h, t, t + h.recover_time, flying=True, ev_age=0.0, pos_ok=True, z=-1.33, rng=0.45)
    assert s[-1] == "RECOVERED" and h.z_sp == -1.3
    h = EvLossHandler()  # picking: the climb stays when EV comes back
    h.update(0.0, flying=True, ev_age=0.35, pos_ok=True, z=-1.3, rng=0.42, picking=True)
    run(h, 0.05, 0.3, flying=True, ev_age=0.0, pos_ok=True, z=-1.4, rng=0.5)
    assert abs(h.z_sp - (-1.53)) < 1e-9


def test_short_gap_not_picking_recovers_without_climbing():
    h = EvLossHandler()
    t, _ = run(h, 0.0, 0.6, flying=True, ev_age=0.6, pos_ok=True, z=-1.3, rng=0.42)
    t, s = run(h, t, t + h.recover_time + 2 * DT, flying=True, ev_age=0.0, pos_ok=True, z=-1.3, rng=0.42)
    assert s[-1] == "RECOVERED" and h.z_sp == -1.3


def test_ev_back_recovers_only_with_a_valid_position():
    h = EvLossHandler()
    t, _ = run(h, 0.0, 1.5, flying=True, ev_age=1.0, pos_ok=False, z=-1.3)
    t, s = run(h, t, t + 1.0, flying=True, ev_age=0.0, pos_ok=False, z=-1.3)  # EKF not fusing yet
    assert s[-1] == "HOLD_ALT"
    t, s = run(h, t, t + h.recover_time + 2 * DT, flying=True, ev_age=0.0, pos_ok=True, z=-1.3)
    assert s[-1] == "RECOVERED"
    _, s = run(h, t, t + 0.5, flying=True, ev_age=0.5, pos_ok=True, z=-1.3)  # lost again
    assert s[-1] == "HOLD_POS"


def test_ev_back_during_descent_recovers():
    h = EvLossHandler()
    t, _ = run(h, 0.0, h.wait + 0.5, flying=True, ev_age=9.0, pos_ok=False, z=-1.3)
    assert h.state == "DESCEND"
    _, s = run(h, t, t + h.recover_time + 2 * DT, flying=True, ev_age=0.0, pos_ok=True, z=-1.2)
    assert s[-1] == "RECOVERED"


def test_altitude_hold_settles_on_a_point_mass():
    """point mass with thrust T: acc_down = g (1 - T / hover); start 0.2 m low, wrong hover guess (0.5 vs 0.6)"""
    a = AltitudeHold()
    hover, z, vz = 0.6, -1.1, 0.0
    for _ in range(int(10 / 0.01)):
        T = a.update(0.01, z, vz, -1.3, 0.5)
        vz += 9.81 * (1 - T / hover) * 0.01
        z += vz * 0.01
    assert abs(z + 1.3) < 0.01 and abs(vz) < 0.01


def test_altitude_hold_limits():
    a = AltitudeHold()
    assert a.update(0.01, 0.0, 0.0, -10.0, 0.6) > 0.6  # 10 m low: climb at vz_max only
    assert abs(a.vz_sp + a.vz_max) < 1e-9
    assert a.update(0.01, -1.0, 3.0, -1.0, 0.6) == a.thrust_max  # falling at 3 m/s
    a = AltitudeHold()
    for _ in range(1000):  # saturated low for 10 s (climbing at 3 m/s, 10 m too high): no integrator wind-up
        assert a.update(0.01, -10.0, -3.0, 0.0, 0.6) == a.thrust_min
    assert a.update(0.01, -1.0, 0.0, -1.0, 0.6) > 0.3

"""pytest test/test_joint_limits.py (needs the generated indi_sim model: python3 gz/f450_arm/make_f450_arm.py)"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from aerial_manip_sim.joint_limits import JointLimits, RateLimiter, profile, trapezoid

URDF = Path.home() / "INDI_drone/indi_sim/gz/models/f450_arm/arm_f450.urdf"
CFG = Path(__file__).resolve().parents[1] / "config" / "joint_limits.yaml"
needs_model = pytest.mark.skipif(not URDF.exists(), reason="f450_arm model not generated")
HOME = [0.0, 0.524, -1.571, 0.0]
STRETCHED = [0.0, 1.5708, 0.0, 0.0]


def lim(thrust=False):
    """thrust False: the fixed capacity_nm (the approved P7-0 / P7-1 tables), True: the T/W model of the config"""
    cfg = yaml.safe_load(CFG.read_text())
    if not thrust:
        cfg.pop("thrust", None)
    return JointLimits(URDF.read_text(), cfg)


@needs_model
def test_limits_follow_the_approved_table():
    m = lim()
    # F450 capacity 3.70 / 3.70 / 0.419 N m (x500_arm approved table: 0.27 rad/s, 7.7 rad/s^2; 2.32 rad/s, 66.4 rad/s^2)
    v, a = m.limits(STRETCHED)  # J1 at the largest inertia: 0.40 rad/s, 11.3 rad/s^2
    assert v[0] == pytest.approx(0.396, abs=0.01) and a[0] == pytest.approx(11.3, abs=0.1)
    # J2 / J3 share the pitch budget by inertia (P7-1 decision 1): the same limits, 2.78 rad/s and 79.5 rad/s^2
    assert v[1] == pytest.approx(2.78, abs=0.02) and a[1] == pytest.approx(79.5, abs=0.5)
    assert v[2] == pytest.approx(v[1]) and a[2] == pytest.approx(a[1])
    assert v[3] == pytest.approx(6.98) and np.isinf(a[3])
    vh, ah = m.limits(HOME)  # J1 at home (I 0.0014): far less restrictive, J2 / J3 do not depend on the pose
    assert vh[0] > 3.0 and ah[0] > 90 and vh[1] == v[1] and ah[1] == a[1]


@needs_model
def test_pitch_joints_together_stay_within_the_budget():
    """P7-1 decision 1: J2 and J3 at their acceleration / speed limits at once, worst inertias: the summed reaction
    (I a, and I v / rise_time) is the pitch budget"""
    m = lim()
    v, a = m.limits(HOME)
    budget = m.budget * m.capacity["pitch"]
    inert = [m.fixed["Revolute_Joint_2"], m.fixed["Revolute_Joint_3"]]
    assert sum(i * x for i, x in zip(inert, a[1:3])) == pytest.approx(budget)
    assert sum(i * x / m.rise_time for i, x in zip(inert, v[1:3])) <= budget * 1.0001


def test_trapezoid_time():
    assert trapezoid(1.0, 1.0, np.inf) == pytest.approx(1.0)
    assert trapezoid(1.0, 1.0, 10.0) == pytest.approx(1.1)        # cruise + one ramp time
    assert trapezoid(0.01, 1.0, 10.0) == pytest.approx(2 * np.sqrt(0.001))  # triangular


@needs_model
def test_profile_keeps_the_limits_and_ends_on_the_goal():
    m = lim()
    # a fold-and-swing transit (sharp corners: stops) and a near straight descent (no stop)
    path = [HOME, [0.0, 0.524, -0.9, 0.0], [0.4, 0.6, -0.9, 0.1], [0.4, 0.62, -0.88, 0.1], [0.4, 0.64, -0.86, 0.1]]
    times, points = profile(m, path, dt=0.002)
    q = np.vstack([path[0]] + points)
    t = np.concatenate([[0.0], times])
    np.testing.assert_allclose(q[-1], path[-1])
    v = np.diff(q, axis=0) / np.diff(t)[:, None]
    for k in range(len(v)):
        assert np.all(np.abs(v[k]) <= m.limits(q[k])[0] * 1.02 + 1e-9)
    # speed steps (corners, ramp ends sampled by dt) stay within the speed limit, the step budget
    dv = np.abs(np.diff(v, axis=0))
    for k in range(len(dv)):
        assert np.all(dv[k] <= m.limits(q[k])[0] * 1.02 + 1e-9)
    # acceleration within the limit away from the corners (samples with a speed step > 10 % of the limit)
    h = np.diff(t)
    acc = dv / (0.5 * (h[:-1] + h[1:]))[:, None]  # the last interval is shorter
    smooth = np.all(dv <= 0.1 * m.limits(HOME)[0], axis=1)
    for k in np.flatnonzero(smooth):
        amax = np.minimum(m.limits(q[k])[1], m.limits(q[k + 2])[1])
        assert np.all(acc[k] <= amax * 1.05)
    # a stop at the fold corner: the speed there drops to a few acceleration steps (dt 2 ms)
    k = np.argmin(np.linalg.norm(q - path[1], axis=1))
    speed = np.linalg.norm(v, axis=1)
    assert speed[k - 2:k + 2].min() < 0.1 * speed.max()


@needs_model
def test_profile_stretches_to_the_planned_time():
    times, points = profile(lim(), [HOME, [0.05, 0.6, -1.5, 0.0]], min_time=2.0)
    assert times[-1] == pytest.approx(2.0)
    np.testing.assert_allclose(points[-1], [0.05, 0.6, -1.5, 0.0])


@needs_model
def test_rate_limiter_smooths_a_jump_without_overshoot():
    m = lim()
    rl = RateLimiter(m)
    q0 = np.array([0.0, 1.2, -1.5, 0.0])
    rl.reset(q0)
    target = q0 + [-0.44, 0.07, -0.07, 0.0]  # the P7-0 arm_servo jump (db0_111843, t 47.56 s)
    qs = [rl.step(target, 0.02) for _ in range(200)]
    q = np.vstack([q0] + qs)
    v = np.diff(q, axis=0) / 0.02
    for k in range(len(v)):
        assert np.all(np.abs(v[k]) <= m.limits(q[k])[0] * 1.001 + 1e-9)
    assert np.all(np.abs(np.diff(v[:, 0])) <= m.limits(q0)[1][0] * 0.02 * 1.5)
    np.testing.assert_allclose(q[-1], target)
    assert np.all(q[:, 0] >= target[0] - 1e-12)  # no overshoot


@needs_model
def test_rate_limiter_keeps_the_acceleration_when_the_target_comes_back():
    """P7-0b: the compensation target reversed faster than J1 could brake; stopping dead on it stepped the speed"""
    m = lim()
    rl = RateLimiter(m)
    q0 = np.array([-0.1, 1.2, -1.5, 0.0])
    rl.reset(q0)
    qs = [q0]
    for k in range(60):
        target = q0 + [-0.3, 0, 0, 0] if k < 8 else q0 + [-0.12, 0, 0, 0]  # away, then back towards the joint
        qs.append(rl.step(target, 0.02))
    q = np.vstack(qs)
    d2 = np.abs(q[2:, 0] - 2 * q[1:-1, 0] + q[:-2, 0])
    for k in range(len(d2)):
        assert d2[k] <= m.limits(q[k + 1])[1][0] * 0.02 ** 2 * 1.001 + 1e-12
    np.testing.assert_allclose(q[-1], q0 + [-0.12, 0, 0, 0], atol=1e-9)


@needs_model
def test_rate_limiter_keeps_the_acceleration_when_it_stops_on_a_target_that_reverses():
    """P7-0c: stopping on the target set the speed to 0 although the last step moved; a target that then reverses
    stepped the command by up to 2 a dt^2"""
    m = lim()
    rl = RateLimiter(m)
    q0 = np.array([0.0, 1.2, -1.5, 0.0])
    rl.reset(q0)
    a1 = m.limits(q0)[1][0]
    qs, target = [q0], q0.copy()
    for k in range(80):
        target = target + [0.5 * a1 * 0.02 ** 2 if k < 40 else -0.9 * a1 * 0.02 ** 2, 0, 0, 0]  # slow, then reverses
        qs.append(rl.step(target, 0.02))
    q = np.vstack(qs)
    d2 = np.abs(q[2:, 0] - 2 * q[1:-1, 0] + q[:-2, 0])
    for k in range(len(d2)):
        assert d2[k] <= m.limits(q[k + 1])[1][0] * 0.02 ** 2 * 1.001 + 1e-12


@needs_model
def test_rate_limiter_brakes_within_the_acceleration_onto_a_target():
    """P7-0d: the continuous braking law arrived on the target at full speed and stopped in one step (1.75 a dt);
    jumps of random size and direction, from rest and from motion"""
    m = lim()
    rng = np.random.default_rng(1)
    for _ in range(40):
        rl = RateLimiter(m)
        q0 = np.array([rng.uniform(-0.5, 0.5), rng.uniform(0.2, 1.4), rng.uniform(-1.4, -0.2), 0.0])
        rl.reset(q0)
        first, second = q0 + rng.uniform(-0.6, 0.6, 4), q0 + rng.uniform(-0.6, 0.6, 4)
        qs = [q0]
        for k in range(150):
            target = first if k < 20 else second  # the second jump comes while still moving
            qs.append(rl.step(target, 0.02))
        q = np.vstack(qs)
        d2 = np.abs(q[2:] - 2 * q[1:-1] + q[:-2])
        for k in range(len(d2)):
            amax = m.limits(q[k + 1])[1]
            fin = np.isfinite(amax)
            assert np.all(d2[k][fin] <= amax[fin] * 0.02 ** 2 * 1.001 + 1e-12)
        np.testing.assert_allclose(q[-1], target, atol=1e-9)


def test_stop_speed_is_exact():
    dv, dt = 1.0, 0.02
    for d in np.linspace(0, 0.5, 51):
        v, x, n = float(RateLimiter.stop_speed(np.array(d), np.array(dv), dt)), 0.0, 0
        while v > 1e-12 and n < 100:
            x, v, n = x + v * dt, v - dv, n + 1
        assert x == pytest.approx(d, abs=1e-9)


@needs_model
def test_j1_inertia_table_is_conservative():
    m = lim()
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = [0.0, rng.uniform(0, 1.5708), rng.uniform(-1.5708, 0), 0.0]
        exact = m.inertia("Revolute_Joint_1", q)
        table = m.joint_inertia("Revolute_Joint_1", q)
        assert exact * 0.999 <= table <= exact * 1.25 + 2e-4
    assert m.joint_inertia("Revolute_Joint_1", [0, -0.3, 0.2, 0]) == pytest.approx(
        m.inertia("Revolute_Joint_1", [0, -0.3, 0.2, 0]))  # outside the table: computed


@needs_model
def test_thrust_model_capacity_and_static_moment():
    """F450 T/W review 2026-12-02: capacity from T/W at the landing voltage, the static moment takes its share"""
    m = lim(thrust=True)
    th = m.thrust
    assert th.tw == pytest.approx(1.36, abs=0.01)                 # 0.90 kgf at 11.1 V -> 10.8 V, 2.5 kg
    assert m.capacity["pitch"] == pytest.approx(1.26, abs=0.01)
    assert m.static_utilisation(HOME) < 0.05
    u_fwd = m.static_utilisation(STRETCHED)
    assert 0.6 < u_fwd < 0.8                                      # horizontal forward: ~2/3 of the margin
    assert m.static_utilisation([0.785, 1.5708, 0.0, 0.0]) > u_fwd  # diagonal: roll and pitch on the same motor
    assert m.reach_ok(HOME) and not m.reach_ok(STRETCHED)
    # the reaction budget shrinks with the static moment
    v_home, a_home = m.limits(HOME)
    v_str, a_str = m.limits(STRETCHED)
    assert a_str[1] == pytest.approx(a_home[1] * (1 - u_fwd) / (1 - m.static_utilisation(HOME)), rel=1e-6)


@needs_model
def test_thrust_model_trim_and_voltage():
    cfg = yaml.safe_load(CFG.read_text())
    base = JointLimits(URDF.read_text(), cfg)
    cfg["thrust"]["hover_trim"] = 0.23                            # the real drone's logs 867-933
    trimmed = JointLimits(URDF.read_text(), cfg)
    assert trimmed.static_utilisation(HOME) > 0.5 and not trimmed.reach_ok([0.0, 0.785, -0.785, 0.0])
    cfg["thrust"]["hover_trim"] = 0.0
    cfg["thrust"]["v_land"] = 12.6
    full = JointLimits(URDF.read_text(), cfg)
    assert full.capacity["roll"] > 2 * base.capacity["roll"]
    assert full.static_utilisation(STRETCHED) < base.static_utilisation(STRETCHED)
    cfg["thrust"]["mass"] = 5.0                                   # T/W 0.95 at 12.6 V: no margin
    with pytest.raises(ValueError):
        JointLimits(URDF.read_text(), cfg)

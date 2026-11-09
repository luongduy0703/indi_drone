import math

import numpy as np

from aerial_manip_sim.servo_model import ServoBank, Trajectory


def run(bank, cmd_fn, t_end, rate=200.0, pwm=50.0):
    """cmd_fn(t) -> command, pulses at pwm Hz; -> times, positions"""
    ts, qs, t_pwm = [], [], 0.0
    for k in range(int(t_end * rate) + 1):
        t = k / rate
        if t >= t_pwm - 1e-9:
            bank.pulse(t, cmd_fn(t))
            t_pwm += 1.0 / pwm
        ts.append(t)
        qs.append(bank.step(t).copy())
    return np.array(ts), np.array(qs)


def test_step_60_deg_takes_the_datasheet_time_plus_delay():
    a = math.radians(60)
    t, q = run(ServoBank([0.0], max_speed=6.98, deadband_deg=0.0), lambda t: [a], 0.5)
    t_reach = t[np.argmax(q[:, 0] >= a - 1e-6)]
    assert abs(t_reach - (0.02 + a / 6.98)) < 0.011  # 20 ms delay + 0.15 s


def test_command_delay():
    t, q = run(ServoBank([0.0], deadband_deg=0.0, cmd_delay=0.02), lambda t: [0.1], 0.1)
    assert q[t < 0.019, 0].max() == 0.0 and q[t > 0.025, 0].max() > 0.0


def test_dead_band_ignores_small_commands_and_stops_inside():
    half = math.radians(1.0) / 2
    t, q = run(ServoBank([0.0], deadband_deg=1.0), lambda t: [0.8 * half], 0.3)
    assert q[-1, 0] == 0.0
    t, q = run(ServoBank([0.0], deadband_deg=1.0), lambda t: [0.2], 0.3)
    assert abs(q[-1, 0] - 0.2) <= half + 1e-12


def test_ramp_lag_is_the_delay_plus_pwm_hold():
    # 0.8 rad/s ramp: the servo follows the 50 Hz staircase 20 ms late, lag ~ 20-40 ms (no dead band)
    t, q = run(ServoBank([0.0], deadband_deg=0.0), lambda t: [0.8 * t], 1.0)
    lag = (0.8 * t[t > 0.3] - q[t > 0.3, 0]) / 0.8
    assert 0.015 < lag.mean() < 0.045


def test_trajectory_linear_and_holds():
    tr = Trajectory(10.0, [0.0, 1.0], [1.0, 2.0], [[1.0, 1.0], [1.0, 3.0]])
    assert np.allclose(tr.sample(10.5), [0.5, 1.0])
    assert np.allclose(tr.sample(11.5), [1.0, 2.0])
    assert np.allclose(tr.sample(20.0), [1.0, 3.0]) and tr.end == 12.0


# ---- 2026-11-09: per joint, firmware stage, load sag
def test_per_joint_speed_and_band():
    from aerial_manip_sim.servo_model import per_joint
    assert np.allclose(per_joint(4, 6.98, [0, 3.0, 0, 5.0]), [6.98, 3.0, 6.98, 5.0])
    b = ServoBank([0.0, 0.0], max_speed=[6.98, 3.0], deadband_deg=[0.0, 2.0])
    t, q = run(b, lambda t: [0.3, 0.3], 0.3)
    t1 = t[np.argmax(q[:, 0] >= 0.3 - 1e-9)]
    t2 = t[np.argmax(q[:, 1] >= 0.3 - math.radians(1.0) - 1e-9)]
    assert t1 < t2  # slower joint 2
    t, q = run(ServoBank([0.0, 0.0], deadband_deg=[0.0, 2.0]), lambda t: [math.radians(0.8)] * 2, 0.2)
    assert q[-1, 0] > 0 and q[-1, 1] == 0.0  # 0.8 deg inside joint 2's +-1 deg band


def test_defaults_unchanged():
    a, b = ServoBank([0.0, 0.2], 6.98, 1.0, 0.02), ServoBank([0.0, 0.2])
    ta, qa = run(a, lambda t: [0.5 * math.sin(3 * t), 0.2 + 0.01 * t], 1.0)
    tb, qb = run(b, lambda t: [0.5 * math.sin(3 * t), 0.2 + 0.01 * t], 1.0)
    assert np.array_equal(qa, qb)


def test_firmware_old_ramp_50dps_and_whole_degrees():
    b = ServoBank([0.0], deadband_deg=0.0, firmware="covip_old")
    t, q = run(b, lambda t: [math.radians(30.4)], 1.0)
    reach = t[np.argmax(q[:, 0] >= math.radians(30.0) - 1e-9)]
    assert abs(reach - (0.6 + 0.02)) < 0.03  # 30 deg at 50 deg/s + delay
    assert abs(math.degrees(q[-1, 0]) - 30.0) < 1e-9  # rounded to 1 deg: 30, not 30.4


def test_firmware_new_150dps_and_us_steps():
    b = ServoBank([0.0], deadband_deg=0.0, firmware="covip_new")
    t, q = run(b, lambda t: [math.radians(30.4)], 0.6)
    reach = t[np.argmax(q[:, 0] >= math.radians(30.3))]
    assert abs(reach - (0.2 + 0.02)) < 0.03
    assert abs(math.degrees(q[-1, 0]) - 30.4) < 180 / 2030 / 2 + 1e-9  # J1: one us = 0.089 deg


def test_sag_offsets_the_settled_shaft():
    b = ServoBank([0.0] * 4, deadband_deg=1.0, sag_deg=[0.0, 0.6, 1.8, 1.4])
    t, q = run(b, lambda t: [0.2] * 4, 0.5)
    off = np.degrees(q[-1] - 0.2)
    assert abs(off[0]) <= 0.5 and abs(off[2] - 1.8) <= 0.5 and abs(off[3] - 1.4) <= 0.5


def test_sag_only_with_load():
    b = ServoBank([0.0] * 4, deadband_deg=0.0, sag_deg=[0.0, 0.6, 1.8, 1.4])
    b.load = 0.0
    t, q = run(b, lambda t: [0.2] * 4, 0.3)
    assert np.allclose(q[-1], 0.2)

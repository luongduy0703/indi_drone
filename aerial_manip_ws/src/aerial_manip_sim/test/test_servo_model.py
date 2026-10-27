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

"""pytest test/test_scenarios.py"""

import math

import pytest

from aerial_manip_sim.scenarios import ARM_JOINTS, ScenarioError, build, check_limits

POSES = {"home": {"Revolute_Joint_2": 0.5, "Revolute_Joint_3": -1.5}, "ext": {"Revolute_Joint_2": 1.5,
                                                                            "Revolute_Joint_3": 0.0}}
HOME = POSES["home"]


def test_move_is_a_linear_ramp_and_hold_keeps_the_pose():
    t, arm, _, _ = build([{"type": "move", "pose": "ext", "time": 1.0}, {"type": "hold", "time": 2.0}], POSES, HOME)
    assert t[-1] == pytest.approx(3.0)
    i = min(range(len(t)), key=lambda k: abs(t[k] - 0.5))
    assert arm[i][1] == pytest.approx(1.0)                      # halfway J2 0.5 -> 1.5
    assert arm[-1][1] == pytest.approx(1.5) and arm[-1][2] == pytest.approx(0.0)


def test_sine_frequency_amplitude_and_return():
    t, arm, _, _ = build([{"type": "sine", "joint": "Revolute_Joint_2", "amplitude": 0.3, "freq": 0.5, "cycles": 2}],
                         POSES, HOME, dt=0.01)
    j2 = [q[1] for q in arm]
    assert max(j2) == pytest.approx(0.8, abs=1e-3) and min(j2) == pytest.approx(0.2, abs=1e-3)
    assert t[-1] == pytest.approx(4.0) and j2[-1] == pytest.approx(0.5, abs=1e-9)
    i = min(range(len(t)), key=lambda k: abs(t[k] - 0.5))      # quarter period
    assert j2[i] == pytest.approx(0.8, abs=1e-3)


def test_step_is_one_sample_and_grip_waits():
    t, arm, tg, g = build([{"type": "step", "joint": "Revolute_Joint_1", "delta": 0.2},
                           {"type": "grip", "value": 1.0, "time": 0.5}], POSES, HOME, dt=0.02)
    assert t[1] == pytest.approx(0.02) and arm[1][0] == pytest.approx(0.2)
    assert g[-1] == 1.0 and tg[-1] == pytest.approx(t[-1]) and arm[-1] == arm[1]


def test_errors_and_limits():
    with pytest.raises(ScenarioError):
        build([{"type": "wiggle"}], POSES, HOME)
    _, arm, _, _ = build([{"type": "move", "joints": {"Revolute_Joint_2": 2.0}, "time": 0.1}], POSES, HOME)
    with pytest.raises(ScenarioError):
        check_limits(arm, {"Revolute_Joint_2": (-math.pi / 2, math.pi / 2)})
    assert len(ARM_JOINTS) == 4

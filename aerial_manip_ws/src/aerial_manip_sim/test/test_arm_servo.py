"""pytest test/test_arm_servo.py (needs the generated indi_sim model: python3 gz/f450_arm/make_f450_arm.py)"""

from pathlib import Path

import numpy as np
import pytest
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from aerial_manip_sim.arm_model import ArmModel as FK, rot_axis
from aerial_manip_sim.arm_servo import OneSidedApproach, Plan, PoseFusion, compensate_joints, weight_for_height
from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, ArmModel

URDF = Path.home() / "INDI_drone/indi_sim/gz/models/f450_arm/arm_f450.urdf"
OFF = np.array([0.0, 0.0, -0.13])
needs_model = pytest.mark.skipif(not URDF.exists(), reason="f450_arm model not generated")


def model():
    raw = URDF.read_text()
    return ArmModel(FK(raw).with_world_root(raw, list(OFF)))


def grasp(m):
    """the planner's grasp pose for the Part C ball (task (0, -0.19), 2 cm above the object centre)"""
    return np.array(m.inverse([0.0, -0.19, 0.045]))


@needs_model
def test_nominal_pose_keeps_the_plan():
    m = model()
    q = compensate_joints(m, grasp(m), np.eye(3), OFF, OFF)
    assert np.allclose(q, grasp(m), atol=1e-6)


@needs_model
def test_tool_point_stays_fixed_in_the_table_frame():
    m = model()
    Q = grasp(m)
    target = m.tool_point(list(Q))
    Ra, ta = rot_axis([1, 0, 0], np.radians(2.0)) @ rot_axis([0, 0, 1], np.radians(3.0)), OFF + [0.02, -0.015, 0.01]
    q = compensate_joints(m, Q, Ra, ta, OFF)
    # the compensated arm, mounted at (Ra, ta), puts its tool point on the planned one
    p_arm = m.tool_point(list(q)) - OFF
    assert np.linalg.norm(Ra @ p_arm + ta - target) < 1e-6


def test_plan_sampling_is_linear_from_the_start():
    traj = JointTrajectory(joint_names=ARM_JOINTS)
    traj.points.append(JointTrajectoryPoint(positions=[1.0, 0.0, -1.0, 0.0], time_from_start=Duration(sec=2)))
    p = Plan(10.0, [0.0, 0.0, -1.0, 0.0], traj)
    assert np.allclose(p.sample(11.0), [0.5, 0.0, -1.0, 0.0])
    assert np.allclose(p.sample(20.0), [1.0, 0.0, -1.0, 0.0]) and p.end == 12.0


def test_weight_fades_with_height():
    assert weight_for_height(0.05, 0.09, 0.15) == 1.0
    assert weight_for_height(0.12, 0.09, 0.15) == 0.5
    assert weight_for_height(0.20, 0.09, 0.15) == 0.0


@needs_model
def test_zero_weight_keeps_the_plan():
    m = model()
    q = compensate_joints(m, grasp(m), np.eye(3), OFF + [0.03, 0.0, 0.0], OFF, weight=0.0)
    assert np.allclose(q, grasp(m), atol=1e-6)


@needs_model
def test_clearance_check_stops_short_of_the_landing_gear():
    """P7-0 6.1: J1 from home towards the -y leg (contact at about 52 deg): the command stops at >= 10 mm"""
    from types import SimpleNamespace
    import yaml
    from aerial_manip_sim.arm_servo import ArmServo
    from aerial_manip_sim.obstacles import DroneObstacles
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "f450_obstacles.yaml").read_text())
    raw = URDF.read_text()
    obs = DroneObstacles(FK(raw).with_world_root(raw, list(OFF)), cfg, list(OFF))
    fake = SimpleNamespace(obstacles=obs, q_meas={})
    q_prev = np.array([0.5, 0.524, -1.571, 0.0])
    info = {}
    q, projected = ArmServo.clear_of_drone(fake, q_prev, np.array([1.0, 0.524, -1.571, 0.0]), info)
    d = obs({**dict(zip(ARM_JOINTS, q))})[0]
    assert projected and 0.010 <= d < 0.012
    assert 0.5 < q[0] < 1.0
    q, projected = ArmServo.clear_of_drone(fake, q_prev, np.array([0.55, 0.524, -1.571, 0.0]), {})
    assert not projected and q[0] == 0.55


def test_blend_weight_fades_and_waits_after_a_failure():
    from aerial_manip_sim.arm_servo import blend_weight
    step, hold = 0.08, 0.25  # 50 Hz, blend_time 0.25 s
    w = 0.0
    for _ in range(5):
        w = blend_weight(w, 1.0, False, 1e9, step, hold)
    assert w == pytest.approx(0.4)                            # rises by dt / blend_time per sample
    w = blend_weight(w, 1.0, True, 0.0, step, hold)
    assert w == pytest.approx(0.32)                           # IK failing: falls
    for k in range(12):                                       # IK fine again, 0.02..0.24 s after the failure
        w = blend_weight(w, 1.0, False, 0.02 * (k + 1), step, hold)
        assert w == pytest.approx(0.32)                       # holds: no rise within blend_time
    assert blend_weight(w, 1.0, False, 0.26, step, hold) == pytest.approx(0.40)
    assert blend_weight(0.32, 0.1, False, 0.1, step, hold) == pytest.approx(0.24)  # may still fall to a lower target


def test_pose_fusion_vision_plus_odometry_change():
    f = PoseFusion(tau=0.5)
    bias = np.array([0.03, -0.02, 0.01])  # odometry offset from the truth
    for k in range(101):  # truth: 0.1 m/s along x, yaw 0
        t = 0.01 * k
        f.add_odometry(t, np.eye(3), np.array([0.1 * t, 0, 1.0]) + bias)
    assert f.pose() is None
    # one image at t = 0.5: the pose now = vision then + odometry change since then
    assert f.add_vision(0.5, np.eye(3), np.array([0.05, 0, 1.0]))
    R, p, t = f.pose()
    assert abs(t - 1.0) < 1e-9 and np.allclose(p, [0.1, 0, 1.0], atol=1e-9)
    # a noisy image moves the offset by 1 - exp(-dt / tau) of its error only
    f.add_odometry(1.01, np.eye(3), np.array([0.101, 0, 1.0]) + bias)
    assert f.add_vision(0.6, rot_axis([0, 0, 1], 0.1), np.array([0.06 + 0.01, 0, 1.0]))
    a = 1 - np.exp(-0.1 / 0.5)
    R, p, _ = f.pose()
    assert np.allclose(p, [0.101 + a * 0.01, 0, 1.0], atol=1e-9)
    assert abs(np.arctan2(R[1, 0], R[0, 0]) - a * 0.1) < 1e-9
    assert not f.add_vision(0.55, np.eye(3), np.zeros(3))  # older than the last one
    assert not f.add_vision(-5.0, np.eye(3), np.zeros(3))  # older than the odometry buffer: dropped
    # an image newer than the latest odometry (the odometry lags): queued until the odometry reaches its stamp
    g = PoseFusion(tau=0.5)
    for k in range(51):
        g.add_odometry(0.01 * k, np.eye(3), np.array([0.1 * 0.01 * k, 0, 1.0]) + bias)
    assert not g.add_vision(0.53, np.eye(3), np.array([0.053, 0, 1.0])) and g.pose() is None
    for k in range(51, 56):
        g.add_odometry(0.01 * k, np.eye(3), np.array([0.1 * 0.01 * k, 0, 1.0]) + bias)
    R, p, t = g.pose()
    assert abs(g.t_meas - 0.53) < 1e-12 and np.allclose(p, [0.055, 0, 1.0], atol=1e-9)


def run_one_sided(ramps, offset, d=-1.0, shaped=True, dt=0.02):
    """joint 1 through the MG996R model (1 deg dead band) following slow ramps of the target, (duration, end) each:
    the compensation moves the command a little every sample, below the dead band. -> shaft - target at each ramp
    end [deg] (after a 0.3 s rest)"""
    from aerial_manip_sim.servo_model import ServoBank
    bank = ServoBank([0.0, 0.3, 0.0, 0.0], deadband_deg=1.0)
    os_ = OneSidedApproach([1], np.radians(2.0), [offset], np.radians(0.2))
    os_.start([d])
    t, target, sent, ends = 0.0, 0.3, np.array([0.0, 0.3, 0.0, 0.0]), []
    for dur, end in ramps:
        n = int(round(dur / dt))
        for k in range(n + int(0.3 / dt)):
            target_k = target + (end - target) * min(1.0, (k + 1) / n)
            q_des = np.array([0.0, target_k, 0.0, 0.0])
            sent = os_.step(t, q_des, sent) if shaped else q_des
            bank.pulse(t, sent)
            for s_ in range(4):
                bank.step(t + s_ * dt / 4)
            t += dt
        target = end
        ends.append(bank.q[1] - target)
    return np.degrees(ends)


RAMPS = [(1.0, 0.31), (1.0, 0.29), (1.0, 0.30), (1.0, 0.32), (1.0, 0.295)]  # 0.6-1.1 deg/s, both ways


def test_one_sided_approach_gives_the_dead_band_lag_one_sign_and_the_offset_removes_it():
    e = run_one_sided(RAMPS, 0.0, shaped=False)
    assert e.min() < -0.1 and e.max() > 0.1          # unshaped: the lag follows the ramp direction
    e = run_one_sided(RAMPS, 0.0, d=-1.0)
    # always approached decreasing: above the target, except a command going back by less than eps (0.2 deg)
    assert np.all(e >= -0.2 - 1e-6) and np.all(e <= 0.5 + 1e-6) and np.mean(e) > 0.05
    e2 = run_one_sided(RAMPS, np.radians(np.mean(e)), d=-1.0)
    assert abs(np.mean(e2)) < abs(np.mean(e)) / 2
    e = run_one_sided(RAMPS, 0.0, d=1.0)
    assert np.all(e <= 0.2 + 1e-6) and np.all(e >= -0.5 - 1e-6) and np.mean(e) < -0.05


def test_one_sided_overshoot_goes_against_d_and_hold_applies_the_offset_only():
    os_ = OneSidedApproach([1, 2], 0.03, [0.01, 0.02], 0.0)
    os_.start([-1.0, 1.0])
    q = os_.step(0.0, np.array([0.0, 0.5, -0.4, 0.0]), np.zeros(4))
    assert np.allclose(q, [0.0, 0.5 - 0.01 + 0.03, -0.4 + 0.02 - 0.03, 0.0])
    q = os_.step(0.0, np.array([0.0, 0.5, -0.4, 0.0]), np.zeros(4), hold=True)
    assert np.allclose(q, [0.0, 0.49, -0.38, 0.0])

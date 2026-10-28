"""pytest test/test_fake_mocap.py"""

import math

import numpy as np
import pytest

from aerial_manip_sim.fake_mocap import (GaussMarkov, enu_to_ned_pose, interpolate, matrix_quat, quat_matrix,
                                         small_rotation)


def yaw_enu(a):
    return quat_matrix(math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))


def test_enu_flu_to_ned_frd():
    origin = np.array([1.0, 2.0, 0.3])
    # 1 m east, 2 m north, 0.5 m up of the origin, nose east (ENU yaw 0) -> NED (2, 1, -0.5), NED yaw +90 deg
    p, R = enu_to_ned_pose(origin + [1.0, 2.0, 0.5], yaw_enu(0.0), origin)
    np.testing.assert_allclose(p, [2.0, 1.0, -0.5])
    np.testing.assert_allclose(matrix_quat(R), [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)], atol=1e-12)
    # nose north (ENU yaw +90) -> NED yaw 0; a right roll stays a right roll (FRD x forward, y right)
    _, R = enu_to_ned_pose(origin, yaw_enu(math.pi / 2), origin)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)
    roll = 0.1  # right wing down: a positive rotation about the forward axis in FLU (left up) and FRD (right down)
    R_flu = yaw_enu(math.pi / 2) @ quat_matrix(math.cos(roll / 2), math.sin(roll / 2), 0, 0)
    _, R = enu_to_ned_pose(origin, R_flu, origin)
    np.testing.assert_allclose(R, quat_matrix(math.cos(roll / 2), math.sin(roll / 2), 0, 0), atol=1e-12)


def test_matrix_quat_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        np.testing.assert_allclose(matrix_quat(quat_matrix(*q)), q, atol=1e-9)


def test_small_rotation_angle():
    R = small_rotation([0.0, 0.0, 0.01])
    assert math.atan2(R[1, 0], R[0, 0]) == pytest.approx(0.01)
    np.testing.assert_allclose(small_rotation([0, 0, 0]), np.eye(3))


def test_gauss_markov_statistics():
    gm = GaussMarkov(0.005, 30.0, np.random.default_rng(1), n=200)
    xs = np.array([gm.step(0.01).copy() for _ in range(3000)])  # 30 s, 200 independent axes
    assert np.std(xs) == pytest.approx(0.005, rel=0.15)
    d = np.diff(xs, axis=0)
    assert np.std(d) == pytest.approx(0.005 * math.sqrt(2 * 0.01 / 30), rel=0.1)  # slow: ~0.13 mm per 10 ms


def test_nose_up_is_positive_pitch_in_frd():
    origin = np.zeros(3)
    pitch = 0.1  # nose up: negative about FLU y (left), positive about FRD y (right)
    R_flu = yaw_enu(math.pi / 2) @ quat_matrix(math.cos(-pitch / 2), 0, math.sin(-pitch / 2), 0)
    _, R = enu_to_ned_pose(origin, R_flu, origin)
    np.testing.assert_allclose(R, quat_matrix(math.cos(pitch / 2), 0, math.sin(pitch / 2), 0), atol=1e-12)
    assert (R @ [1, 0, 0])[2] < 0  # the nose points up (negative down)


def test_interpolate_between_gz_poses():
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = np.array([math.cos(0.05), 0.0, 0.0, math.sin(0.05)])  # yaw 0.1 rad
    poses = [(1.00, np.zeros(3), q0), (1.02, np.array([0.02, 0.0, -0.01]), q1)]
    p, R = interpolate(poses, 1.005)
    np.testing.assert_allclose(p, [0.005, 0.0, -0.0025])
    assert math.atan2(R[1, 0], R[0, 0]) == pytest.approx(0.025, abs=1e-4)
    assert interpolate(poses, 0.99) is None
    p, _ = interpolate(poses, 1.03)  # past the last: the last
    np.testing.assert_allclose(p, [0.02, 0.0, -0.01])


def test_ned_to_enu_pose_inverts():
    from aerial_manip_sim.fake_mocap import ned_to_enu_pose
    rng = np.random.default_rng(3)
    origin = np.array([0.4, -1.0, 0.15])
    for _ in range(20):
        q = rng.normal(size=4)
        R = quat_matrix(*(q / np.linalg.norm(q)))
        p = rng.normal(size=3)
        pn, Rn = enu_to_ned_pose(p, R, origin)
        pe, Re = ned_to_enu_pose(pn, Rn, origin)
        np.testing.assert_allclose(pe, p, atol=1e-12)
        np.testing.assert_allclose(Re, R, atol=1e-12)

import math

import cv2
import numpy as np

from aerial_manip_sim.vision_geom import (BALL_R, BallRecorder, ball_from_scan, fit_circle_known_r, in_boxes,
                                          marker_corners, ray_plane, rpy_R, scan_points, solve_pose, table_offset,
                                          urdf_boxes)

K = np.array([[518.26, 0, 640.0], [0, 543.9, 360.0], [0, 0, 1]])


def camera_looking_down(x, y, h, tilt_deg=0.0):
    """R_tc (camera axes in the table frame), t_tc: camera at (x, y, h) looking down, image x along table +x"""
    R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    a = math.radians(tilt_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return Rx @ R, np.array([x, y, h])


def project(R_tc, t_tc, P):
    pc = (np.asarray(P) - t_tc) @ R_tc
    return np.stack([K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]], -1)


def test_solve_pose_recovers_camera():
    R, t = camera_looking_down(0.1, -0.15, 0.44, tilt_deg=4.0)
    markers = {i: marker_corners(x, y, 0.0, 0.05) for i, x, y in ((4, -0.12, -0.3), (5, 0.0, -0.36), (6, 0.12, -0.3))}
    corners = [project(R, t, markers[i]).reshape(1, 4, 2).astype(np.float32) for i in (4, 5, 6)]
    out = solve_pose(corners, np.array([[4], [5], [6]]), markers, K)
    assert out is not None
    R_e, t_e, rms, used = out
    assert used == [4, 5, 6] and rms < 1e-3
    assert np.allclose(t_e, t, atol=1e-4) and np.allclose(R_e, R, atol=1e-4)


def test_ray_plane_hits_ball_centre_plane():
    R, t = camera_looking_down(0.1, -0.15, 0.44)
    p = np.array([0.0, -0.19, BALL_R])
    u, v = project(R, t, p[None])[0]
    assert np.allclose(ray_plane(u, v, K, R, t, BALL_R), p, atol=1e-9)


def test_fit_circle_known_radius():
    rng = np.random.default_rng(0)
    c = np.array([0.30, -0.42])
    a = rng.uniform(math.pi * 0.2, math.pi * 0.8, 12)  # near side only
    q = c + 0.025 * np.stack([np.cos(a), np.sin(a)], -1)
    fit = fit_circle_known_r(q, 0.025, c + [0.01, 0.01])
    assert fit is not None and np.allclose(fit[0], c, atol=1e-6) and fit[1] < 1e-6


def test_ball_from_scan_plane_offset():
    # scan plane x-z of the table frame through y = -0.185 (ball centre 5 mm off the plane)
    o, e1, e2 = np.array([0.0, -0.185, 0.45]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    ball = np.array([0.02, -0.19, BALL_R])
    r_cut = math.sqrt(BALL_R ** 2 - 0.005 ** 2)
    a = np.linspace(math.radians(40), math.radians(140), 9)
    pts = np.stack([ball[0] + r_cut * np.cos(a), np.full(9, -0.185), ball[2] + r_cut * np.sin(a)], -1)
    z, n, rms = ball_from_scan(pts, o, e1, e2, ball[:2])
    assert n == 9 and abs(z - BALL_R) < 1e-6


def test_scan_points_mask_and_table_offset():
    n = 450
    inc = 2 * math.pi / n
    ranges = np.full(n, 0.03)  # everything hits the body ...
    a = -math.pi + inc * np.arange(n)
    down = (np.degrees(a) > -170) & (np.degrees(a) < -10)
    ranges[down] = 0.45 / np.abs(np.sin(a[down]))  # ... except the lower half: a table 0.45 m below
    pts, ad = scan_points(ranges, -math.pi, inc, 0.02, 12.0, [-170.0, -10.0])
    assert len(pts) == down.sum() and np.all(ad <= -10.0)
    # sensor x -> table x, sensor y (up) -> table z, the sensor 0.45 m above the table at y -0.1
    pts_t = np.stack([pts[:, 0], np.full(len(pts), -0.1), 0.45 + pts[:, 1]], -1)
    dz, k = table_offset(pts_t, [-0.35, 0.35], [-0.42, 0.15], 0.06)
    assert abs(dz) < 1e-9 and k > 10


def test_ball_recorder_freeze():
    b = BallRecorder(window=1.0)
    for k in range(20):
        b.add(0.1 * k, [0.0, -0.19 + 0.001 * (k % 2), BALL_R])
    t, p = b.record()
    assert abs(t - 1.9) < 1e-9 and abs(p[1] + 0.1895) < 1e-3
    b.freeze()
    b.add(2.0, [0.1, 0.1, 0.1])  # occluded / moving: ignored once frozen
    assert abs(b.record()[0] - 1.9) < 1e-9
    b.reset()
    assert b.record() is None


def test_in_boxes_and_urdf_boxes():
    urdf = """<robot name="r"><link name="world"/><link name="a"><collision><origin xyz="0.1 0 0" rpy="0 0 1.5707963"/>
        <geometry><box size="0.2 0.04 0.02"/></geometry></collision></link></robot>"""
    (link, R, c, h), = urdf_boxes(urdf)
    assert link == "a" and np.allclose(c, [0.1, 0, 0]) and np.allclose(h, [0.1, 0.02, 0.01])
    assert np.allclose(R, rpy_R(0, 0, 1.5707963))
    # turned 90 deg about z: the long side along y
    p = np.array([[0.1, 0.09, 0.0], [0.135, 0.0, 0.0], [0.1, 0.0, 0.025], [0.1, 0.0, 0.0]])
    assert in_boxes(p, [(R, c, h)]).tolist() == [True, False, False, True]
    assert in_boxes(p, [(R, c, h)], margin=0.02).tolist() == [True, True, True, True]

"""Synthetic-camera tests for the ROS-free vision maths (run: python3 -m pytest test/)."""
import cv2
import numpy as np
import pytest

from aerial_manip_sim.webcam_perception.vision import (TableMarker, find_colour_blob, image_to_bgr, marker_corners_world,
                                      matrix_to_quaternion, pixel_to_plane, project_world_point,
                                      quaternion_to_matrix, solve_camera_pose)

K = np.array([[554.25, 0, 320], [0, 554.25, 240], [0, 0, 1]])
D = np.zeros(5)
SIZE = 0.05
# Same layout and yaw as the Gazebo world
MARKERS = [TableMarker(0, -0.20, -0.02, -np.pi / 2), TableMarker(1, 0.20, -0.02, -np.pi / 2),
           TableMarker(2, 0.20, -0.24, -np.pi / 2), TableMarker(3, -0.20, -0.24, -np.pi / 2)]


def webcam_pose():
    """The world-file webcam: at (0, -0.55, 0.55), yaw 90 deg, pitched 0.8851 rad down."""
    yaw, pitch = np.pi / 2, 0.8851
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    link_to_optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    return rz @ ry @ link_to_optical, np.array([0.0, -0.55, 0.55])


def project(points, rotation, position):
    return np.array([project_world_point(p, K, D, rotation, position) for p in points])


def synthetic_detections(rotation, position, ids=(0, 1, 2, 3), noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    corners = []
    for i in ids:
        px = project(marker_corners_world(MARKERS[i], SIZE), rotation, position)
        corners.append((px + rng.normal(0, noise_px, px.shape)).reshape(1, 4, 2).astype(np.float32))
    return corners, np.array(ids).reshape(-1, 1)


def test_quaternion_round_trip():
    rotation, _ = webcam_pose()
    assert np.allclose(quaternion_to_matrix(matrix_to_quaternion(rotation)), rotation, atol=1e-9)


def test_camera_pose_recovered_exactly():
    rotation, position = webcam_pose()
    pose = solve_camera_pose(*synthetic_detections(rotation, position), MARKERS, SIZE, K, D)
    assert pose.markers_used == 4
    assert np.allclose(pose.position, position, atol=1e-6)
    assert np.allclose(pose.rotation, rotation, atol=1e-6)
    assert pose.reprojection_px < 1e-3


@pytest.mark.parametrize('ids', [(0, 1, 2, 3), (2, 3), (0, 1, 3)])
def test_camera_pose_with_pixel_noise(ids):
    rotation, position = webcam_pose()
    pose = solve_camera_pose(*synthetic_detections(rotation, position, ids, noise_px=0.3), MARKERS, SIZE, K, D)
    assert np.linalg.norm(pose.position - position) < 0.01


def test_unknown_markers_are_ignored():
    rotation, position = webcam_pose()
    corners, _ = synthetic_detections(rotation, position, (0, 1))
    assert solve_camera_pose(corners, np.array([[7], [9]]), MARKERS, SIZE, K, D) is None


@pytest.mark.parametrize('ball', [(0.0, -0.12), (0.12, -0.05), (-0.15, -0.22), (0.05, 0.02)])
def test_pixel_to_plane_recovers_ball_centre(ball):
    rotation, position = webcam_pose()
    centre = np.array([ball[0], ball[1], 0.025])
    u, v = project([centre], rotation, position)[0]
    p = pixel_to_plane(u, v, K, D, rotation, position, plane_z=0.025)
    assert np.allclose(p, centre, atol=1e-9)


def test_ray_parallel_or_behind_camera_returns_none():
    rotation, position = webcam_pose()
    # pixel at the very top of the image looks above the horizon for this camera tilt
    assert pixel_to_plane(320, -2000, K, D, rotation, position, 0.0) is None


def test_find_colour_blob_on_synthetic_ball():
    img = np.full((480, 640, 3), (90, 115, 140), np.uint8)          # table brown (BGR)
    cv2.circle(img, (300, 250), 20, (25, 90, 230), -1)              # orange ball (BGR)
    blob = find_colour_blob(img, (0, 150, 80), (20, 255, 255))
    assert blob is not None and abs(blob.u - 300) < 0.5 and abs(blob.v - 250) < 0.5
    assert find_colour_blob(np.full((480, 640, 3), (90, 115, 140), np.uint8), (0, 150, 80), (20, 255, 255)) is None


def test_image_to_bgr_rgb8():
    rgb = np.zeros((2, 3, 3), np.uint8)
    rgb[..., 0] = 255                                              # red in RGB
    bgr = image_to_bgr(2, 3, 'rgb8', 9, rgb.tobytes())
    assert (bgr[..., 2] == 255).all() and (bgr[..., 0] == 0).all()

"""Locate the fixed webcam relative to the table from the ArUco markers and publish world -> camera TF.

The camera does not move, so the pose is smoothed over time and the last good estimate keeps being
published while the arm hides markers.
"""
import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster

from aerial_manip_sim.webcam_perception.vision import (PoseFilter, TableMarker, image_to_bgr, make_aruco_detector,
                                      solve_camera_pose)


class TableLocalizer(Node):
    def __init__(self):
        super().__init__('table_localizer')
        self.declare_parameter('dictionary', 'DICT_4X4_50')
        self.declare_parameter('marker_size', 0.05)
        self.declare_parameter('marker_ids', [0, 1, 2, 3])
        self.declare_parameter('marker_x', [-0.20, 0.20, 0.20, -0.20])
        self.declare_parameter('marker_y', [-0.02, -0.02, -0.24, -0.24])
        self.declare_parameter('marker_yaw_deg', [-90.0, -90.0, -90.0, -90.0])
        self.declare_parameter('min_markers', 2)
        self.declare_parameter('max_reprojection_px', 2.0)
        self.declare_parameter('smoothing', 0.2)
        self.declare_parameter('rate_hz', 5.0)
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('camera_frame', 'camera_optical')

        p = lambda name: self.get_parameter(name).value
        ids, xs, ys, yaws = p('marker_ids'), p('marker_x'), p('marker_y'), p('marker_yaw_deg')
        if not len(ids) == len(xs) == len(ys) == len(yaws):
            raise ValueError('marker_ids, marker_x, marker_y and marker_yaw_deg must have the same length')
        self.markers = [TableMarker(int(i), float(x), float(y), np.radians(float(a)))
                        for i, x, y, a in zip(ids, xs, ys, yaws)]
        self.marker_size = float(p('marker_size'))
        self.min_markers = int(p('min_markers'))
        self.max_reproj = float(p('max_reprojection_px'))
        self.world_frame, self.camera_frame = p('world_frame'), p('camera_frame')
        self.min_period = 1.0 / float(p('rate_hz'))

        self.detect = make_aruco_detector(p('dictionary'))
        self.filter = PoseFilter(float(p('smoothing')))
        self.camera_matrix = None
        self.dist_coeffs = None
        self.last_processed = None
        self.last_good = None  # (position, quaternion)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(PoseStamped, 'perception/camera_pose', 10)
        self.create_subscription(CameraInfo, 'camera/camera_info', self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/image_raw', self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'Waiting for markers {ids} on camera/image_raw')

    def on_info(self, msg):
        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)

    def on_image(self, msg):
        if self.camera_matrix is None:
            return
        now = self.get_clock().now()
        if self.last_processed is not None and (now - self.last_processed).nanoseconds * 1e-9 < self.min_period:
            self.publish(msg.header.stamp)
            return
        self.last_processed = now

        bgr = image_to_bgr(msg.height, msg.width, msg.encoding, msg.step, msg.data)
        corners, ids = self.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        pose = solve_camera_pose(corners, ids, self.markers, self.marker_size,
                                 self.camera_matrix, self.dist_coeffs)
        if pose is None or pose.markers_used < self.min_markers:
            seen = 0 if pose is None else pose.markers_used
            self.get_logger().warn(f'{seen} table marker(s) visible, need {self.min_markers}; '
                                   'keeping last pose', throttle_duration_sec=5.0)
        elif pose.reprojection_px > self.max_reproj:
            self.get_logger().warn(f'Rejected pose: reprojection {pose.reprojection_px:.2f} px',
                                   throttle_duration_sec=5.0)
        else:
            first = self.last_good is None
            self.last_good = self.filter.update(pose)
            if first:
                x, y, z = self.last_good[0]
                self.get_logger().info(f'Camera located from {pose.markers_used} markers at '
                                       f'({x:.3f}, {y:.3f}, {z:.3f}) m, '
                                       f'reprojection {pose.reprojection_px:.2f} px')
        self.publish(msg.header.stamp)

    def publish(self, stamp):
        if self.last_good is None:
            return
        position, quat = self.last_good
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.world_frame
        t.child_frame_id = self.camera_frame
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, position)
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = map(float, quat)
        self.tf_broadcaster.sendTransform(t)

        pose = PoseStamped()
        pose.header = t.header
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, position)
        pose.pose.orientation = t.transform.rotation
        self.pose_pub.publish(pose)


def main():
    rclpy.init()
    node = TableLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

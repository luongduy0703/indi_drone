"""Find the coloured object in the webcam image and publish its position on the table (world frame).

The ray through the blob centre is intersected with the plane z = object_height (the ball's centre),
which removes the parallax a table-plane homography would have.
"""
import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from aerial_manip_sim.webcam_perception.vision import (find_colour_blob, image_to_bgr, pixel_to_plane, project_world_point,
                                      quaternion_to_matrix)


class ObjectLocalizer(Node):
    def __init__(self):
        super().__init__('object_localizer')
        self.declare_parameter('hsv_lower', [0, 150, 80])
        self.declare_parameter('hsv_upper', [20, 255, 255])
        self.declare_parameter('min_area_px', 30.0)
        self.declare_parameter('min_circularity', 0.4)
        self.declare_parameter('object_height', 0.025)   # height of the object's centre above the table
        self.declare_parameter('workspace_x', [-0.30, 0.30])
        self.declare_parameter('workspace_y', [-0.35, 0.10])
        self.declare_parameter('home_xy', [0.0, -0.12])  # drawn on the debug image only
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('camera_frame', 'camera_optical')
        self.declare_parameter('debug_rate_hz', 5.0)

        p = lambda name: self.get_parameter(name).value
        self.hsv_lower, self.hsv_upper = list(p('hsv_lower')), list(p('hsv_upper'))
        self.min_area, self.min_circ = float(p('min_area_px')), float(p('min_circularity'))
        self.object_height = float(p('object_height'))
        self.ws_x, self.ws_y = list(p('workspace_x')), list(p('workspace_y'))
        self.home = np.array(list(p('home_xy')) + [0.0])
        self.world_frame, self.camera_frame = p('world_frame'), p('camera_frame')
        self.debug_period = 1.0 / float(p('debug_rate_hz'))

        self.camera_matrix = None
        self.dist_coeffs = None
        self.last_debug = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.point_pub = self.create_publisher(PointStamped, 'object/position', 10)
        self.debug_pub = self.create_publisher(Image, 'perception/debug_image', qos_profile_sensor_data)
        self.create_subscription(CameraInfo, 'camera/camera_info', self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/image_raw', self.on_image, qos_profile_sensor_data)

    def on_info(self, msg):
        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)

    def camera_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(self.world_frame, self.camera_frame, Time(),
                                                timeout=Duration(seconds=0.0))
        except TransformException:
            return None
        tr, q = t.transform.translation, t.transform.rotation
        return quaternion_to_matrix([q.x, q.y, q.z, q.w]), np.array([tr.x, tr.y, tr.z])

    def on_image(self, msg):
        if self.camera_matrix is None:
            return
        pose = self.camera_pose()
        if pose is None:
            self.get_logger().warn('No world -> camera transform yet (is table_localizer seeing the markers?)',
                                   throttle_duration_sec=5.0)
            return
        rotation, position = pose

        bgr = image_to_bgr(msg.height, msg.width, msg.encoding, msg.step, msg.data)
        blob = find_colour_blob(bgr, self.hsv_lower, self.hsv_upper, self.min_area, self.min_circ)
        point = None
        if blob is not None:
            point = pixel_to_plane(blob.u, blob.v, self.camera_matrix, self.dist_coeffs,
                                   rotation, position, self.object_height)
            if point is not None and not (self.ws_x[0] <= point[0] <= self.ws_x[1]
                                          and self.ws_y[0] <= point[1] <= self.ws_y[1]):
                point = None
        if point is not None:
            out = PointStamped()
            out.header.stamp = msg.header.stamp
            out.header.frame_id = self.world_frame
            out.point.x, out.point.y, out.point.z = map(float, point)
            self.point_pub.publish(out)

        self.publish_debug(msg, bgr, blob, point, rotation, position)

    def publish_debug(self, msg, bgr, blob, point, rotation, position):
        if self.debug_pub.get_subscription_count() == 0:
            return
        now = self.get_clock().now()
        if self.last_debug is not None and (now - self.last_debug).nanoseconds * 1e-9 < self.debug_period:
            return
        self.last_debug = now

        img = bgr.copy()
        # Home point and table axes reprojected through the estimated camera pose: if these sit on
        # the right spots in the image, the calibration is good.
        home_px = project_world_point(self.home, self.camera_matrix, self.dist_coeffs, rotation, position)
        cv2.drawMarker(img, tuple(int(v) for v in home_px), (255, 160, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
        origin = project_world_point([0, 0, 0], self.camera_matrix, self.dist_coeffs, rotation, position)
        for axis, colour in (([0.05, 0, 0], (0, 0, 255)), ([0, 0.05, 0], (0, 200, 0))):
            end = project_world_point(axis, self.camera_matrix, self.dist_coeffs, rotation, position)
            cv2.line(img, tuple(int(v) for v in origin), tuple(int(v) for v in end), colour, 2)

        if blob is not None:
            colour = (0, 220, 0) if point is not None else (0, 0, 255)
            cv2.drawContours(img, [blob.contour], -1, colour, 2)
            cv2.circle(img, (int(blob.u), int(blob.v)), 3, colour, -1)
        if point is not None:
            dist = np.linalg.norm(point[:2] - self.home[:2]) * 1000
            label = f'x={point[0]:+.3f} y={point[1]:+.3f} m  home {dist:.0f} mm'
            (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(img, (4, 4), (16 + w, 16 + h + base), (30, 30, 30), -1)
            cv2.putText(img, label, (10, 10 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        out = Image()
        out.header = msg.header
        out.height, out.width = img.shape[:2]
        out.encoding = 'bgr8'
        out.step = out.width * 3
        out.data = img.tobytes()
        self.debug_pub.publish(out)


def main():
    rclpy.init()
    node = ObjectLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

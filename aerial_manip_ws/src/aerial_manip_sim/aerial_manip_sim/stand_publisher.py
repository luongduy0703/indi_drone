"""stand_publisher: the landing stand as the takeoff / landing setpoint (Phase 6 A1.4, published for
offboard_bridge): /manip/stand (PoseStamped, latched, world ENU): stand centre x, y, z = pad top above the floor,
yaw. Source: indi_sim/config/arm_stand.yaml (pose) and gz/models/arm_stand/design.json (pad height).
gear_ext (longer landing gear variant, sim.launch.py gear_ext): z = pad top + gear_ext, the height of the takeoff
point's reference (the F450 skid level), which offboard_bridge and mission use to turn heights above the floor into
PX4 local NED: the longer gear stands the body gear_ext higher on the pad.
"""

import json
import math
import os

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

SIM = os.path.expanduser("~/INDI_drone/indi_sim")


def main():
    rclpy.init()
    node = Node("stand_publisher")
    cfg = node.declare_parameter("stand_config", f"{SIM}/config/arm_stand.yaml").value
    design = node.declare_parameter("stand_design", f"{SIM}/gz/models/arm_stand/design.json").value
    x, y, yaw = yaml.safe_load(open(cfg))["stand"]["pose"]
    pad = json.load(open(design))["pad_height"]
    gear_ext = float(node.declare_parameter("gear_ext", 0.0).value)
    msg = PoseStamped()
    msg.header.frame_id = "world"
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = float(x), float(y), pad + gear_ext
    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    pub = node.create_publisher(PoseStamped, "/manip/stand", QoSProfile(depth=1,
                                                                        durability=DurabilityPolicy.TRANSIENT_LOCAL))
    pub.publish(msg)
    node.get_logger().info(f"stand ({x:.3f}, {y:.3f}), pad top {pad:.3f} m (+ gear extension {gear_ext:.3f}), "
                           f"yaw {math.degrees(yaw):.1f} deg")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

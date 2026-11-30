"""wait_topic <topic> <type, pkg/msg/Name> [timeout s]: exit 0 once a message arrives (rclpy, no ros2 daemon: a
broken daemon made `ros2 topic echo --once` wait forever and the pipeline never started, Part B round 3)."""

import importlib
import sys
import time

import rclpy
from rclpy.utilities import remove_ros_args


def main():
    argv = remove_ros_args(sys.argv)  # launch's Node appends --ros-args (it crashed the timeout parsing until round 4)
    topic, typ = argv[1], argv[2]
    timeout = float(argv[3]) if len(argv) > 3 else 600.0
    pkg, _, name = typ.split("/")
    cls = getattr(importlib.import_module(f"{pkg}.msg"), name)
    rclpy.init()
    node = rclpy.create_node("wait_topic")
    got = []
    node.create_subscription(cls, topic, lambda m: got.append(1), 10)
    t_end = time.time() + timeout
    while not got and time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if got else 1)

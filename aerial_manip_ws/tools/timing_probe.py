#!/usr/bin/env python3
"""P7-0c decision 3 (2026-10-28): are the late arm_servo cycles a simulation artefact? Records, with the wall time
(time.monotonic) of arrival:
  /clock                       ROS sim time
  /servo/command               arm_servo output (header stamp = sim time of the tick)
  gz /world/<world>/stats      Gazebo sim time and real time factor
until SIGINT / SIGTERM, then writes an .npz (wall_clock, sim_clock, wall_cmd, sim_cmd, wall_stats, sim_stats, rtf).

    python3 tools/timing_probe.py OUT.npz [--world indi_pick_place]
"""

import argparse
import os
import signal
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--world", default="indi_pick_place")
    a = ap.parse_args()
    rec = {k: [] for k in ("clock", "cmd", "stats")}
    lock = threading.Lock()

    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    from gz.msgs10.world_stats_pb2 import WorldStatistics
    from gz.transport13 import Node as GzNode

    def on_stats(m):
        with lock:
            rec["stats"].append((time.monotonic(), m.sim_time.sec + m.sim_time.nsec * 1e-9, m.real_time_factor))

    gz = GzNode()
    gz.subscribe(WorldStatistics, f"/world/{a.world}/stats", on_stats)

    rclpy.init()
    node = Node("timing_probe")
    qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)

    def on_clock(m):
        with lock:
            rec["clock"].append((time.monotonic(), m.clock.sec + m.clock.nanosec * 1e-9))

    def on_cmd(m):
        with lock:
            rec["cmd"].append((time.monotonic(), m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))

    node.create_subscription(Clock, "/clock", on_clock, qos)
    node.create_subscription(JointState, "/servo/command", on_cmd, 10)
    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    while not stop.is_set():
        rclpy.spin_once(node, timeout_sec=0.1)
    with lock:
        c, k, st = (np.array(rec[x] or np.zeros((0, n))) for x, n in (("clock", 2), ("cmd", 2), ("stats", 3)))
    np.savez(a.out, wall_clock=c[:, 0], sim_clock=c[:, 1], wall_cmd=k[:, 0], sim_cmd=k[:, 1],
             wall_stats=st[:, 0], sim_stats=st[:, 1], rtf=st[:, 2])
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

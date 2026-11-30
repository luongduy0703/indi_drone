#!/usr/bin/env python3
"""Bench: end-to-end latency ROS -> UART -> joint, with the uart_bridge running on the real port.

    ros2 run arm_hw uart_bridge --ros-args -p port:=/dev/ttyUSB0      # terminal 1
    python3 -m arm_hw.bench.latency --joint 3 --out ~/INDI_drone/indi_sim/results/bench_latency   # terminal 2

The script publishes /servo/command at 50 Hz (as arm_servo) holding the home pose, and every `period` s steps one
joint by +-`step` deg. From /arm_hw/joint_states (ADC angles, stamped when the bridge read the line) per step:
  onset   publish of the step -> the measured angle left its band by max(3 sigma, 0.3 deg)
  t50     publish -> half of the step reached
Onset = ROS (DDS) + bridge + UART (~1 ms per 11 B at 115200 baud) + firmware loop (<= 20 ms) + PWM (<= 20 ms) + servo
dead time + feedback period (10 ms at 100 Hz) + UART back; mean ± std over the steps. Compare with servo_model's
cmd_delay 20 ms + the PWM sampling of the sim.
--sim: no ROS, the simulated ESP32 behind a fixed 5 ms "ROS + bridge" delay (checks the analysis only).
"""
import argparse
import json
import math
import threading
import time

import numpy as np

from arm_hw.bench.esp32link import FakeEsp32, fmt_ms, mean_std, set_line

ARM_JOINTS = ["Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4"]


def analyse(steps, t, q, sigma, j):
    """steps [(t_pub, q_from, q_to)] (deg), feedback t, q [n x 4] (deg) -> onset, t50 per step"""
    on, half = [], []
    thr = max(3 * sigma, 0.3)
    for k, (tp, a, b) in enumerate(steps):
        t_end = steps[k + 1][0] if k + 1 < len(steps) else tp + 2.0
        m = (t >= tp) & (t < t_end)
        if m.sum() < 3:
            on.append(np.nan)
            half.append(np.nan)
            continue
        x = (q[m, j] - a) * np.sign(b - a)
        i = np.nonzero(x > thr)[0]
        i50 = np.nonzero(x >= abs(b - a) / 2)[0]
        on.append(t[m][i[0]] - tp if len(i) else np.nan)
        half.append(t[m][i50[0]] - tp if len(i50) else np.nan)
    return np.array(on), np.array(half)


def run_sim(a):
    esp = FakeEsp32(seed=a.seed)
    j = a.joint - 1
    home = [90.0] * 4
    steps, pend = [], []
    cur = list(home)
    t_next = 1.0
    sign = 1
    while esp.now() < a.duration:
        if esp.now() >= t_next:
            prev = cur[j]
            cur[j] = 90 + sign * a.step / 2
            sign = -sign
            steps.append((esp.now(), prev, cur[j]))
            t_next += a.period
        pend.append((esp.now() + 0.005, set_line(cur)))  # "ROS + bridge" 5 ms
        while pend and pend[0][0] <= esp.now():
            esp.send(pend.pop(0)[1])
        esp.wait(0.02)
    t, d, _ = esp.angles(0.0)
    sigma = d[t < 0.9, j].std() if (t < 0.9).sum() > 3 else 0.1
    return steps, t, d, sigma


def run_ros(a):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    rclpy.init()
    node = Node("arm_latency_bench")
    pub = node.create_publisher(JointState, "/servo/command", 10)
    fb, lock = [], threading.Lock()

    def on_js(m):
        with lock:
            fb.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, [math.degrees(v) + 90 for v in m.position]))

    node.create_subscription(JointState, "/arm_hw/joint_states", on_js, 100)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    j = a.joint - 1
    cur, steps, sign = [0.0] * 4, [], 1
    t0 = time.time()
    t_next = t0 + 2.0
    while time.time() - t0 < a.duration:
        now = time.time()
        if now >= t_next:
            prev = math.degrees(cur[j]) + 90
            cur[j] = math.radians(sign * a.step / 2)
            sign = -sign
            steps.append((now, prev, math.degrees(cur[j]) + 90))
            t_next += a.period
        m = JointState(name=ARM_JOINTS, position=list(cur))
        m.header.stamp = node.get_clock().now().to_msg()
        pub.publish(m)
        time.sleep(0.02)
    with lock:
        t = np.array([f[0] for f in fb])
        d = np.array([f[1] for f in fb])
    rclpy.shutdown()
    if not len(t):
        raise SystemExit("no /arm_hw/joint_states: is uart_bridge running on the port?")
    pre = t < t0 + 1.9
    sigma = d[pre, j].std() if pre.sum() > 3 else 0.1
    return steps, t, d, sigma


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint", type=int, default=3)
    ap.add_argument("--step", type=float, default=10.0, help="deg")
    ap.add_argument("--period", type=float, default=1.5, help="s between steps")
    ap.add_argument("--duration", type=float, default=40.0, help="s")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    steps, t, d, sigma = run_sim(a) if a.sim else run_ros(a)
    on, half = analyse(steps, t, d, sigma, a.joint - 1)
    res = {"onset_s": mean_std(on), "t50_s": mean_std(half), "sigma_deg": float(sigma), "n_steps": len(steps)}
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    np.savetxt(a.out + ".csv", np.column_stack([[s[0] for s in steps], on, half]), delimiter=",", fmt="%.4f",
               header="t_publish,onset_s,t50_s")
    L = ["# Bench: latency ROS -> UART -> joint", "",
         f"{'SIMULATED (5 ms ROS + bridge, made-up servo)' if a.sim else 'uart_bridge on the real port'}, J{a.joint}, "
         f"steps +-{a.step / 2:g} deg every {a.period} s, ADC noise {sigma:.3f} deg", "",
         "| | mean ± std [ms] |", "|---|---|",
         f"| onset (publish -> angle moves) | {fmt_ms(tuple(v * 1e3 if i < 2 else v for i, v in enumerate(res['onset_s'])))} |",
         f"| half step reached | {fmt_ms(tuple(v * 1e3 if i < 2 else v for i, v in enumerate(res['t50_s'])))} |"]
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for k, (tp, x0, x1) in enumerate(steps[:6]):
            m = (t >= tp - 0.05) & (t < tp + 0.6)
            ax.plot((t[m] - tp) * 1e3, (d[m, a.joint - 1] - x0) * np.sign(x1 - x0), alpha=0.7)
        ax.axhline(a.step / 2, color="0.6", lw=0.8)
        ax.set(xlabel="ms from publish", ylabel="deg towards the step", title=f"J{a.joint} steps")
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=110)
    except ImportError:
        pass
    print("\n".join(L))


if __name__ == "__main__":
    main()

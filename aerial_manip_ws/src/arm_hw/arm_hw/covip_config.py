# -*- coding: utf-8 -*-
"""
assarm_common — Cấu hình hằng số dùng chung giữa sim và robot thật.

[arm_hw, 2026-11-09] Copy of CoVip 02a1d71 rl_arm5/ros2_ws/src/assarm_common/assarm_common/config.py. Only the
hardware part is kept: joint limits, gripper angles and the Phase R servo calibration (pulse / ADC). The RL sections
(VERIFY window, handoff, control period, observation normalisation, reward, episode, domain randomisation, spawn
levels) were removed; they are in CoVip.

Mọi con số ở đây là giá trị khởi đầu, sẽ hiệu chỉnh bằng đo đạc thật (Phase R).
Xem rl_recommendation_v5_0.md mục 3.x cho nguồn gốc từng giá trị.
"""

import numpy as np

# ===========================================================================
# Giới hạn khớp (từ URDF, rad)
# ===========================================================================
Q_LO_ARM = np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, -np.pi / 2])
Q_HI_ARM = np.array([+np.pi / 2, +np.pi / 2, +np.pi / 2, +np.pi / 2])

JOINT_NAMES_ARM = [
    "Revolute_Joint_1",
    "Revolute_Joint_2",
    "Revolute_Joint_3",
    "Revolute_Joint_4",
]
JOINT_NAME_GRIPPER = "Revolute_Joint_Active"

# ===========================================================================
# Gripper
# ===========================================================================
Q_STAR = 0.896       # rad — góc đóng ôm khít khối 5 cm (từ FK trên URDF)
EPS_GRIP = 0.1       # rad — dư để có lực kẹp
Q_OPEN = 0.0         # rad — gripper mở hoàn toàn
Q_GRIP_MAX = np.pi / 2  # rad — giới hạn URDF

# Offset tâm lòng ngàm kẹp khi ngón mở tiếp cận khối (hệ tọa độ Plate_1, m)
# Trục xoay ngón tại z=-0.022m, miếng cao su kẹp tại z=-0.065m, y=+0.0105m
GRIP_CLOSE_OFFSET = np.array([0.0, 0.0105, -0.065])

# ===========================================================================
# Thông số hiệu chỉnh phần cứng Phase R (Đã đo đạc từ flash/code Arduino)
# ===========================================================================
# Joint 1: TD8120MG
SERVO_J1_PULSE_MIN = 490   # us (0 deg)
SERVO_J1_PULSE_MAX = 2520  # us (180 deg)
SERVO_J1_ADC0 = 2533       # mV (0 deg)
SERVO_J1_ADCMID = 1616     # mV (90 deg)
SERVO_J1_ADC180 = 705      # mV (180 deg)
SERVO_J1_RATIO = 2.0       # Cau chia ap 47k+47k tren GPIO35 (Pin 7) theo sodonguyenly_calibservo (truoc day la 1.0 noi thang)

# Joint 2: RDS3120MG
SERVO_J2_PULSE_MIN = 510   # us (0 deg)
SERVO_J2_PULSE_MAX = 2440  # us (180 deg)
SERVO_J2_ADC0 = 756        # mV wiper (0 deg)
SERVO_J2_ADCMID = 3220     # mV wiper (90 deg)
SERVO_J2_ADC180 = 5790     # mV wiper (180 deg)
SERVO_J2_RATIO = 2.0       # Cau chia ap 47k+47k tren GPIO34 (Pin 6)

# Joint 3, 4, Gripper: MG995 / MG996R
SERVO_MG995_PULSE_MIN = 500  # us (0 deg)
SERVO_MG995_PULSE_MAX = 2500 # us (180 deg)
SERVO_MG995_ADC0 = 494       # mV wiper (0 deg)
SERVO_MG995_ADCMID = 3332    # mV wiper (90 deg)
SERVO_MG995_ADC180 = 6186    # mV wiper (180 deg)
SERVO_MG995_RATIO = 2.0      # Cau chia ap 47k+47k (J3 tren GPIO39/Pin 5, J4 tren GPIO36/Pin 4)


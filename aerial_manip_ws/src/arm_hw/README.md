# arm_hw

Hardware side of the assarm on the drone: ESP32 firmware and calibration sketches, servo calibration numbers, the
UART bridge node and bench measurement scripts. **Nothing here has run on the hardware yet (2026-11-09); the
firmware is not flashed.**

## Source

| | |
|---|---|
| repo | `~/CoVip` (kept unchanged) |
| commit at copy time | `02a1d71ed2c225da41a0a1348e92cc31fd579595` (2026-11-09) |

| copy | source | changed? |
|---|---|---|
| `firmware/esp32_dualcore_controller/esp32_dualcore_controller.ino` | `rl_arm5/sodonguyenly_calibservo/esp32_dualcore_controller.ino` | **yes**, see Firmware |
| `firmware/calib/td8120_calib/`, `rds3120mg_calib/`, `mg995_sv3_calib/`, `mg995_sv4_calib/` (`*.ino`) | `rl_arm5/sodonguyenly_calibservo/<same>/` | no |
| `firmware/calib/servo5/servo5.ino` | `rl_arm5/sodonguyenly_calibservo/servo5.ino` | no (gripper servo test) |
| `arm_hw/covip_config.py` | `rl_arm5/ros2_ws/src/assarm_common/assarm_common/config.py` | **yes**: only joint limits, gripper and the Phase R calibration kept (RL sections removed) |
| `arm_hw/uart_bridge.py`, `arm_hw/bench/*`, `test/*` | new | |

Not copied: `baseline_ik_pi4b.py`, `baseline_ik_tracker.py`, `rl_deploy_tracker.py` (IK / RL hosts, hand-copied FK),
`baseline_benchmark.csv` (its numbers are quoted in `indi_sim/results/COVIP_COMPAT.md`), `calib_sv/` (empty).

## Firmware (`firmware/esp32_dualcore_controller`)

Protocol summary in the file header. Changes against CoVip:

| | CoVip (flashed today) | arm_hw |
|---|---|---|
| command resolution | `write((int)round(deg))`: 1 servo degree | `writeMicroseconds`: 1 us = 0.089 (J1) - 0.094 (J2) deg; `SET` takes fractional degrees (same syntax), new `SETUS` takes us |
| speed limit | 1 deg / 20 ms = 50 deg/s (gripper 100 deg/s), fixed | 150 deg/s J1-J4, 100 deg/s gripper, `VMAX` over UART, ceiling 300 deg/s; ramp over the measured period |
| feedback | ADC J1-J4 at 20 Hz, `FB d1..d4 dG \| ADC m1..m4` | 100 Hz (`FBHZ` 5-200), same two segments + `\| T <ms> <n_cmd>` (+ `\| CMD <us x5>` with `FBCMD 1`) |
| calibration | flash (calib sketches) if present, else hard-coded values that differ from config.py | covip_config.py (Phase R) values; flash only with `USE_FLASH_CALIB 1` |
| other | `readStringUntil` (could block the servo loop 1 s) | non-blocking line reader, `HOLD`, `INFO`, `ERR` replies |

Compatibility: an old host sending `SET` with one decimal and parsing `split("|")[0..1]` keeps working (it gets
finer positioning and 3x the speed limit; the arm_servo limiter on the drone is 133 deg/s). UART load at 100 Hz is
~70 B/line, ~61 % of 115200 baud; raise `BAUD` (and the bridge's `baud`) to 460800 if FBCMD 1 is used at 100 Hz.

Host test (no ESP32): `python3 -m pytest -q test` compiles the firmware with g++ against Arduino / FreeRTOS stubs
(`test/firmware_host/`) and checks parsing, ramp speed, pulse widths, HOLD and the feedback line (8 tests).

### Bench test of the firmware (before it goes on the drone)

Arm on the bench, servo supply on, ESP32 on USB; serial monitor 115200, newline.
1. Calibrate each servo with its sketch in `firmware/calib/` (as in CoVip: `q/e/z/c` pulse ends, `k` ADC 0/90/180)
   and copy the numbers into `covip_config.py` **and** the `cal[]` defaults of the firmware (or build with
   `USE_FLASH_CALIB 1`).
2. Flash `esp32_dualcore_controller`. Boot prints `OK ... FIRMWARE`, `OK CALIB J1..J4`, `OK VMAX ... FBHZ 100`.
3. `INFO` -> the same; the FB lines arrive at 100 Hz (`T` advances 10 ms per line).
4. `SET 90 90 90 90 0` (home), then `SET 90.5 90 90 90 0`: with `FBCMD 1` the J1 pulse moves by ~6 us (old firmware: 0
   or 11 us); the ADC angle follows if the step is outside the dead band.
5. `SET 150 90 90 90 0` from 90: J1 takes ~0.4 s (150 deg/s) instead of 1.2 s; `VMAX 50` restores the old ramp.
6. `HOLD` during a long move: the joint stops; `SET` resumes.
7. Bad input (`SET 1 2`, `FOO`) -> `ERR ...`, the servos keep their position.

## UART bridge (`ros2 run arm_hw uart_bridge --ros-args -p port:=/dev/ttyUSB0`)

`/servo/command` (arm_servo, 50 Hz) -> `SET d1..d4 [dG]` (deg(q) + 90, gripper deg(q)); gripper
FollowJointTrajectory action `/gripper_controller/follow_joint_trajectory`; watchdog: `HOLD` once after 0.2 s without
commands. Feedback -> `/arm_hw/joint_states` (ADC angles [rad]) and `/arm_hw/status` (JSON). `port:=""` = dry run.
Stop with Ctrl-C or SIGTERM to the python process (it sends `HOLD`); `ros2 run` does not forward SIGTERM.
Not covered yet: `/arm_controller/follow_joint_trajectory` (task_manager without arm_servo, comp:=none).

## Bench measurements (`arm_hw/bench`, user to run)

Flash the arm_hw firmware and wire the ADC first. Each script writes `<out>.md / .json / .csv / .png`; `--sim`
runs it against a simulated ESP32 (made-up numbers) to check the script.

| script | measures | default protocol |
|---|---|---|
| `python3 -m arm_hw.bench.deadband --joints 1,2,3,4 --out ...` | dead band: steps 0.25 / 0.5 / 1 / 1.5 / 2 deg after approaching from below and from above, 5 trials | moved share, response, settled error per side |
| `python3 -m arm_hw.bench.speed --out ...` | 10 and 60 deg steps both ways, firmware VMAX at the ceiling | dead time, rise 10-90 %, peak / mean speed |
| `python3 -m arm_hw.bench.sag --loads 0,30,60,100 --out ...` | feedback - command at the grasp pose vs load, both approach sides | sag per joint, slope deg / 100 g |
| `python3 -m arm_hw.bench.latency --joint 3 --out ...` (bridge running) | ROS publish -> ADC angle moves, -> half step | onset, t50 |

The numbers go into the sim as `servo_model` `max_speed_joint`, `deadband_deg_joint` and a measured sag (today:
`servo_sag:=covip`, CoVip's single measurement), and the latency into `cmd_delay`.

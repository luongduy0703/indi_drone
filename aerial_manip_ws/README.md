# aerial_manip_ws: ROS 2 side of f450_arm (Phase 6 B)

Workspace on top of `~/INDI_drone/gz_harmonic_ws` (ros_gz / gz_ros2_control for Gazebo Harmonic).

| package | what |
|---|---|
| `aerial_manip_sim` | `offboard_bridge`, `arm_motion`, `stand_publisher`, `mission` (test flights), `launch/sim.launch.py` |
| `px4_msgs` | message definitions of the PX4 branch `feature/indi-rate-control` (with `IndiStatus.msg`), see below |
| `arm_description` | assarm URDF + meshes, copy of CoVip's (the only arm URDF of the sim), see its README |
| `arm_hw` | ESP32 firmware + calibration sketches (CoVip copy, firmware modified, not flashed), `uart_bridge`, bench scripts |
| `arm_perception` | CoVip detector, `objects3d`, camera calibration (weights outside git) |

Since 2026-11-09 (CoVip integration) nothing is read from the old arm project
(`~/realtime-object-detection-for-robotic-arm-applications`); the state before is tag `pre-covip-integration`.

## Build and run

```bash
source ~/INDI_drone/indi_sim/env/harmonic.sh        # also sources this workspace once built
cd ~/INDI_drone/aerial_manip_ws && colcon build --symlink-install
source ~/INDI_drone/indi_sim/env/harmonic.sh
ros2 launch aerial_manip_sim sim.launch.py mode:=script rate_mode:=1        # PX4 + Gazebo GUI + agent + nodes
ros2 run aerial_manip_sim mission script --scenario reach_slow               # second shell: takeoff, scenario, land
ros2 launch aerial_manip_sim sim.launch.py mode:=pipeline                   # pick-and-place world, webcam perception copy
ros2 run aerial_manip_sim mission pick
# task:=original (the arm project's own task_manager) was removed on 2026-11-09: git checkout pre-covip-integration
# tests in the sim: mission dropout (offboard loss), mission homing_fail (mode:=script), mission refuse --indi
```

Topics: `/manip/setpoint` (px4_msgs/TrajectorySetpoint, local NED: the planner input), `/manip/state`,
`/manip/stand`, `/manip/arm_unlocked`, `/arm/home_error`, `/arm/com`, `/arm/events`; services
`/offboard_bridge/{takeoff,land,land_here,hold,disarm,set_indi}`, `/arm_motion/{run,stop}`.
`/f450_arm/arm_contacts` (ros_gz_interfaces/Contacts): contact sensors of every arm collision, in the bag.

`aerial_manip_sim/assarm_task/`: copy of the arm project's task_manager / planner / kinematics (config/task.yaml is
its task.yaml; `webcam_perception/` + config/perception_sim.yaml its fixed-webcam perception, SIM ONLY); the planner keeps every move 10 mm away from the drone boxes of `config/f450_obstacles.yaml`
(measure the real frame and replace them before flying).

Landing: the stand sequence waits for the arm at home; if it is not home within 10 s (`landing.arm_home_timeout`)
the bridge reports `HOMING_FAILED` and hovers in place without descending, until `~/land` (home the arm again) or
`~/hold`. If PX4 leaves offboard (failsafe), the bridge logs it; `~/hold` switches back to offboard.

## Safety: settings that are for SITL only

- **`offboard_bridge` parameter `sim_fake_gcs_heartbeat`** (default `false`; `sim.launch.py` sets it `true`):
  the bridge pretends to be a ground station (MAVLink heartbeat `MAV_TYPE_GCS`, 1 Hz), because PX4 refuses to
  arm without a GCS connection (`NAV_DLL_ACT` > 0) and the SITL has no QGroundControl.
  **Never enable it on the real drone**: PX4 would always see a GCS, so the GCS-loss failsafe could never trigger.
  On the drone, QGroundControl is the GCS.
- **`offboard_bridge` parameter `sim_test_services`** (default `false`; `sim.launch.py` sets it `true`):
  `~/test_drop_setpoints` stops the offboard stream for `test_drop_time` s (failsafe test). Not on the drone.
- PX4 airframe `4022_gz_f450_arm` sets `COM_OBL_RC_ACT` 5 (offboard loss -> Hold). The default (Position mode)
  cannot run without RC and falls through to the RC-loss action (`NAV_RCL_ACT` 2, Return), which landed the drone
  with the arm out in round 2. **Set `COM_OBL_RC_ACT` on the real drone too** (check it with the RC setup).
- Takeoff is refused unless PX4 runs the rate controller asked through `~/set_indi` (`indi_status.mode`, not only
  the `MC_RATE_MODE` parameter) and INDI has no latched fault, or if `indi_status` is older than 0.5 s (PX4 stops
  publishing it when the INDI rotor geometry is invalid, and then runs PID).

## px4_msgs: keeping the messages in sync with PX4

PX4 and ROS must use the same message definitions: the uXRCE-DDS bridge checks nothing, a changed field silently
garbles the data. `src/px4_msgs/msg` is a copy of the PX4 branch's `msg/*.msg` + `msg/versioned/*.msg` and
`srv/*.srv` (what PX4's `Tools/copy_to_ros_ws.sh` does; the package skeleton comes from `~/mighty_ws/src/px4_msgs`).
`src/px4_msgs/PX4_COMMIT` records the PX4 commit. After any change of `msg/` in PX4 (e.g. `IndiStatus.msg`):

```bash
tools/sync_px4_msgs.sh && colcon build --packages-select px4_msgs     # then rebuild PX4 as usual
git add src/px4_msgs && git commit -m "px4_msgs: sync with PX4 <commit>"
```

A new uORB topic also needs an entry in PX4's `src/modules/uxrce_dds_client/dds_topics.yaml` to reach ROS
(`/fmu/out/indi_status` is already there). `~/mighty_ws/src/px4_msgs` (PX4 6bfe605) is not used here.

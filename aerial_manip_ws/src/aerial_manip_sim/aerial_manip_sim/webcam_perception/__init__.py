"""Fixed-webcam perception of the pick world (SIM ONLY, sim.launch.py mode:=pipeline without perception:=servo / p73
uses it via the world's webcam): copy of the old arm project's assarm_perception (vision, table_localizer,
object_localizer; realtime-object-detection-for-robotic-arm-applications ros2_ws, untracked there, snapshot
INDI_drone/snapshots/old_arm_ros2_ws_src_4466add.tar.gz), 2026-11-09. Changes: imports point to this package; the
node names (table_localizer, object_localizer) and config/perception_sim.yaml are unchanged."""

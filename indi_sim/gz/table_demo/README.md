# Table demo (SIM ONLY)

The arm project's Gazebo demo world and the models it includes, copied on 2026-11-09 so that the sim no longer
depends on `~/realtime-object-detection-for-robotic-arm-applications` (its `ros2_ws/` is untracked there; snapshot
`~/INDI_drone/snapshots/old_arm_ros2_ws_src_4466add.tar.gz`, git commit of the project `4466add`).

| copy | source (`ros2_ws/src/assarm_description/`) | change |
|---|---|---|
| `gz/table_demo/assarm_demo.sdf` | `worlds/assarm_demo.sdf` | none (read by `gz/f450_arm/make_pick_world.py`, config `pick_place.yaml` `table_demo_world`) |
| `gz/models/aruco_marker_0..3/` | `models/aruco_marker_*` | none (DICT_4X4_50, 50 mm on a 62.5 mm tile) |
| `gz/models/lowpoly_ball/meshes/ball_collision.stl` | `models/lowpoly_ball/` | none (80-facet collision of the 50 mm ball) |
| `gz/table_demo/generate_aruco_models.py`, `generate_ball_collision.py` | `scripts/` | none; they write to `../models` relative to their own directory, i.e. `gz/models` here |

The landing stand (`gz/models/arm_stand`, `gz/f450_arm/make_stand.py`) and the P7-3 marker variants
(`make_pick_world.py --floor-markers / --table-markers`) were already indi_sim's own.

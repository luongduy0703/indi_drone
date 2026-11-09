# arm_description

assarm (4-DOF arm + parallel gripper) URDF and meshes for the INDI drone project. This is the **only** arm URDF
source of the sim: `indi_sim/gz/x500_arm/make_x500_arm.py` reads `urdf/assarm.xacro` and `meshes/` from here
(`indi_sim/config/x500_arm.yaml` `arm.description_dir`).

## Source

| | |
|---|---|
| repo | `~/CoVip` (GitHub clone, kept unchanged) |
| commit at copy time | `02a1d71ed2c225da41a0a1348e92cc31fd579595` (2026-11-09) |
| path | `rl_arm5/ros2_ws/src/assarm_description/` |

Copied: `urdf/assarm.xacro`, `urdf/materials.xacro`, `meshes/*.stl` (24 files, identical to the old arm project's
meshes). Not copied: `assarm_ros2_control.xacro`, `assarm.gazebo`, `config/assarm_controllers*.yaml`, `launch/`,
`scripts/test_scenarios.py`, the ament_python scaffolding (standalone CoVip Gazebo / RL; the drone model brings its own
ros2_control, `indi_sim/gz/x500_arm/assarm_x500.ros2_control.xacro`).

## Changes against the source

| file | change |
|---|---|
| `urdf/assarm.xacro` | removed `<link name="world"/>` + `world_to_base_joint` and the `base_z` / `base_roll` properties (root link = `base_link`, mounted by the drone model); removed the includes of `assarm_ros2_control.xacro` and `assarm.gazebo`; `$(find assarm_description)` -> `$(find arm_description)`, `package://assarm_description/` -> `package://arm_description/`; a comment saying so |
| `materials.xacro`, `meshes/` | unchanged |
| `package.xml`, `CMakeLists.txt` | new (ament_cmake, installs `urdf/` and `meshes/`) |

## Differences to the old arm project's URDF (realtime-object-detection-for-robotic-arm-applications, `4466add`)

Checked numerically (link frames, visual mesh poses for random joint angles, 2026-11-09):

- **Kinematics identical**: every visual mesh sits at the same pose for any joint angles; only the frames of
  `Servo1_Pinion_Gear_1` (+35 mm along the J1 axis) and `Servo5_Pinion_Gear_1` (-67.6 mm along the gripper axis)
  moved, with their visual offsets compensating. Finger link frames (ArmModel tool point) unchanged.
- **Mass**: `Servo2_1` 63.1 -> 80.1 g (RDS3120MG), `Servo2_BracketU_1` 11.5 -> 11.0 g, new `Pivot_Arm_Left_1` /
  `Pivot_Arm_Right_1` (1.96 g each, gripper parallelogram, mimic of `Revolute_Joint_Active`): arm 496.3 -> 516.7 g,
  CoM within 2.5 mm. Small gear link inertias (3 g) re-estimated.
- **Joint limits / dynamics**: effort per servo datasheet (J1 1.8, J2 1.45, J3 / J4 / gripper 0.9 N m; old 1.0
  everywhere), velocity 3.0 rad/s (the drone model overrides it with `arm.joint_velocity_limit`), damping 0.1,
  friction 0.01 (old: none).
- **Collisions**: full STL meshes on every link (old: finger boxes only). The drone model keeps its own collision
  policy (one box per link from the visual mesh bounding box, the finger boxes of the old URDF, no collision on the
  pivot arms), see make_x500_arm.py.

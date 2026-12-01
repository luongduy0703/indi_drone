"""Phase 6 B: PX4 SITL + Gazebo (GUI) + ros_gz bridge + uXRCE-DDS agent + aerial_manip_sim nodes in one command.

    source ~/INDI_drone/indi_sim/env/harmonic.sh
    ros2 launch aerial_manip_sim sim.launch.py [mode:=script|pipeline|idle] [rate_mode:=0|1] [gui:=true]
        [scenario:=reach_slow] [pose_source:=estimate|groundtruth] [bag:=true] [tag:=b_test]
        [task:=drone] [joint_speed:=0.8] [nav:=flow|gps|ev] [table_link_clearance:=0.05] [hover_up:=0.04]
        [comp:=none|groundtruth|estimate|vision] [arm_actuator:=gz|servo] [servo_deadband_deg:=1.0]
        [servo_firmware:=none|covip_old|covip_new] [servo_sag:=none|covip]
        [one_sided:=false] [one_sided_offset_deg:=0.0,0.0]
        [perception:=p73|servo]

mode script: world with the landing stand, arm_motion plays config/arm_scenarios.yaml on ~/run.
mode pipeline: world indi_pick_place (stand + table setup of the arm project, make_pick_world.py, models in
  indi_sim/gz), the fixed-webcam perception (webcam_perception, copy of the arm project's, config/perception_sim.yaml)
  and task_manager (aerial_manip_sim's copy, config/task.yaml = the arm project's, unchanged; its two inputs are
  remapped to arm_motion's relay and two thresholds overridden here, TASK_OVERRIDES), started once the model is
  spawned. The old arm project is not needed any more (2026-11-09, CoVip integration).
  task:=drone (only value): the task_manager copy, planner kept clear of the landing gear / body
  (config/f450_obstacles.yaml). task:=original (the arm project's own task_manager, Part B round 2) was removed with
  the dependency on the old project: reproduce it with the tag pre-covip-integration.
  joint_speed: task_manager's joint speed [rad/s] (task.yaml 0.8; Part B lever b: 0.4).
hover_up: the drone works this much above the table frame's hover height (indi_pick_place.json, 1.3 m): the arm base
  is then hover_up higher in the task frame (task_base_offset of arm_motion / task_manager / arm_servo), mission flies
  there (round 4 decision 2: clearance 5 cm needs +4 cm).
comp: none (the pipeline of Part B: object relayed in the arm frame with the drone pose, joint trajectories straight to
  the arm controller) | groundtruth (Part C: object in the table frame, arm_servo compensates the drone motion with the
  Gazebo pose at 50 Hz, SIM ONLY) | estimate (the same with PX4's estimate, /fmu/out/vehicle_odometry, P7-1) |
  vision (P7-3 round 3: onboard_vision's pose from the table markers + LD06, the ball record and the gripper marker
  residual; needs perception:=servo).
perception: p73 (the P7-3 camera mount study, SIM ONLY) | servo (P7-3 round 3, SIM ONLY: the approved camera + LD06 +
  gripper markers A / B, table markers around the ball area, onboard_vision; in mode pipeline it replaces the arm
  project's perception, the fixed webcam is not used).
arm_actuator: gz (default, the JTC arm_controller on gz_ros2_control, Phase 6) | servo (Phase 7 P7-0: servo_model,
  MG996R model with speed limit, PWM command delay and dead band servo_deadband_deg; it serves the arm_controller
  action and topic itself). servo_firmware / servo_sag (2026-11-09, defaults off): the ESP32 firmware stage (CoVip
  as flashed: 50 deg/s ramp + 1 deg rounding; arm_hw: 150 deg/s + whole us) and the measured load sag, servo_model.
nav: flow (default, airframe 4022: optical flow + distance sensor, no GNSS, as the real drone indoors), gps
  (4023, the GNSS configuration of Part B rounds 1-3) or ev (4024, external vision from fake_mocap: the Gazebo pose
  with noise mocap_noise, a slow bias and a delay, Phase 7 P7-1, SIM ONLY).
Flight: ros2 service call /offboard_bridge/takeoff std_srvs/srv/Trigger, then setpoints on /manip/setpoint,
  /offboard_bridge/land (stand landing sequence). The drone is spawned on the stand (A1).
Logs: ULog in PX4 (indi_sim/logs is collected by the flight scripts), rosbag in indi_sim/logs/bags/<tag>_<date>.
Reuses indi_sim (f450_arm_sitl.py / sitl.py): model and world generation, Gazebo and PX4 environment.
"""

import os
import sys
import time
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

SIM = Path.home() / "INDI_drone" / "indi_sim"
BAG_TOPICS = ["/joint_states", "/arm/com", "/arm/com_offset", "/arm/home_error", "/arm/events", "/manip/state",
              "/manip/setpoint", "/manip/arm_unlocked", "/manip/stand", "/fmu/out/indi_status",
              "/fmu/out/vehicle_odometry", "/fmu/out/vehicle_local_position", "/fmu/out/vehicle_status",
              "/fmu/in/trajectory_setpoint", "/task/state", "/task/object_position", "/object/position",
              "/perception/camera_pose", "/clock", "/arm/at_work", "/truth/drone_pose", "/truth/ball_pose",
              "/task/robot_description", "/f450_arm/arm_contacts", "/f450_arm/gear_contacts", "/fmu/out/distance_sensor", "/fmu/out/vehicle_attitude",
              "/fmu/out/vehicle_land_detected", "/servo/state", "/servo/command",
              "/servo_model/state", "/mocap/pose", "/vision/drone_pose", "/vision/state", "/vision/ball_record",
              "/vision/grasp_residual", "/object/position", "/p73/ld06/scan"]
# Phase 6 B decision A: task_manager's stillness / displacement thresholds for an arm on a hovering drone (the object
# moves 2-3 cm per 1.5 s in the arm frame). Consequence: an object moved < 6 cm from home is not put back.
TASK_OVERRIDES = {"settle_tolerance": 0.04, "displaced_threshold": 0.06}


def bag_topics():
    """versioned PX4 topics carry _v<MESSAGE_VERSION> (aerial_manip_sim.px4_topics)"""
    from px4_msgs import msg

    from aerial_manip_sim.px4_topics import px4_topic
    out = []
    for t in BAG_TOPICS:
        if t.startswith("/fmu/"):
            cls = getattr(msg, "".join(w.capitalize() for w in t.split("/")[-1].split("_")))
            t = px4_topic(cls, t)
        out.append(t)
    return out


def setup(context):
    a = lambda n: context.launch_configurations[n]  # noqa: E731
    sys.path.insert(0, str(SIM))
    import json
    import subprocess

    import sitl
    import f450_arm_sitl as xs
    if os.environ.get("INDI_ENV") != "harmonic":
        raise RuntimeError("source ~/INDI_drone/indi_sim/env/harmonic.sh first")
    pipeline = a("mode") == "pipeline"
    if a("task") != "drone":
        raise RuntimeError("task:=original (the old arm project's task_manager) was removed on 2026-11-09: "
                           "git checkout pre-covip-integration to reproduce it")
    xs.stop()  # no other SITL / Gazebo / ROS side of indi_sim (same ROS domain)
    gear_ext = float(a("gear_ext"))
    p73 = a("perception") == "p73"  # P7-3 perception study (SIM ONLY): sensor model variant + floor markers world
    servo = a("perception") == "servo"  # P7-3 round 3 (SIM ONLY): approved camera, table markers, onboard_vision
    if (p73 or servo) and not (pipeline or a("world") == "pick"):
        raise RuntimeError("perception:=p73 / servo needs the pick world (world:=pick)")
    if a("comp") == "vision" and not servo:
        raise RuntimeError("comp:=vision needs perception:=servo")
    xs.generate_if_needed(gear_ext, a("perception"))
    world, world_name, spawn_pose, pad = xs.stand_setup("a1", gear_ext)
    # drone boxes for the arm clearance checks: the gear variant writes its own (F450 + posts and lower skids)
    obstacles = str(xs.model_dir(gear_ext) / "f450_obstacles.yaml" if gear_ext > 0 else
                    _share() / "config" / "f450_obstacles.yaml")
    table_pose = [0.0, 0.0, 0.0, 0.0]
    if pipeline or a("world") == "pick":
        subprocess.run([sys.executable, str(SIM / "gz" / "f450_arm" / "make_pick_world.py")]
                       + (["--floor-markers"] if p73 else ["--table-markers"] if servo else []), check=True,
                       stdout=subprocess.DEVNULL)
        world = SIM / "gz" / "worlds" / ("indi_pick_place_p73.sdf" if p73 else "indi_pick_place_servo.sdf" if servo
                                         else "indi_pick_place.sdf")
        info = json.loads(world.with_suffix(".json").read_text())
        world_name, table_pose = info["world"], info["table_pose"]
    e = xs.env()
    for f in sitl.ROOTFS.glob("parameters*.bson"):  # fresh parameters every run
        f.unlink()
    sitl.install_logger_topics()
    design = json.loads(xs.STAND_DESIGN.read_text())
    sx, sy, _ = (float(v) for v in spawn_pose.split(",")[:3])
    spawn_enu = [sx, sy, float(spawn_pose.split(",")[2])]
    # 4022: indoor, optical flow + distance sensor, no GNSS (as the real drone); 4023: GNSS (rounds 1-3)
    autostart = a("airframe") or {"flow": "4022", "gps": "4023", "ev": "4024"}[a("nav")]
    px4_env = {**e, "PX4_SYS_AUTOSTART": autostart, "PX4_SIM_MODEL": "gz_f450_arm", "PX4_GZ_WORLD": world_name,
               "PX4_GZ_MODELS": str(xs.model_dir(gear_ext, a("perception")).parent), "PX4_GZ_MODEL_POSE": spawn_pose, "HEADLESS": "1",
               "PX4_PARAM_MC_RATE_MODE": a("rate_mode")}
    for kv in filter(None, a("px4_params").split(",")):  # extra PX4 parameters at boot (NAME=VALUE)
        k, v = kv.split("=", 1)
        px4_env[f"PX4_PARAM_{k.strip()}"] = v.strip()
    if a("nav") == "ev":  # the EKF delay matches fake_mocap's (P7-1 decision 2c) unless ekf_ev_delay is given
        ekf_delay = float(a("ekf_ev_delay")) if a("ekf_ev_delay") else float(a("mocap_delay"))
        px4_env["PX4_PARAM_EKF2_EV_DELAY"] = str(round(1000 * ekf_delay, 1))
    sim_time = {"use_sim_time": True}
    from aerial_manip_sim.arm_motion import TASK_BASE_OFFSET
    task_offset = [TASK_BASE_OFFSET[0], TASK_BASE_OFFSET[1], TASK_BASE_OFFSET[2] + float(a("hover_up"))]
    comp = a("comp") in ("groundtruth", "estimate", "vision")
    actions = [SetEnvironmentVariable(k, v) for k, v in e.items() if os.environ.get(k) != v]
    actions += [
        ExecuteProcess(cmd=["gz", "sim", "--verbose=2", "-r", "-s", str(world)], env=e, output="log",
                       sigterm_timeout="5"),
        # PX4 once the world runs (px4-rc.gzsim then spawns the model into the running Gazebo)
        ExecuteProcess(cmd=["bash", "-c", f"until gz topic -l | grep -q /world/{world_name}/clock; do sleep 0.5; "
                                          "done; exec ./bin/px4 -d"],
                       cwd=str(sitl.BUILD_DIR), env=px4_env, output="log", sigterm_timeout="5"),
        ExecuteProcess(cmd=["MicroXRCEAgent", "udp4", "-p", "8888"], output="log"),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(xs.ROS_LAUNCH)),
                                 launch_arguments={"arm_actuator": a("arm_actuator")}.items()),
        # contact sensors of every arm collision (make_f450_arm.py): table, ball, stand, floor and, with self_collide,
        # the drone itself; for the bag (Phase 6 B decision 4)
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="contacts_bridge", output="log",
             arguments=["/f450_arm/arm_contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
                        "/f450_arm/gear_contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts"]),
        Node(package="aerial_manip_sim", executable="stand_publisher", parameters=[sim_time, {"gear_ext": gear_ext}],
             output="screen"),
        Node(package="aerial_manip_sim", executable="offboard_bridge", output="screen",
             parameters=[sim_time, {"spawn_enu": spawn_enu, "stand_wall_top": design["wall_height"],
                                    "sim_fake_gcs_heartbeat": True,  # SITL only (no QGC); never on the drone
                                    "sim_test_services": True,       # SITL only: ~/test_drop_setpoints
                                    # SITL only: the ground monitor logs its trip without disarming (gear touch test)
                                    "sim_monitor_log_only": a("monitor_log_only") == "true",
                                    "hover_height": float(a("hover_height")),
                                    # range level on a flat surface: the sensor sits gear_ext higher above the skids
                                    "monitor.ground_range": 0.185 + gear_ext,
                                    # the longer gear leaves the skids ~6 cm above the table at the work height: the
                                    # 8 cm contact margin read that as ground contact (forced disarm, P7-1 2026-10-28)
                                    "monitor.contact_margin": 0.03 if gear_ext > 0 else 0.08}, _landing_params()]),
        Node(package="aerial_manip_sim", executable="arm_motion", output="screen",
             additional_env={"PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python"},
             parameters=[sim_time, {"mode": a("mode"), "scenario": a("scenario"), "pose_source": a("pose_source"),
                                    "scenarios_file": str(_share() / "config" / "arm_scenarios.yaml"),
                                    "spawn_enu": spawn_enu, "table_pose": table_pose, "gz_world": world_name,
                                    "task_base_offset": task_offset, "relay_frame": "table" if comp else "arm"}]),
    ]
    if a("nav") == "ev":  # SIM ONLY: motion capture from the Gazebo pose
        actions.append(Node(package="aerial_manip_sim", executable="fake_mocap", output="screen",
                            additional_env={"PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python"},
                            parameters=[sim_time, {"gz_world": world_name, "origin_enu": spawn_enu,
                                                   "noise_pos": float(a("mocap_noise")),
                                                   "delay": float(a("mocap_delay")),
                                                   "rate": float(a("mocap_rate")),
                                                   "bias_std": float(a("mocap_bias")),
                                                   "seed": int(a("mocap_seed"))}]))
    if a("arm_actuator") == "servo":
        actions.append(Node(package="aerial_manip_sim", executable="servo_model", output="screen",
                            parameters=[sim_time, {"deadband_deg": float(a("servo_deadband_deg")),
                                                   "firmware": a("servo_firmware"), "sag": a("servo_sag")}]))
    if a("gui") == "true":
        actions.append(ExecuteProcess(cmd=["gz", "sim", "-g"], env=e, output="log"))
    if pipeline:
        # started once the model is spawned and ros2_control runs (/joint_states): starting them together with the
        # spawn raced gz_ros2_control's robot_description request (1/5 starts hung)
        wait_spawn = Node(package="aerial_manip_sim", executable="wait_topic", output="log",
                          arguments=["/joint_states", "sensor_msgs/msg/JointState"])
        # the fixed-webcam perception (copy of the arm project's, webcam_perception, SIM ONLY) unless the onboard
        # camera replaces it (perception:=servo)
        pipeline_nodes = [] if servo else [
            Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                 arguments=["/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
                            "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo"],
                 remappings=[("/camera/image", "/camera/image_raw")])] + [
            Node(package="aerial_manip_sim", executable=f"webcam_{n}", name=n, output="screen",
                 parameters=[str(_share() / "config" / "perception_sim.yaml"), sim_time])
            for n in ("table_localizer", "object_localizer")]
        pipeline_nodes += [
            Node(package="aerial_manip_sim", executable="drone_task_manager", name="task_manager", output="screen",
                 parameters=[str(_share() / "config" / "task.yaml"), sim_time, TASK_OVERRIDES,
                             {"joint_speed": float(a("joint_speed"))},
                             {"drone_obstacles": obstacles,
                              "joint_limits": str(_share() / "config" / "joint_limits.yaml"),
                              "table_link_clearance": float(a("table_link_clearance")),
                              "task_base_offset": task_offset,
                              "arm_action": "/arm_servo/follow_joint_trajectory" if comp else
                              "/arm_controller/follow_joint_trajectory",
                              "sim_table_contact_stop": True}],  # SIM ONLY (Gazebo contacts)
                 remappings=[("robot_description", "/task/robot_description"),
                             ("object/position", "/task/object_position")]),
        ]
        if comp:  # groundtruth: SIM ONLY
            pipeline_nodes.append(Node(package="aerial_manip_sim", executable="arm_servo", output="screen",
                                       parameters=[sim_time, {
                                           "pose_source": a("comp"), "origin_enu": spawn_enu,
                                           "table_pose": table_pose, "task_base_offset": task_offset,
                                           "joint_limits": str(_share() / "config" / "joint_limits.yaml"),
                                           "drone_obstacles": obstacles,
                                           "one_sided": a("one_sided").lower() == "true",
                                           "one_sided_offset_deg": [float(v) for v in
                                                                    a("one_sided_offset_deg").split(",")]}]))
        actions += [wait_spawn, RegisterEventHandler(OnProcessExit(target_action=wait_spawn,
                                                                   on_exit=pipeline_nodes))]
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if servo:  # SIM ONLY: the approved camera + LD06 to ROS, onboard_vision (P7-3 round 3)
        import yaml
        sc = yaml.safe_load(open(SIM / "config" / "f450_arm.yaml"))["perception_servo"]
        actions += [
            Node(package="ros_gz_bridge", executable="parameter_bridge", name="servo_bridge", output="log",
                 arguments=[f"/p73/{sc['camera']['name']}/image@sensor_msgs/msg/Image[gz.msgs.Image",
                            f"/p73/{sc['lidar']['name']}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"],
                 parameters=[sim_time]),
            Node(package="aerial_manip_sim", executable="onboard_vision", output="screen",
                 parameters=[sim_time, {"table_pose": table_pose, "task_base_offset": task_offset,
                                        "drone_obstacles": obstacles,
                                        "snap_dir": str(SIM / "logs" / f"{a('tag')}_{stamp}.servo_snaps")}])]
    if p73:  # SIM ONLY perception study: images / scans to ROS, the probe keeps detections and scans (P7-3)
        import yaml
        pc = yaml.safe_load(open(SIM / "config" / "f450_arm.yaml"))["perception_p73"]
        topics = [f"/p73/{m['name']}/image@sensor_msgs/msg/Image[gz.msgs.Image" for m in pc["camera"]["mounts"]]
        topics.append(f"/p73/{pc['lidar']['name']}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan")
        actions += [
            Node(package="ros_gz_bridge", executable="parameter_bridge", name="p73_bridge", output="log",
                 arguments=topics, parameters=[sim_time]),
            ExecuteProcess(cmd=[sys.executable, str(SIM / "p73_probe.py"), "--out",
                                str(SIM / "logs" / f"{a('tag')}_{stamp}.p73")], output="log", sigterm_timeout="10")]
    if a("bag") == "true":
        out = SIM / "logs" / "bags" / f"{a('tag')}_{stamp}"
        out.parent.mkdir(parents=True, exist_ok=True)
        actions.append(ExecuteProcess(cmd=["ros2", "bag", "record", "--use-sim-time", "-o", str(out), *bag_topics()],
                                      output="log"))
    return actions


def _share():
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("aerial_manip_sim"))


def _landing_params():
    import yaml
    lc = yaml.safe_load(open(SIM / "config" / "arm_stand.yaml"))["landing"]
    return {f"landing.{k}": v for k, v in lc.items()}


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="script", description="script | pipeline | idle"),
        DeclareLaunchArgument("rate_mode", default_value="1", description="MC_RATE_MODE at boot: 0 PID, 1 INDI"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("scenario", default_value="reach_slow"),
        DeclareLaunchArgument("pose_source", default_value="estimate", description="estimate | groundtruth"),
        DeclareLaunchArgument("hover_height", default_value="1.3", description="m above the floor"),
        DeclareLaunchArgument("bag", default_value="true"),
        DeclareLaunchArgument("task", default_value="drone",
                              description="drone (original: removed, tag pre-covip-integration)"),
        DeclareLaunchArgument("joint_speed", default_value="0.8", description="task_manager joint speed [rad/s]"),
        DeclareLaunchArgument("tag", default_value="b_sim"),
        DeclareLaunchArgument("table_link_clearance", default_value="0.05",
                              description="task:=drone: every arm link above the table along the transits [m], 0 = off."
                              " 0.05 with hover_up 0.04 (round 4 decision 2, 312 cm2 usable); the measured worst hover"
                              " height error (GNSS, 8.2 cm) leaves no plannable object position"),
        DeclareLaunchArgument("hover_up", default_value="0.04",
                              description="m above the table frame's hover height (round 4 decision 2)"),
        DeclareLaunchArgument("comp", default_value="none",
                              description="none | groundtruth (arm_servo base-motion compensation, SIM ONLY) | "
                              "estimate (the same with PX4's estimate)"),
        DeclareLaunchArgument("nav", default_value="flow",
                              description="flow (optical flow + range finder, no GNSS: airframe 4022) | gps (4023) | "
                              "ev (fake motion capture, 4024, SIM ONLY)"),
        DeclareLaunchArgument("mocap_noise", default_value="0.01",
                              description="nav:=ev: fake_mocap white position noise, standard deviation [m]"),
        DeclareLaunchArgument("mocap_delay", default_value="0.02",
                              description="nav:=ev: fake_mocap delay [s], EKF2_EV_DELAY set to match"),
        DeclareLaunchArgument("mocap_rate", default_value="50", description="nav:=ev: fake_mocap rate [Hz]"),
        DeclareLaunchArgument("mocap_seed", default_value="0",
                              description="nav:=ev: fake_mocap noise seed (the same noise / bias every run for one)"),
        DeclareLaunchArgument("gear_ext", default_value="0",
                              description="longer landing gear variant [m] (make_f450_arm.py --gear-ext, P7-1 "
                                          "2026-10-28): skids that much lower; 0 = the F450 gear"),
        DeclareLaunchArgument("perception", default_value="",
                              description="p73: SIM ONLY P7-3 perception study (make_f450_arm.py --perception "
                                          "cameras / LD06-like lidar / gripper marker, floor ArUco world) | servo: "
                                          "SIM ONLY P7-3 visual servoing (approved camera, table markers, "
                                          "onboard_vision); world:=pick"),
        DeclareLaunchArgument("world", default_value="",
                              description="pick: the pick world (table, ball) also in mode script / idle; mode "
                                          "pipeline always uses it"),
        DeclareLaunchArgument("monitor_log_only", default_value="false",
                              description="SIM ONLY test: offboard_bridge's ground monitor logs a trip, no disarm"),
        DeclareLaunchArgument("airframe", default_value="",
                              description="PX4_SYS_AUTOSTART instead of the nav default (e.g. 4025, PID autotuned)"),
        DeclareLaunchArgument("px4_params", default_value="",
                              description="extra PX4 parameters at boot, NAME=VALUE[,NAME=VALUE]"),
        DeclareLaunchArgument("ekf_ev_delay", default_value="",
                              description="nav:=ev: EKF2_EV_DELAY [s] when it must differ from mocap_delay (mismatch "
                                          "test, P7-1); empty = mocap_delay"),
        DeclareLaunchArgument("mocap_bias", default_value="0.005",
                              description="nav:=ev: fake_mocap slow bias, standard deviation per axis [m]"),
        DeclareLaunchArgument("arm_actuator", default_value="gz",
                              description="gz (JTC on gz_ros2_control) | servo (servo_model, MG996R model, P7-0)"),
        DeclareLaunchArgument("servo_firmware", default_value="none",
                              description="arm_actuator:=servo: none | covip_old | covip_new (servo_model)"),
        DeclareLaunchArgument("servo_sag", default_value="none", description="none | covip (servo_model)"),
        DeclareLaunchArgument("servo_deadband_deg", default_value="1.0",
                              description="arm_actuator:=servo: dead band width [deg]"),
        DeclareLaunchArgument("one_sided", default_value="false",
                              description="comp:=vision: J2 / J3 reach the grasp commands from one side (arm_servo, "
                                          "P7-3 round 6 (a))"),
        DeclareLaunchArgument("one_sided_offset_deg", default_value="0.0,0.0",
                              description="one_sided: J2,J3 offset along the approach direction [deg]"),
        OpaqueFunction(function=setup),
    ])

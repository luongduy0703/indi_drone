"""ROS 2 side of x500_arm (Part A test, becomes aerial_manip_sim in Part B). Source env/harmonic.sh first.

    ros2 launch ~/INDI_drone/indi_sim/launch/x500_arm_ros.launch.py

robot_state_publisher with the generated arm_x500.urdf (the gz_ros2_control plugin of the model blocks until
it can read robot_description from this node), /clock bridge, then the controllers of the arm project
(joint_state_broadcaster, arm_controller, gripper_controller) once the controller manager is up.
Start it before or together with 'make px4_sitl gz_x500_arm'.
"""
import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node

MODEL = Path(os.environ.get("PX4_DIR", Path.home() / "INDI_drone" / "PX4-Autopilot")) / \
    "Tools" / "simulation" / "gz" / "models" / "x500_arm"


def generate_launch_description():
    robot_description = (MODEL / "arm_x500.urdf").read_text()
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
               parameters=[{"robot_description": robot_description, "use_sim_time": True}])
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                  arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"])

    def spawner(name):
        # the controller manager only exists once PX4 has spawned the model: wait for it
        return Node(package="controller_manager", executable="spawner", output="screen",
                    arguments=[name, "--controller-manager", "/controller_manager",
                               "--controller-manager-timeout", "300"])

    jsb = spawner("joint_state_broadcaster")
    return LaunchDescription([
        rsp, bridge, jsb,
        RegisterEventHandler(OnProcessExit(target_action=jsb,
                                           on_exit=[spawner("arm_controller"), spawner("gripper_controller")])),
    ])

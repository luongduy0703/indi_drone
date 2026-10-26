# Source (do not execute): environment for PX4 SITL (Gazebo Harmonic) + ROS 2 Humble + x500_arm.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh
# ros_gz / gz_ros2_control for Harmonic come from the source overlay ~/INDI_drone/gz_harmonic_ws
# (build_overlay.sh); the apt packages (ros-humble-ros-gz, ros-humble-gz-ros2-control) are Fortress builds
# and stay installed for the original arm demo (fortress.sh). Do not source both scripts in one shell.
if [ -n "$INDI_ENV" ] && [ "$INDI_ENV" != harmonic ]; then
    echo "harmonic.sh: this shell already has the $INDI_ENV environment, open a new terminal" >&2
    return 1
fi
export INDI_ENV=harmonic
export GZ_VERSION=harmonic
source /opt/ros/humble/setup.bash
source "$HOME/INDI_drone/gz_harmonic_ws/install/setup.bash"
[ -f "$HOME/INDI_drone/aerial_manip_ws/install/setup.bash" ] && source "$HOME/INDI_drone/aerial_manip_ws/install/setup.bash"
# arm project packages (perception, task_manager) for aerial_manip_sim mode "pipeline": local_setup only, so its
# underlay (built against the apt / Fortress ros_gz) is not sourced over the Harmonic overlay
ARM_WS="$HOME/realtime-object-detection-for-robotic-arm-applications/ros2_ws/install/local_setup.bash"
[ -f "$ARM_WS" ] && source "$ARM_WS"

# ROS 2 / DDS: same domain as the arm project (~/.bashrc) and as PX4 (UXRCE_DDS_DOM_ID in the
# x500_arm airframe); the uXRCE-DDS agent puts the PX4 topics on the domain PX4 requests.
export ROS_DOMAIN_ID=57
# Gazebo transport ignores ROS_DOMAIN_ID: PX4 (make px4_sitl / sitl.py), ros_gz_bridge and `gz topic`
# must share partition and IP. PX4's make target sets GZ_IP=127.0.0.1.
unset IGN_PARTITION IGN_IP
export GZ_PARTITION="indi_$(hostname)"
export GZ_IP=127.0.0.1

# gz_ros2_control system plugin (overlay) for x500_arm; PX4's gz_env.sh appends its own paths to these
export GZ_SIM_SYSTEM_PLUGIN_PATH="$HOME/INDI_drone/gz_harmonic_ws/install/gz_ros2_control/lib${GZ_SIM_SYSTEM_PLUGIN_PATH:+:$GZ_SIM_SYSTEM_PLUGIN_PATH}"
# models for manual runs (x500_arm_sitl.py sets its own): indi_sim copies (x500_arm, generated) and PX4 originals
# (x500_base). PX4 spawns from $PX4_GZ_MODELS only if Gazebo is already running (px4-rc.gzsim), see README.
export GZ_SIM_RESOURCE_PATH="$HOME/INDI_drone/indi_sim/gz/models:$HOME/INDI_drone/PX4-Autopilot/Tools/simulation/gz/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"

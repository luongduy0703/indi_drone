# Source (do not execute): environment of the original arm project (Gazebo Fortress, apt ros_gz /
# gz_ros2_control), unchanged from its report:
#   source ~/INDI_drone/indi_sim/env/fortress.sh
#   ros2 launch assarm_task sim_demo.launch.py
if [ -n "$INDI_ENV" ] && [ "$INDI_ENV" != fortress ]; then
    echo "fortress.sh: this shell already has the $INDI_ENV environment, open a new terminal" >&2
    return 1
fi
export INDI_ENV=fortress
export GZ_VERSION=fortress
source /opt/ros/humble/setup.bash
source "$HOME/realtime-object-detection-for-robotic-arm-applications/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID=57
# the arm launch file uses IGN_PARTITION (or GZ_PARTITION) or a per-host default
unset GZ_PARTITION GZ_IP
export IGN_PARTITION="assarm_$(hostname)"

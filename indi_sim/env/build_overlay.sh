#!/bin/bash
# Builds ros_gz + gz_ros2_control (branch humble) for Gazebo Harmonic in ~/INDI_drone/gz_harmonic_ws,
# without touching the apt (Fortress) packages. Sources: gz_harmonic.repos.
set -e
WS="$HOME/INDI_drone/gz_harmonic_ws"
mkdir -p "$WS/src"
cd "$WS/src"
while read -r name url branch; do
    [ -z "$name" ] || [ "${name#\#}" != "$name" ] && continue
    [ -d "$name" ] || git clone -b "$branch" "$url" "$name"
done < "$(dirname "$(readlink -f "$0")")/gz_harmonic.repos"
cd "$WS"
env -i HOME="$HOME" PATH=/usr/bin:/bin bash -c 'source /opt/ros/humble/setup.bash && export GZ_VERSION=harmonic &&
    colcon build --packages-up-to ros_gz_bridge ros_gz_sim ros_gz_image ros_gz_interfaces gz_ros2_control \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF --parallel-workers 3'

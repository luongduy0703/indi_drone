#!/bin/bash
# Manual SITL with the Gazebo GUI and the interactive pxh shell, F450 (airframe 4026_gz_f450).
#   ./launch_gui.sh [MC_RATE_MODE (0|1), default 0] [world, default default]
# Then fly with QGroundControl or, in a second terminal:
#   python3 scenarios.py hover --mode 1 --attach
# Gazebo is started here, then PX4: the f450 model lives in indi_sim/gz/models, and PX4 only spawns from
# $PX4_GZ_MODELS when Gazebo already runs (when it starts Gazebo itself, gz_env.sh points it at PX4's models).
set -e
SIM_DIR="$(cd "$(dirname "$0")" && pwd)"
PX4_DIR="${PX4_DIR:-$SIM_DIR/../PX4-Autopilot}"
BUILD="$PX4_DIR/build/px4_sitl_default"
ROOTFS="$BUILD/rootfs"
WORLD="${2:-default}"

# rootfs/etc is a symlink to build/etc (created by px4 at startup)
mkdir -p "$BUILD/etc/logging"
cp "$SIM_DIR/config/logger_topics.txt" "$BUILD/etc/logging/logger_topics.txt"
rm -f "$ROOTFS"/parameters*.bson

export GZ_IP=127.0.0.1
export GZ_SIM_RESOURCE_PATH="$SIM_DIR/gz/models:$PX4_DIR/Tools/simulation/gz/models:$PX4_DIR/Tools/simulation/gz/worlds"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$BUILD/src/modules/simulation/gz_plugins${GZ_SIM_SYSTEM_PLUGIN_PATH:+:$GZ_SIM_SYSTEM_PLUGIN_PATH}"
export GZ_SIM_SERVER_CONFIG_PATH="$PX4_DIR/src/modules/simulation/gz_bridge/server.config"
pkill -9 -f "[g]z sim" || true
gz sim --verbose=1 -r -s "$PX4_DIR/Tools/simulation/gz/worlds/$WORLD.sdf" > /dev/null 2>&1 &
until gz topic -l | grep -q "^/world/.*/clock"; do sleep 0.5; done
gz sim -g > /dev/null 2>&1 &
trap 'pkill -9 -f "[g]z sim"' EXIT

export PX4_PARAM_MC_RATE_MODE="${1:-0}"
export PX4_GZ_MODELS="$SIM_DIR/gz/models"
export PX4_SYS_AUTOSTART=4026
export HEADLESS=1
cd "$PX4_DIR"
make px4_sitl gz_f450

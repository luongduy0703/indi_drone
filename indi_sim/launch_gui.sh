#!/bin/bash
# Manual SITL with the Gazebo GUI and the interactive pxh shell.
#   ./launch_gui.sh [MC_RATE_MODE (0|1), default 0] [world, default default]
# Then fly with QGroundControl or, in a second terminal:
#   python3 scenarios.py hover --mode 1 --attach
set -e
SIM_DIR="$(cd "$(dirname "$0")" && pwd)"
PX4_DIR="${PX4_DIR:-$SIM_DIR/../PX4-Autopilot}"
BUILD="$PX4_DIR/build/px4_sitl_default"
ROOTFS="$BUILD/rootfs"

# rootfs/etc is a symlink to build/etc (created by px4 at startup)
mkdir -p "$BUILD/etc/logging"
cp "$SIM_DIR/config/logger_topics.txt" "$BUILD/etc/logging/logger_topics.txt"
rm -f "$ROOTFS"/parameters*.bson

export PX4_PARAM_MC_RATE_MODE="${1:-0}"
export PX4_GZ_WORLD="${2:-default}"
unset HEADLESS
cd "$PX4_DIR"
make px4_sitl gz_x500

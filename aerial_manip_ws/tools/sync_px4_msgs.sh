#!/bin/bash
# Copy the uORB message definitions of the PX4 branch into src/px4_msgs (same as PX4's Tools/copy_to_ros_ws.sh,
# without cloning px4_msgs: the package skeleton is kept from ~/mighty_ws/src/px4_msgs, CMakeLists / package.xml).
# Run after every change of msg/ in the PX4 branch (e.g. IndiStatus.msg), then rebuild:
#   tools/sync_px4_msgs.sh && colcon build --packages-select px4_msgs
# The PX4 commit the definitions come from is written to src/px4_msgs/PX4_COMMIT. PX4 and ROS must use the same
# definitions: uXRCE-DDS checks nothing, a field mismatch silently garbles the data.
set -e
PX4=${PX4:-$HOME/INDI_drone/PX4-Autopilot}
DST=$(cd "$(dirname "$0")/.." && pwd)/src/px4_msgs
mkdir -p "$DST/msg" "$DST/srv"
rm -f "$DST"/msg/*.msg "$DST"/srv/*.srv
cp "$PX4"/msg/*.msg "$PX4"/msg/versioned/*.msg "$DST/msg/"
cp "$PX4"/srv/*.srv "$DST/srv/"
dirty=$(git -C "$PX4" status --porcelain -- msg srv | head -1)
echo "$(git -C "$PX4" rev-parse HEAD)$([ -n "$dirty" ] && echo ' (+ uncommitted msg changes)') $(git -C "$PX4" rev-parse --abbrev-ref HEAD)" > "$DST/PX4_COMMIT"
echo "px4_msgs: $(ls "$DST"/msg | wc -l) msg, $(ls "$DST"/srv | wc -l) srv from $(cat "$DST/PX4_COMMIT")"

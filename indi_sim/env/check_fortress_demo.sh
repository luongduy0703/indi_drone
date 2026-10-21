#!/bin/bash
# Check that the original arm demo (Gazebo Fortress, apt ros_gz / gz_ros2_control) still runs a full
# pick-and-return: headless sim_demo.launch.py, wait for IDLE, move the ball off the home point, wait for
# task_manager to put it back, print the final ball position. Run in a fresh shell, no other sim on domain 57.
#   ~/INDI_drone/indi_sim/env/check_fortress_demo.sh [x y]     (ball target, default 0.12 -0.05, world frame)
X=${1:-0.12}
Y=${2:--0.05}
LOG=${LOG:-/tmp/fortress_demo_check.log}
source "$(dirname "$0")/fortress.sh" || exit 1

setsid ros2 launch assarm_task sim_demo.launch.py gui:=false rviz:=false > "$LOG" 2>&1 &
PGID=$!
trap 'kill -INT -- -$PGID 2>/dev/null; sleep 3; kill -KILL -- -$PGID 2>/dev/null' EXIT

wait_for() {  # pattern timeout_s
    local t=0
    until grep -q "$1" "$LOG"; do
        sleep 1; t=$((t + 1))
        [ $t -ge "$2" ] && { echo "TIMEOUT waiting for: $1"; return 1; }
    done
    return 0
}
wait_for "COOLDOWN -> IDLE" 120 || exit 1
echo "demo up, task_manager IDLE; moving the ball to ($X, $Y)"
ign service -s /world/assarm_demo/set_pose --reqtype ignition.msgs.Pose --reptype ignition.msgs.Boolean \
    --timeout 3000 --req "name: \"ball\", position: {x: $X, y: $Y, z: 0.03}"
wait_for "RETURNING" 60 || exit 1
if wait_for "object put back on the home point\|Cannot return\|motion failed\|attempts in a row" 180; then
    grep "task_manager\]" "$LOG" | sed 's/.*\[task_manager\]: //' | tail -8
fi
sleep 3
echo "ball pose (home point 0, -0.12):"
ign model -m ball -p 2>/dev/null | grep -A1 "XYZ"
grep -q "object put back on the home point" "$LOG" && echo "RESULT: pick-and-return OK" || echo "RESULT: FAILED"

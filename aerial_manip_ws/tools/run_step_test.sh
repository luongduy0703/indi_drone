#!/bin/bash
# Phase 7 P7-0: arm joint response in hover (joint_step_test next to `mission cycle`, mode idle, nav gps, INDI).
#   source ~/INDI_drone/indi_sim/env/harmonic.sh
#   tools/run_step_test.sh <tag> ["<extra launch args>"]
# Output: indi_sim/logs/<tag>_<date>.{launch.log,mission.json,steps.json,ulg}
TAG=$1; LARGS=$2
LOGS=$HOME/INDI_drone/indi_sim/logs
OUT=$LOGS/${TAG}_$(date +%Y%m%d_%H%M%S)
cd "$(dirname "$0")/.." || exit 1
ros2 run aerial_manip_sim joint_step_test --out "$OUT.steps.json" > "$OUT.steps.log" 2>&1 &
STEP=$!
tools/run_mission.sh "$TAG" "mode:=idle rate_mode:=1 nav:=gps bag:=false $LARGS" "cycle --indi --hover 120" | \
    grep -E "ERROR|mission exit|verdict"
wait $STEP; echo "step test exit $?, $OUT.steps.json"

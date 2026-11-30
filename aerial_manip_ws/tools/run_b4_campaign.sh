#!/bin/bash
# Phase 6 B round 4 (decisions of 2026-10-26 on round 3). One SITL at a time, logs are never deleted.
#   nav      hover over the table at the work position (mission hover_table, 30 s, arm at rest), optical flow +
#            distance sensor (nav:=flow, airframe 4022) vs GNSS (nav:=gps, 4023), PID / INDI, n=3 each (decision 0)
#   flip     one motor failed in Gazebo while hovering: PX4's failure detector must terminate (decision 1), PID, INDI
#   refuse   takeoff refusal test with indi_status always published (decision 3), INDI
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && tools/run_b4_campaign.sh [--only nav|flip|refuse]
cd "$(dirname "$0")/.." || exit 1
ONLY=${2:-all}; [ "$1" = "--only" ] || ONLY=all
RUNS=()
if [ "$ONLY" = all ] || [ "$ONLY" = nav ]; then
    for i in 1 2 3; do
        for nav in flow gps; do
            RUNS+=("b4_nav_${nav}_indi|mode:=pipeline rate_mode:=1 nav:=$nav|hover_table --indi --hover 30")
            RUNS+=("b4_nav_${nav}_pid|mode:=pipeline rate_mode:=0 nav:=$nav|hover_table --pid --hover 30")
        done
    done
fi
if [ "$ONLY" = all ] || [ "$ONLY" = flip ]; then
    RUNS+=("b4_flip_indi|mode:=script rate_mode:=1|flip --indi")
    RUNS+=("b4_flip_pid|mode:=script rate_mode:=0|flip --pid")
fi
if [ "$ONLY" = all ] || [ "$ONLY" = refuse ]; then
    RUNS+=("b4_refuse_indi|mode:=script rate_mode:=1|refuse --indi --hover 5")
fi
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | grep -E "ERROR|refused|mission exit|verdict|termination|nav_state 13"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

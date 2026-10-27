#!/bin/bash
# Phase 6 C (decisions of 2026-10-27 on round 4). One SITL at a time, logs are never deleted.
#   floor  SITL drag on the floor (round 4 slide): offboard_bridge's ground monitor must disarm, PID / INDI n=3
#   pick   ball at task (0, -0.19), nav:=gps (stand-in for a good indoor positioning, NOT the real drone's sensors),
#          table_link_clearance 0.05, hover_up 0.04: original pipeline (comp:=none) vs base-motion compensation with
#          the ground truth drone pose (comp:=groundtruth, arm_servo), PID / INDI, n=3 each
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && tools/run_c_campaign.sh [--only floor|pick]
cd "$(dirname "$0")/.." || exit 1
ONLY=${2:-all}; [ "$1" = "--only" ] || ONLY=all
RUNS=()
if [ "$ONLY" = all ] || [ "$ONLY" = floor ]; then
    for i in 1 2 3; do
        RUNS+=("c_floor_pid|mode:=script rate_mode:=0 nav:=gps|floor --pid")
        RUNS+=("c_floor_indi|mode:=script rate_mode:=1 nav:=gps|floor --indi")
    done
fi
if [ "$ONLY" = all ] || [ "$ONLY" = pick ]; then
    for i in 1 2 3; do
        for comp in none groundtruth; do
            c=${comp/groundtruth/gt}
            RUNS+=("c_pick_${c}_pid|mode:=pipeline rate_mode:=0 nav:=gps comp:=$comp|pick --pid --ball 0 -0.19")
            RUNS+=("c_pick_${c}_indi|mode:=pipeline rate_mode:=1 nav:=gps comp:=$comp|pick --indi --ball 0 -0.19")
        done
    done
fi
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | \
        grep -E "ERROR|pick failed|refused|mission exit|ball \(truth\)|verdict|armed .*bridge|nav_state 13"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

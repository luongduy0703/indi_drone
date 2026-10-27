#!/bin/bash
# Phase 7 P7-0: pick with the MG996R servo model (arm_actuator:=servo), base-motion compensation with the ground truth
# pose (comp:=groundtruth, SIM ONLY), INDI, nav:=gps, ball at task (0, -0.19); dead band 1 deg and none, n=3 each.
# One SITL at a time, logs are never deleted.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && tools/run_p70_campaign.sh
cd "$(dirname "$0")/.." || exit 1
RUNS=()
for i in 1 2 3; do
    for db in 1 0; do
        RUNS+=("p70_pick_gt_indi_db$db|mode:=pipeline rate_mode:=1 nav:=gps comp:=groundtruth arm_actuator:=servo \
servo_deadband_deg:=$db.0|pick --indi --ball 0 -0.19")
    done
done
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | \
        grep -E "ERROR|pick failed|refused|mission exit|ball \(truth\)|verdict|armed .*bridge|nav_state 13"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

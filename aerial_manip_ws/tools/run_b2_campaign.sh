#!/bin/bash
# Phase 6 B second round (decisions of 2026-10-26): pick n=3 PID/INDI with the estimate + n=3 INDI with ground
# truth, cycle n=3 PID/INDI (30 s hover), PID boot -> INDI switch n=3. One SITL at a time, logs are never deleted.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && tools/run_b2_campaign.sh [--only pick|cycle|switch]
cd "$(dirname "$0")/.." || exit 1
ONLY=${2:-all}; [ "$1" = "--only" ] || ONLY=all
RUNS=()
if [ "$ONLY" = all ] || [ "$ONLY" = pick ]; then
    for i in 1 2 3; do
        RUNS+=("b2_pick_est_pid|mode:=pipeline pose_source:=estimate rate_mode:=0|pick --pid")
        RUNS+=("b2_pick_est_indi|mode:=pipeline pose_source:=estimate rate_mode:=1|pick --indi")
        RUNS+=("b2_pick_gt_indi|mode:=pipeline pose_source:=groundtruth rate_mode:=1|pick --indi")
    done
fi
if [ "$ONLY" = all ] || [ "$ONLY" = cycle ]; then
    for i in 1 2 3; do
        RUNS+=("b2_cycle_pid|mode:=script rate_mode:=0|cycle --hover 30 --pid")
        RUNS+=("b2_cycle_indi|mode:=script rate_mode:=1|cycle --hover 30 --indi")
    done
fi
if [ "$ONLY" = all ] || [ "$ONLY" = switch ]; then
    for i in 1 2 3; do RUNS+=("b2_switch|mode:=script rate_mode:=0|cycle --hover 10 --indi"); done
fi
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | grep -E "ERROR|pick failed|refused|mission exit|ball \(truth\)"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

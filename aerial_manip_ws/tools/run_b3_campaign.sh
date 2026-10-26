#!/bin/bash
# Phase 6 B closing runs (decisions of 2026-10-26, round 3). One SITL at a time, logs are never deleted.
#   repro    original pipeline of round 2 (arm project task_manager, ball 0.10 -0.05), INDI estimate / ground truth
#            n=3 each, now with the arm contact sensors in the bag and self_collide on (decision 4)
#   slow     same as repro INDI ground truth with task_manager joint_speed 0.4 (2x slower arm), n=3 (lever b)
#   dropout  offboard stream stopped 2 s in the hover (failsafe Hold, decision 3), PID n=3, INDI n=2 (+1 done)
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && tools/run_b3_campaign.sh [--only repro|slow|dropout]
cd "$(dirname "$0")/.." || exit 1
ONLY=${2:-all}; [ "$1" = "--only" ] || ONLY=all
P="mode:=pipeline rate_mode:=1 task:=original"
RUNS=()
if [ "$ONLY" = all ] || [ "$ONLY" = repro ]; then
    for i in 1 2 3; do
        RUNS+=("b3_pick_est_indi|$P pose_source:=estimate|pick --indi")
        RUNS+=("b3_pick_gt_indi|$P pose_source:=groundtruth|pick --indi")
    done
fi
if [ "$ONLY" = all ] || [ "$ONLY" = slow ]; then
    for i in 1 2 3; do RUNS+=("b3slow_pick_gt_indi|$P pose_source:=groundtruth joint_speed:=0.4|pick --indi"); done
fi
if [ "$ONLY" = all ] || [ "$ONLY" = dropout ]; then
    for i in 1 2 3; do RUNS+=("b3_dropout_pid|mode:=script rate_mode:=0|dropout --pid"); done
    for i in 1 2; do RUNS+=("b3_dropout_indi|mode:=script rate_mode:=1|dropout --indi"); done
fi
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | grep -E "ERROR|pick failed|refused|mission exit|ball \(truth\)|deviation"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

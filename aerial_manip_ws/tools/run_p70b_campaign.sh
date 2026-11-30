#!/bin/bash
# P7-0b (2026-10-27), after the joint limiter / blended compensation / drone clearance (arm_servo, drone_task_manager):
#   osc     the ~12 Hz oscillation: dead band 1 / 0 deg x compensation on (comp:=groundtruth, SIM ONLY) / off,
#           INDI, nav:=gps, n=2 each (analysis: indi_sim analyze_p70b_osc.py)
#   verify  pick, INDI, comp:=groundtruth, dead band 1 deg (the default), n=3 (indi_sim analyze_p70_sat.py --window,
#           analyze_phase6c.py)
# One SITL at a time, logs are never deleted.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && [PREFIX=p70c] tools/run_p70b_campaign.sh [osc|verify|all]
# PREFIX: tag prefix (default p70b; p70c: after the hysteresis / limiter fix / gripper homing)
# PROBE=1: tools/timing_probe.py next to each run (indi_sim/logs/<tag>_<date>.timing.npz, P7-0c decision 3)
cd "$(dirname "$0")/.." || exit 1
WHAT=${1:-all}
PREFIX=${PREFIX:-p70b}
RUNS=()
if [ "$WHAT" = osc ] || [ "$WHAT" = all ]; then
    for i in 1 2; do
        for db in 1 0; do
            for comp in groundtruth none; do
                c=$([ $comp = groundtruth ] && echo gt || echo none)
                RUNS+=("${PREFIX}_osc_db${db}_comp$c|mode:=pipeline rate_mode:=1 nav:=gps comp:=$comp arm_actuator:=servo \
servo_deadband_deg:=$db.0|pick --indi --ball 0 -0.19")
            done
        done
    done
fi
if [ "$WHAT" = verify ] || [ "$WHAT" = all ]; then
    for i in 1 2 3; do
        RUNS+=("${PREFIX}_pick_gt_indi_db1|mode:=pipeline rate_mode:=1 nav:=gps comp:=groundtruth arm_actuator:=servo|\
pick --indi --ball 0 -0.19")
    done
fi
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    if [ "${PROBE:-0}" = 1 ]; then
        python3 tools/timing_probe.py "$HOME/INDI_drone/indi_sim/logs/${TAG}_$(date +%Y%m%d_%H%M%S).timing.npz" &
        PROBE_PID=$!
    fi
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | \
        grep -E "ERROR|pick failed|refused|mission exit|ball \(truth\)|verdict"
    if [ -n "$PROBE_PID" ]; then
        kill -INT "$PROBE_PID"
        wait "$PROBE_PID"
        PROBE_PID=
    fi
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

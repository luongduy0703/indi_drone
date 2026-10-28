#!/bin/bash
# Phase 7 P7-1 (approved plan, 2026-10-28): navigation from external vision, aerial_manip_sim fake_mocap (the Gazebo
# pose + white noise + slow bias + 20 ms delay, SIM ONLY), airframe 4024. INDI, MG996R servo model (dead band 1 deg).
#   sweep   takeoff from the stand, 20 s hover, land on it, white noise 0.5 / 1 / 2 / 4 cm, n=3 each
#   pick    pick, comp:=groundtruth (SIM ONLY), noise 1 cm, n=3
# Analysis: indi_sim analyze_p71_ev.py (estimate error, worst height error, innovations), analyze_p70_land.py,
# analyze_phase6c.py, analyze_p70_sat.py --window. One SITL at a time, logs are never deleted.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && tools/run_p71_campaign.sh [sweep|pick|all]
cd "$(dirname "$0")/.." || exit 1
WHAT=${1:-all}
N=${N:-3}
RUNS=()
if [ "$WHAT" = sweep ] || [ "$WHAT" = all ]; then
    for i in $(seq 1 "$N"); do
        for cm in 0.5 1 2 4; do
            m=$(python3 -c "print($cm / 100)")
            RUNS+=("p71_hover_ev${cm/./p}cm|mode:=idle rate_mode:=1 nav:=ev mocap_noise:=$m arm_actuator:=servo \
bag:=true|cycle --indi --hover 20")
        done
    done
fi
if [ "$WHAT" = pick ] || [ "$WHAT" = all ]; then
    for i in $(seq 1 "$N"); do
        RUNS+=("p71_pick_ev1cm_gt_indi_db1|mode:=pipeline rate_mode:=1 nav:=ev mocap_noise:=0.01 comp:=groundtruth \
arm_actuator:=servo|pick --indi --ball 0 -0.19")
    done
fi
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | \
        grep -E "ERROR|pick failed|refused|mission exit|ball \(truth\)|verdict"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

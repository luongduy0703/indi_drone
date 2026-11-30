#!/bin/bash
# Phase 7 P7-0, decision 2b: takeoff from the stand, 10 s hover, land on it, without pick, n=5, with the fixed model
# (right finger collides again, aad7292): INDI, nav:=gps, MG996R servo model (dead band 1 deg, the default), arm at
# home. Checks: landing verdict, truth on the stand, arm contacts (indi_sim analyze_contacts.py on the bags).
# One SITL at a time, logs are never deleted.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && tools/run_land_cycles.sh
cd "$(dirname "$0")/.." || exit 1
N=${N:-5}
T0=$(date +%s)
for k in $(seq 1 "$N"); do
    echo "=== $k/$N p70_land ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh p70_land "mode:=idle rate_mode:=1 nav:=gps arm_actuator:=servo bag:=true" \
        "cycle --indi --hover 10" 2>&1 | grep -E "ERROR|refused|mission exit|verdict"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

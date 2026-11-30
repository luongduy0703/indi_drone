#!/bin/bash
# Phase 4: all hover scenarios one after the other (fresh SITL for each), repeated N times, then the analysis.
#   ./run_phase4.sh [--gui] [--repeats N]
# Logs: logs/p4_r<i>_<scenario>_<date>.ulg, summary (mean +- std over the repeats): results/phase4_summary.md
cd "$(dirname "$0")"
GUI=""
REPEATS=1
while [ $# -gt 0 ]; do
    case "$1" in
        --gui) GUI="--gui" ;;
        --repeats) REPEATS="$2"; shift ;;
    esac
    shift
done

fly() {  # tag, scenario arguments
    local tag="$1"; shift
    timeout 400 python3 scenarios.py "$@" --tag "$tag" $GUI || echo "FAILED: $tag"
}

for i in $(seq 1 "$REPEATS"); do
    fly "p4_r${i}_pid_hover"        hover   --mode 0
    fly "p4_r${i}_indi_hover"       hover   --mode 1
    fly "p4_r${i}_switch_0101"      switch  --modes 0 1 0 1 --interval 10
    fly "p4_r${i}_pid_doublet"      doublet --mode 0 --altitude 1.5
    fly "p4_r${i}_indi_doublet"     doublet --mode 1 --altitude 1.5
    fly "p4_r${i}_pid_yaw_doublet"  doublet --mode 0 --altitude 1.5 --axis yaw --amplitude 30
    fly "p4_r${i}_indi_yaw_doublet" doublet --mode 1 --altitude 1.5 --axis yaw --amplitude 30
done

python3 analyze_flight.py logs/p4_r*_*.ulg > /dev/null
for f in logs/p4_r*_doublet_*.ulg; do
    python3 measure_delay.py "$f" > /dev/null
done
python3 summarize_phase4.py logs/p4_r*_*.ulg

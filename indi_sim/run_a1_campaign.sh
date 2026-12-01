#!/bin/bash
# Phase 6 A1 campaign: 5 nominal cycles per controller, then INDI landings with setpoint offsets of 5 and 10 cm
# (+x, -x, +y, -y, diagonal; stand frame, x along the skids). Fresh SITL per run (f450_arm_sitl.py cycle).
#   source env/harmonic.sh; ./run_a1_campaign.sh [nominal|offset|all]
cd "$(dirname "$0")" || exit 1
WHAT=${1:-all}
P=${PREFIX:-a1}  # tag prefix (a1b: rerun with the A1 decisions of 2026-10-26)
run() {  # tag mode [x y]
    echo "=== $1"
    python3 f450_arm_sitl.py cycle --mode "$2" --tag "$1" --land-offset "${3:-0}" "${4:-0}" 2>&1 \
        | grep -E "sequence|contacts|  f450|ABORT|ERROR|ULog"
}
if [ "$WHAT" != offset ]; then
    for r in 1 2 3 4 5; do
        run "${P}_nom_r${r}_pid" 0
        run "${P}_nom_r${r}_indi" 1
    done
fi
if [ "$WHAT" != nominal ]; then
    for d in 5 10; do
        o=$(printf "0.%02d" "$d"); g=$(python3 -c "print(f'{$d/100/2**0.5:.4f}')")
        run "${P}_off${d}_px_indi" 1 "$o" 0
        run "${P}_off${d}_mx_indi" 1 "-$o" 0
        run "${P}_off${d}_py_indi" 1 0 "$o"
        run "${P}_off${d}_my_indi" 1 0 "-$o"
        run "${P}_off${d}_diag_indi" 1 "$g" "$g"
    done
fi

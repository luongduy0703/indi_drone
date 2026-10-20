#!/bin/bash
# Phase 5: disturbance rejection PID vs INDI (fresh SITL each flight), repeated N times, then the analysis.
#   ./run_phase5.sh [--repeats N] [--start I] [--gui] [--only a|b|c|d|e|f]   (--start: first repeat index, resume)
# a pulse, b manip_low + manip_high, c payload, d wind (PID and INDI)
# e INDI with MC_INDI_JXX / JYY x0.7 and x1.3 (pulse, manip_low, manip_high)
# f INDI with MC_INDI_DTN_MAX 1.0 (pulse, manip_high, hover), diagnostic of the increment limit
# Logs: logs/p5_<program>[_<variant>]_r<i>_<pid|indi>_<date>.ulg, summary: results/phase5_summary.md
cd "$(dirname "$0")"
REPEATS=3
START=1
GUI=""
ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --repeats) REPEATS="$2"; shift ;;
        --start) START="$2"; shift ;;
        --gui) GUI="--gui" ;;
        --only) ONLY="$2"; shift ;;
    esac
    shift
done
J=0.02389  # MC_INDI_JXX / JYY default

fly() {  # tag, program, phase5 arguments
    local tag="$1"; shift
    timeout 600 python3 phase5.py "$@" --tag "$tag" $GUI || echo "FAILED: $tag"
}
both() {  # program, repeat
    fly "p5_$1_r$2_pid" "$1" --mode 0
    fly "p5_$1_r$2_indi" "$1" --mode 1
}
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

for i in $(seq "$START" "$REPEATS"); do
    want a && both pulse "$i"
    want b && both manip_low "$i" && both manip_high "$i"
    want c && both payload "$i"
    want d && both wind "$i"
    if want e; then
        for s in 0.7 1.3; do
            jj=$(python3 -c "print(round($J * $s, 6))")
            for prog in pulse manip_low manip_high; do
                fly "p5_${prog}_J${s}_r${i}_indi" "$prog" --mode 1 --param MC_INDI_JXX="$jj" --param MC_INDI_JYY="$jj"
            done
        done
    fi
    if want f; then
        for prog in pulse manip_high; do
            fly "p5_${prog}_dtn1_r${i}_indi" "$prog" --mode 1 --param MC_INDI_DTN_MAX=1.0
        done
        timeout 400 python3 scenarios.py hover --mode 1 --param MC_INDI_DTN_MAX=1.0 --tag "p5_hover_dtn1_r${i}_indi" \
            || echo "FAILED: hover dtn1"
    fi
done

python3 analyze_disturbance.py logs/p5_*_r*_*.ulg > /dev/null
python3 plot_compare.py logs/p5_*_r*_*.ulg

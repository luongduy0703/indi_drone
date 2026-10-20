#!/bin/bash
# Phase 5: disturbance rejection PID vs INDI (fresh SITL each flight), repeated N times, then the analysis.
#   ./run_phase5.sh [--repeats N] [--start I] [--gui] [--only a|b|c|d|e|f|g] [--prefix P]
#   (--start: first repeat index, resume; --prefix: campaign, p5 first campaign, p5b MC_INDI_DTN_MAX 1.0 + fixed yaw)
# a pulse, b manip_low + manip_high, c payload, d wind (PID and INDI)
# e INDI with MC_INDI_JXX / JYY x0.7 and x1.3 (pulse, manip_low, manip_high)
# f hover vibration: PID, INDI, INDI J x0.7 / x1.3
# g INDI takeoff hold release thresholds MC_INDI_TO_VZ / TO_DZ (x500 and payload)
# Logs: logs/<prefix>_<program>[_<variant>]_r<i>_<pid|indi>_<date>.ulg, summary: results/<prefix>_summary.md
cd "$(dirname "$0")"
REPEATS=3
START=1
GUI=""
ONLY=""
P=p5
while [ $# -gt 0 ]; do
    case "$1" in
        --repeats) REPEATS="$2"; shift ;;
        --start) START="$2"; shift ;;
        --gui) GUI="--gui" ;;
        --only) ONLY="$2"; shift ;;
        --prefix) P="$2"; shift ;;
    esac
    shift
done
J=0.02389  # MC_INDI_JXX / JYY default

fly() {  # tag, program, phase5 arguments
    local tag="$1"; shift
    timeout 600 python3 phase5.py "$@" --tag "$tag" $GUI || echo "FAILED: $tag"
}
both() {  # program, repeat
    fly "${P}_$1_r$2_pid" "$1" --mode 0
    fly "${P}_$1_r$2_indi" "$1" --mode 1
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
                fly "${P}_${prog}_J${s}_r${i}_indi" "$prog" --mode 1 --param MC_INDI_JXX="$jj" --param MC_INDI_JYY="$jj"
            done
        done
    fi
    if want f; then
        hover() {  # tag, scenarios arguments
            local tag="$1"; shift
            timeout 400 python3 scenarios.py hover "$@" --tag "$tag" || echo "FAILED: $tag"
        }
        hover "${P}_hover_r${i}_pid" --mode 0
        hover "${P}_hover_r${i}_indi" --mode 1
        for s in 0.7 1.3; do
            jj=$(python3 -c "print(round($J * $s, 6))")
            hover "${P}_hover_J${s}_r${i}_indi" --mode 1 --param MC_INDI_JXX="$jj" --param MC_INDI_JYY="$jj"
        done
    fi
    if want g; then
        # release levels (TO_VZ m/s, TO_DZ m); the defaults 0.3 / 0.15 are the a-d flights
        for lv in "0.15 0.08" "0.1 0.08"; do
            set -- $lv
            for prog in takeoff takeoff_payload; do
                fly "${P}_${prog}_vz$1_dz$2_r${i}_indi" "$prog" --mode 1 --param MC_INDI_TO_VZ="$1" --param MC_INDI_TO_DZ="$2"
            done
        done
    fi
done

python3 analyze_disturbance.py logs/${P}_*_r*_*.ulg --prefix "$P" --out "${P/p5/phase5}_summary" > /dev/null
python3 plot_compare.py logs/${P}_*_r*_*.ulg --prefix "$P"

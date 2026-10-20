#!/bin/bash
# Parameter A/B: INDI hover + roll doublet + yaw doublet, repeated, fresh SITL each flight.
#   ./run_ab.sh <label> [--repeats N] [--param NAME=VALUE ...]
# Logs: logs/ab_<label>_r<i>_{indi_hover,indi_doublet,indi_yaw_doublet}_<date>.ulg
cd "$(dirname "$0")"
LABEL="$1"; shift
REPEATS=3
PARAMS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --repeats) REPEATS="$2"; shift ;;
        --param) PARAMS+=(--param "$2"); shift ;;
    esac
    shift
done

fly() {
    local tag="$1"; shift
    timeout 400 python3 scenarios.py "$@" "${PARAMS[@]}" --tag "$tag" || echo "FAILED: $tag"
}

for i in $(seq 1 "$REPEATS"); do
    fly "ab_${LABEL}_r${i}_indi_hover"       hover   --mode 1
    fly "ab_${LABEL}_r${i}_indi_doublet"     doublet --mode 1 --altitude 1.5
    fly "ab_${LABEL}_r${i}_indi_yaw_doublet" doublet --mode 1 --altitude 1.5 --axis yaw --amplitude 30
done

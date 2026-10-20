#!/bin/bash
# Rate loop step response A/B: roll rate doublets, PID reference + INDI K 20 / 25, repeated, fresh SITL each.
#   ./run_rate_ab.sh [--repeats N]      -> logs/rab_r<i>_{pid,indi_k20,indi_k25}_rate_doublet_<date>.ulg
cd "$(dirname "$0")"
REPEATS=3
[ "$1" = "--repeats" ] && REPEATS="$2"
fly() {
    local tag="$1"; shift
    timeout 400 python3 scenarios.py rate_doublet --altitude 1.5 "$@" --tag "$tag" || echo "FAILED: $tag"
}
for i in $(seq 1 "$REPEATS"); do
    fly "rab_r${i}_pid_rate_doublet" --mode 0
    fly "rab_r${i}_indi_k20_rate_doublet" --mode 1 --param MC_INDI_KR=20 --param MC_INDI_KP=20
    fly "rab_r${i}_indi_k25_rate_doublet" --mode 1 --param MC_INDI_KR=25 --param MC_INDI_KP=25
done

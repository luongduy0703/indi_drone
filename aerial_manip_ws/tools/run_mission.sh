#!/bin/bash
# One test flight: start the stack (sim.launch.py, headless), run one mission, stop everything.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh
#   tools/run_mission.sh <tag> "<launch args>" "<mission args>"
#   tools/run_mission.sh b_cycle "mode:=script rate_mode:=1" "cycle --hover 10"
# Output: indi_sim/logs/<tag>_<date>.{launch.log,mission.json}, rosbag in indi_sim/logs/bags/<tag>_<date>,
# ULog copied next to them (latest PX4 log after the start).
TAG=$1; LARGS=$2; MARGS=$3
LOGS=$HOME/INDI_drone/indi_sim/logs
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$LOGS/${TAG}_$STAMP
T0=$(date +%s)
setsid ros2 launch aerial_manip_sim sim.launch.py gui:=false tag:="$TAG" $LARGS > "$OUT.launch.log" 2>&1 &
PGID=$!
stop() {
    kill -INT -- -$PGID 2>/dev/null
    for _ in $(seq 1 20); do pgrep -f "[b]in/px4|[g]z sim" > /dev/null || break; sleep 1; done
    kill -KILL -- -$PGID 2>/dev/null
    pkill -9 -x px4; pkill -9 -f "[g]z sim"; pkill -9 -f "[M]icroXRCEAgent"
}
trap stop EXIT
timeout 900 ros2 run aerial_manip_sim mission $MARGS --out "$OUT.mission.json" 2>&1 | grep -v "^ "
CODE=${PIPESTATUS[0]}
# run metadata (2026-10-29): launch / mission arguments and the fake_mocap seed in the summary
[ -f "$OUT.mission.json" ] && python3 - "$OUT.mission.json" "$LARGS" "$MARGS" <<'PY'
import json, re, sys
path, largs, margs = sys.argv[1:4]
d = json.load(open(path))
m = re.search(r"mocap_seed:=(\d+)", largs)
d["meta"] = {"launch_args": largs, "mission_args": margs, "seed": int(m.group(1)) if m else None}
json.dump(d, open(path, "w"), indent=1)
PY
sleep 3  # logger closes the ULog after disarm
ULOG=$(find "$HOME/INDI_drone/PX4-Autopilot/build/px4_sitl_default/rootfs/log" -name "*.ulg" -newermt "@$T0" | sort | tail -1)
[ -n "$ULOG" ] && cp "$ULOG" "$OUT.ulg" && echo "ULog: $OUT.ulg"
echo "mission exit $CODE, summary $OUT.mission.json"
exit $CODE

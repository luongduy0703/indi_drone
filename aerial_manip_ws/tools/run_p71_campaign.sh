#!/bin/bash
# Phase 7 P7-1 (approved plan, 2026-10-28): navigation from external vision, aerial_manip_sim fake_mocap (the Gazebo
# pose + white noise + slow bias + 20 ms delay, SIM ONLY), airframe 4024. INDI, MG996R servo model (dead band 1 deg).
#   sweep   takeoff from the stand, 20 s hover, land on it, white noise 0.5 / 1 / 2 / 4 cm, n=3 each
#   pick    pick, comp:=groundtruth (SIM ONLY), noise 1 cm, n=3
# Analysis: indi_sim analyze_p71_ev.py (estimate error, worst height error, innovations), analyze_p70_land.py,
# analyze_phase6c.py, analyze_p70_sat.py --window. One SITL at a time, logs are never deleted.
#   source ~/INDI_drone/indi_sim/env/harmonic.sh && [PREFIX=p71b] tools/run_p71_campaign.sh \
#       [sweep|pick|all|pick1|comp|drop|lat|latpick|bias0|drop2|mism|combo|smoke2]
cd "$(dirname "$0")/.." || exit 1
WHAT=${1:-all}
N=${N:-3}
PREFIX=${PREFIX:-p71}  # tag prefix (p71b: J2 / J3 sharing the pitch budget, P7-1 decision 1)
RUNS=()
if [ "$WHAT" = sweep ] || [ "$WHAT" = all ]; then
    for i in $(seq 1 "$N"); do
        for cm in 0.5 1 2 4; do
            m=$(python3 -c "print($cm / 100)")
            RUNS+=("${PREFIX}_hover_ev${cm/./p}cm|mode:=idle rate_mode:=1 nav:=ev mocap_noise:=$m arm_actuator:=servo \
bag:=true|cycle --indi --hover 20")
        done
    done
fi
if [ "$WHAT" = pick ] || [ "$WHAT" = all ]; then
    for i in $(seq 1 "$N"); do
        RUNS+=("${PREFIX}_pick_ev1cm_gt_indi_db1|mode:=pipeline rate_mode:=1 nav:=ev mocap_noise:=0.01 comp:=groundtruth \
arm_actuator:=servo|pick --indi --ball 0 -0.19")
    done
fi
# P7-1 decisions (2026-10-28), fake_mocap timed by the gz clock (exact delay / rate):
#   pick1   decision 1: J2 / J3 sharing the pitch budget, pick EV 1 cm comp:=groundtruth, n=3
#   comp    decision 2a: pick with comp:=estimate (PX4 vehicle_odometry) at EV 1 / 2 cm and comp:=groundtruth at 2 cm
#   drop    decision 2b: EV dropout 1 / 3 / 10 s, hovering at the table (arm home, hover_table) and arm working (pick),
#           EV 1 cm, n=2
#   lat     decision 2c: hover cycles EV 1 cm, delay 20 / 50 / 100 ms at 50 Hz, rate 15 / 30 Hz at 20 ms, n=3
#   latpick decision 2c: pick at the worst configuration of lat that still lands (15 Hz, 20 ms), comp:=groundtruth, n=3
#   bias0   decision 2a diagnostic: comp:=estimate at EV 1 cm without the slow bias (white noise only), n=3
PICK="mode:=pipeline rate_mode:=1 nav:=ev arm_actuator:=servo${LARGS_EXTRA:+ $LARGS_EXTRA}"
if [ "$WHAT" = pick1 ]; then
    for i in $(seq 1 "$N"); do
        RUNS+=("${PREFIX}_pick_ev1cm_gt_indi_db1|$PICK mocap_noise:=0.01 comp:=groundtruth|pick --indi --ball 0 -0.19")
    done
fi
if [ "$WHAT" = comp ]; then
    for i in $(seq 1 "$N"); do
        RUNS+=("${PREFIX}_pick_ev1cm_est_indi_db1|$PICK mocap_noise:=0.01 comp:=estimate|pick --indi --ball 0 -0.19")
        RUNS+=("${PREFIX}_pick_ev2cm_est_indi_db1|$PICK mocap_noise:=0.02 comp:=estimate|pick --indi --ball 0 -0.19")
        RUNS+=("${PREFIX}_pick_ev2cm_gt_indi_db1|$PICK mocap_noise:=0.02 comp:=groundtruth|pick --indi --ball 0 -0.19")
    done
fi
if [ "$WHAT" = drop ]; then
    for i in $(seq 1 "${N_DROP:-2}"); do
        for s in 1 3 10; do
            RUNS+=("${PREFIX}_drop${s}s_hover|$PICK mocap_noise:=0.01 comp:=groundtruth|hover_table --indi --hover 30 \
--ev-drop $s --ev-drop-at hover")
            RUNS+=("${PREFIX}_drop${s}s_work|$PICK mocap_noise:=0.01 comp:=groundtruth|pick --indi --ball 0 -0.19 \
--ev-drop $s --ev-drop-at work")
        done
    done
fi
if [ "$WHAT" = lat ]; then
    for i in $(seq 1 "$N"); do
        for c in "20 50" "50 50" "100 50" "20 30" "20 15"; do
            read -r ms hz <<< "$c"
            RUNS+=("${PREFIX}_hover_ev1cm_d${ms}ms_r${hz}hz|mode:=idle rate_mode:=1 nav:=ev mocap_noise:=0.01 \
mocap_delay:=$(python3 -c "print($ms / 1000)") mocap_rate:=$hz arm_actuator:=servo bag:=true|cycle --indi --hover 20")
        done
    done
fi
if [ "$WHAT" = latpick ]; then
    for i in $(seq 1 "$N"); do
        RUNS+=("${PREFIX}_pick_ev1cm_d20ms_r15hz_gt_indi_db1|$PICK mocap_noise:=0.01 mocap_delay:=0.02 mocap_rate:=15 \
comp:=groundtruth|pick --indi --ball 0 -0.19")
    done
fi
if [ "$WHAT" = bias0 ]; then
    for i in $(seq 1 "$N"); do
        RUNS+=("${PREFIX}_pick_ev1cm_nobias_est_indi_db1|$PICK mocap_noise:=0.01 mocap_bias:=0.0 comp:=estimate|pick \
--indi --ball 0 -0.19")
    done
fi
# P7-1 decisions 2 (2026-10-28, after the review), the fake_mocap seed changes from run to run (SEED0 + run index):
#   drop2   EV loss 1 / 3 / 10 s, hover / work, with the bridge's EV loss handler and airframe 4024 EKF2_NOAID_TOUT 2 s,
#           COM_POS_FS_EPH 0.3 m, n=2 (N_DROP); DROP_AT="hover" / "work" for one phase only, DROP_S="1" for some lengths; LARGS_EXTRA="gear_ext:=0.155" adds launch arguments to every run
#   mism    hover cycles, EV delay 50 ms with EKF2_EV_DELAY 20 / 50 / 80 ms (-30 / match / +30), n=3
#   combo   EV 100 ms + 15 Hz: hover cycles n=3, then pick (comp:=groundtruth) n=3
SEEDED=0
if [ "$WHAT" = drop2 ]; then
    SEEDED=1
    for i in $(seq 1 "${N_DROP:-2}"); do
        for s in ${DROP_S:-1 3 10}; do
            [[ "${DROP_AT:-hover work}" == *hover* ]] && RUNS+=("${PREFIX}_drop${s}s_hover|$PICK mocap_noise:=0.01 \
comp:=groundtruth|hover_table --indi --hover 30 --ev-drop $s --ev-drop-at hover")
            [[ "${DROP_AT:-hover work}" == *work* ]] && RUNS+=("${PREFIX}_drop${s}s_work|$PICK mocap_noise:=0.01 \
comp:=groundtruth|pick --indi --ball 0 -0.19 --ev-drop $s --ev-drop-at work")
        done
    done
fi
if [ "$WHAT" = mism ]; then
    SEEDED=1
    for i in $(seq 1 "$N"); do
        for ekf in 20 50 80; do
            RUNS+=("${PREFIX}_hover_ev1cm_d50ms_ekf${ekf}ms|mode:=idle rate_mode:=1 nav:=ev mocap_noise:=0.01 \
mocap_delay:=0.05 ekf_ev_delay:=$(python3 -c "print($ekf / 1000)") arm_actuator:=servo bag:=true|cycle --indi --hover 20")
        done
    done
fi
if [ "$WHAT" = combo ]; then
    SEEDED=1
    for i in $(seq 1 "$N"); do
        RUNS+=("${PREFIX}_hover_ev1cm_d100ms_r15hz|mode:=idle rate_mode:=1 nav:=ev mocap_noise:=0.01 mocap_delay:=0.1 \
mocap_rate:=15 arm_actuator:=servo bag:=true|cycle --indi --hover 20")
    done
    for i in $(seq 1 "$N"); do
        RUNS+=("${PREFIX}_pick_ev1cm_d100ms_r15hz_gt_indi_db1|$PICK mocap_noise:=0.01 mocap_delay:=0.1 mocap_rate:=15 \
comp:=groundtruth|pick --indi --ball 0 -0.19")
    done
fi
# P7-1 decision 2026-10-29 item 2: EV loss 1 s while hovering with the arm already home (a 1 s pre-drop homes it)
if [ "$WHAT" = predrop ]; then
    SEEDED=1
    for i in $(seq 1 "${N_DROP:-1}"); do
        RUNS+=("${PREFIX}_drop1s_hover_armhome|$PICK mocap_noise:=0.01 comp:=groundtruth|hover_table --indi --hover 30 \
--ev-predrop 1 --ev-drop 1 --ev-drop-at hover")
    done
fi
# P7-1 decision 2026-10-29 item 1 (SIM ONLY test): longer gear (gear_ext 0.155), at the work position the height
# setpoint goes down 2 cm/s until the gear touches the table, held 3 s; arm home / extended, INDI / PID, n=2
# (N_TOUCH); the ground monitor only logs (monitor_log_only). TOUCH="indi:home" for a subset (smoke test);
# TOUCH_PRESS=0.03: the setpoint goes on 3 cm below the contact before the hold (tag _touch_press_)
TOUCHL="mode:=script world:=pick nav:=ev mocap_noise:=0.01 arm_actuator:=servo gear_ext:=0.155 monitor_log_only:=true"
if [ "$WHAT" = touch ]; then
    SEEDED=1
    for i in $(seq 1 "${N_TOUCH:-2}"); do
        for c in ${TOUCH:-indi:home pid:home indi:extended pid:extended}; do
            IFS=: read -r ctl arm <<< "$c"
            rm_=$([ "$ctl" = indi ] && echo 1 || echo 0)
            RUNS+=("${PREFIX}_touch${TOUCH_PRESS:+_press}_${arm}_${ctl}|$TOUCHL rate_mode:=$rm_|gear_touch --$ctl \
--arm $arm${TOUCH_PRESS:+ --touch-press $TOUCH_PRESS}")
        done
    done
fi
# P7-1 decision 2026-10-29 item 3, fair PID baseline:
#   autotune  PX4 mc_autotune_attitude_control on f450_arm (airframe 4024, PID, arm home, hover over the stand),
#             gains applied at the disarm (MC_AT_APPLY 1) and read back -> airframe 4025_gz_f450_arm_ev_pidtuned
#   pidcmp    PID default (4024) / PID autotuned (4025) / INDI (4024): hover, reach_slow, manipulator torque (step
#             0.74 N m + sine 0.5 Hz, roll and pitch), pick window (comp:=groundtruth, EV 1 cm), n=5 (N), seed per
#             run; PIDCMP="hover reach disturb pick" / CTRLS="pid_def pid_at indi" for a subset; pid_p<P>: 4025 with
#             MC_ROLL_P = MC_PITCH_P = P (decision 2026-10-29 item 3 sweep, P 8 / 10)
if [ "$WHAT" = autotune ]; then
    SEEDED=1
    # AT_AMP: MC_AT_SYSID_AMP (default 0.7 rad/s; the first try failed on yaw: not converged in 20 s)
    RUNS+=("${PREFIX}_autotune|mode:=idle rate_mode:=0 nav:=ev mocap_noise:=0.01 arm_actuator:=servo \
px4_params:=MC_AT_EN=1${AT_AMP:+,MC_AT_SYSID_AMP=$AT_AMP}|autotune --pid")
fi
if [ "$WHAT" = pidcmp ]; then
    SEEDED=1
    IDLE="rate_mode:=RM nav:=ev mocap_noise:=0.01 arm_actuator:=servo"
    for i in $(seq 1 "$N"); do
        for sc in ${PIDCMP:-hover reach disturb pick}; do
            for ctl in ${CTRLS:-pid_def pid_at indi}; do
                case $ctl in
                    pid_def) rm_=0; af=""; fl=--pid ;;
                    pid_at) rm_=0; af=" airframe:=4025"; fl=--pid ;;
                    pid_p*) rm_=0; P=${ctl#pid_p}; af=" airframe:=4025 px4_params:=MC_ROLL_P=$P,MC_PITCH_P=$P"; fl=--pid ;;
                    indi) rm_=1; af=""; fl=--indi ;;
                esac
                case $sc in
                    hover) l="mode:=idle ${IDLE/RM/$rm_}"; m="cycle $fl --hover 20" ;;
                    reach) l="mode:=script ${IDLE/RM/$rm_}"; m="script $fl --scenario reach_slow" ;;
                    disturb) l="mode:=idle ${IDLE/RM/$rm_}"; m="disturb $fl" ;;
                    pick) l="${PICK/rate_mode:=1/rate_mode:=$rm_} mocap_noise:=0.01 comp:=groundtruth"
                          m="pick $fl --ball 0 -0.19" ;;
                esac
                RUNS+=("${PREFIX}_${sc}_${ctl}|$l$af|$m")
            done
        done
    done
fi
# P7-3 perception study (SIM ONLY): pick window with the sensor model variant (8 camera mounts / orientations,
# LD06-like lidar, gripper marker, floor ArUco grid), probe output <tag>_<stamp>.p73.npz; N_P73 runs (default 1),
# P73_CTRL indi / pid (default indi)
if [ "$WHAT" = p73 ]; then
    SEEDED=1
    for i in $(seq 1 "${N_P73:-1}"); do
        c=${P73_CTRL:-indi}; rm_=$([ "$c" = indi ] && echo 1 || echo 0)
        RUNS+=("${PREFIX}_p73_pick_${c}|${PICK/rate_mode:=1/rate_mode:=$rm_} mocap_noise:=0.01 comp:=groundtruth \
perception:=p73|pick --$c --ball 0 -0.19")
    done
fi
# P7-3 round 3 visual servoing (SIM ONLY sensors): onboard camera + LD06 anchored to the table markers, comp:=vision
# (no ground truth in the loop), EV 1 cm; N_SERVO runs (default 5), SERVO_CTRL indi / pid (default indi)
if [ "$WHAT" = servo ]; then
    SEEDED=1
    for i in $(seq 1 "${N_SERVO:-5}"); do
        c=${SERVO_CTRL:-indi}; rm_=$([ "$c" = indi ] && echo 1 || echo 0)
        RUNS+=("${PREFIX}_servo_pick_${c}|${PICK/rate_mode:=1/rate_mode:=$rm_} mocap_noise:=0.01 comp:=vision \
perception:=servo|pick --$c --ball 0 -0.19")
    done
fi
if [ "$WHAT" = smoke2 ]; then
    SEEDED=1
    RUNS+=("${PREFIX}_smoke_drop3s_hover|$PICK mocap_noise:=0.01 comp:=groundtruth|hover_table --indi --hover 30 \
--ev-drop 3 --ev-drop-at hover")
fi
T0=$(date +%s)
for k in "${!RUNS[@]}"; do
    IFS="|" read -r TAG LARGS MARGS <<< "${RUNS[$k]}"
    [ "$SEEDED" = 1 ] && LARGS="$LARGS mocap_seed:=$(( ${SEED0:-100} + k ))"
    echo "=== $((k + 1))/${#RUNS[@]} $TAG ($(( ($(date +%s) - T0) / 60 )) min)"
    tools/run_mission.sh "$TAG" "$LARGS" "$MARGS" 2>&1 | \
        grep -E "ERROR|pick failed|refused|mission exit|ball \(truth\)|verdict|EV loss"
    sleep 5
done
echo "=== done in $(( ($(date +%s) - T0) / 60 )) min"

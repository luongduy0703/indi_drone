#!/bin/bash
# J(q) / adaptive INDI SITL matrix (2026-12-02 review items 5, 7): calibration sweep (f450_arm_sitl.py calib, airframe
# 4023, arm out over 6 reach levels) per configuration, at 11.4 V and 10.8 V (SIM_GZ_EC_MAX 747).
#   source env/harmonic.sh && ./run_jq_matrix.sh [ONLY=tag1,tag2]
# Analysis: analyze_jq.py logs/jq_*.ulg
cd "$(dirname "$0")" || exit 1
PIDAT="--param MC_ROLLRATE_P=0.2042 --param MC_ROLLRATE_I=0.2759 --param MC_ROLLRATE_D=0.0068 --param MC_ROLL_P=4.6762 \
--param MC_PITCHRATE_P=0.2035 --param MC_PITCHRATE_I=0.2749 --param MC_PITCHRATE_D=0.0068 --param MC_PITCH_P=4.6919 \
--param MC_YAWRATE_P=0.2119 --param MC_YAWRATE_I=0.2053 --param MC_YAWRATE_D=0.0118 --param MC_YAW_P=4.5066"
V108="--param SIM_GZ_EC_MAX1=747 --param SIM_GZ_EC_MAX2=747 --param SIM_GZ_EC_MAX3=747 --param SIM_GZ_EC_MAX4=747"
JQ="--jq --param MC_INDI_JQ_EN=1"
AD="--param MC_INDI_AD_EN=1"
J2="--param MC_INDI_JXX=0.059 --param MC_INDI_JYY=0.0778 --param MC_INDI_JZZ=0.061"
RUNS=(
  "jq_pidat_v114|--mode 0 $PIDAT"
  "jq_indi_v114|--mode 1 --jq"
  "jq_indijq_v114|--mode 1 $JQ"
  "jq_indijqad_v114|--mode 1 $JQ $AD"
  "jq_indijq_drop_v114|--mode 1 $JQ --jq-dropout L4 L6"
  "jq_indijqad_drop_v114|--mode 1 $JQ $AD --jq-dropout L4 L6"
  "jq_indijq_dly16_v114|--mode 1 $JQ --param MC_INDI_ACT_DLY=0.016"
  "jq_indijqad_dly16_v114|--mode 1 $JQ $AD --param MC_INDI_ACT_DLY=0.016"
  "jq_indij2_osc_v114|--mode 1 --jq $J2 --stop-rms 5"
  "jq_indij2_osc3_v114|--mode 1 --jq $J2 --stop-rms 5"
  "jq_indij2_osc2_v108|--mode 1 --jq $J2 --stop-rms 5 $V108"
  "jq_pidat_v108|--mode 0 $PIDAT $V108"
  "jq_indijq_v108|--mode 1 $JQ $V108"
  "jq_indijqad_v108|--mode 1 $JQ $AD $V108"
  "jq_indijqad_drop_v108|--mode 1 $JQ $AD $V108 --jq-dropout L4 L6"
)
for r in "${RUNS[@]}"; do
  tag=${r%%|*}; args=${r#*|}
  [ -n "$ONLY" ] && [[ ",$ONLY," != *",$tag,"* ]] && continue
  echo "=== $tag ($(date +%H:%M:%S))"
  # shellcheck disable=SC2086
  python3 f450_arm_sitl.py calib --airframe 4023 $args --tag "$tag" 2>&1 | grep -E "STOP|ABORT|ERROR|rate RMS max|ULog:"
done
echo "=== done $(date +%H:%M:%S)"

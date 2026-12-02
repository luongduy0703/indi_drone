# Adaptive INDI effectiveness estimate and J(q) feed-forward state (mc_rate_control, MC_INDI_AD_EN, MC_INDI_JQ_EN)

uint64 timestamp                # [us] Time since system start

bool adapt_enabled              # MC_INDI_AD_EN

uint8 JQ_OFF = 0                # MC_INDI_JQ_EN 0: diagonal MC_INDI_JXX/JYY/JZZ
uint8 JQ_VALID = 1              # inertia and CoM from indi_arm_model
uint8 JQ_STALE = 2              # indi_arm_model older than MC_INDI_JQ_TOUT (or none yet): safe inertia, estimate frozen at nominal
uint8 jq_state                  # [@enum JQ] Inertia model used by INDI
float32 arm_model_age           # [s] Age of the last indi_arm_model, -1 if none received

float32[3] inertia_diag         # [kg m^2] Diagonal of the inertia INDI uses (J(q) or nominal, divided by s)
float32[3] cog                  # [m] CoM INDI takes the rotor moments about (J(q), plus the estimated offset)

float32[3] s                    # [-] Per axis effectiveness factor (estimated inertia = J / s)
float32[8] eta                  # [-] Relative thrust efficiency per rotor (sum = number of rotors)
float32 rotor_inertia           # [kg m^2] Rotor inertia estimate (G2)
float32[2] cg_offset            # [m] Estimated CoM offset x, y (MC_INDI_AD_CG)
float32[3] error                # [rad/s^2] Prediction error of the angular acceleration increment

uint16 freeze                   # [-] Freeze reasons, bitmask (IndiEffectivenessEstimator::FreezeReason)
uint32 updates                  # [-] Samples that updated the estimate
uint32 projection_hits          # [-] Updates that ended on a bound of the estimate box

uint8 eta_at_bound              # [-] Rotors with eta at MC_INDI_AD_EMIN / EMAX, bitmask
uint8 eta_abnormal              # [-] Rotors with eta at a bound for more than MC_INDI_AD_EBT, bitmask (latched until disarm)

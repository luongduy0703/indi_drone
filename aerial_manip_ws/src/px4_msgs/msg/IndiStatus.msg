# INDI angular rate controller status (mc_rate_control, MC_RATE_MODE)

uint64 timestamp                # [us] Time since system start
uint64 timestamp_sample         # [us] Timestamp of the angular velocity sample used

uint8 MODE_PID = 0
uint8 MODE_INDI = 1
uint8 mode                      # [@enum MODE] Active rate controller
uint8 mode_requested            # [@enum MODE] MC_RATE_MODE

float32[3] nu                   # [rad/s^2] Virtual control, desired angular acceleration
float32[3] omega_dot_f          # [rad/s^2] Filtered angular acceleration
float32[3] tau_f                # [N m] Filtered achieved torque (motor model, synchronized filters)
float32[3] tau_g2_f             # [N m] Rotor inertia part of tau_f (MC_INDI_IR)
float32[3] tau_cmd              # [N m] Commanded torque
float32[3] tau_n_f              # [-] Filtered achieved torque in allocator units
float32[3] tau_n_cmd            # [-] [@range -1, 1] INDI torque setpoint in allocator units

uint8 delta_limited             # [-] Torque increment limit active, bitmask (1 roll, 2 pitch, 4 yaw)
uint8 hold_limited              # [-] Landed hold output limit (MC_*_INT_LIM) active, bitmask (1 roll, 2 pitch, 4 yaw)
bool fault                      # INDI fault latched (fallback to PID until disarm)
bool osc_fault                  # Fault caused by the oscillation detector (MC_INDI_OSC_*): hold the arm still, then home
float32 osc_rms                 # [rad/s] Oscillation detector: RMS of the band-passed roll / pitch rate error (also under PID)
bool landed_hold                # Landed / maybe landed / disarmed / takeoff hold: no incremental accumulation
bool takeoff_hold               # Part of landed_hold after the land detector cleared, until airborne (MC_INDI_TO_*)
uint8 TAKEOFF_RELEASE_ALTITUDE = 1
uint8 TAKEOFF_RELEASE_CLIMB_RATE = 2
uint8 TAKEOFF_RELEASE_TIMEOUT = 4
uint8 takeoff_release_reason    # [@enum TAKEOFF_RELEASE] Conditions true when the takeoff hold was released (bitmask), 0 while held
bool rpm_feedback               # Measured rotor speeds used instead of the motor model

uint32 actuator_age_us          # [us] Age of the actuator_motors sample used (gyro sample time - actuator timestamp_sample)

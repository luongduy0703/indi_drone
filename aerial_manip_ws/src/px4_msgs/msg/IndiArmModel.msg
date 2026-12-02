# Mass properties of the vehicle with its manipulator, from the companion (J(q) feed-forward of INDI, MC_INDI_JQ_EN)
#
# Computed on the companion from the arm URDF and the joint angles (measured, or commanded until a measurement
# exists), plus the fixed parts of the frame and the grasped object. Body frame FRD, about the total CoM.
# Replaces a separate arm-motion hint: arm_moving freezes the adaptive INDI estimate.

uint64 timestamp                # [us] Time since system start (PX4 time, uXRCE-DDS timesync)
uint64 timestamp_sample         # [us] Time of the joint angles the model was computed from

float32[6] inertia              # [kg m^2] Jxx Jyy Jzz Jxy Jxz Jyz about the total CoM, body FRD (NaN: not available)
float32[3] cog                  # [m] Total CoM from the frame centre (thrust centre, CA_ROTOR origin), body FRD
float32 mass                    # [kg] Total mass

float32 payload_mass            # [kg] Grasped object included in inertia / cog, 0 if none
float32[3] payload_position     # [m] CoM of the grasped object from the frame centre, body FRD

uint8 SOURCE_COMMANDED = 0      # joint angles commanded to the servos
uint8 SOURCE_MEASURED = 1       # joint angles measured (servo potentiometer ADC)
uint8 source                    # [@enum SOURCE] Origin of the joint angles

bool arm_moving                 # Arm in motion (or about to move): adaptive INDI estimate frozen

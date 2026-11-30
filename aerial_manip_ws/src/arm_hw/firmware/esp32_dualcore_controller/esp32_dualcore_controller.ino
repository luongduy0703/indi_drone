/*
  =============================================================================
  FIRMWARE ESP32 DUAL-CORE ĐIỀU KHIỂN ROBOT ARM ASSARM & TRẢ VỀ FEEDBACK ADC
  =============================================================================
  arm_hw copy of CoVip 02a1d71 rl_arm5/sodonguyenly_calibservo/esp32_dualcore_controller.ino, modified for the INDI
  drone (2026-11-09, NOT FLASHED YET; bench test: arm_hw/README.md "Firmware: bench test"). Changes:
    1. Commands at microsecond resolution: SET takes fractional degrees (no rounding to 1 deg: the ramped angle is
       converted to a pulse width in us, writeMicroseconds), SETUS takes pulse widths directly. SET keeps its syntax.
    2. Speed limit 150 deg/s for J1-J4 (was 1 deg / 20 ms = 50 deg/s), 100 deg/s gripper (was 2 deg / 20 ms),
       settable over UART (VMAX), clamped to VMAX_CEIL_DPS. It is a safety ceiling: the arm's speed limit stays in
       arm_servo (aerial_manip_sim) on the companion.
    3. ADC feedback J1-J4 at 100 Hz (was 20 Hz, settable with FBHZ), timestamped; defaults of the calibration =
       arm_hw/covip_config.py (Phase R pulse / ADC numbers). The Preferences values of the calib sketches are used
       only with USE_FLASH_CALIB 1 (the old firmware always preferred them).
    4. HOLD: stop where the ramp is (target = current ramped angle), for the UART bridge watchdog.
    5. Non-blocking line reader (the old readStringUntil blocked the servo loop up to 1 s on a line without '\n').

  PHÂN CHIA 2 CORE:
    - CORE 1 (loop): commands from UART, ramp (speed limit), PWM 50 Hz for 5 servos (J1..J4, gripper).
    - CORE 0 (FeedbackTask): ADC 12-bit, 16 samples per channel, wiper voltage (divider x2), two-segment
      interpolation 0-90-180 deg, feedback line on UART at FB_HZ (default 100 Hz).

  SƠ ĐỒ CHÂN (unchanged):
    - J1 (TD8120MG):        PWM GPIO27 (Pin 12) | FB GPIO35 (Pin 7)
    - J2 (RDS3120MG):       PWM GPIO26 (Pin 11) | FB GPIO34 (Pin 6)
    - J3 (MG995):           PWM GPIO25 (Pin 10) | FB GPIO39 / SENSOR_VN (Pin 5)
    - J4 (MG995):           PWM GPIO33 (Pin 9)  | FB GPIO36 / SENSOR_VP (Pin 4)
    - Gripper (MG996R):     PWM GPIO32 (Pin 8)  | no FB

  UART 115200 baud, lines end with '\n'. Commands (host -> ESP32):
    SET <d1> <d2> <d3> <d4> [<dG>]   servo degrees 0..180 (fractional; as before, now not rounded)
    SETUS <u1> <u2> <u3> <u4> [<uG>] pulse widths [us], clamped to the joint's calibrated pMin..pMax
    VMAX <v>                         speed limit J1-J4 [deg/s]; VMAX <v1> <v2> <v3> <v4> [<vG>] per joint
    HOLD                             targets := current ramped angles (stop)
    FBHZ <hz>                        feedback rate, 5..200 Hz
    FBCMD <0|1>                      append the commanded pulse widths to the feedback line
    INFO                             print calibration, speed limits, rate
  Feedback (ESP32 -> host), the first two segments as before (parsers split on '|'):
    FB <d1> <d2> <d3> <d4> <dG> | ADC <mv1> <mv2> <mv3> <mv4> | T <ms> <n_cmd> [| CMD <u1> <u2> <u3> <u4> <uG>]
    d1..d4: measured angles (ADC, servo deg, 2 decimals), dG: gripper target (no sensor), mv: wiper mV,
    ms: millis() at the ADC read, n_cmd: number of SET / SETUS accepted so far (latency measurement), u: pulse
    widths sent to the servos [us] (with FBCMD 1).
    Replies to VMAX / FBHZ / FBCMD / HOLD / INFO / bad lines start with "OK" or "ERR".
  =============================================================================
*/

#include <Arduino.h>
#include <ESP32Servo.h>
#include <Preferences.h>

// ================== BUILD OPTIONS ==================
#define USE_FLASH_CALIB 0             // 1: Preferences values of the calib sketches override the defaults below
const long BAUD = 115200;             // 100 Hz feedback ~70 B/line ~ 61 % of 115200 baud; FBCMD 1 adds ~30 B
const float VMAX_DEFAULT_DPS = 150.0f;      // J1-J4
const float VMAX_GRIP_DEFAULT_DPS = 100.0f; // gripper (old: 2 deg / 20 ms)
const float VMAX_CEIL_DPS = 300.0f;         // VMAX cannot go above this
const int FB_HZ_DEFAULT = 100;

// ================== CẤU HÌNH CHÂN PHẦN CỨNG CHUẨN ==================
const int PIN_PWM[5] = {27, 26, 25, 33, 32};  // J1, J2, J3, J4, gripper
const int PIN_FB[4] = {35, 34, 39, 36};       // J1..J4
const float RATIO_DIVIDER = 2.0f;              // 47k + 47k

// ================== CALIBRATION ==================
struct CalibData {
  int pMin;   // us at 0 deg
  int pMax;   // us at 180 deg
  int a0;     // wiper mV at 0 deg
  int aMid;   // wiper mV at 90 deg
  int a180;   // wiper mV at 180 deg
};
// defaults = arm_hw/covip_config.py (CoVip assarm_common config.py, Phase R); J1 voltage falls with the angle
CalibData cal[4] = {
  {490, 2520, 2533, 1616, 705},   // J1 TD8120MG   SERVO_J1_*
  {510, 2440, 756, 3220, 5790},   // J2 RDS3120MG  SERVO_J2_*
  {500, 2500, 494, 3332, 6186},   // J3 MG995      SERVO_MG995_*
  {500, 2500, 494, 3332, 6186},   // J4 MG995      SERVO_MG995_*
};
const bool CAL_REVERSED[4] = {true, false, false, false};
const int GRIP_PMIN = 500, GRIP_PMAX = 2500;

// ================== SHARED STATE ==================
Servo servos[5];
portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;
volatile float target[5] = {90.0f, 90.0f, 90.0f, 90.0f, 0.0f};  // servo deg; home 90, gripper open 0
volatile float vmax[5] = {VMAX_DEFAULT_DPS, VMAX_DEFAULT_DPS, VMAX_DEFAULT_DPS, VMAX_DEFAULT_DPS,
                          VMAX_GRIP_DEFAULT_DPS};
volatile int fbHz = FB_HZ_DEFAULT;
volatile bool fbCmd = false;
volatile uint32_t nCmd = 0;
volatile int pulseOut[5] = {1500, 1500, 1500, 1500, 500};
float actual[5] = {90.0f, 90.0f, 90.0f, 90.0f, 0.0f};          // ramped angle (core 1 only)

int pMinOf(int i) { return i < 4 ? cal[i].pMin : GRIP_PMIN; }
int pMaxOf(int i) { return i < 4 ? cal[i].pMax : GRIP_PMAX; }

float usToDeg(int i, float us) { return (us - pMinOf(i)) * 180.0f / (float)(pMaxOf(i) - pMinOf(i)); }
int degToUs(int i, float deg) { return (int)lroundf(pMinOf(i) + deg * (pMaxOf(i) - pMinOf(i)) / 180.0f); }

// ================== HÀM NỘI SUY 2 ĐOẠN (0 - 90 - 180), unchanged ==================
float mvToAngle(int mv, const CalibData& c, bool reversed = false) {
  float deg = 0.0f;
  if (!reversed) {
    if (mv <= c.aMid) {
      deg = (c.aMid == c.a0) ? 0.0f : (float)(mv - c.a0) * 90.0f / (float)(c.aMid - c.a0);
    } else {
      deg = (c.a180 == c.aMid) ? 90.0f : 90.0f + (float)(mv - c.aMid) * 90.0f / (float)(c.a180 - c.aMid);
    }
  } else {
    if (mv >= c.aMid) {
      deg = (c.a0 == c.aMid) ? 0.0f : (float)(c.a0 - mv) * 90.0f / (float)(c.a0 - c.aMid);
    } else {
      deg = (c.aMid == c.a180) ? 90.0f : 90.0f + (float)(c.aMid - mv) * 90.0f / (float)(c.aMid - c.a180);
    }
  }
  return constrain(deg, 0.0f, 180.0f);
}

// 16-sample average, wiper voltage (unchanged)
int readFilteredMv(int pin) {
  long sum = 0;
  for (int i = 0; i < 16; i++) {
    sum += analogReadMilliVolts(pin);
  }
  int pinMv = sum / 16;
  return (int)(pinMv * RATIO_DIVIDER);
}

// ===========================================================================
// CORE 0: ADC + feedback line at fbHz
// ===========================================================================
void TaskCore0_Feedback(void *pvParameters) {
  TickType_t xLastWakeTime = xTaskGetTickCount();
  for (;;) {
    uint32_t t = millis();
    int mv[4];
    float fb[4];
    for (int i = 0; i < 4; i++) {
      mv[i] = readFilteredMv(PIN_FB[i]);
      fb[i] = mvToAngle(mv[i], cal[i], CAL_REVERSED[i]);
    }
    portENTER_CRITICAL(&mux);
    float grip = target[4];
    uint32_t n = nCmd;
    int u[5];
    for (int i = 0; i < 5; i++) u[i] = pulseOut[i];
    bool withCmd = fbCmd;
    int hz = fbHz;
    portEXIT_CRITICAL(&mux);

    char line[160];
    int k = snprintf(line, sizeof(line), "FB %.2f %.2f %.2f %.2f %.1f | ADC %d %d %d %d | T %lu %lu",
                     fb[0], fb[1], fb[2], fb[3], grip, mv[0], mv[1], mv[2], mv[3],
                     (unsigned long)t, (unsigned long)n);
    if (withCmd && k > 0 && k < (int)sizeof(line)) {
      snprintf(line + k, sizeof(line) - k, " | CMD %d %d %d %d %d", u[0], u[1], u[2], u[3], u[4]);
    }
    Serial.println(line);
    vTaskDelayUntil(&xLastWakeTime, pdMS_TO_TICKS(1000 / hz));
  }
}

void loadAllCalibFromFlash() {
  // namespaces / keys written by the calib sketches (td8120 stores a180, the others aMax)
  const char *ns[4] = {"td8120_s1", "rds3120_s2", "mg995_s3", "mg995_s4"};
  const char *k180[4] = {"a180", "aMax", "aMax", "aMax"};
  Preferences p;
  for (int i = 0; i < 4; i++) {
    if (p.begin(ns[i], true)) {
      cal[i].pMin = p.getInt("pMin", cal[i].pMin);
      cal[i].pMax = p.getInt("pMax", cal[i].pMax);
      cal[i].a0 = p.getInt("a0", cal[i].a0);
      cal[i].aMid = p.getInt("aMid", cal[i].aMid);
      cal[i].a180 = p.getInt(k180[i], cal[i].a180);
      p.end();
    }
  }
}

void printInfo() {
  for (int i = 0; i < 4; i++) {
    Serial.printf("OK CALIB J%d pMin=%d pMax=%d a0=%d aMid=%d a180=%d%s\n", i + 1, cal[i].pMin, cal[i].pMax,
                  cal[i].a0, cal[i].aMid, cal[i].a180, CAL_REVERSED[i] ? " reversed" : "");
  }
  Serial.printf("OK VMAX %.1f %.1f %.1f %.1f %.1f (ceiling %.0f) FBHZ %d FBCMD %d SRC %s\n", vmax[0], vmax[1],
                vmax[2], vmax[3], vmax[4], VMAX_CEIL_DPS, fbHz, fbCmd ? 1 : 0,
                USE_FLASH_CALIB ? "flash" : "covip_config");
}

// ===========================================================================
// CORE 1: commands, ramp, PWM
// ===========================================================================
void setup() {
  Serial.begin(BAUD);
  delay(500);
  Serial.println(F("\nOK ASSARM ESP32 FIRMWARE (arm_hw 2026-11-09: us commands, VMAX, ADC 100 Hz)"));
#if USE_FLASH_CALIB
  loadAllCalibFromFlash();
#endif
  printInfo();

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  for (int i = 0; i < 5; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(PIN_PWM[i], pMinOf(i), pMaxOf(i));
    pulseOut[i] = degToUs(i, actual[i]);
    servos[i].writeMicroseconds(pulseOut[i]);  // home: 90 deg J1-J4, gripper 0
  }

  xTaskCreatePinnedToCore(TaskCore0_Feedback, "FeedbackTask", 4096, NULL, 1, NULL, 0);
}

float rampTo(float current, float target, float maxDelta) {
  if (fabs(target - current) <= maxDelta) return target;
  return current + (target > current ? maxDelta : -maxDelta);
}

void handleLine(char *s) {
  float v[5];
  if (strncmp(s, "SETUS", 5) == 0) {
    int m = sscanf(s + 5, "%f %f %f %f %f", &v[0], &v[1], &v[2], &v[3], &v[4]);
    if (m < 4) { Serial.println("ERR SETUS needs 4 or 5 values"); return; }
    portENTER_CRITICAL(&mux);
    for (int i = 0; i < m; i++) {
      target[i] = constrain(usToDeg(i, constrain(v[i], (float)pMinOf(i), (float)pMaxOf(i))), 0.0f, 180.0f);
    }
    nCmd++;
    portEXIT_CRITICAL(&mux);
  } else if (strncmp(s, "SET", 3) == 0) {
    int m = sscanf(s + 3, "%f %f %f %f %f", &v[0], &v[1], &v[2], &v[3], &v[4]);
    if (m < 4) { Serial.println("ERR SET needs 4 or 5 values"); return; }
    portENTER_CRITICAL(&mux);
    for (int i = 0; i < m; i++) target[i] = constrain(v[i], 0.0f, 180.0f);
    nCmd++;
    portEXIT_CRITICAL(&mux);
  } else if (strncmp(s, "VMAX", 4) == 0) {
    int m = sscanf(s + 4, "%f %f %f %f %f", &v[0], &v[1], &v[2], &v[3], &v[4]);
    if (m != 1 && m < 4) { Serial.println("ERR VMAX needs 1, 4 or 5 values"); return; }
    portENTER_CRITICAL(&mux);
    for (int i = 0; i < 5; i++) {
      if (m == 1 && i < 4) vmax[i] = constrain(v[0], 1.0f, VMAX_CEIL_DPS);
      else if (m >= 4 && i < m) vmax[i] = constrain(v[i], 1.0f, VMAX_CEIL_DPS);
    }
    portEXIT_CRITICAL(&mux);
    Serial.printf("OK VMAX %.1f %.1f %.1f %.1f %.1f\n", vmax[0], vmax[1], vmax[2], vmax[3], vmax[4]);
  } else if (strncmp(s, "HOLD", 4) == 0) {
    portENTER_CRITICAL(&mux);
    for (int i = 0; i < 5; i++) target[i] = actual[i];
    portEXIT_CRITICAL(&mux);
    Serial.println("OK HOLD");
  } else if (strncmp(s, "FBHZ", 4) == 0) {
    int hz = atoi(s + 4);
    fbHz = constrain(hz, 5, 200);
    Serial.printf("OK FBHZ %d\n", fbHz);
  } else if (strncmp(s, "FBCMD", 5) == 0) {
    fbCmd = atoi(s + 5) != 0;
    Serial.printf("OK FBCMD %d\n", fbCmd ? 1 : 0);
  } else if (strncmp(s, "INFO", 4) == 0) {
    printInfo();
  } else if (s[0] != '\0') {
    Serial.printf("ERR unknown command: %s\n", s);
  }
}

char rxBuf[96];
int rxLen = 0;
uint32_t lastUs = 0;

void loop() {
  // 1. commands: read whatever arrived, without blocking
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      rxBuf[rxLen] = '\0';
      if (rxLen > 0) handleLine(rxBuf);
      rxLen = 0;
    } else if (rxLen < (int)sizeof(rxBuf) - 1) {
      rxBuf[rxLen++] = c;
    } else {
      rxLen = 0;  // overlong line: drop it
      Serial.println("ERR line too long");
    }
  }

  // 2. ramp with the speed limit over the measured period (nominal 20 ms = the servo PWM period)
  uint32_t now = micros();
  if (now - lastUs < 20000) return;
  float dt = (lastUs == 0) ? 0.02f : min((now - lastUs) * 1e-6f, 0.05f);
  lastUs = now;
  float tgt[5], vm[5];
  portENTER_CRITICAL(&mux);
  for (int i = 0; i < 5; i++) { tgt[i] = target[i]; vm[i] = vmax[i]; }
  portEXIT_CRITICAL(&mux);
  int u[5];
  for (int i = 0; i < 5; i++) {
    actual[i] = rampTo(actual[i], tgt[i], vm[i] * dt);
    u[i] = degToUs(i, actual[i]);   // 1 us ~ 0.09-0.1 deg (was: write((int)round(deg)), 1 deg)
    servos[i].writeMicroseconds(u[i]);
  }
  portENTER_CRITICAL(&mux);
  for (int i = 0; i < 5; i++) pulseOut[i] = u[i];
  portEXIT_CRITICAL(&mux);
}

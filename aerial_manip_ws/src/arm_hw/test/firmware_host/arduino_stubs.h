// Host stubs (g++) of the Arduino / ESP32 / FreeRTOS calls used by esp32_dualcore_controller.ino, for
// test_firmware_host.py: logic only (parsing, ramp, pulse widths, feedback line), no timing or hardware.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

using std::min;
using std::max;
template <typename T, typename A, typename B> T constrain(T x, A lo, B hi) { return x < lo ? lo : (x > hi ? hi : x); }
#define F(s) (s)
#define ADC_11db 3

extern uint32_t g_micros;
inline uint32_t micros() { return g_micros; }
inline uint32_t millis() { return g_micros / 1000; }
inline void delay(int) {}
inline void analogReadResolution(int) {}
inline void analogSetAttenuation(int) {}
extern int g_adc_mv[40];
inline int analogReadMilliVolts(int pin) { return g_adc_mv[pin]; }

struct FakeSerial {
  std::deque<char> in;
  std::string out;
  void begin(long) {}
  int available() { return (int)in.size(); }
  int read() { char c = in.front(); in.pop_front(); return c; }
  void println(const char *s) { out += s; out += "\n"; }
  int printf(const char *fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    out += b;
    return n;
  }
  void feed(const std::string &s) { for (char c : s) in.push_back(c); }
};
extern FakeSerial Serial;

struct Servo {
  int pin = -1, lo = 544, hi = 2400, us = -1;
  std::vector<int> writes;
  void setPeriodHertz(int) {}
  void attach(int p, int a, int b) { pin = p; lo = a; hi = b; }
  void writeMicroseconds(int u) { us = constrain(u, lo, hi); writes.push_back(us); }
};
struct ESP32PWM { static void allocateTimer(int) {} };
struct Preferences {
  bool begin(const char *, bool) { return false; }
  int getInt(const char *, int d) { return d; }
  void end() {}
};

typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(m) ((void)(m))
#define portEXIT_CRITICAL(m) ((void)(m))
typedef uint32_t TickType_t;
inline TickType_t xTaskGetTickCount() { return 0; }
#define pdMS_TO_TICKS(ms) (ms)
struct StopTask {};
inline void vTaskDelayUntil(TickType_t *, TickType_t) { throw StopTask(); }  // one feedback iteration per call
typedef void (*TaskFn)(void *);
extern TaskFn g_task;
inline int xTaskCreatePinnedToCore(TaskFn f, const char *, int, void *, int, void *, int) { g_task = f; return 1; }

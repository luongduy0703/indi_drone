// Host harness: compiles the firmware with arduino_stubs.h and runs a command script from stdin.
// Script lines: "send <text>", "run <ms>" (loop() with 1 ms steps), "adc <pin> <mv>", "fb" (one feedback line),
// "us" (print the last pulse width of the 5 servos), "out" (print and clear the firmware's serial output).
#include "arduino_stubs.h"
uint32_t g_micros = 1;
int g_adc_mv[40] = {0};
FakeSerial Serial;
TaskFn g_task = nullptr;
#include FIRMWARE
#include <iostream>
int main() {
  setup();
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.rfind("send ", 0) == 0) Serial.feed(line.substr(5) + "\n");
    else if (line.rfind("run ", 0) == 0) {
      int ms = atoi(line.c_str() + 4);
      for (int i = 0; i < ms; i++) { g_micros += 1000; loop(); }
    } else if (line.rfind("adc ", 0) == 0) {
      int pin, mv;
      sscanf(line.c_str() + 4, "%d %d", &pin, &mv);
      g_adc_mv[pin] = mv;
    } else if (line == "fb") {
      try { g_task(nullptr); } catch (StopTask &) {}
    } else if (line == "us") {
      printf("US %d %d %d %d %d\n", servos[0].us, servos[1].us, servos[2].us, servos[3].us, servos[4].us);
    } else if (line == "out") {
      printf("%s", Serial.out.c_str());
      Serial.out.clear();
    }
    fflush(stdout);
  }
}

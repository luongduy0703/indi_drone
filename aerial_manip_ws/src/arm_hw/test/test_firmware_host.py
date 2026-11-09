"""Host test of the ESP32 firmware logic (firmware/esp32_dualcore_controller): compiled with g++ against
test/firmware_host/arduino_stubs.h. Checks parsing, the speed limit, the pulse widths (us, no 1 deg rounding), HOLD
and the feedback line. Not a substitute for the bench test (timing, PWM, ADC noise): arm_hw/README.md."""
import math
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FW = HERE.parent / "firmware" / "esp32_dualcore_controller" / "esp32_dualcore_controller.ino"
# covip_config.py calibration (the firmware defaults)
PMIN = [490, 510, 500, 500, 500]
PMAX = [2520, 2440, 2500, 2500, 2500]


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("g++ not found")
    exe = tmp_path_factory.mktemp("fw") / "harness"
    subprocess.run(["g++", "-std=c++17", "-O1", "-Wall", "-Wno-unused-function", f"-I{HERE / 'firmware_host'}",
                    f'-DFIRMWARE="{FW}"', "-x", "c++", str(HERE / "firmware_host" / "harness.cpp"), "-o", str(exe)],
                   check=True, capture_output=True, text=True)
    return exe


def run(exe, script):
    return subprocess.run([str(exe)], input="\n".join(script) + "\n", capture_output=True, text=True,
                          check=True).stdout.splitlines()


def us_of(deg, i):
    return round(PMIN[i] + deg * (PMAX[i] - PMIN[i]) / 180)


def last_us(lines):
    return [int(v) for v in [l for l in lines if l.startswith("US ")][-1].split()[1:]]


def test_home_and_fractional_set(harness):
    out = run(harness, ["us", "send SET 90.37 45.5 120.25 60.9 30", "run 2000", "us"])
    home, moved = [int(v) for v in out[[i for i, l in enumerate(out) if l.startswith("US")][0]].split()[1:]], \
        last_us(out)
    assert home == [us_of(90, i) for i in range(4)] + [us_of(0, 4)]
    want = [us_of(d, i) for i, d in enumerate((90.37, 45.5, 120.25, 60.9, 30))]
    assert moved == want
    # the old firmware wrote round(deg): J1 90.37 -> 90 deg -> 1505 us; now 1509 us (1 us ~ 0.089 deg on J1)
    assert moved[0] - us_of(90, 0) == 4


def test_old_set_with_four_values_keeps_gripper(harness):
    out = run(harness, ["send SET 100 100 100 100 40", "run 1500", "send SET 80 80 80 80", "run 1500", "us"])
    assert last_us(out) == [us_of(80, i) for i in range(4)] + [us_of(40, 4)]


def test_speed_limit_default_150(harness):
    # 60 deg step on J1: 0.4 s at 150 deg/s; ramp updates every 20 ms
    script = ["send SET 150 90 90 90 0"] + [s for _ in range(30) for s in ("run 20", "us")]
    out = run(harness, script)
    j1 = [v[0] for v in (last_us([l]) for l in out if l.startswith("US"))]
    deg = [(u - PMIN[0]) * 180 / (PMAX[0] - PMIN[0]) for u in j1]
    steps = [b - a for a, b in zip(deg, deg[1:]) if b - a > 1e-6]
    assert max(steps) == pytest.approx(3.0, abs=0.1)  # 150 deg/s x 20 ms
    reached = next(k for k, d in enumerate(deg) if abs(d - 150) < 0.1)
    assert (reached + 1) * 0.020 == pytest.approx(0.40, abs=0.03)


def test_vmax_set_and_ceiling(harness):
    out = run(harness, ["send VMAX 50", "out", "send VMAX 999 20 30 40 60", "run 25", "out"])
    assert any(l.startswith("OK VMAX 50.0 50.0 50.0 50.0 100.0") for l in out)
    assert any(l.startswith("OK VMAX 300.0 20.0 30.0 40.0 60.0") for l in out)
    out = run(harness, ["send VMAX 50", "send SET 120 90 90 90", "run 21", "run 200", "us"])
    deg = (last_us(out)[0] - PMIN[0]) * 180 / (PMAX[0] - PMIN[0])
    assert 90 + 50 * 0.20 - 1.5 < deg < 90 + 50 * 0.22 + 0.5


def test_setus_clamped(harness):
    out = run(harness, ["send SETUS 100 1500 3000 1234.6 600", "run 3000", "us"])
    u = last_us(out)
    assert u[0] == PMIN[0] and u[2] == PMAX[2]
    assert abs(u[1] - 1500) <= 1 and abs(u[3] - 1235) <= 1 and abs(u[4] - 600) <= 1


def test_hold_stops_ramp(harness):
    out = run(harness, ["send SET 170 90 90 90", "run 201", "send HOLD", "run 21", "us", "run 1000", "us"])
    a, b = [last_us([l]) for l in out if l.startswith("US")]
    assert a == b and us_of(90, 0) < a[0] < us_of(170, 0)


def test_feedback_line(harness):
    # J2: pin 34 at 1610 mV -> wiper 3220 mV = aMid -> 90 deg; J1 reversed: wiper a0 = 2533 -> 0 deg
    out = run(harness, ["adc 35 1266", "adc 34 1610", "adc 39 247", "adc 36 3093", "send SET 90 90 90 90 25",
                        "run 40", "out", "fb", "send FBCMD 1", "run 1", "fb", "out"])
    fb = [l for l in out if l.startswith("FB ")]
    assert len(fb) == 2
    seg = fb[0].split("|")
    vals = [float(v) for v in seg[0].split()[1:]]
    assert vals[0] == pytest.approx(0.0, abs=0.1) and vals[1] == pytest.approx(90.0, abs=0.01)
    assert vals[2] == pytest.approx(0.0, abs=0.1) and vals[3] == pytest.approx(180.0, abs=0.1)
    assert vals[4] == pytest.approx(25.0)
    assert seg[1].split() == ["ADC", "2532", "3220", "494", "6186"]
    t = seg[2].split()
    assert t[0] == "T" and int(t[2]) == 1  # one SET accepted
    assert len(fb[1].split("|")) == 4 and fb[1].split("|")[3].split()[0] == "CMD"
    assert math.isclose(len(fb[0]), 70, abs_tol=15)  # ~70 B/line: 100 Hz fits 115200 baud


def test_bad_lines(harness):
    out = run(harness, ["send SET 1 2", "send FOO", "send FBHZ 1000", "run 1", "out"])
    assert any(l.startswith("ERR SET") for l in out)
    assert any(l.startswith("ERR unknown") for l in out)
    assert any(l == "OK FBHZ 200" for l in out)

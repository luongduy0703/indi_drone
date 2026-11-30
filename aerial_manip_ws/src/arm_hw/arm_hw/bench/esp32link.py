"""Serial link to the arm_hw firmware for the bench scripts (no ROS), and a simulated ESP32 + servo for dry runs.

Esp32(port): reader thread, every FB line kept as (host_time, parsed) (BridgeCore.parse); send(line); wait(s);
angles(t0, t1) -> times, measured servo deg [n x 4]. The ESP32 clock (T <ms>) is mapped to host time with the minimum
of host_rx - esp_ms over the lines (the UART transfer of a ~70 B line at 115200 baud is ~6 ms, a constant).
FakeEsp32 (--sim in the scripts): same interface, a servo per joint with dead band, speed, delay, load sag and ADC
noise, so that the scripts and their reports can be checked without hardware. Its numbers are made up.
"""
import math
import threading
import time
from collections import deque

import numpy as np

from arm_hw.uart_bridge import BridgeCore

HOME_DEG = [90.0, 90.0, 90.0, 90.0]


class Esp32:
    def __init__(self, port, baud=115200, fb_hz=100, vmax_dps=300.0):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.05)
        self.core = BridgeCore()
        self.fb = deque(maxlen=200000)
        self.text = deque(maxlen=200)
        self.offset = None  # host time - esp seconds (min)
        self.lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()
        time.sleep(2.0)  # the ESP32 resets when the port opens
        self.send(f"FBHZ {fb_hz}")
        self.send(f"VMAX {vmax_dps:g} {vmax_dps:g} {vmax_dps:g} {vmax_dps:g} 100")  # ceiling: the servo is the limit

    def _reader(self):
        while True:
            raw = self.ser.readline()
            if not raw:
                continue
            t = time.monotonic()
            line = raw.decode("ascii", errors="ignore").strip()
            fb = self.core.parse(line)
            with self.lock:
                if fb is None:
                    self.text.append((t, line))
                    continue
                if "t_ms" in fb:
                    o = t - fb["t_ms"] * 1e-3
                    self.offset = o if self.offset is None else min(self.offset, o)
                self.fb.append((t, fb))

    def send(self, line):
        self.ser.write((line + "\n").encode("ascii"))
        return time.monotonic()

    def wait(self, s):
        time.sleep(s)

    def now(self):
        return time.monotonic()

    def angles(self, t0, t1=None):
        """FB samples between t0 and t1 (host time; ESP32 clock mapped when available) -> t, deg [n x 4], n_cmd"""
        with self.lock:
            rows = list(self.fb)
            off = self.offset
        out = []
        for t, fb in rows:
            ts = fb["t_ms"] * 1e-3 + off if off is not None and "t_ms" in fb else t
            if ts >= t0 and (t1 is None or ts <= t1):
                out.append((ts, fb["deg"], fb.get("n_cmd", -1)))
        if not out:
            return np.zeros(0), np.zeros((0, 4)), np.zeros(0)
        return np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out])


class FakeEsp32:
    """simulated firmware + servos (made-up numbers): dead band +-band/2, speed dps, delay, sag, ADC noise"""

    def __init__(self, band_deg=(1.0, 0.8, 1.2, 1.2), dps=(330, 380, 300, 300), delay=0.03, sag=(0.0, 0.6, 1.8, 1.4),
                 noise_deg=0.15, seed=1):
        self.band, self.dps = np.array(band_deg) / 2, np.array(dps, float)
        self.delay, self.sag, self.noise = delay, np.array(sag), noise_deg
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.shaft = np.array(HOME_DEG)
        self.target = np.array(HOME_DEG)
        self.queue = deque()   # (time it acts, target)
        self.load = 0.0        # g, scales the sag (sag at 100 g)
        self.fb = []
        self.n_cmd = 0

    def send(self, line):
        w = line.split()
        if w[0] in ("SET", "SETUS"):
            v = np.array([float(x) for x in w[1:5]])
            if w[0] == "SETUS":
                v = (v - 500) * 180 / 2000
            self.n_cmd += 1
            self.queue.append((self.t + self.delay, v))
        return self.t

    def now(self):
        return self.t

    def wait(self, s, dt=0.01):
        for _ in range(int(round(s / dt))):
            self.t += dt
            while self.queue and self.queue[0][0] <= self.t:
                self.target = self.queue.popleft()[1]
            goal = self.target + self.sag * self.load / 100.0
            e = goal - self.shaft
            step = np.where(np.abs(e) > self.band, np.clip(e, -self.dps * dt, self.dps * dt), 0.0)
            self.shaft = self.shaft + step
            self.fb.append((self.t, self.shaft + self.rng.normal(0, self.noise, 4), self.n_cmd))

    def angles(self, t0, t1=None):
        rows = [r for r in self.fb if r[0] >= t0 and (t1 is None or r[0] <= t1)]
        if not rows:
            return np.zeros(0), np.zeros((0, 4)), np.zeros(0)
        return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def connect(args):
    if args.sim:
        return FakeEsp32(seed=args.seed)
    return Esp32(args.port, args.baud)


def add_common(ap):
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--sim", action="store_true", help="simulated ESP32 + servos (made-up numbers, dry run)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--joints", default="1,2,3,4", help="joints to test, e.g. 2,3")
    ap.add_argument("--out", required=True, help="output prefix (.csv / .json / .md / .png)")


def set_line(deg):
    return "SET " + " ".join(f"{d:.3f}" for d in deg)


def mean_std(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.mean(x)), float(np.std(x)), int(len(x))) if len(x) else (math.nan, math.nan, 0)


def fmt_ms(m):
    return f"{m[0]:.2f} ± {m[1]:.2f} (n {m[2]})" if m[2] else "–"

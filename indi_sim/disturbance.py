"""Disturbance and wind commands to Gazebo (gz-transport), with the events on the simulation time.

PX4 SITL time = gz sim time (gz_bridge sets CLOCK_MONOTONIC from /world/<name>/clock), so the event times
are directly comparable with the ULog timestamps.

Disturbances are applied by the IndiDisturbance system (gz/plugins/IndiDisturbance.cc, loaded by
gz/server.config): torque in the body FRD frame [Nm], force in the world NED frame [N].
"""

import json
import os
import threading
import time
from pathlib import Path

# the gz-msgs10 Python modules (Ubuntu packages, protoc 3.12) do not load with the protobuf 7 C++ backend
# installed for MAVSDK: pure Python protobuf, before the first protobuf import of the process
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from gz.msgs10.clock_pb2 import Clock  # noqa: E402
from gz.msgs10.stringmsg_pb2 import StringMsg  # noqa: E402
from gz.msgs10.wind_pb2 import Wind  # noqa: E402
from gz.transport13 import Node  # noqa: E402


class GzDisturbance:
    def __init__(self, world):
        self._node = Node()
        self._pub = self._node.advertise("/indi_sim/disturbance", StringMsg)
        self._wind_pub = self._node.advertise(f"/world/{world}/wind", Wind)
        self._lock = threading.Lock()
        self.sim_time_us = 0
        self.events = []      # {"kind": "start"/"end"/"wind", "id", "t_us", ...}
        self._specs = {}      # id -> command parameters
        self._node.subscribe(StringMsg, "/indi_sim/disturbance/events", self._on_event)
        self._node.subscribe(Clock, f"/world/{world}/clock", self._on_clock)
        self._count = 0

    def _on_clock(self, msg):
        self.sim_time_us = msg.sim.sec * 1_000_000 + msg.sim.nsec // 1000

    def _on_event(self, msg):
        words = msg.data.split()
        fields = dict(w.split("=", 1) for w in words[1:] if "=" in w)
        event = {"kind": words[0], "id": fields.get("id"), "t_us": int(fields["t_us"])}
        with self._lock:
            if words[0] == "start":
                event.update(self._specs.get(event["id"], {}))
            self.events.append(event)

    def apply(self, label, type="pulse", torque_frd=(0.0, 0.0, 0.0), force_ned=(0.0, 0.0, 0.0), duration=0.2,
              ramp=0.0, hold=0.0, freq=0.0, timeout=2.0):
        """Schedule a disturbance (starts at the next physics step), returns once the plugin confirmed it."""
        self._count += 1
        ident = f"{label}#{self._count}"
        spec = {"label": label, "type": type, "torque_frd": list(torque_frd), "force_ned": list(force_ned),
                "duration": duration, "ramp": ramp, "hold": hold, "freq": freq}
        with self._lock:
            self._specs[ident] = spec
        tx, ty, tz = torque_frd
        fn, fe, fd = force_ned
        msg = StringMsg()
        msg.data = (f"type={type} id={ident} tx={tx} ty={ty} tz={tz} fn={fn} fe={fe} fd={fd} duration={duration} "
                    f"ramp={ramp} hold={hold} freq={freq}")
        self._pub.publish(msg)
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if any(e["kind"] == "start" and e["id"] == ident for e in self.events):
                    return ident
            time.sleep(0.01)
        raise RuntimeError(f"disturbance {ident} not confirmed by the IndiDisturbance plugin")

    def clear(self):
        msg = StringMsg()
        msg.data = "type=clear id=clear"
        self._pub.publish(msg)

    def wind(self, label, velocity_ned=(0.0, 0.0, 0.0)):
        """Set the wind velocity (WindEffects, first order rise 0.3 s, see gz/server.config)."""
        vn, ve, vd = velocity_ned
        msg = Wind()
        msg.linear_velocity.x = ve  # ENU
        msg.linear_velocity.y = vn
        msg.linear_velocity.z = -vd
        msg.enable_wind = True
        self._wind_pub.publish(msg)
        with self._lock:
            self.events.append({"kind": "wind", "id": label, "label": label, "t_us": self.sim_time_us,
                                "velocity_ned": list(velocity_ned)})

    def save(self, path):
        with self._lock:
            Path(path).write_text(json.dumps(self.events, indent=1))

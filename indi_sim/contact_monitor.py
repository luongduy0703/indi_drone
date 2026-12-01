"""Gazebo contact sensors of the f450_arm arm links (make_f450_arm.py: one sensor per arm collision, one topic).

Every message on the topic is a contact of an arm link with something else: the stand, the floor, an object or,
since self_collide is on (Phase 6 B), the drone itself (F450 base_link: body / landing gear, rotors). Arm links never
touch each other (collide_bitmask, make_f450_arm.py). Contacts are grouped per collision pair
with first / last sim time and the number of messages.
"""

import os
import threading

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")  # gz-msgs10 python with protobuf 4+

from gz.msgs10.contacts_pb2 import Contacts  # noqa: E402
from gz.transport13 import Node  # noqa: E402

TOPIC = "/f450_arm/arm_contacts"


class ContactMonitor:
    def __init__(self, topic=TOPIC):
        self.pairs = {}
        self._lock = threading.Lock()
        self._node = Node()
        if not self._node.subscribe(Contacts, topic, self._cb):
            raise RuntimeError(f"cannot subscribe to {topic}")

    def _cb(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        with self._lock:
            for c in msg.contact:
                key = (c.collision1.name, c.collision2.name)
                if "f450_arm" not in key[0]:
                    key = key[::-1]  # arm collision first
                p = self.pairs.setdefault(key, {"first": t, "last": t, "messages": 0, "max_depth": 0.0})
                p["last"] = t
                p["messages"] += 1
                p["max_depth"] = max([p["max_depth"], *c.depth]) if len(c.depth) else p["max_depth"]

    def summary(self):
        with self._lock:
            return [{"arm": a, "other": b, **{k: round(v, 4) if isinstance(v, float) else v for k, v in p.items()}}
                    for (a, b), p in sorted(self.pairs.items(), key=lambda kv: kv[1]["first"])]

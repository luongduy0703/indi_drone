#!/usr/bin/env python3
"""Arm contacts in a Part B / C rosbag (/x500_arm/arm_contacts: Gazebo contact sensors on every arm collision,
make_x500_arm.py), Phase 6 B decision 4.

Each contact is classified by the other collision: table, ball, stand, ground, drone (x500 base_link: body / gear,
rotors, mount bracket: needs self_collide) or arm (self contact). Contact episodes = runs of messages for one
(arm link, other) pair with gaps < 0.1 s.

    python3 analyze_contacts.py <bag dir> [--json out.json]     prints a table of episodes
    from analyze_contacts import load_contacts, episodes
"""

import argparse
import json
import sys
from pathlib import Path

TOPIC = "/x500_arm/arm_contacts"
DRONE_PARTS = ("base_link", "rotor_", "arm_mount_bracket")


def classify(name):
    """gz scoped collision name (model::link::collision) -> kind"""
    n = name.lower()
    if "x500_arm" in n:
        link = name.split("::")[1] if "::" in name else name
        return "drone" if link.startswith(DRONE_PARTS) else "arm"
    for k in ("table", "ball", "stand", "ground"):
        if k in n:
            return k
    return "other"


def load_contacts(bag):
    """[(t sim, arm collision, other collision, kind, max depth, n points)]"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from ros_gz_interfaces.msg import Contacts
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[TOPIC]))
    out = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        m = deserialize_message(data, Contacts)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        for c in m.contacts:
            a, b = c.collision1.name, c.collision2.name
            ka, kb = classify(a), classify(b)
            if ka != "arm":  # arm collision first
                a, b, ka, kb = b, a, kb, ka
            out.append((t, a, b, kb, max(c.depths) if len(c.depths) else 0.0, len(c.positions)))
    return out


def episodes(contacts, gap=0.1):
    eps = {}
    for t, a, b, kind, depth, _ in sorted(contacts):
        key = (a.split("::")[1] if "::" in a else a, b.split("::")[-2] if b.count("::") >= 2 else b, kind)
        lst = eps.setdefault(key, [])
        if lst and t - lst[-1]["end"] < gap:
            lst[-1]["end"] = t
            lst[-1]["max_depth"] = max(lst[-1]["max_depth"], depth)
            lst[-1]["n"] += 1
        else:
            lst.append({"start": t, "end": t, "max_depth": depth, "n": 1})
    rows = []
    for (link, other, kind), lst in eps.items():
        for e in lst:
            rows.append({"arm_link": link, "other": other, "kind": kind, "start": round(e["start"], 3),
                         "duration": round(e["end"] - e["start"], 3), "max_depth_mm": round(e["max_depth"] * 1e3, 2),
                         "messages": e["n"]})
    return sorted(rows, key=lambda r: r["start"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--json")
    args = ap.parse_args()
    rows = episodes(load_contacts(Path(args.bag)))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
    print(f"{'start':>8} {'dur':>6} {'kind':6} {'arm link':38} {'other':28} {'depth mm':>8} {'msgs':>5}")
    for r in rows:
        print(f"{r['start']:8.2f} {r['duration']:6.2f} {r['kind']:6} {r['arm_link'][:38]:38} {r['other'][:28]:28} "
              f"{r['max_depth_mm']:8.2f} {r['messages']:5d}")
    print(f"{len(rows)} episodes", file=sys.stderr)


if __name__ == "__main__":
    main()

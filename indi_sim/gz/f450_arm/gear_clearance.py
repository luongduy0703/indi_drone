#!/usr/bin/env python3
"""Clearance between the arm (collision boxes of the generated URDF) and the F450 landing gear (legs and skids,
collision boxes of gz/models/f450_base/model.sdf, base_link frame). Phase 6 B: task_manager plans in the arm frame and
does not know the drone, so its moves can run the arm into the gear.

    python3 gz/f450_arm/gear_clearance.py J1 J2 J3 [J4]      # one pose [rad]
    from gear_clearance import GearClearance; GearClearance()(q) -> (distance m, arm link, gear part)

The arm boxes are sampled (4 points per edge, volume grid); distance 0 = overlap. Only the gear is checked, not the
body plate (Servo1_1 sits on the mount bracket against it).
"""

import itertools
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import make_f450_arm as gen  # noqa: E402

GEAR_LINKS = ("base_link_collision_1", "base_link_collision_2", "base_link_collision_3", "base_link_collision_4")
GEAR_NAMES = {"base_link_collision_1": "leg -y", "base_link_collision_2": "leg +y",
              "base_link_collision_3": "skid -y", "base_link_collision_4": "skid +y"}


class GearClearance:
    def __init__(self, samples=4):
        cfg = yaml.safe_load(open(gen.INDI_SIM / "config" / "f450_arm.yaml"))
        root = ET.parse(gen.OUT_DIR / "arm_f450.urdf").getroot()
        self.fk = gen.ArmFK(root, gen.OUT_DIR / "meshes", cfg["arm"]["base_link_name"])
        sdf = ET.parse(gen.OUT_DIR / "model.sdf").getroot()
        pose = gen.vec(sdf.find(".//frame[@name='arm_mount']/pose").text)
        self.mt, self.Rm = pose[:3], gen.rot_axis([0, 0, 1], pose[5])
        self.samples = samples
        base = ET.parse(gen.INDI_SIM / "gz" / "models" / "f450_base" / "model.sdf").getroot()
        self.gear = []
        for c in base.iter("collision"):
            if c.get("name") in GEAR_LINKS:
                p = gen.vec(c.find("pose").text)
                self.gear.append((GEAR_NAMES[c.get("name")], p[:3], gen.rpy_matrix(p[3:]),
                                  gen.vec(c.find(".//box/size").text)))

    def arm_points(self, q):
        for name, (R, t) in self.fk.frames(q).items():
            for c in self.fk.links[name].findall("collision"):
                box = c.find("geometry/box")
                if box is None:
                    continue
                o = c.find("origin")
                size = gen.vec(box.get("size"))
                Ro = gen.rpy_matrix(gen.vec(o.get("rpy", "0 0 0")))
                g = np.array(list(itertools.product(*[np.linspace(-s / 2, s / 2, self.samples) for s in size])))
                p = t + R @ gen.vec(o.get("xyz", "0 0 0")) + (g @ Ro.T) @ R.T
                yield name, p @ self.Rm.T + self.mt

    def __call__(self, q):
        best = (np.inf, "", "")
        for link, p in self.arm_points(q):
            for part, c, R, size in self.gear:
                d = np.linalg.norm(np.maximum(np.abs((p - c) @ R) - size / 2, 0.0), axis=1).min()
                if d < best[0]:
                    best = (float(d), link, part)
        return best


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[1:]] + [0.0] * (4 - len(sys.argv[1:]))
    q = {f"Revolute_Joint_{i + 1}": v for i, v in enumerate(a[:4])}
    d, link, part = GearClearance()(q)
    print(f"clearance {100 * d:.1f} cm ({link} - {part})")

#!/usr/bin/env python3
"""Rest pose J1 study (Phase 6 A1 rerun): J2 / J3 of arm.home kept, J1 rotated so that the narrow side of the folded
arm lies across the skids (y). Per J1 angle: arm envelope in the body frame (visual meshes and collision boxes),
lowest point, total CoM lateral offset, y margin to the pad inner edge (config/arm_stand.yaml), J of the whole model.

    python3 gz/f450_arm/j1_rest_study.py [--angles 0 45 -45 90 -90]
"""

import argparse
import itertools
import xml.etree.ElementTree as ET

import numpy as np
import yaml

import make_f450_arm as gen


def collision_points(fk, q):
    pts = []
    for name, (R, t) in fk.frames(q).items():
        for c in fk.links[name].findall("collision"):
            box = c.find("geometry/box")
            if box is None:
                continue
            o = c.find("origin")
            size = gen.vec(box.get("size"))
            Ro = gen.rpy_matrix(gen.vec(o.get("rpy", "0 0 0")))
            corners = np.array(list(itertools.product(*[[-s / 2, s / 2] for s in size])))
            pts.append(t + R @ gen.vec(o.get("xyz", "0 0 0")) + (corners @ Ro.T) @ R.T)
    return np.vstack(pts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--angles", type=float, nargs="+", default=[0, 45, -45, 90, -90], help="J1 [deg]")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(gen.INDI_SIM / "config" / "f450_arm.yaml"))
    stand = yaml.safe_load(open(gen.INDI_SIM / "config" / "arm_stand.yaml"))["stand"]
    root = ET.parse(gen.OUT_DIR / "arm_f450.urdf").getroot()
    fk = gen.ArmFK(root, gen.OUT_DIR / "meshes", cfg["arm"]["base_link_name"])
    sdf = ET.parse(gen.OUT_DIR / "model.sdf").getroot()
    pose = gen.vec(sdf.find(".//frame[@name='arm_mount']/pose").text)
    mt, Rm = pose[:3], gen.rot_axis([0, 0, 1], pose[5])
    skid_bottom = gen.SKID_BOTTOM_Z
    m_br, br_size = float(cfg["mount"]["bracket_mass"]), list(cfg["mount"]["bracket_size_xy"])
    br_c = np.array([0, 0, gen.body_bottom_z() - cfg["mount"]["bracket_thickness"] / 2])
    Ib = gen.box_inertia(m_br, br_size + [cfg["mount"]["bracket_thickness"]])
    fr = gen.frame_bodies()
    home = {k: float(v) for k, v in cfg["arm"]["home"].items()}
    print("| J1 [deg] | mesh x [m] | mesh y [m] | collision y [m] | lowest point below skids [m] | "
          "y margin to the pad edge [cm] | total CoM xy [cm] | CoM lateral [cm] | Jxx | Jyy | Jzz |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in args.angles:
        q = dict(home, Revolute_Joint_1=np.radians(a))
        mesh = fk.mesh_points(q) @ Rm.T + mt
        col = collision_points(fk, q) @ Rm.T + mt
        both = np.vstack([mesh, col])
        arm = [(m, mt + Rm @ c, Rm @ I @ Rm.T) for m, c, I in fk.bodies(q)]
        _, c, I = gen.composite(fr + [(m_br, br_c, Ib)] + arm)
        y_out = max(both[:, 1].max(), -both[:, 1].min())
        margin = stand["pad_inner_y"] - stand["arm_clearance"] - y_out
        print(f"| {a:+.0f} | {mesh[:, 0].min():+.3f} .. {mesh[:, 0].max():+.3f} | "
              f"{mesh[:, 1].min():+.3f} .. {mesh[:, 1].max():+.3f} | {col[:, 1].min():+.3f} .. {col[:, 1].max():+.3f} | "
              f"{skid_bottom - both[:, 2].min():.3f} | {100 * margin:.1f} | "
              f"({100 * c[0]:+.2f}, {100 * c[1]:+.2f}) | {100 * np.hypot(*c[:2]):.2f} | "
              f"{I[0, 0]:.4f} | {I[1, 1]:.4f} | {I[2, 2]:.4f} |")


if __name__ == "__main__":
    main()

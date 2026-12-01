#!/usr/bin/env python3
"""Generate the f450_arm landing stand and the world copy with it (config/arm_stand.yaml).

    python3 gz/f450_arm/make_stand.py     # needs the f450_arm model (make_f450_arm.py) for the arm geometry

Design: one trough per skid (flat pad + outer side wall + end walls), nothing in the middle where the arm hangs.
  - pad height = arm lowest point below the skids (rest pose) + floor clearance
  - side walls: a drone offset towards one side puts that skid on the outer wall and moves the arm over the
    pad of the same side; the arm must stay above the pad top until the offset is small enough for the arm to
    fit inside the pad inner edge. That sets the minimum wall angle.
  - wall height: below the propeller plane with the drone seated (prop clearance); it sets the capture width.
Writes gz/models/arm_stand/model.sdf (+ design.md / design.json), gz/worlds/indi_arm_stand.sdf (copy of PX4 default.sdf + the stand) and
prints the design numbers (also in gz/models/arm_stand/design.md).
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

import make_f450_arm as gen

CFG = gen.INDI_SIM / "config" / "arm_stand.yaml"
MODEL_DIR = gen.INDI_SIM / "gz" / "models" / "arm_stand"
WORLD_SRC = gen.PX4 / "Tools" / "simulation" / "gz" / "worlds" / "default.sdf"
WORLD_OUT = gen.INDI_SIM / "gz" / "worlds" / "indi_arm_stand.sdf"
WORLD_NAME = "indi_arm_stand"


def frame_geometry():
    """skid boxes, body plate and rotors of f450_base (base_link frame)"""
    r = ET.parse(gen.INDI_SIM / "gz" / "models" / "f450_base" / "model.sdf").getroot()
    base = r.find(".//link[@name='base_link']")
    skids = []
    body = None
    for c in base.findall("collision"):
        p = gen.vec(c.find("pose").text)
        size = gen.vec(c.find("geometry/box/size").text)
        if abs(p[3]) < 1e-6 and size[0] > 0.2 and size[2] < 0.02:  # horizontal bars = skids
            skids.append((p[:3], size))
        if c.get("name") == "base_link_collision_0":  # body box
            body = (p[:3], size)
    rotors = []
    for l in r.findall(".//link"):
        if l.get("name").startswith("rotor"):
            rotors.append((gen.vec(l.find("pose").text)[:3], gen.vec(l.find("collision/geometry/box/size").text)[0] / 2))
    return skids, body, rotors


def arm_rest_geometry():
    """arm mesh points in the base_link frame, rest pose (config/f450_arm.yaml arm.home)"""
    cfg = yaml.safe_load(open(gen.INDI_SIM / "config" / "f450_arm.yaml"))
    root = ET.parse(gen.OUT_DIR / "arm_f450.urdf").getroot()
    fk = gen.ArmFK(root, gen.OUT_DIR / "meshes", cfg["arm"]["base_link_name"])
    pose = gen.vec(ET.parse(gen.OUT_DIR / "model.sdf").getroot().find(".//frame[@name='arm_mount']/pose").text)
    q = {k: float(v) for k, v in cfg["arm"]["home"].items()}
    return fk.mesh_points(q) @ gen.rot_axis([0, 0, 1], pose[5]).T + pose[:3]


def design(cfg):
    s = cfg["stand"]
    skids, body, rotors = frame_geometry()
    skid_y = abs(skids[0][0][1])
    skid_w, skid_len = skids[0][1][1], skids[0][1][0]
    skid_bottom = skids[0][0][2] - skids[0][1][2] / 2
    arm = arm_rest_geometry()
    arm_drop = skid_bottom - arm[:, 2].min()                    # arm lowest point below the skid bottom
    arm_y_out = max(arm[:, 1].max(), -arm[:, 1].min())          # worst side
    d = {"skid_y": skid_y, "skid_w": skid_w, "skid_len": skid_len, "arm_drop": arm_drop, "arm_y_out": arm_y_out,
         "arm_x": (arm[:, 0].min(), arm[:, 0].max()), "arm_y": (arm[:, 1].min(), arm[:, 1].max())}
    d["pad_height"] = arm_drop + s["floor_clearance"]
    y_in = s["pad_inner_y"]
    assert y_in < skid_y - skid_w / 2, "pad inner edge must be under the skid"
    assert y_in > arm_y_out + s["arm_clearance"], "pad inner edge too close to the arm"
    d["pad_inner_y"] = y_in
    d["wall_foot_y"] = skid_y + skid_w / 2 + s["wall_gap"]
    # offset below which the arm fits inside the pad inner edge, above it the arm must be above the pad top
    d["offset_free"] = y_in - s["arm_clearance"] - arm_y_out
    # skid on the wall at offset o: height (o - gap) tan(theta) >= arm_drop + clearance once o > offset_free
    theta_min = math.atan((arm_drop + s["arm_clearance"]) / (d["offset_free"] - s["wall_gap"]))
    d["side_angle"] = theta_min + math.radians(s["side_wall_angle_margin"])
    d["side_angle_min"] = theta_min
    prop_plane = rotors[0][0][2] - skid_bottom                  # above the skid bottom
    d["prop_plane"] = prop_plane
    d["prop_radius"] = rotors[0][1]
    d["wall_height"] = prop_plane - s["prop_clearance"]
    d["capture_y"] = s["wall_gap"] + d["wall_height"] / math.tan(d["side_angle"])
    d["end_angle"] = math.radians(s["end_wall_angle"])
    d["end_foot_x"] = skid_len / 2 + s["wall_gap"]
    d["capture_x"] = s["wall_gap"] + d["wall_height"] / math.tan(d["end_angle"])
    d["end_top_x"] = d["end_foot_x"] + d["wall_height"] / math.tan(d["end_angle"])
    d["rotor_x"] = abs(rotors[0][0][0])
    # the outer wall stays below the arm sliding along it: arm is (skid_y - arm_y_out) inward, arm_drop lower
    d["outer_wall_arm_ok"] = math.tan(d["side_angle"]) > arm_drop / (skid_y - arm_y_out)
    d["body"] = body
    return d


def box(parent, name, pose, size, mu=None, color="0.55 0.55 0.6 1"):
    for kind in ("collision", "visual"):
        e = ET.SubElement(parent, kind, name=f"{name}_{kind}")
        ET.SubElement(e, "pose").text = gen.fmt(pose)
        ET.SubElement(ET.SubElement(ET.SubElement(e, "geometry"), "box"), "size").text = gen.fmt(size)
        if kind == "collision" and mu is not None:
            ode = ET.SubElement(ET.SubElement(ET.SubElement(e, "surface"), "friction"), "ode")
            ET.SubElement(ode, "mu").text = str(mu)
            ET.SubElement(ode, "mu2").text = str(mu)
        if kind == "visual":
            m = ET.SubElement(e, "material")
            ET.SubElement(m, "ambient").text = color
            ET.SubElement(m, "diffuse").text = color


def stand_sdf(cfg, d):
    s = cfg["stand"]
    H, t, mu = d["pad_height"], s["wall_thickness"], s["friction"]
    hw = d["wall_height"]
    th, te = d["side_angle"], d["end_angle"]
    ls, le = hw / math.sin(th), hw / math.sin(te)
    y_out = d["wall_foot_y"] + hw / math.tan(th)      # outer top edge of the side wall
    x_len = 2 * (d["end_foot_x"] + hw / math.tan(te))  # trough length including the end walls
    sdf = ET.Element("sdf", version="1.9")
    model = ET.SubElement(sdf, "model", name="arm_stand")
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="stand")
    for side, sg in (("left", 1), ("right", -1)):
        # pad block: floor to pad top, pad inner edge to the wall foot (+ under the wall)
        y0, y1 = d["pad_inner_y"], d["wall_foot_y"] + 0.02
        box(link, f"{side}_pad", [0, sg * (y0 + y1) / 2, H / 2, 0, 0, 0], [x_len, y1 - y0, H], mu)
        # outer side wall: slab whose inner face goes through the wall foot at pad height, angle th
        n = np.array([-math.sin(th), math.cos(th)])           # inward-up normal (y outward positive)
        c = np.array([d["wall_foot_y"], H]) + ls / 2 * np.array([math.cos(th), math.sin(th)]) - t / 2 * n
        box(link, f"{side}_side_wall", [0, sg * c[0], c[1], sg * th, 0, 0], [x_len, ls, t], mu, "0.85 0.55 0.2 1")
        # end walls (x): same construction about y
        for end, sx in (("front", 1), ("rear", -1)):
            ce = np.array([d["end_foot_x"], H]) + le / 2 * np.array([math.cos(te), math.sin(te)]) - \
                t / 2 * np.array([-math.sin(te), math.cos(te)])
            w = y_out - d["pad_inner_y"]
            box(link, f"{side}_{end}_wall", [sx * ce[0], sg * (d["pad_inner_y"] + w / 2), ce[1], 0, -sx * te, 0],
                [le, w, t], mu, "0.85 0.55 0.2 1")
        # support under the side wall (visual / structure, below the wall surface)
        box(link, f"{side}_wall_support", [0, sg * (y_out - 0.01), (H + hw) / 2, 0, 0, 0], [x_len, 0.02, H + hw])
    d["y_out"], d["x_len"] = y_out, x_len
    ET.indent(sdf)
    return "<?xml version='1.0'?>\n<!-- GENERATED by indi_sim/gz/f450_arm/make_stand.py from config/arm_stand.yaml -->\n" \
        + ET.tostring(sdf, encoding="unicode") + "\n"


def world_sdf(cfg):
    text = WORLD_SRC.read_text(encoding="utf-8-sig")
    root = ET.fromstring(text)
    world = root.find("world")
    world.set("name", WORLD_NAME)
    inc = ET.SubElement(world, "include")
    ET.SubElement(inc, "uri").text = "model://arm_stand"
    ET.SubElement(inc, "name").text = "arm_stand"
    x, y, yaw = cfg["stand"]["pose"]
    ET.SubElement(inc, "pose").text = gen.fmt([x, y, 0, 0, 0, yaw])
    ET.indent(root)
    return ("<?xml version='1.0'?>\n<!-- GENERATED by indi_sim/gz/f450_arm/make_stand.py: copy of PX4 "
            "Tools/simulation/gz/worlds/default.sdf (unchanged) + the f450_arm landing stand -->\n"
            + ET.tostring(root, encoding="unicode") + "\n")


def main():
    cfg = yaml.safe_load(open(CFG))
    d = design(cfg)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "model.sdf").write_text(stand_sdf(cfg, d))
    (MODEL_DIR / "model.config").write_text(
        "<?xml version='1.0'?>\n<model>\n  <name>arm_stand</name>\n  <version>1.0</version>\n"
        "  <sdf version='1.9'>model.sdf</sdf>\n  <description>f450_arm landing stand (indi_sim, generated)"
        "</description>\n</model>\n")
    WORLD_OUT.parent.mkdir(parents=True, exist_ok=True)
    WORLD_OUT.write_text(world_sdf(cfg))
    deg = math.degrees
    lines = [
        "# arm_stand design (generated by make_stand.py)\n",
        f"- arm rest pose: lowest point {d['arm_drop']:.3f} m below the skid bottom, y [{d['arm_y'][0]:.3f}, "
        f"{d['arm_y'][1]:.3f}], x [{d['arm_x'][0]:.3f}, {d['arm_x'][1]:.3f}] m",
        f"- **pad height {d['pad_height']:.3f} m** (arm drop + floor clearance {cfg['stand']['floor_clearance']})",
        f"- pads |y| {d['pad_inner_y']:.3f} .. {d['wall_foot_y']:.4f} m (skids at ±{d['skid_y']:.3f}), "
        f"central gap {2 * d['pad_inner_y']:.3f} m, trough length {d['x_len']:.3f} m",
        f"- arm fits inside the pad inner edges up to a lateral offset of {d['offset_free'] * 100:.1f} cm",
        f"- side walls {deg(d['side_angle']):.1f} deg (minimum {deg(d['side_angle_min']):.1f} deg for the arm), "
        f"end walls {deg(d['end_angle']):.0f} deg, wall height {d['wall_height']:.3f} m above the pad "
        f"(propeller plane {d['prop_plane']:.3f} m, clearance {cfg['stand']['prop_clearance']}), "
        f"outer wall below the sliding arm: {d['outer_wall_arm_ok']}",
        f"- **capture: ±{d['capture_y'] * 100:.1f} cm in y, ±{d['capture_x'] * 100:.1f} cm in x** "
        f"(skid lands on a wall and slides in); total width {2 * d['y_out']:.3f} m, top {d['pad_height'] + d['wall_height']:.3f} m",
        f"- end wall top edge at |x| {d['end_top_x']:.3f} m; propeller discs |x| {d['rotor_x'] - d['prop_radius']:.3f} .. "
        f"{d['rotor_x'] + d['prop_radius']:.3f} m, {d['prop_plane'] - d['wall_height']:.3f} m above every wall top "
        f"(seated); friction {cfg['stand']['friction']}",
    ]
    text = "\n".join(lines) + "\n"
    (MODEL_DIR / "design.md").write_text(text)
    keys = ("pad_height", "wall_height", "capture_x", "capture_y", "side_angle", "end_angle", "pad_inner_y",
            "wall_foot_y", "offset_free", "y_out", "x_len")
    (MODEL_DIR / "design.json").write_text(json.dumps(
        {"world": WORLD_NAME, "pose": cfg["stand"]["pose"], **{k: round(float(d[k]), 5) for k in keys}}, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()

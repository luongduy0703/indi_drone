#!/usr/bin/env python3
"""Generate gz/worlds/indi_pick_place.sdf (config/pick_place.yaml) and print the table frame pose.

The arm project works in a table frame ("world": table surface z = 0, arm base 0.17 m under its origin, see
assarm.urdf.xacro world_to_base). Here that frame is fixed in the world where it is when the drone hovers at
config `hover` with the stand heading: table, ArUco markers, ball and webcam keep their original poses in it, so
perception_sim.yaml and task.yaml of the arm project are used unchanged. Source world, marker and ball models:
copies in indi_sim (gz/table_demo/assarm_demo.sdf, gz/models/aruco_marker_0..3, gz/models/lowpoly_ball; 2026-11-09).
    python3 gz/f450_arm/make_pick_world.py       # needs make_f450_arm.py and make_stand.py outputs
Writes gz/worlds/indi_pick_place.sdf and gz/worlds/indi_pick_place.json (table frame pose, hover pose).
    python3 gz/f450_arm/make_pick_world.py --floor-markers   # P7-3 (SIM ONLY): + floor ArUco grid (config
                                                             # floor_markers_p73) -> indi_pick_place_p73.sdf / .json
    python3 gz/f450_arm/make_pick_world.py --table-markers   # P7-3 servo (SIM ONLY): + ArUco markers on the table
                                                             # top (config table_markers_servo) -> indi_pick_place_servo
"""

import argparse
import copy
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

import make_stand
import make_f450_arm as gen

CFG = gen.INDI_SIM / "config" / "pick_place.yaml"
OUT = gen.INDI_SIM / "gz" / "worlds" / "indi_pick_place.sdf"
WORLD_NAME = "indi_pick_place"
TASK_BASE_Z = -0.17          # arm base_link in the table frame (assarm.urdf.xacro mount_xyz)
BASE_LINK_Z = gen.BASE_LINK_HEIGHT  # F450 base_link above the model origin (config/f450.yaml)


def table_frame(hover, yaw):
    """world pose (x, y, z, yaw) of the table frame for the drone model origin at hover, heading yaw (gz)"""
    sdf = ET.parse(gen.OUT_DIR / "model.sdf").getroot()
    m = gen.vec(sdf.find(".//frame[@name='arm_mount']/pose").text)        # relative to base_link
    R = gen.rot_axis([0, 0, 1], yaw)
    base = np.array(hover) + R @ (m[:3] + [0, 0, BASE_LINK_Z])
    base_yaw = yaw + m[5]
    return [float(base[0]), float(base[1]), float(base[2] - TASK_BASE_Z), float(base_yaw)]


def to_world(T, pose):
    """pose (x y z r p y) in the table frame -> world, T = (x, y, z, yaw)"""
    R = gen.rot_axis([0, 0, 1], T[3])
    p = np.array(T[:3]) + R @ np.array(pose[:3])
    return [*p, pose[3], pose[4], pose[5] + T[3]]


def floor_markers(fcfg, footprints, tex_dir):
    """static model of textured tiles on the floor (module doc, config floor_markers_p73); footprints: [(centre xy,
    yaw, half sizes)] to keep clear of -> (model element, [(id, x, y)])"""
    m = ET.Element("model", name="floor_markers")
    ET.SubElement(m, "static").text = "true"
    link = ET.SubElement(m, "link", name="link")
    placed = []
    k = int(fcfg["id0"])
    for x in fcfg["x"]:
        for y in fcfg["y"]:
            clear = True
            for c, yaw, half in footprints:
                d = gen.rot_axis([0, 0, 1], -yaw) @ np.array([x - c[0], y - c[1], 0.0])
                if abs(d[0]) < half[0] + fcfg["margin"] + fcfg["tile"] / 2 and \
                        abs(d[1]) < half[1] + fcfg["margin"] + fcfg["tile"] / 2:
                    clear = False
            if not clear:
                continue
            if k > 49:
                raise ValueError("DICT_4X4_50: ids up to 49")
            tex = tex_dir / f"aruco_{k}.png"
            gen.aruco_texture(k, float(fcfg["tile"]), float(fcfg["marker"]), tex)
            link.append(gen.textured_tile(f"aruco_{k}", [fcfg["tile"], fcfg["tile"], 0.0005], f"file://{tex}",
                                          [x, y, 0.0005, 0, 0, 0]))
            placed.append((k, x, y))
            k += 1
    return m, placed


def table_markers(tcfg, T, tex_dir):
    """static model of textured tiles on the table top (config table_markers_servo, table frame, flat, yaw 0) ->
    (model element, [(id, x, y)])"""
    m = ET.Element("model", name="table_markers")
    ET.SubElement(m, "static").text = "true"
    ET.SubElement(m, "pose").text = gen.fmt([*T[:3], 0, 0, T[3]])
    link = ET.SubElement(m, "link", name="link")
    placed = []
    for k, x, y in tcfg["markers"]:
        tex = tex_dir / f"aruco_{k}.png"
        gen.aruco_texture(int(k), float(tcfg["tile"]), float(tcfg["marker"]), tex)
        link.append(gen.textured_tile(f"aruco_{k}", [tcfg["tile"], tcfg["tile"], 0.0005], f"file://{tex}",
                                      [x, y, 0.00025, 0, 0, 0]))
        placed.append((int(k), float(x), float(y)))
    return m, placed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor-markers", action="store_true")
    ap.add_argument("--table-markers", action="store_true", help="P7-3 servo: markers on the table top")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CFG))
    stand = yaml.safe_load(open(make_stand.CFG))["stand"]
    yaw = stand["pose"][2]
    T = table_frame(cfg["hover"], yaw)
    src = ET.parse(gen.INDI_SIM / cfg["table_demo_world"]).getroot().find("world")
    root = ET.parse(make_stand.WORLD_OUT).getroot()
    world = root.find("world")
    world.set("name", WORLD_NAME)

    # table: box from the floor to the table frame z = 0
    (x0, x1), (y0, y1) = cfg["table_extent_x"], cfg["table_extent_y"]
    c = [(x0 + x1) / 2, (y0 + y1) / 2, -T[2] / 2, 0, 0, 0]
    table = ET.SubElement(world, "model", name="table")
    ET.SubElement(table, "static").text = "true"
    ET.SubElement(table, "pose").text = gen.fmt(to_world(T, c))
    link = ET.SubElement(table, "link", name="link")
    orig = src.find("model[@name='table']/link")
    for kind in ("collision", "visual"):
        e = copy.deepcopy(orig.find(kind))
        geo = e.find("geometry")
        geo.remove(geo.find("plane"))
        ET.SubElement(ET.SubElement(geo, "box"), "size").text = gen.fmt([x1 - x0, y1 - y0, T[2]])
        link.append(e)
    # markers, ball and webcam with their original poses in the table frame
    for inc in src.findall("include"):
        e = copy.deepcopy(inc)
        e.find("pose").text = gen.fmt(to_world(T, gen.vec(e.find("pose").text)))
        world.append(e)
    for name in ("ball", "webcam"):
        e = copy.deepcopy(src.find(f"model[@name='{name}']"))
        e.find("pose").text = gen.fmt(to_world(T, gen.vec(e.find("pose").text)))
        world.append(e)
    out, name, extra = OUT, WORLD_NAME, {}
    if args.floor_markers:  # P7-3 SIM ONLY variant
        design = json.loads((gen.INDI_SIM / "gz" / "models" / "arm_stand" / "design.json").read_text())
        foot = [((stand["pose"][0], stand["pose"][1]), stand["pose"][2], (design["x_len"] / 2, design["y_out"])),
                (to_world(T, c)[:2], T[3], ((x1 - x0) / 2, (y1 - y0) / 2))]
        fm, placed = floor_markers(cfg["floor_markers_p73"], foot, gen.INDI_SIM / "gz" / "models_p73" / "floor_markers")
        world.append(fm)
        # same world name (mission.py moves the ball with /world/indi_pick_place/set_pose), own file
        out = OUT.with_name("indi_pick_place_p73.sdf")
        extra = {"floor_markers": placed, "floor_marker_size": cfg["floor_markers_p73"]["marker"]}
    if args.table_markers:  # P7-3 servo SIM ONLY variant (same world name)
        tex_dir = gen.INDI_SIM / "gz" / "models_servo" / "table_markers"
        tex_dir.mkdir(parents=True, exist_ok=True)
        tm, placed = table_markers(cfg["table_markers_servo"], T, tex_dir)
        world.append(tm)
        out = OUT.with_name("indi_pick_place_servo.sdf")
        extra = {"table_markers": placed, "table_marker_size": cfg["table_markers_servo"]["marker"]}
    ET.indent(root, "  ")
    out.write_text(f"<?xml version=\"1.0\"?>\n<!-- generated by gz/f450_arm/make_pick_world.py from {CFG.name}: "
                   f"{make_stand.WORLD_OUT.name} + the table setup of the arm project (assarm_demo.sdf) -->\n"
                   + ET.tostring(root, encoding="unicode") + "\n")
    info = {"world": name, "table_pose": [round(v, 6) for v in T], "hover": cfg["hover"], "hover_yaw": yaw,
            "table_top": round(T[2], 4), **extra}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"{out}\ntable frame (world x y z yaw): {np.round(T, 4).tolist()} (yaw {math.degrees(T[3]):.0f} deg), "
          f"table top {T[2]:.3f} m above the floor")


if __name__ == "__main__":
    main()

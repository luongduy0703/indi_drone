#!/usr/bin/env python3
"""Generate the F450 Gazebo models from config/f450.yaml (the outputs are committed, regenerate after editing it).

    python3 gz/f450/make_f450.py [--config config/f450.yaml] [--out gz/models]

Writes into gz/models:
  f450_base       frame: base_link (component mass / CoM / inertia, simple visuals, body + landing gear collisions,
                  the IMU / baro / magnetometer / navsat sensors of PX4's gz models), rotor_0..3 links and joints
  f450            f450_base + the 4 MulticopterMotorModel plugins + MotorFailurePlugin (airframe 4026_gz_f450)
  f450_base_wind  f450_base with enable_wind on base_link, f450_wind = it + motors (Phase 5 wind, indi_sim
                  server.config)
  f450_payload    f450 + an off-centre payload (Phase 5)
and prints the mass / inertia / thrust report used for the airframe parameters (CA_ROTOR*, MC_INDI_*).

Collision names follow PX4's x500_base (base_link_collision_0 body, _1 / _2 legs -y / +y, _3 / _4 skids -y / +y):
make_stand.py, gear_clearance.py and the aerial_manip_sim obstacles read them.
Rotor numbering and spin directions as PX4 quad X (CA_ROTOR0..3): 0 front right ccw, 1 rear left ccw,
2 front left cw, 3 rear right cw.
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
INDI_SIM = HERE.parents[1]
G = 9.80665

# (x sign, y sign, turning direction) of rotor_0..3 (FLU)
ROTORS = [(1, -1, "ccw"), (-1, 1, "ccw"), (1, 1, "cw"), (-1, -1, "cw")]

# sensors of PX4's x500_base (Tools/simulation/gz/models/x500_base/model.sdf), unchanged
SENSORS = """
<sensors>
  <sensor name="air_pressure_sensor" type="air_pressure">
    <gz_frame_id>base_link</gz_frame_id>
    <always_on>1</always_on>
    <update_rate>50</update_rate>
    <air_pressure><pressure><noise type="gaussian"><mean>0</mean><stddev>3</stddev></noise></pressure></air_pressure>
  </sensor>
  <sensor name="magnetometer_sensor" type="magnetometer">
    <gz_frame_id>base_link</gz_frame_id>
    <always_on>1</always_on>
    <update_rate>100</update_rate>
    <magnetometer>
      <x><noise type="gaussian"><stddev>0.0001</stddev></noise></x>
      <y><noise type="gaussian"><stddev>0.0001</stddev></noise></y>
      <z><noise type="gaussian"><stddev>0.0001</stddev></noise></z>
    </magnetometer>
  </sensor>
  <sensor name="imu_sensor" type="imu">
    <gz_frame_id>base_link</gz_frame_id>
    <always_on>1</always_on>
    <update_rate>250</update_rate>
    <imu>
      <angular_velocity>
        <x><noise type="gaussian"><mean>0.0</mean><stddev>0.0008726646</stddev></noise></x>
        <y><noise type="gaussian"><mean>0.0</mean><stddev>0.0008726646</stddev></noise></y>
        <z><noise type="gaussian"><mean>0.0</mean><stddev>0.0008726646</stddev></noise></z>
      </angular_velocity>
      <linear_acceleration>
        <x><noise type="gaussian"><mean>0.0</mean><stddev>0.00637</stddev></noise></x>
        <y><noise type="gaussian"><mean>0.0</mean><stddev>0.00637</stddev></noise></y>
        <z><noise type="gaussian"><mean>0.0</mean><stddev>0.00686</stddev></noise></z>
      </linear_acceleration>
    </imu>
  </sensor>
  <sensor name="navsat_sensor" type="navsat">
    <gz_frame_id>base_link</gz_frame_id>
    <always_on>1</always_on>
    <update_rate>30</update_rate>
  </sensor>
</sensors>
"""

COLORS = {"frame": "0.15 0.15 0.15 1", "boom": "0.75 0.1 0.1 1", "motor": "0.6 0.6 0.65 1",
          "prop": "0.1 0.1 0.1 1", "gear": "0.2 0.2 0.2 1"}


def fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def box_inertia(m, size):
    x, y, z = size
    return np.diag([m * (y * y + z * z), m * (x * x + z * z), m * (x * x + y * y)]) / 12


def composite(bodies):
    """[(mass, com, inertia about the com)] -> mass, com, inertia about the com"""
    m = sum(b[0] for b in bodies)
    com = sum(b[0] * np.asarray(b[1], float) for b in bodies) / m
    inertia = np.zeros((3, 3))
    for mi, c, ic in bodies:
        d = np.asarray(c, float) - com
        inertia += ic + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, inertia


def gear_boxes(cfg):
    """[(name, collision name, centre, rpy, size)] of the landing gear, base_link frame"""
    lg = cfg["landing_gear"]
    top = np.array(lg["leg_top"], float)
    tube = float(lg["tube"])
    z_skid = float(lg["skid_bottom_z"]) + tube / 2
    dy, dz = float(lg["skid_y"]) - top[1], top[2] - z_skid
    length, roll = float(np.hypot(dy, dz)), float(np.arctan2(dy, dz))
    out = []
    for i, s in enumerate((-1, 1)):
        c = [0.0, s * (top[1] + dy / 2), (top[2] + z_skid) / 2]
        # box z along the leg; +y leg: rolled +roll (axis top end leans inward), as x500_base
        out.append((f"leg {'-+'[i]}y", f"base_link_collision_{1 + i}", c, [s * roll, 0.0, 0.0], [tube, tube, length]))
    for i, s in enumerate((-1, 1)):
        out.append((f"skid {'-+'[i]}y", f"base_link_collision_{3 + i}", [0.0, s * float(lg["skid_y"]), z_skid],
                    [0.0, 0.0, 0.0], [float(lg["skid_length"]), tube, tube]))
    return out


def frame_bodies(cfg):
    """base_link components [(name, mass, centre, inertia about own centre)] (rotor links excluded)"""
    comp = cfg["components"]
    out = []
    c = comp["centre"]
    out.append(("centre", c["mass"], np.array(c["xyz"], float), box_inertia(c["mass"], c["box"])))
    b = comp["booms"]
    for k in range(4):
        yaw = np.pi / 4 + k * np.pi / 2
        R = rot_z(yaw)
        out.append((f"boom {k}", b["mass"], np.array([b["r"] * np.cos(yaw), b["r"] * np.sin(yaw), b["z"]]),
                    R @ box_inertia(b["mass"], b["box"]) @ R.T))
    for name in ("escs", "motors"):
        p = comp[name]
        for k in range(4):
            yaw = np.pi / 4 + k * np.pi / 2
            out.append((f"{name[:-1]} {k}", p["mass"], np.array([p["r"] * np.cos(yaw), p["r"] * np.sin(yaw), p["z"]]),
                        np.zeros((3, 3))))
    boxes = gear_boxes(cfg)
    total_len = sum(max(s) for *_, s in boxes)
    for name, _, c, rpy, size in boxes:
        m = comp["gear"]["mass"] * max(size) / total_len
        R = rot_x(rpy[0])
        out.append((name, m, np.array(c, float), R @ box_inertia(m, size) @ R.T))
    return out


def rotor_positions(cfg):
    a = float(cfg["rotors"]["radius"]) / np.sqrt(2)
    z = float(cfg["rotors"]["z"])
    return [np.array([sx * a, sy * a, z]) for sx, sy, _ in ROTORS]


def rotor_inertia(cfg):
    """prop link inertia (ixx along the blade, small; ixx + iyy = izz)"""
    izz = float(cfg["rotors"]["prop_izz"])
    ixx = float(cfg["rotors"]["prop_mass"]) * 0.02 ** 2 / 12
    return np.diag([ixx, izz - ixx, izz])


def material(parent, color):
    m = ET.SubElement(parent, "material")
    for k in ("ambient", "diffuse"):
        ET.SubElement(m, k).text = color
    ET.SubElement(m, "specular").text = "0.2 0.2 0.2 1"


def visual(link, name, pose, geom, color):
    v = ET.SubElement(link, "visual", name=name)
    ET.SubElement(v, "pose").text = fmt(pose)
    g = ET.SubElement(v, "geometry")
    if geom[0] == "box":
        ET.SubElement(ET.SubElement(g, "box"), "size").text = fmt(geom[1])
    else:
        cyl = ET.SubElement(g, "cylinder")
        ET.SubElement(cyl, "radius").text = f"{geom[1]:.6g}"
        ET.SubElement(cyl, "length").text = f"{geom[2]:.6g}"
    material(v, color)
    return v


def collision(link, name, pose, size):
    c = ET.SubElement(link, "collision", name=name)
    ET.SubElement(c, "pose").text = fmt(pose)
    ET.SubElement(ET.SubElement(c, "geometry"), "box").append(ET.Element("size"))
    c.find("geometry/box/size").text = fmt(size)
    ode = ET.SubElement(ET.SubElement(ET.SubElement(c, "surface"), "contact"), "ode")
    ET.SubElement(ode, "min_depth").text = "0.001"
    ET.SubElement(ode, "max_vel").text = "0"
    return c


def inertial(link, mass, inertia, com=None):
    i = ET.SubElement(link, "inertial")
    if com is not None:
        ET.SubElement(i, "pose").text = fmt(list(com) + [0, 0, 0])
    ET.SubElement(i, "mass").text = f"{mass:.9g}"
    it = ET.SubElement(i, "inertia")
    for k, (r, c) in (("ixx", (0, 0)), ("ixy", (0, 1)), ("ixz", (0, 2)), ("iyy", (1, 1)), ("iyz", (1, 2)),
                      ("izz", (2, 2))):
        ET.SubElement(it, k).text = f"{inertia[r, c]:.9g}"


def base_model(cfg, name, wind=False):
    sdf = ET.Element("sdf", version="1.9")
    model = ET.SubElement(sdf, "model", name=name)
    ET.SubElement(model, "pose").text = fmt([0, 0, float(cfg["base_link_height"]), 0, 0, 0])
    ET.SubElement(model, "self_collide").text = "false"
    ET.SubElement(model, "static").text = "false"
    link = ET.SubElement(model, "link", name="base_link")
    m, com, inertia = composite([(mi, c, ic) for _, mi, c, ic in frame_bodies(cfg)])
    inertial(link, m, inertia, com)
    ET.SubElement(link, "gravity").text = "true"
    ET.SubElement(link, "velocity_decay")
    if wind:
        ET.SubElement(link, "enable_wind").text = "true"
    body = cfg["body"]
    visual(link, "body_visual", list(body["xyz"]) + [0, 0, 0], ("box", body["size"]), COLORS["frame"])
    b = cfg["components"]["booms"]
    for k in range(4):
        yaw = np.pi / 4 + k * np.pi / 2
        visual(link, f"boom_{k}_visual", [b["r"] * np.cos(yaw), b["r"] * np.sin(yaw), b["z"], 0, 0, yaw],
               ("box", b["box"]), COLORS["boom"])
    for k, p in enumerate(rotor_positions(cfg)):
        visual(link, f"motor_{k}_visual", [p[0], p[1], (p[2] + b["z"]) / 2, 0, 0, 0],
               ("cyl", 0.014, p[2] - b["z"]), COLORS["motor"])
    collision(link, "base_link_collision_0", list(body["xyz"]) + [0, 0, 0], body["size"])
    for nm, cname, c, rpy, size in gear_boxes(cfg):
        visual(link, cname.replace("collision", "visual"), list(c) + rpy, ("box", size), COLORS["gear"])
        collision(link, cname, list(c) + rpy, size)
    for s in ET.fromstring(SENSORS):
        link.append(s)
    r = float(cfg["rotors"]["prop_radius"])
    for k, p in enumerate(rotor_positions(cfg)):
        rl = ET.SubElement(model, "link", name=f"rotor_{k}")
        ET.SubElement(rl, "gravity").text = "true"
        ET.SubElement(rl, "self_collide").text = "false"
        ET.SubElement(rl, "velocity_decay")
        ET.SubElement(rl, "pose").text = fmt(list(p) + [0, 0, 0])
        inertial(rl, float(cfg["rotors"]["prop_mass"]), rotor_inertia(cfg))
        visual(rl, f"rotor_{k}_visual", [0, 0, 0, 0, 0, 0], ("box", [2 * r, 0.02, 0.003]), COLORS["prop"])
        c = ET.SubElement(rl, "collision", name=f"rotor_{k}_collision")
        ET.SubElement(c, "pose").text = "0 0 0 0 0 0"
        ET.SubElement(ET.SubElement(ET.SubElement(c, "geometry"), "box"), "size").text = fmt([2 * r, 0.02, 0.001])
        j = ET.SubElement(model, "joint", name=f"rotor_{k}_joint", type="revolute")
        ET.SubElement(j, "parent").text = "base_link"
        ET.SubElement(j, "child").text = f"rotor_{k}"
        ax = ET.SubElement(j, "axis")
        ET.SubElement(ax, "xyz").text = "0 0 1"
        lim = ET.SubElement(ax, "limit")
        ET.SubElement(lim, "lower").text = "-1e+16"
        ET.SubElement(lim, "upper").text = "1e+16"
    return sdf


def motor_plugins(cfg):
    """the 4 MulticopterMotorModel plugins and the MotorFailure plugin (f450, f450_wind, f450_payload, f450_arm)"""
    mc = cfg["motor"]
    out = []
    for k, (_, _, turn) in enumerate(ROTORS):
        p = ET.Element("plugin", filename="gz-sim-multicopter-motor-model-system",
                       name="gz::sim::systems::MulticopterMotorModel")
        for tag, val in (("jointName", f"rotor_{k}_joint"), ("linkName", f"rotor_{k}"), ("turningDirection", turn),
                         ("timeConstantUp", mc["time_constant_up"]), ("timeConstantDown", mc["time_constant_down"]),
                         ("maxRotVelocity", mc["w_max"]), ("motorConstant", mc["motor_constant"]),
                         ("momentConstant", mc["moment_constant"]), ("commandSubTopic", "command/motor_speed"),
                         ("motorNumber", k), ("rotorDragCoefficient", mc["rotor_drag_coefficient"]),
                         ("rollingMomentCoefficient", mc["rolling_moment_coefficient"]),
                         ("rotorVelocitySlowdownSim", 10), ("motorType", "velocity")):
            ET.SubElement(p, tag).text = f"{val:.6g}" if isinstance(val, float) else str(val)
        out.append(p)
    out.append(ET.Element("plugin", filename="MotorFailurePlugin", name="gz::sim::systems::MotorFailureSystem"))
    return out


def vehicle_model(cfg, name, base, payload=False):
    sdf = ET.Element("sdf", version="1.9")
    model = ET.SubElement(sdf, "model", name=name)
    inc = ET.SubElement(model, "include", merge="true")
    ET.SubElement(inc, "uri").text = f"model://{base}"
    for p in motor_plugins(cfg):
        model.append(p)
    if payload:
        pc = cfg["payload"]
        link = ET.SubElement(model, "link", name="payload")
        ET.SubElement(link, "pose").text = fmt(list(pc["xyz"]) + [0, 0, 0])
        inertial(link, pc["mass"], box_inertia(pc["mass"], [pc["size"]] * 3))
        visual(link, "payload_visual", [0] * 6, ("box", [pc["size"]] * 3), "0.8 0.5 0.1 1")
        j = ET.SubElement(model, "joint", name="payload_joint", type="fixed")
        ET.SubElement(j, "parent").text = "base_link"
        ET.SubElement(j, "child").text = "payload"
    return sdf


def write(out, name, sdf, description):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    ET.indent(sdf)
    (d / "model.sdf").write_text("<?xml version='1.0'?>\n<!-- GENERATED by indi_sim/gz/f450/make_f450.py from "
                                 "config/f450.yaml, do not edit. -->\n" + ET.tostring(sdf, encoding="unicode") + "\n")
    (d / "model.config").write_text(
        f"<?xml version='1.0'?>\n<model>\n  <name>{name}</name>\n  <version>1.0</version>\n"
        f"  <sdf version='1.9'>model.sdf</sdf>\n  <description>{description} (indi_sim, generated)</description>\n"
        "</model>\n")


def report(cfg):
    m_b, com, i_b = composite([(mi, c, ic) for _, mi, c, ic in frame_bodies(cfg)])
    rot = [(float(cfg["rotors"]["prop_mass"]), p, rotor_inertia(cfg)) for p in rotor_positions(cfg)]
    m, c, inertia = composite([(m_b, com, i_b)] + rot)
    mc = cfg["motor"]
    kf, w_min, w_max = float(mc["motor_constant"]), float(mc["w_min"]), float(mc["w_max"])
    a = float(cfg["rotors"]["radius"]) / np.sqrt(2)
    t_h = m * G / 4
    w_h = np.sqrt(t_h / kf)
    t_max = kf * w_max ** 2
    lg = cfg["landing_gear"]
    print(f"F450 frame (no arm): mass {m:.3f} kg (base_link {m_b:.3f} + rotors), CoM {np.round(c, 4).tolist()} m, "
          f"J diag {np.round(np.diag(inertia), 5).tolist()} kg m^2 (off-diagonal max {np.abs(inertia - np.diag(np.diag(inertia))).max():.1e})")
    print(f"rotors at +-{a:.4f} m (CA_ROTOR*_PX/PY), z {cfg['rotors']['z']}; prop izz {cfg['rotors']['prop_izz']}")
    print(f"motors: KF {kf:.3g}, w {w_min:.0f}..{w_max:.0f} rad/s, T_max/rotor {t_max:.2f} N, T/W {4 * t_max / (m * G):.2f}; "
          f"hover {t_h:.2f} N/rotor, w {w_h:.0f} rad/s, u = {(w_h - w_min) / (w_max - w_min):.3f}")
    print(f"landing gear: skids |y| {lg['skid_y']}, bottom z {lg['skid_bottom_z']} (base_link), "
          f"{float(cfg['base_link_height']) + float(lg['skid_bottom_z']):.3f} above the model origin")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(INDI_SIM / "config" / "f450.yaml"))
    ap.add_argument("--out", default=str(INDI_SIM / "gz" / "models"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = Path(args.out)
    write(out, "f450_base", base_model(cfg, "f450_base"), "F450 frame without motors")
    write(out, "f450_base_wind", base_model(cfg, "f450_base_wind", wind=True), "F450 frame, wind enabled")
    write(out, "f450", vehicle_model(cfg, "f450", "f450_base"), "F450 quadrotor")
    write(out, "f450_wind", vehicle_model(cfg, "f450_wind", "f450_base_wind"), "F450 quadrotor, wind enabled")
    write(out, "f450_payload", vehicle_model(cfg, "f450_payload", "f450_base", payload=True),
          "F450 quadrotor with an off-centre payload")
    report(cfg)


if __name__ == "__main__":
    main()

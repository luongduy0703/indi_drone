#!/usr/bin/env python3
"""Generate the f450_arm Gazebo model: F450 (gz/models/f450_base) + assarm hanging under the body.

    python3 gz/f450_arm/make_f450_arm.py [--config config/f450_arm.yaml] [--out gz/models/f450_arm]
                                         [--gear-ext 0.155 --out gz/models_lg/f450_arm]

--perception (P7-3, SIM ONLY study variant, config perception_p73; use --out gz/models_p73/f450_arm): the downward
cameras of the mount sweep (one camera sensor per mount / orientation, image topics /p73/<name>/image), an LD06-like
2D lidar (gpu_lidar, scan plane body x-z, /p73/<lidar>/scan) and an ArUco marker on the top face of the gripper
plate (texture in the model). Camera links weigh 1 g each (one real camera), the lidar its datasheet mass.
--perception servo (P7-3 round 3, config perception_servo, --out gz/models_servo/f450_arm): the approved camera
mount only (1280x720, datasheet FOV 102 x 67 deg through the gz lens projection fx / fy), the LD06-like lidar with
noise in the sim, gripper markers A / B (the visual servoing runs).

--gear-ext (m, default config landing_gear.extension = 0; P7-1 decision 2026-10-28): longer landing gear variant. The
arm at home may hang below the F450 skids, so a landing off the stand rests on the arm. The variant adds, on each side,
a vertical post under the skid (x 0, y = f450.yaml landing_gear.skid_y) and a skid ext lower (same footprint as the F450
skid, so it still fits the stand), carbon tube boxes (landing_gear.tube, landing_gear.linear_density); the f450_base
skids stay. Same model name f450_arm (all node / topic names unchanged): give it its own models
directory (PX4_GZ_MODELS). The variant also writes f450_obstacles.yaml (aerial_manip_sim config + the new boxes, for
the planner gear check) and reports the extra mass, inertia, the arm-to-skid margin and the static tip-over angles.

The arm comes from aerial_manip_ws/src/arm_description (copy of CoVip's assarm_description, the only arm URDF source
since 2026-11-09; before: the old arm project's assarm_description, tag pre-covip-integration).
The output (model, URDF, meshes copied from arm_description) is generated, not in git; PX4 spawns it with
PX4_GZ_MODELS=indi_sim/gz/models (used by px4-rc.gzsim when Gazebo is already running).

Steps:
  1. xacro of the original assarm.xacro + the drone ros2_control copy (assarm_f450.*.xacro), home pose as
     initial positions; base_link renamed to arm_base_link (the F450 has a base_link).
  2. collisions (sim policy, unchanged by the CoVip switch): the CoVip mesh collisions are dropped; the fingers get
     the pad boxes of the pre-CoVip URDF (FINGER_BOXES, the ArmModel tool point is defined on them), the gripper
     pivot arms none (inside the gripper envelope, no collide_bitmask bit left), every other link a box = bounding
     box of its visual mesh. Masses and inertias are not touched.
  3. URDF -> SDF with `gz sdf -p` (fixed joints lumped, mimic tags dropped: gz_ros2_control drives the mimic
     joints like in the original Fortress setup). A contact sensor on every arm collision, all on one topic.
  4. model.sdf: f450_base (merge include, unchanged), mounting bracket, arm links posed relative to the
     arm_mount frame, the 4 F450 motor plugins (gz/f450/make_f450.py, config/f450.yaml), gz_ros2_control, and the
     downward optical flow camera + distance sensor of PX4's optical_flow / x500_flow models (only the sensor
     elements are copied, own pose / mass).
  5. arm_f450.urdf (for robot_state_publisher / gz_ros2_control, meshes as file://), mass / CoM / inertia
     report (f450_arm_inertia.md) for the configured poses.
"""

import argparse
import copy
import os
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
INDI_SIM = HERE.parents[1]
sys.path.insert(0, str(INDI_SIM / "gz" / "f450"))
import make_f450 as frame  # noqa: E402

FRAME_CFG = yaml.safe_load(open(INDI_SIM / "config" / "f450.yaml"))  # the F450 frame (make_f450.py)
PX4 = Path.home() / "INDI_drone" / "PX4-Autopilot"
GZ_MODELS = PX4 / "Tools" / "simulation" / "gz" / "models"  # PX4 originals (read only): flow / lidar sensor sources
CONTACT_TOPIC = "/f450_arm/arm_contacts"  # read by contact_monitor.py
GEAR_CONTACT_TOPIC = "/f450_arm/gear_contacts"  # landing gear extension (--gear-ext), P7-1 gear touch test
OUT_DIR = INDI_SIM / "gz" / "models" / "f450_arm"  # generated, not in git (PX4_GZ_MODELS=indi_sim/gz/models)
G = 9.80665
# finger collision boxes of the pre-CoVip assarm.xacro (link frame; aerial_manip_sim assarm_task kinematics
# _FINGER_PAD is the pad point on them): [xyz centre], [size]
FINGER_BOXES = {"Gripper_Left_1": ([0.0035, 0.0032, -0.0288], [0.0210, 0.0180, 0.0715]),
                "Gripper_Right_1": ([-0.0035, 0.0032, -0.0288], [0.0210, 0.0180, 0.0715])}
NO_COLLISION = ("Pivot_Arm_Left_1", "Pivot_Arm_Right_1")  # gripper parallelogram links (CoVip URDF)
GZ_TYPE = "gz_type_attr"  # stand-in for the gz:type attribute of custom sensors (flow_rangefinder_links)


def vec(s):
    return np.array([float(v) for v in s.split()])


def fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def rot_axis(axis, q):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def rpy_matrix(rpy):
    r, p, y = rpy
    return rot_axis([0, 0, 1], y) @ rot_axis([0, 1, 0], p) @ rot_axis([1, 0, 0], r)


def stl_points(path):
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    if len(data) == 84 + 50 * n:
        arr = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
        return arr["v"].reshape(-1, 3).astype(float)
    return np.array([list(map(float, l.split()[1:4])) for l in data.decode(errors="ignore").splitlines()
                     if l.strip().startswith("vertex")])


# ---------------------------------------------------------------------------------------------- URDF
def expand_xacro(cfg, desc_dir):
    home = cfg["arm"]["home"]
    args = [f"description_dir:={desc_dir}",
            f"q1:={home['Revolute_Joint_1']}", f"q2:={home['Revolute_Joint_2']}",
            f"q3:={home['Revolute_Joint_3']}", f"q4:={home['Revolute_Joint_4']}",
            f"q_gripper:={home['Revolute_Joint_Active']}"]
    # assarm.xacro includes $(find arm_description)/urdf/materials.xacro: the package must be found (colcon build of
    # aerial_manip_ws, description_dir = aerial_manip_ws/src/arm_description)
    ws_install = desc_dir.parents[1] / "install"
    cmd = (f"source /opt/ros/humble/setup.bash && source {ws_install}/setup.bash && "
           f"xacro {HERE / 'assarm_f450.urdf.xacro'} " + " ".join(args))
    return subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, text=True).stdout


def rename_link(root, old, new):
    for l in root.findall("link"):
        if l.get("name") == old:
            l.set("name", new)
    for j in root.findall("joint"):
        for tag in ("parent", "child"):
            e = j.find(tag)
            if e.get("link") == old:
                e.set("link", new)


def set_collisions(root):
    """sim collision policy (module doc step 2): drop the URDF collisions, finger pad boxes on the fingers"""
    for l in root.findall("link"):
        for c in l.findall("collision"):
            l.remove(c)
        if l.get("name") in FINGER_BOXES:
            xyz, size = FINGER_BOXES[l.get("name")]
            c = ET.SubElement(l, "collision")
            ET.SubElement(c, "origin", xyz=fmt(xyz), rpy="0 0 0")
            ET.SubElement(ET.SubElement(c, "geometry"), "box", size=fmt(size))


def add_collisions(root, mesh_dir):
    """box collision = bounding box of the visual mesh, for links without a collision (except NO_COLLISION)"""
    added = []
    for l in root.findall("link"):
        if l.find("collision") is not None or l.get("name") in NO_COLLISION:
            continue
        v = l.find("visual")
        if v is None:
            continue
        m = v.find("geometry/mesh")
        scale = vec(m.get("scale", "1 1 1"))
        pts = stl_points(mesh_dir / m.get("filename").split("/")[-1]) * scale
        o = v.find("origin")
        R = rpy_matrix(vec(o.get("rpy", "0 0 0"))) if o is not None else np.eye(3)
        t = vec(o.get("xyz", "0 0 0")) if o is not None else np.zeros(3)
        pts = pts @ R.T + t
        lo, hi = pts.min(0), pts.max(0)
        size = np.maximum(hi - lo, 0.002)
        c = ET.SubElement(l, "collision", name=f"{l.get('name')}_box")
        ET.SubElement(c, "origin", xyz=fmt((lo + hi) / 2), rpy="0 0 0")
        g = ET.SubElement(c, "geometry")
        ET.SubElement(g, "box", size=fmt(size))
        added.append((l.get("name"), size))
    return added


def set_mesh_uris(root, prefix):
    for m in root.iter("mesh"):
        m.set("filename", prefix + m.get("filename").split("/")[-1])


# ------------------------------------------------------------------------------------------ geometry
class ArmFK:
    """forward kinematics of the URDF tree (link frames, inertials, visual meshes)"""

    def __init__(self, root, mesh_dir, base):
        self.links = {l.get("name"): l for l in root.findall("link")}
        self.children = {}
        for j in root.findall("joint"):
            self.children.setdefault(j.find("parent").get("link"), []).append(j)
        self.mesh_dir = mesh_dir
        self.base = base
        self.meshes = {}

    def frames(self, q):
        T = {self.base: (np.eye(3), np.zeros(3))}
        stack = [self.base]
        while stack:
            p = stack.pop()
            R0, t0 = T[p]
            for j in self.children.get(p, []):
                o = j.find("origin")
                t = t0 + R0 @ vec(o.get("xyz", "0 0 0"))
                R = R0 @ rpy_matrix(vec(o.get("rpy", "0 0 0")))
                if j.get("type") == "revolute":
                    mim = j.find("mimic")
                    qq = q.get(mim.get("joint"), 0.0) * float(mim.get("multiplier", 1)) if mim is not None \
                        else q.get(j.get("name"), 0.0)
                    R = R @ rot_axis(vec(j.find("axis").get("xyz")), qq)
                c = j.find("child").get("link")
                T[c] = (R, t)
                stack.append(c)
        return T

    def bodies(self, q):
        """[(mass, com, inertia about the com)] in the arm base frame"""
        out = []
        for name, (R, t) in self.frames(q).items():
            i = self.links[name].find("inertial")
            if i is None:
                continue
            o = i.find("origin")
            c = t + R @ vec(o.get("xyz", "0 0 0"))
            Ro = R @ rpy_matrix(vec(o.get("rpy", "0 0 0")))
            a = i.find("inertia").attrib
            I = np.array([[float(a["ixx"]), float(a["ixy"]), float(a["ixz"])],
                          [float(a["ixy"]), float(a["iyy"]), float(a["iyz"])],
                          [float(a["ixz"]), float(a["iyz"]), float(a["izz"])]])
            out.append((float(i.find("mass").get("value")), c, Ro @ I @ Ro.T))
        return out

    def mesh_points(self, q):
        pts = []
        for name, (R, t) in self.frames(q).items():
            v = self.links[name].find("visual")
            if v is None:
                continue
            m = v.find("geometry/mesh")
            f = m.get("filename").split("/")[-1]
            if f not in self.meshes:
                self.meshes[f] = stl_points(self.mesh_dir / f) * vec(m.get("scale", "1 1 1"))
            o = v.find("origin")
            pts.append(t + R @ vec(o.get("xyz", "0 0 0")) + self.meshes[f] @ R.T)
        return np.vstack(pts)

    def joint_point(self, name, q=None):
        for c, (R, t) in self.frames(q or {}).items():
            j = next((j for js in self.children.values() for j in js if j.find("child").get("link") == c), None)
            if j is not None and j.get("name") == name:
                return t
        raise KeyError(name)


def composite(bodies):
    m = sum(b[0] for b in bodies)
    com = sum(b[0] * b[1] for b in bodies) / m
    I = np.zeros((3, 3))
    for mi, c, Ic in bodies:
        d = c - com
        I += Ic + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, I


def frame_bodies():
    """F450 (f450_base) bodies in the base_link frame: base_link components and the rotor links (rotor inertia
    averaged over the blade angle)"""
    out = [(m, c, i) for _, m, c, i in frame.frame_bodies(FRAME_CFG)]
    ir = frame.rotor_inertia(FRAME_CFG)
    ir[0, 0] = ir[1, 1] = (ir[0, 0] + ir[1, 1]) / 2
    out += [(float(FRAME_CFG["rotors"]["prop_mass"]), p, ir) for p in frame.rotor_positions(FRAME_CFG)]
    return out


def body_bottom_z():
    """bottom of the F450 body box (base_link z), where the arm bracket mounts"""
    b = FRAME_CFG["body"]
    return float(b["xyz"][2]) - float(b["size"][2]) / 2


def set_collide_bitmask(collision, mask):
    """<surface><contact><collide_bitmask> (self collision filter, see main)"""
    surf = collision.find("surface")
    if surf is None:
        surf = ET.SubElement(collision, "surface")
    con = surf.find("contact")
    if con is None:
        con = ET.SubElement(surf, "contact")
    ET.SubElement(con, "collide_bitmask").text = f"{mask:#06x}"


def prepare_arm_link(l):
    """gz sdf -p poses child links relative to their joint frame: only the root link (model frame) is moved"""
    p = l.find("pose")
    if p is None:
        p = ET.Element("pose")
        p.text = "0 0 0 0 0 0"
        l.insert(0, p)
    if p.get("relative_to", "__model__") == "__model__":
        p.attrib = {"relative_to": "arm_mount"}


def box_inertia(m, size):
    x, y, z = size
    return np.diag([m * (y * y + z * z), m * (x * x + z * z), m * (x * x + y * y)]) / 12


# ------------------------------------------------------------------------------------------- SDF
def urdf_to_sdf(urdf_text, tmp):
    p = tmp / "arm_model_uri.urdf"
    p.write_text(urdf_text)
    out = subprocess.run(["gz", "sdf", "-p", str(p)], check=True, capture_output=True, text=True).stdout
    return ET.fromstring(out).find("model")


def flow_rangefinder_links(scfg):
    """flow_link (flow camera + optical_flow sensor of PX4 model://optical_flow) and lidar_sensor_link (downward
    gpu_lidar of PX4 x500_flow), at scfg["xyz"] in base_link. The link and sensor names are the ones gz_bridge
    subscribes to (.../link/flow_link/sensor/optical_flow/optical_flow, .../link/lidar_sensor_link/sensor/lidar/scan).
    The sensor elements are copied unchanged; the visuals are dropped, mass scfg["mass"] split 90 / 10."""
    xyz = [float(v) for v in scfg["xyz"]]
    m = float(scfg["mass"])
    # gz:type="optical_flow" has no namespace declaration: renamed for ElementTree, restored when writing (GZ_TYPE)
    flow_src = ET.fromstring((GZ_MODELS / "optical_flow" / "model.sdf").read_text().replace("gz:type=", GZ_TYPE + "=")
                             ).find("model/link")
    lidar_src = next(l for l in ET.parse(GZ_MODELS / "x500_flow" / "model.sdf").getroot().iter("link")
                     if l.get("name") == "lidar_sensor_link")
    out = []
    # gpu_lidar: the ray is the link x axis, pitched down (pose as in x500_flow, z of the sensor plane added)
    for name, src, rpy, mi in (("flow_link", flow_src, [0, 0, 0], 0.9 * m),
                               ("lidar_sensor_link", lidar_src, [0, 1.57, 0], 0.1 * m)):
        link = ET.Element("link", name=name)
        ET.SubElement(link, "pose", relative_to="base_link").text = fmt(xyz + rpy)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass").text = f"{mi:.6g}"
        it = ET.SubElement(inertial, "inertia")
        for k in ("ixx", "iyy", "izz"):
            ET.SubElement(it, k).text = "1e-06"
        for sen in src.findall("sensor"):
            link.append(copy.deepcopy(sen))
        j = ET.Element("joint", name=f"{name}_joint", type="fixed")
        ET.SubElement(j, "parent").text = "base_link"
        ET.SubElement(j, "child").text = name
        out += [link, j]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(INDI_SIM / "config" / "f450_arm.yaml"))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--gear-ext", type=float, help="landing gear extension [m] (default: config landing_gear)")
    ap.add_argument("--perception", nargs="?", const="p73", choices=("p73", "servo"),
                    help="P7-3 cameras, lidar, gripper marker (SIM ONLY): p73 study (default, config perception_p73) "
                         "or servo (the approved mount, config perception_servo)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    lg = dict(cfg.get("landing_gear") or {})
    if args.gear_ext is not None:
        lg["extension"] = args.gear_ext
    ext = float(lg.get("extension", 0.0))
    desc_dir = Path(os.path.expanduser(cfg["arm"]["description_dir"]))
    out = Path(args.out)
    tmp = out / ".gen"
    shutil.rmtree(out, ignore_errors=True)
    (out / "meshes").mkdir(parents=True)
    tmp.mkdir()
    for f in (desc_dir / "meshes").glob("*.stl"):
        shutil.copy(f, out / "meshes" / f.name)
    shutil.copy(HERE / "controllers.yaml", out / "controllers.yaml")

    # 1-2. URDF copy
    root = ET.fromstring(expand_xacro(cfg, desc_dir))
    base = cfg["arm"]["base_link_name"]
    rename_link(root, "base_link", base)
    for lim in root.iter("limit"):  # arm joint speed (config arm.joint_velocity_limit, P7-0)
        if lim.get("velocity") is not None:
            lim.set("velocity", f"{float(cfg['arm']['joint_velocity_limit']):g}")
    set_collisions(root)
    added = add_collisions(root, desc_dir / "meshes")
    fk = ArmFK(root, desc_dir / "meshes", base)

    # mount: arm base frame (arm_mount) in the F450 base_link frame
    mcfg = cfg["mount"]
    yaw = float(mcfg["yaw"])
    R_m = rot_axis([0, 0, 1], yaw)
    base_pts = fk.mesh_points({})
    plate = stl_points(desc_dir / "meshes" / "base_link.stl") * 0.001  # mounting plate (base_link visual, origin 0)
    plate_top = plate[:, 2].max()
    j1 = fk.joint_point("Revolute_Joint_1")
    body_bottom = body_bottom_z()
    t_br = float(mcfg["bracket_thickness"])
    xy = np.array(mcfg["j1_offset_xy"], float) - (R_m @ np.array([j1[0], j1[1], 0.0]))[:2]
    mount_t = np.array([xy[0], xy[1], body_bottom - t_br - plate_top])

    # 3. SDF of the arm
    urdf_model = copy.deepcopy(root)
    set_mesh_uris(urdf_model, "model://f450_arm/meshes/")
    arm_sdf = urdf_to_sdf(ET.tostring(urdf_model, encoding="unicode"), tmp)
    for j in arm_sdf.iter("joint"):
        ax = j.find("axis")
        if ax is not None and ax.find("mimic") is not None:
            ax.remove(ax.find("mimic"))
    # contact sensors: one per arm collision (after the fixed joint lumping), all on one topic
    n_sensors = 0
    for l in arm_sdf.findall("link"):
        for c in l.findall("collision"):
            sen = ET.SubElement(l, "sensor", name=f"{c.get('name')}_contact", type="contact")
            con = ET.SubElement(sen, "contact")
            ET.SubElement(con, "collision").text = c.get("name")
            ET.SubElement(con, "topic").text = CONTACT_TOPIC  # sensor/topic is ignored for contact sensors
            ET.SubElement(sen, "always_on").text = "true"
            ET.SubElement(sen, "update_rate").text = "250"
            n_sensors += 1

    # 4. model.sdf
    sdf = ET.Element("sdf", version="1.9")
    model = ET.SubElement(sdf, "model", name="f450_arm")
    # self collision (Phase 6 B decision 2), arm against the drone only (landing gear, body, rotors). dartsim skips
    # links joined by a joint and otherwise collides two collisions if their collide_bitmask share a bit: every arm
    # link gets its own bit (no arm-arm contacts: the gripper gears mesh, Servo5 / Idle gear boxes overlap), the F450
    # parts keep the default, the bracket 0x1 (it touches the arm base plate by construction).
    # The default collide_bitmask of a collision without <surface><contact> is 0xFF in sdformat 14 (sdf::Contact; the
    # spec text says 65535), so the world objects and the F450 parts only have bits 0-7: an arm link with a higher bit
    # collides with nothing (P7-0: Servo5_Pinion_Gear_1 0x100 and Gripper_Right_1 0x200 never touched the ball, the
    # table or the drone in Phase 6 B round 3 - Part C, the right finger closed through the ball). Arm links use bits
    # 1-7; the links after them share bit 0 with the bracket, allowed only for a link joined by a joint to the one
    # before it (dartsim never checks those against each other) - the gripper's right side, Servo5_Pinion_Gear_1 ->
    # Gripper_Right_1 (Revolute_Joint_8).
    ET.SubElement(model, "self_collide").text = "true"
    inc = ET.SubElement(model, "include", merge="true")
    ET.SubElement(inc, "uri").text = "model://f450_base"
    fr = ET.SubElement(model, "frame", name="arm_mount", attached_to="base_link")
    ET.SubElement(fr, "pose", relative_to="base_link").text = fmt(list(mount_t) + [0, 0, yaw])
    # bracket
    m_br = float(mcfg["bracket_mass"])
    size_br = list(mcfg["bracket_size_xy"]) + [max(t_br, 0.002)]
    br_c = np.array([mount_t[0] + (R_m @ np.array([j1[0], j1[1], 0]))[0],
                     mount_t[1] + (R_m @ np.array([j1[0], j1[1], 0]))[1], body_bottom - size_br[2] / 2])
    link = ET.SubElement(model, "link", name="arm_mount_bracket")
    ET.SubElement(link, "pose", relative_to="base_link").text = fmt(list(br_c) + [0, 0, 0])
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass").text = f"{m_br:.6g}"
    Ib = box_inertia(m_br, size_br)
    it = ET.SubElement(inertial, "inertia")
    for k, v in (("ixx", Ib[0, 0]), ("ixy", 0), ("ixz", 0), ("iyy", Ib[1, 1]), ("iyz", 0), ("izz", Ib[2, 2])):
        ET.SubElement(it, k).text = f"{v:.6g}"
    for kind in ("visual", "collision"):
        e = ET.SubElement(link, kind, name=f"arm_mount_bracket_{kind}")
        ET.SubElement(ET.SubElement(e, "geometry"), "box").append(ET.Element("size"))
        e.find("geometry/box/size").text = fmt(size_br)
        if kind == "collision":
            set_collide_bitmask(e, 0x1)
    j = ET.SubElement(model, "joint", name="arm_mount_bracket_joint", type="fixed")
    ET.SubElement(j, "parent").text = "base_link"
    ET.SubElement(j, "child").text = "arm_mount_bracket"
    # arm links / joints
    shared = []  # arm links on bit 0 (with the bracket)
    for l in arm_sdf.findall("link"):  # links without a collision (NO_COLLISION) need no bit
        if l.find("collision") is None:
            prepare_arm_link(l)
            model.append(l)
    for bit, l in enumerate((l for l in arm_sdf.findall("link") if l.find("collision") is not None), start=1):
        if bit > 7:
            shared.append(l.get("name"))
        for c in l.findall("collision"):
            set_collide_bitmask(c, 1 << bit if bit <= 7 else 0x1)
        prepare_arm_link(l)
        model.append(l)
    pairs = {(j.find("parent").text, j.find("child").text) for j in arm_sdf.findall("joint")}
    if len(shared) > 2 or (len(shared) == 2 and tuple(shared) not in pairs):
        raise RuntimeError(f"arm links {shared} cannot share collide_bitmask bit 0 (8 bits only, see above)")
    for jt in arm_sdf.findall("joint"):
        model.append(jt)
    j = ET.SubElement(model, "joint", name="arm_mount_joint", type="fixed")
    ET.SubElement(j, "parent").text = "base_link"
    ET.SubElement(j, "child").text = base
    # downward optical flow + distance sensor (Phase 6 B round 4: indoor navigation without GPS, airframe 4022)
    if cfg.get("flow_rangefinder"):
        for e in flow_rangefinder_links(cfg["flow_rangefinder"]):
            model.append(e)
    if args.perception:
        for e in perception_elements(cfg[f"perception_{args.perception}"], fk, model, out):
            model.append(e)
    gear = gear_extension_boxes(lg) if ext > 0 else []
    if gear:
        model.append(gear_extension_link(gear))
        j = ET.SubElement(model, "joint", name="gear_extension_joint", type="fixed")
        ET.SubElement(j, "parent").text = "base_link"
        ET.SubElement(j, "child").text = "gear_extension"
        write_obstacles(gear, out)
    for p in frame.motor_plugins(FRAME_CFG):
        model.append(p)
    pl = ET.SubElement(model, "plugin", filename="gz_ros2_control-system",
                       name="gz_ros2_control::GazeboSimROS2ControlPlugin")
    ET.SubElement(pl, "parameters").text = str((out / "controllers.yaml").resolve())
    ET.SubElement(pl, "robot_param_node").text = "robot_state_publisher"
    ET.indent(sdf)
    header = ("<?xml version='1.0'?>\n<!-- GENERATED by indi_sim/gz/f450_arm/make_f450_arm.py from "
              "config/f450_arm.yaml, do not edit.\n     F450 + assarm (copies). gz_ros2_control needs "
              "robot_state_publisher with arm_f450.urdf (the plugin waits for it). -->\n")
    # gz prefix declared (sdformat custom attribute convention) so that ElementTree readers of the model parse it
    text = ET.tostring(sdf, encoding="unicode").replace(GZ_TYPE + "=", "gz:type=")
    text = text.replace('<sdf version="1.9">', '<sdf version="1.9" xmlns:gz="http://gazebosim.org/schema">', 1)
    (out / "model.sdf").write_text(header + text + "\n")
    (out / "model.config").write_text(
        "<?xml version='1.0'?>\n<model>\n  <name>f450_arm</name>\n  <version>1.0</version>\n"
        "  <sdf version='1.9'>model.sdf</sdf>\n  <description>F450 with the assarm manipulator under the body "
        "(indi_sim, generated)</description>\n</model>\n")

    # 5. URDF for robot_state_publisher / gz_ros2_control, meshes from the model directory
    rsp = copy.deepcopy(root)
    set_mesh_uris(rsp, f"file://{(out / 'meshes').resolve()}/")
    ET.indent(rsp)
    (out / "arm_f450.urdf").write_text("<?xml version='1.0'?>\n<!-- GENERATED by make_f450_arm.py -->\n"
                                       + ET.tostring(rsp, encoding="unicode") + "\n")
    shutil.rmtree(tmp)
    report(cfg, fk, mount_t, R_m, m_br, br_c, Ib, body_bottom, added, out, gear)


# ------------------------------------------------------------------------------------------- P7-3 perception
def rpy_of(R):
    """roll, pitch, yaw (sdf convention, R = Rz Ry Rx) of a rotation matrix (pitch +-90 deg: roll 0)"""
    pitch = float(np.arcsin(-np.clip(R[2, 0], -1, 1)))
    if abs(R[2, 0]) > 1 - 1e-9:
        return [0.0, pitch, float(np.arctan2(-R[0, 1], R[1, 1]))]
    return [float(np.arctan2(R[2, 1], R[2, 2])), pitch, float(np.arctan2(R[1, 0], R[0, 0]))]


def aruco_texture(marker_id, tile, marker, path, px=400):
    """DICT_4X4_50 marker, white border up to `tile` (as the arm project's generate_aruco_models.py)"""
    import cv2
    img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, px)
    b = int(round(px * (tile - marker) / marker / 2))
    img = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))


def textured_tile(name, size, texture_uri, pose):
    v = ET.Element("visual", name=name)
    ET.SubElement(v, "pose").text = fmt(pose)
    ET.SubElement(ET.SubElement(ET.SubElement(v, "geometry"), "box"), "size").text = fmt(size)
    mat = ET.SubElement(v, "material")
    ET.SubElement(mat, "diffuse").text = "1 1 1 1"
    ET.SubElement(mat, "specular").text = "0 0 0 1"
    metal = ET.SubElement(ET.SubElement(mat, "pbr"), "metal")
    ET.SubElement(metal, "albedo_map").text = texture_uri
    ET.SubElement(metal, "roughness").text = "1.0"
    ET.SubElement(metal, "metalness").text = "0.0"
    return v


def sensor_link(name, xyz, R, mass, sensor):
    link = ET.Element("link", name=f"{name}_link")
    ET.SubElement(link, "pose", relative_to="base_link").text = fmt(list(xyz) + rpy_of(R))
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass").text = f"{mass:.6g}"
    it = ET.SubElement(inertial, "inertia")
    for k in ("ixx", "iyy", "izz"):
        ET.SubElement(it, k).text = "1e-06"
    link.append(sensor)
    j = ET.Element("joint", name=f"{name}_joint", type="fixed")
    ET.SubElement(j, "parent").text = "base_link"
    ET.SubElement(j, "child").text = link.get("name")
    return [link, j]


def camera_focal(c):
    """(fx, fy) px of a camera config with hfov_deg / vfov_deg (servo variant)"""
    return (c["width"] / 2 / np.tan(np.radians(c["hfov_deg"]) / 2),
            c["height"] / 2 / np.tan(np.radians(c["vfov_deg"]) / 2))


def perception_elements(pcfg, fk, model, out):
    """P7-3 (module doc): camera and lidar links (base_link FLU), gripper marker visual on the SDF link that holds the
    marker's URDF link after the fixed joint lumping"""
    els = []
    c = pcfg["camera"]
    if "hfov_deg" in c:  # servo variant: datasheet FOV, fx / fy from the horizontal / vertical FOV (lens projection)
        hfov = np.radians(c["hfov_deg"])
    else:
        hfov = 2 * np.arctan(c["full_width"] / 2 / c["focal_px_full"])
    for m in c.get("mounts", [c]):
        # gz camera: optical axis = sensor x, image width (left) = sensor y, image up = sensor z
        xs = np.array([0.0, 0.0, -1.0])
        ys = np.array([1.0, 0.0, 0.0]) if m["wide"] == "x" else np.array([0.0, 1.0, 0.0])
        R = np.column_stack([xs, ys, np.cross(xs, ys)])
        sen = ET.Element("sensor", name=m["name"], type="camera")
        ET.SubElement(sen, "always_on").text = "1"
        ET.SubElement(sen, "update_rate").text = f"{c['rate']:g}"
        ET.SubElement(sen, "topic").text = f"/p73/{m['name']}/image"
        cam = ET.SubElement(sen, "camera")
        ET.SubElement(cam, "horizontal_fov").text = f"{hfov:.6f}"
        if "vfov_deg" in c:
            fx, fy = camera_focal(c)
            lens = ET.SubElement(cam, "lens")
            for tag, keys in (("intrinsics", ("fx", "fy", "cx", "cy", "s")),
                              ("projection", ("p_fx", "p_fy", "p_cx", "p_cy", "tx", "ty"))):
                e = ET.SubElement(lens, tag)
                vals = [fx, fy, c["width"] / 2, c["height"] / 2, 0.0, 0.0]
                for k, v in zip(keys, vals):
                    ET.SubElement(e, k).text = f"{v:.4f}"
        im = ET.SubElement(cam, "image")
        ET.SubElement(im, "width").text = str(c["width"])
        ET.SubElement(im, "height").text = str(c["height"])
        ET.SubElement(im, "format").text = "R8G8B8"
        clip = ET.SubElement(cam, "clip")
        ET.SubElement(clip, "near").text = f"{c['near']:g}"
        ET.SubElement(clip, "far").text = f"{c['far']:g}"
        els += sensor_link(m["name"], m["xyz"], R, 0.001, sen)
    lc = pcfg["lidar"]
    n = int(lc["samples"])
    sen = ET.Element("sensor", name=lc["name"], type="gpu_lidar")
    ET.SubElement(sen, "always_on").text = "1"
    ET.SubElement(sen, "update_rate").text = f"{lc['rate']:g}"
    ET.SubElement(sen, "topic").text = f"/p73/{lc['name']}/scan"
    lid = ET.SubElement(sen, "lidar")
    scan = ET.SubElement(lid, "scan")
    h = ET.SubElement(scan, "horizontal")
    for k, v in (("samples", n), ("resolution", 1), ("min_angle", -np.pi), ("max_angle", np.pi - 2 * np.pi / n)):
        ET.SubElement(h, k).text = f"{v:.6f}" if isinstance(v, float) else str(v)
    v = ET.SubElement(scan, "vertical")
    for k, val in (("samples", 1), ("resolution", 1), ("min_angle", 0), ("max_angle", 0)):
        ET.SubElement(v, k).text = str(val)
    rng = ET.SubElement(lid, "range")
    ET.SubElement(rng, "min").text = f"{lc['min_range']:g}"
    ET.SubElement(rng, "max").text = f"{lc['max_range']:g}"
    ET.SubElement(rng, "resolution").text = "0.001"
    noise = ET.SubElement(lid, "noise")
    ET.SubElement(noise, "type").text = "gaussian"
    ET.SubElement(noise, "mean").text = "0"
    ET.SubElement(noise, "stddev").text = f"{lc.get('sim_noise_std', lc['noise_std']):g}"
    # scan plane = body x-z: sensor x forward, sensor y up (roll +90 deg), scan angle -90 deg = down
    els += sensor_link(lc["name"], lc["xyz"], rot_axis([1, 0, 0], np.pi / 2), float(lc["mass"]), sen)
    # gripper markers on the SDF link holding the marker link (fixed joints lumped: walk up the fixed joints)
    parent = {j.find("child").get("link"): j for js in fk.children.values() for j in js}
    host = pcfg["gripper_marker_link"]
    while host in parent and parent[host].get("type") == "fixed":
        host = parent[host].find("parent").get("link")
    T = fk.frames({})
    (Rh, th), (Rl, tl) = T[host], T[pcfg["gripper_marker_link"]]
    Rr = Rh.T @ Rl
    link = next(l for l in model.findall("link") if l.get("name") == host)
    tile, size = float(pcfg["gripper_marker_tile"]), float(pcfg["gripper_marker_size"])
    for gm in pcfg["gripper_markers"]:
        p = Rh.T @ (tl + Rl @ np.array(gm["xyz"], float) - th)
        tex = out / "materials" / "textures" / f"aruco_{gm['id']}.png"
        aruco_texture(int(gm["id"]), tile, size, tex)
        link.append(textured_tile(f"gripper_marker_{gm['name']}", [tile, tile, 0.0005],
                                  f"file://{tex.resolve()}",  # model://f450_arm resolves to gz/models (no textures)
                                  list(p + Rr @ np.array([0, 0, 0.00025])) + rpy_of(Rr)))
    return els


# ------------------------------------------------------------------------------------- landing gear extension
_LG = FRAME_CFG["landing_gear"]  # f450_base base_link_collision_3 / 4 (skid centre, length)
SKID_Y, SKID_LEN, SKID_TUBE = float(_LG["skid_y"]), float(_LG["skid_length"]), float(_LG["tube"])
SKID_BOTTOM_Z = float(_LG["skid_bottom_z"])
SKID_Z = SKID_BOTTOM_Z + SKID_TUBE / 2
LEG_TOP = np.array(_LG["leg_top"], float)  # +y leg top (base_link)
BASE_LINK_HEIGHT = float(FRAME_CFG["base_link_height"])  # base_link above the model origin (PX4 body point)
BODY_XYZ, BODY_SIZE = np.array(FRAME_CFG["body"]["xyz"], float), np.array(FRAME_CFG["body"]["size"], float)
ROTOR_A = float(FRAME_CFG["rotors"]["radius"]) / np.sqrt(2)  # rotor x / y offset
ROTOR_Z, PROP_R = float(FRAME_CFG["rotors"]["z"]), float(FRAME_CFG["rotors"]["prop_radius"])


def gear_extension_boxes(lg):
    """[(name, centre base_link, size, mass)]: per side a vertical post from the F450 skid down by the extension and
    a skid at its foot"""
    ext, tube, rho = float(lg["extension"]), float(lg.get("tube", 0.015)), float(lg.get("linear_density", 0.04))
    out = []
    for side, y in (("-y", -SKID_Y), ("+y", SKID_Y)):
        out.append((f"post {side}", np.array([0.0, y, SKID_Z - ext / 2]), np.array([tube, tube, ext]), rho * ext))
        out.append((f"skid ext {side}", np.array([0.0, y, SKID_Z - ext]), np.array([SKID_LEN, tube, tube]),
                    rho * SKID_LEN))
    return out


def gear_extension_link(gear):
    m, c, I = composite([(mi, ci, box_inertia(mi, si)) for _, ci, si, mi in gear])
    link = ET.Element("link", name="gear_extension")
    ET.SubElement(link, "pose", relative_to="base_link").text = "0 0 0 0 0 0"
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "pose").text = fmt(list(c) + [0, 0, 0])
    ET.SubElement(inertial, "mass").text = f"{m:.6g}"
    it = ET.SubElement(inertial, "inertia")
    for k, v in (("ixx", I[0, 0]), ("ixy", I[0, 1]), ("ixz", I[0, 2]), ("iyy", I[1, 1]), ("iyz", I[1, 2]),
                 ("izz", I[2, 2])):
        ET.SubElement(it, k).text = f"{v:.6g}"
    for name, ci, si, _ in gear:
        for kind in ("visual", "collision"):
            e = ET.SubElement(link, kind, name=f"gear_{name.replace(' ', '_').replace('+', 'p').replace('-', 'm')}"
                                               f"_{kind}")
            ET.SubElement(e, "pose").text = fmt(list(ci) + [0, 0, 0])
            ET.SubElement(ET.SubElement(e, "geometry"), "box").append(ET.Element("size"))
            e.find("geometry/box/size").text = fmt(si)
    for c in link.findall("collision"):  # contact sensors, as on the arm, on their own topic
        sen = ET.SubElement(link, "sensor", name=f"{c.get('name')}_contact", type="contact")
        con = ET.SubElement(sen, "contact")
        ET.SubElement(con, "collision").text = c.get("name")
        ET.SubElement(con, "topic").text = GEAR_CONTACT_TOPIC
        ET.SubElement(sen, "always_on").text = "true"
        ET.SubElement(sen, "update_rate").text = "250"
    return link


def write_obstacles(gear, out):
    """aerial_manip_sim config/f450_obstacles.yaml + the extension boxes, next to the model"""
    src = Path.home() / "INDI_drone/aerial_manip_ws/src/aerial_manip_sim/config/f450_obstacles.yaml"
    cfg = yaml.safe_load(open(src))
    for name, ci, si, _ in gear:
        cfg["boxes"][name] = {"xyz": [round(float(v), 6) for v in ci], "rpy": [0.0, 0.0, 0.0],
                              "size": [round(float(v), 6) for v in si]}
    (out / "f450_obstacles.yaml").write_text(
        f"# GENERATED by make_f450_arm.py --gear-ext from {src} + the landing gear extension boxes\n"
        + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None))


def report(cfg, fk, mount_t, R_m, m_br, br_c, Ib, body_bottom, added, out, gear=()):
    fr = frame_bodies()
    m_fr, c_fr, I_fr = composite(fr)
    mc = FRAME_CFG["motor"]
    kf, km = float(mc["motor_constant"]), float(mc["moment_constant"])
    w_max, w_min = float(mc["w_max"]), float(mc["w_min"])
    arm_y = float(FRAME_CFG["rotors"]["radius"]) / np.sqrt(2)
    lines = ["# f450_arm: mass, CoM and inertia (generated by make_f450_arm.py)\n",
             f"Mount: arm base frame at {np.round(mount_t, 4).tolist()} m in the F450 base_link frame, yaw "
             f"{np.degrees(float(cfg['mount']['yaw'])):.0f} deg; bracket {m_br * 1000:.0f} g. "
             f"F450 alone: {m_fr:.3f} kg, J diag {np.round(np.diag(I_fr), 5).tolist()} kg m^2 "
             "(rotor inertia averaged over the blade angle).\n",
             "| pose | arm CoM in body frame [m] | arm CoM lateral offset from J1 axis [cm] | total mass [kg] | "
             "total CoM [m] | Jxx | Jyy | Jzz | Jxy / Jxz / Jyz | static arm torque about the rotor centre r / p [N m] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    j1_body = mount_t + R_m @ fk.joint_point("Revolute_Joint_1")
    results = {}
    for label, q in cfg["arm"]["report_poses"].items():
        q = {k: float(v) for k, v in (q or {}).items()}
        arm = [(m, mount_t + R_m @ c, R_m @ I @ R_m.T) for m, c, I in fk.bodies(q)]
        m_a, c_a, _ = composite(arm)
        allb = fr + [(m_br, br_c, Ib)] + arm + [(mi, ci, box_inertia(mi, si)) for _, ci, si, mi in gear]
        if cfg.get("flow_rangefinder"):  # point mass
            allb.append((float(cfg["flow_rangefinder"]["mass"]), np.array(cfg["flow_rangefinder"]["xyz"], float),
                         np.zeros((3, 3))))
        m, c, I = composite(allb)
        off = np.hypot(*(c_a - j1_body)[:2]) * 100
        # torque of the arm weight about the F450 CoM / rotor centre (the total CoM has none by definition)
        tq = m_a * G * (c_a[:2] - c_fr[:2])
        lines.append(f"| {label} | {np.round(c_a, 4).tolist()} | {off:.2f} | {m:.4f} | {np.round(c, 4).tolist()} | "
                     f"{I[0, 0]:.5f} | {I[1, 1]:.5f} | {I[2, 2]:.5f} | {I[0, 1]:.1e} / {I[0, 2]:.1e} / {I[1, 2]:.1e} | "
                     f"{-tq[1]:+.3f} / {tq[0]:+.3f} |")
        results[label] = (m, c, I)
    m_tot = next(iter(results.values()))[0]
    t_max = kf * w_max ** 2
    t_hover = m_tot * G / 4
    w_h = np.sqrt(t_hover / kf)
    lines += ["",
              f"Motors (config/f450.yaml): motorConstant {kf:.4g}, w {w_min:.0f}..{w_max:.0f} rad/s, T_max/rotor {t_max:.2f} N. "
              f"T/W = {4 * t_max / (m_tot * G):.3f}. Hover: {t_hover:.2f} N/rotor, {w_h:.0f} rad/s, "
              f"command u = (w - {w_min:.0f}) / {w_max - w_min:.0f} = {(w_h - w_min) / (w_max - w_min):.3f}. "
              f"Max roll / pitch torque at hover thrust: 4 x {arm_y:.4f} x (T_max - T_hover) = "
              f"{4 * arm_y * (t_max - t_hover):.2f} N m; yaw: 2 km (T_max - (2 T_h - T_max)) = "
              f"{km * 2 * (t_max - (2 * t_hover - t_max)):.3f} N m.",
              "",
              "Arm collision boxes added (link, size [m]): " +
              ", ".join(f"{n} {np.round(s, 3).tolist()}" for n, s in added),
              "",
              f"Lowest arm point (mesh) per pose, body frame z [m] (F450 body bottom {body_bottom}, skids bottom "
              f"{SKID_BOTTOM_Z}):"]
    lows = {}
    for label, q in cfg["arm"]["report_poses"].items():
        q = {k: float(v) for k, v in (q or {}).items()}
        pts = fk.mesh_points(q) @ R_m.T + mount_t
        lo, hi = pts.min(0), pts.max(0)
        lows[label] = lo[2]
        lines.append(f"- {label}: z_min {lo[2]:.4f}, x [{lo[0]:.3f}, {hi[0]:.3f}], y [{lo[1]:.3f}, {hi[1]:.3f}]")
    # landing gear: skid bottom, arm margin at home, static tip-over angles (CoM over the edge of the skid footprint)
    skid_bottom = SKID_BOTTOM_Z + (gear[1][1][2] - SKID_Z if gear else 0.0)
    m_g = sum(g[3] for g in gear)
    home_label = next(iter(cfg["arm"]["report_poses"]))
    m_h, c_h, _ = results[home_label]
    h = c_h[2] - skid_bottom
    lines += ["", f"Landing gear: extension {abs(skid_bottom - SKID_BOTTOM_Z):.3f} m ({m_g * 1000:.0f} g: "
              + ", ".join(f"{n} {si.round(3).tolist()} {mi * 1000:.0f} g" for n, _, si, mi in gear) + "), "
              f"skid bottom z {skid_bottom:.4f}. Arm lowest point at {home_label} "
              f"{100 * (lows[home_label] - skid_bottom):+.1f} cm above the skid bottom (negative: below, the drone "
              "rests on the arm off the stand).",
              f"Static tip-over angle on flat ground, arm {home_label} (CoM {100 * h:.1f} cm above the skid bottom): "
              f"sideways atan({SKID_Y + SKID_TUBE / 2:.4f} / h) = {np.degrees(np.arctan2(SKID_Y + SKID_TUBE / 2, h)):.1f} deg, "
              f"fore-aft atan({SKID_LEN / 2:.3f} / h) = {np.degrees(np.arctan2(SKID_LEN / 2, h)):.1f} deg "
              "(meaningful only when the skids carry the drone, i.e. the arm is above the skid bottom)."]
    text = "\n".join(lines) + "\n"
    (out / "f450_arm_inertia.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

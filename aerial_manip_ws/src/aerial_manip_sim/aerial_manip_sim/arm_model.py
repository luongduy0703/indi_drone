"""Forward kinematics and centre of mass of the arm from its URDF (robot_description), numpy only.

Same conventions as the URDF: joint origin rpy = R_z R_y R_x, revolute about the joint axis, mimic joints follow
their master (multiplier, offset). Frames are expressed in the URDF root link (arm_base_link on the drone).
"""

import xml.etree.ElementTree as ET

import numpy as np


def composite(bodies):
    """total mass, CoM and inertia about the CoM of [(mass, com, inertia about the com)] (parallel axis)"""
    m = sum(b[0] for b in bodies)
    com = sum(b[0] * b[1] for b in bodies) / m
    inertia = np.zeros((3, 3))
    for mi, c, ic in bodies:
        d = c - com
        inertia += ic + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, inertia


def _vec(s, default="0 0 0"):
    return np.array([float(x) for x in (s or default).split()])


def rot_axis(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rpy_matrix(rpy):
    r, p, y = rpy
    return rot_axis([0, 0, 1], y) @ rot_axis([0, 1, 0], p) @ rot_axis([1, 0, 0], r)


class ArmModel:
    def __init__(self, urdf_xml):
        root = ET.fromstring(urdf_xml)
        self.joints = root.findall("joint")
        children = {j.find("child").get("link") for j in self.joints}
        self.links = {l.get("name"): l for l in root.findall("link")}
        self.root = next(n for n in self.links if n not in children)
        self.children = {}
        for j in self.joints:
            self.children.setdefault(j.find("parent").get("link"), []).append(j)
        self.revolute = [j.get("name") for j in self.joints
                         if j.get("type") == "revolute" and j.find("mimic") is None]
        self._cache = {}
        self.mass = sum(float(l.find("inertial/mass").get("value")) for l in self.links.values()
                        if l.find("inertial") is not None)

    def _parsed(self, j):
        """joint origin / axis / mimic parsed once (frames runs at 50 Hz in arm_servo)"""
        key = id(j)
        if key not in self._cache:
            o = j.find("origin")
            mim = j.find("mimic")
            moving = j.get("type") in ("revolute", "continuous")
            self._cache[key] = (_vec(o.get("xyz") if o is not None else None),
                                rpy_matrix(_vec(o.get("rpy") if o is not None else None)),
                                _vec(j.find("axis").get("xyz")) if moving else None,
                                (mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0)))
                                if mim is not None else None,
                                j.get("name"), j.find("child").get("link"))
        return self._cache[key]

    def frames(self, q):
        """{link: (R, t)} in the root frame for the joint positions q (dict name -> rad)"""
        T = {self.root: (np.eye(3), np.zeros(3))}
        stack = [self.root]
        while stack:
            p = stack.pop()
            R0, t0 = T[p]
            for j in self.children.get(p, []):
                xyz, Ro, axis, mim, name, c = self._parsed(j)
                t = t0 + R0 @ xyz
                R = R0 @ Ro
                if axis is not None:
                    qq = q.get(mim[0], 0.0) * mim[1] + mim[2] if mim is not None else q.get(name, 0.0)
                    R = R @ rot_axis(axis, qq)
                T[c] = (R, t)
                stack.append(c)
        return T

    def com(self, q):
        """arm centre of mass in the root frame"""
        m_sum, c_sum = 0.0, np.zeros(3)
        for name, (R, t) in self.frames(q).items():
            i = self.links[name].find("inertial")
            if i is None:
                continue
            m = float(i.find("mass").get("value"))
            o = i.find("origin")
            m_sum += m
            c_sum += m * (t + R @ _vec(o.get("xyz") if o is not None else None))
        return c_sum / m_sum

    def bodies(self, q):
        """[(mass, com, inertia about the com)] of the links in the root frame (J(q) of the INDI feed-forward)"""
        out = []
        for name, (R, t) in self.frames(q).items():
            i = self.links[name].find("inertial")
            if i is None:
                continue
            o = i.find("origin")
            c = t + R @ _vec(o.get("xyz") if o is not None else None)
            Ro = R @ rpy_matrix(_vec(o.get("rpy") if o is not None else None))
            a = i.find("inertia").attrib
            inertia = np.array([[float(a["ixx"]), float(a.get("ixy", 0)), float(a.get("ixz", 0))],
                                [float(a.get("ixy", 0)), float(a["iyy"]), float(a.get("iyz", 0))],
                                [float(a.get("ixz", 0)), float(a.get("iyz", 0)), float(a["izz"])]])
            out.append((float(i.find("mass").get("value")), c, Ro @ inertia @ Ro.T))
        return out

    def with_world_root(self, urdf_xml, xyz, rpy=(0.0, 0.0, 0.0), world="world"):
        """the URDF with a new root link `world` and a fixed joint world -> current root (like assarm.urdf.xacro)"""
        root = ET.fromstring(urdf_xml)
        root.insert(0, ET.Element("link", name=world))
        j = ET.Element("joint", name="world_to_base", type="fixed")
        ET.SubElement(j, "parent", link=world)
        ET.SubElement(j, "child", link=self.root)
        ET.SubElement(j, "origin", xyz=" ".join(f"{v:.6f}" for v in xyz), rpy=" ".join(f"{v:.6f}" for v in rpy))
        root.insert(1, j)
        return ET.tostring(root, encoding="unicode")

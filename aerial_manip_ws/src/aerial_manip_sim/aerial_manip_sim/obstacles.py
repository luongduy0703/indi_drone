"""Clearance between the moving arm and the drone (landing gear, body), numpy only (Phase 6 B, decision 2), and
between the arm and the table (ArmTableClearance, round 4 decision 2).

The arm boxes are the <collision><box> of the URDF (arm_x500.urdf, make_x500_arm.py), sampled on a grid
(`samples` points per edge, volume included); the drone boxes come from config/x500_obstacles.yaml (base_link
frame). Distance 0 = overlap. Links fixed to the arm base (mount plate, first servo) do not move relative to the
drone and are skipped.

    obs = DroneObstacles(urdf_xml, cfg, frame_offset)   # urdf_xml rooted at the arm base or at a "world" link
    obs(q) -> (distance m, arm link, drone part)        # q: dict joint -> rad
    table = ArmTableClearance(urdf_xml)                 # urdf_xml rooted at the table frame ("world")
    table(q) -> (height of the lowest sample above the table plane z = 0, arm link), fingers excluded
frame_offset: arm base origin in the URDF root frame (task_manager "world": TASK_BASE_OFFSET), None = root is the
arm base.
"""

import itertools
import xml.etree.ElementTree as ET

import numpy as np

from aerial_manip_sim.arm_model import ArmModel, _vec, rot_axis, rpy_matrix


FINGERS = ("Gripper_Left_1", "Gripper_Right_1")  # the finger boxes: they touch the table by design when grasping


class ArmBoxes:
    """grid samples of the <collision><box> of the moving arm links (links fixed to the arm base skipped)"""

    def __init__(self, urdf_xml, samples=4, exclude=()):
        self.model = ArmModel(urdf_xml)
        root = ET.fromstring(urdf_xml)
        fixed = self._fixed_to_base(root)
        self.arm = []  # (link, local sample points)
        for link in root.findall("link"):
            if link.get("name") in fixed or link.get("name") in exclude:
                continue
            for c in link.findall("collision"):
                box = c.find("geometry/box")
                if box is None:
                    continue
                o = c.find("origin")
                size = _vec(box.get("size"))
                Ro = rpy_matrix(_vec(o.get("rpy") if o is not None else None))
                to = _vec(o.get("xyz") if o is not None else None)
                g = np.array(list(itertools.product(*[np.linspace(-s / 2, s / 2, samples) for s in size])))
                self.arm.append((link.get("name"), to + g @ Ro.T))

    def _fixed_to_base(self, root):
        """links rigidly attached to the arm base (no revolute joint on the way), the root links included"""
        m = self.model
        fixed, stack = {m.root}, [m.root]
        while stack:
            p = stack.pop()
            for j in m.children.get(p, []):
                if j.get("type") == "fixed":
                    c = j.find("child").get("link")
                    fixed.add(c)
                    stack.append(c)
        return fixed

    def points(self, q):
        """{link: sample points in the root frame}"""
        T = self.model.frames(q)
        out = {}
        for link, pts in self.arm:
            R, t = T[link]
            out.setdefault(link, []).append(t + pts @ R.T)
        return {k: np.vstack(v) for k, v in out.items()}


class DroneObstacles(ArmBoxes):
    def __init__(self, urdf_xml, cfg, frame_offset=None, samples=4):
        super().__init__(urdf_xml, samples)
        mount = cfg["arm_mount"]
        Rm, tm = rot_axis([0, 0, 1], mount[3]), np.asarray(mount[:3], float)
        off = np.zeros(3) if frame_offset is None else np.asarray(frame_offset, float)
        self.min_clearance = float(cfg.get("min_clearance", 0.01))
        # drone boxes in the URDF root frame: p_root = Rm^T (p_base_link - tm) + off
        self.boxes = []
        for name, b in cfg["boxes"].items():
            R = rpy_matrix(b["rpy"])
            self.boxes.append((name, Rm.T @ (np.asarray(b["xyz"], float) - tm) + off, Rm.T @ R,
                               np.asarray(b["size"], float)))

    def __call__(self, q):
        """(distance, arm link, drone part) of the closest pair; all arm samples at once per drone box"""
        pts = self.points(q)
        links = list(pts)
        P = np.vstack([pts[k] for k in links])
        owner = np.repeat(np.arange(len(links)), [len(pts[k]) for k in links])
        best = (np.inf, "", "")
        for part, c, R, size in self.boxes:
            d = np.linalg.norm(np.maximum(np.abs((P - c) @ R) - size / 2, 0.0), axis=1)
            i = int(np.argmin(d))
            if d[i] < best[0]:
                best = (float(d[i]), links[owner[i]], part)
        return best


class ArmTableClearance(ArmBoxes):
    """lowest arm sample above the table plane (z = 0 of the URDF root frame, the task_manager table frame). The
    plane is unbounded: conservative, the arm is over the table whenever the drone is at its work position. The
    URDF must be rooted at the table frame (ArmModel.with_world_root with TASK_BASE_OFFSET)."""

    def __init__(self, urdf_xml, samples=3, exclude=FINGERS):
        super().__init__(urdf_xml, samples, exclude)

    def __call__(self, q):
        best = (np.inf, "")
        for link, p in self.points(q).items():
            z = float(p[:, 2].min())
            if z < best[0]:
                best = (z, link)
        return best

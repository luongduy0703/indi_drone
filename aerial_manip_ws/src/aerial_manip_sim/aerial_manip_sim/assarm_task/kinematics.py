"""Forward and analytic inverse kinematics of the assarm, with every dimension read from the URDF.

The arm is yaw (J1, vertical axis) + two parallel pitch joints (J2, J3) + forearm roll (J4) + gripper.
IK places the *tool point* (the centre between the finger pads when the gripper is closed) at a world
position, with J4 = 0. Closing the parallel gripper swings the pads down ~34 mm, so with the gripper
open at the same joint angles the pads are that much higher: approach open, close, and the pads end up
around the target.
"""
import xml.etree.ElementTree as ET

import numpy as np

ARM_JOINTS = ['Revolute_Joint_1', 'Revolute_Joint_2', 'Revolute_Joint_3', 'Revolute_Joint_4']
GRIPPER_JOINT = 'Revolute_Joint_Active'

# Finger collision boxes in their link frames (assarm.xacro); the pad point sits 20 mm above the tip.
_FINGER_PAD = {'Gripper_Left_1': np.array([0.0035, 0.0032, -0.04455]),
               'Gripper_Right_1': np.array([-0.0035, 0.0032, -0.04455])}


def _vec(s):
    return np.array([float(x) for x in s.split()])


def _axis_rotation(axis, angle):
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


class ArmModel:
    def __init__(self, urdf_xml, gripper_closed=1.0):
        root = ET.fromstring(urdf_xml)
        self.joint_by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
        self.limits = {}
        for j in root.findall('joint'):
            lim = j.find('limit')
            if j.get('type') == 'revolute' and lim is not None:
                self.limits[j.get('name')] = (float(lim.get('lower')), float(lim.get('upper')))
        self.gripper_closed = gripper_closed
        self._build_ik_constants()

    # ------------------------------------------------------------------ FK
    def link_transform(self, link, q):
        if link not in self.joint_by_child:
            return np.eye(4)
        j = self.joint_by_child[link]
        m = np.eye(4)
        origin = j.find('origin')
        if origin is not None:
            m[:3, 3] = _vec(origin.get('xyz', '0 0 0'))
            rpy = _vec(origin.get('rpy', '0 0 0'))
            if np.any(rpy):
                rx, ry, rz = (_axis_rotation(np.eye(3)[i], a) for i, a in enumerate(rpy))
                m[:3, :3] = rz @ ry @ rx
        r = np.eye(4)
        if j.get('type') == 'revolute':
            mimic = j.find('mimic')
            if mimic is not None:
                angle = q.get(mimic.get('joint'), 0.0) * float(mimic.get('multiplier', 1)) + \
                    float(mimic.get('offset', 0))
            else:
                angle = q.get(j.get('name'), 0.0)
            r[:3, :3] = _axis_rotation(_vec(j.find('axis').get('xyz')), angle)
        return self.link_transform(j.find('parent').get('link'), q) @ m @ r

    def joint_frame(self, joint_name, q):
        for child, j in self.joint_by_child.items():
            if j.get('name') == joint_name:
                t = self.link_transform(child, q)
                return t[:3, 3], t[:3, :3] @ _vec(j.find('axis').get('xyz'))
        raise KeyError(joint_name)

    def tool_point(self, arm, gripper=None):
        """World position of the pad centre for arm angles [J1..J4] and a gripper angle."""
        q = dict(zip(ARM_JOINTS, arm))
        q[GRIPPER_JOINT] = self.gripper_closed if gripper is None else gripper
        pads = [(self.link_transform(link, q) @ np.append(p, 1))[:3] for link, p in _FINGER_PAD.items()]
        return (pads[0] + pads[1]) / 2

    # ------------------------------------------------------------------ IK
    def _build_ik_constants(self):
        zero = [0.0, 0.0, 0.0, 0.0]
        q0 = dict(zip(ARM_JOINTS, zero))
        self.a1, u1 = self.joint_frame(ARM_JOINTS[0], q0)
        s, u2 = self.joint_frame(ARM_JOINTS[1], q0)
        e, u3 = self.joint_frame(ARM_JOINTS[2], q0)
        g = self.tool_point(zero)
        if not (np.allclose(abs(u1[2]), 1, atol=1e-6) and np.allclose(abs(u2[0]), 1, atol=1e-6)
                and np.allclose(abs(u3[0]), 1, atol=1e-6)):
            raise ValueError('IK assumes J1 about z and J2/J3 about x at the zero pose')
        self.s1, self.s2, self.s3 = np.sign(u1[2]), np.sign(u2[0]), np.sign(u3[0])
        self.shoulder_yz = s[1:]
        self.link_a = (e - s)[1:]          # shoulder -> elbow, in the arm's (y, z) plane
        self.link_b = (g - e)[1:]          # elbow -> tool point (gripper closed)
        self.lateral = g[0] - self.a1[0]   # sideways offset of the arm plane from the J1 axis

    @staticmethod
    def _rot2(v, angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

    def inverse(self, target, elbow=-1):
        """Arm angles [J1, J2, J3, 0] putting the (closed-gripper) tool point at target, or None.

        elbow=-1 picks the J3 < 0 branch used by every pose of the demo (forearm folded towards the
        camera side), +1 the other one.
        """
        target = np.asarray(target, dtype=float)
        rel = target[:2] - self.a1[:2]
        r2 = rel @ rel - self.lateral ** 2
        if r2 < 0:
            return None
        reach = -np.sqrt(r2)               # the arm extends towards -y at J1 = 0
        j1 = self.s1 * (np.arctan2(rel[1], rel[0]) - np.arctan2(reach, self.lateral))
        j1 = (j1 + np.pi) % (2 * np.pi) - np.pi

        p = np.array([self.a1[1] + reach, target[2]]) - self.shoulder_yz
        la, lb = np.linalg.norm(self.link_a), np.linalg.norm(self.link_b)
        c = (p @ p - la ** 2 - lb ** 2) / (2 * la * lb)
        if abs(c) > 1:
            return None
        delta = np.arctan2(self.link_b[1], self.link_b[0]) - np.arctan2(self.link_a[1], self.link_a[0])
        best = None
        preferred = elbow * self.s3        # elbow is the sign of J3; alpha3 is J3 in the plane's sense
        for sign in (preferred, -preferred):
            alpha3 = sign * np.arccos(c) - delta
            w = self.link_a + self._rot2(self.link_b, alpha3)
            alpha2 = np.arctan2(p[1], p[0]) - np.arctan2(w[1], w[0])
            j2 = (self.s2 * alpha2 + np.pi) % (2 * np.pi) - np.pi
            j3 = (self.s3 * alpha3 + np.pi) % (2 * np.pi) - np.pi
            sol = [float(j1), float(j2), float(j3), 0.0]
            if self.within_limits(sol):
                best = sol
                break
        return best

    def inverse_highest(self, xy, z_low, z_high, step=0.002, elbow=-1):
        """Highest reachable tool height in [z_low, z_high] above (x, y): (angles, z) or None."""
        for z in np.arange(z_high, z_low - 1e-9, -step):
            q = self.inverse([xy[0], xy[1], z], elbow)
            if q is not None:
                return q, float(z)
        return None

    def within_limits(self, arm):
        return all(self.limits[n][0] - 1e-9 <= a <= self.limits[n][1] + 1e-9 for n, a in zip(ARM_JOINTS, arm))

"""Arm joint speed / acceleration limits from a reaction torque budget (P7-0 decision 4, approved 2026-10-27), one set
of numbers (config/joint_limits.yaml) for the planner (drone_task_manager trajectories, `profile`) and the output of
arm_servo (`RateLimiter`).

The reaction of a joint on the drone is about I q'' about the joint axis (I: the links distal of the joint, at the
pose). Per joint, with C the drone's torque capacity about the body axis the joint acts on:
  acceleration  a <= budget C / I
  speed         a hobby servo has no acceleration control: it takes a speed step in about rise_time, a reaction of
                about I v / rise_time -> v <= budget C rise_time / I, and v <= the servo speed
J1 (vertical axis) acts on yaw, at the current pose (I1 0.0014 kg m^2 at home, 0.018 with the arm stretched out);
J2 / J3 (horizontal axes) on pitch / roll, at their largest inertia over the workspace. Other joints: servo speed only.
Joints on the same body axis share its budget (P7-1 decision 1, 2026-10-28: J2 and J3, parallel axes, each had the
whole pitch budget, their reactions added up to 1.43x on the command): share_j = I_j / sum I over the axis, so that
they get the same acceleration limit a = budget C / sum I and both at their limit stay within the budget (50/50 would
halve J2, which makes the large moves, and leave J3 with 4x its acceleration; J2 loses 21 % here).
First order estimate (no force from the arm's centre of mass moving, no Coriolis), indi_sim results/P70_REPORT.md 6.3.

    lim = JointLimits(urdf_xml, cfg)                     # cfg: yaml.safe_load(config/joint_limits.yaml)
    vmax, amax = lim.limits(q)                           # q: joint vector (ARM_JOINTS order) or dict
    times, points = profile(lim, [start, via..., goal])  # trapezoidal speed along the path, every dt
    rl = RateLimiter(lim); rl.reset(q0); q = rl.step(target, dt)

Capacity from the thrust-to-weight (F450 T/W review, 2026-12-02; config `thrust:`, replaces `capacity_nm`): per motor
margin dT = min(T_max(V) - T_hover, T_hover - T_min) at the voltage `v_land` (T_max ~ V^2 from `t_max` at `v_ref`),
quad X capacity C_rp = 4 dT a (a = rotor x / y distance), C_y = 4 dT km. One motor carries roll, pitch and yaw at
once: |tau_r| / C_rp + |tau_p| / C_rp + |tau_y| / C_y <= 1. The arm's static moment (arm + object at the finger pads,
weight times the horizontal offset from the thrust centre) and the measured hover trim (`hover_trim`) take
u_static(q) of that, the reaction budget is
budget x C x (1 - u_static(q)) at the pose, and a pose is within reach while u_static(q) <= `static_max`:
    lim.static_utilisation(q); lim.reach_ok(q)
Measured thrust (thrust stand, flight logs: indi_sim ulog_tw_estimate.py): change `thrust.t_max` / `v_ref` only.
"""

import itertools
import xml.etree.ElementTree as ET

import numpy as np

from aerial_manip_sim.arm_model import ArmModel, _vec, rpy_matrix

ARM_JOINTS = ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4")
G0 = 9.80665
# object held between the finger pads (assarm_task/kinematics.py _FINGER_PAD), link frames
FINGER_PADS = {"Gripper_Left_1": (0.0035, 0.0032, -0.04455), "Gripper_Right_1": (-0.0035, 0.0032, -0.04455)}


class ThrustBudget:
    """drone torque capacity from the thrust-to-weight and the arm's static moment (see the module docstring)"""

    def __init__(self, fk, cfg):
        self.fk = fk
        self.mass = float(cfg["mass"])
        self.v_ref = float(cfg["v_ref"])
        self.v = float(cfg.get("v_land", self.v_ref))
        self.t_max = float(cfg["t_max"]) * (self.v / self.v_ref) ** 2
        self.t_min = float(cfg.get("t_min", 0.0))
        self.t_hover = self.mass * G0 / 4
        self.tw = 4 * self.t_max / (self.mass * G0)
        self.margin = min(self.t_max - self.t_hover, self.t_hover - self.t_min)
        if self.margin <= 0:
            raise ValueError(f"no thrust margin: T/W {self.tw:.2f} at {self.v} V")
        a, km = float(cfg["rotor_xy"]), float(cfg["km"])
        self.capacity = {"roll": 4 * self.margin * a, "pitch": 4 * self.margin * a, "yaw": 4 * self.margin * km}
        yaw = float(cfg.get("mount_yaw", 0.0))
        self.R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])  # arm root -> body (x, y)
        self.mount_xy = np.array(cfg.get("mount_xy", [0.0, 0.0]), float)
        self.cg_xy = np.array(cfg.get("cg_offset_xy", [0.0, 0.0]), float)  # drone without the arm, body frame
        self.object_mass = float(cfg.get("object_mass", 0.0))
        self.static_max = float(cfg.get("static_max", 1.0))
        # hover trim of the real drone: most loaded motor / mean motor - 1 at hover (flight logs, ulog_tw_estimate.py):
        # CoM offset, motor tilt, yaw trim; the same thrust share at any weight, takes it of the margin
        self.trim = float(cfg.get("hover_trim", 0.0)) * self.t_hover / self.margin

    def static_moment(self, q):
        """(roll, pitch) static moment [N m] of the arm + object (+ the drone's own CoM offset) about the thrust
        centre, body frame magnitudes"""
        T = self.fk.frames(q)
        m = self.fk.mass
        c = m * self.fk.com(q)
        if self.object_mass > 0:
            pads = [T[k][1] + T[k][0] @ np.array(p) for k, p in FINGER_PADS.items() if k in T]
            if pads:
                c = c + self.object_mass * np.mean(pads, axis=0)
                m += self.object_mass
        xy = self.mount_xy * m + self.R @ c[:2]
        drone = (self.mass - m) * self.cg_xy
        x, y = xy + drone
        return abs(G0 * y), abs(G0 * x)

    def utilisation(self, q):
        """share of the per motor margin taken at the pose q by the static moment and the hover trim"""
        r, p = self.static_moment(q)
        return self.trim + r / self.capacity["roll"] + p / self.capacity["pitch"]


class JointLimits:
    def __init__(self, urdf_xml, cfg, joints=ARM_JOINTS):
        self.joints = tuple(joints)
        self.fk = ArmModel(urdf_xml)
        root = ET.fromstring(urdf_xml)
        self.inertial = {}  # link -> (mass, centre, inertia tensor) in the link frame
        for link in root.findall("link"):
            i = link.find("inertial")
            if i is None:
                continue
            o = i.find("origin")
            R = rpy_matrix(_vec(o.get("rpy") if o is not None else None))
            it = {k: float(v) for k, v in i.find("inertia").attrib.items()}
            Ic = np.array([[it["ixx"], it["ixy"], it["ixz"]], [it["ixy"], it["iyy"], it["iyz"]],
                           [it["ixz"], it["iyz"], it["izz"]]])
            self.inertial[link.get("name")] = (float(i.find("mass").get("value")),
                                               _vec(o.get("xyz") if o is not None else None), R @ Ic @ R.T)
        self.joint_el = {j.get("name"): j for j in root.findall("joint")}
        self.distal = {n: self._distal(j.find("child").get("link")) for n, j in self.joint_el.items()}
        self.budget = float(cfg["budget"])
        self.rise_time = float(cfg["rise_time"])
        self.servo_speed = float(cfg["servo_speed"])
        self.thrust = ThrustBudget(self.fk, cfg["thrust"]) if cfg.get("thrust") else None
        self.capacity = dict(self.thrust.capacity) if self.thrust else \
            {k: float(v) for k, v in cfg["capacity_nm"].items()}
        self.spec = {j: cfg["joints"][j] for j in self.joints if j in cfg.get("joints", {})}
        # J2 / J3: the largest inertia over the workspace grid (J1 at 0: J2 / J3 inertia does not depend on J1)
        ws = cfg.get("workspace", {})
        grid = [np.linspace(*ws[j], 9) for j in ws]
        self.fixed = {}
        for j, s in self.spec.items():
            if s["inertia"] == "workspace":
                self.fixed[j] = max(self.inertia(j, dict(zip(ws, g))) for g in itertools.product(*grid))
        # pose joints (J1): table over the workspace joints (41 x 41, other joints at 0), the largest of the 4 cell
        # corners (cost: 0.7 ms -> a lookup, arm_servo runs it every 20 ms); outside the workspace: computed
        self.ws_names = list(ws)
        self.ws_axes = [np.linspace(*ws[j], 41) for j in ws]
        self.table = {}
        for j, s in self.spec.items():
            if s["inertia"] == "pose" and len(ws) == 2:
                self.table[j] = np.array([[self.inertia(j, {self.ws_names[0]: a, self.ws_names[1]: b})
                                           for b in self.ws_axes[1]] for a in self.ws_axes[0]])
        # budget share per joint: joints on one axis split it by inertia (workspace maximum; a pose joint alone on its
        # axis keeps it all)
        self.share = {}
        for j, s in self.spec.items():
            group = [k for k, t in self.spec.items() if t["axis"] == s["axis"]]
            if len(group) == 1:
                self.share[j] = 1.0
            elif all(k in self.fixed for k in group):
                self.share[j] = self.fixed[j] / sum(self.fixed[k] for k in group)
            else:
                self.share[j] = 1.0 / len(group)

    def _distal(self, link):
        out, todo = [], [link]
        while todo:
            n = todo.pop()
            out.append(n)
            todo += [j.find("child").get("link") for j in self.fk.children.get(n, [])]
        return out

    def _q(self, q):
        return dict(q) if isinstance(q, dict) else dict(zip(self.joints, q))

    def inertia(self, joint, q):
        """inertia of the links distal of joint about its axis at the pose q (kg m^2)"""
        T = self.fk.frames(self._q(q))
        child = self.joint_el[joint].find("child").get("link")
        R, p = T[child]
        axis = R @ _vec(self.joint_el[joint].find("axis").get("xyz"))
        axis = axis / np.linalg.norm(axis)
        tot = 0.0
        for n in self.distal[joint]:
            if n not in self.inertial:
                continue
            m, c, Ic = self.inertial[n]
            Rn, tn = T[n]
            r = tn + Rn @ c - p
            tot += float(axis @ (Rn @ Ic @ Rn.T) @ axis) + m * float(r @ r - (r @ axis) ** 2)
        return tot

    def joint_inertia(self, joint, q):
        """the inertia the limits of joint use: the workspace maximum, the table at q (pose) or computed at q"""
        if joint in self.fixed:
            return self.fixed[joint]
        if joint in self.table:
            qd = self._q(q)
            x = [qd.get(n, 0.0) for n in self.ws_names]
            if all(ax[0] <= v <= ax[-1] for v, ax in zip(x, self.ws_axes)):
                i, k = (min(int(np.searchsorted(ax, v, side="right")) - 1, len(ax) - 2)
                        for v, ax in zip(x, self.ws_axes))
                return float(self.table[joint][i:i + 2, k:k + 2].max())
        return self.inertia(joint, q)

    def static_utilisation(self, q):
        """share of the motor margin the static moment takes at the pose q (0 without a thrust model)"""
        return self.thrust.utilisation(self._q(q)) if self.thrust else 0.0

    def reach_ok(self, q):
        """the pose is within the reach limit (static moment <= static_max of the capacity)"""
        return self.thrust is None or self.static_utilisation(q) <= self.thrust.static_max

    def limits(self, q):
        """(speed, acceleration) limits per joint (ARM_JOINTS order) at the pose q"""
        v = np.full(len(self.joints), self.servo_speed)
        a = np.full(len(self.joints), np.inf)
        # what the static moment leaves of the margin (floor: the planner divides by the limits; poses out of reach
        # are rejected by reach_ok, not here)
        left = max(0.02, 1.0 - self.static_utilisation(q))
        for k, j in enumerate(self.joints):
            if j not in self.spec:
                continue
            c = self.budget * self.capacity[self.spec[j]["axis"]] * self.share[j] * left
            inertia = self.joint_inertia(j, q)
            a[k] = c / inertia
            v[k] = min(self.servo_speed, c * self.rise_time / inertia)
        return v, a


def trapezoid(length, v, a):
    """time of a rest-to-rest trapezoidal (or triangular) move"""
    if length <= 0:
        return 0.0
    if not np.isfinite(a):
        return length / v
    if length >= v * v / a:
        return length / v + v / a
    return 2 * np.sqrt(length / a)


def _trapezoid_s(t, length, v, a, T):
    """distance along a rest-to-rest trapezoidal move at time t (0..T)"""
    if not np.isfinite(a):
        return min(length, v * t)
    if length < v * v / a:  # triangular
        v = np.sqrt(length * a)
    ta = v / a
    if t <= ta:
        return 0.5 * a * t * t
    if t <= T - ta:
        return 0.5 * a * ta * ta + v * (t - ta)
    return length - 0.5 * a * (T - t) ** 2


def _corner_stop(d0, d1, max_angle=np.radians(45.0)):
    """stop at the corner between two segments: a joint reverses, or the path turns more than max_angle (the joint
    speeds would step; a step of up to the speed limit is within the budget, the limit's own definition)"""
    u0, u1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
    reverse = np.any((u0 * u1 < 0) & (np.minimum(np.abs(u0), np.abs(u1)) > 0.05))
    return bool(reverse or u0 @ u1 < np.cos(max_angle))


def _run(lim, seg):
    """one rest-to-rest trapezoid along the segments: (total length, path speed, path acceleration, time)"""
    lengths = [np.linalg.norm(d) for _, d in seg]
    vs, as_ = np.inf, np.inf
    for (p, d), length in zip(seg, lengths):
        u = np.abs(d) / length
        v = np.full(len(d), np.inf)
        a = np.full(len(d), np.inf)
        for s in (0.0, 0.5, 1.0):
            vk, ak = lim.limits(p + s * d)
            v, a = np.minimum(v, vk), np.minimum(a, ak)
        m = u > 1e-12
        vs = min(vs, float(np.min(v[m] / u[m])))
        as_ = min(as_, float(np.min(a[m] / u[m])))
    total = float(sum(lengths))
    return total, vs, as_, trapezoid(total, vs, as_)


def profile(lim, waypoints, dt=0.02, min_time=0.0):
    """time-parameterised joint path through waypoints (the first is the start): trapezoidal speed profiles along
    the piecewise linear path, rest to rest, one per run of segments (a new run at a sharp corner, _corner_stop);
    the path speed / acceleration of a run are the largest that keep every joint within its limits on every segment
    (limits at both ends and the middle of each segment). Stretched in time to min_time.
    -> (times from the start, points), every dt, the last point exactly the goal at the end"""
    w = [np.asarray(p, float) for p in waypoints]
    seg = [(p, q - p) for p, q in zip(w, w[1:]) if np.linalg.norm(q - p) > 1e-12]
    if not seg:
        return [max(min_time, dt)], [w[-1]]
    runs, cur = [], [seg[0]]
    for s0, s1 in zip(seg, seg[1:]):
        if _corner_stop(s0[1], s1[1]):
            runs.append(cur)
            cur = []
        cur.append(s1)
    runs.append(cur)
    specs = [(r, *_run(lim, r)) for r in runs]
    T = sum(x[-1] for x in specs)
    scale = max(1.0, min_time / T) if T > 0 else 1.0
    times = list(np.arange(dt, T * scale, dt)) + [T * scale]
    points = []
    for t in times:
        t = min(t / scale, T)
        for r, total, vs, as_, Tr in specs:  # the run at t
            if t <= Tr or r is specs[-1][0]:
                break
            t -= Tr
        s = _trapezoid_s(min(t, Tr), total, vs, as_, Tr)
        lengths = np.array([np.linalg.norm(d) for _, d in r])
        cum = np.concatenate([[0.0], np.cumsum(lengths)])
        k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(r) - 1)
        p, d = r[k]
        points.append(p + d * min(1.0, (s - cum[k]) / lengths[k]))
    points[-1] = w[-1]
    return [float(t) for t in times], points


class RateLimiter:
    """per joint speed / acceleration limiter (the limits at the current output pose): brakes to stop on a still
    target; a target that comes back faster than the joint can brake is overshot and returned to within the limits
    (P7-0b: stopping dead on it stepped the speed by up to 2.6 rad/s)"""

    def __init__(self, lim):
        self.lim = lim
        self.q, self.v = None, None

    @staticmethod
    def stop_speed(dist, dv, dt):
        """largest speed that stops exactly at dist in steps of dt, the speed falling by at most dv per step:
        v = n dv + r covers dt ((n + 1) r + dv n (n + 1) / 2) (P7-0d: the continuous sqrt(2 a d), capped at d / dt,
        arrived at full speed and stopped in one step, up to 1.75 a dt)"""
        fin = np.isfinite(dv)
        dvf = np.where(fin, dv, 1.0)
        n = np.floor((np.sqrt(1 + 8 * dist / (dvf * dt)) - 1) / 2)
        r = (dist / dt - dvf * n * (n + 1) / 2) / (n + 1)
        return np.where(fin, n * dvf + np.clip(r, 0.0, dvf), dist / dt)

    def reset(self, q):
        self.q = np.array(q, float)
        self.v = np.zeros_like(self.q)

    def step(self, target, dt):
        target = np.asarray(target, float)
        if self.q is None:
            self.reset(target)
            return self.q.copy()
        vmax, amax = self.lim.limits(self.q)
        e = target - self.q
        dv = np.where(np.isfinite(amax), amax * dt, np.inf)
        # largest speed that can still stop on the target, then the acceleration limit
        v_stop = np.sign(e) * np.minimum(vmax, self.stop_speed(np.abs(e), dv, dt))
        v = np.clip(v_stop, self.v - dv, self.v + dv)
        q = self.q + v * dt
        # passed the target at a speed it can lose in one step: stop on it; faster: overshoot, come back next steps.
        # The speed is the step actually taken (P7-0c: a speed of 0 there let the next step reverse by 2 a dt)
        done = (np.sign(target - q) != np.sign(e)) & (np.abs(e / dt - self.v) <= dv)
        q[done] = target[done]
        v[done] = e[done] / dt
        self.q, self.v = q, v
        return self.q.copy()

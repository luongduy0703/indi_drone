"""Fixed arm scenarios (arm_motion mode 1) from config/arm_scenarios.yaml, pure python: a scenario is a list of
segments turned into one arm trajectory and one gripper trajectory sampled every dt (same start time), so a run
repeats exactly.

Segment types (time in s, angles in rad, joints by URDF name):
  move   {pose: <name> | joints: {J: q}, time}     linear ramp to the pose (unlisted joints keep their value)
  step   {joint, delta | value}                     jump (one sample: the controller's own limits shape it)
  hold   {time}                                     keep the last position
  sine   {joint, amplitude, freq, cycles}           q0 + A sin(2 pi f t) around the current value
  grip   {value, time}                              gripper ramp (0 open, 1 closed), the arm keeps still
"""

import math

ARM_JOINTS = ["Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4"]
GRIPPER_JOINT = "Revolute_Joint_Active"


class ScenarioError(ValueError):
    pass


def build(segments, poses, q_start, grip_start=0.0, dt=0.02):
    """-> (t, arm, t_grip, grip): sample times [s], arm joint vectors (ARM_JOINTS order), gripper samples"""
    q = [float(q_start.get(j, 0.0)) for j in ARM_JOINTS]
    g = float(grip_start)
    t_now = 0.0
    t, arm, t_grip, grip = [0.0], [list(q)], [0.0], [g]

    def emit(times_values):
        nonlocal q, t_now
        for tt, qq in times_values:
            t.append(t_now + tt)
            arm.append(list(qq))
        if times_values:
            t_now += times_values[-1][0]
            q = list(times_values[-1][1])

    for i, s in enumerate(segments):
        kind = s.get("type")
        if kind == "move":
            target = dict(poses[s["pose"]]) if "pose" in s else {}
            target.update(s.get("joints", {}))
            unknown = set(target) - set(ARM_JOINTS)
            if unknown:
                raise ScenarioError(f"segment {i}: unknown joints {sorted(unknown)}")
            q1 = [float(target.get(j, q[k])) for k, j in enumerate(ARM_JOINTS)]
            n = max(1, round(s["time"] / dt))
            emit([((k + 1) * s["time"] / n, [a + (b - a) * (k + 1) / n for a, b in zip(q, q1)]) for k in range(n)])
        elif kind == "step":
            k = ARM_JOINTS.index(s["joint"])
            q1 = list(q)
            q1[k] = float(s["value"]) if "value" in s else q[k] + float(s["delta"])
            emit([(dt, q1)])
        elif kind == "hold":
            n = max(1, round(s["time"] / dt))
            emit([((k + 1) * s["time"] / n, list(q)) for k in range(n)])
        elif kind == "sine":
            k = ARM_JOINTS.index(s["joint"])
            dur = s["cycles"] / s["freq"]
            n = max(1, round(dur / dt))
            q0 = q[k]
            pts = []
            for m in range(n):
                tt = (m + 1) * dur / n
                qq = list(q)
                qq[k] = q0 + s["amplitude"] * math.sin(2 * math.pi * s["freq"] * tt)
                pts.append((tt, qq))
            emit(pts)
        elif kind == "grip":
            n = max(1, round(s["time"] / dt))
            g0, g1 = g, float(s["value"])
            for m in range(n):
                t_grip.append(t_now + (m + 1) * s["time"] / n)
                grip.append(g0 + (g1 - g0) * (m + 1) / n)
            g = g1
            emit([((m + 1) * s["time"] / n, list(q)) for m in range(n)])  # the arm waits
        else:
            raise ScenarioError(f"segment {i}: unknown type {kind!r}")
    if t_grip[-1] < t[-1]:
        t_grip.append(t[-1])
        grip.append(g)
    return t, arm, t_grip, grip


def check_limits(arm, limits):
    """raise if a sample leaves the URDF joint limits {name: (lo, hi)}"""
    for k, j in enumerate(ARM_JOINTS):
        lo, hi = limits.get(j, (-math.inf, math.inf))
        bad = [q[k] for q in arm if not lo - 1e-6 <= q[k] <= hi + 1e-6]
        if bad:
            raise ScenarioError(f"{j} leaves its limits [{lo:.3f}, {hi:.3f}]: {bad[0]:.3f}")

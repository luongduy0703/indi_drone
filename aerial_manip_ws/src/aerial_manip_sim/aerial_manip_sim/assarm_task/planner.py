"""Pick-and-place motion plan (a list of joint-space moves) with a table-clearance check along every move.

Drone copy (aerial_manip_sim): every move is also checked against the drone (landing gear, body) when
PlanParams.obstacle is set: a callable (arm angles, gripper) -> (distance m, arm link, drone part), see
aerial_manip_sim.obstacles; the plan fails if any sample comes closer than obstacle_clearance.
Round 4: when PlanParams.table_links is set (callable (arm angles, gripper) -> (height of the lowest sample of every
arm link but the fingers above the table, link), obstacles.ArmTableClearance), every move outside the grasp phase
(the transits: above object, above home point, rest) must keep those links link_clearance above the table, and the
fingers as well: the drone's height error (wrist / gear contacts flipped the drone in round 3). The grasp phase (the
vertical moves and the gripper actions, task_manager GRASP_STEPS) keeps the original finger check (min_clearance):
there the wrist has to come within a few cm of the table to reach the object, and with the drone low the fingers
touch first (task_manager allows finger contacts during these steps only).
"""
from dataclasses import dataclass, field

import numpy as np

from aerial_manip_sim.assarm_task.kinematics import ARM_JOINTS, GRIPPER_JOINT

# Corners of the finger collision boxes (assarm.xacro) in their link frames.
_BOX = {'Gripper_Left_1': np.array([0.0035, 0.0032, -0.0288]),
        'Gripper_Right_1': np.array([-0.0035, 0.0032, -0.0288])}
_HALF = np.array([0.0105, 0.009, 0.03575])
_CORNERS = {link: [c + _HALF * np.array(s) for s in np.ndindex(2, 2, 2) for s in [np.array(s) * 2 - 1]]
            for link, c in _BOX.items()}
# Denser sample of each finger box for checking against the object (a 50 mm ball fits between corners).
_SURFACE = {link: [c + _HALF * np.array([sx, sy, sz]) for sx in (-1, 0, 1) for sy in (-1, 0, 1)
                   for sz in np.linspace(-1, 1, 6)] for link, c in _BOX.items()}


@dataclass
class PlanParams:
    rest: list = field(default_factory=lambda: [0.0, 0.0, -1.2, 0.0])
    gripper_open: float = 0.0
    gripper_closed: float = 1.0
    gripper_release: float = 0.5      # open only part-way on release: opening swings the pads up/out
    approach_height: float = 0.05     # wanted tool height above the object centre before descending
    place_lift: float = 0.008         # release this far above the table: lower and the ball,
                                      # which slips a little in the grip, is squeezed out sideways
    vertical_step: float = 0.01       # descents/lifts follow a vertical line through IK points this far apart
    back_off: float = 0.03            # after releasing, slide back along the gripper's own axis this far
    min_clearance: float = 0.002      # lowest finger corner above the table while descending/grasping
    transit_clearance: float = 0.02   # ... while moving between places (the carried ball hangs lower)
    fold_j3: float = -1.5708          # elbow folded fully for transits that would otherwise dip
    max_grasp_raise: float = 0.015    # how far the grasp may be raised to keep that clearance
    object_radius: float = 0.025      # the object is treated as a sphere of this radius ...
    object_margin: float = 0.005      # ... plus this margin, which fingers must not enter in transit
    joint_speed: float = 0.8          # rad/s for the joint that moves furthest
    min_move_time: float = 1.0
    gripper_time: float = 1.0
    obstacle: object = None           # drone copy: callable (arm, gripper) -> (distance, arm link, drone part)
    obstacle_clearance: float = 0.01  # m between the arm and the drone along every move
    table_links: object = None        # drone copy: callable (arm, gripper) -> (lowest non-finger height, link)
    link_clearance: float = 0.0       # m, every link above the table along the transits (height error)


@dataclass
class Step:
    group: str          # 'arm' or 'gripper'
    label: str
    positions: list     # final joint positions
    duration: float
    via: list = field(default_factory=list)   # intermediate joint positions, evenly spaced in time


def lowest_finger_z(model, arm, gripper):
    q = dict(zip(ARM_JOINTS, arm))
    q[GRIPPER_JOINT] = gripper
    best = np.inf
    for link, corners in _CORNERS.items():
        t = model.link_transform(link, q)
        best = min(best, np.min(np.asarray(corners) @ t[2, :3] + t[2, 3]))
    return best


def finger_object_distance(model, arm, gripper, centre):
    """Closest finger sample point to the object centre."""
    q = dict(zip(ARM_JOINTS, arm))
    q[GRIPPER_JOINT] = gripper
    best = np.inf
    for link, pts in _SURFACE.items():
        t = model.link_transform(link, q)
        world = np.asarray(pts) @ t[:3, :3].T + t[:3, 3]
        best = min(best, np.min(np.linalg.norm(world - centre, axis=1)))
    return best


def _segment_object_distance(model, arm0, arm1, grip, centre, samples=12):
    return min(finger_object_distance(model, [a + (b - a) * s for a, b in zip(arm0, arm1)], grip, centre)
               for s in np.linspace(0, 1, samples))


def _segment_clearance(model, arm0, arm1, grip0, grip1, samples=12):
    worst = np.inf
    for s in np.linspace(0, 1, samples):
        arm = [a + (b - a) * s for a, b in zip(arm0, arm1)]
        worst = min(worst, lowest_finger_z(model, arm, grip0 + (grip1 - grip0) * s))
    return worst


class PlanError(RuntimeError):
    pass


def _check_obstacle(p, label, arm0, arm1, grip0, grip1=None, samples=12):
    """drone copy: raise PlanError if the move arm0 -> arm1 comes closer than obstacle_clearance to the drone"""
    if p.obstacle is None:
        return
    grip1 = grip0 if grip1 is None else grip1
    for s in np.linspace(0, 1, samples if not np.allclose(arm0, arm1) else 2):
        d, link, part = p.obstacle([a + (b - a) * s for a, b in zip(arm0, arm1)], grip0 + (grip1 - grip0) * s)
        if d < p.obstacle_clearance:
            raise PlanError(f'"{label}" would bring {link} {d * 1000:.1f} mm from the drone ({part})')


def _check_links(p, label, arm0, arm1, grip0, grip1=None, samples=12):
    """drone copy: raise PlanError if the move arm0 -> arm1 brings a non-finger link closer than link_clearance
    to the table"""
    if p.table_links is None:
        return
    grip1 = grip0 if grip1 is None else grip1
    for s in np.linspace(0, 1, samples if not np.allclose(arm0, arm1) else 2):
        z, link = p.table_links([a + (b - a) * s for a, b in zip(arm0, arm1)], grip0 + (grip1 - grip0) * s)
        if z < p.link_clearance:
            raise PlanError(f'"{label}" would bring {link} {z * 1000:.1f} mm from the table '
                            f'(needs {p.link_clearance * 1000:.0f} mm)')


def plan_pick_and_place(model, obj, home, params=PlanParams()):
    """Steps that pick the object centred at obj (x, y, z) and put it down centred at home (x, y, z)."""
    obj, home = np.asarray(obj, dtype=float), np.asarray(home, dtype=float)
    pick = _grasp_and_approach(model, obj, params, 'object')
    place = _grasp_and_approach(model, [home[0], home[1], home[2] + params.place_lift], params, 'home point')

    p = params
    # (group, label, target, is_transit): transits may be rerouted through a folded elbow.
    moves = [
        ('gripper', 'open gripper', [p.gripper_open], False),
        ('arm', 'above object', pick['approach'], 'object'),
        ('arm', 'down to object', pick['down'], 'vertical'),
        ('gripper', 'close gripper', [p.gripper_closed], False),
        ('arm', 'lift object', pick['up'], 'vertical'),
        ('arm', 'above home point', place['approach'], 'carrying'),
        ('arm', 'down to home point', place['down'], 'vertical'),
        ('gripper', 'release', [p.gripper_release], False),
        ('arm', 'back off', _back_off(model, place['grasp'], p), 'vertical'),
        ('arm', 'rest', list(p.rest), 'home'),
    ]

    steps, arm, grip = [], list(p.rest), p.gripper_open
    for group, label, target, transit in moves:
        if group == 'gripper':
            clearance = _segment_clearance(model, arm, arm, grip, target[0])
            if clearance < p.min_clearance:
                raise PlanError(f'"{label}" would bring a finger {clearance * 1000:.1f} mm from the table')
            _check_obstacle(p, label, arm, arm, grip, target[0])
            steps.append(Step(group, label, [float(target[0])], float(p.gripper_time)))
            grip = target[0]
            continue
        if transit == 'vertical':
            # straight up/down: a list of IK solutions along the vertical line
            path = target
            clearance = min(_segment_clearance(model, a, b, grip, grip, samples=4)
                            for a, b in zip([arm] + path[:-1], path))
            if clearance < p.min_clearance:
                raise PlanError(f'"{label}" would bring a finger {clearance * 1000:.1f} mm from the table')
            for a, b in zip([arm] + path[:-1], path):
                _check_obstacle(p, label, a, b, grip, samples=4)
            duration = sum(_move_time(a, b, p, minimum=0.25) for a, b in zip([arm] + path[:-1], path))
            steps.append(Step('arm', label, [float(v) for v in path[-1]], float(max(duration, p.min_move_time)),
                              via=[[float(v) for v in wp] for wp in path[:-1]]))
            arm = path[-1]
            continue
        if transit:
            # object to keep clear of: still on the table, just put down at home, or in the gripper
            avoid = {'object': obj, 'home': home, 'carrying': None}[transit]
            waypoints = _transit(model, arm, target, grip, p, label, avoid)
        else:
            clearance = _segment_clearance(model, arm, target, grip, grip)
            if clearance < p.min_clearance:
                raise PlanError(f'"{label}" would bring a finger {clearance * 1000:.1f} mm from the table')
            _check_obstacle(p, label, arm, target, grip)
            _check_links(p, label, arm, target, grip)
            waypoints = [target]
        for i, wp in enumerate(waypoints):
            name = label if i == len(waypoints) - 1 else f'{label} (fold elbow)'
            steps.append(Step('arm', name, [float(v) for v in wp], _move_time(arm, wp, p)))
            arm = wp
    return steps


def _back_off(model, grasp, p, steps=3):
    """IK points sliding the tool back along the gripper axis (wrist -> pads) by p.back_off.

    A vertical lift drags a tilted finger across the ball it just put down; backing out along the
    fingers' own direction lets them slide off. Falls back to the vertical lift if out of reach.
    """
    q = dict(zip(ARM_JOINTS, grasp))
    wrist, _ = model.joint_frame(ARM_JOINTS[3], q)
    tool = model.tool_point(grasp)
    axis = (tool - wrist) / np.linalg.norm(tool - wrist)
    path = [model.inverse(tool - axis * p.back_off * k / steps) for k in range(1, steps + 1)]
    if any(wp is None for wp in path):
        raise PlanError('cannot back the gripper off the object after releasing it')
    return path


def _move_time(a, b, p, minimum=None):
    floor = p.min_move_time if minimum is None else minimum
    return float(max(floor, max(abs(x - y) for x, y in zip(a, b)) / p.joint_speed))


def _transit(model, start, goal, grip, p, label, avoid):
    """Direct move if it stays clear of the table and the object, otherwise fold the elbow, swing,
    and unfold."""
    keep_out = p.object_radius + p.object_margin

    def clear(path, table_min):
        segments = list(zip(path, path[1:]))
        table = min(_segment_clearance(model, a, b, grip, grip) for a, b in segments)
        obstacle = np.inf if avoid is None else \
            min(_segment_object_distance(model, a, b, grip, avoid) for a, b in segments)
        return table >= table_min and obstacle >= keep_out, table, obstacle

    def drone_clear(path):
        try:
            for a, b in zip(path, path[1:]):
                _check_obstacle(p, label, a, b, grip)
                _check_links(p, label, a, b, grip)
        except PlanError as e:
            return e
        return None

    ok, _, _ = clear([start, goal], max(p.transit_clearance, p.link_clearance))
    if ok and drone_clear([start, goal]) is None:
        return [goal]
    folded_start = [start[0], start[1], p.fold_j3, start[3]]
    folded_goal = [goal[0], goal[1], p.fold_j3, goal[3]]
    path = [start, folded_start, folded_goal, goal]
    ok, table, obstacle = clear(path, max(p.min_clearance, p.link_clearance))
    if not ok:
        raise PlanError(f'"{label}": no safe path (finger {table * 1000:.1f} mm from the table, '
                        f'{(obstacle - p.object_radius) * 1000:.1f} mm from the object)')
    blocked = drone_clear(path)
    if blocked is not None:
        raise PlanError(f'no path clear of the drone: {blocked}')
    return [wp for wp, prev in zip(path[1:], path) if not np.allclose(wp, prev)]


def _grasp_and_approach(model, centre, params, what):
    """Grasp pose (raised if the fingers would touch the table), the highest approach pose above it,
    and the vertical paths between them (IK points every vertical_step)."""
    x, y, z = centre
    grasp, grasp_z = None, None
    for raise_by in np.arange(0.0, params.max_grasp_raise + 1e-9, 0.001):
        q = model.inverse([x, y, z + raise_by])
        if q is None:
            continue
        open_ok = lowest_finger_z(model, q, params.gripper_open) >= params.min_clearance
        closed_ok = lowest_finger_z(model, q, params.gripper_closed) >= params.min_clearance
        if open_ok and closed_ok:
            grasp, grasp_z = q, z + raise_by
            break
    if grasp is None:
        raise PlanError(f'{what} at ({x:+.3f}, {y:+.3f}) is out of reach')
    high = model.inverse_highest([x, y], grasp_z, z + params.approach_height)
    approach, approach_z = (high[0], high[1]) if high is not None else (grasp, grasp_z)

    heights = list(np.arange(approach_z - params.vertical_step, grasp_z, -params.vertical_step)) + [grasp_z]
    down = [model.inverse([x, y, h]) for h in heights]
    if any(q is None for q in down):
        raise PlanError(f'{what} at ({x:+.3f}, {y:+.3f}): no straight vertical path')
    down[-1] = grasp
    up = list(reversed(down[:-1])) + [approach]
    return {'grasp': grasp, 'approach': approach, 'down': down, 'up': up}

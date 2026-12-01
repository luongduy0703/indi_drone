"""pytest test/test_obstacles.py (needs the generated indi_sim model: python3 gz/f450_arm/make_f450_arm.py)"""

from pathlib import Path

import pytest
import yaml

from aerial_manip_sim.arm_model import ArmModel
from aerial_manip_sim.obstacles import DroneObstacles

URDF = Path.home() / "INDI_drone/indi_sim/gz/models/f450_arm/arm_f450.urdf"
CFG = yaml.safe_load(open(Path(__file__).parents[1] / "config" / "f450_obstacles.yaml"))
HOME = {"Revolute_Joint_1": 0.0, "Revolute_Joint_2": 0.523599, "Revolute_Joint_3": -1.570796}
pytestmark = pytest.mark.skipif(not URDF.exists(), reason="f450_arm model not generated")


def test_home_is_clear_and_j1_runs_into_the_leg():
    o = DroneObstacles(URDF.read_text(), CFG)
    assert o(HOME)[0] > 0.02
    d, link, part = o({**HOME, "Revolute_Joint_1": 0.9})  # gz with self_collide stops J1 at 0.872 rad
    assert d == 0.0 and part == "leg -y"


def test_task_frame_gives_the_same_distance():
    urdf = URDF.read_text()
    off = [0.0, 0.0, -0.17]
    a = DroneObstacles(urdf, CFG)
    b = DroneObstacles(ArmModel(urdf).with_world_root(urdf, off), CFG, off)
    q = {**HOME, "Revolute_Joint_1": 0.6}
    assert abs(a(q)[0] - b(q)[0]) < 1e-9


def test_grasp_pose_of_round_2_hits_the_gear():
    assert DroneObstacles(URDF.read_text(), CFG)(
        {"Revolute_Joint_1": -1.3, "Revolute_Joint_2": 1.2, "Revolute_Joint_3": -1.3})[0] == 0.0


def test_table_clearance_excludes_the_fingers():
    from aerial_manip_sim.obstacles import FINGERS, ArmTableClearance
    urdf = URDF.read_text()
    world = ArmModel(urdf).with_world_root(urdf, [0.0, 0.0, -0.17])
    q = {"Revolute_Joint_1": 0.0, "Revolute_Joint_2": 0.0, "Revolute_Joint_3": -1.2}
    z, link = ArmTableClearance(world)(q)
    z_all, _ = ArmTableClearance(world, exclude=())(q)
    assert link not in FINGERS and z_all <= z


def test_planner_refuses_a_move_that_brings_a_link_to_the_table():
    from aerial_manip_sim.assarm_task.planner import PlanError, PlanParams, _check_links
    p = PlanParams(table_links=lambda arm, grip: (0.01 if arm[1] > 0.5 else 0.10, "Servo5_1"), link_clearance=0.02)
    _check_links(p, "ok", [0, 0, -1.2, 0], [0, 0.4, -1.2, 0], 0.0)
    with pytest.raises(PlanError, match="Servo5_1"):
        _check_links(p, "down", [0, 0, -1.2, 0], [0, 1.0, -1.2, 0], 0.0)

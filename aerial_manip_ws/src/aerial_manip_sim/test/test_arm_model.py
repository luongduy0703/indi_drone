"""pytest test/test_arm_model.py (needs the generated indi_sim/gz/models/f450_arm/arm_f450.urdf)"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from aerial_manip_sim.arm_model import ArmModel

URDF = Path.home() / "INDI_drone" / "indi_sim" / "gz" / "models" / "f450_arm" / "arm_f450.urdf"
pytestmark = pytest.mark.skipif(not URDF.exists(), reason="f450_arm model not generated")


def urdf_mass(text):
    """sum of the <inertial><mass> of all links, read independently of ArmModel (no hard-coded value: the arm
    description changes, e.g. 0.496 -> 0.517 kg with the gripper update)"""
    return sum(float(m.get("value")) for m in ET.fromstring(text).findall("link/inertial/mass"))


def test_root_mass_and_com_match_the_generator():
    text = URDF.read_text()
    m = ArmModel(text)
    assert m.root == "arm_base_link" and m.mass == pytest.approx(urdf_mass(text), rel=1e-9)
    assert 0.3 < m.mass < 0.8  # plausible for the CoVip arm
    # neutral pose: the arm hangs below its base, CoM well under the J1 axis (Part A table: 0.88 cm off)
    c = m.com({})
    assert np.hypot(c[0], c[1]) < 0.02


def test_world_root_wraps_the_tree():
    text = URDF.read_text()
    m = ArmModel(text)
    w = ArmModel(m.with_world_root(text, (0, 0, -0.17)))
    assert w.root == "world"
    assert w.frames({})["arm_base_link"][1] == pytest.approx([0, 0, -0.17])
    assert w.com({}) == pytest.approx(m.com({}) + [0, 0, -0.17])


def test_bodies_composite_matches_mass_and_com():
    from aerial_manip_sim.arm_model import composite
    m = ArmModel(URDF.read_text())
    q = {"Revolute_Joint_1": 0.4, "Revolute_Joint_2": 1.0, "Revolute_Joint_3": -0.5}
    mass, com, inertia = composite(m.bodies(q))
    assert mass == pytest.approx(m.mass)
    assert com == pytest.approx(m.com(q), abs=1e-9)
    assert np.allclose(inertia, inertia.T) and np.all(np.linalg.eigvalsh(inertia) > 0)

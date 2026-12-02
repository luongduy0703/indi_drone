"""pytest test/test_indi_arm_model.py: companion J(q) mass model (needs the generated f450_arm model and the exported
config/indi_arm_model.yaml, indi_sim/export_arm_mass_model.py)"""

from pathlib import Path

import numpy as np
import pytest
import yaml

CFG = Path(__file__).resolve().parents[1] / "config" / "indi_arm_model.yaml"
URDF = Path.home() / "INDI_drone" / "indi_sim" / "gz" / "models" / "f450_arm" / "arm_f450.urdf"
pytestmark = pytest.mark.skipif(not (CFG.exists() and URDF.exists()), reason="f450_arm model not generated")

J = ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4")


@pytest.fixture(scope="module")
def model():
    from aerial_manip_sim.indi_arm_model import MassModel
    return MassModel(yaml.safe_load(CFG.read_text()), URDF.read_text())


def q(*deg):
    return dict(zip(J, np.radians(deg)))


def test_total_mass_and_frd(model):
    m, c, inertia, _ = model.properties(q(0, 30, -90, 0))
    assert m == pytest.approx(model.fixed[0] + model.arm.mass)
    assert m == pytest.approx(2.5, abs=0.01)                      # f450_arm take-off mass
    assert np.allclose(inertia, inertia.T) and np.all(np.linalg.eigvalsh(inertia) > 0)
    # arm below the frame: CoM below the frame centre, FRD z positive down
    assert c[2] > 0


def test_sideways_arm_moves_com_and_couples_axes(model):
    _, c0, i0, _ = model.properties(q(0, 0, 0, 0))
    _, c1, i1, _ = model.properties(q(90, 90, 0, 0))
    assert np.linalg.norm(c1[:2] - c0[:2]) > 0.02                  # CoM shifts several cm
    assert abs(i1[1, 2]) > 5 * abs(i0[1, 2]) or abs(i1[0, 2]) > 5 * abs(i0[0, 2])


def test_payload_at_the_pads(model):
    m0, c0, _, _ = model.properties(q(0, 90, 0, 0))
    m1, c1, _, p = model.properties(q(0, 90, 0, 0), payload_mass=0.1)
    assert m1 == pytest.approx(m0 + 0.1)
    # the CoM moves towards the object by m_obj / m_total of the distance
    assert c1 == pytest.approx(c0 + 0.1 / m1 * (p - c0), abs=1e-9)

"""Shim: the A1 takeoff / landing sequencer lives in the aerial_manip_sim package (Phase 6 B), one source for
offboard_bridge and the MAVSDK test flights (x500_arm_flight.py). Works without sourcing the ROS workspace."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "INDI_drone" / "aerial_manip_ws" / "src" / "aerial_manip_sim"))

from aerial_manip_sim.sequence import Command, Sequencer  # noqa: E402,F401

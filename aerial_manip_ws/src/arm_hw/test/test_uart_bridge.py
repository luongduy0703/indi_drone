"""BridgeCore (uart_bridge.py): mapping, line formats, watchdog."""
import math

import pytest

from arm_hw.uart_bridge import BridgeCore


def test_mapping_covip_convention():
    c = BridgeCore()
    assert c.set_line([0, 0, 0, 0]) == "SET 90.00 90.00 90.00 90.00"
    line = c.command(0.0, [math.radians(10.25), -math.radians(30), 0.5, -1.2])
    d = [float(v) for v in line.split()[1:]]
    assert d[:2] == [100.25, 60.0]
    assert c.to_joint_rad(d) == pytest.approx([math.radians(10.25), -math.radians(30), 0.5, -1.2], abs=1e-4)


def test_gripper_added_after_goal():
    c = BridgeCore()
    assert c.gripper(0.5) is None  # no arm command yet
    c2 = BridgeCore()
    c2.command(0.0, [0, 0, 0, 0])
    assert c2.gripper(math.radians(40)) == "SET 90.00 90.00 90.00 90.00 40.00"
    assert c2.command(0.02, [0, 0, 0, 0]).endswith(" 40.00")


def test_out_of_range_rejected():
    with pytest.raises(ValueError):
        BridgeCore().command(0.0, [math.radians(95), 0, 0, 0])


def test_watchdog_hold_once_and_resume():
    c = BridgeCore(watchdog_s=0.2)
    assert c.tick(10.0) is None  # not armed before the first command
    c.command(0.0, [0, 0, 0, 0])
    assert c.tick(0.19) is None
    assert c.tick(0.21) == "HOLD"
    assert c.tick(0.5) is None and c.hold
    c.command(0.6, [0, 0, 0, 0])
    assert not c.hold and c.tick(0.7) is None and c.tick(0.81) == "HOLD"


def test_parse_feedback_and_other_lines():
    c = BridgeCore()
    fb = c.parse("FB 90.00 100.00 80.50 90.00 25.0 | ADC 1616 3500 3100 3332 | T 12345 17 | CMD 1505 1582 1394 1500 778")
    assert fb["q"] == pytest.approx([0.0, math.radians(10), math.radians(-9.5), 0.0])
    assert fb["adc_mv"] == [1616, 3500, 3100, 3332] and fb["t_ms"] == 12345 and fb["n_cmd"] == 17
    assert fb["cmd_us"] == [1505, 1582, 1394, 1500, 778]
    old = c.parse("FB 90.0 90.0 90.0 90.0 0.0 | ADC 1616 3220 3332 3332")  # old firmware line
    assert old["q"] == pytest.approx([0, 0, 0, 0]) and "t_ms" not in old
    assert c.parse("OK VMAX 150.0 150.0 150.0 150.0 100.0") is None
    assert c.parse("FB garbage") is None

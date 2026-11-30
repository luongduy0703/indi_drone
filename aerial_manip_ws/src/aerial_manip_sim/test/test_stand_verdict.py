from aerial_manip_sim.stand_verdict import median, range_vote, verdict

LONG = 0.158 + 0.155   # stand_z with gear_ext 0.155
STD = 0.158


def test_median_skips_invalid():
    assert median([0.5, None, float("nan"), 0.1, 0.3]) == 0.3
    assert median([]) is None


def test_long_gear_both_readings_on_stand():
    # 2026-10-29 gear_touch logs: before 0.107 (wall top), after 0.107 or 0.510 (floor beside the stand)
    assert range_vote(0.106, 0.107, LONG) == "on"
    assert range_vote(0.510, 0.107, LONG) == "on"
    assert range_vote(0.355, 0.107, LONG) == "off"   # level on the floor: 0.20 + gear_ext


def test_standard_gear_floor():
    assert range_vote(0.355, 0.355, STD) == "on"
    assert range_vote(0.226, 0.355, STD) == "off"    # c_floor logs (beside the stand, slightly tilted)
    assert range_vote(None, 0.355, STD) is None


def test_off_only_when_sources_agree():
    v = verdict(True, True, 0.0, 3.0, False, 0.510, 0.107, LONG, 0.006, 0.0)
    assert v["on_stand"] and not v["uncertain"]
    v = verdict(True, True, 0.0, 3.0, False, 0.226, 0.355, STD, 0.01, 0.0)   # range off, estimate on
    assert v["on_stand"] and v["uncertain"]
    v = verdict(True, True, 0.0, 3.0, False, 0.226, 0.355, STD, 1.9, 0.15)   # both off
    assert not v["on_stand"] and v["off_stand"]
    v = verdict(True, True, 0.0, 3.0, False, None, 0.355, STD, 1.9, 0.15)    # range silent, estimate off
    assert not v["on_stand"]


def test_attitude_decides():
    v = verdict(True, True, 0.0, 75.0, False, 0.355, 0.355, STD, 0.01, 0.0)   # flipped on the way
    assert not v["on_stand"] and v["flipped"]
    v = verdict(False, True, 0.0, 3.0, False, 0.355, 0.355, STD, 0.01, 0.0)
    assert not v["on_stand"]

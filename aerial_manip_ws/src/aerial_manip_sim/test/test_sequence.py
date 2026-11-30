"""pytest test/test_sequence.py"""

from aerial_manip_sim.sequence import Sequencer


def run(seq, pos, t0, t1, released=True, armed=True, arm_err=0.0, dt=0.05):
    t, cmd = t0, None
    while t < t1:
        cmd = seq.update(t, pos(t) if callable(pos) else pos, released, armed, arm_err)
        t += dt
    return cmd


def test_arm_locked_until_height_and_takeoff_release():
    s = Sequencer(stand_ne=(0, 0), wall_top=0.25)
    assert not run(s, (0, 0, 0), 0, 1).arm_unlocked
    s.takeoff(1)
    assert not run(s, (0, 0, -0.2), 1, 2).arm_unlocked        # too low
    assert not run(s, (0, 0, -0.5), 2, 3, released=False).arm_unlocked  # INDI takeoff hold not released
    run(s, (0, 0, -0.5), 3, 3.1)
    assert s.state == "AIRBORNE" and s.update(3.2, (0, 0, -0.5), True, True, 0).arm_unlocked


def test_landing_waits_for_arm_home_then_settles():
    s = Sequencer(stand_ne=(0, 0), wall_top=0.25, settle_time=1.0)
    s.takeoff(0)
    run(s, (0, 0, -1.3), 0, 1)
    s.request_landing(1)
    cmd = run(s, (0, 0, -1.3), 1, 3, arm_err=0.2)
    assert s.state == "ARM_HOMING" and cmd.arm_home and not cmd.arm_unlocked
    run(s, (0, 0, -1.3), 3, 3.1, arm_err=0.01)
    assert s.state == "ALIGN"
    run(s, (0.10, 0, -1.3), 3.1, 6)                             # outside the tolerance: no descent
    assert s.state == "ALIGN"
    run(s, (0.01, 0, -1.3), 6, 6.5)
    assert s.state == "ALIGN"                                   # inside, but not for settle_time yet
    run(s, (0.01, 0, -1.3), 6.5, 7.2)
    assert s.state == "DESCEND"


def test_descent_stops_and_realigns_then_commits():
    s = Sequencer(stand_ne=(0, 0), wall_top=0.25, settle_time=0.0, descent_speed=0.5)
    s.takeoff(0)
    run(s, (0, 0, -1.3), 0, 0.2)
    s.request_landing(0.2)
    run(s, (0, 0, -1.3), 0.2, 0.5)
    assert s.state == "DESCEND"
    z = [-1.3]

    def follow(t):
        return (0.0, 0.0, z[0])

    for _ in range(10):  # follow the setpoint down a bit
        cmd = s.update(0.6 + _ * 0.05, follow(0), True, True, 0)
        z[0] = cmd.setpoint[2]
    cmd = s.update(1.2, (0.08, 0.0, z[0]), True, True, 0)      # pushed sideways
    assert s.state == "REALIGN" and cmd.setpoint[2] == z[0] and not cmd.land
    run(s, (0.0, 0.0, z[0]), 1.3, 1.4)
    assert s.state in ("ALIGN", "DESCEND")
    for i in range(200):
        cmd = s.update(1.5 + i * 0.05, (0.0, 0.0, z[0]), True, True, 0)
        if cmd.setpoint:
            z[0] = cmd.setpoint[2]
        if cmd.land:
            break
    assert s.state == "COMMIT" and -z[0] <= s.commit_height + 0.05
    s.update(20, (0, 0, 0), True, False, 0)
    assert s.state == "LANDED"


def test_no_tolerance_check_after_commit():
    s = Sequencer(stand_ne=(0, 0), wall_top=0.25)
    s.state = "COMMIT"
    cmd = s.update(0, (0.2, 0.2, -0.1), True, True, 0)          # walls push the drone: keep landing
    assert s.state == "COMMIT" and cmd.land


def test_align_timeout_climbs_then_aborts_after_three_attempts():
    s = Sequencer(stand_ne=(0, 0), wall_top=0.25, tolerance_xy=0.02, align_timeout=15.0, retry_climb=0.3,
                  max_attempts=3)
    s.takeoff(0)
    run(s, (0, 0, -1.0), 0, 0.2)
    s.request_landing(0.2)
    run(s, (0, 0, -1.0), 0.2, 0.3)
    assert s.state == "ALIGN"
    s._z_sp = -0.6                                              # as if stopped low by a REALIGN
    cmd = run(s, (0.03, 0, -0.6), 0.3, 15.5)                    # never inside 2 cm
    assert s.state == "ALIGN" and s.failed_attempts == 1
    assert abs(cmd.setpoint[2] - (-0.9)) < 1e-9                 # climbed 0.3 m
    cmd = run(s, (0.03, 0, -0.9), 15.5, 30.6)
    assert s.failed_attempts == 2 and abs(cmd.setpoint[2] - (-1.0)) < 1e-9   # not above the landing start altitude
    cmd = run(s, (0.03, 0, -1.0), 30.6, 45.8)
    assert s.state == "ABORTED" and s.failed_attempts == 3
    assert cmd.setpoint == (0, 0, -1.0) and cmd.arm_home and not cmd.land and not cmd.arm_unlocked


def test_inside_tolerance_resets_nothing_but_descends_after_settle():
    s = Sequencer(stand_ne=(0, 0), wall_top=0.25, tolerance_xy=0.02, settle_time=1.0)
    s.takeoff(0)
    run(s, (0, 0, -1.0), 0, 0.2)
    s.request_landing(0.2)
    run(s, (0.015, 0, -1.0), 0.2, 1.1)
    assert s.state == "ALIGN"                                   # inside 2 cm but < 1 s
    run(s, (0.015, 0, -1.0), 1.1, 1.4)
    assert s.state == "DESCEND" and s.failed_attempts == 0


def test_arm_not_home_hovers_and_waits():
    s = Sequencer(stand_ne=(0, 0), wall_top=0.25, arm_home_timeout=10.0)
    s.takeoff(0)
    run(s, (0, 0, -1.3), 0, 1)
    s.request_landing(1)
    cmd = run(s, (0, 0, -1.3), 1, 10.9, arm_err=0.2)
    assert s.state == "ARM_HOMING"
    cmd = run(s, (0, 0, -1.3), 10.9, 30, arm_err=0.2)
    assert s.state == "HOMING_FAILED"                           # no descent, no landing on its own
    assert cmd.setpoint is None and not cmd.land and cmd.arm_home and not cmd.arm_unlocked
    run(s, (0, 0, -1.3), 30, 31, arm_err=0.01)                  # arm home late: still waits for a new request
    assert s.state == "HOMING_FAILED"
    s.request_landing(31)
    run(s, (0, 0, -1.3), 31, 31.2, arm_err=0.01)
    assert s.state == "ALIGN"

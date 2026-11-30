from types import SimpleNamespace

from aerial_manip_sim.checks import rate_mode_check


def status(mode, requested, fault=False):
    return SimpleNamespace(mode=mode, mode_requested=requested, fault=fault)


def test_no_status():
    assert not rate_mode_check(None, 1)[0]


def test_running_as_asked():
    assert rate_mode_check(status(1, 1), 1)[0]
    assert rate_mode_check(status(0, 0), 0)[0]


def test_nothing_asked_follows_the_parameter():
    assert rate_mode_check(status(1, 1), None)[0]
    assert not rate_mode_check(status(0, 1), None)[0]  # INDI asked by the parameter but PID running


def test_parameter_not_applied():
    ok, msg = rate_mode_check(status(0, 0), 1)
    assert not ok and "not applied" in msg


def test_parameter_applied_but_not_running():
    ok, msg = rate_mode_check(status(0, 1), 1)  # e.g. INDI geometry invalid
    assert not ok and "running PID" in msg


def test_fault_refuses_even_if_pid_asked():
    assert not rate_mode_check(status(0, 0, fault=True), 0)[0]


def test_stale_status_refuses():
    ok, msg = rate_mode_check(status(1, 1), 1, age=2.0)  # INDI geometry invalid: PX4 no longer publishes
    assert not ok and "old" in msg
    assert rate_mode_check(status(1, 1), 1, age=0.1)[0]

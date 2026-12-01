#!/usr/bin/env python3
"""f450_arm flights against a running SITL (f450_arm_sitl.py start, or through f450_arm_sitl.py <scenario>).

    hover  takeoff, hover, land (arm at home)
    sweep  hover with the arm home -> extended -> home (--move-time s each way, --hold-time s in each pose)
    cycle  Part A1: takeoff from the stand, arm unlocked by the sequencer (manip_sequence.py), arm out and back,
           landing on the stand (arm home confirmed, align, descend with the tolerance check, PX4 Land).
           --land-offset X Y: landing setpoint offset in the stand frame [m] (x along the skids), the stand
           walls have to correct it.

--altitude is relative to the takeoff point (f450_arm_sitl.py converts the height above the floor).
Arm, sequence and contact events (sim time = ULog time) go next to the ULog: logs/<tag>_<date>.arm.json.
"""

import os

# gz-msgs10 python (contact sensors) needs the pure python protobuf; must be set before any protobuf import
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import yaml  # noqa: E402

import sitl  # noqa: E402
from arm_client import ArmClient  # noqa: E402
from manip_sequence import Sequencer  # noqa: E402
from scenarios import Abort, Flight, OffboardError, connect, land, log, set_rate_mode, takeoff  # noqa: E402

try:
    from mavsdk_grpc.offboard import PositionNedYaw
except ImportError:  # MAVSDK-Python < 4
    from mavsdk.offboard import PositionNedYaw

STAND_CFG = sitl.SIM_DIR / "config" / "arm_stand.yaml"
STAND_DESIGN = sitl.GZ_DIR / "models" / "arm_stand" / "design.json"


class Telemetry:
    """position NED and armed / landed state for the sequencer"""

    def __init__(self, drone):
        self.pos = (0.0, 0.0, 0.0)
        self._tasks = [asyncio.ensure_future(self._position(drone))]

    async def _position(self, drone):
        async for p in drone.telemetry.position_velocity_ned():
            self.pos = (p.position.north_m, p.position.east_m, p.position.down_m)

    def stop(self):
        for t in self._tasks:
            t.cancel()


def log_transitions(seq, _done=[0]):
    for e in seq.events[_done[0]:]:
        log("sequence " + f"{e['from']} -> {e['to']} " + " ".join(f"{k}={v}" for k, v in e.items()
                                                                     if k not in ("t", "from", "to")))
    _done[0] = len(seq.events)


def takeoff_released(mode, flight):
    """INDI: landed hold and takeoff hold both released (indi_status, listener prints True / False); PID: in air"""
    if mode == 1:
        return all(sitl.listener_value("indi_status", f) == "False" for f in ("landed_hold", "takeoff_hold"))
    return flight.in_air


async def sweep(flight, arm, move_time, hold_time):
    arm.event("phase", phase="home_before")
    await flight.wait(hold_time)
    for pose, name in (("extended", "extended"), ("home", "home_after")):
        log(f"arm -> {pose} ({move_time:.1f} s)")
        arm.move(pose, move_time)
        await flight.wait(move_time)
        err = await asyncio.get_running_loop().run_in_executor(None, arm.wait_at, pose, 0.03, 5.0)
        log(f"arm at {pose}, joint error {err:.3f} rad")
        arm.event("phase", phase=name)
        await flight.wait(hold_time)
    arm.event("phase", phase="end")


async def cycle(flight, arm, args):
    drone = flight.drone
    loop = asyncio.get_running_loop()
    cfg = yaml.safe_load(open(STAND_CFG))
    design = json.loads(STAND_DESIGN.read_text())
    lc = cfg["landing"]
    # landing setpoint: stand centre (= takeoff point, local origin) + offset in the stand frame -> NED
    yaw = design["pose"][2]
    ox, oy = args.land_offset
    e_off, n_off = ox * math.cos(yaw) - oy * math.sin(yaw), ox * math.sin(yaw) + oy * math.cos(yaw)
    seq = Sequencer(stand_ne=(n_off, e_off), wall_top=design["wall_height"], tolerance_xy=lc["tolerance_xy"],
                    settle_time=lc["settle_time"], descent_speed=lc["descent_speed"],
                    commit_margin=lc["commit_margin"], arm_home_tolerance=lc["arm_home_tolerance"],
                    arm_unlock_margin=lc["arm_unlock_margin"], align_timeout=lc["align_timeout"],
                    retry_climb=lc["retry_climb"], max_attempts=lc["max_attempts"])
    tel = Telemetry(drone)
    # landing heading = heading on the stand before takeoff (same estimator heading bias as on the stand);
    # read from the stream, flight.attitude can still be the (0, 0, 0) default right after connecting
    async for a in drone.telemetry.attitude_euler():
        heading = a.yaw_deg
        break
    log(f"heading on the stand {heading:.1f} deg (landing heading)")
    released = [False]

    async def poll_release():
        while True:
            released[0] = await loop.run_in_executor(None, takeoff_released, args.mode, flight)
            await asyncio.sleep(0.2)

    poller = asyncio.ensure_future(poll_release())

    def step():
        return seq.update(arm.sim_time(), tel.pos, released[0], flight.armed, arm.joint_error("home"))

    try:
        # takeoff: arm locked until the sequencer unlocks it
        seq.takeoff(arm.sim_time())
        takeoff_task = asyncio.ensure_future(takeoff(flight, args.altitude))
        while not takeoff_task.done():
            step()
            log_transitions(seq)
            await asyncio.sleep(0.05)
        takeoff_task.result()
        t0 = time.time()
        while not step().arm_unlocked:
            log_transitions(seq)
            flight.check_safety()
            if time.time() - t0 > 20:
                raise Abort("arm never unlocked")
            await asyncio.sleep(0.05)
        # arm out and back (only allowed while unlocked)
        for pose in ("extended", "home"):
            arm.move(pose, args.move_time)
            await flight.wait(args.move_time)
            err = await loop.run_in_executor(None, arm.wait_at, pose, 0.03, 5.0)
            log(f"arm at {pose}, joint error {err:.3f} rad")
            await flight.wait(2.0)
        # landing
        seq.request_landing(arm.sim_time())
        log("landing on the stand" + (f", setpoint offset ({ox:+.2f}, {oy:+.2f}) m" if ox or oy else ""))
        homed = offboard = landing = False
        t0 = time.time()
        while seq.state != "LANDED":
            cmd = step()
            if cmd.arm_home and not homed:
                arm.move("home", 2.0)
                homed = True
            if cmd.setpoint and not landing:
                sp = PositionNedYaw(*cmd.setpoint, heading)
                await drone.offboard.set_position_ned(sp)
                if not offboard:
                    try:
                        await drone.offboard.start()
                    except OffboardError as e:
                        raise Abort(f"offboard start failed: {e}")
                    offboard = True
            if cmd.land and not landing:
                await drone.action.land()
                landing = True
            log_transitions(seq)
            if seq.state == "ABORTED":
                log(f"ERROR: landing aborted after {seq.failed_attempts} failed alignment attempts, hovering")
                await drone.offboard.set_position_ned(PositionNedYaw(*cmd.setpoint, heading))
                await flight.wait(10.0)
                break  # test harness only: the caller lands with PX4 Land where the drone is
            if not landing:
                flight.check_safety()
            if time.time() - t0 > 240:
                raise Abort(f"landing timeout in {seq.state}")
            await asyncio.sleep(0.05)
    finally:
        poller.cancel()
        tel.stop()
    out = {"sequence": seq.events, "land_offset_stand": [ox, oy], "stand_setpoint_ne": [n_off, e_off],
           "landing_heading_deg": round(heading, 2), "failed_attempts": seq.failed_attempts}
    if seq.state == "ABORTED":
        out["landing_aborted"] = True
        await drone.action.land()
        await asyncio.sleep(20)  # PX4 Land where the drone hovers (test harness only), disarm
    return out


async def run(args):
    arm = ArmClient()
    arm.wait_ready()
    log(f"arm ready, home error {arm.joint_error('home'):.3f} rad")
    contacts = None
    if args.scenario == "cycle":
        from contact_monitor import ContactMonitor
        contacts = ContactMonitor()
    t_start = time.time()
    drone = await connect()
    flight = Flight(drone)
    await flight.start_monitoring()
    result = {}
    try:
        await set_rate_mode(drone, args.mode)
        if args.scenario == "cycle":
            result = await cycle(flight, arm, args)
        else:
            await takeoff(flight, args.altitude)
            arm.event("hover", altitude=round(flight.altitude, 3))
            if args.scenario == "hover":
                log(f"hover {args.hover_time:.0f} s")
                await flight.wait(args.hover_time)
            elif args.scenario == "sweep":
                await sweep(flight, arm, args.move_time, args.hold_time)
            arm.event("land")
            await land(flight)
    except Abort as e:
        log(f"ABORT: {e}")
        result["abort"] = str(e)
        await drone.action.land()
        await asyncio.sleep(15)
    finally:
        flight.stop_monitoring()
    await asyncio.sleep(2.0)  # logger closes the file after disarm
    ulog = sitl.collect_ulog(args.tag, t_start)
    if ulog:
        out = {"arm": arm.events, **result}
        if contacts is not None:
            out["contacts"] = contacts.summary()
            log(f"arm contacts: {len(out['contacts'])} pair(s)"
                + "".join(f"\n    {c['arm']} - {c['other']} ({c['messages']} msgs)" for c in out["contacts"]))
        ulog.with_suffix(".arm.json").write_text(json.dumps(out, indent=1))
    arm.close()
    log(f"ULog: {ulog}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario", choices=["hover", "sweep", "cycle"])
    ap.add_argument("--mode", type=int, default=0, choices=[0, 1])
    ap.add_argument("--altitude", type=float, required=True, help="above the takeoff point [m]")
    ap.add_argument("--hover-time", type=float, default=20.0)
    ap.add_argument("--move-time", type=float, default=3.0)
    ap.add_argument("--hold-time", type=float, default=8.0)
    ap.add_argument("--land-offset", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"))
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    code = 0
    try:
        asyncio.run(run(args))
    except Exception as e:
        log(f"ERROR: {e}")
        code = 1
    finally:
        subprocess.run(["pkill", "-f", "mavsdk_grpc/bin/[m]avsdk_server"], check=False)
        os._exit(code)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 5: disturbance rejection, PID vs INDI, hover at 1.5 m in position hold.

    python3 phase5.py <program> --mode 0|1 [--tag T] [--gui] [--param NAME=VALUE ...]

Programs (DISTURBANCES below): pulse, manip_low, manip_high, payload, wind, probe_roll, probe_yaw, probe_force,
takeoff, takeoff_payload (no disturbance, only the takeoff).
Gazebo is started by indi_sim (sitl.start_sitl_custom): original default world / f450, or the variants
(gz/models/f450_payload, gz/models/f450_wind + gz/worlds/indi_windy.sdf). Disturbance wrenches come from the
IndiDisturbance plugin (gz/plugins), their start / end on the simulation time = ULog time are saved to
logs/<ulog name>.events.json.

Manipulator emulation: a mass m moving by d shifts the center of gravity, torque m g d about roll / pitch
(the extra weight itself is not applied): 0.3 kg x 10 cm = 0.29 Nm, 0.5 kg x 15 cm = 0.74 Nm.
"""

import argparse
import asyncio
import json
import os
import subprocess
import time

import sitl
from disturbance import GzDisturbance
from scenarios import Abort, Flight, connect, land, log, set_rate_mode, takeoff

G = 9.81
MANIP_LOW = 0.3 * G * 0.10    # 0.29 Nm
MANIP_HIGH = 0.5 * G * 0.15   # 0.74 Nm


def pulses(axis, amplitudes, gap=6.0):
    """0.2 s torque pulses (axis roll / yaw) or horizontal force pulses (axis north)"""
    out = []
    for a in amplitudes:
        if axis == "north":
            out.append((f"force_n_{a:g}", dict(force_ned=(a, 0.0, 0.0), duration=0.2), gap))
        else:
            tq = {"roll": (a, 0.0, 0.0), "pitch": (0.0, a, 0.0), "yaw": (0.0, 0.0, a)}[axis]
            out.append((f"{axis}_pulse_{a:g}", dict(torque_frd=tq, duration=0.2), gap))
    return out


def manipulator(level, amplitude):
    out = []
    for axis, vec in (("roll", (1.0, 0.0, 0.0)), ("pitch", (0.0, 1.0, 0.0))):
        tq = tuple(amplitude * v for v in vec)
        out += [
            (f"manip_{level}_{axis}_step", dict(type="pulse", torque_frd=tq, duration=5.0), 5.0),
            (f"manip_{level}_{axis}_ramp", dict(type="ramp", torque_frd=tq, ramp=2.0, hold=3.0), 5.0),
            (f"manip_{level}_{axis}_sin0.5", dict(type="sine", torque_frd=tq, freq=0.5, duration=8.0), 4.0),
            (f"manip_{level}_{axis}_sin1", dict(type="sine", torque_frd=tq, freq=1.0, duration=6.0), 4.0),
        ]
    return out


# amplitudes of the pulse program, from the PID probes (probe_*, see the Phase 5 report):
# roll 2.5 Nm is the largest PID recovers (37 deg, 3 Nm -> 56 deg, abort at 45 deg), yaw 0.6 Nm (37 deg,
# 0.8 Nm -> 60 deg, not back within 5 s), force: PID recovers all probed levels up to 30 N (1.4 m deviation)
PULSE_ROLL = (1.0, 1.75, 2.5)    # Nm, 0.2 s
PULSE_YAW = (0.2, 0.4, 0.6)      # Nm, 0.2 s
PULSE_FORCE = (10.0, 20.0, 30.0)  # N, 0.2 s, north (heading ~98 deg: mostly along the body y axis)

DISTURBANCES = {
    "pulse": lambda: pulses("roll", PULSE_ROLL) + pulses("yaw", PULSE_YAW) + pulses("north", PULSE_FORCE),
    "manip_low": lambda: manipulator("low", MANIP_LOW),
    "manip_high": lambda: manipulator("high", MANIP_HIGH),
    "payload": lambda: [],
    "wind": lambda: [],
    "takeoff": lambda: [],          # takeoff hold release thresholds (run_phase5.sh g), f450
    "takeoff_payload": lambda: [],  # same with the off-center payload
    "probe_roll": lambda: pulses("roll", (0.5, 1.0, 1.5, 2.0, 2.5, 3.0), gap=5.0),
    "probe_yaw": lambda: pulses("yaw", (0.1, 0.2, 0.3, 0.4, 0.6, 0.8), gap=5.0),
    "probe_force": lambda: pulses("north", (5.0, 10.0, 15.0, 20.0, 30.0), gap=5.0),
}

# wind program: (label, velocity NED [m/s], hold [s]); WindEffects rise time 0.3 s
WIND = [
    ("wind_calm", (0.0, 0.0, 0.0), 3.0),
    ("wind_steady_3", (3.0, 0.0, 0.0), 10.0),
    ("wind_gust_7a", (7.0, 0.0, 0.0), 2.0),
    ("wind_steady_3b", (3.0, 0.0, 0.0), 5.0),
    ("wind_gust_7b", (7.0, 0.0, 0.0), 2.0),
    ("wind_steady_3c", (3.0, 0.0, 0.0), 5.0),
    ("wind_gust_side", (3.0, 5.0, 0.0), 2.0),
    ("wind_steady_3d", (3.0, 0.0, 0.0), 5.0),
    ("wind_calm_end", (0.0, 0.0, 0.0), 5.0),
]

SETUP = {  # program -> (world, model)
    "payload": ("default", "f450_payload"),
    "takeoff_payload": ("default", "f450_payload"),
    "wind": ("windy", "f450_wind"),
}


async def hold_heading(drone):
    """Reposition (DO_REPOSITION) to the current horizontal position, takeoff altitude and current heading.

    In Hold the navigator triplet yaw is NaN, FlightTaskAuto then sets the yaw setpoint from MPC_YAW_MODE
    (towards the waypoint, _set_heading_from_mode): it follows the heading after takeoff and points to the
    waypoint again whenever a disturbance pushes the vehicle out of the acceptance radius. A finite triplet
    yaw keeps the yaw setpoint fixed for the whole program.
    """
    pos = await anext(drone.telemetry.position())
    home = await anext(drone.telemetry.home())
    heading = (await anext(drone.telemetry.heading())).heading_deg
    alt = home.absolute_altitude_m + (await drone.action.get_takeoff_altitude())
    await drone.action.goto_location(pos.latitude_deg, pos.longitude_deg, alt, heading)
    log(f"hold heading {heading:.1f} deg")


async def run(args):
    world, model = SETUP.get(args.program, ("default", sitl.MODEL))
    params = {"MC_RATE_MODE": args.mode}
    for item in args.param:
        name, value = item.split("=", 1)
        params[name] = value
    log(f"starting SITL ({'GUI' if args.gui else 'headless'}, world {world}, model {model})")
    sitl.start_sitl_custom(world=world, model=model, gui=args.gui, params=params)
    gz = GzDisturbance(sitl.gz_world_name(sitl.WORLDS[world]))

    t_start = time.time()
    drone = await connect()
    flight = Flight(drone)
    await flight.start_monitoring()
    try:
        await set_rate_mode(drone, args.mode)
        await takeoff(flight, args.altitude)
        await hold_heading(drone)
        await flight.wait(8.0)
        for label, kwargs, gap in DISTURBANCES[args.program]():
            log(f"disturbance {label}")
            gz.apply(label, **kwargs)
            length = kwargs.get("ramp", 0.0) + kwargs.get("hold", 0.0) if kwargs.get("type") == "ramp" \
                else kwargs.get("duration", 0.2)
            await flight.wait(length + gap)
        if args.program == "wind":
            for label, velocity, hold in WIND:
                log(f"{label} {velocity}")
                gz.wind(label, velocity)
                await flight.wait(hold)
        if args.program == "payload":
            await flight.wait(20.0)
        await flight.wait(2.0)
        await land(flight)
    except Abort as e:
        log(f"ABORT: {e}")
        gz.clear()
        gz.wind("abort", (0.0, 0.0, 0.0))
        await drone.action.land()
        await asyncio.sleep(15)
    finally:
        flight.stop_monitoring()

    await asyncio.sleep(2.0)
    tag = args.tag or f"p5_{args.program}_{'indi' if args.mode == 1 else 'pid'}"
    ulog = sitl.collect_ulog(tag, t_start)
    if ulog is not None:
        gz.save(ulog.with_suffix(".events.json"))
        meta = {"program": args.program, "mode": args.mode, "world": world, "model": model, "params": params}
        ulog.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"ULog: {ulog}")
    if not args.keep:
        sitl.stop_sitl()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program", choices=sorted(DISTURBANCES))
    parser.add_argument("--mode", type=int, default=1, choices=[0, 1])
    parser.add_argument("--altitude", type=float, default=1.5)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--keep", action="store_true", help="keep SITL running afterwards")
    parser.add_argument("--tag")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args()
    code = 0
    try:
        asyncio.run(run(args))
    except Exception as e:
        log(f"ERROR: {e}")
        code = 1
        sitl.stop_sitl()
    finally:
        subprocess.run(["pkill", "-f", "mavsdk_grpc/bin/[m]avsdk_server"], check=False)
        os._exit(code)


if __name__ == "__main__":
    main()

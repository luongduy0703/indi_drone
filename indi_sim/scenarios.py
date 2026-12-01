#!/usr/bin/env python3
"""Automated flight scenarios for PID vs INDI rate control on PX4 SITL gz_f450 (airframe 4026, the real drone's F450 frame).

Indoor constraint: altitude <= 2 m (ceiling 3 m), the script lands if 2.5 m is exceeded.

Examples (SITL started by this script, headless):
    python3 scenarios.py hover --mode 0
    python3 scenarios.py hover --mode 1
    python3 scenarios.py switch --modes 0 1 0 1 --interval 10
    python3 scenarios.py doublet --mode 1
    python3 scenarios.py chirp --mode 0          # roll / pitch rate log sweeps (identify_actuator.py)
    python3 scenarios.py autotune --mode 0       # PX4 mc_autotune excitation, gains not applied (identify_actuator.py)
With the Gazebo GUI: add --gui. Against an already running SITL (e.g. ./launch_gui.sh): add --attach.
"""

import argparse
import asyncio
import math
import os
import subprocess
import time
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        from mavsdk_grpc import System
        from mavsdk_grpc.offboard import Attitude, AttitudeRate, OffboardError
    except ImportError:  # MAVSDK-Python < 4 under its old name
        from mavsdk import System
        from mavsdk.offboard import Attitude, AttitudeRate, OffboardError

import sitl  # noqa: E402

MAVLINK_ADDRESS = "udpin://0.0.0.0:14540"


class Abort(Exception):
    pass


class Flight:
    def __init__(self, drone):
        self.drone = drone
        self.altitude = 0.0
        self.climb_rate = 0.0
        self.attitude = (0.0, 0.0, 0.0)
        self.in_air = False
        self.armed = False
        self._tasks = []

    async def start_monitoring(self):
        self._tasks = [asyncio.ensure_future(t) for t in (self._position(), self._velocity(), self._attitude(),
                                                            self._in_air(), self._armed())]

    def stop_monitoring(self):
        for t in self._tasks:
            t.cancel()

    async def _position(self):
        async for p in self.drone.telemetry.position():
            self.altitude = p.relative_altitude_m

    async def _velocity(self):
        async for v in self.drone.telemetry.velocity_ned():
            self.climb_rate = -v.down_m_s

    async def _attitude(self):
        async for a in self.drone.telemetry.attitude_euler():
            self.attitude = (a.roll_deg, a.pitch_deg, a.yaw_deg)

    async def _in_air(self):
        async for v in self.drone.telemetry.in_air():
            self.in_air = v

    async def _armed(self):
        async for v in self.drone.telemetry.armed():
            self.armed = v

    def check_safety(self):
        if self.altitude > sitl.ABORT_ALTITUDE:
            raise Abort(f"altitude {self.altitude:.2f} m above {sitl.ABORT_ALTITUDE} m")
        if self.in_air and (abs(self.attitude[0]) > 45 or abs(self.attitude[1]) > 45):
            raise Abort(f"attitude out of bounds roll {self.attitude[0]:.1f} pitch {self.attitude[1]:.1f}")

    async def wait(self, seconds):
        t_end = time.time() + seconds
        while time.time() < t_end:
            self.check_safety()
            await asyncio.sleep(0.05)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


async def connect():
    drone = System()
    await drone.connect(system_address=MAVLINK_ADDRESS)
    async for state in drone.core.connection_state():
        if state.is_connected:
            break
    log("connected, waiting for position estimate")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok and health.is_local_position_ok:
            break
    return drone


async def set_rate_mode(drone, mode):
    await drone.param.set_param_int("MC_RATE_MODE", int(mode))
    log(f"MC_RATE_MODE = {mode} ({'INDI' if mode == 1 else 'PID'})")


async def takeoff(flight, altitude):
    altitude = min(altitude, sitl.MAX_ALTITUDE)
    drone = flight.drone
    await drone.action.set_takeoff_altitude(altitude)
    t0 = time.time()
    async for health in drone.telemetry.health():
        if health.is_armable or time.time() - t0 > 30:
            break
    for attempt in range(20):
        try:
            await drone.action.arm()
            break
        except Exception as e:  # preflight checks not passed yet (e.g. GCS link just established)
            if attempt == 19:
                raise Abort(f"arming failed: {e}")
            await asyncio.sleep(1.0)
    log("armed")
    await drone.action.takeoff()
    log(f"takeoff to {altitude:.1f} m")
    t0 = time.time()
    while flight.altitude < altitude - 0.15:
        flight.check_safety()
        if time.time() - t0 > 30:
            raise Abort("takeoff timeout")
        await asyncio.sleep(0.05)
    await flight.wait(2.0)  # let the takeoff transient settle before hovering
    log(f"at {flight.altitude:.2f} m")


async def land(flight):
    drone = flight.drone
    await drone.action.land()
    log("landing")
    t0 = time.time()
    while flight.armed and time.time() - t0 < 40:
        await asyncio.sleep(0.2)
    log("disarmed" if not flight.armed else "WARNING: still armed")


async def doublets(flight, amplitude_deg=5.0, repeats=3, axis="roll"):
    """Small roll (or yaw) doublets in offboard attitude control.

    Thrust: hover thrust estimate + altitude PD around the altitude at the start (open loop hover thrust
    climbed 0.5 m in 5 s and hit the 2.5 m abort limit), divided by cos(roll).
    """
    drone = flight.drone
    hover = sitl.listener_value("hover_thrust_estimate", "hover_thrust")
    hover = float(hover) if isinstance(hover, float) and 0.1 < hover < 0.9 else 0.73
    yaw = flight.attitude[2]
    z_ref = flight.altitude
    log(f"doublets +-{amplitude_deg} deg {axis} at {z_ref:.2f} m, hover thrust {hover:.3f}")

    def setpoint(angle_deg):
        dz = 0.08 * (z_ref - flight.altitude) - 0.12 * flight.climb_rate
        thrust = hover + max(-0.08, min(0.08, dz))
        if axis == "yaw":
            return Attitude(0.0, 0.0, yaw + angle_deg, thrust)
        return Attitude(angle_deg, 0.0, yaw, thrust / math.cos(math.radians(angle_deg)))

    # yaw is slower (small drag torque): longer steps
    step = 1.2 if axis == "yaw" else 0.4

    await drone.offboard.set_attitude(setpoint(0.0))
    try:
        await drone.offboard.start()
    except OffboardError as e:
        raise Abort(f"offboard start failed: {e._result.result}")

    try:
        for _ in range(repeats):
            for angle, duration in ((0.0, 1.0), (amplitude_deg, step), (-amplitude_deg, step), (0.0, 1.5)):
                t_end = time.time() + duration
                while time.time() < t_end:
                    await drone.offboard.set_attitude(setpoint(angle))
                    await flight.wait(min(0.05, t_end - time.time()))
                if flight.altitude < 1.0:
                    raise Abort("altitude lost during doublets")
    finally:
        await drone.action.hold()
        log("hold")


async def rate_doublets(flight, amplitude_dps=45.0, step=0.3, repeats=3):
    """Roll rate doublets in offboard rate control (rate setpoint steps 0 -> +A -> -A -> 0), for the rate loop
    step response. Thrust as in doublets() (hover estimate + altitude PD), the roll angle stays below
    amplitude * step (13.5 deg); 2 s of level attitude rate setpoints between the doublets."""
    drone = flight.drone
    hover = sitl.listener_value("hover_thrust_estimate", "hover_thrust")
    hover = float(hover) if isinstance(hover, float) and 0.1 < hover < 0.9 else 0.73
    z_ref = flight.altitude
    log(f"rate doublets +-{amplitude_dps} deg/s roll, {step} s steps, at {z_ref:.2f} m, hover thrust {hover:.3f}")

    def setpoint(rate_dps):
        dz = 0.08 * (z_ref - flight.altitude) - 0.12 * flight.climb_rate
        thrust = hover + max(-0.08, min(0.08, dz))
        roll, pitch = flight.attitude[0], flight.attitude[1]
        if rate_dps == 0.0:
            # level the vehicle between the doublets (P on the angle, the yaw rate held at 0)
            return AttitudeRate(-3.0 * roll, -3.0 * pitch, 0.0, thrust / math.cos(math.radians(roll)))
        return AttitudeRate(rate_dps, -3.0 * pitch, 0.0, thrust / math.cos(math.radians(roll)))

    await drone.offboard.set_attitude_rate(setpoint(0.0))
    try:
        await drone.offboard.start()
    except OffboardError as e:
        raise Abort(f"offboard start failed: {e._result.result}")

    try:
        for _ in range(repeats):
            for rate, duration in ((0.0, 2.0), (amplitude_dps, step), (-amplitude_dps, step), (0.0, 0.0)):
                t_end = time.time() + duration
                while time.time() < t_end:
                    await drone.offboard.set_attitude_rate(setpoint(rate))
                    await flight.wait(min(0.02, t_end - time.time()))
                if flight.altitude < 1.0:
                    raise Abort("altitude lost during rate doublets")
        t_end = time.time() + 2.0
        while time.time() < t_end:
            await drone.offboard.set_attitude_rate(setpoint(0.0))
            await flight.wait(0.02)
    finally:
        await drone.action.hold()
        log("hold")


async def chirp(flight, amplitude_dps=40.0, f0=1.0, f1=15.0, duration=15.0, axes=("roll", "pitch")):
    """Rate log sine sweeps f0 -> f1 Hz in offboard rate control, one axis after the other, for the actuator
    identification (identify_actuator.py). The other axes and the slow drift of the swept axis are held level by
    a P on the angle (1.5 1/s, well below f0); thrust as in doublets(). Angle amplitude A / (2 pi f): 6.4 deg at
    1 Hz. Setpoints at 100 Hz (15 Hz: 6-7 points per period, the staircase adds content above f1)."""
    drone = flight.drone
    hover = sitl.listener_value("hover_thrust_estimate", "hover_thrust")
    hover = float(hover) if isinstance(hover, float) and 0.1 < hover < 0.9 else 0.73
    z_ref = flight.altitude
    k = math.log(f1 / f0)
    log(f"chirp {'/'.join(axes)} +-{amplitude_dps} deg/s, {f0}..{f1} Hz log sweep in {duration} s, at {z_ref:.2f} m, "
        f"hover thrust {hover:.3f}")

    def setpoint(axis, t):
        dz = 0.08 * (z_ref - flight.altitude) - 0.12 * flight.climb_rate
        thrust = hover + max(-0.08, min(0.08, dz))
        roll, pitch = flight.attitude[0], flight.attitude[1]
        level = [-1.5 * roll, -1.5 * pitch]
        if axis is not None and 0.0 <= t <= duration:
            phase = 2 * math.pi * f0 * duration * (math.exp(k * t / duration) - 1) / k
            level[("roll", "pitch").index(axis)] += amplitude_dps * math.sin(phase)
        tilt = math.cos(math.radians(roll)) * math.cos(math.radians(pitch))
        return AttitudeRate(level[0], level[1], 0.0, thrust / max(tilt, 0.8))

    await drone.offboard.set_attitude_rate(setpoint(None, 0.0))
    try:
        await drone.offboard.start()
    except OffboardError as e:
        raise Abort(f"offboard start failed: {e._result.result}")

    try:
        for axis in (None, *axes):
            t0 = time.time()
            length = 2.0 if axis is None else duration + 2.0
            while time.time() - t0 < length:
                await drone.offboard.set_attitude_rate(setpoint(axis, time.time() - t0))
                await flight.wait(0.01)
            if flight.altitude < 1.0:
                raise Abort("altitude lost during chirp")
            if axis is not None:
                log(f"chirp {axis} done")
    finally:
        await drone.action.hold()
        log("hold")


def autotune(flight, timeout=180.0):
    """PX4 mc_autotune_attitude_control excitation in Hold (MC_AT_EN 1, MC_AT_APPLY 0: nothing applied).
    VEHICLE_CMD_DO_AUTOTUNE_ENABLE is sent with pymavlink on the GCS port of the SITL instance (MAVSDK has no
    generic command). Returns the (time, state) changes; stops after the yaw excitation (state >= 11)."""
    from pymavlink import mavutil

    link = mavutil.mavlink_connection("udpout:127.0.0.1:18570", source_system=255, source_component=190)
    states = []
    t0 = time.time()
    try:
        while time.time() - t0 < timeout:
            st = sitl.listener_value("autotune_attitude_control_status", "state")
            st = int(st) if isinstance(st, float) else -1
            if not states or states[-1][1] != st:
                states.append((round(time.time() - t0, 1), st))
                log(f"autotune state {st}")
            if st <= 0:
                link.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                link.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_DO_AUTOTUNE_ENABLE, 0, 1, 0, 0, 0, 0, 0, 0)
            if st >= 11:
                break
            if flight.altitude < 1.0 or abs(flight.attitude[0]) > 25 or abs(flight.attitude[1]) > 25:
                raise Abort("autotune: altitude / attitude out of bounds")
            time.sleep(1.0)
    finally:
        link.close()
    return states


async def run(args):
    params = {"MC_RATE_MODE": args.mode if args.scenario != "switch" else args.modes[0]}
    if args.scenario == "autotune":
        params.update({"MC_AT_EN": 1, "MC_AT_APPLY": 0})
    for item in args.param:
        name, value = item.split("=", 1)
        params[name] = value
    if not args.attach:
        log(f"starting SITL ({'GUI' if args.gui else 'headless'}, world {args.world})")
        sitl.start_sitl(world=args.world, gui=args.gui, params=params)

    t_start = time.time()
    drone = await connect()
    flight = Flight(drone)
    await flight.start_monitoring()

    try:
        if args.scenario == "switch":
            await set_rate_mode(drone, args.modes[0])
            await takeoff(flight, args.altitude)
            await flight.wait(args.interval)
            for mode in args.modes[1:]:
                await set_rate_mode(drone, mode)
                await flight.wait(args.interval)
        else:
            await set_rate_mode(drone, args.mode)  # before arming
            await takeoff(flight, args.altitude)
            if args.scenario == "hover":
                log(f"hover {args.hover_time:.0f} s")
                await flight.wait(args.hover_time)
            elif args.scenario == "doublet":
                await flight.wait(3.0)
                await doublets(flight, args.amplitude, axis=args.axis)
                await flight.wait(3.0)
            elif args.scenario == "rate_doublet":
                await flight.wait(3.0)
                await rate_doublets(flight)
                await flight.wait(3.0)
            elif args.scenario == "chirp":
                await flight.wait(3.0)
                await chirp(flight, args.chirp_amplitude, args.chirp_f0, args.chirp_f1, args.chirp_duration)
                await flight.wait(3.0)
            elif args.scenario == "autotune":
                await drone.action.hold()
                await flight.wait(5.0)
                states = await asyncio.get_running_loop().run_in_executor(None, autotune, flight)
                if not states or states[-1][1] < 11:
                    log(f"autotune did not finish the excitation: {states}")
                await drone.action.hold()  # leaves the autotune (mode change)
                await flight.wait(3.0)
        await land(flight)

    except Abort as e:
        log(f"ABORT: {e}")
        await drone.action.land()
        await asyncio.sleep(15)
    finally:
        flight.stop_monitoring()

    await asyncio.sleep(2.0)  # logger closes the file after disarm
    tag = args.tag or {"hover": f"{'indi' if args.mode == 1 else 'pid'}_hover",
                       "switch": "switch_" + "".join(str(m) for m in args.modes),
                       "doublet": f"{'indi' if args.mode == 1 else 'pid'}_{'yaw_' if args.axis == 'yaw' else ''}doublet",
                       "rate_doublet": f"{'indi' if args.mode == 1 else 'pid'}_rate_doublet",
                       "chirp": f"{'indi' if args.mode == 1 else 'pid'}_chirp",
                       "autotune": f"{'indi' if args.mode == 1 else 'pid'}_autotune",
                       }[args.scenario]
    ulog = sitl.collect_ulog(tag, t_start)
    log(f"ULog: {ulog}")

    if not args.attach and not args.keep:
        sitl.stop_sitl()
    return ulog


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=["hover", "switch", "doublet", "rate_doublet", "chirp", "autotune"])
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1], help="MC_RATE_MODE (hover, doublet)")
    parser.add_argument("--modes", type=int, nargs="+", default=[0, 1, 0, 1], help="mode sequence (switch)")
    parser.add_argument("--interval", type=float, default=10.0, help="time between mode switches [s]")
    parser.add_argument("--altitude", type=float, default=2.0, help=f"hover altitude [m], max {sitl.MAX_ALTITUDE}")
    parser.add_argument("--hover-time", type=float, default=20.0)
    parser.add_argument("--amplitude", type=float, default=5.0, help="doublet amplitude [deg]")
    parser.add_argument("--chirp-amplitude", type=float, default=40.0, help="chirp rate amplitude [deg/s]")
    parser.add_argument("--chirp-f0", type=float, default=1.0, help="chirp start frequency [Hz]")
    parser.add_argument("--chirp-f1", type=float, default=15.0, help="chirp end frequency [Hz]")
    parser.add_argument("--chirp-duration", type=float, default=15.0, help="sweep duration per axis [s]")
    parser.add_argument("--axis", default="roll", choices=["roll", "yaw"], help="doublet axis")
    parser.add_argument("--world", default="default")
    parser.add_argument("--gui", action="store_true", help="show the Gazebo GUI")
    parser.add_argument("--attach", action="store_true", help="use an already running SITL")
    parser.add_argument("--keep", action="store_true", help="keep SITL running afterwards")
    parser.add_argument("--tag", help="ULog name prefix")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="parameter set at boot, e.g. --param MC_INDI_FCUT=15 (repeatable, not with --attach)")
    args = parser.parse_args()
    code = 0
    try:
        asyncio.run(run(args))
    except Exception as e:
        log(f"ERROR: {e}")
        code = 1
        if not args.attach:
            sitl.stop_sitl()
    finally:
        # the gRPC mavsdk_server child keeps the interpreter alive after an exception
        subprocess.run(["pkill", "-f", "mavsdk_grpc/bin/[m]avsdk_server"], check=False)
        os._exit(code)


if __name__ == "__main__":
    main()

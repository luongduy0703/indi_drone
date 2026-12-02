#!/usr/bin/env python3
"""PX4 SITL with f450_arm (airframe 4022_gz_f450_arm): Gazebo + stand, ROS 2 side (launch/f450_arm_ros.launch.py), PX4.

Source env/harmonic.sh first (gz_ros2_control overlay, ROS_DOMAIN_ID, GZ_PARTITION).
    python3 f450_arm_sitl.py hover --mode 1          # start, hover 1.3 m above the floor (f450_arm_flight.py
                                                     # hover, altitude relative to the stand top), stop
    python3 f450_arm_sitl.py sweep --mode 1          # same, arm home -> extended -> home while hovering
    python3 f450_arm_sitl.py cycle --mode 1 [--land-offset 0 0.05]   # A1 takeoff / landing on the stand
    python3 f450_arm_sitl.py calib --mode 1 --airframe 4023 [--param SIM_GZ_EC_MAX1=747 ...]
                                                     # calibration sweep: reach levels, auto stop (f450_arm_flight.py)
    python3 f450_arm_sitl.py start [--gui]           # start only, stop with: python3 f450_arm_sitl.py stop
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time

import yaml

import sitl

MODEL_DIR = sitl.GZ_DIR / "models" / "f450_arm"  # generated (gz/f450_arm/make_f450_arm.py), not in git
# longer landing gear variant (make_f450_arm.py --gear-ext), same model name: PX4_GZ_MODELS points here instead
MODEL_DIR_LG = sitl.GZ_DIR / "models_lg" / "f450_arm"
# P7-3 perception study variant (make_f450_arm.py --perception: cameras, LD06-like lidar, gripper marker), SIM ONLY
MODEL_DIR_P73 = sitl.GZ_DIR / "models_p73" / "f450_arm"
# P7-3 visual servoing variant (make_f450_arm.py --perception servo: the approved camera mount, lidar, markers A / B)
MODEL_DIR_SERVO = sitl.GZ_DIR / "models_servo" / "f450_arm"
GENERATOR = sitl.GZ_DIR / "f450_arm" / "make_f450_arm.py"
TEST_STAND = sitl.GZ_DIR / "f450_arm" / "test_stand.sdf"  # Part A only: two narrow rails, 0.17 m
STAND_GENERATOR = sitl.GZ_DIR / "f450_arm" / "make_stand.py"
STAND_DESIGN = sitl.GZ_DIR / "models" / "arm_stand" / "design.json"
STAND_WORLD = sitl.GZ_DIR / "worlds" / "indi_arm_stand.sdf"
ROS_LAUNCH = sitl.SIM_DIR / "launch" / "f450_arm_ros.launch.py"
OVERLAY_PLUGINS = sitl.SIM_DIR.parent / "gz_harmonic_ws" / "install" / "gz_ros2_control" / "lib"
_F450 = yaml.safe_load(open(sitl.SIM_DIR / "config" / "f450.yaml"))
SKID_BOTTOM = _F450["base_link_height"] + _F450["landing_gear"]["skid_bottom_z"]  # F450 skid bottom above the model origin

def env():
    if os.environ.get("INDI_ENV") != "harmonic":
        sys.exit("source ~/INDI_drone/indi_sim/env/harmonic.sh first")
    e = sitl.gz_env()
    e["GZ_SIM_SYSTEM_PLUGIN_PATH"] += f":{OVERLAY_PLUGINS}"
    return e


ROS_PGID = sitl.LOG_DIR / "ros_launch.pgid"


def stop():
    # the ROS side runs in its own process group (ros2 launch + robot_state_publisher, bridge, spawners)
    try:
        pgid = int(ROS_PGID.read_text())
        for sig in (signal.SIGINT, signal.SIGKILL):
            os.killpg(pgid, sig)
            time.sleep(2.0)
    except (FileNotFoundError, ValueError, ProcessLookupError):
        pass
    ROS_PGID.unlink(missing_ok=True)
    sitl.stop_sitl()


def model_dir(gear_ext=0.0, perception=""):
    """perception: "" (none), "p73" or True (the study), "servo" (the visual servoing variant)"""
    if perception:
        return MODEL_DIR_SERVO if perception == "servo" else MODEL_DIR_P73
    return MODEL_DIR_LG if gear_ext > 0 else MODEL_DIR


def generate_if_needed(gear_ext=0.0, perception=""):
    """the model (gear_ext > 0: the longer landing gear variant in MODEL_DIR_LG, perception: the P7-3 variants in
    MODEL_DIR_P73 / MODEL_DIR_SERVO, all regenerated every time)"""
    if perception:
        if gear_ext > 0:
            raise ValueError("perception variant with the standard gear only")
        kind = "servo" if perception == "servo" else "p73"
        subprocess.run([sys.executable, str(GENERATOR), "--perception", kind, "--out",
                        str(model_dir(0.0, kind))], check=True, stdout=subprocess.DEVNULL)
        return
    if gear_ext > 0:
        subprocess.run([sys.executable, str(GENERATOR), "--gear-ext", str(gear_ext), "--out", str(MODEL_DIR_LG)],
                       check=True, stdout=subprocess.DEVNULL)
        return
    desc = sitl.SIM_DIR.parent / "aerial_manip_ws" / "src" / "arm_description"  # config arm.description_dir
    sources = [GENERATOR, sitl.SIM_DIR / "config" / "f450_arm.yaml", *GENERATOR.parent.glob("*.xacro"),
               GENERATOR.parent / "controllers.yaml", *(desc / "urdf").glob("*.xacro")]
    sdf = MODEL_DIR / "model.sdf"
    if not sdf.exists() or sdf.stat().st_mtime < max(f.stat().st_mtime for f in sources):
        subprocess.run([sys.executable, str(GENERATOR)], check=True, stdout=subprocess.DEVNULL)


def stand_setup(stand, gear_ext=0.0):
    """world file, world name, spawn pose, takeoff height above the floor (gear_ext: longer landing gear, the model
    origin that much higher)"""
    if stand == "a1":
        cfg = sitl.SIM_DIR / "config" / "arm_stand.yaml"
        if not STAND_DESIGN.exists() or STAND_DESIGN.stat().st_mtime < max(cfg.stat().st_mtime,
                                                                           STAND_GENERATOR.stat().st_mtime):
            subprocess.run([sys.executable, str(STAND_GENERATOR)], check=True, stdout=subprocess.DEVNULL)
        d = json.loads(STAND_DESIGN.read_text())
        x, y, yaw = d["pose"]
        z = d["pad_height"] - SKID_BOTTOM + gear_ext + 0.002
        return STAND_WORLD, d["world"], f"{x},{y},{z},0,0,{yaw}", d["pad_height"]
    if stand == "test":
        return sitl.WORLDS["default"], "default", f"0,0,{0.17 - SKID_BOTTOM + 0.002},0,0,0", 0.17
    return sitl.WORLDS["default"], "default", "0,0,0,0,0,0", 0.0


def start(gui=False, params=None, stand="a1", airframe="4022", jq=False):
    stop()
    generate_if_needed()
    world, world_name, spawn_pose, _ = stand_setup(stand)
    e = env()
    sitl.LOG_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(["gz", "sim", "--verbose=2", "-r", "-s", str(world)], env=e,
                     stdout=open(sitl.LOG_DIR / "gz_console.log", "w"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    t0 = time.time()
    while f"/world/{world_name}/clock" not in subprocess.run(["gz", "topic", "-l"], env=e, capture_output=True,
                                                         text=True).stdout:
        if time.time() - t0 > 30:
            raise RuntimeError("gz sim did not start, see logs/gz_console.log")
        time.sleep(0.5)
    if stand == "test":
        subprocess.run(["gz", "service", "-s", "/world/default/create", "--reqtype", "gz.msgs.EntityFactory",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req",
                        f'sdf_filename: "{TEST_STAND}" name: "arm_test_stand"'], env=e, check=True,
                       capture_output=True)
    if gui:
        subprocess.Popen(["gz", "sim", "-g"], env=e, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                         start_new_session=True)
    # ROS side first: the gz_ros2_control plugin waits for robot_state_publisher when PX4 spawns the model
    ros = subprocess.Popen(["ros2", "launch", str(ROS_LAUNCH)] + (["jq:=true"] if jq else []), env=e,
                           stdout=open(sitl.LOG_DIR / "ros_console.log", "w"), stderr=subprocess.STDOUT,
                           start_new_session=True)
    ROS_PGID.write_text(str(ros.pid))
    px4_env = {**e, "PX4_SYS_AUTOSTART": airframe, "PX4_SIM_MODEL": "gz_f450_arm", "PX4_GZ_WORLD": world_name,
               "PX4_GZ_MODELS": str(MODEL_DIR.parent), "PX4_GZ_MODEL_POSE": spawn_pose}
    return sitl.start_sitl(world=world_name, gui=gui, params=params, extra_env=px4_env, keep_running=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["start", "stop", "hover", "sweep", "cycle", "calib"])
    ap.add_argument("--stand", default="a1", choices=["a1", "test", "none"],
                    help="a1: landing stand world (default), test: Part A rails, none: on the floor")
    ap.add_argument("--mode", type=int, default=0, choices=[0, 1])
    ap.add_argument("--altitude", type=float, default=1.3,
                    help="hover height above the floor [m]; indoor limit 1.5, 0.2 m kept for the height estimate error")
    ap.add_argument("--hover-time", type=float, default=20.0)
    ap.add_argument("--land-offset", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"),
                    help="cycle: landing setpoint offset in the stand frame [m]")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--airframe", default="4022",
                    help="PX4_SYS_AUTOSTART: 4022 flow (no GNSS: no global position, which the MAVSDK flights here wait "
                         "for; use sim.launch.py), 4023 GNSS (the hover / sweep / cycle flights of this script)")
    ap.add_argument("--hold-time", type=float, default=5.0, help="sweep / calib: seconds in each pose")
    ap.add_argument("--stop-rms", type=float, default=0.1, help="calib: auto stop rate RMS [rad/s]")
    ap.add_argument("--jq", action="store_true",
                    help="uXRCE agent + indi_arm_model (J(q) of INDI); set MC_INDI_JQ_EN / AD_EN with --param")
    ap.add_argument("--jq-dropout", nargs="*", default=[], metavar="LEVEL", help="calib: J(q) dropout levels (needs --jq)")
    ap.add_argument("--dropout-time", type=float, default=1.0)
    ap.add_argument("--tag")
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args()
    if args.action == "stop":
        return stop()
    params = dict(p.split("=", 1) for p in args.param)
    params.setdefault("MC_RATE_MODE", args.mode)
    start(args.gui, params, args.stand, args.airframe, args.jq)
    if args.action == "start":
        return
    takeoff_height = stand_setup(args.stand)[3]  # PX4 relative altitude 0 = takeoff point
    try:
        code = subprocess.run([sys.executable, "f450_arm_flight.py", args.action, "--mode", str(args.mode),
                               "--altitude", f"{args.altitude - takeoff_height:.3f}", "--hover-time", str(args.hover_time),
                               "--land-offset", *map(str, args.land_offset), "--hold-time", str(args.hold_time),
                               "--stop-rms", str(args.stop_rms),
                               *(["--indi-status", "--jq-dropout", *args.jq_dropout, "--dropout-time",
                                   str(args.dropout_time)] if args.jq else []),
                               "--tag", args.tag or f"f450_arm_{args.action}_{'indi' if args.mode else 'pid'}"],
                              cwd=sitl.SIM_DIR).returncode
    finally:
        stop()
    sys.exit(code)


if __name__ == "__main__":
    main()

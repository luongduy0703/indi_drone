#!/usr/bin/env python3
"""PX4 SITL with x500_arm (airframe 4022): Gazebo + test stand, ROS 2 side (launch/x500_arm_ros.launch.py), PX4.

Source env/harmonic.sh first (gz_ros2_control overlay, ROS_DOMAIN_ID, GZ_PARTITION).
    python3 x500_arm_sitl.py hover --mode 1          # start, hover 1.5 m above the floor (1.33 m above the
                                                     # stand, x500_arm_flight.py hover), stop
    python3 x500_arm_sitl.py sweep --mode 1          # same, arm home -> extended -> home while hovering
    python3 x500_arm_sitl.py start [--gui]           # start only, stop with: python3 x500_arm_sitl.py stop
"""

import argparse
import os
import signal
import subprocess
import sys
import time

import sitl

MODEL_DIR = sitl.GZ_DIR / "models" / "x500_arm"  # generated (gz/x500_arm/make_x500_arm.py), not in git
GENERATOR = sitl.GZ_DIR / "x500_arm" / "make_x500_arm.py"
STAND = sitl.GZ_DIR / "x500_arm" / "test_stand.sdf"
ROS_LAUNCH = sitl.SIM_DIR / "launch" / "x500_arm_ros.launch.py"
OVERLAY_PLUGINS = sitl.SIM_DIR.parent / "gz_harmonic_ws" / "install" / "gz_ros2_control" / "lib"
# stand top 0.17 m, x500 skid bottom 0.013 m above the model origin: the drone starts on the stand
SPAWN_POSE = "0,0,0.159,0,0,0"
STAND_HEIGHT = 0.17  # takeoff altitude (PX4 relative altitude 0) is the stand top, --altitude is above the floor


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


def generate_if_needed():
    sources = [GENERATOR, sitl.SIM_DIR / "config" / "x500_arm.yaml", *GENERATOR.parent.glob("*.xacro"),
               GENERATOR.parent / "controllers.yaml"]
    sdf = MODEL_DIR / "model.sdf"
    if not sdf.exists() or sdf.stat().st_mtime < max(f.stat().st_mtime for f in sources):
        subprocess.run([sys.executable, str(GENERATOR)], check=True, stdout=subprocess.DEVNULL)


def start(gui=False, params=None, stand=True):
    stop()
    generate_if_needed()
    e = env()
    world = sitl.WORLDS["default"]
    sitl.LOG_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(["gz", "sim", "--verbose=2", "-r", "-s", str(world)], env=e,
                     stdout=open(sitl.LOG_DIR / "gz_console.log", "w"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    t0 = time.time()
    while "/world/default/clock" not in subprocess.run(["gz", "topic", "-l"], env=e, capture_output=True,
                                                         text=True).stdout:
        if time.time() - t0 > 30:
            raise RuntimeError("gz sim did not start, see logs/gz_console.log")
        time.sleep(0.5)
    if stand:
        subprocess.run(["gz", "service", "-s", "/world/default/create", "--reqtype", "gz.msgs.EntityFactory",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req",
                        f'sdf_filename: "{STAND}" name: "arm_test_stand"'], env=e, check=True,
                       capture_output=True)
    if gui:
        subprocess.Popen(["gz", "sim", "-g"], env=e, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                         start_new_session=True)
    # ROS side first: the gz_ros2_control plugin waits for robot_state_publisher when PX4 spawns the model
    ros = subprocess.Popen(["ros2", "launch", str(ROS_LAUNCH)], env=e,
                           stdout=open(sitl.LOG_DIR / "ros_console.log", "w"), stderr=subprocess.STDOUT,
                           start_new_session=True)
    ROS_PGID.write_text(str(ros.pid))
    px4_env = {**e, "PX4_SYS_AUTOSTART": "4022", "PX4_SIM_MODEL": "gz_x500_arm", "PX4_GZ_WORLD": "default",
               "PX4_GZ_MODELS": str(MODEL_DIR.parent), "PX4_GZ_MODEL_POSE": SPAWN_POSE if stand else "0,0,0"}
    return sitl.start_sitl(world="default", gui=gui, params=params, extra_env=px4_env, keep_running=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["start", "stop", "hover", "sweep"])
    ap.add_argument("--mode", type=int, default=0, choices=[0, 1])
    ap.add_argument("--altitude", type=float, default=1.3,
                    help="hover height above the floor [m]; indoor limit 1.5, 0.2 m kept for the height estimate error")
    ap.add_argument("--hover-time", type=float, default=20.0)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args()
    if args.action == "stop":
        return stop()
    params = dict(p.split("=", 1) for p in args.param)
    params.setdefault("MC_RATE_MODE", args.mode)
    start(args.gui, params)
    if args.action == "start":
        return
    try:
        code = subprocess.run([sys.executable, "x500_arm_flight.py", args.action, "--mode", str(args.mode),
                               "--altitude", f"{args.altitude - STAND_HEIGHT:.3f}", "--hover-time", str(args.hover_time),
                               "--tag", args.tag or f"x500_arm_{args.action}_{'indi' if args.mode else 'pid'}"],
                              cwd=sitl.SIM_DIR).returncode
    finally:
        stop()
    sys.exit(code)


if __name__ == "__main__":
    main()

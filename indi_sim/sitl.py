"""PX4 SITL (gz_f450) helpers shared by the indi_sim scripts.

The F450 models live in indi_sim/gz/models (gz/f450/make_f450.py), not in PX4's model directory. PX4 only spawns
from $PX4_GZ_MODELS when Gazebo is already running (px4-rc.gzsim sources gz_env.sh, which points PX4_GZ_MODELS at
PX4's own models, when it starts Gazebo itself), so indi_sim always starts Gazebo first, then PX4.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
PX4_DIR = Path(os.environ.get("PX4_DIR", SIM_DIR.parent / "PX4-Autopilot"))
BUILD_DIR = PX4_DIR / "build" / "px4_sitl_default"
ROOTFS = BUILD_DIR / "rootfs"
LOG_DIR = SIM_DIR / "logs"
RESULTS_DIR = SIM_DIR / "results"
LOGGER_TOPICS = SIM_DIR / "config" / "logger_topics.txt"

# indoor flight: ceiling 3 m, every scenario stays at or below 2 m
MAX_ALTITUDE = 2.0
ABORT_ALTITUDE = 2.5

# default vehicle: the F450 of the real drone (airframe 4026_gz_f450, model gz/models/f450)
MODEL = "f450"
AIRFRAME = "4026"


def install_logger_topics():
    """Full rate logging of the topics needed for the INDI analysis (added to the default profile)."""
    # rootfs/etc is a symlink to build/etc created by px4 at startup, write to the target
    dst = BUILD_DIR / "etc" / "logging" / "logger_topics.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(LOGGER_TOPICS, dst)


def stop_sitl():
    subprocess.run(["pkill", "-9", "-x", "px4"], check=False)
    subprocess.run(["pkill", "-9", "-f", "[g]z sim"], check=False)
    time.sleep(1.0)
    for f in ("/tmp/px4_lock-0", "/tmp/px4-sock-0"):
        try:
            os.remove(f)
        except FileNotFoundError:
            pass


def start_sitl(world="default", gui=False, params=None, console_log=None, timeout=90.0, extra_env=None,
               keep_running=False):
    """Start PX4 SITL in daemon mode, return once the startup script finished.

    keep_running=False: Gazebo is started here first (world: name in WORLDS or an .sdf path, PX4's server config),
    then PX4 spawns the default F450 (MODEL / AIRFRAME). keep_running=True: Gazebo already runs (start_sitl_custom,
    f450_arm_sitl.py), extra_env names the world, model and airframe.
    params: dict of parameters applied at boot (PX4_PARAM_<name> environment overrides, see rcS).
    """
    if not keep_running:
        return start_sitl_custom(world=world, model=MODEL, gui=gui, params=params, timeout=timeout,
                                 server_config=PX4_SERVER_CONFIG, console_log=console_log)

    if not (BUILD_DIR / "bin" / "px4").exists():
        raise RuntimeError(f"PX4 SITL not built: run 'make px4_sitl_default' in {PX4_DIR}")

    # fresh parameters every run (parameters set by a previous scenario must not leak)
    for f in ROOTFS.glob("parameters*.bson"):
        f.unlink()
    shutil.rmtree(ROOTFS / "eeprom", ignore_errors=True)
    install_logger_topics()

    env = dict(os.environ)
    env.update({
        "PX4_SYS_AUTOSTART": AIRFRAME,
        "PX4_SIM_MODEL": f"gz_{MODEL}",
        "PX4_GZ_WORLD": world,
        "PX4_GZ_MODELS": str(GZ_DIR / "models"),
    })
    env.update(extra_env or {})
    env["HEADLESS"] = "1"  # the GUI is started together with the Gazebo server
    for name, value in (params or {}).items():
        env[f"PX4_PARAM_{name}"] = str(value)

    console_log = Path(console_log or (LOG_DIR / "px4_console.log"))
    console_log.parent.mkdir(parents=True, exist_ok=True)
    out = open(console_log, "w")
    proc = subprocess.Popen(["./bin/px4", "-d"], cwd=BUILD_DIR, env=env, stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)

    t0 = time.time()
    while time.time() - t0 < timeout:
        text = console_log.read_text(errors="ignore")
        if "Startup script returned successfully" in text:
            return proc
        if proc.poll() is not None:
            break
        time.sleep(0.5)

    raise RuntimeError(f"SITL did not start, see {console_log}")


def px4_command(*args, timeout=10.0):
    """Run a PX4 shell command on the running instance (px4-<module> client)."""
    cmd = [str(BUILD_DIR / "bin" / f"px4-{args[0]}"), *args[1:]]
    res = subprocess.run(cmd, cwd=BUILD_DIR, capture_output=True, text=True, timeout=timeout)
    return res.stdout


def listener_value(topic, field):
    """Read one field of a uORB topic through 'listener' (first value of arrays)."""
    for line in px4_command("listener", topic, "-n", "1").splitlines():
        line = line.strip()
        if line.startswith(field + ":"):
            value = line.split(":", 1)[1].strip().split()[0].strip("[,]")
            try:
                return float(value)
            except ValueError:
                return value
    return None


def collect_ulog(tag, since):
    """Copy the newest ULog written after 'since' (epoch seconds) to logs/<tag>_<date>.ulg."""
    logs = [p for p in (ROOTFS / "log").glob("*/*.ulg") if p.stat().st_mtime >= since]
    if not logs:
        return None
    newest = max(logs, key=lambda p: p.stat().st_mtime)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    dst = LOG_DIR / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.ulg"
    shutil.copy(newest, dst)
    return dst


# --- Phase 5: Gazebo started by indi_sim (server config with the disturbance plugin, model / world copies) ---

GZ_DIR = SIM_DIR / "gz"
GZ_SERVER_CONFIG = GZ_DIR / "server.config"  # + IndiDisturbance (Phase 5)
GZ_PLUGIN_DIR = GZ_DIR / "plugins" / "build"
PX4_GZ = PX4_DIR / "Tools" / "simulation" / "gz"
PX4_SERVER_CONFIG = PX4_DIR / "src" / "modules" / "simulation" / "gz_bridge" / "server.config"
WORLDS = {
    "default": PX4_GZ / "worlds" / "default.sdf",       # original, unchanged
    "windy": GZ_DIR / "worlds" / "indi_windy.sdf",       # copy of windy.sdf, wind set at run time
}


def gz_env(server_config=GZ_SERVER_CONFIG):
    env = dict(os.environ)
    env["GZ_SIM_RESOURCE_PATH"] = ":".join(str(p) for p in (GZ_DIR / "models", PX4_GZ / "models", PX4_GZ / "worlds"))
    env["GZ_SIM_SYSTEM_PLUGIN_PATH"] = ":".join(
        str(p) for p in (BUILD_DIR / "src" / "modules" / "simulation" / "gz_plugins", GZ_PLUGIN_DIR))
    env["GZ_SIM_SERVER_CONFIG_PATH"] = str(server_config)
    return env


def gz_world_name(world_sdf):
    text = Path(world_sdf).read_text()
    start = text.index("<world name=") + len("<world name=") + 1
    return text[start:text.index(text[start - 1], start)]


def start_sitl_custom(world="default", model=MODEL, gui=False, params=None, timeout=90.0,
                      server_config=GZ_SERVER_CONFIG, console_log=None):
    """Start gz sim (indi_sim server config with the disturbance plugin by default), then PX4, which spawns `model`
    (an F450 variant of gz/models: f450, f450_payload, f450_wind) with airframe AIRFRAME.

    PX4 finds the running world and does not source gz_env.sh, PX4_GZ_MODELS from here is used for the spawn.
    """
    if server_config == GZ_SERVER_CONFIG and not (GZ_PLUGIN_DIR / "libIndiDisturbance.so").exists():
        raise RuntimeError(f"disturbance plugin not built: cmake -S {GZ_DIR / 'plugins'} -B {GZ_PLUGIN_DIR} && "
                           f"cmake --build {GZ_PLUGIN_DIR}")
    stop_sitl()
    world_sdf = WORLDS.get(world, world)
    name = gz_world_name(world_sdf)
    env = gz_env(server_config)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    gz_log = open(LOG_DIR / "gz_console.log", "w")
    subprocess.Popen(["gz", "sim", "--verbose=1", "-r", "-s", str(world_sdf)], env=env, stdout=gz_log,
                     stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 30:
        topics = subprocess.run(["gz", "topic", "-l"], env=env, capture_output=True, text=True).stdout
        if f"/world/{name}/clock" in topics:
            break
        time.sleep(0.5)
    else:
        raise RuntimeError("gz sim did not start, see logs/gz_console.log")
    if gui:
        subprocess.Popen(["gz", "sim", "-g"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                         start_new_session=True)

    px4_env = {"PX4_GZ_WORLD": name, "PX4_SIM_MODEL": f"gz_{model}", "PX4_GZ_MODELS": str(GZ_DIR / "models")}
    return start_sitl(world=name, gui=gui, params=params, timeout=timeout, extra_env={**env, **px4_env},
                      keep_running=True, console_log=console_log)

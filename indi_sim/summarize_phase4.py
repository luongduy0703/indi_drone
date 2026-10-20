#!/usr/bin/env python3
"""Phase 4 summary over repeated runs: mean +- std per scenario (run analyze_flight.py / measure_delay.py first).

    python3 summarize_phase4.py logs/p4_r*_*.ulg      -> results/phase4_summary.md + .json
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
AXES = ("roll", "pitch", "yaw")
SCENARIOS = ("pid_hover", "indi_hover", "switch_0101", "pid_doublet", "indi_doublet", "pid_yaw_doublet",
             "indi_yaw_doublet")


def scenario_of(name):
    m = re.match(r"p4_r(\d+)_(.+)_\d{8}_\d{6}$", name)
    return (m.group(2), int(m.group(1))) if m else (None, None)


def fmt(values, digits=2):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return "–"
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"


def collect(logs):
    runs = defaultdict(list)
    for log in logs:
        name = Path(log).stem
        scenario, run = scenario_of(name)
        if scenario is None:
            continue
        mf = RESULTS_DIR / f"{name}_metrics.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        df = RESULTS_DIR / f"{name}_delay.json"
        m["delay"] = json.loads(df.read_text()) if df.exists() else None
        m["run"] = run
        runs[scenario].append(m)
    return runs


def mean_steps(m, key):
    steps = [s for s in m.get(key, []) if s.get("rise_10_90_s")]
    if not steps:
        return None, None
    return float(np.mean([s["rise_10_90_s"] for s in steps])), float(np.max([s["overshoot_pct"] for s in steps]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+")
    args = parser.parse_args()
    runs = collect(args.logs)
    out = []
    summary = {}

    out.append("## Hover / doublet: tracking and motors (mean ± std over runs)\n")
    out.append("| scenario | n | att RMS r/p/y [°] | att max r/p/y [°] | rate RMS r/p/y [°/s] | motor diff RMS | "
               "diff RMS r/p/y/T (×1e-4) | motor p2p | delta_limited | fault |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for sc in SCENARIOS:
        ms = [m for m in runs.get(sc, []) if "hover_att_err_rms_deg_roll" in m]
        if not ms:
            continue
        col = lambda key: " / ".join(fmt([m[f"hover_{key}_{a}"] for m in ms]) for a in AXES)  # noqa: E731
        diff = fmt([max(m["hover_motor_diff_rms"]) for m in ms], 4)
        rpyt = " / ".join(fmt([m["hover_motor_diff_rms_rpyt"][i] * 1e4 for m in ms], 1) for i in range(4))
        p2p = fmt([max(m["hover_motor_p2p"]) for m in ms], 3)
        dl = fmt([m.get("delta_limited_samples", 0) for m in ms], 1)
        fault = sum(bool(m.get("fault")) for m in ms)
        out.append(f"| {sc} | {len(ms)} | {col('att_err_rms_deg')} | {col('att_err_max_deg')} | "
                   f"{col('rate_err_rms_dps')} | {diff} | {rpyt} | {p2p} | {dl} | {fault}/{len(ms)} |")
        summary[sc] = {"n": len(ms)}

    out.append("\n## Takeoff (INDI landed / takeoff hold, liftoff from ground truth)\n")
    out.append("| scenario | run | ground released [s] | liftoff [s] | liftoff − ground released [s] | "
               "hold release − liftoff [s] | release by | torque sp max before liftoff r/p/y | "
               "att err max around liftoff r/p [°] |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for sc in SCENARIOS:
        for m in sorted(runs.get(sc, []), key=lambda x: x["run"]):
            tq = "/".join(f"{x:.4f}" for x in m.get("torque_sp_max_before_liftoff", [])) or "–"
            att = "/".join(f"{x:.2f}" for x in m.get("takeoff_att_err_max_deg", [])[:2]) or "–"
            out.append(f"| {sc} | {m['run']} | {m.get('ground_released_s', '–')} | {m.get('liftoff_s', '–')} | "
                       f"{m.get('liftoff_after_ground_released_s', '–')} | {m.get('hold_release_after_liftoff_s', '–')} | "
                       f"{m.get('takeoff_release_reason', '–')} | {tq} | {att} |")
    out.append("\n| scenario | n | att err max around liftoff r/p [°] | torque sp max before liftoff r/p/y |")
    out.append("|---|---|---|---|")
    for sc in SCENARIOS:
        ms = [m for m in runs.get(sc, []) if "takeoff_att_err_max_deg" in m]
        if ms:
            att = " / ".join(fmt([m["takeoff_att_err_max_deg"][i] for m in ms]) for i in range(2))
            tq = " / ".join(fmt([m["torque_sp_max_before_liftoff"][i] for m in ms], 4) for i in range(3))
            out.append(f"| {sc} | {len(ms)} | {att} | {tq} |")

    out.append("\n## Mode switches in flight (switch_0101)\n")
    out.append("| switch | to | n | att err max 2 s after r/p/y [°] | att err RMS 2 s before r/p/y [°] | motor jump max |")
    out.append("|---|---|---|---|---|---|")
    ms = runs.get("switch_0101", [])
    if ms:
        n_sw = min(len(m.get("mode_switches", [])) for m in ms)
        for k in range(n_sw):
            sw = [m["mode_switches"][k] for m in ms]
            after = " / ".join(fmt([s["att_err_max_after_deg"][i] for s in sw]) for i in range(3))
            before = " / ".join(fmt([s["att_err_rms_before_deg"][i] for s in sw]) for i in range(3))
            out.append(f"| {k + 1} | {sw[0]['to']} | {len(sw)} | {after} | {before} | "
                       f"{fmt([s['motor_jump_max'] for s in sw], 4)} |")
        out.append("")
        out.append("| segment | att RMS r/p/y [°] | motor diff RMS |")
        out.append("|---|---|---|")
        for seg in ("pid0", "indi0", "pid1", "indi1"):
            key = f"seg_{seg}_att_err_rms_deg_roll"
            sel = [m for m in ms if key in m]
            if sel:
                att = " / ".join(fmt([m[f"seg_{seg}_att_err_rms_deg_{a}"] for m in sel]) for a in AXES)
                out.append(f"| {seg} | {att} | {fmt([max(m[f'seg_{seg}_motor_diff_rms']) for m in sel], 4)} |")

    out.append("\n## Doublets: step response and rate tracking\n")
    out.append("| scenario | n | rise 10-90 [s] | overshoot max [%] | rate lag r/p/y [ms] | rate gain r/p/y |")
    out.append("|---|---|---|---|---|---|")
    for sc in ("pid_doublet", "indi_doublet", "pid_yaw_doublet", "indi_yaw_doublet"):
        ms = runs.get(sc, [])
        if not ms:
            continue
        key = "yaw_steps" if "yaw" in sc else "roll_steps"
        st = [mean_steps(m, key) for m in ms]
        lag = " / ".join(fmt([m["rate_tracking"].get(a, {}).get("lag_ms") for m in ms], 0) for a in AXES)
        gain = " / ".join(fmt([m["rate_tracking"].get(a, {}).get("gain") for m in ms]) for a in AXES)
        out.append(f"| {sc} | {len(ms)} | {fmt([s[0] for s in st])} | {fmt([s[1] for s in st], 1)} | {lag} | {gain} |")

    out.append("\n## Actuator delay and effectiveness fit (raw gyro, measure_delay.py)\n")
    out.append("| scenario | n | transport delay d [samples] | tau_up [ms] | roll/pitch scale | yaw drag scale | "
               "yaw I_r [1e-6 kg m²] | yaw residual |")
    out.append("|---|---|---|---|---|---|---|---|")
    for sc in ("pid_doublet", "indi_doublet", "pid_yaw_doublet", "indi_yaw_doublet"):
        ms = [m for m in runs.get(sc, []) if m.get("delay")]
        if not ms:
            continue
        dl = [m["delay"] for m in ms]
        yaw = [x["yaw"]["drag_and_rotor_inertia"] for x in dl]
        out.append(f"| {sc} | {len(ms)} | {fmt([x['best_transport_delay_samples'] for x in dl], 1)} | "
                   f"{fmt([x['best_tau_up_s'] * 1e3 for x in dl], 1)} | {fmt([x['scale_factor'] for x in dl])} | "
                   f"{fmt([y['drag_scale'] for y in yaw])} | {fmt([y['rotor_inertia'] * 1e6 for y in yaw])} | "
                   f"{fmt([y['residual_ratio'] for y in yaw])} |")

    text = "\n".join(out) + "\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "phase4_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P7-1 decision 2026-10-29 item 2: re-check the landed-on-the-stand verdict (aerial_manip_sim.stand_verdict: median
range + land detector + tilt + EV estimate, off the stand only when the location sources agree) on old flight logs,
against the gz ground truth.

From the ULog (the drone's own data, as the mission sees it): distance_sensor (median over the 1 s before the first arm
and over the 2 s after the last disarm), vehicle_land_detected, vehicle_attitude (tilt now, max while armed),
vehicle_status (armed, termination), vehicle_local_position (xy from the takeoff point = stand centre, z vs the takeoff).
stand_z (pad + gear_ext) from the stand_publisher line of the launch log. Old single-reading verdict: mission.json.
Truth (vehicle_local_position_groundtruth): on the stand if the end position is within 0.10 m xy and 0.03 m z of the
takeoff point.

usage: source ~/INDI_drone/aerial_manip_ws/install/setup.bash
       python3 recheck_stand_verdict.py --out results/p71v_verdict 'logs/p71t_touch*.ulg' 'logs/c_floor_*.ulg' ...
"""
import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
from pyulog import ULog

from aerial_manip_sim.stand_verdict import PAD, median, verdict

TERMINATION, ARMED = 13, 2


def ds(u, name):
    try:
        d = u.get_dataset(name).data
    except (KeyError, IndexError, ValueError):
        return None
    d = dict(d)
    d["t"] = d["timestamp"] / 1e6
    return d


def tilt_deg(att):
    q0, q1, q2, q3 = (att[f"q[{i}]"] for i in range(4))
    # angle between body z and world z: cos = 1 - 2 (q1^2 + q2^2)
    return np.degrees(np.arccos(np.clip(1 - 2 * (q1 ** 2 + q2 ** 2), -1, 1)))


def stand_z_from_launch(ulg):
    log = Path(str(ulg).replace(".ulg", ".launch.log"))
    if not log.exists():
        return None
    m = re.search(r"pad top ([\d.]+) m(?: \(\+ gear extension ([\d.]+)\))?", log.read_text(errors="ignore"))
    return float(m.group(1)) + float(m.group(2) or 0.0) if m else None


def one(ulg):
    u = ULog(str(ulg), ["distance_sensor", "vehicle_land_detected", "vehicle_attitude", "vehicle_status",
                        "vehicle_local_position", "vehicle_local_position_groundtruth"])
    st, rng, att, ld = (ds(u, n) for n in ("vehicle_status", "distance_sensor", "vehicle_attitude",
                                          "vehicle_land_detected"))
    lp, gt = ds(u, "vehicle_local_position"), ds(u, "vehicle_local_position_groundtruth")
    armed = st["arming_state"] == ARMED
    if not armed.any():
        return None
    i_arm = np.argmax(armed)
    t_arm = st["t"][i_arm]
    t_disarm = st["t"][np.where(armed)[0][-1] + 1] if np.where(armed)[0][-1] + 1 < len(armed) else st["t"][-1]
    r = rng["current_distance"] if rng is not None else None
    r_stand = median(r[(rng["t"] > t_arm - 1.0) & (rng["t"] < t_arm)]) if r is not None else None
    r_post = median(r[(rng["t"] > t_disarm) & (rng["t"] < t_disarm + 2.0)]) if r is not None else None
    tilt = tilt_deg(att)
    in_flight = (att["t"] > t_arm) & (att["t"] < t_disarm)
    max_tilt = float(tilt[in_flight].max()) if in_flight.any() else 0.0
    t_end = min(t_disarm + 2.0, att["t"][-1])
    tilt_end = float(np.interp(t_end, att["t"], tilt))
    land = bool(ld["landed"][np.searchsorted(ld["t"], t_end, side="right") - 1])
    term = bool((st["nav_state"] == TERMINATION).any())
    disarmed = not bool(armed[np.searchsorted(st["t"], t_end, side="right") - 1])
    x0, y0, z0 = (float(np.interp(t_arm, lp["t"], lp[k])) for k in ("x", "y", "z"))
    x1, y1, z1 = (float(np.interp(t_end, lp["t"], lp[k])) for k in ("x", "y", "z"))
    stand_z = stand_z_from_launch(ulg)
    v = verdict(land, disarmed, tilt_end, max_tilt, term, r_post, r_stand, stand_z,
                math.hypot(x1 - x0, y1 - y0), z1 - z0)
    g0 = [float(np.interp(t_arm, gt["t"], gt[k])) for k in ("x", "y", "z")]
    g1 = [float(np.interp(t_end, gt["t"], gt[k])) for k in ("x", "y", "z")]
    truth = math.hypot(g1[0] - g0[0], g1[1] - g0[1]) < 0.10 and abs(g1[2] - g0[2]) < 0.03 and tilt_end < 10.0
    js = Path(str(ulg).replace(".ulg", ".mission.json"))
    old = None
    if js.exists():
        ev = [e for e in json.loads(js.read_text()).get("events", []) if e.get("event") == "landing_verdict"]
        old = ev[-1].get("on_stand") if ev else None
    return {"log": Path(ulg).stem, "stand_z": stand_z, "r_stand_med": r_stand, "r_post_med": r_post,
            "tilt_end": round(tilt_end, 1), "max_tilt": round(max_tilt, 1), "land": land, "terminated": term,
            "est_xy": round(math.hypot(x1 - x0, y1 - y0), 3), "est_dz": round(z1 - z0, 3),
            "truth_xy": round(math.hypot(g1[0] - g0[0], g1[1] - g0[1]), 3), "truth_dz": round(g1[2] - g0[2], 3),
            "truth_on_stand": truth, "old_verdict": old, **v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for g in a.globs for f in sorted(glob.glob(g)) if (r := one(f)) is not None]
    fmt = lambda x: "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)
    lines = ["# Landed-on-the-stand verdict re-check (P7-1 2026-10-29 item 2)", "",
             "Generated by `indi_sim/recheck_stand_verdict.py`; verdict logic `aerial_manip_sim/stand_verdict.py` "
             f"(pad {PAD} m). Truth: gz ground truth within 0.10 m xy / 0.03 m z of the takeoff point, upright.", "",
             "| log | stand_z | range before / after (median) | vote range | est xy / dz | vote ev | attitude ok | "
             "new on_stand | old on_stand | truth | new = truth | old = truth |", "|" + "---|" * 12]
    for r in rows:
        lines.append(f"| {r['log']} | {fmt(r['stand_z'])} | {fmt(r['r_stand_med'])} / {fmt(r['r_post_med'])} | "
                     f"{r['votes']['range']} | {r['est_xy']} / {r['est_dz']} | {r['votes']['ev']} | "
                     f"{r['attitude_ok']} | {r['on_stand']}{' (uncertain)' if r['uncertain'] else ''} | "
                     f"{fmt(r['old_verdict'])} | {r['truth_on_stand']} | {r['on_stand'] == r['truth_on_stand']} | "
                     f"{'-' if r['old_verdict'] is None else r['old_verdict'] == r['truth_on_stand']} |")
    n = len(rows)
    new_ok = sum(r["on_stand"] == r["truth_on_stand"] for r in rows)
    olds = [r for r in rows if r["old_verdict"] is not None]
    old_ok = sum(r["old_verdict"] == r["truth_on_stand"] for r in olds)
    lines += ["", f"New verdict matches the truth in **{new_ok} / {n}** logs; old single-reading verdict "
              f"{old_ok} / {len(olds)}. Uncertain (sources disagree or no opinion): "
              f"{sum(r['uncertain'] for r in rows)}."]
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    Path(a.out + ".json").write_text(json.dumps(rows, indent=1, default=str))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for truth, mk, lab in ((True, "o", "truth: on the stand"), (False, "x", "truth: off the stand")):
        rs = [r for r in rows if r["truth_on_stand"] == truth]
        ax.scatter([r["r_post_med"] if r["r_post_med"] is not None else 0.0 for r in rs], [r["est_dz"] for r in rs],
                   marker=mk, s=40, c=["#1f77b4" if r["on_stand"] == r["truth_on_stand"] else "#d62728" for r in rs],
                   label=lab)
    ax.axhline(0.5 * PAD, color="gray", lw=0.8, ls="--")
    ax.text(0.02, 0.5 * PAD + 0.01, "estimate vote: off above this line (pad / 2)", fontsize=8, color="gray")
    ax.set_xlabel("distance sensor median after the touchdown [m] (0 = no reading)")
    ax.set_ylabel("estimate z - takeoff z [m] (+ = lower)")
    ax.set_title(f"Stand verdict re-check: {new_ok}/{n} match the truth\n(blue = match, red = mismatch)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=120)
    print("\n".join(lines[-1:]))


if __name__ == "__main__":
    main()

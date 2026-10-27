#!/usr/bin/env python3
"""Phase 7 P7-0, decision 2b: takeoff from the stand, hover, land on it (tools/run_land_cycles.sh in aerial_manip_ws).

    python3 analyze_p70_land.py logs/p70_land_*.ulg [--out results/p70_land.json]

Per run:
  verdict     mission landing_verdict (drone data only: land detector, disarmed, distance sensor on the stand)
  truth       PX4 SITL ground truth (ULog vehicle_local_position_groundtruth / vehicle_attitude_groundtruth: the bag
              has /truth/drone_pose only in mode pipeline) at the end minus at the start (spawned centred on the stand):
              xy offset, height offset, tilt at the end, max tilt in the last 3 s before the verdict
  flat        |xy| <= 5 cm, |dz| <= 1 cm, tilt <= 2 deg (assumption: the stand's slot tolerance is +-4.4 cm, a drone
              resting on the pad edge sits >= 2.8 cm higher and tilted, P7-0 round of landings)
  contacts    arm link contacts with the drone, the stand and the ground over the whole flight (analyze_contacts.py),
              split before the takeoff / airborne / after the touchdown
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_contacts import episodes, load_contacts
from analyze_phase6b import bag_for, mission
from pyulog import ULog


def tilt_deg(q):
    """tilt of body z from world z, q = (w, x, y, z)"""
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1)))


def run(ulg):
    js = mission(ulg)
    ev = js["events"]
    verdict = next((e for e in ev if e["event"] == "landing_verdict"), {})
    u = ULog(str(ulg), ["vehicle_local_position_groundtruth", "vehicle_attitude_groundtruth"])
    d = {x.name: x.data for x in u.data_list}
    lp, att = d["vehicle_local_position_groundtruth"], d["vehicle_attitude_groundtruth"]
    t_p = lp["timestamp"] * 1e-6
    p = np.c_[lp["x"], lp["y"], -lp["z"]]  # NED -> x, y, up
    t_a = att["timestamp"] * 1e-6
    tilt = tilt_deg(np.c_[[att[f"q[{i}]"] for i in range(4)]].T)
    p0, p1 = p[0], p[-1]
    t_v = verdict.get("t", t_p[-1])
    w = (t_a >= t_v - 3.0) & (t_a <= t_v)
    # airborne: truth height more than 2 cm above the start
    up = t_p[p[:, 2] > p0[2] + 0.02]
    t_up, t_down = (float(up[0]), float(up[-1])) if len(up) else (np.inf, np.inf)
    cont = {"before": [], "airborne": [], "after": []}
    for e in episodes(load_contacts(bag_for(ulg))):
        if e["kind"] not in ("drone", "stand", "ground"):
            continue
        k = "before" if e["start"] < t_up else "airborne" if e["start"] <= t_down else "after"
        cont[k].append({x: e[x] for x in ("arm_link", "other", "kind", "start", "duration", "max_depth_mm")})
    dxy = float(np.hypot(*(p1[:2] - p0[:2])))
    dz = float(p1[2] - p0[2])
    out = {"name": Path(ulg).stem, "landed_on_stand": js.get("landed_on_stand"), "verdict": verdict,
           "dxy_cm": 100 * dxy, "dx_cm": float(100 * (p1[0] - p0[0])), "dy_cm": float(100 * (p1[1] - p0[1])),
           "dz_cm": 100 * dz, "tilt_end_deg": float(tilt[-1]),
           "tilt_max_last3s_deg": float(tilt[w].max()) if w.any() else None, "contacts": cont}
    out["flat"] = bool(dxy <= 0.05 and abs(dz) <= 0.01 and tilt[-1] <= 2.0)
    return out


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--out", default="results/p70_land.json")
    a = ap.parse_args()
    res = [run(u) for u in a.ulogs]
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print("| run | verdict on stand | flat (truth) | xy [cm] | dz [cm] | tilt end [deg] | arm contacts |\n"
          "|---|---|---|---|---|---|---|")
    for r in res:
        c = ", ".join(f"{k}: {x['arm_link']}-{x['other']} {x['duration']:.2f} s" for k, v in r["contacts"].items()
                      for x in v) or "none"
        print(f"| {r['name']} | {r['landed_on_stand']} | {r['flat']} | {r['dxy_cm']:.1f} "
              f"({r['dx_cm']:+.1f}, {r['dy_cm']:+.1f}) | {r['dz_cm']:+.1f} | {r['tilt_end_deg']:.1f} | {c} |")
    print(f"\nn={len(res)}: on stand {sum(bool(r['landed_on_stand']) for r in res)}/{len(res)}, "
          f"flat {sum(r['flat'] for r in res)}/{len(res)}, xy {ms([r['dxy_cm'] for r in res])} cm, "
          f"dz {ms([r['dz_cm'] for r in res])} cm, tilt {ms([r['tilt_end_deg'] for r in res])} deg, "
          f"runs with arm contacts {sum(any(r['contacts'].values()) for r in res)}/{len(res)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P7-1 decision 2b (2026-10-28): loss of external vision (fake_mocap dropout) while hovering at the table (arm home)
and while the arm works (pick).

    python3 analyze_p71_drop.py logs/p71b_drop*.ulg [--out results/p71b_drop.json] [--png results/p71b_drop.png]

Group = tag. Per run, t0 = mission event ev_drop (sim time), S its length, t1 = t0 + S (EV back):
  PX4 response   vehicle_status nav_state / failsafe transitions from t0 - 1 s to t1 + 15 s; failsafe_flags
                 local_position_invalid / local_altitude_invalid first set; estimator_status_flags cs_ev_pos /
                 cs_ev_hgt / cs_inertial_dead_reckoning; vehicle_local_position xy_valid / z_valid / dead_reckoning
  drift          truth (PX4 SITL ground truth) minus truth at t0: largest xy / |z| during the dropout and in the
                 10 s after it
  estimate       estimate error (estimate + EV origin - truth) at the end of the dropout (dead reckoning) and the
                 largest estimate jump in the 2 s after EV is back (EKF reset)
  recovery       time from t1 to cs_ev_pos again; nav_state offboard again; the mission's landing verdict
  handler        (P7-1 decision 1, offboard_bridge EV loss handler, mission events bridge_state / ev_loss*) first
                 time of each handler state (EV_LOSS / HOLD_POS, HOLD_ALT, DESCEND, RECOVERED = bridge FOLLOW again,
                 EV_LANDED); outcome: recovered / landed by the handler / neither. The "10 s after" drift window ends at
                 the recovery (the mission then flies to the stand). Truth height change up / down from t0.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyulog import ULog

from analyze_p71_ev import ev_origin, topic
from analyze_phase6b import mission

NAV = {14: "OFFBOARD", 18: "LAND", 4: "POSCTL", 5: "AUTO_RTL", 2: "POSCTL?", 1: "ALTCTL", 3: "AUTO_MISSION",
       17: "AUTO_TAKEOFF", 12: "DESCEND", 10: "ACRO", 0: "MANUAL", 15: "STAB", 20: "AUTO_PRECLAND"}


def first(t, flag, t_from):
    k = np.flatnonzero((t >= t_from) & flag)
    return float(t[k[0]]) if len(k) else None


def run(ulg):
    js = mission(ulg)
    ev = js["events"]
    drop = next((e for e in ev if e["event"] == "ev_drop"), None)
    out = {"name": Path(ulg).stem, "landed_on_stand": js.get("landed_on_stand")}
    if drop is None:
        return out
    t0, S = drop["t"], drop["seconds"]
    t1 = t0 + S
    out.update({"t_drop": t0, "seconds": S})
    t_end = t1 + 10
    hs = {}
    for e in ev:
        if e["event"] == "bridge_state" and e["t"] >= t0:
            st = e["state"]
            key = st.split(" / ")[1] if st.startswith("EV_LOSS / ") else "RECOVERED" if st.startswith("FOLLOW") \
                else "EV_LANDED" if st.startswith("EV_LANDED") else None
            if key and key not in hs and (key != "RECOVERED" or hs):
                hs[key] = round(e["t"] - t0, 2)
    out["handler"] = hs
    if hs:
        out["outcome"] = "recovered" if "RECOVERED" in hs else "landed (handler)" if "EV_LANDED" in hs else "none"
        if "RECOVERED" in hs:
            t_end = min(t_end, t0 + hs["RECOVERED"])
    u = ULog(str(ulg), ["vehicle_status", "failsafe_flags", "estimator_status_flags", "vehicle_local_position",
                        "vehicle_local_position_groundtruth"])
    vs = topic(u, "vehicle_status")
    tv = vs["timestamp"] * 1e-6
    trans, last = [], None
    for t, n, f in zip(tv, vs["nav_state"], vs["failsafe"]):
        if t < t0 - 1 or t > t1 + 15:
            continue
        if (n, f) != last:
            trans.append({"t_rel": round(float(t - t0), 2), "nav_state": NAV.get(int(n), int(n)), "failsafe": bool(f)})
            last = (n, f)
    out["status"] = trans
    ff = topic(u, "failsafe_flags")
    if ff is not None:
        tf = ff["timestamp"] * 1e-6
        for k in ("local_position_invalid", "local_altitude_invalid"):
            x = first(tf, ff[k].astype(bool), t0)
            out[f"{k}_after_s"] = None if x is None or x > t1 + 15 else round(x - t0, 2)
    sf = topic(u, "estimator_status_flags")
    ts = sf["timestamp"] * 1e-6
    off = first(ts, ~sf["cs_ev_pos"].astype(bool), t0)
    out["ev_pos_off_after_s"] = None if off is None or off > t1 + 1 else round(off - t0, 2)
    back = first(ts, sf["cs_ev_pos"].astype(bool), t1)
    out["ev_pos_back_after_s"] = None if back is None else round(back - t1, 2)
    dr = first(ts, sf["cs_inertial_dead_reckoning"].astype(bool), t0)
    out["dead_reckoning_after_s"] = None if dr is None or dr > t1 + 1 else round(dr - t0, 2)
    lp, gt = topic(u, "vehicle_local_position"), topic(u, "vehicle_local_position_groundtruth")
    tl, tg = lp["timestamp"] * 1e-6, gt["timestamp"] * 1e-6
    for k in ("xy_valid", "z_valid"):
        x = first(tl, ~lp[k].astype(bool), t0)
        out[f"{k}_lost_after_s"] = None if x is None or x > t1 + 15 else round(x - t0, 2)
    G = np.c_[gt["x"], gt["y"], gt["z"]]
    g0 = np.array([np.interp(t0, tg, G[:, k]) for k in range(3)])

    def drift(a, b):
        m = (tg >= a) & (tg <= b)
        if not m.any():
            return None, None
        d = G[m] - g0
        return 100 * float(np.hypot(d[:, 0], d[:, 1]).max()), 100 * float(np.abs(d[:, 2]).max())
    out["drift_during_xy_cm"], out["drift_during_z_cm"] = drift(t0, t1)
    out["drift_after_xy_cm"], out["drift_after_z_cm"] = drift(t1, t_end) if t_end > t1 else (None, None)
    m = (tg >= t0) & (tg <= max(t1, t_end))
    dz = -(G[m, 2] - g0[2])  # up positive
    out["truth_up_cm"], out["truth_down_cm"] = 100 * float(dz.max()), 100 * float(-dz.min())
    origin, _ = ev_origin(ulg)
    if origin is not None:
        on = np.array([origin[1], origin[0], -origin[2]])
        E = np.c_[lp["x"], lp["y"], lp["z"]] + on - np.c_[[np.interp(tl, tg, G[:, k]) for k in range(3)]].T
        k1 = min(np.searchsorted(tl, t1), len(tl) - 1)
        out["est_err_end_xy_cm"] = 100 * float(np.hypot(*E[k1, :2]))
        out["est_err_end_z_cm"] = 100 * float(abs(E[k1, 2]))
        m = (tl >= t1) & (tl <= t1 + 2)
        P = np.c_[lp["x"], lp["y"], lp["z"]]
        out["est_jump_after_cm"] = 100 * float(np.linalg.norm(np.diff(P[m], axis=0), axis=1).max()) if m.sum() > 2 \
            else None
    return out


def ms(v, f="{:.1f}"):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return (f + " ± " + f).format(np.mean(v), np.std(v, ddof=1)) if len(v) > 1 else f.format(v[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--out", default="results/p71b_drop.json")
    ap.add_argument("--png")
    a = ap.parse_args()
    res = [run(x) for x in a.ulogs]
    for r in res:
        r["group"] = re.sub(r"_\d{8}_\d{6}$", "", r["name"])
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    groups = defaultdict(list)
    for r in res:
        if "t_drop" in r:
            groups[r["group"]].append(r)
    gs = sorted(groups, key=lambda g: (g.split("_")[-1], float(re.search(r"drop(\d+)s", g).group(1))))
    rows = [("EV off in the EKF (cs_ev_pos false) after [s]", "ev_pos_off_after_s", "{:.2f}"),
            ("inertial dead reckoning after [s]", "dead_reckoning_after_s", "{:.2f}"),
            ("local position invalid (failsafe flag) after [s]", "local_position_invalid_after_s", "{:.2f}"),
            ("xy_valid lost after [s]", "xy_valid_lost_after_s", "{:.2f}"),
            ("truth drift during the dropout, xy max [cm]", "drift_during_xy_cm", "{:.1f}"),
            ("truth drift during the dropout, z max [cm]", "drift_during_z_cm", "{:.1f}"),
            ("truth drift 10 s after, xy max [cm]", "drift_after_xy_cm", "{:.1f}"),
            ("truth drift 10 s after, z max [cm]", "drift_after_z_cm", "{:.1f}"),
            ("estimate error at the end of the dropout, xy [cm]", "est_err_end_xy_cm", "{:.1f}"),
            ("estimate error at the end of the dropout, z [cm]", "est_err_end_z_cm", "{:.1f}"),
            ("largest estimate step in the 2 s after [cm]", "est_jump_after_cm", "{:.1f}"),
            ("EV fused again after [s]", "ev_pos_back_after_s", "{:.2f}"),
            ("truth height up max (until recovery / +10 s) [cm]", "truth_up_cm", "{:.1f}"),
            ("truth height down max [cm]", "truth_down_cm", "{:.1f}")]
    for k in ("HOLD_POS", "HOLD_ALT", "DESCEND", "RECOVERED", "EV_LANDED"):
        rows.append((f"handler {k} after [s]", None, k))
    print("| | " + " | ".join(f"{g} (n={len(groups[g])})" for g in gs) + " |\n|---|" + "---|" * len(gs))
    for lab, k, f in rows:
        if k is None:  # handler state f
            vals = [[r.get("handler", {}).get(f) for r in groups[g]] for g in gs]
            if all(v is None for vv in vals for v in vv):
                continue
            print(f"| {lab} | " + " | ".join(ms(v, "{:.2f}") + (f" ({sum(x is not None for x in v)}/{len(v)})")
                                             for v in vals) + " |")
            continue
        print(f"| {lab} | " + " | ".join(ms([r.get(k) for r in groups[g]], f) for g in gs) + " |")
    print("| landed on the stand | " + " | ".join(f"{sum(bool(r['landed_on_stand']) for r in groups[g])}/"
                                                  f"{len(groups[g])}" for g in gs) + " |")
    print("\nPX4 status transitions (t from the dropout start):")
    for g in gs:
        for r in groups[g]:
            print(f"  {r['name']}: " + ", ".join(f"{s['t_rel']:+.2f} {s['nav_state']}{' FS' if s['failsafe'] else ''}"
                                                for s in r["status"]))
    if a.png and gs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, phase in zip(axes, ("hover", "work")):
            for k, lab, c in (("drift_during_xy_cm", "xy during", "#1f5fa8"), ("drift_during_z_cm", "z during", "#d9822b"),
                              ("drift_after_xy_cm", "xy 10 s after", "#2a9d5c")):
                xs, ys = [], []
                for g in gs:
                    if g.endswith(phase):
                        s = float(re.search(r"drop(\d+)s", g).group(1))
                        for r in groups[g]:
                            if r.get(k) is not None:
                                xs.append(s)
                                ys.append(r[k])
                ax.plot(xs, ys, "o", color=c, label=lab, alpha=0.75)
            ax.set_xscale("log")
            ax.set_xticks([1, 3, 10])
            ax.set_xticklabels(["1", "3", "10"])
            ax.set_xlabel("EV dropout [s]")
            ax.set_ylabel("truth drift from the dropout start [cm]")
            ax.set_title(f"arm {'home, hovering at the table' if phase == 'hover' else 'working (pick)'}", fontsize=9)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.png, dpi=85)


if __name__ == "__main__":
    main()

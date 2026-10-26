#!/usr/bin/env python3
"""Phase 6 B round 4, decision 0: navigation sources, optical flow + distance sensor (airframe 4022, nav:=flow) vs
GNSS (4023, nav:=gps). Mean +- std over runs per (nav, controller).

    python3 analyze_nav.py logs/b4_*.ulg [--json results/phase6b_nav.json] [--plot results/phase6b_nav.png]

Hover window: mission hover_table: over_table + 5 s .. table_hover_end (drone over the table, arm at rest);
mission cycle: hover_settled + 1 s .. landing request (over the floor beside the stand).
  - ground truth xy: RMS about the mean, task_manager's 1.5 s wobble (max |p - p_latest| over 1.5 s), as in round 2
  - height error = (true height - estimated height), both from the takeoff point (means over the 2 s before the
    takeoff request, drone on the stand): what the planner's table distance is off by. Mean, std, min, max.
  - EKF xy error to ground truth from the takeoff point (bias = mean, and RMS about it)
Navigation: estimator_status_flags (share of the hover with opt_flow / rng_hgt / rng_terrain / baro_hgt), flow
quality, distance sensor reading and the EKF distance to the ground (vehicle_local_position.dist_bottom).
Table edge (the distance sensor goes from the floor to the table top on the way to the work position): timeline
of the flow run (not terminated) with the largest flight height error, in the plot.
Outcome per run (bag + ULog): arm contact with the table / drone / floor before the landing request, flight
termination (failure detector), max true tilt. Runs with a contact or a termination are left out of the hover
statistics (the hover window then holds the crash) and counted apart.
Flow camera scene (--plot-flow): the share of the flow camera's view (42 deg square, ray grid) that falls on the
table top, from the true pose (bag /truth/drone_pose) and the sensor offset of config/x500_arm.yaml, against the
error of the flow velocity (estimator_optical_flow_vel) to the true velocity, takeoff .. first contact.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from pyulog import ULog

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analyze_contacts as ac  # noqa: E402
from analyze_phase6b import SETTLE_TOL, bag_for, ev_time, mission, read_bag, wobble  # noqa: E402

HERE = Path(__file__).parent
FOV = 0.733038  # rad, flow_camera horizontal_fov (PX4 optical_flow model, gz/models/x500_arm/model.sdf)

FLAGS = ("cs_opt_flow", "cs_rng_hgt", "cs_rng_terrain", "cs_baro_hgt", "cs_gnss_pos", "cs_opt_flow_terrain",
         "cs_rng_kin_consistent", "cs_rng_fault")


def ds(u, name):
    try:
        return u.get_dataset(name).data
    except (KeyError, IndexError, ValueError):
        return None


def table_box():
    """world table box (indi_pick_place.sdf): centre xy, half extents in world x / y, top height"""
    import xml.etree.ElementTree as ET
    root = ET.parse(HERE / "gz" / "worlds" / "indi_pick_place.sdf").getroot()
    m = next(m for m in root.iter("model") if m.get("name") == "table")
    x, y, z, _, _, yaw = map(float, m.findtext("pose").split())
    sx, sy, sz = map(float, next(m.iter("box")).findtext("size").split())
    c, s_ = abs(np.cos(yaw)), abs(np.sin(yaw))
    return np.array([x, y]), np.array([c * sx + s_ * sy, s_ * sx + c * sy]) / 2, z + sz / 2


def sensor_offset():
    import yaml
    return np.array(yaml.safe_load(open(HERE / "config" / "x500_arm.yaml"))["flow_rangefinder"]["xyz"])


def quat_rot(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


_g = np.tan(np.linspace(-FOV / 2, FOV / 2, 15))
RAYS = np.array([[a, b, -1.0] for a in _g for b in _g])  # body frame, camera looking down


def table_view(p, q, box, off):
    """(share of the flow camera rays on the table top, centre ray (distance sensor) on the table)"""
    centre, half, top = box
    R = quat_rot(*q)
    s = p + R @ off
    if s[2] <= top:
        return np.nan, False
    d = RAYS @ R.T
    d = d[d[:, 2] < 0]
    k = (top - s[2]) / d[:, 2]
    hit = np.all(np.abs(s[:2] + k[:, None] * d[:, :2] - centre) <= half, axis=1)
    c = R @ np.array([0.0, 0.0, -1.0])
    on = c[2] < 0 and np.all(np.abs(s[:2] + (top - s[2]) / c[2] * c[:2] - centre) <= half)
    return float(np.mean(hit)), bool(on)


def outcome(ulg, D, t0, t1):
    """arm contacts (kind -> first time) between t0 and t1, termination time, max true tilt"""
    bag = bag_for(ulg)
    first = {}
    if bag is not None:
        for e in ac.episodes(ac.load_contacts(bag)):
            if t0 <= e["start"] <= t1 and e["kind"] in ("table", "drone", "ground", "ball"):
                first[e["kind"]] = min(first.get(e["kind"], np.inf), e["start"])
    vs = D["vehicle_status"]
    tv = t_of(vs)
    term = tv[(vs["nav_state"] == 13) & (tv >= t0)]
    a = D["vehicle_attitude_groundtruth"]
    ta = t_of(a)
    m = (ta >= t0) & (ta <= t1)
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (a["q[1]"][m] ** 2 + a["q[2]"][m] ** 2), -1, 1)))
    return {"contacts": {k: round(float(v), 2) for k, v in first.items()},
            "terminated_at": float(term[0]) if len(term) else None, "max_true_tilt_deg": float(tilt.max())}


def flow_scene(ulg, D, t0, t1):
    """samples (table share of the view, centre ray on the table, |v_flow - v_true|, |v_true|) from t0 to t1"""
    from geometry_msgs.msg import PoseStamped
    bag = bag_for(ulg)
    fv = D["estimator_optical_flow_vel"]
    if bag is None or fv is None:
        return None
    poses = read_bag(bag, "/truth/drone_pose", PoseStamped)
    tp = np.array([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for _, m in poses])
    gt = D["vehicle_local_position_groundtruth"]
    tf = t_of(fv)
    box, off = table_box(), sensor_offset()
    out = []
    for i in np.flatnonzero((tf >= t0) & (tf <= t1))[::5]:  # 10 Hz
        j = int(np.clip(np.searchsorted(tp, tf[i]) - 1, 0, len(tp) - 1))
        m = poses[j][1].pose
        share, on = table_view(np.array([m.position.x, m.position.y, m.position.z]),
                               (m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z), box, off)
        v = np.array([interp(t_of(gt), gt["vx"], tf[i]), interp(t_of(gt), gt["vy"], tf[i])])
        out.append((share, on, float(np.hypot(*(np.array([fv["vel_ne[0]"][i], fv["vel_ne[1]"][i]]) - v))),
                    float(np.hypot(*v))))
    return out


def interp(t_src, v, t):
    return np.interp(t, t_src, v)


def load(ulg):
    u = ULog(str(ulg))
    D = {n: ds(u, n) for n in ("vehicle_local_position", "vehicle_local_position_groundtruth", "estimator_status_flags",
                               "distance_sensor", "vehicle_optical_flow", "vehicle_status", "vehicle_attitude",
                               "indi_status", "failure_detector_status", "actuator_motors",
                               "vehicle_attitude_groundtruth", "estimator_optical_flow_vel")}
    D["params"] = u.initial_parameters
    D["messages"] = [(m.timestamp * 1e-6, m.message) for m in u.logged_messages]
    return D


def t_of(d):
    return d["timestamp"] * 1e-6


def nav_metrics(ulg):
    js = mission(ulg)
    ev = js["events"]
    D = load(ulg)
    lp, gt = D["vehicle_local_position"], D["vehicle_local_position_groundtruth"]
    tl, tg = t_of(lp), t_of(gt)
    what = js.get("what") or ("hover_table" if ev_time(ev, "over_table") is not None else "cycle")
    t_takeoff = next(e["t"] for e in ev if e["event"] == "service" and e["name"] == "/offboard_bridge/takeoff")
    if ev_time(ev, "table_hover_end") is not None:
        win = (ev_time(ev, "over_table") + 5.0, ev_time(ev, "table_hover_end"))
        what = "hover_table"
    else:
        t_land = next(e["t"] for e in ev if e["event"] == "service" and e["name"] == "/offboard_bridge/land")
        win = ((ev_time(ev, "hover_settled") or ev_time(ev, "airborne") + 8.0) + 1.0, t_land)
        what = "cycle"
    pre_g = (tg > t_takeoff - 2.0) & (tg < t_takeoff)
    pre_l = (tl > t_takeoff - 2.0) & (tl < t_takeoff)
    g0 = np.array([gt[k][pre_g].mean() for k in "xyz"])
    e0 = np.array([lp[k][pre_l].mean() for k in "xyz"])
    m = (tg >= win[0]) & (tg <= win[1])
    t = tg[m]
    pg = np.vstack([gt[k][m] for k in "xyz"]).T - g0
    pe = np.vstack([interp(tl, lp[k], t) for k in "xyz"]).T - e0
    xy = pg[:, :2]
    hgt_err = (-pg[:, 2]) - (-pe[:, 2])  # true height - estimated height (NED z down)
    e_xy = pe[:, :2] - xy
    mode = interp(t_of(D["indi_status"]), D["indi_status"]["mode"], t) if D["indi_status"] is not None else np.zeros(1)
    nav = "flow" if int(D["params"].get("EKF2_GPS_CTRL", 7)) == 0 else "gps"
    w = wobble(t, xy, t[0], t[-1])
    r = {"name": Path(ulg).stem, "what": what, "nav": nav, "ctrl": "indi" if np.mean(mode > 0.5) > 0.5 else "pid",
         "window": float(win[1] - win[0]), "landed_on_stand": js.get("landed_on_stand"),
         "xy_rms": float(np.sqrt(np.mean(np.sum((xy - xy.mean(0)) ** 2, axis=1)))),
         "wobble_med": float(np.median(w)), "wobble_p90": float(np.percentile(w, 90)),
         "wobble_share_4mm": float(np.mean(w < SETTLE_TOL)),
         "hgt_err_mean": float(hgt_err.mean()), "hgt_err_std": float(hgt_err.std()),
         "hgt_err_min": float(hgt_err.min()), "hgt_err_max": float(hgt_err.max()),
         "ekf_xy_bias": float(np.hypot(*e_xy.mean(0))),
         "ekf_xy_rms": float(np.sqrt(np.mean(np.sum((e_xy - e_xy.mean(0)) ** 2, axis=1))))}
    fl = D["estimator_status_flags"]
    tf = t_of(fl)
    mf = (tf >= win[0]) & (tf <= win[1])
    for k in FLAGS:
        if k in fl:
            r[f"share_{k}"] = float(np.mean(fl[k][mf]))
    if D["vehicle_optical_flow"] is not None:
        of = D["vehicle_optical_flow"]
        mo = (t_of(of) >= win[0]) & (t_of(of) <= win[1])
        r["flow_quality_mean"] = float(np.mean(of["quality"][mo])) if mo.any() else None
    if D["distance_sensor"] is not None:
        dsn = D["distance_sensor"]
        md = (t_of(dsn) >= win[0]) & (t_of(dsn) <= win[1])
        r["range_mean"] = float(np.mean(dsn["current_distance"][md])) if md.any() else None
        r["range_downward_share"] = float(np.mean(dsn["orientation"][md] == 25)) if md.any() else None
    r["max_tilt_deg"] = max_tilt(D, (t_takeoff, win[1]))
    # whole flight: height error from the takeoff to the landing request (table pass included)
    t_end = next((e["t"] for e in ev if e["event"] == "service" and e["name"] == "/offboard_bridge/land"), tg[-1])
    mm = (tg >= t_takeoff) & (tg <= t_end)
    he = (-(gt["z"][mm] - g0[2])) - (-(interp(tl, lp["z"], tg[mm]) - e0[2]))
    r["flight_hgt_err_min"], r["flight_hgt_err_max"] = float(he.min()), float(he.max())
    r.update(outcome(ulg, D, t_takeoff, t_end))
    r["crashed"] = bool(r["contacts"] or r["terminated_at"] is not None)
    if nav == "flow":
        t_first = min([t_end] + list(r["contacts"].values()) + ([r["terminated_at"]] if r["terminated_at"] else []))
        r["flow_scene"] = flow_scene(ulg, D, t_takeoff + 3.0, t_first - 0.5)
    r["resets_z"] = int(lp["z_reset_counter"][-1] - lp["z_reset_counter"][0])
    r["ekf_messages"] = [f"{tm:.1f} {msg}" for tm, msg in D["messages"] if t_takeoff - 5 < tm and
                         any(k in msg for k in ("RNG", "rng", "range", "flow", "height", "terrain", "Failsafe",
                                                "failure", "termination", "Terminat"))][:30]
    return r


def max_tilt(D, win):
    a = D["vehicle_attitude"]
    ta = t_of(a)
    m = (ta >= win[0]) & (ta <= win[1])
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (a["q[1]"][m] ** 2 + a["q[2]"][m] ** 2), -1, 1)))
    return float(tilt.max()) if m.any() else None


ROWS = [("window", "hover window [s]", 1, "{:.0f}"),
        ("xy_rms", "xy RMS about the mean (ground truth) [cm]", 100, "{:.2f}"),
        ("wobble_med", "xy wobble over 1.5 s, median [cm]", 100, "{:.2f}"),
        ("wobble_p90", "xy wobble over 1.5 s, 90th percentile [cm]", 100, "{:.2f}"),
        ("wobble_share_4mm", "share of 1.5 s windows below 4 mm [%]", 100, "{:.0f}"),
        ("hgt_err_mean", "height error (true - estimate), mean [cm]", 100, "{:+.2f}"),
        ("hgt_err_std", "height error, std [cm]", 100, "{:.2f}"),
        ("hgt_err_min", "height error, min [cm]", 100, "{:+.2f}"),
        ("hgt_err_max", "height error, max [cm]", 100, "{:+.2f}"),
        ("flight_hgt_err_min", "height error over the flight, min [cm]", 100, "{:+.2f}"),
        ("flight_hgt_err_max", "height error over the flight, max [cm]", 100, "{:+.2f}"),
        ("ekf_xy_bias", "EKF xy error, bias [cm]", 100, "{:.2f}"),
        ("ekf_xy_rms", "EKF xy error, RMS about the bias [cm]", 100, "{:.2f}"),
        ("share_cs_opt_flow", "hover share fusing flow [%]", 100, "{:.0f}"),
        ("share_cs_rng_hgt", "hover share range height [%]", 100, "{:.0f}"),
        ("share_cs_rng_terrain", "hover share range terrain [%]", 100, "{:.0f}"),
        ("share_cs_baro_hgt", "hover share baro height [%]", 100, "{:.0f}"),
        ("max_tilt_deg", "max tilt, takeoff .. end of hover [deg]", 1, "{:.1f}")]


def summarize(runs):
    groups, all_runs = {}, {}
    for r in runs:
        all_runs.setdefault((r["what"], r["nav"], r["ctrl"]), []).append(r)
        if not r["crashed"]:
            groups.setdefault((r["what"], r["nav"], r["ctrl"]), []).append(r)
    lines = ["\noutcome (takeoff .. landing request)\n| run | arm contacts (first, s) | terminated [s] | max true tilt "
             "[deg] | landed on the stand |", "|---|---|---|---|---|"]
    for k in sorted(all_runs):
        for r in all_runs[k]:
            lines.append(f"| {r['name']} | {r['contacts'] or '-'} | {r['terminated_at'] or '-'} | "
                         f"{r['max_true_tilt_deg']:.0f} | {r['landed_on_stand']} |")
    lines.append("\nhover statistics over the runs without contact or termination")
    for what in sorted({k[0] for k in groups}):
        keys = sorted(k for k in groups if k[0] == what)
        lines.append(f"\n{what}\n| metric | " + " | ".join(f"{k[1]} {k[2]} (n={len(groups[k])})" for k in keys) + " |")
        lines.append("|---|" + "---|" * len(keys))
        for key, label, scale, fmt in ROWS:
            cells = []
            for k in keys:
                v = [r[key] for r in groups[k] if r.get(key) is not None]
                cells.append(f"{fmt.format(np.mean(v) * scale)} ± {np.std(v) * scale:.2f}" if v else "-")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines), groups


def plot(runs, out):
    """timeline of the flow hover_table run (not terminated) with the largest flight height error: the table edge
    under the distance sensor"""
    flow = [r for r in runs if r["nav"] == "flow" and r["what"] == "hover_table" and r.get("terminated_at") is None]
    if not flow:
        return
    flow.sort(key=lambda r: -max(abs(r["flight_hgt_err_min"]), abs(r["flight_hgt_err_max"])))
    ulg = Path(__file__).parent / "logs" / (flow[0]["name"] + ".ulg")
    js = mission(ulg)
    ev = js["events"]
    D = load(ulg)
    lp, gt, fl, dsn = (D[k] for k in ("vehicle_local_position", "vehicle_local_position_groundtruth",
                                      "estimator_status_flags", "distance_sensor"))
    t_takeoff = next(e["t"] for e in ev if e["event"] == "service" and e["name"] == "/offboard_bridge/takeoff")
    t_end = ev_time(ev, "table_hover_end") or t_of(lp)[-1]
    tl, tg = t_of(lp), t_of(gt)
    g0 = gt["z"][(tg > t_takeoff - 2) & (tg < t_takeoff)].mean()
    e0 = lp["z"][(tl > t_takeoff - 2) & (tl < t_takeoff)].mean()
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    m = (tg >= t_takeoff) & (tg <= t_end)
    ax[0].plot(tg[m], -(gt["z"][m] - g0), color="k", lw=1.5, label="true height above the takeoff point")
    ml = (tl >= t_takeoff) & (tl <= t_end)
    ax[0].plot(tl[ml], -(lp["z"][ml] - e0), color="tab:red", lw=1.2, label="EKF estimate")
    ax[0].set_ylabel("height [m]")
    ax[0].legend(fontsize=8)
    he = -(gt["z"][m] - g0) - np.interp(tg[m], tl, -(lp["z"] - e0))
    ax[1].plot(tg[m], 100 * he, color="tab:purple")
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set_ylabel("true - estimate [cm]")
    for k, c in (r.get("contacts") or {}).items() if (r := flow[0]) else ():
        for a in ax[:2]:
            a.axvline(c, color="#d1495b", lw=1.2)
        ax[0].text(c, ax[0].get_ylim()[1] * 0.9, f" arm - {k}", color="#d1495b", fontsize=8)
    td = t_of(dsn)
    md = (td >= t_takeoff) & (td <= t_end)
    ax[2].plot(td[md], dsn["current_distance"][md], ".", ms=2, color="tab:blue", label="distance sensor")
    ax[2].plot(tl[ml], lp["dist_bottom"][ml], color="tab:orange", lw=1.2, label="EKF distance to the ground")
    ax[2].set_ylabel("[m]")
    ax[2].legend(fontsize=8)
    tf = t_of(fl)
    mf = (tf >= t_takeoff) & (tf <= t_end)
    for i, k in enumerate(("cs_rng_hgt", "cs_rng_terrain", "cs_baro_hgt", "cs_opt_flow", "cs_rng_kin_consistent")):
        ax[3].fill_between(tf[mf], i + 0.1, i + 0.1 + 0.8 * fl[k][mf], step="post", alpha=0.7)
    ax[3].set_yticks(np.arange(5) + 0.5, ["rng_hgt", "rng_terrain", "baro_hgt", "opt_flow", "rng_kin_consistent"],
                     fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
        for k in ("over_table", "table_hover_end"):
            if ev_time(ev, k) is not None:
                a.axvline(ev_time(ev, k), color="k", lw=0.8, ls="--")
    ax[3].set_xlabel("sim time [s]")
    fig.suptitle(f"{flow[0]['name']}: optical flow + distance sensor, table edge under the sensor on the way to "
                 "the work position", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


SCENES = [("floor only", lambda sh, on: sh == 0), ("mixed, range on the floor", lambda sh, on: 0 < sh < 1 and not on),
          ("mixed, range on the table", lambda sh, on: 0 < sh < 1 and on), ("table only", lambda sh, on: sh == 1)]


def flow_scene_table(runs):
    smp = [x for r in runs if r.get("flow_scene") for x in r["flow_scene"] if not np.isnan(x[0])]
    if not smp:
        return ""
    lines = ["\nflow velocity error by camera scene (flow runs, takeoff + 3 s .. first contact, 10 Hz)",
             "| scene | samples | abs(v_flow - v_true) median [cm/s] | 90th percentile [cm/s] | true speed median [cm/s] |",
             "|---|---|---|---|---|"]
    for name, f in SCENES:
        e = np.array([(x[2], x[3]) for x in smp if f(x[0], x[1])])
        if len(e):
            lines.append(f"| {name} | {len(e)} | {100 * np.median(e[:, 0]):.1f} | {100 * np.percentile(e[:, 0], 90):.1f} | "
                         f"{100 * np.median(e[:, 1]):.1f} |")
    return "\n".join(lines)


def plot_flow(runs, out):
    smp = np.array([x for r in runs if r.get("flow_scene") for x in r["flow_scene"] if not np.isnan(x[0])], float)
    if not len(smp):
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for on, c, lab in ((0, "#2e86ab", "distance sensor on the floor"), (1, "#d1495b", "distance sensor on the table")):
        m = smp[:, 1] == on
        ax[0].scatter(smp[m, 0] * 100, smp[m, 2] * 100, s=6, alpha=0.4, color=c, label=lab)
    ax[0].set_xlabel("share of the flow camera view on the table top [%]")
    ax[0].set_ylabel("abs(v_flow - v_true) [cm/s]")
    ax[0].legend(fontsize=8)
    names = [n for n, _ in SCENES]
    data = [smp[[f(s, bool(o)) for s, o in smp[:, :2]], 2] * 100 for _, f in SCENES]
    ax[1].boxplot([d if len(d) else [np.nan] for d in data], showfliers=False)
    ax[1].set_xticks(range(1, len(names) + 1), [f"{n}\n(n={len(d)})" for n, d in zip(names, data)], fontsize=8)
    ax[1].set_ylabel("abs(v_flow - v_true) [cm/s]")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("optical flow velocity error against the table in the flow camera view (all flow runs, before any "
                 "contact)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--plot")
    ap.add_argument("--plot-flow")
    a = ap.parse_args()
    runs = []
    for f in sorted(a.ulogs):
        try:
            runs.append(nav_metrics(f))
        except Exception as e:  # noqa: BLE001
            print(f"{f}: skipped ({e})")
    text, _ = summarize(runs)
    print(text)
    print(flow_scene_table(runs))
    if a.json:
        Path(a.json).write_text(json.dumps(runs, indent=1))
    if a.plot:
        plot(runs, a.plot)
    if a.plot_flow:
        plot_flow(runs, a.plot_flow)


if __name__ == "__main__":
    main()

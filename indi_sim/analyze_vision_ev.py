#!/usr/bin/env python3
"""P7-3 round 5 item 3 (2026-10-29): the camera pose from the table markers (onboard_vision /vision/drone_pose) as an
EV source for P7-2, offline on the servo pick bags (not fused into the EKF), against P71_REPORT section 10.

Per run and mission phase (mission.json events):
  takeoff     takeoff request .. airborne (on the stand, rising)
  to_table    airborne .. over_table (hover settle, flight to the work position)
  approach    over_table .. close start (arm out, task_manager RETURNING)
  closing     close start .. + 1 s (fingers closing, gripper over the ball)
  carry       + 1 s .. pick_done (lift, put back, arm home)
  landing     pick_done .. landed (flight back to the stand, descent)
  coverage    share of the phase time with a valid pose at most 1/15 s (and 1/30 s) old (P71 sec 10: >= 15 Hz,
              recommended >= 30 Hz); pose rate; longest gap (the EV loss the drone has to ride through: <= 3 s)
  error       /vision/drone_pose - /truth/drone_pose (model origin, world) at the pose stamp: mean (bias) and std
              (noise) per axis, yaw; the requirement: noise <= 2 cm (target 1), bias <= 1 cm, yaw std <= 0.05 rad
  latency     capture (image stamp) -> publish (bag arrival, sim clock) of the pose; the Pi processing is not in it
  distance    camera to the table centre (m), median over the phase; and over the whole flight, the share of time
              with a pose <= 1/15 s old and the noise binned by the horizontal camera - table centre distance

usage: source ~/INDI_drone/aerial_manip_ws/install/setup.bash
       python3 analyze_vision_ev.py --out results/p73_vision_ev 'logs/p73s3_servo_pick_*.mission.json' ...
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

import analyze_servo as A
from analyze_phase6b import read_bag

PHASES = ("takeoff", "to_table", "approach", "closing", "carry", "landing")
DIST_BINS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.5))  # m, horizontal
CAM_XYZ = np.array([0.15, 0.10, -0.027])  # perception_servo camera mount, base_link (f450_arm.yaml)


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def run(js_path):
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import JointState
    js = json.loads(Path(js_path).read_text())
    tag, day, hms = Path(js_path).name[:-len(".mission.json")].rsplit("_", 2)
    bag = sorted((A.HERE / "logs" / "bags").glob(f"{tag}_{day}_*"),
                 key=lambda b: abs(int(b.name.rsplit("_", 1)[1]) - int(hms)))[0]
    ev = {}
    for e in js["events"]:
        ev.setdefault(e["event"], []).append(e["t"])
    first = lambda k: ev[k][0] if k in ev else None  # noqa: E731
    t_to = next((e["t"] for e in js["events"] if e["event"] == "service" and e.get("name", "").endswith("/takeoff")),
                None)
    t_land = next((e["t"] for e in js["events"] if e["event"] == "service" and e.get("name", "").endswith("/land")),
                  None)
    J = read_bag(bag, "/joint_states", JointState)
    tj = np.array([A.stamp(m) for _, m in J])
    qa = np.array([dict(zip(m.name, m.position)).get("Revolute_Joint_Active", 0.0) for _, m in J])
    states = [(e["t"], e.get("state", "")) for e in js["events"] if e["event"] == "task_state"]
    t_ret = next((t for t, s in states if s.startswith("RETURNING")), None)
    k = np.flatnonzero((tj > (t_ret or 1e9)) & (qa > 0.05))
    t_close = float(tj[k[0]]) if len(k) else None
    td, pd, Rd = A.poses(bag, "/truth/drone_pose")
    t_end = first("landed") or (td[-1] if t_land is not None else None)
    bounds = {"takeoff": (t_to, first("airborne")), "to_table": (first("airborne"), first("over_table")),
              "approach": (first("over_table"), t_close), "closing": (t_close, t_close + 1.0 if t_close else None),
              "carry": (t_close + 1.0 if t_close else None, first("pick_done")),
              "landing": (first("pick_done"), t_end)}
    P = read_bag(bag, "/vision/drone_pose", PoseStamped)
    tv = np.array([A.stamp(m) for _, m in P])
    arrive = np.array([t for t, _ in P])
    pv = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in P])
    Rv = [A.quat_R(m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z)
          for _, m in P]
    info = json.loads(A.WORLD_JSON.read_text())
    T = info["table_pose"]
    table_c = np.array([T[0], T[1], T[2]]) + A.gen.rot_axis([0, 0, 1], T[3]) @ [0.0, -0.19, 0.0]
    out = {"run": bag.name, "seed": (js.get("meta") or {}).get("seed"), "phases": {}}
    for ph, (a, b) in bounds.items():
        if a is None or b is None or b <= a:
            continue
        grid = np.arange(a, b, 0.01)
        m = (tv >= a) & (tv < b)
        # pose age on a 100 Hz grid (sim): the latest pose stamp at or before each instant
        idx = np.searchsorted(tv, grid, side="right") - 1
        age = np.where(idx >= 0, grid - tv[np.maximum(idx, 0)], np.inf)
        gaps = np.diff(np.concatenate([[a], tv[m], [b]]))
        d = {"dur_s": float(b - a), "n": int(m.sum()), "rate_hz": float(m.sum() / (b - a)),
             "cov15": float(np.mean(age <= 1 / 15 + 1e-6)), "cov30": float(np.mean(age <= 1 / 30 + 0.004)),
             "max_gap_s": float(gaps.max())}
        i_t = np.array([A.at(td, t) for t in grid[::20]])
        cam = np.array([pd[i] + Rd[i] @ (CAM_XYZ + [0, 0, A.BASE_LINK_Z]) for i in i_t])
        d["dist_table_m"] = float(np.median(np.linalg.norm(cam - table_c, axis=1)))
        if m.sum() >= 5:
            e, ey = [], []
            for i in np.flatnonzero(m):
                j = A.at(td, tv[i])
                e.append(pv[i] - pd[j])
                ey.append(math.remainder(yaw_of(Rv[i]) - yaw_of(Rd[j]), 2 * math.pi))
            e = np.array(e)
            d.update(bias_m=e.mean(0).tolist(), std_m=e.std(0).tolist(), yaw_std_rad=float(np.std(ey)),
                     latency_ms=[float(np.percentile(1000 * (arrive[m] - tv[m]), q)) for q in (50, 90, 100)])
        out["phases"][ph] = d
    # whole flight, binned by the horizontal camera - table centre distance
    a, b = t_to, t_end
    if a is not None and b is not None:
        grid = np.arange(a, b, 0.05)
        idx = np.searchsorted(tv, grid, side="right") - 1
        age = np.where(idx >= 0, grid - tv[np.maximum(idx, 0)], np.inf)
        i_t = np.array([A.at(td, t) for t in grid])
        cam = np.array([pd[i] + Rd[i] @ (CAM_XYZ + [0, 0, A.BASE_LINK_Z]) for i in i_t])
        hd = np.hypot(*(cam - table_c)[:, :2].T)
        out["by_dist"] = []
        iv = [A.at(td, t) for t in tv]
        camv = np.array([pd[i] + Rd[i] @ (CAM_XYZ + [0, 0, A.BASE_LINK_Z]) for i in iv]).reshape(-1, 3)
        hv = np.hypot(*(camv - table_c)[:, :2].T)
        for lo, hi in DIST_BINS:
            m = (hd >= lo) & (hd < hi)
            mv = (hv >= lo) & (hv < hi) & (tv >= a) & (tv < b)
            e = np.array([pv[i] - pd[A.at(td, tv[i])] for i in np.flatnonzero(mv)]) if mv.sum() >= 5 else None
            out["by_dist"].append({"bin": [lo, hi], "time_s": float(0.05 * m.sum()),
                                   "cov15": float(np.mean(age[m] <= 1 / 15 + 1e-6)) if m.any() else None,
                                   "std_m": e.std(0).tolist() if e is not None else None})
    return out


def ms(xs, f="{:.1f}"):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return "–"
    return (f + " ± " + f).format(np.mean(xs), np.std(xs, ddof=1) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("missions", nargs="+")
    ap.add_argument("--out", default="results/p73_vision_ev")
    a = ap.parse_args()
    runs = [run(f) for g in a.missions for f in sorted(glob.glob(g))]
    Path(a.out + ".json").write_text(json.dumps(runs, indent=1))
    g = lambda ph, k: [r["phases"][ph].get(k) for r in runs if ph in r["phases"]]  # noqa: E731
    L = [f"# Camera pose from the table markers as an EV source (offline, {len(runs)} servo pick runs)", "",
         "Generated by `indi_sim/analyze_vision_ev.py`; mean ± std over the runs. Requirement: P71_REPORT section 10.",
         "",
         "| phase | camera - table [m] | pose rate [Hz] | time with a pose <= 1/15 s old [%] | <= 1/30 s [%] | "
         "longest gap [s] | bias x / y / z [cm] | noise σ x / y / z [cm] | yaw σ [rad] | capture -> publish p50 / max "
         "[ms] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ph in PHASES:
        if not g(ph, "dur_s"):
            continue
        b = [x for x in g(ph, "bias_m") if x is not None]
        s = [x for x in g(ph, "std_m") if x is not None]
        lat = [x for x in g(ph, "latency_ms") if x is not None]
        bias = " / ".join(ms([100 * v[i] for v in b]) for i in range(3)) if b else "–"
        std = " / ".join(ms([100 * v[i] for v in s]) for i in range(3)) if s else "–"
        L.append(f"| {ph} | {ms(g(ph, 'dist_table_m'), '{:.2f}')} | {ms(g(ph, 'rate_hz'))} | "
                 f"{ms([100 * x for x in g(ph, 'cov15')])} | {ms([100 * x for x in g(ph, 'cov30')])} | "
                 f"{ms(g(ph, 'max_gap_s'), '{:.2f}')} (max {max(g(ph, 'max_gap_s')):.2f}) | {bias} | {std} | "
                 f"{ms(g(ph, 'yaw_std_rad'), '{:.3f}')} | "
                 f"{ms([x[0] for x in lat], '{:.0f}')} / {ms([x[2] for x in lat], '{:.0f}')} |")
    L += ["", "## By the horizontal camera - table centre distance (whole flight, takeoff .. landed)", "",
          "| distance [m] | flight time in the bin [s] | time with a pose <= 1/15 s old [%] | noise σ x / y / z [cm] |",
          "|---|---|---|---|"]
    for k, (lo, hi) in enumerate(DIST_BINS):
        rows = [r["by_dist"][k] for r in runs if "by_dist" in r]
        cov = [x["cov15"] for x in rows if x["cov15"] is not None]
        st = [x["std_m"] for x in rows if x["std_m"] is not None]
        L.append(f"| {lo:.1f}-{hi:.1f} | {ms([x['time_s'] for x in rows])} | {ms([100 * c for c in cov])} | "
                 + (" / ".join(ms([100 * v[i] for v in st]) for i in range(3)) if st else "–") + " |")
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    plot(runs, a.out + ".png")
    print("\n".join(L))


def plot(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    x = np.arange(len(PHASES))
    for ax, (key, title, f, req) in zip(axs, [
            ("cov15", "time with a pose <= 1/15 s old [%]", lambda v: 100 * v, None),
            ("std_m", "noise σ, largest axis [cm]", lambda v: 100 * max(v), 2.0),
            ("max_gap_s", "longest gap without a pose [s]", lambda v: v, 3.0)]):
        for k, ph in enumerate(PHASES):
            ys = [f(r["phases"][ph][key]) for r in runs if ph in r["phases"] and r["phases"][ph].get(key) is not None]
            ax.scatter([k] * len(ys), ys, s=30, color="#1f5fa8", edgecolor="white", linewidth=1.2, zorder=2)
            if ys:
                ax.plot([k - 0.25, k + 0.25], [np.median(ys)] * 2, color="#222222", lw=2, zorder=3)
        if req is not None:
            ax.axhline(req, color="#a83232", lw=1, ls="--")
            ax.text(len(PHASES) - 0.5, req, " requirement", color="#a83232", fontsize=8, va="bottom", ha="right")
        ax.set_xticks(x)
        ax.set_xticklabels(PHASES, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axs[2].set_yscale("symlog", linthresh=1.0)
    fig.suptitle("Camera pose from the table markers as EV (offline), per mission phase; black bar = median",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main()

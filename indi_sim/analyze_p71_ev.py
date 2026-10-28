#!/usr/bin/env python3
"""Phase 7 P7-1: external vision (fake motion capture, aerial_manip_sim fake_mocap, airframe 4024).

    python3 analyze_p71_ev.py logs/p71_*.ulg [--out results/p71_ev.json] [--png results/p71_ev.png]

Group = tag (the file name without the date). Per run, airborne window = truth height > 2 cm above the start:
  estimate error  vehicle_local_position + the EV origin (fake_mocap origin_enu, from the launch log) - PX4 SITL ground
                  truth (vehicle_local_position_groundtruth: world ENU -> NED, no offset): xy RMS / max, z RMS / max |.|
  truth hover     xy RMS about the mean, z std (airborne samples within 10 cm of the median height)
  innovations     estimator_aid_src_ev_pos (per axis), ev_hgt, ev_yaw: innovation mean / std, test ratio p95 / max
                  (normalised innovation squared; gate EKF2_EVP_GATE 5 -> rejected above 25), rejected / fused share
  EV rate         vehicle_visual_odometry samples per second, airborne
  EV lag          effective delay of the EV height behind the truth as PX4 sees it (its timestamps after the uXRCE
                  time sync), fitted over the fast vertical motion (|vz| > 0.25 m/s: takeoff, landing); EKF2_EV_DELAY
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyulog import ULog

TOPICS = ["vehicle_local_position", "vehicle_local_position_groundtruth", "estimator_aid_src_ev_pos",
          "estimator_aid_src_ev_hgt", "estimator_aid_src_ev_yaw", "vehicle_visual_odometry"]


def ev_origin(ulg):
    """fake_mocap origin_enu and noise from the launch log of the run"""
    log = Path(str(ulg).replace(".ulg", ".launch.log"))
    txt = log.read_text(errors="replace") if log.exists() else ""
    m = re.search(r"FAKE MoCap.*?noise ([\d.]+) cm.*?origin \[([^\]]+)\]", txt)
    if not m:
        return None, None
    return np.array([float(v) for v in m.group(2).split(",")]), float(m.group(1)) / 100


def topic(u, name):
    """the largest instance of a topic (the logger can log it twice: default profile + logger_topics.txt)"""
    ds = [d for d in u.data_list if d.name == name]
    return max(ds, key=lambda d: len(d.data["timestamp"])).data if ds else None


def innov(d, idx, w):
    if d is None:
        return None
    t = d["timestamp"] * 1e-6
    m = (t >= w[0]) & (t <= w[1])
    if m.sum() < 10:
        return None
    sfx = f"[{idx}]" if idx is not None else ""
    i, r = d[f"innovation{sfx}"][m], d[f"test_ratio{sfx}"][m]
    return {"n": int(m.sum()), "mean": float(np.mean(i)), "std": float(np.std(i)), "test_p95": float(np.percentile(r, 95)),
            "test_max": float(np.max(r)), "rejected": float(np.mean(d["innovation_rejected"][m])),
            "fused": float(np.mean(d["fused"][m]))}


def run(ulg):
    u = ULog(str(ulg), TOPICS)
    lp, gt = topic(u, "vehicle_local_position"), topic(u, "vehicle_local_position_groundtruth")
    origin, noise = ev_origin(ulg)
    out = {"name": Path(ulg).stem, "noise_m": noise}
    tg = gt["timestamp"] * 1e-6
    P = np.c_[gt["x"], gt["y"], gt["z"]]
    up = tg[-P[:, 2] > -P[0, 2] + 0.02]
    if not len(up) or origin is None:
        return out
    w = (float(up[0]), float(up[-1]))
    out["airborne_s"] = w[1] - w[0]
    on = np.array([origin[1], origin[0], -origin[2]])  # ENU -> NED
    te = lp["timestamp"] * 1e-6
    m = (te >= w[0]) & (te <= w[1])
    E = np.c_[lp["x"][m], lp["y"][m], lp["z"][m]] + on - np.c_[[np.interp(te[m], tg, P[:, k]) for k in range(3)]].T
    exy = np.hypot(E[:, 0], E[:, 1])
    out.update({"est_xy_rms_cm": 100 * float(np.sqrt(np.mean(exy ** 2))), "est_xy_max_cm": 100 * float(exy.max()),
                "est_z_rms_cm": 100 * float(np.sqrt(np.mean(E[:, 2] ** 2))),
                "est_z_max_cm": 100 * float(np.abs(E[:, 2]).max()), "est_z_mean_cm": 100 * float(E[:, 2].mean())})
    mg = (tg >= w[0]) & (tg <= w[1])
    Pa = P[mg]
    Pa = Pa[np.abs(Pa[:, 2] - np.median(Pa[:, 2])) < 0.10]  # hover: within 10 cm of the median height
    out["truth_xy_rms_cm"] = 100 * float(np.sqrt(np.mean(np.sum((Pa[:, :2] - Pa[:, :2].mean(0)) ** 2, axis=1))))
    out["truth_z_std_cm"] = 100 * float(np.std(Pa[:, 2]))
    pos, hgt, yaw = (topic(u, f"estimator_aid_src_ev_{k}") for k in ("pos", "hgt", "yaw"))
    out["innov"] = {"pos_n": innov(pos, 0, w), "pos_e": innov(pos, 1, w), "hgt": innov(hgt, None, w),
                    "yaw": innov(yaw, None, w)}
    vo = topic(u, "vehicle_visual_odometry")
    if vo is not None:
        tv = vo["timestamp"] * 1e-6
        out["ev_rate_hz"] = float(((tv >= w[0]) & (tv <= w[1])).sum() / (w[1] - w[0]))
        fast = np.abs(np.interp(tv, tg, gt["vz"])) > 0.25
        if fast.sum() > 20:
            z_off = np.median(vo["position[2]"][~fast][:50] - np.interp(tv[~fast][:50], tg, gt["z"]))
            lags = np.arange(-0.02, 0.20, 0.001)
            err = [np.mean((vo["position[2]"][fast] - z_off - np.interp(tv[fast] - L, tg, gt["z"])) ** 2) for L in lags]
            out["ev_lag_ms"] = 1000 * float(lags[int(np.argmin(err))])
    out["ev_delay_param_ms"] = float(u.initial_parameters.get("EKF2_EV_DELAY", np.nan))
    return out


def ms(v, f="{:.2f}"):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return (f + " ± " + f).format(np.mean(v), np.std(v, ddof=1)) if len(v) > 1 else f.format(v[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ulogs", nargs="+")
    ap.add_argument("--out", default="results/p71_ev.json")
    ap.add_argument("--png")
    a = ap.parse_args()
    res = [run(x) for x in a.ulogs]
    for r in res:
        r["group"] = re.sub(r"_\d{8}_\d{6}$", "", r["name"])
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    groups = defaultdict(list)
    for r in res:
        if "est_xy_rms_cm" in r:
            groups[r["group"]].append(r)
    gi = lambda rs, k, f: [(r["innov"].get(k) or {}).get(f) for r in rs]  # noqa: E731
    rows = [("EV noise (fake_mocap) [cm]", lambda rs: ms([100 * r["noise_m"] for r in rs], "{:.1f}")),
            ("EV rate airborne [Hz]", lambda rs: ms([r.get("ev_rate_hz") for r in rs], "{:.0f}")),
            ("EKF2_EV_DELAY [ms]", lambda rs: ms([r.get("ev_delay_param_ms") for r in rs], "{:.0f}")),
            ("EV effective lag behind the truth [ms]", lambda rs: ms([r.get("ev_lag_ms") for r in rs], "{:.0f}")),
            ("estimate - truth, xy RMS [cm]", lambda rs: ms([r["est_xy_rms_cm"] for r in rs])),
            ("estimate - truth, xy max [cm]", lambda rs: ms([r["est_xy_max_cm"] for r in rs])),
            ("estimate - truth, z RMS [cm]", lambda rs: ms([r["est_z_rms_cm"] for r in rs])),
            ("estimate - truth, z max abs (worst height error) [cm]", lambda rs: ms([r["est_z_max_cm"] for r in rs])),
            ("truth xy RMS about the mean [cm]", lambda rs: ms([r["truth_xy_rms_cm"] for r in rs])),
            ("truth z std [cm]", lambda rs: ms([r["truth_z_std_cm"] for r in rs]))]
    for k, lab in (("pos_n", "EV pos N"), ("pos_e", "EV pos E"), ("hgt", "EV height"), ("yaw", "EV yaw")):
        unit, sc = ("rad", 1.0) if k == "yaw" else ("cm", 100.0)
        rows += [(f"{lab} innovation std [{unit}]",
                  lambda rs, k=k, sc=sc: ms([None if v is None else sc * v for v in gi(rs, k, "std")], "{:.3g}")),
                 (f"{lab} test ratio p95 / max", lambda rs, k=k: f"{ms(gi(rs, k, 'test_p95'), '{:.2g}')} / "
                                                                  f"{ms(gi(rs, k, 'test_max'), '{:.2g}')}"),
                 (f"{lab} rejected / fused share", lambda rs, k=k: f"{ms(gi(rs, k, 'rejected'), '{:.3f}')} / "
                                                                    f"{ms(gi(rs, k, 'fused'), '{:.3f}')}")]
    gs = sorted(groups)
    print("| | " + " | ".join(f"{g} (n={len(groups[g])})" for g in gs) + " |\n|---|" + "---|" * len(gs))
    for name, f in rows:
        print(f"| {name} | " + " | ".join(f(groups[g]) for g in gs) + " |")
    if a.png and gs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        noise = [100 * np.mean([r["noise_m"] for r in groups[g]]) for g in gs]
        order = np.argsort(noise)
        by_noise = len(set(noise)) == len(gs)  # else (one noise level): one column per group, delay / rate labels
        if not by_noise:
            cfg = lambda g: (np.mean([r.get("ev_delay_param_ms", 0) for r in groups[g]]),  # noqa: E731
                             -np.mean([r.get("ev_rate_hz", 0) for r in groups[g]]))
            order = sorted(range(len(gs)), key=lambda i: cfg(gs[i]))
            xs = {i: k for k, i in enumerate(order)}
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, (k, lab) in zip(axes, (("est_xy_rms_cm", "estimate − truth, xy RMS [cm]"),
                                       ("est_z_max_cm", "worst height error |estimate − truth| [cm]"),
                                       ("truth_xy_rms_cm", "truth hover xy RMS about the mean [cm]"))):
            for i in order:
                vals = [r[k] for r in groups[gs[i]]]
                x = noise[i] if by_noise else xs[i]
                ax.plot([x] * len(vals), vals, "o", color="#1f5fa8", alpha=0.6)
                ax.errorbar(x, np.mean(vals), yerr=np.std(vals, ddof=1) if len(vals) > 1 else 0,
                            fmt="s", color="#d9822b", capsize=4)
            if by_noise:
                ax.set_xlabel("fake MoCap white noise σ [cm]")
            else:
                ax.set_xticks(range(len(order)))
                ax.set_xticklabels([f"{groups[gs[i]][0].get('ev_delay_param_ms', 0):.0f} ms\n"
                                    f"{np.mean([r.get('ev_rate_hz', 0) for r in groups[gs[i]]]):.0f} Hz"
                                    for i in order], fontsize=8)
                ax.set_xlabel(f"EV delay (EKF2_EV_DELAY) / rate, noise {noise[0]:.1f} cm")
            ax.set_title(lab, fontsize=9)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.png, dpi=85)


if __name__ == "__main__":
    main()

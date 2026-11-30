#!/usr/bin/env python3
"""Bench: load sag (ADC angle - command) per joint vs load, at the grasp pose.

The arm goes to the pose (servo deg, --pose; default the c6 grasp pose rounded), then for each load in --loads [g]
the script asks to hang that mass in the gripper (Enter to continue; --sim sets it), approaches the pose from above
and from below (the dead band adds +-band/2 depending on the side), holds `hold` s and records the settled
feedback - command per joint: mean ± std over the trials. The slope sag / load per joint is a least-squares fit.
The sim's `servo_sag covip` (J2 0.6, J3 1.8, J4 1.4 deg) is CoVip's single measurement holding the object.

    python3 -m arm_hw.bench.sag --port /dev/ttyUSB0 --loads 0,30,60,100 --out ~/INDI_drone/indi_sim/results/bench_sag
    python3 -m arm_hw.bench.sag --sim --out /tmp/x
"""
import argparse
import json

import numpy as np

from arm_hw.bench.esp32link import add_common, connect, fmt_ms, mean_std, set_line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--pose", default="90,120,60,90", help="servo deg J1-J4 (deg(q) + 90)")
    ap.add_argument("--loads", default="0,30,60,100", help="g")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--hold", type=float, default=2.0)
    a = ap.parse_args()
    esp = connect(a)
    pose = [float(v) for v in a.pose.split(",")]
    loads = [float(v) for v in a.loads.split(",")]
    rows, out = [], {"pose": pose, "loads": {}}
    for m in loads:
        if a.sim:
            esp.load = m
        else:
            input(f"hang {m:g} g in the gripper (0 = empty), then Enter ")
        errs = {"above": [], "below": []}
        for _ in range(a.reps):
            for side, s in (("above", +1), ("below", -1)):
                esp.send(set_line([p + s * 5 for p in pose]))
                esp.wait(1.0)
                tc = esp.send(set_line(pose))
                esp.wait(a.hold)
                t, d, _ = esp.angles(tc + a.hold / 2, tc + a.hold)
                e = d.mean(0) - np.array(pose)
                errs[side].append(e)
                rows.append([m, s, *e])
        both = np.array(errs["above"] + errs["below"])
        out["loads"][f"{m:g}"] = {
            "mean_deg": [mean_std(both[:, j]) for j in range(4)],
            "above": [mean_std(np.array(errs["above"])[:, j]) for j in range(4)],
            "below": [mean_std(np.array(errs["below"])[:, j]) for j in range(4)]}
    R = np.array(rows)
    slope = [float(np.polyfit(R[:, 0], R[:, 2 + j], 1)[0]) * 100 if len(set(R[:, 0])) > 1 else np.nan
             for j in range(4)]
    out["slope_deg_per_100g"] = slope
    np.savetxt(a.out + ".csv", R, delimiter=",", fmt="%.4f", header="load_g,side(+1 above/-1 below),e1,e2,e3,e4")
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    L = ["# Bench: load sag (feedback - command)", "",
         f"{'SIMULATED ESP32 (made-up numbers)' if a.sim else 'port ' + a.port}, pose {pose} servo deg, {a.reps} "
         "trials per side and load", "", "| load [g] | J1 [deg] | J2 [deg] | J3 [deg] | J4 [deg] |", "|---|---|---|---|---|"]
    for m, r in out["loads"].items():
        L.append(f"| {m} | " + " | ".join(fmt_ms(v) for v in r["mean_deg"]) + " |")
    L.append("| slope [deg / 100 g] | " + " | ".join(f"{s:.2f}" for s in slope) + " |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for j in range(4):
            mu = [out["loads"][f"{m:g}"]["mean_deg"][j] for m in loads]
            ax.errorbar(loads, [x[0] for x in mu], yerr=[x[1] for x in mu], marker="o", capsize=3, label=f"J{j + 1}")
        ax.set(xlabel="load [g]", ylabel="feedback - command [deg]")
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=110)
    except ImportError:
        pass
    print("\n".join(L))


if __name__ == "__main__":
    main()

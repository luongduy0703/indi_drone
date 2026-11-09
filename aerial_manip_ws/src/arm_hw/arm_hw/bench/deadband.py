#!/usr/bin/env python3
"""Bench: dead band per joint from the ADC feedback (arm_hw firmware flashed, ADC wired, arm unloaded or loaded).

For each joint (the others at home 90 deg) and each step size (0.25, 0.5, 1, 1.5, 2 deg): approach the base angle from
below (base - 5 deg -> base) and from above (base + 5 deg -> base), settle, then command base + step in the same
direction, `reps` times, and from the opposite side. A step "moves" when the settled ADC angle changed by more than
max(3 sigma of the ADC noise, 0.1 deg). Output per joint / direction / size: share of steps that moved, settled
response (deg, mean ± std), settled error from the command (the dead band shows as error up to +-band/2 that depends
on the approach side). Dead band estimate: twice the mean |settled error| of the approach legs, and the smallest
step that moves in >= 80 % of the trials.

    python3 -m arm_hw.bench.deadband --port /dev/ttyUSB0 --joints 2,3 --base 90 --out ~/INDI_drone/indi_sim/results/bench_deadband
    python3 -m arm_hw.bench.deadband --sim --out /tmp/x       # dry run with the simulated ESP32
"""
import argparse
import json

import numpy as np

from arm_hw.bench.esp32link import HOME_DEG, add_common, connect, fmt_ms, mean_std, set_line

SIZES = (0.25, 0.5, 1.0, 1.5, 2.0)


def settled(esp, t0, settle):
    t, d, _ = esp.angles(t0 + settle * 0.5, t0 + settle)
    return d.mean(0) if len(t) else np.full(4, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--base", type=float, default=90.0, help="servo deg")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--settle", type=float, default=1.0, help="s after each command")
    a = ap.parse_args()
    esp = connect(a)
    joints = [int(j) - 1 for j in a.joints.split(",")]
    # ADC noise at rest
    cmd = list(HOME_DEG)
    esp.send(set_line(cmd))
    esp.wait(1.5)
    t0 = esp.now()
    esp.wait(2.0)
    _, d, _ = esp.angles(t0)
    sigma = d.std(0)
    rows, out = [], {"sigma_adc_deg": sigma.tolist(), "base": a.base, "joints": {}}
    for j in joints:
        res = {}
        for side in (-1, +1):  # approach from below (-1) / above (+1); the step continues in the approach direction
            for s in SIZES:
                moved, resp, err_app, err_step = [], [], [], []
                for _ in range(a.reps):
                    c = list(HOME_DEG)
                    c[j] = a.base + side * 5.0          # far side
                    esp.send(set_line(c))
                    esp.wait(a.settle)
                    c[j] = a.base                       # approach the base from that side
                    t1 = esp.send(set_line(c))
                    esp.wait(a.settle)
                    q_app = settled(esp, t1, a.settle)[j]
                    c[j] = a.base - side * s            # the step, same direction as the approach
                    t2 = esp.send(set_line(c))
                    esp.wait(a.settle)
                    q_step = settled(esp, t2, a.settle)[j]
                    r = abs(q_step - q_app)
                    moved.append(r > max(3 * sigma[j], 0.1))
                    resp.append(r)
                    err_app.append(q_app - a.base)
                    err_step.append(q_step - (a.base - side * s))
                    rows.append([j + 1, side, s, q_app, q_step, r, moved[-1]])
                res[f"{'below' if side < 0 else 'above'}_{s}"] = {
                    "moved": float(np.mean(moved)), "response": mean_std(resp), "err_approach": mean_std(err_app),
                    "err_step": mean_std(err_step)}
        app = [res[f"below_{s}"]["err_approach"][0] for s in SIZES], [res[f"above_{s}"]["err_approach"][0] for s in SIZES]
        band_err = float(np.nanmean(np.abs(app[0])) + np.nanmean(np.abs(app[1])))
        smallest = next((s for s in SIZES if min(res[f"below_{s}"]["moved"], res[f"above_{s}"]["moved"]) >= 0.8), None)
        out["joints"][f"J{j + 1}"] = {"steps": res, "band_from_errors_deg": band_err, "smallest_moving_step": smallest}
    np.savetxt(a.out + ".csv", np.array(rows, float), delimiter=",", fmt="%.4f",
               header="joint,side(-1 below/+1 above),step_deg,q_approach,q_step,response,moved")
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    L = ["# Bench: dead band (ADC feedback)", "", f"{'SIMULATED ESP32 (made-up numbers)' if a.sim else 'port ' + a.port}"
         f", base {a.base} servo deg, {a.reps} trials per cell, settle {a.settle} s; ADC noise sigma [deg]: "
         + " / ".join(f"{s:.3f}" for s in sigma), "",
         "| joint | approach | step [deg] | moved [%] | response [deg] | error after approach [deg] | error after step [deg] |",
         "|---|---|---|---|---|---|---|"]
    for jn, r in out["joints"].items():
        for side in ("below", "above"):
            for s in SIZES:
                c = r["steps"][f"{side}_{s}"]
                L.append(f"| {jn} | {side} | {s} | {100 * c['moved']:.0f} | {fmt_ms(c['response'])} | "
                         f"{fmt_ms(c['err_approach'])} | {fmt_ms(c['err_step'])} |")
        L.append(f"| {jn} | **band** | | smallest step moving >= 80 %: {r['smallest_moving_step']} | "
                 f"2 x mean abs approach error: {r['band_from_errors_deg']:.2f} deg | | |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(joints), figsize=(4 * len(joints), 3.2), squeeze=False)
        for k, (jn, r) in enumerate(out["joints"].items()):
            for side, mk in (("below", "o-"), ("above", "s--")):
                ax[0, k].plot(SIZES, [100 * r["steps"][f"{side}_{s}"]["moved"] for s in SIZES], mk, label=side)
            ax[0, k].set(title=jn, xlabel="step [deg]", ylabel="moved [%]", ylim=(-5, 105))
            ax[0, k].legend()
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=110)
    except ImportError:
        pass
    print("\n".join(L))


if __name__ == "__main__":
    main()

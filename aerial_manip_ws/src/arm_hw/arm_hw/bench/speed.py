#!/usr/bin/env python3
"""Bench: servo speed per joint, steps of 10 and 60 deg (firmware VMAX at its ceiling, so the servo is the limit).

Each step (both directions, `reps` times) from base -/+ size/2: from the ADC trace (100 Hz) -> dead time (command
sent until the angle left its band by 3 sigma or 0.3 deg), 10-90 % rise time, peak speed (0.05 s window slope) and
the mean speed over 10-90 %. Mean ± std per joint / size / direction; the trace of one step per cell in the PNG.
For the sim servo model (servo_model max_speed_joint) use the 60 deg mean speed; the 10 deg step shows the
acceleration limit the model does not have.

    python3 -m arm_hw.bench.speed --port /dev/ttyUSB0 --joints 1,2,3,4 --out ~/INDI_drone/indi_sim/results/bench_speed
    python3 -m arm_hw.bench.speed --sim --out /tmp/x
"""
import argparse
import json

import numpy as np

from arm_hw.bench.esp32link import HOME_DEG, add_common, connect, fmt_ms, mean_std, set_line


def analyse(t, d, t_cmd, q0, q1, sigma):
    """one step trace -> dead time, rise 10-90, peak speed, mean speed 10-90"""
    if len(t) < 5:
        return dict(dead=np.nan, rise=np.nan, peak=np.nan, mean=np.nan)
    s = np.sign(q1 - q0)
    x = (d - q0) * s
    span = abs(q1 - q0)
    thr = max(3 * sigma, 0.3)
    moved = np.nonzero(x > thr)[0]
    dead = t[moved[0]] - t_cmd if len(moved) else np.nan
    i10 = np.nonzero(x >= 0.1 * span)[0]
    i90 = np.nonzero(x >= 0.9 * span)[0]
    rise = t[i90[0]] - t[i10[0]] if len(i10) and len(i90) else np.nan
    w = max(2, int(round(0.05 / np.median(np.diff(t)))))
    v = (x[w:] - x[:-w]) / (t[w:] - t[:-w])
    return dict(dead=dead, rise=rise, peak=float(np.max(v)) if len(v) else np.nan,
                mean=0.8 * span / rise if rise and np.isfinite(rise) and rise > 0 else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--base", type=float, default=90.0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--hold", type=float, default=1.2, help="s per step")
    a = ap.parse_args()
    esp = connect(a)
    joints = [int(j) - 1 for j in a.joints.split(",")]
    esp.send(set_line(HOME_DEG))
    esp.wait(1.5)
    t0 = esp.now()
    esp.wait(1.5)
    sigma = esp.angles(t0)[1].std(0)
    out, rows, traces = {"sigma_adc_deg": sigma.tolist(), "joints": {}}, [], {}
    for j in joints:
        res = {}
        for size in (10.0, 60.0):
            for direction in (+1, -1):
                q0, q1 = a.base - direction * size / 2, a.base + direction * size / 2
                cells = []
                for r in range(a.reps):
                    c = list(HOME_DEG)
                    c[j] = q0
                    esp.send(set_line(c))
                    esp.wait(a.hold)
                    c[j] = q1
                    tc = esp.send(set_line(c))
                    esp.wait(a.hold)
                    t, d, _ = esp.angles(tc - 0.1, tc + a.hold)
                    m = analyse(t, d[:, j] if len(t) else d, tc, q0, q1, sigma[j])
                    cells.append(m)
                    rows.append([j + 1, size, direction, m["dead"], m["rise"], m["peak"], m["mean"]])
                    if r == 0:
                        traces[(j, size, direction)] = (t - tc, d[:, j] if len(t) else d)
                res[f"{size:g}_{'up' if direction > 0 else 'down'}"] = {
                    k: mean_std([c[k] for c in cells]) for k in ("dead", "rise", "peak", "mean")}
        out["joints"][f"J{j + 1}"] = res
    np.savetxt(a.out + ".csv", np.array(rows, float), delimiter=",", fmt="%.4f",
               header="joint,size_deg,direction,dead_s,rise_10_90_s,peak_dps,mean_10_90_dps")
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    L = ["# Bench: servo speed (ADC feedback)", "",
         f"{'SIMULATED ESP32 (made-up numbers)' if a.sim else 'port ' + a.port}, firmware VMAX 300 deg/s, {a.reps} steps"
         " per cell; dead time includes UART, firmware loop (20 ms) and the PWM period", "",
         "| joint | step | dead time [s] | rise 10-90 % [s] | peak [deg/s] | mean 10-90 % [deg/s] |", "|---|---|---|---|---|---|"]
    for jn, r in out["joints"].items():
        for k, c in r.items():
            L.append(f"| {jn} | {k.replace('_', ' deg ')} | {fmt_ms(c['dead'])} | {fmt_ms(c['rise'])} | "
                     f"{fmt_ms(c['peak'])} | {fmt_ms(c['mean'])} |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for (j, size, direction), (tt, dd) in traces.items():
            if direction > 0 and len(tt):
                ax[0 if size == 10 else 1].plot(tt, dd - dd[0], label=f"J{j + 1}")
        for k, size in enumerate((10, 60)):
            ax[k].set(title=f"{size} deg step (up)", xlabel="t from command [s]", ylabel="deg")
            ax[k].legend()
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=110)
    except ImportError:
        pass
    print("\n".join(L))


if __name__ == "__main__":
    main()

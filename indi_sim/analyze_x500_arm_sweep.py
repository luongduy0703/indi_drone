#!/usr/bin/env python3
"""x500_arm sweep flights (x500_arm_sitl.py sweep): metrics per arm phase and a plot.

    python3 analyze_x500_arm_sweep.py logs/a2_sweep_r*_indi_*.ulg [--plot]

Phases from the .arm.json events (sim time = ULog time): home before, moving out, extended (hold), moving in,
home after. Hold windows skip their first 1 s. Per phase: attitude error RMS / max, body rate RMS, motor vibration
(RMS of the sample to sample change, mean of the 4 motors, as in analyze_flight.py), mean motor command
(pitch trim with the arm extended) and the dominant frequency / amplitude of the body rates (oscillation check).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analyze_flight as af  # noqa: E402

PHASES = ("home before", "moving out", "extended", "moving in", "home after")
SHADES = ("#ffffff", "#fdebd3", "#fbd5a5", "#fdebd3", "#ffffff")


def phase_windows(events, t0):
    """phase name -> (start, end) in ULog seconds (relative to the log start)"""
    ev = {(e["event"], e.get("phase") or e.get("pose")): e["t_sim"] - t0 for e in events}
    moves = [e["t_sim"] - t0 for e in events if e["event"] == "move"]
    ats = [e["t_sim"] - t0 for e in events if e["event"] == "at"]
    end = ev[("phase", "end")]
    return {
        "home before": (ev[("phase", "home_before")] + 1.0, moves[0]),
        "moving out": (moves[0], ats[0]),
        "extended": (ats[0] + 1.0, moves[1]),
        "moving in": (moves[1], ats[1]),
        "home after": (ats[1] + 1.0, end),
    }


def dominant(t, x):
    """dominant frequency [Hz] and its amplitude of a signal (detrended)"""
    if len(t) < 32:
        return np.nan, np.nan
    dt = np.median(np.diff(t))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) * 4 / len(x)
    f = np.fft.rfftfreq(len(x), dt)
    k = 1 + np.argmax(spec[1:])
    return float(f[k]), float(spec[k])


def metrics(path):
    d = af.load(path)
    events = json.loads(Path(path).with_suffix(".arm.json").read_text())
    events = events["arm"] if isinstance(events, dict) else events
    win = phase_windows(events, d["t0_us"] * 1e-6)
    err = np.degrees(af.attitude_error(d))
    out = {}
    for name, w in win.items():
        ma, mr, mm = (af.window_mask(d[k], w) for k in ("t_att", "t_rate", "t_mot"))
        rate = np.degrees(d["rate"][:, mr])
        motors = d["motors"][:, mm]
        out[name] = {
            "att_rms": np.sqrt(np.mean(err[:, ma] ** 2, axis=1)),
            "att_max": np.abs(err[:, ma]).max(axis=1),
            "rate_rms": np.sqrt(np.mean(rate ** 2, axis=1)),
            "vib": float(np.mean([np.sqrt(np.mean(np.diff(m) ** 2)) for m in motors])),
            "motor_mean": motors.mean(axis=1),
            "osc": [dominant(d["t_rate"][mr], rate[i]) for i in range(3)],
        }
        if d["has_indi"]:
            mi = af.window_mask(d["t_indi"], w)
            out[name]["delta_limited"] = int(np.sum(d["delta_limited"][mi] > 0))
            out[name]["fault"] = int(np.any(d["fault"][mi] > 0))
    return d, win, out


def plot(d, win, path):
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    err = np.degrees(af.attitude_error(d))
    rate = np.degrees(d["rate"])
    colors = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
    for i, n in enumerate(af.AXES):
        ax[0].plot(d["t_att"], err[i], color=colors[i], lw=1, label=n)
        ax[1].plot(d["t_rate"], rate[i], color=colors[i], lw=1, label=n)
    for i in range(4):
        ax[2].plot(d["t_mot"], d["motors"][i], color=colors[i], lw=1, label=f"motor {i}")
    vib = np.abs(np.diff(d["motors"], axis=1)).mean(axis=0)
    ax[3].plot(d["t_mot"][1:], vib, color="#52514e", lw=0.6)
    t0, t1 = win["home before"][0] - 3, win["home after"][1]
    for a in ax:
        for (name, (s, e)), c in zip(win.items(), SHADES):
            a.axvspan(s, e, color=c, zorder=0)
        a.grid(color="#ecebe8", lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
    for name, (s, e) in win.items():
        ax[0].text((s + e) / 2, 1.02, name, transform=ax[0].get_xaxis_transform(), ha="center", fontsize=8)
    ax[0].set_ylabel("attitude error [deg]")
    ax[1].set_ylabel("body rate [deg/s]")
    ax[2].set_ylabel("actuator_motors")
    ax[3].set_ylabel("|Δu| mean of 4")
    ax[3].set_xlabel("time [s]")
    ax[0].legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    ax[2].legend(loc="upper left", fontsize=8, frameon=False, ncol=4)
    m = (d["t_mot"] > t0) & (d["t_mot"] < t1)
    ax[2].set_ylim(d["motors"][:, m].min() - 0.02, d["motors"][:, m].max() + 0.02)
    ax[3].set_ylim(0, 1.2 * vib[m[1:]].max())
    ma, mr = (d["t_att"] > t0) & (d["t_att"] < t1), (d["t_rate"] > t0) & (d["t_rate"] < t1)
    lim = 1.2 * np.abs(err[:, ma]).max()
    ax[0].set_ylim(-lim, lim)
    lim = 1.2 * np.abs(rate[:, mr]).max()
    ax[1].set_ylim(-lim, lim)
    ax[3].set_xlim(t0, t1)
    fig.suptitle(f"{d['name']}: arm home → extended → home in hover", x=0.06, ha="left", fontsize=11)
    fig.tight_layout()
    out = af.RESULTS_DIR / f"{d['name']}_sweep.png"
    fig.savefig(out, dpi=120)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--plot", action="store_true", help="plot the first log")
    args = ap.parse_args()
    runs = []
    for i, p in enumerate(args.logs):
        d, win, m = metrics(p)
        runs.append(m)
        if args.plot and i == 0:
            print(plot(d, win, p))
    n = len(runs)

    def ms(values, f="{:.3f}"):
        v = np.array(values, float)
        return f"{f.format(v.mean())} ± {f.format(v.std(ddof=1))}" if n > 1 else f.format(v.mean())

    print(f"n = {n}\n")
    print("| phase | att err RMS r / p / y [deg] | att err max r / p / y [deg] | rate RMS r / p / y [deg/s] | "
          "motor vibration | mean u motors 0-3 | dominant rate r / p / y [Hz @ deg/s] | delta_limited | fault |")
    print("|---|---|---|---|---|---|---|---|---|")
    for ph in PHASES:
        r = [m[ph] for m in runs]
        att_rms = " / ".join(ms([x["att_rms"][i] for x in r]) for i in range(3))
        att_max = " / ".join(ms([x["att_max"][i] for x in r], "{:.2f}") for i in range(3))
        rate = " / ".join(ms([x["rate_rms"][i] for x in r], "{:.2f}") for i in range(3))
        vib = ms([x["vib"] for x in r], "{:.5f}")
        mean_u = " ".join(f"{np.mean([x['motor_mean'][i] for x in r]):.3f}" for i in range(4))
        osc = " / ".join(f"{np.median([x['osc'][i][0] for x in r]):.1f} @ {np.max([x['osc'][i][1] for x in r]):.2f}"
                         for i in range(3))
        dl = ms([x.get("delta_limited", 0) for x in r], "{:.0f}")
        fault = max(x.get("fault", 0) for x in r)
        print(f"| {ph} | {att_rms} | {att_max} | {rate} | {vib} | {mean_u} | {osc} | {dl} | {fault} |")


if __name__ == "__main__":
    main()

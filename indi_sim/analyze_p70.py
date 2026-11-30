#!/usr/bin/env python3
"""Phase 7 P7-0: arm joint response from joint_step_test (aerial_manip_sim) logs.

    python3 analyze_p70.py logs/p70_steps_*.steps.json [--png results/p70_steps.png]

Per step (one point goal, 20 ms): dead time (5 % of the step), rise 10-90 %, time to 95 %, peak velocity, error at
the end of the hold. Per ramp / streamed segment: lag = shift of the reference that minimises the RMS error against
/joint_states (0-1.5 s), RMS error at that lag; sines: amplitude ratio joint / reference.
Group label = file name up to the date (e.g. p70_steps_gz, p70_steps_servo).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


def load(path):
    d = json.loads(Path(path).read_text())
    js, ref = np.array(d["js"], float), np.array(d["ref"], float)
    js = js[np.argsort(js[:, 0], kind="stable")]
    return d, js, ref


def step_metrics(js, ref, seg, i, hold):
    t0 = seg["t0"]
    m = (js[:, 0] >= t0 - 0.05) & (js[:, 0] <= t0 + hold)
    t, q = js[m, 0] - t0, js[m, 1 + i]
    r = ref[np.argmin(np.abs(ref[:, 0] - seg["t1"]))]
    q0, q1 = q[0], r[1 + i]
    amp = q1 - q0
    if abs(amp) < 1e-4:
        return None
    x = (q - q0) / amp

    def first(th):
        k = np.argmax(x >= th)
        return float(t[k]) if x[k] >= th else None
    t5, t10, t90, t95 = first(0.05), first(0.10), first(0.90), first(0.95)
    v = np.gradient(q, t)
    return {"amp_deg": float(np.degrees(abs(amp))), "dead_ms": t5 and t5 * 1e3,
            "rise_ms": (t90 - t10) * 1e3 if t10 is not None and t90 is not None else None,
            "t95_ms": t95 and t95 * 1e3, "vmax": float(np.abs(v).max()),
            "overshoot_pct": float(max(0.0, x.max() - 1.0) * 100),
            "final_err_deg": float(np.degrees(abs(q[-1] - q1)))}


def track_metrics(js, ref, seg, i, sine):
    m = (ref[:, 0] >= seg["t0"]) & (ref[:, 0] <= seg["t1"])
    tr, qr = ref[m, 0], ref[m, 1 + i]
    if len(tr) < 3:
        return None
    # goal: the reference holds its last point after the goal (hold), streamed: the segment covers the hold
    grid = np.arange(tr[0] + (0.5 if sine else 0.0), tr[-1] + (1.5 if seg["kind"] == "goal" else 0.0), 0.005)
    best = None
    for lag in np.arange(0.0, 1.5, 0.005):
        e = np.interp(grid - lag, tr, qr) - np.interp(grid, js[:, 0], js[:, 1 + i])
        rms = float(np.sqrt(np.mean(e ** 2)))
        if best is None or rms < best[1]:
            best = (float(lag), rms)
    out = {"lag_ms": best[0] * 1e3, "rms_at_lag_deg": float(np.degrees(best[1])),
           "rms_no_shift_deg": float(np.degrees(np.sqrt(np.mean(
               (np.interp(grid, tr, qr) - np.interp(grid, js[:, 0], js[:, 1 + i])) ** 2))))}
    if sine:
        mj = (js[:, 0] >= tr[0] + 1.0) & (js[:, 0] <= tr[-1])
        mr = tr >= tr[0] + 1.0
        out["amp_ratio"] = float(np.ptp(js[mj, 1 + i]) / np.ptp(qr[mr]))
    return out


def analyse(path, hold):
    d, js, ref = load(path)
    joints = d["joints"]
    rows = []
    for seg in d["segments"]:
        lab = seg["label"]
        if lab.startswith("step ") and not lab.startswith("step back"):
            j = lab.split()[1]
            r = step_metrics(js, ref, seg, joints.index(j), hold)
            if r:
                rows.append({"label": lab, "kind": "step", **r})
        elif lab.startswith(("ramp goal J2", "stream ramp J2", "stream sine")):
            r = track_metrics(js, ref, seg, joints.index("Revolute_Joint_2"), "sine" in lab)
            if r:
                rows.append({"label": lab, "kind": "track", **r})
    out = {"file": str(path), "error": d.get("error"), "rows": rows}
    if d.get("model"):  # servo_model: gz joint - modelled servo shaft (how well gz follows the model)
        mo = np.array(d["model"], float)
        ok = (js[:, 0] >= mo[0, 0]) & (js[:, 0] <= mo[-1, 0])
        dev = np.concatenate([np.interp(js[ok, 0], mo[:, 0], mo[:, 1 + i]) - js[ok, 1 + i] for i in range(3)])
        out["gz_vs_model_deg"] = {"rms": float(np.degrees(np.sqrt(np.mean(dev ** 2)))),
                                  "p99": float(np.degrees(np.percentile(np.abs(dev), 99))),
                                  "max": float(np.degrees(np.abs(dev).max()))}
    return out


def fmt(v, n=0):
    return "-" if v is None else f"{v:.{n}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--png")
    ap.add_argument("--json", default="results/p70_steps.json")
    args = ap.parse_args()
    res = [analyse(p, args.hold) for p in args.logs]
    for r in res:
        r["group"] = re.sub(r"_\d{8}_\d{6}.*", "", Path(r["file"]).name)
        print(f"\n### {Path(r['file']).name}" + (f" (error: {r['error']})" if r["error"] else ""))
        if "gz_vs_model_deg" in r:
            print("gz joint - servo model (J1-J3) [deg]: " +
                  ", ".join(f"{k} {v:.2f}" for k, v in r["gz_vs_model_deg"].items()))
        print("| step | dead time [ms] | rise 10-90 [ms] | t95 [ms] | peak speed [rad/s] | overshoot [%] |"
              " error after hold [deg] |\n|---|---|---|---|---|---|---|")
        for x in r["rows"]:
            if x["kind"] == "step":
                print(f"| {x['label'][5:]} | {fmt(x['dead_ms'])} | {fmt(x['rise_ms'])} | {fmt(x['t95_ms'])} | "
                      f"{x['vmax']:.2f} | {x['overshoot_pct']:.1f} | {x['final_err_deg']:.2f} |")
        print("\n| tracking (J2) | lag [ms] | RMS at lag [deg] | RMS without shift [deg] | amplitude ratio |"
              "\n|---|---|---|---|---|")
        for x in r["rows"]:
            if x["kind"] == "track":
                print(f"| {x['label']} | {x['lag_ms']:.0f} | {x['rms_at_lag_deg']:.2f} | {x['rms_no_shift_deg']:.2f} | "
                      f"{fmt(x.get('amp_ratio'), 2)} |")
    Path(args.json).write_text(json.dumps(res, indent=1))
    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(res), 3, figsize=(15, 3.6 * len(res)), squeeze=False)
        for row, path in zip(axes, args.logs):
            d, js, ref = load(path)
            joints = d["joints"]
            segs = {s["label"]: s for s in d["segments"]}
            for ax, lab, w in zip(row, ("step Revolute_Joint_2 10 deg", "step Revolute_Joint_2 60 deg",
                                        "stream sine J2 0.2 rad 1 Hz"), (0.6, 0.6, 3.0)):
                s = segs.get(lab)
                if s is None:
                    continue
                i = joints.index("Revolute_Joint_2")
                t0 = s["t0"] - (0.1 if "step" in lab else -2.0)
                mj = (js[:, 0] >= t0) & (js[:, 0] <= t0 + w)
                mr = (ref[:, 0] >= t0 - 0.05) & (ref[:, 0] <= t0 + w)
                if "step" in lab:
                    tr = np.append(ref[mr, 0], t0 + w) - s["t0"]
                    ax.step(tr, np.degrees(np.append(ref[mr, 1 + i], ref[mr, 1 + i][-1])), where="post",
                            color="0.5", label="reference")
                else:
                    ax.plot(ref[mr, 0] - s["t0"], np.degrees(ref[mr, 1 + i]), ".", ms=3, color="0.5",
                            label="reference (50 Hz stream)")
                ax.plot(js[mj, 0] - s["t0"], np.degrees(js[mj, 1 + i]), color="#1f5fa8", lw=2, label="joint")
                ax.set_title(f"{Path(path).name.split('_2026')[0]}: {lab}", fontsize=9)
                ax.set_xlabel("s")
                ax.set_ylabel("J2 [deg]")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(args.png, dpi=90)
    return 0


if __name__ == "__main__":
    sys.exit(main())

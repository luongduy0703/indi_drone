#!/usr/bin/env python3
"""Hardware table for the first INDI flights (Pixhawk 6C, 800 Hz): extended model of lmi_indi.py for the rate gains
KR/KP 12, 15, 20 (25 for reference) and yaw KY 12 / FCUT_Y 12, ACT_DLY 0/4/8 ms identified, plus the delay errors
of the adaptation gate (true 12 / ACT_DLY 8 ms: 4 ms too short; true 4 / ACT_DLY 8: 4 ms too long).

  r_LMI      largest g_max/g_min with a common P on [1/r, r]   (rule A: box ratio <= 0.85 r_LMI)
  frozen     largest constant lambda with rho < 1               (rule B base: 0.85 frozen, with dwell time)

Default box of rule A per gain: r_A = 0.85 min(r_LMI identified 8 ms, ...) checked against r_LMI of the 4 ms error,
split symmetric in log: g in [g0 / sqrt(r_A), g0 sqrt(r_A)].

    .venv-lmi/bin/python lmi_indi_hw.py   -> results/lmi_indi_hw.json
"""
import json
from pathlib import Path

import numpy as np

import lmi_indi as L

HERE = Path(__file__).resolve().parent
TAU = 0.051


def configs():
    out = []
    for axis, gains, fcut in (("roll/pitch", (12.0, 15.0, 20.0, 25.0), 25.0), ("yaw", (12.0,), 12.0)):
        for k in gains:
            cases = [(d, d) for d in (0.0, 0.004, 0.008)] + [(0.012, 0.008), (0.004, 0.008)]
            for d_true, d_model in cases:
                out.append(dict(axis=axis, k=k, f_cut=fcut, d_true=d_true, d_model=d_model))
    return out


def model(c):
    return L.Extended(800.0, c["k"], 40.0, c["f_cut"], TAU, TAU, c["d_true"], c["d_model"])


def main():
    rows = []
    for c in configs():
        m = model(c)
        a0, a1 = L.affine(m.matrix)
        scale = np.array([c["k"] if n not in ("w", "g1", "g2", "wg_prev") else 1.0 for n in m.names])
        fz = L.frozen_lambda_max(a0, a1)
        rr = L.lmi_ratio_max(a0, a1, max(fz, 1.05), scale)
        rows.append(dict(**c, states=m.n, r_lmi=rr, frozen=fz))
        print(json.dumps(rows[-1]), flush=True)
    (HERE / "results" / "lmi_indi_hw.json").write_text(json.dumps(rows, indent=1))

    print("\n| axis | K | ACT_DLY 0 / 4 / 8 ms: r_LMI | true 12 / ACT_DLY 8 | true 4 / ACT_DLY 8 | frozen 0 / 4 / 8 | "
          "frozen true 12 / 8 | rule A r_A = 0.85 r_LMI(8 ms) | box g/g0 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for axis, k in sorted({(r["axis"], r["k"]) for r in rows}):
        g = {(r["d_true"], r["d_model"]): r for r in rows if r["axis"] == axis and r["k"] == k}
        ident = [g[(d, d)] for d in (0.0, 0.004, 0.008)]
        r_a = 0.85 * g[(0.008, 0.008)]["r_lmi"]
        ok = "ok" if r_a <= g[(0.012, 0.008)]["r_lmi"] else "**> 4 ms error r_LMI**"
        print(f"| {axis} | {k:g} | {' / '.join('%.3f' % r['r_lmi'] for r in ident)} | {g[(0.012, 0.008)]['r_lmi']:.3f} | "
              f"{g[(0.004, 0.008)]['r_lmi']:.3f} | {' / '.join('%.2f' % r['frozen'] for r in ident)} | "
              f"{g[(0.012, 0.008)]['frozen']:.2f} | {r_a:.3f} ({ok}) | "
              f"[{1 / np.sqrt(r_a):.3f}, {np.sqrt(r_a):.3f}] |")


if __name__ == "__main__":
    main()

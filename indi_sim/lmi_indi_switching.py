#!/usr/bin/env python3
"""Complement of lmi_indi.py: is the infeasible common-P LMI of the extended INDI model (lambda_min 0.3) a real
instability or conservatism? Every frozen lambda in (0, lambda_max frozen) is stable; here lambda switches
periodically between two values (n1 steps at l1, n2 steps at l2, n1, n2 <= 80). A period with spectral radius
per step > 1 is a real instability under fast variation of lambda inside the box; all periods < 1 only says that
this family of variations is stable (lower bound of the joint spectral radius, not a proof).

    .venv-lmi/bin/python lmi_indi_switching.py   -> results/lmi_indi_switching.json
"""
import json
from pathlib import Path

import numpy as np

import lmi_indi as L

HERE = Path(__file__).resolve().parent
PAIRS = ((0.3, 1.0), (0.5, 1.0), (0.5, 1.5), (0.7, 1.3), (0.8, 1.25))


def switching(a0, a1, l1, l2, nmax=80):
    a_1, a_2 = a0 + l1 * a1, a0 + l2 * a1
    p1, p2 = [np.eye(a0.shape[0])], [np.eye(a0.shape[0])]
    for _ in range(nmax):
        p1.append(a_1 @ p1[-1])
        p2.append(a_2 @ p2[-1])
    worst = (0.0, None)
    for n1 in range(1, nmax + 1):
        for n2 in range(1, nmax + 1):
            r = L.rho(p2[n2] @ p1[n1]) ** (1.0 / (n1 + n2))
            if r > worst[0]:
                worst = (r, (n1, n2))
    return worst


def main():
    rows = []
    print("| configuration | " + " | ".join(f"{a:g} <-> {b:g}" for a, b in PAIRS) + " |")
    print("|---|" + "---|" * len(PAIRS))
    for c in L.configs():
        m = L.Extended(c["fs"], c["k"], c["f_gyro"], c["f_cut"], c["tau_true"], c["tau_model"], c["d_true"],
                       c["d_model"])
        a0, a1 = L.affine(m.matrix)
        r = {"config": c["name"]}
        for l1, l2 in PAIRS:
            r[f"{l1}-{l2}"] = switching(a0, a1, l1, l2)
        rows.append(r)
        print(f"| {c['name']} | " + " | ".join(f"{r[f'{a}-{b}'][0]:.4f}" + (" **>1**" if r[f'{a}-{b}'][0] > 1 else "")
                                           for a, b in PAIRS) + " |")
    (HERE / "results" / "lmi_indi_switching.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()

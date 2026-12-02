#!/usr/bin/env python3
"""Rule B with a proof: dwell time of the INDI loop as a switched system x+ = A(lambda_sigma) x (extended model of
lmi_indi.py, Pixhawk 800 Hz). The estimate G_hat used by the controller is held for tau_d and then jumps by at
most beta (|ln(g_hat+/g_hat)| <= ln(1 + beta)); lambda = g / g_hat changes by the same factor.

Dwell time theorem (Morse 1996, Hespanha & Morse 1999; discrete time): if for every lambda in the box
  A(l)^T P_l A(l) - rho^2 P_l < 0        and        P_j <= mu P_i for every allowed jump l_i -> l_j,
then V = x^T P_sigma x decays by rho^2 per step and grows at most by mu at a jump, so the switched system is
exponentially stable if the dwell time N (steps) satisfies mu rho^(2N) < 1:
  N > ln(mu) / (2 ln(1/rho))     (theorem)
  N >= ln(mu) / ln(1/rho)        (the user's rule, a factor 2 margin)  -> parameter default

P_l = dlyap of A(l) / rho with Q = I in scaled states (continuous in l, so mu -> 1 as beta -> 0); lambda on a log
grid (ratio 1.0025 between neighbours), rho scanned between max_l rho(A(l)) and 1, the smallest N kept.
The grid makes the proof grid based: P between grid points is not checked (neighbour ratios < 0.25 %).

Box B: lambda in [1/r_B, r_B], r_B = 0.85 min(frozen lambda_max identified, frozen with the delay 4 ms too short).

Validation: lambda switches periodically between the box ends (N steps each). The spectral radius of the period
is exact for this sequence: per step > 1 is a real instability. Shown for the identified delay and with the delay
4 ms and 8 ms too short (dwell time designed on the identified model).

    .venv-lmi/bin/python dwell_time.py   -> results/dwell_time.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve_discrete_lyapunov

import lmi_indi as L

HERE = Path(__file__).resolve().parent
FS, TAU = 800.0, 0.051
BETAS = (0.02, 0.05, 0.10)


def model(k, f_cut, d_true, d_model):
    m = L.Extended(FS, k, 40.0, f_cut, TAU, TAU, d_true, d_model)
    a0, a1 = L.affine(m.matrix)
    scale = np.array([k if n not in ("w", "g1", "g2", "wg_prev") else 1.0 for n in m.names])
    s, si = np.diag(scale), np.diag(1.0 / scale)
    return si @ a0 @ s, si @ a1 @ s


def mu_pairs(ps, lams, beta):
    """max over grid pairs with |ln l_i - ln l_j| <= ln(1 + beta) of the largest eigenvalue of P_i^-1 P_j"""
    lim = np.log(1 + beta) + 1e-12
    ln = np.log(lams)
    mu = 1.0
    for i in range(len(lams)):
        for j in range(len(lams)):
            if i != j and abs(ln[i] - ln[j]) <= lim:
                mu = max(mu, float(eigh(ps[j], ps[i], eigvals_only=True)[-1]))
    return mu


def dwell(a0, a1, r_b, betas, grid_ratio=1.0025):
    n = int(np.ceil(2 * np.log(r_b) / np.log(grid_ratio))) + 1
    lams = np.exp(np.linspace(-np.log(r_b), np.log(r_b), n))
    rho_box = max(L.rho(a0 + l * a1) for l in lams)
    best = {}
    for f in (0.05, 0.1, 0.2, 0.4, 0.6):
        rho = rho_box + f * (1 - rho_box)
        ps = []
        for l in lams:
            p = solve_discrete_lyapunov((a0 + l * a1).T / rho, np.eye(len(a0)))
            ps.append(0.5 * (p + p.T))
        # full jump between the box ends
        mu_full = max(float(eigh(ps[-1], ps[0], eigvals_only=True)[-1]),
                      float(eigh(ps[0], ps[-1], eigvals_only=True)[-1]))
        for key, mu in [(f"beta {b:g}", mu_pairs(ps, lams, b)) for b in betas] + [("full", mu_full)]:
            n_thm = np.log(mu) / (2 * np.log(1 / rho))
            if key not in best or n_thm < best[key]["n_theorem"]:
                best[key] = dict(rho=rho, mu=mu, n_theorem=n_thm, n_rule=2 * n_thm)
    return rho_box, best


def periodic(a0, a1, l_lo, l_hi, n_max=4000):
    """spectral radius per step of (A_hi^N A_lo^N) for N = 1 .. n_max (powers by repeated multiplication)"""
    a_lo, a_hi = a0 + l_lo * a1, a0 + l_hi * a1
    p_lo, p_hi = np.eye(len(a0)), np.eye(len(a0))
    out = []
    for n in range(1, n_max + 1):
        p_lo, p_hi = a_lo @ p_lo, a_hi @ p_hi
        r = L.rho(p_hi @ p_lo)
        out.append(r ** (1.0 / (2 * n)) if r > 0 else 0.0)
        # renormalise to avoid underflow
        p_lo /= max(np.abs(p_lo).max(), 1e-300) if np.abs(p_lo).max() < 1e-100 else 1.0
        p_hi /= max(np.abs(p_hi).max(), 1e-300) if np.abs(p_hi).max() < 1e-100 else 1.0
    return np.array(out)


def main():
    rows = []
    for axis, k, f_cut in (("roll/pitch", 12.0, 25.0), ("roll/pitch", 15.0, 25.0), ("roll/pitch", 20.0, 25.0),
                           ("roll/pitch", 25.0, 25.0), ("yaw", 12.0, 12.0)):
        for d in (0.0, 0.004, 0.008):
            a0, a1 = model(k, f_cut, d, d)
            fz = L.frozen_lambda_max(a0, a1)
            fz4 = L.frozen_lambda_max(*model(k, f_cut, d + 0.004, d))
            fz8 = L.frozen_lambda_max(*model(k, f_cut, d + 0.008, d))
            r_b = 0.85 * min(fz, fz4)
            rho_box, best = dwell(a0, a1, r_b, BETAS)
            row = dict(axis=axis, k=k, act_dly=d, frozen=fz, frozen_err4=fz4, frozen_err8=fz8, r_b=r_b,
                       rho_box=rho_box, dwell=best)
            # validation: periodic switching between the box ends
            n_full = best["full"]["n_theorem"]
            for tag, dt in (("identified", 0.0), ("err4", 0.004), ("err8", 0.008)):
                b0, b1 = model(k, f_cut, d + dt, d)
                per = periodic(b0, b1, 1 / r_b, r_b, n_max=int(max(3 * n_full, 400)))
                unstable = np.where(per >= 1.0)[0] + 1
                row[f"periodic_{tag}"] = dict(
                    n_unstable_max=int(unstable.max()) if len(unstable) else 0,
                    n_unstable_count=int(len(unstable)),
                    rho_at_n_rule=float(per[min(int(np.ceil(2 * n_full)), len(per)) - 1]),
                    rho_short=float(per[:10].max()), rho_long=float(per[-1]))
            rows.append(row)
            print(json.dumps(row, default=float), flush=True)
    (HERE / "results" / "dwell_time.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Adaptive INDI step 1 (theory alignment, docs/co_so_ly_thuyet_adaptive.md section 10.3): stability margin of the
INDI rate loop for a time-varying effectiveness ratio lambda_k = g / g_hat_k in [lambda_min, lambda_max].

Two models of one axis:
  basic     the 2-state error model A(lambda) of section 10.3 (ideal filters / actuator, assumption A5)
  extended  the loop as implemented in PX4 IndiRateControl: plant = first order actuator (tau_true) + integrator,
            exact ZOH, input delayed by the true actuator delay; gyro low-pass (IMU_GYRO_CUTOFF, 2nd order
            Butterworth); rate_dot = backward difference + Butterworth MC_INDI_FCUT; motor model (tau_model,
            MC_INDI_ACT_DLY, linear interpolation of the delay line), half-sample average, the gyro mirror and
            the same FCUT low-pass; u = tau_f + lambda (nu - rate_dot_f), nu = -K omega_gyro. States scaled by g,
            so A(lambda) is affine in lambda (checked numerically).

For each model:
  lambda_max (LMI)     largest lambda_max with a common P > 0, A(l)^T P A(l) - P < 0 at both vertices (cvxpy),
                       lambda_min fixed (0.3 as in section 10.3) -> stability for ANY variation of lambda_k
  ratio_max (LMI)      largest r with a common P on [1/r, r] (projection box g_max / g_min = r)
  lambda_max (frozen)  largest constant lambda with spectral radius < 1 (slowly varying lambda, the SITL
                       calibration flights)
  formula              1 + 1 / (1 + Ts K) (section 10.3)

    .venv-lmi/bin/python lmi_indi.py [--out results/lmi_indi.json]

Approximations: the gyro low-pass runs at the raw gyro rate on the hardware (here: discretized at the loop rate);
a fractional true delay is the same linear interpolation of the command line as the controller's (exact only for
integer delays); G2 (yaw rotor inertia) and the notch filters are not modelled; one axis, no cross coupling (A1).
"""
import argparse
import json
from pathlib import Path

import cvxpy as cp
import numpy as np
from scipy.signal import butter

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------------------- basic model
def a_basic(lam, ts, k):
    return np.array([[1 - ts * k, -ts], [(1 - lam) * ts * k ** 2, (1 - lam) * (1 + ts * k)]])


# ------------------------------------------------------------------------------------------------- extended model
class Biquad:
    """2nd order Butterworth low-pass, direct form II transposed (2 states); cutoff >= Nyquist: pass-through"""

    def __init__(self, fc, fs):
        if fc <= 0 or fc >= 0.5 * fs * 0.999:
            self.b, self.a = np.array([1.0, 0, 0]), np.array([1.0, 0, 0])
        else:
            self.b, self.a = butter(2, fc / (0.5 * fs))

    def step(self, x, s):
        """returns y, new states (s = [s1, s2])"""
        b, a = self.b, self.a
        y = b[0] * x + s[0]
        s1 = b[1] * x - a[1] * y + s[1]
        s2 = b[2] * x - a[2] * y
        return y, [s1, s2]


class Extended:
    """one axis of PX4 INDI with the plant, as a linear map x_k -> x_k+1 for a given lambda"""

    def __init__(self, fs, k, f_gyro, f_cut, tau_true, tau_model, delay_true_s, delay_model_s):
        self.ts, self.k = 1.0 / fs, k
        self.hg, self.hf = Biquad(f_gyro, fs), Biquad(f_cut, fs)
        self.e_true = np.exp(-self.ts / tau_true)
        self.tau_true = tau_true
        self.alpha_m = 1.0 - np.exp(-self.ts / tau_model)
        self.d_true = delay_true_s * fs          # samples (fractional)
        self.d_model = delay_model_s * fs
        self.n_line = int(np.ceil(max(self.d_true, self.d_model + 1.0))) + 2
        # state layout
        names = ["a", "w", "g1", "g2", "wg_prev", "f1", "f2", "m", "tg1", "tg2", "tf1", "tf2"]
        names += [f"u{j + 1}" for j in range(self.n_line)]   # u_k-1 ... u_k-n
        self.names = names
        self.idx = {n: i for i, n in enumerate(names)}
        self.n = len(names)

    @staticmethod
    def interp(line, d):
        """value delayed by d samples from line[0] (= delay 0); linear interpolation"""
        i = int(np.floor(d))
        f = d - i
        return (1 - f) * line[i] + f * line[i + 1]

    def step(self, x, lam):
        g = lambda n: x[self.idx[n]]  # noqa: E731
        ts, k = self.ts, self.k
        # measurement and the rate_dot chain
        wg, sg = self.hg.step(g("w"), [g("g1"), g("g2")])
        rd_raw = (wg - g("wg_prev")) / ts
        rdf, sf = self.hf.step(rd_raw, [g("f1"), g("f2")])
        # motor model: the command published in the last step, delayed by MC_INDI_ACT_DLY
        line_prev = [g(f"u{j + 1}") for j in range(self.n_line)]   # u_k-1 ...
        m_new = g("m") + self.alpha_m * (self.interp(line_prev, self.d_model) - g("m"))
        t = 0.5 * (m_new + g("m"))
        t, stg = self.hg.step(t, [g("tg1"), g("tg2")])
        tf, stf = self.hf.step(t, [g("tf1"), g("tf2")])
        # INDI law (scaled by g: u = g u_physical)
        nu = -k * wg
        u = tf + lam * (nu - rdf)
        # plant over [k, k+1], ZOH input delayed by the true delay
        line_now = [u] + line_prev
        up = self.interp(line_now, self.d_true)
        e, tau = self.e_true, self.tau_true
        a_next = e * g("a") + (1 - e) * up
        w_next = g("w") + tau * (1 - e) * g("a") + (ts - tau * (1 - e)) * up
        out = np.zeros(self.n)
        vals = {"a": a_next, "w": w_next, "g1": sg[0], "g2": sg[1], "wg_prev": wg, "f1": sf[0], "f2": sf[1],
                "m": m_new, "tg1": stg[0], "tg2": stg[1], "tf1": stf[0], "tf2": stf[1]}
        for n, v in vals.items():
            out[self.idx[n]] = v
        for j in range(self.n_line):
            out[self.idx[f"u{j + 1}"]] = line_now[j]
        return out

    def matrix(self, lam):
        return np.column_stack([self.step(e, lam) for e in np.eye(self.n)])


def affine(model_fn):
    """A(lambda) = A0 + lambda A1, checked at lambda = 2.7"""
    a0, a1 = model_fn(0.0), model_fn(1.0) - model_fn(0.0)
    err = np.abs(model_fn(2.7) - (a0 + 2.7 * a1)).max()
    assert err < 1e-9, f"not affine in lambda ({err})"
    return a0, a1


# ------------------------------------------------------------------------------------------------ stability tests
def rho(a):
    return float(np.max(np.abs(np.linalg.eigvals(a))))


def frozen_lambda_max(a0, a1, lo=1e-3, hi=20.0):
    """largest constant lambda with rho < 1 (scanning up from 1, then bisection)"""
    if rho(a0 + 1.0 * a1) >= 1:
        return 0.0
    grid = np.linspace(1.0, hi, 800)
    bad = next((l for l in grid if rho(a0 + l * a1) >= 1), None)
    if bad is None:
        return hi
    a, b = bad - (grid[1] - grid[0]), bad
    for _ in range(40):
        m = 0.5 * (a + b)
        a, b = (m, b) if rho(a0 + m * a1) < 1 else (a, m)
    return a


def lmi_feasible(mats, scale=None):
    """common P > 0 with A^T P A - P < 0 for all A in mats; returns P or None. States are scaled by `scale`
    (diagonal) for conditioning."""
    n = mats[0].shape[0]
    s = np.eye(n) if scale is None else np.diag(scale)
    si = np.linalg.inv(s)
    ms = [si @ a @ s for a in mats]
    p = cp.Variable((n, n), symmetric=True)
    eps = 1e-6
    cons = [p >> np.eye(n)]
    cons += [cp.bmat([[p - eps * np.eye(n), (p @ m).T], [p @ m, p]]) >> 0 for m in ms]
    prob = cp.Problem(cp.Minimize(cp.trace(p) * 0), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or p.value is None:
        return None
    pv = si.T @ p.value @ si
    return pv


def verify(p, a0, a1, lo, hi, n=201):
    """largest eigenvalue of A^T P A - P over the interval (must be < 0)"""
    worst = -np.inf
    for lam in np.linspace(lo, hi, n):
        a = a0 + lam * a1
        worst = max(worst, float(np.max(np.linalg.eigvalsh(a.T @ p @ a - p))))
    return worst


def lmi_lambda_max(a0, a1, lam_min, hi, scale=None, tol=2e-3):
    """bisection on lambda_max with lambda_min fixed; the found P is verified on a 201 point grid"""
    def ok(lmax):
        p = lmi_feasible([a0 + lam_min * a1, a0 + lmax * a1], scale)
        return p is not None and verify(p, a0, a1, lam_min, lmax) < 0
    lo = 1.0
    if not ok(lo):
        return None
    b = hi
    while not ok(b) and b - lo > tol:
        m = 0.5 * (lo + b)
        if ok(m):
            lo = m
        else:
            b = m
    return lo if b - lo <= tol else b


def lmi_ratio_max(a0, a1, hi, scale=None, tol=2e-3):
    """largest r with a common P on [1/r, r]"""
    def ok(r):
        p = lmi_feasible([a0 + a1 / r, a0 + r * a1], scale)
        return p is not None and verify(p, a0, a1, 1 / r, r) < 0
    lo, b = 1.0, hi
    if ok(b):
        return b
    while b - lo > tol:
        m = 0.5 * (lo + b)
        lo, b = (m, b) if ok(m) else (lo, m)
    return lo


# ------------------------------------------------------------------------------------------------------- configs
def configs():
    tau = 0.051  # MC_INDI_TAU_M of the F450 SITL model (spin-up); hardware: not identified yet (assumed equal)
    out = []
    for name, fs in (("SITL 250 Hz", 250.0), ("SITL 240 Hz", 240.0)):
        for k in (25.0, 20.0):
            out.append(dict(name=f"{name}, K {k:g}", fs=fs, k=k, f_gyro=40, f_cut=25, tau_true=tau, tau_model=tau,
                            d_true=0.0, d_model=0.0))
    out.append(dict(name="SITL 250 Hz, yaw K 12, FCUT_Y 12", fs=250.0, k=12.0, f_gyro=40, f_cut=12, tau_true=tau,
                    tau_model=tau, d_true=0.0, d_model=0.0))
    out.append(dict(name="SITL 250 Hz, K 25, spin-down tau 0.074 (model 0.051)", fs=250.0, k=25.0, f_gyro=40,
                    f_cut=25, tau_true=0.074, tau_model=tau, d_true=0.0, d_model=0.0))
    for k in (25.0, 20.0, 12.0):
        for d in (0.0, 0.004, 0.008):
            out.append(dict(name=f"HW 800 Hz, K {k:g}, ACT_DLY {1e3 * d:g} ms (identified)", fs=800.0, k=k, f_gyro=40,
                            f_cut=25, tau_true=tau, tau_model=tau, d_true=d, d_model=d))
    for d_true, d_model in ((0.008, 0.0), (0.016, 0.008), (0.0, 0.008)):
        out.append(dict(name=f"HW 800 Hz, K 25, true delay {1e3 * d_true:g} ms, ACT_DLY {1e3 * d_model:g} ms",
                        fs=800.0, k=25.0, f_gyro=40, f_cut=25, tau_true=tau, tau_model=tau, d_true=d_true,
                        d_model=d_model))
    out.append(dict(name="HW 800 Hz, K 25, ACT_DLY 8 ms, yaw K 12 FCUT_Y 12", fs=800.0, k=12.0, f_gyro=40, f_cut=12,
                    tau_true=tau, tau_model=tau, d_true=0.008, d_model=0.008))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "results" / "lmi_indi.json"))
    ap.add_argument("--lam-min", type=float, default=0.3)
    args = ap.parse_args()
    rows = []

    # basic model: reproduce the table of section 10.3 (Ts 0.002, K 20), then the real Ts / K
    print("| model | Ts K | formula 1 + 1/(1 + Ts K) | lambda_max LMI (lambda_min 0.3) | ratio_max LMI [1/r, r] | "
          "lambda_max frozen |")
    print("|---|---|---|---|---|---|")
    for fs, k in ((500.0, 20.0), (250.0, 25.0), (250.0, 20.0), (240.0, 25.0), (240.0, 20.0), (800.0, 25.0),
                  (800.0, 20.0), (800.0, 12.0)):
        ts = 1 / fs
        a0, a1 = affine(lambda lam: a_basic(lam, ts, k))
        r = dict(model="basic", fs=fs, k=k, ts_k=ts * k, formula=1 + 1 / (1 + ts * k),
                 lmi_lambda_max=lmi_lambda_max(a0, a1, args.lam_min, 3.0),
                 lmi_ratio_max=lmi_ratio_max(a0, a1, 3.0), frozen_lambda_max=frozen_lambda_max(a0, a1))
        rows.append(r)
        print(f"| basic {fs:g} Hz K {k:g} | {ts * k:.4f} | {r['formula']:.4f} | {r['lmi_lambda_max']:.3f} | "
              f"{r['lmi_ratio_max']:.3f} | {r['frozen_lambda_max']:.3f} |")

    print("\n| extended configuration | states | lambda_max LMI (lambda_min 0.3) | ratio_max LMI [1/r, r] | "
          "lambda_max frozen | basic formula |")
    print("|---|---|---|---|---|---|")
    for c in configs():
        m = Extended(c["fs"], c["k"], c["f_gyro"], c["f_cut"], c["tau_true"], c["tau_model"], c["d_true"],
                     c["d_model"])
        a0, a1 = affine(m.matrix)
        # scaling: rates ~1, accelerations ~K, commands ~K (all in accel units after the g scaling)
        scale = np.array([c["k"] if n not in ("w", "g1", "g2", "wg_prev") else 1.0 for n in m.names])
        fz = frozen_lambda_max(a0, a1)
        lm = lmi_lambda_max(a0, a1, args.lam_min, max(fz, 1.05), scale)
        rr = lmi_ratio_max(a0, a1, max(fz, 1.05), scale)
        r = dict(model="extended", **c, states=m.n, lmi_lambda_max=lm, lmi_ratio_max=rr, frozen_lambda_max=fz,
                 formula=1 + 1 / (1 + c["k"] / c["fs"]))
        rows.append(r)
        f = lambda v: "infeasible" if v is None else f"{v:.3f}"  # noqa: E731
        print(f"| {c['name']} | {m.n} | {f(lm)} | {f(rr)} | {fz:.3f} | {r['formula']:.3f} |")
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"\n{args.out}")


if __name__ == "__main__":
    main()

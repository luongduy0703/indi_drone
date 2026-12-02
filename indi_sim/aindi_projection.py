#!/usr/bin/env python3
"""Adaptive INDI, step 2: projection bounds of the effectiveness estimator from the f450_arm inertia range.

Per axis j the estimator scales the nominal effectiveness by s_j (estimated inertia J_hat_j = J_nom_j / s_j) and every
rotor's thrust by eta_i (sum eta = 4). INDI with an estimate G_hat is stable for G G_hat^-1 in (0, 2) (scalar case;
matrix case: every eigenvalue lambda of L = G G_hat^-1 inside the disc |1 - lambda| < 1), i.e. underestimating G
(J_hat too high) is the dangerous direction. The user's design rule (2026-12-02) leaves margin for delays and motor
model errors: J_hat_max_j <= 1.5 x J_true_min_j, i.e. s_min_j >= J_nom_j / (1.5 J_true_min_j); the upper bound of s
(J_hat low) only makes the response slower.

    python3 aindi_projection.py                       # f450_arm, J_nom from airframe 4022, pose grid 5^4
    python3 aindi_projection.py --steps 7 --object-mass 0.03 --eta 0.8 1.2

Writes results/aindi_projection.json and prints a markdown summary. The true plant per pose: full inertia tensor and
CoM of f450_arm (make_f450_arm.py bodies: F450, bracket, flow sensor, arm, object at the finger pads), hover thrusts that
balance the CoM offset, rotor arms about the true CoM. The estimate: diagonal J_hat, rotor arms about the frame centre
(CA_ROTOR*), the same rotor speeds (INDI evaluates its effectiveness at the motor model speeds).
"""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM / "gz" / "f450_arm"))
import make_f450_arm as mfa  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

G0 = 9.80665
JOINTS = ("Revolute_Joint_1", "Revolute_Joint_2", "Revolute_Joint_3", "Revolute_Joint_4")
# finger pad points (aerial_manip_sim assarm_task/kinematics.py _FINGER_PAD), link frames
PADS = {"Gripper_Left_1": np.array([0.0035, 0.0032, -0.04455]), "Gripper_Right_1": np.array([-0.0035, 0.0032, -0.04455])}
FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])


def airframe_params(path):
    p = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 4 and f[0] == "param" and f[1] == "set-default":
            p[f[2]] = float(f[3])
    return p


class Plant:
    """f450_arm mass properties as a function of the arm pose (same construction as make_f450_arm.main)"""

    def __init__(self, cfg_path):
        cfg = yaml.safe_load(open(cfg_path))
        desc = Path(os.path.expanduser(cfg["arm"]["description_dir"]))
        root = ET.fromstring(mfa.expand_xacro(cfg, desc))
        base = cfg["arm"]["base_link_name"]
        mfa.rename_link(root, "base_link", base)
        self.fk = mfa.ArmFK(root, desc / "meshes", base)
        mc = cfg["mount"]
        self.R_m = mfa.rot_axis([0, 0, 1], float(mc["yaw"]))
        plate_top = (mfa.stl_points(desc / "meshes" / "base_link.stl") * 0.001)[:, 2].max()
        j1 = self.fk.joint_point("Revolute_Joint_1")
        body_bottom = mfa.body_bottom_z()
        t_br = float(mc["bracket_thickness"])
        xy = np.array(mc["j1_offset_xy"], float) - (self.R_m @ np.array([j1[0], j1[1], 0.0]))[:2]
        self.mount_t = np.array([xy[0], xy[1], body_bottom - t_br - plate_top])
        m_br = float(mc["bracket_mass"])
        size_br = list(mc["bracket_size_xy"]) + [max(t_br, 0.002)]
        off = self.R_m @ np.array([j1[0], j1[1], 0])
        br_c = np.array([self.mount_t[0] + off[0], self.mount_t[1] + off[1], body_bottom - size_br[2] / 2])
        self.fixed = mfa.frame_bodies() + [(m_br, br_c, mfa.box_inertia(m_br, size_br))]
        fr = cfg.get("flow_rangefinder")
        if fr:
            self.fixed.append((float(fr["mass"]), np.array(fr["xyz"], float), np.zeros((3, 3))))
        self.limits = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
                       for j in root.findall("joint") if j.get("name") in JOINTS}

    def mass_properties(self, q, object_mass=0.0):
        """total mass, CoM and inertia about the CoM in the base_link frame (FLU)"""
        bodies = list(self.fixed)
        bodies += [(m, self.mount_t + self.R_m @ c, self.R_m @ I @ self.R_m.T) for m, c, I in self.fk.bodies(q)]
        if object_mass > 0:
            frames = self.fk.frames(q)
            pad = np.mean([frames[l][1] + frames[l][0] @ p for l, p in PADS.items()], axis=0)
            bodies.append((object_mass, self.mount_t + self.R_m @ pad, np.zeros((3, 3))))
        return mfa.composite(bodies)


def rotor_geometry(af):
    n = int(af.get("CA_ROTOR_COUNT", 4))
    pos = np.array([[af[f"CA_ROTOR{i}_PX"], af[f"CA_ROTOR{i}_PY"], 0.0] for i in range(n)])
    direction = np.array([np.sign(af[f"CA_ROTOR{i}_KM"]) for i in range(n)])
    return pos, direction


def mix_torque(pos, direction, km_alloc=0.05):
    """torque columns of the allocator pseudo-inverse (normalization cancels in G G_hat^-1)"""
    a = np.array([0.0, 0.0, -1.0])
    B = np.zeros((6, len(pos)))
    for i, p in enumerate(pos):
        B[:3, i] = np.cross(p, a) - km_alloc * direction[i] * a
        B[3:, i] = a
    return np.linalg.pinv(B)[:, :3]


def torque_jacobian(pos, direction, km, dT_du, cog=np.zeros(3)):
    """d(tau)/du [N m per unit actuator], rotor i column, arms about cog (FRD)"""
    a = np.array([0.0, 0.0, -1.0])
    D = np.zeros((3, len(pos)))
    for i, p in enumerate(pos):
        D[:, i] = (np.cross(p - cog, a) - km * direction[i] * a) * dT_du[i]
    return D


def hover_thrusts(pos, direction, km, mass, cog):
    """rotor thrusts with zero torque about the CoM and total weight"""
    A = np.vstack([[(p - cog)[1] for p in pos], [-(p - cog)[0] for p in pos], km * direction, np.ones(len(pos))])
    T = np.linalg.solve(A, [0.0, 0.0, 0.0, mass * G0])
    return T


def eta_vertices(lo, hi, n=4, total=4.0):
    """vertices of {lo <= eta_i <= hi} with sum eta = total"""
    out = set()
    for k in range(n):
        for idx_hi in itertools.combinations(range(n), k):
            for free in set(range(n)) - set(idx_hi):
                e = np.full(n, lo)
                e[list(idx_hi)] = hi
                rest = total - e.sum() + e[free]
                if lo - 1e-9 <= rest <= hi + 1e-9:
                    e[free] = rest
                    out.add(tuple(np.round(e, 9)))
    return [np.array(v) for v in sorted(out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(SIM / "config" / "f450_arm.yaml"))
    ap.add_argument("--airframe", default=str(Path.home() / "INDI_drone" / "PX4-Autopilot" / "ROMFS" / "px4fmu_common"
                                              / "init.d-posix" / "airframes" / "4022_gz_f450_arm"))
    ap.add_argument("--steps", type=int, default=5, help="grid points per joint")
    ap.add_argument("--joint-limits", default=str(SIM.parent / "aerial_manip_ws" / "src" / "aerial_manip_sim" / "config"
                                                  / "joint_limits.yaml"),
                    help="J2 / J3 range from its 'workspace' (folded .. fully extended); 'none': URDF limits of J1..J4")
    ap.add_argument("--object-mass", type=float, default=0.03, help="object at the finger pads [kg] (sim ball 30 g)")
    ap.add_argument("--j1", type=float, nargs=2, help="J1 range [deg] (default: URDF limits)")
    ap.add_argument("--eta", type=float, nargs=2, default=[0.8, 1.2], help="true eta_1 range (M1 weaker / stronger)")
    ap.add_argument("--margin", type=float, default=1.5, help="J_hat_max <= margin x J_true_min")
    ap.add_argument("--slow", type=float, default=0.5, help="J_hat_min = slow x J_true_min (lower bound, only slower)")
    ap.add_argument("--eta-widths", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5],
                    help="eta_hat projection boxes [1 - w, 1 + w] to check")
    ap.add_argument("--jq-error", type=float, default=0.2,
                    help="J(q) feed-forward (companion): relative error of the URDF inertia per axis (true = J(q) x "
                         "(1 +- e), corners)")
    ap.add_argument("--jq-s-box", type=float, nargs=2, default=[0.8, 1.5],
                    help="residual s box with J(q): J_hat = J(q) / s, s_min > 0.67 x J(q) / J_true keeps the 1.5 rule")
    ap.add_argument("--jq-eta-widths", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--jq-safe", type=float, default=1.2,
                    help="stale J(q): safe J_hat = jq_safe x J_true_min (MC_INDI_JQ_SJX/Y/Z, approved 2026-12-02)")
    ap.add_argument("--jq-smax", type=float, default=1.5, help="MC_INDI_JQ_SMAX: s box [1, smax] with J(q)")
    ap.add_argument("--hw-eta", type=float, default=0.05, help="worst case W: eta_hat box (MC_INDI_AD_EMIN/EMAX)")
    ap.add_argument("--s-bias", type=float, default=-0.06,
                    help="worst case W: relative bias of s_hat (ACT_DLY 16 ms wrong: -6 %%; 8 ms: -1.5 %%)")
    ap.add_argument("--out", default=str(SIM / "results" / "aindi_projection.json"))
    args = ap.parse_args()

    af = airframe_params(args.airframe)
    J_nom = np.array([af["MC_INDI_JXX"], af["MC_INDI_JYY"], af["MC_INDI_JZZ"]])
    kf, km = af["MC_INDI_KF"], af["MC_INDI_KM"]
    w_min, w_max = af["MC_INDI_WMIN"], af["MC_INDI_WMAX"]
    pos, direction = rotor_geometry(af)
    mix = mix_torque(pos, direction)

    plant = Plant(args.config)
    limits = dict(plant.limits)
    if args.joint_limits != "none":  # the planner's workspace (J1, J4: URDF limits)
        limits.update({j: tuple(v) for j, v in yaml.safe_load(open(args.joint_limits))["workspace"].items()})
    if args.j1:
        limits["Revolute_Joint_1"] = tuple(np.radians(args.j1))
    grid = [np.linspace(*limits[j], args.steps) for j in JOINTS]
    poses = []
    for qv in itertools.product(*grid):
        q = dict(zip(JOINTS, qv))
        for mo in (0.0, args.object_mass):
            m, c, I = plant.mass_properties(q, mo)
            poses.append((qv, mo, m, FLU_TO_FRD @ c, FLU_TO_FRD @ I @ FLU_TO_FRD))
    Jd = np.array([np.diag(p[4]) for p in poses])
    J_min, J_max = Jd.min(axis=0), Jd.max(axis=0)
    i_min, i_max = Jd.argmin(axis=0), Jd.argmax(axis=0)

    # one-sided box on s (G factor, J_hat = J_nom / s)
    J_hat_max = args.margin * J_min
    J_hat_min = args.slow * J_min
    s_min, s_max = J_nom / J_hat_max, J_nom / J_hat_min

    eta_lo, eta_hi = args.eta

    true_etas = [np.ones(4), np.array([eta_lo, 1, 1, 1]), np.array([eta_hi, 1, 1, 1])]
    s_corners = [np.array(c) for c in itertools.product(*zip(s_min, s_max))]

    def loop_eigs(pose, eta_true, s_hat, eta_hat, full_model=False, j_err=None):
        """full_model: G_hat with the full inertia tensor and the CoM of the pose (arm pose known); s_hat scales it
        (residual adaptation on top of J(q), G_hat = diag(s) J(q)^-1 B). j_err: the true inertia is
        S^1/2 J(q) S^1/2, S = diag(1 + j_err) (URDF model error)"""
        _, _, m, cog, I = pose
        T = hover_thrusts(pos, direction, km, m, cog)
        w = np.sqrt(T / (eta_true * kf))                       # rotor speeds (motor model, exact here)
        dT_du_true = 2 * eta_true * kf * w * (w_max - w_min)
        dT_du_hat = 2 * eta_hat * kf * w * (w_max - w_min)
        I_true = I if j_err is None else np.diag(np.sqrt(1 + j_err)) @ I @ np.diag(np.sqrt(1 + j_err))
        G = np.linalg.solve(I_true, torque_jacobian(pos, direction, km, dT_du_true, cog) @ mix)
        if full_model:
            Gh = np.diag(s_hat) @ np.linalg.solve(I, torque_jacobian(pos, direction, km, dT_du_hat, cog) @ mix)
        else:
            Gh = np.diag(s_hat / J_nom) @ torque_jacobian(pos, direction, km, dT_du_hat) @ mix
        return np.linalg.eigvals(G @ np.linalg.inv(Gh))

    def worst(cases):
        worst_r, worst_case, lam_min, lam_max = -1, None, np.inf, -np.inf
        for case in cases:
            lam = loop_eigs(*case)
            r = np.max(np.abs(1 - lam))
            lam_min, lam_max = min(lam_min, lam.real.min()), max(lam_max, lam.real.max())
            if r > worst_r:
                worst_r, worst_case = r, (case, lam)
        return worst_r, worst_case, lam_min, lam_max

    # subsample poses for the corner sweeps: extremes of every axis + a regular subset
    key = [poses[k] for k in sorted(set(i_min) | set(i_max) | set(range(0, len(poses), max(1, len(poses) // 200))))]
    s_rule_fixed = s_min  # largest J_hat the rule allows, used as a fixed nominal

    def summary(cases):
        r, (case, lam), lmin, lmax = worst(cases)
        return {"max |1 - lambda|": float(r), "min Re lambda": float(lmin), "max Re lambda": float(lmax),
                "stable (all |1 - lambda| < 1)": bool(r < 1), "cases": len(cases),
                "worst": {"q_deg": np.degrees(case[0][0]).round(1).tolist(), "object_kg": case[0][1],
                          "eta_true": case[1].tolist(), "s_hat": np.round(case[2], 4).tolist(),
                          "eta_hat": np.round(case[3], 4).tolist(), "lambda": [str(np.round(l, 4)) for l in lam]}}

    def s_exact(pose):  # estimator converged on the inertia of this pose
        return J_nom / np.diag(pose[4])

    results = {
        "A fixed J_nom (today), eta_hat = 1, all poses":
            summary([(p, et, np.ones(3), np.ones(4)) for p in poses for et in true_etas]),
        "B fixed J_hat = margin x J_true_min (rule fallback), eta_hat = 1, all poses":
            summary([(p, et, s_rule_fixed, np.ones(4)) for p in poses for et in true_etas]),
        "C0 s exact per pose, eta_hat = eta_true (diagonal J_hat, rotor arms about the frame centre)":
            summary([(p, et, s_exact(p), et) for p in poses for et in true_etas]),
        "H full J(q) and CoM(q) known, eta_hat = eta_true":
            summary([(p, et, np.ones(3), et, True) for p in poses for et in true_etas]),
        "C s box corners, eta_hat = eta_true":
            summary([(p, et, s, et) for p in key for et in true_etas for s in s_corners]),
        "D s box corners, eta_hat = 1":
            summary([(p, et, s, np.ones(4)) for p in key for et in true_etas for s in s_corners]),
    }
    for w in args.eta_widths:
        verts = eta_vertices(1 - w, 1 + w)
        results[f"E s box corners x eta_hat box [{1 - w:g}, {1 + w:g}]"] = summary(
            [(p, et, s, eh) for p in key for et in true_etas for s in s_corners for eh in verts])
        results[f"F s exact per pose x eta_hat box [{1 - w:g}, {1 + w:g}]"] = summary(
            [(p, et, s_exact(p), eh) for p in key for et in true_etas for eh in verts])
        results[f"G full J(q), CoM(q) x eta_hat box [{1 - w:g}, {1 + w:g}]"] = summary(
            [(p, et, np.ones(3), eh, True) for p in key for et in true_etas for eh in verts])

    # J(q) design (2026-12-02): companion sends the full J(q) and CoM(q), the estimator adapts the residual s and eta
    e = args.jq_error
    j_errs = [np.array(c) for c in itertools.product((-e, e), repeat=3)]
    s_lo, s_hi = args.jq_s_box
    jq_s_corners = [np.array(c) for c in itertools.product((s_lo, s_hi), repeat=3)]
    results[f"R0 J(q) +-{e:g} error, s = 1, eta_hat = eta_true"] = summary(
        [(p, et, np.ones(3), et, True, je) for p in key for et in true_etas for je in j_errs])
    for w in args.jq_eta_widths:
        verts = eta_vertices(1 - w, 1 + w)
        results[f"R J(q) +-{e:g} error x residual s box [{s_lo:g}, {s_hi:g}] x eta_hat box [{1 - w:g}, {1 + w:g}]"] = \
            summary([(p, et, s, eh, True, je) for p in key for et in true_etas for s in jq_s_corners
                     for eh in verts for je in j_errs])
    # stale J(q) (> MC_INDI_JQ_TOUT): the safe diagonal J (<= margin x J_true_min per axis), adaptation frozen
    for w in [0.0] + list(args.jq_eta_widths):
        verts = eta_vertices(1 - w, 1 + w) if w > 0 else [np.ones(4)]
        results[f"S stale J(q): safe J_hat = margin x J_true_min, eta_hat frozen in [{1 - w:g}, {1 + w:g}]"] = summary(
            [(p, et, s_rule_fixed, eh) for p in key for et in true_etas for eh in verts])

    # worst case of the hardware gate (2026-12-02 review, item 4): J(q) with the URDF +-jq_error per axis, the
    # estimator converged on the residual (s_exact = 1 / (1 + j_err)) but biased by s_bias (wrong ACT_DLY: s_hat
    # low = J_hat high = the dangerous direction), true eta and eta_hat anywhere in the +-hw_eta box (beyond it: a
    # hardware fault, eta_abnormal). (a) bias before the projection [1, jq_smax], (b) bias after it (conservative).
    hw = args.hw_eta
    hw_verts = eta_vertices(1 - hw, 1 + hw)
    hw_true = [np.ones(4)] + hw_verts
    for tag, biased in (("a", lambda s0: np.clip((1 + args.s_bias) * s0, 1.0, args.jq_smax)),
                        ("b", lambda s0: (1 + args.s_bias) * np.clip(s0, 1.0, args.jq_smax))):
        results[f"W{tag} J(q) +-{e:g} error, s_hat {100 * args.s_bias:+g} % "
                f"({'before' if tag == 'a' else 'after'} the [1, {args.jq_smax:g}] box), eta true / hat in "
                f"[{1 - hw:g}, {1 + hw:g}]"] = summary(
            [(p, et, biased(1 / (1 + je)), eh, True, je) for p in key for et in hw_true for eh in hw_verts
             for je in j_errs])
    s_safe = J_nom / (args.jq_safe * J_min)
    results[f"Ws stale J(q): safe J_hat = {args.jq_safe:g} x J_true_min, eta true / hat in [{1 - hw:g}, {1 + hw:g}]"] = \
        summary([(p, et, s_safe, eh) for p in key for et in hw_true for eh in hw_verts])
    results[f"Wf J(q) +-{e:g}, s_hat {100 * args.s_bias:+g} %, eta_hat in [{1 - hw:g}, {1 + hw:g}], true eta_1 "
            f"{args.eta[0]:g} / {args.eta[1]:g} (motor fault beyond the box)"] = summary(
        [(p, et, (1 + args.s_bias) * np.clip(1 / (1 + je), 1.0, args.jq_smax), eh, True, je) for p in key
         for et in true_etas[1:] for eh in hw_verts for je in j_errs])

    out = {"airframe": Path(args.airframe).name, "joint_ranges_deg": {j: np.degrees(limits[j]).round(1).tolist()
                                                                       for j in JOINTS}, "J_nom": J_nom.tolist(), "poses": len(poses),
           "pose_grid_steps": args.steps, "object_mass": args.object_mass,
           "J_true_min": J_min.tolist(), "J_true_max": J_max.tolist(),
           "J_true_min_pose_deg": [np.degrees(poses[k][0]).round(1).tolist() for k in i_min],
           "J_true_max_pose_deg": [np.degrees(poses[k][0]).round(1).tolist() for k in i_max],
           "margin": args.margin, "slow": args.slow,
           "J_hat_range": [J_hat_min.tolist(), J_hat_max.tolist()],
           "s_bounds": [s_min.round(4).tolist(), s_max.round(4).tolist()],
           "J_nom_over_J_true_min": (J_nom / J_min).round(3).tolist(),
           "eta_true_range": args.eta, "eta_hat_widths": args.eta_widths,
           "results": results}
    Path(args.out).write_text(json.dumps(out, indent=1))

    print(f"# f450_arm projection check ({out['airframe']}, {len(poses)} poses, object {args.object_mass} kg)\n")
    print("| axis | J_nom | J_true min | J_true max | J_nom / J_true min | J_hat range (slow x min .. margin x min) |"
          " s = J_nom / J_hat |")
    print("|---|---|---|---|---|---|---|")
    for j, ax in enumerate("xyz"):
        print(f"| {ax} | {J_nom[j]:.4f} | {J_min[j]:.4f} | {J_max[j]:.4f} | {J_nom[j] / J_min[j]:.2f} | "
              f"{J_hat_min[j]:.4f} .. {J_hat_max[j]:.4f} | {s_min[j]:.3f} .. {s_max[j]:.3f} |")
    print(f"\ntrue eta: all 1, eta_1 = {args.eta[0]:g}, eta_1 = {args.eta[1]:g}; eta_hat boxes with sum 4\n")
    print("| case | max abs(1 - lambda) | Re lambda range | stable | worst: pose J1..J4 [deg], eta_true, eta_hat |")
    print("|---|---|---|---|---|")
    for k, v in results.items():
        w = v["worst"]
        print(f"| {k} | {v['max |1 - lambda|']:.3f} | {v['min Re lambda']:.3f} .. {v['max Re lambda']:.3f} | "
              f"{v['stable (all |1 - lambda| < 1)']} | {w['q_deg']}, {w['eta_true']}, {w['eta_hat']} |")
    print(f"\n{args.out}")


if __name__ == "__main__":
    main()

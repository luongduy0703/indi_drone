#!/usr/bin/env python3
"""Side and front view of f450_arm: arm mesh outline in the reported poses, CoM, F450 body / skids, test stand.

    python3 gz/f450_arm/plot_f450_arm.py [--out results/phase6a_f450_arm_geometry.png]
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import make_f450_arm as gen  # noqa: E402

COLORS = ("#2a78d6", "#eb6834", "#1baf7a")  # categorical slots 1-3
INK, MUTED = "#0b0b0b", "#8a8984"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(gen.INDI_SIM / "results" / "phase6a_f450_arm_geometry.png"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(gen.INDI_SIM / "config" / "f450_arm.yaml"))
    model = gen.OUT_DIR
    root = ET.parse(model / "arm_f450.urdf").getroot()
    fk = gen.ArmFK(root, model / "meshes", cfg["arm"]["base_link_name"])
    sdf = ET.parse(model / "model.sdf").getroot()
    pose = gen.vec(sdf.find(".//frame[@name='arm_mount']/pose").text)
    mount_t, R_m = pose[:3], gen.rot_axis([0, 0, 1], pose[5])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for ax, (i, name) in zip(axes, ((0, "x (forward) [m]"), (1, "y (left) [m]"))):
        # F450: body, skids, stand top (body frame, base_link origin)
        bx, bs = gen.BODY_XYZ, gen.BODY_SIZE
        ax.add_patch(plt.Rectangle((bx[i] - bs[i] / 2, bx[2] - bs[2] / 2), bs[i], bs[2], fc="#e4e3df", ec=MUTED, lw=1))
        if i == 0:
            ax.plot([-gen.SKID_LEN / 2, gen.SKID_LEN / 2], [gen.SKID_Z] * 2, color=MUTED, lw=3, solid_capstyle="round")
        else:
            for y in (-gen.SKID_Y, gen.SKID_Y):
                ax.plot([y, y], [gen.SKID_Z] * 2, "o", color=MUTED, ms=6)
                ax.plot([np.sign(y) * gen.LEG_TOP[1], y], [gen.LEG_TOP[2], gen.SKID_Z], color=MUTED, lw=1.5)
        ax.axhline(gen.SKID_BOTTOM_Z, color=MUTED, lw=1, ls="--")
        ax.text(0.44, gen.SKID_BOTTOM_Z + 0.005, "skid bottom = stand top", color=MUTED, fontsize=8, ha="right",
                va="bottom")
        ax.axhline(gen.SKID_BOTTOM_Z - 0.17, color=INK, lw=1)
        ax.text(0.44, gen.SKID_BOTTOM_Z - 0.165, "floor (test stand 0.17 m)", color=INK, fontsize=8, ha="right",
                va="bottom")
        for c, (label, q) in zip(COLORS, cfg["arm"]["report_poses"].items()):
            q = {k: float(v) for k, v in (q or {}).items()}
            pts = fk.mesh_points(q) @ R_m.T + mount_t
            ax.scatter(pts[::40, i], pts[::40, 2], s=0.4, color=c, alpha=0.5, rasterized=True)
            m, com, _ = gen.composite([(mm, mount_t + R_m @ cc, I) for mm, cc, I in fk.bodies(q)])
            ax.plot(com[i], com[2], "o", ms=8, mfc=c, mec="white", mew=2,
                    label=f"{label.split(' (')[0]}: arm CoM ({com[0]:+.3f}, {com[1]:+.3f}, {com[2]:+.3f})")
        ax.plot(0, 0, "+", color=INK, ms=12, mew=1.5)
        ax.set_xlabel(name)
        ax.set_aspect("equal")
        ax.set_xlim(-0.32, 0.45)
        ax.grid(color="#ecebe8", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("z (up) [m], base_link frame")
    axes[0].set_title("side view", loc="left", fontsize=10)
    axes[1].set_title("front view", loc="left", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=False, bbox_to_anchor=(1.0, 1.25))
    fig.suptitle("f450_arm: arm poses under the body (+ = base_link CoM)", x=0.06, ha="left", fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(args.out)


if __name__ == "__main__":
    main()

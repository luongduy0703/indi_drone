#!/usr/bin/env python3
"""Sections of the arm_stand with f450_arm seated and at the capture limit (from the generated SDF boxes).

    python3 gz/f450_arm/plot_stand.py [--out results/phase6a1_stand_sections.png]
"""

import argparse
import math
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

import make_stand as ms  # noqa: E402

INK, MUTED, STAND, ARM, GHOST = "#0b0b0b", "#8a8984", "#c9c7c0", "#2a78d6", "#eb6834"


def boxes():
    r = ET.parse(ms.MODEL_DIR / "model.sdf").getroot()
    for c in r.iter("collision"):
        yield ms.gen.vec(c.find("pose").text), ms.gen.vec(c.find("geometry/box/size").text)


def section(ax, plane):
    """draw the stand boxes cut by the plane x = 0 ('yz') or y = skid ('xz')"""
    for p, size in boxes():
        if plane == "yz" and abs(p[0]) > 0.01:
            continue  # end walls do not cross x = 0
        if plane == "xz" and (abs(p[1]) - size[1] / 2 > 0.14 or abs(p[1]) + size[1] / 2 < 0.13) and abs(p[3]) < 1e-6:
            continue
        if plane == "yz":
            c, (w, h), ang = p[[1, 2]], size[[1, 2]], p[3]
        else:
            if abs(p[3]) > 1e-6:
                continue  # side walls are outside the skid line in y
            c, (w, h), ang = p[[0, 2]], size[[0, 2]], -p[4]
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ R.T + c
        ax.add_patch(Polygon(corners, fc=STAND, ec=MUTED, lw=0.8))


def drone(ax, d, arm, plane, dy=0.0, dz=0.0, color=ARM, label=None):
    """F450 skids, body, rotor discs and the arm, base_link at (dy, z0 + dz)"""
    g = ms.gen
    z0 = d["pad_height"] - g.SKID_BOTTOM_Z  # base_link height with the drone seated on the pads
    i = 1 if plane == "yz" else 0
    pts = arm[::30]
    ax.scatter(pts[:, i] + dy, pts[:, 2] + z0 + dz, s=0.3, color=color, alpha=0.5, rasterized=True)
    if plane == "yz":
        for y in (-g.SKID_Y, g.SKID_Y):
            ax.add_patch(plt.Circle((y + dy, g.SKID_Z + z0 + dz), g.SKID_TUBE / 2, color=color))
            ax.plot([np.sign(y) * g.LEG_TOP[1] + dy, y + dy], [g.LEG_TOP[2] + z0 + dz, g.SKID_Z + z0 + dz], color=color,
                    lw=1.2)
    else:
        ax.plot([-g.SKID_LEN / 2 + dy, g.SKID_LEN / 2 + dy], [g.SKID_Z + z0 + dz] * 2, color=color, lw=4,
                solid_capstyle="butt")
    bs = g.BODY_SIZE
    ax.add_patch(plt.Rectangle((-bs[i] / 2 + dy, g.BODY_XYZ[2] - bs[2] / 2 + z0 + dz), bs[i], bs[2], fc="none",
                               ec=color, lw=1.2))
    for r in (-g.ROTOR_A, g.ROTOR_A):
        ax.plot([r - g.PROP_R + dy, r + g.PROP_R + dy], [g.ROTOR_Z + z0 + dz] * 2, color=color, lw=1.5, label=label)
        label = None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ms.gen.INDI_SIM / "results" / "phase6a1_stand_sections.png"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ms.CFG))
    d = ms.design(cfg)
    arm = ms.arm_rest_geometry()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, plane in zip(axes, ("yz", "xz")):
        section(ax, plane)
        drone(ax, d, arm, plane, label="seated")
        if plane == "yz":
            cap = d["capture_y"]
            # skid touching the outer wall at the capture limit: skid bottom at the wall top
            drone(ax, d, arm, plane, dy=cap, dz=d["wall_height"], color=GHOST, label=f"offset +{cap * 100:.1f} cm (wall top)")
            ax.set_title(f"y–z section at x = 0: side walls {math.degrees(d['side_angle']):.0f}°, capture "
                         f"±{cap * 100:.1f} cm", loc="left", fontsize=10)
            ax.set_xlabel("y [m]")
        else:
            cap = d["capture_x"]
            drone(ax, d, arm, plane, dy=0.15, dz=(0.15 - cfg["stand"]["wall_gap"]) * math.tan(d["end_angle"]),
                  color=GHOST, label="offset +15 cm (skid end on the end wall)")
            ax.set_title(f"x–z section at y = {ms.gen.SKID_Y:.3f} (skid): end walls {math.degrees(d['end_angle']):.0f}°, capture "
                         f"±{cap * 100:.1f} cm\n(arm projected: it hangs at y ≈ 0, between the pads)", loc="left", fontsize=10)
            ax.set_xlabel("x [m]")
        ax.axhline(0, color=INK, lw=1)
        ax.set_aspect("equal")
        ax.set_ylim(-0.02, 0.95)
        ax.set_xlim(-0.5, 0.5)
        ax.grid(color="#ecebe8", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    axes[0].set_ylabel("height above the floor [m]")
    fig.suptitle(f"arm_stand: pad {d['pad_height']:.3f} m, walls {d['wall_height']:.3f} m above the pad "
                 f"(dots: arm in the rest pose, lines at the top: propeller discs)", x=0.06, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(args.out)


if __name__ == "__main__":
    main()

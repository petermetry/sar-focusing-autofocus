"""Schematic of the airborne side-looking SAR payload and its acquisition geometry.

Usage:  python geometry_illustration.py
Writes figures/airborne_sar_geometry.png.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon

ROOT = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#6B6B6B", "#3A3A3A"
plt.rcParams.update({"font.size": 8, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.titlesize": 9, "axes.titlelocation": "left"})

THETA = 70.0                 # off-nadir look angle (deg), drawn true to angle in the cross-track view
HALF_EL = 4.0                # elevation half-beamwidth used for the drawing (deg)


def rot(v, deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.asarray(v, float)


def aircraft_front(ax, c, s=1.0):
    """Generic aircraft seen from the front, with a side-looking antenna on its right flank.
    Returns the antenna phase centre."""
    cx, cz = c
    wing = [(-0.25, 0.10), (-2.4, 0.22), (-2.4, 0.14), (-0.25, -0.06)]
    for sgn in (-1, 1):
        ax.add_patch(Polygon([(cx + sgn * s * x, cz + s * z) for x, z in wing], color=DARK, lw=0))
        ax.add_patch(Circle((cx + sgn * s * 1.05, cz - s * 0.13), s * 0.14, color=DARK, lw=0))
        ax.add_patch(Polygon([(cx + sgn * s * x, cz + s * z) for x, z in
                              [(0.0, 0.52), (0.95, 0.60), (0.95, 0.56), (0.0, 0.46)]], color=DARK, lw=0))
    ax.add_patch(Polygon([(cx + s * x, cz + s * z) for x, z in
                          [(-0.05, 0.30), (0.05, 0.30), (0.03, 1.0), (-0.03, 1.0)]], color=DARK, lw=0))
    ax.add_patch(Circle((cx, cz), s * 0.38, color=DARK, lw=0))
    # antenna panel: face normal (boresight) points THETA deg off nadir, towards +range
    bore = np.array([np.sin(np.deg2rad(THETA)), -np.cos(np.deg2rad(THETA))])
    along = rot(bore, 90)
    centre = np.array([cx, cz]) + s * (0.36 * rot([1, 0], -45) + 0.10 * bore)
    half_l, half_t = s * 0.26, s * 0.05
    pts = [centre + a * half_l * along + b * half_t * bore for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ax.add_patch(Polygon(pts, color=ORANGE, lw=0, zorder=5))
    return centre + half_t * bore, bore


def aircraft_side(ax, x0, z0, s=1.0, alpha=1.0, antenna=True):
    """Generic aircraft seen from its right side, flying towards +x."""
    body = [(-1.15, 0.05), (-0.9, -0.12), (0.85, -0.14), (1.12, -0.03), (1.18, 0.02), (1.0, 0.11),
            (-0.6, 0.14), (-1.15, 0.16)]
    fin = [(-1.15, 0.14), (-0.75, 0.14), (-1.05, 0.62), (-1.2, 0.62)]
    wing = [(-0.15, -0.02), (0.35, -0.02), (0.2, -0.08), (-0.3, -0.08)]
    for p in (fin, body):
        ax.add_patch(Polygon([(x0 + s * x, z0 + s * z) for x, z in p], color=DARK, alpha=alpha, lw=0))
    ax.add_patch(Polygon([(x0 + s * x, z0 + s * z) for x, z in wing], color="#9A9A9A", alpha=alpha, lw=0))
    if antenna:
        ax.add_patch(Polygon([(x0 + s * x, z0 + s * z) for x, z in
                              [(-0.32, -0.11), (0.32, -0.11), (0.32, -0.02), (-0.32, -0.02)]],
                             color=ORANGE, alpha=alpha, lw=0, zorder=5))


def make_figure():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.0), gridspec_kw=dict(height_ratios=[1.0, 1.05]),
                                   layout="constrained")
    t = dict(fontsize=8, color=DARK)

    # ------------------------------------------------------------------ cross-track view (true angles)
    H = 5.0
    apex, bore = aircraft_front(ax1, (0.0, H), s=0.9)
    yc = apex[0] + apex[1] * np.tan(np.deg2rad(THETA))
    y1 = apex[0] + apex[1] * np.tan(np.deg2rad(THETA - HALF_EL))
    y2 = apex[0] + apex[1] * np.tan(np.deg2rad(THETA + HALF_EL))
    ax1.add_patch(Polygon([apex, (y1, 0), (y2, 0)], color=BLUE, alpha=0.16, lw=0))
    for y in (y1, y2):
        ax1.plot([apex[0], y], [apex[1], 0], color=BLUE, lw=0.7)
    ax1.plot([apex[0], yc], [apex[1], 0], color=DARK, lw=1.0)
    ax1.plot([0, 0], [H - 0.4, 0], color=DARK, lw=0.9, ls=(0, (2, 2)))
    ax1.add_patch(Arc(apex, 2.6, 2.6, theta1=-90, theta2=-90 + THETA, color=DARK, lw=0.9))
    lab = apex + 1.6 * rot([1, 0], -90 + THETA / 2)
    ax1.text(lab[0], lab[1], f"{THETA:.0f}°", ha="left", va="center", **t)
    ax1.fill_between([-3.2, 19.5], [-0.35, -0.35], [0, 0], color="#E6E6E6", lw=0)
    ax1.plot([-3.2, 19.5], [0, 0], color=GREY, lw=0.8)
    ax1.annotate("", xy=(y2, -0.75), xytext=(y1, -0.75),
                 arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.0, shrinkA=0, shrinkB=0))
    ax1.text((y1 + y2) / 2, -1.25, "illuminated swath", ha="center", color=BLUE, fontsize=8)
    ax1.plot([yc], [0], "o", color=ORANGE, ms=4)
    ax1.text(-0.35, H * 0.42, "nadir\nH = 12.5 km", ha="right", va="center", **t)
    mid = (apex + np.array([yc, 0])) / 2 + 1.35 * np.array([np.cos(np.deg2rad(THETA)), np.sin(np.deg2rad(THETA))])
    ax1.text(mid[0], mid[1], r"slant range  $R_0$ = 36.5 km", rotation=-(90 - THETA),
             rotation_mode="anchor", ha="center", va="bottom", **t)
    ax1.annotate("side-looking SAR antenna\n(X band, $\\lambda$ = 3 cm)", xy=apex - 0.05 * bore, xytext=(3.2, 6.4),
                 color=ORANGE, fontsize=8, va="center",
                 arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, shrinkA=2, shrinkB=1))
    ax1.text(19.4, 0.25, "ground range", ha="right", va="bottom", color=GREY, fontsize=8)
    ax1.set(xlim=(-3.4, 19.6), ylim=(-1.6, 7.0), aspect="equal",
            title="Cross-track view: the payload looks sideways, 70° off nadir (angles to scale)")
    ax1.set_axis_off()

    # ------------------------------------------------------------------ along-track view (synthetic aperture)
    Z, R = 5.6, 5.0                      # flight level and slant range in drawing units
    half = 2.9                           # aperture half-length in drawing units (beam drawn much wider than real)
    half_ang = np.degrees(np.arctan(half / R))
    ax2.plot([-9.5, 9.5], [Z, Z], color=GREY, lw=0.8, ls=(0, (6, 4)))
    ax2.annotate("", xy=(9.6, Z), xytext=(7.4, Z),
                 arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.2, mutation_scale=10))
    ax2.text(8.5, Z + 0.25, "V = 200 m/s", ha="center", va="bottom", **t)
    target = np.array([0.0, Z - R])
    for x0, alpha in ((-half, 0.35), (0.0, 1.0), (half, 0.35)):
        tip = np.array([x0, Z - 0.12])
        left = tip + R / np.cos(np.deg2rad(half_ang)) * rot([0, -1], -half_ang)
        right = tip + R / np.cos(np.deg2rad(half_ang)) * rot([0, -1], half_ang)
        ax2.add_patch(Polygon([tip, left, right], color=BLUE, alpha=0.10 if alpha < 1 else 0.18, lw=0))
        aircraft_side(ax2, x0, Z, s=0.9, alpha=alpha)
    for x0 in (-half, half):
        ax2.plot([x0, 0], [Z - 0.12, target[1]], color=GREY, lw=0.8, ls=(0, (4, 3)))
    ax2.plot([0, 0], [Z - 0.12, target[1]], color=DARK, lw=1.0)
    ax2.text(0.15, Z - R * 0.55, r"$R_0$", ha="left", **t)
    ax2.plot(*target, "o", color=ORANGE, ms=5)
    ax2.text(0.3, target[1] - 0.05, "point target", ha="left", va="top", color=ORANGE, fontsize=8)
    ax2.text(-half - 0.25, Z - R * 0.55, r"$R(t) = \sqrt{R_0^2 + V^2 t^2}$", ha="right", color=GREY, fontsize=8)
    ax2.annotate("", xy=(half, Z + 1.05), xytext=(-half, Z + 1.05),
                 arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.0, shrinkA=0, shrinkB=0))
    ax2.text(0, Z + 1.25, r"synthetic aperture  $D_s = R_0\lambda/d$ = 1.1 km  (5.5 s at 200 m/s)",
             ha="center", va="bottom", **t)
    ax2.annotate("1 m antenna on the fuselage side\nbeamwidth $\\lambda/d$ = 1.7°\n(drawn much wider)",
                 xy=(0.0, Z - 0.07), xytext=(4.6, Z - 2.6), color=ORANGE, fontsize=8, va="center",
                 arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, shrinkA=2, shrinkB=2))
    ax2.text(-9.4, target[1] - 0.05, "azimuth (along-track)", ha="left", va="top", color=GREY, fontsize=8)
    ax2.set(xlim=(-9.6, 9.8), ylim=(-0.4, Z + 2.0), aspect="equal",
            title="Along-track view: the target stays in the beam over the synthetic aperture (not to scale)")
    ax2.set_axis_off()
    return fig


def main():
    out = ROOT / "figures" / "airborne_sar_geometry.png"
    out.parent.mkdir(exist_ok=True)
    fig = make_figure()
    # Methods:
    # 1. Schematic of the simulated system: generic aircraft, side-looking 1 m X-band antenna (orange).
    # 2. Cross-track view drawn with the true 70 deg off-nadir angle; elevation beamwidth chosen for the drawing.
    # 3. Along-track view not to scale: the 1.7 deg azimuth beam is drawn much wider so the aperture is visible.
    # 4. Labels use the nominal parameters: H = 12.5 km, R0 = H / cos 70 deg, V = 200 m/s, Ds = R0 lambda / d.
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()

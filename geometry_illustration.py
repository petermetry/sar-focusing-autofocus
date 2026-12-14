"""Schematic of the airborne side-looking SAR payload and its acquisition geometry.

Usage:  python geometry_illustration.py
Writes figures/airborne_sar_geometry.png (two 2-D views) and figures/airborne_sar_3d_view.png (perspective view).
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


K_DEPTH, PHI_DEPTH = 0.55, np.deg2rad(28.0)   # oblique projection: range (y) recedes up-right into depth


def _proj(x, y, z):
    """Oblique projection of scene coordinates (x along-track, y ground range, z height) to the page."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    return x + K_DEPTH * y * np.cos(PHI_DEPTH), z + K_DEPTH * y * np.sin(PHI_DEPTH)


def _poly_p(ax, pts3, **kw):
    u, v = _proj(*np.array(pts3, float).T)
    ax.add_patch(Polygon(np.column_stack([u, v]), **kw))


def make_figure_3d():
    """Perspective-style view of the payload, its beam footprint and the synthetic aperture (not to scale)."""
    from scipy.spatial import ConvexHull

    H = 4.5
    y0 = H * np.tan(np.deg2rad(THETA))          # ground range of the beam centre (true 70 deg geometry)
    a_az, b_rg = 1.7, 1.7                        # footprint semi-axes (along-track, across-track)
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    t = dict(fontsize=8, color=DARK)

    _poly_p(ax, [(-5.6, -1.2, 0), (5.6, -1.2, 0), (5.6, y0 + 2.6, 0), (-5.6, y0 + 2.6, 0)], color="#F0F0F0", lw=0)
    # beam: convex hull of the antenna and the elliptical ground footprint
    ang = np.linspace(0, 2 * np.pi, 181)
    fu, fv = _proj(a_az * np.cos(ang), y0 + b_rg * np.sin(ang), 0 * ang)
    for xs in (-a_az, a_az):                     # start and end of the synthetic aperture
        aircraft_side(ax, xs, H, s=0.75, alpha=0.3, antenna=False)
        ax.plot(*_proj([xs, 0], [0.0, y0], [H - 0.08, 0]), color=GREY, lw=0.7, ls=(0, (4, 3)))
    aircraft_side(ax, 0.0, H, s=1.05)
    apex = np.array([0.0, 0.0, H - 0.07])
    au, av = _proj(*apex)
    pts = np.column_stack([np.r_[au, fu], np.r_[av, fv]])
    hull = pts[ConvexHull(pts).vertices]
    ax.add_patch(Polygon(hull, color=BLUE, alpha=0.12, lw=0, zorder=1))
    ax.add_patch(Polygon(np.column_stack([fu, fv]), facecolor=BLUE, alpha=0.22, edgecolor=BLUE, lw=1.0, zorder=2))
    # track, velocity, nadir, slant range, look angle
    ax.plot(*_proj([-5.8, 5.8], [0, 0], [H, H]), color=GREY, lw=0.8, ls=(0, (6, 4)), zorder=0)
    ax.annotate("", xy=_proj(5.6, 0, H), xytext=_proj(3.4, 0, H),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.3, mutation_scale=11))
    ax.plot(*_proj([0, 0], [0, 0], [H - 0.2, 0]), color=DARK, lw=0.9, ls=(0, (2, 2)))
    su, sv = _proj([apex[0], 0], [apex[1], y0], [apex[2], 0])
    ax.plot(su, sv, color=DARK, lw=1.0, zorder=3)
    arc = np.linspace(0, np.deg2rad(THETA), 40)
    ax.plot(*_proj(0 * arc, 1.6 * np.sin(arc), H - 1.6 * np.cos(arc)), color=DARK, lw=0.9)
    ax.plot(*_proj(0, y0, 0), "o", color=ORANGE, ms=4.5, zorder=7)
    # brackets: swath (across-track, on the ground) and synthetic aperture (along-track, above the track)
    ax.plot(*_proj([a_az + 0.6] * 2, [y0 - b_rg, y0 + b_rg], [0, 0]), color=BLUE, lw=1.4)
    ax.plot(*_proj([-a_az, a_az], [0, 0], [H + 0.95] * 2), color=DARK, lw=0.9)
    for xs in (-a_az, a_az):
        ax.plot(*_proj([xs, xs], [0, 0], [H + 0.8, H + 1.1]), color=DARK, lw=0.9)
    # ground axes
    o = (-5.2, -0.8, 0)
    for d, lab in (((1.6, 0, 0), "azimuth"), ((0, 2.6, 0), "range")):
        ax.annotate("", xy=_proj(o[0] + d[0], o[1] + d[1], 0), xytext=_proj(*o),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, mutation_scale=8))
    ax.text(*_proj(o[0] + 1.8, o[1], 0), "azimuth", color=GREY, fontsize=8, va="center")
    ax.text(*_proj(o[0], o[1] + 2.9, 0), "range", color=GREY, fontsize=8, va="bottom", ha="center")

    ax.text(*_proj(0, 0, H + 1.2), r"synthetic aperture  $D_s$ = 1.1 km", ha="center", va="bottom", **t)
    ax.text(*_proj(4.5, 0, H + 0.25), "V = 200 m/s", ha="center", va="bottom", **t)
    nu, nv = _proj(0, 0, H * 0.4)
    ax.text(nu - 0.25, nv, "nadir\nH = 12.5 km", ha="right", va="center", **t)
    mu, mv = _proj(0, 1.6 * np.sin(np.deg2rad(THETA / 2)), H - 1.6 * np.cos(np.deg2rad(THETA / 2)))
    ax.text(mu + 0.15, mv - 0.05, "70°", ha="left", va="top", **t)
    tip = (su[0] + 0.72 * (su[1] - su[0]), sv[0] + 0.72 * (sv[1] - sv[0]))
    ax.annotate(r"slant range  $R_0$ = 36.5 km", xy=tip, xytext=(tip[0] + 2.4, H - 0.35), ha="left", va="center",
                **t, arrowprops=dict(arrowstyle="-", color=DARK, lw=0.7, shrinkA=2, shrinkB=1))
    ax.annotate("point target", xy=_proj(0, y0, 0), xytext=_proj(-0.6, y0 - b_rg - 1.2, 0), ha="center", va="top",
                color=ORANGE, fontsize=8, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.7, shrinkA=1, shrinkB=3))
    lu, lv = _proj(a_az + 0.6, y0 - b_rg, 0)
    ax.text(lu + 0.25, lv - 0.05, "illuminated swath", ha="left", va="top", color=BLUE, fontsize=8)
    ax.annotate("side-looking SAR antenna\n" r"X band, $\lambda$ = 3 cm, $d$ = 1 m, PRF = 1 kHz",
                xy=(au, av), xytext=(-6.0, H - 1.3), color=ORANGE, fontsize=8, va="center",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, shrinkA=2, shrinkB=1))
    u_min, _ = _proj(-5.9, -1.2, 0)
    u_max, _ = _proj(5.9, y0 + 2.6, 0)
    ax.text(u_max, -0.75, "not to scale", ha="right", va="bottom", color=GREY, fontsize=7)
    ax.set(xlim=(u_min - 0.6, u_max + 0.2), ylim=(-0.9, H + 2.0), aspect="equal")
    ax.set_axis_off()
    return fig


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    fig = make_figure()
    # Methods:
    # 1. Schematic of the simulated system: generic aircraft, side-looking 1 m X-band antenna (orange).
    # 2. Cross-track view drawn with the true 70 deg off-nadir angle; elevation beamwidth chosen for the drawing.
    # 3. Along-track view not to scale: the 1.7 deg azimuth beam is drawn much wider so the aperture is visible.
    # 4. Labels use the nominal parameters: H = 12.5 km, R0 = H / cos 70 deg, V = 200 m/s, Ds = R0 lambda / d.
    fig.savefig(ROOT / "figures" / "airborne_sar_geometry.png")
    plt.close(fig)
    fig = make_figure_3d()
    # Methods: airborne_sar_3d_view.png
    # 1. Oblique-projection schematic, not to scale: aircraft and footprint enlarged; 70 deg look angle kept.
    # 2. Faded aircraft mark the start and end of the synthetic aperture over the point target.
    # 3. Labels use the nominal parameters listed above.
    fig.savefig(ROOT / "figures" / "airborne_sar_3d_view.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

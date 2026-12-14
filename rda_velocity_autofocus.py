"""Range-Doppler focusing, RCM correction and velocity autofocus (narrow-swath scenes A, B, C).

* Scene A (nominal track): range-Doppler focusing with and without range cell
  migration correction (RCMC).
* Scenes B and C (unknown along-track velocity error): focusing with the nominal
  velocity, then Map Drift and Contrast Optimisation autofocus, and the estimate
  of the platform-velocity error.

Usage:  python rda_velocity_autofocus.py [--data DATA_DIR]
Expects scene_A.mat, scene_B.mat and scene_C.mat in DATA_DIR (default ./data).
Writes figures to ./figures and tables to ./results.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sar_utils import (Geometry, contrast, contrast_optimisation, db, focus_2d_exact, load_raw, map_drift,
                       measure_point_2d, rcm_doppler, rda_focus, simulate_point_target, upsample1d)

ROOT = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B6B6B"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.titlelocation": "left", "xtick.direction": "out",
    "ytick.direction": "out",
})


def letter(ax, s):
    ax.text(-0.09, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def centre_target_region(img, rows=(50, 90)):
    """Location of the strongest response of the scene-centre target (rows 50-89)."""
    sub = np.abs(img[rows[0]:rows[1]])
    r, c = np.unravel_index(np.argmax(sub), sub.shape)
    return r + rows[0], c


def energy_extent(img, rows=(50, 90), spacing=0.2, frac=0.9):
    """Azimuth extent (m) holding `frac` of the energy of the scene-centre target."""
    e = (np.abs(img[rows[0]:rows[1]]) ** 2).sum(0)
    cdf = np.cumsum(e) / e.sum()
    lo = np.searchsorted(cdf, (1 - frac) / 2)
    hi = np.searchsorted(cdf, 1 - (1 - frac) / 2)
    return (hi - lo) * spacing


def main(data_dir: pathlib.Path):
    fig_dir, res_dir = ROOT / "figures", ROOT / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    g = Geometry()
    A = load_raw(data_dir / "scene_A.mat")
    B = load_raw(data_dir / "scene_B.mat")
    C = load_raw(data_dir / "scene_C.mat")

    # ------------------------------------------------------------------ geometry
    Ta, Ka = g.Ta(), g.Ka()
    rcm_max = (g.V * Ta / 2) ** 2 / (2 * g.R0)
    geom = dict(R0_m=g.R0, Ta_s=Ta, aperture_samples=Ta * g.prf, Ka_Hz_per_s=Ka,
                doppler_bandwidth_Hz=Ka * Ta, azimuth_resolution_m=g.d_az / 2,
                azimuth_spacing_m=g.V / g.prf, rcm_at_aperture_edge_m=rcm_max,
                rcm_in_range_resolution_cells=rcm_max / g.range_res,
                rcm_in_range_samples=rcm_max / g.dr,
                rcm_criterion_m=(g.V * Ta) ** 2 / (8 * g.R0))

    # ------------------------------------------------------------------ scene A: RDA with and without RCMC
    imgA, rd_before, rd_after = rda_focus(A, g.V, g, return_rd=True)
    imgA_nr = rda_focus(A, g.V, g, rcmc=False)
    dxa = g.V / g.prf
    mA = measure_point_2d(imgA, g.row_c, g.col_c, g.dr, dxa)
    r_n, c_n = centre_target_region(imgA_nr)
    mA_nr = measure_point_2d(imgA_nr, r_n, c_n, g.dr, dxa, win_r=60)
    others = [measure_point_2d(imgA, 41, c, g.dr, dxa) for c in (2880, 2980)]
    sim = simulate_point_target(g, g.V)            # processor check, ideal single target
    m_sim = measure_point_2d(rda_focus(sim, g.V, g), g.row_c, g.col_c, g.dr, dxa)
    # check: exact 2-D frequency-domain filter (includes secondary range compression)
    img_sim_ex = focus_2d_exact(sim, g.V, g)
    gain = np.abs(img_sim_ex).max()
    m_sim_ex = measure_point_2d(img_sim_ex / gain, g.row_c, g.col_c, g.dr, dxa)
    m_A_ex = measure_point_2d(focus_2d_exact(A, g.V, g) / gain, g.row_c, g.col_c, g.dr, dxa)

    rows = [dict(case="scene A, RDA with RCMC", **mA, contrast=contrast(imgA)),
            dict(case="scene A, azimuth compression without RCMC", **mA_nr, contrast=contrast(imgA_nr)),
            dict(case="scene A, 2nd target (row 41, col 2880), RDA", **others[0], contrast=np.nan),
            dict(case="scene A, 3rd target (row 41, col 2980), RDA", **others[1], contrast=np.nan),
            dict(case="simulated ideal target, same RDA (processor check)", **m_sim, contrast=np.nan),
            dict(case="simulated ideal target, exact 2-D filter (check)", **m_sim_ex, contrast=np.nan),
            dict(case="scene A, exact 2-D filter (check)", **m_A_ex, contrast=np.nan)]

    # --- figure: the processing steps on scene A
    t = (np.arange(g.na) - g.col_c) / g.prf
    rr = (np.arange(g.nr) - g.row_c) * g.dr
    nfa = rd_before.shape[1]
    fa = np.fft.fftshift(np.fft.fftfreq(nfa, 1 / g.prf))
    keep = np.abs(fa) <= 300
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.6), constrained_layout=True)
    im = axs[0].imshow(db(A), aspect="auto", cmap="gray", vmin=-40, vmax=0,
                       extent=[t[0], t[-1], rr[-1], rr[0]], interpolation="antialiased")
    tt = np.linspace(-Ta / 2, Ta / 2, 400)
    axs[0].plot(tt, np.sqrt(g.R0 ** 2 + (g.V * tt) ** 2) - g.R0, "--", color=ORANGE, lw=1,
                label="nominal range history R(t) - R0")
    axs[0].set(xlabel="slow time t (s)", ylabel="slant range - R0 (m)",
               title="Range-compressed data: the scene-centre echo migrates by 4.1 m (66 samples)")
    axs[0].legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    for ax, spec, ttl in ((axs[1], rd_before, "Range-Doppler domain before RCMC"),
                          (axs[2], rd_after, "Range-Doppler domain after RCMC: the trajectory is straight")):
        S = np.fft.fftshift(spec, axes=1)[:, keep]
        ax.imshow(db(S), aspect="auto", cmap="gray", vmin=-40, vmax=0,
                  extent=[fa[keep][0], fa[keep][-1], rr[-1], rr[0]], interpolation="antialiased")
        ax.set(xlabel="Doppler frequency (Hz)", ylabel="slant range - R0 (m)", title=ttl)
    ff = np.linspace(-g.V / g.d_az, g.V / g.d_az, 400)
    axs[1].plot(ff, rcm_doppler(ff, g.V, g.R0, g.lam), "--", color=ORANGE, lw=1,
                label="RCM(fa) = R0 [1/sqrt(1-(lam fa/2V)^2) - 1]")
    axs[1].legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    fig.colorbar(im, ax=axs, shrink=0.6, label="amplitude (dB)")
    for ax, s in zip(axs, "abc"):
        letter(ax, s)
    # Methods:
    # 1. scene A range-compressed data shown in dB of the maximum, range axis referenced to the scene centre (row 70).
    # 2. The dashed curve is the nominal hyperbolic range history for V = 200 m/s, R0 = H/cos(70 deg).
    # 3. Azimuth FFT (zero-padded to 16384) gives the range-Doppler domain; only |fa| <= 300 Hz is shown.
    # 4. RCMC shifts each Doppler line by the exact RCM(fa) of the scene-centre range with a range-FFT phase ramp.
    fig.savefig(fig_dir / "rda_rcmc_steps.png")
    plt.close(fig)

    # --- figure: focused images and cuts, with and without RCMC
    r0, r1, c0, c1 = 25, 95, 2780, 3080
    ext = [(c0 - g.col_c) * dxa, (c1 - g.col_c) * dxa, (r1 - g.row_c) * g.dr, (r0 - g.row_c) * g.dr]
    ref = np.abs(imgA).max()
    fig = plt.figure(figsize=(7.2, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax3, ax4 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for ax, img, ttl in ((ax1, imgA, "With RCMC: three sharp point targets"),
                         (ax2, imgA_nr, "Without RCMC: energy smeared")):
        im = ax.imshow(db(img[r0:r1, c0:c1], ref), aspect="auto", cmap="gray", vmin=-40, vmax=0,
                       extent=ext, interpolation="nearest")
        ax.set(xlabel="azimuth x (m)", ylabel="slant range - R0 (m)", title=ttl)
    fig.colorbar(im, ax=[ax1, ax2], shrink=0.9, label="dB rel. to RCMC peak")
    up = 8                                              # band-limited interpolation of the cuts
    sl = slice(g.col_c - 64, g.col_c + 64)
    xu = (sl.start + np.arange(128 * up) / up - g.col_c) * dxa
    refu = np.abs(upsample1d(imgA[int(round(mA["row"])), sl], up)).max()
    ax3.plot(xu, db(upsample1d(imgA[int(round(mA["row"])), sl], up), refu), color=BLUE, label="with RCMC")
    ax3.plot(xu, db(upsample1d(imgA_nr[int(round(mA_nr["row"])), sl], up), refu), "--", color=ORANGE,
             label="without RCMC")
    ax3.set(xlim=(-8, 8), xlabel="azimuth x (m)", ylabel="amplitude (dB)", ylim=(-45, 2),
            title="Azimuth cut through the scene-centre target")
    ax3.legend(loc="upper right")
    rsl = slice(g.row_c - 24, g.row_c + 24)
    ru = (rsl.start + np.arange(48 * up) / up - g.row_c) * g.dr
    ax4.plot(ru, db(upsample1d(imgA[rsl, g.col_c], up), refu), color=BLUE, label="with RCMC")
    ax4.plot(ru, db(upsample1d(imgA_nr[rsl, int(round(mA_nr["col"]))], up), refu), "--", color=ORANGE,
             label="without RCMC")
    ax4.set(xlabel="slant range - R0 (m)", ylabel="amplitude (dB)", ylim=(-45, 2),
            title="Range cut through the scene-centre target")
    ax4.legend(loc="upper right")
    for ax, s in zip((ax1, ax2, ax3, ax4), "abcd"):
        letter(ax, s)
    # Methods:
    # 1. scene A focused with the range-Doppler algorithm (RCMC + azimuth matched filter for the scene-centre range).
    # 2. Same azimuth matched filter applied without RCMC.
    # 3. Both images in dB relative to the peak of the RCMC image; 300 x 70 sample window around the targets.
    # 4. Cuts through the sample-grid maximum of the scene-centre target in each image, 8x band-limited
    #    interpolation, in dB of the interpolated RCMC peak (range cut also shows the target 1.8 m nearer).
    fig.savefig(fig_dir / "rda_focus_with_without_rcmc.png")
    plt.close(fig)

    # ------------------------------------------------------------------ scenes B and C: velocity autofocus
    V_grid = np.arange(140.0, 260.1, 2.0)
    af_rows, curves = [], {}
    for name, data in (("scene B", B), ("scene C", C), ("scene A", A)):
        img_nom = rda_focus(data, g.V, g)
        V_md, hist, looks_first, looks_last = map_drift(data, g)
        V_co, c_grid, n_eval = contrast_optimisation(data, g, V_grid)
        img_af = rda_focus(data, V_md, g)
        rn, cn = centre_target_region(img_nom)
        ra, ca = centre_target_region(img_af)
        m_nom = measure_point_2d(img_nom, rn, cn, g.dr, dxa)
        m_af = measure_point_2d(img_af, ra, ca, g.dr, V_md / g.prf)
        Ka_true, Ka_nom = g.Ka(V_md), g.Ka()
        T_proc = min(g.Ta(), data.shape[1] / g.prf)
        T_sig = min(g.Ta(V_md), data.shape[1] / g.prf)
        qpe_nom = np.pi * abs(Ka_nom - Ka_true) * (T_proc / 2) ** 2
        t_edge = T_sig / 2
        res_rcm = V_md ** 2 * t_edge ** 2 / (2 * g.R0) * (1 - V_md ** 2 / g.V ** 2)
        curves[name] = dict(img_nom=img_nom, img_af=img_af, hist=hist, looks_first=looks_first,
                            looks_last=looks_last, c_grid=c_grid, V_md=V_md, V_co=V_co, m_nom=m_nom, m_af=m_af)
        af_rows.append(dict(dataset=name, V_map_drift=V_md, map_drift_iterations=len(hist) - 1,
                            V_contrast_opt=V_co, contrast_opt_evaluations=n_eval,
                            dV_map_drift=V_md - g.V, dV_contrast_opt=V_co - g.V,
                            Ka_estimated=Ka_true, Ka_nominal=Ka_nom,
                            QPE_nominal_filter_rad=qpe_nom, residual_RCM_nominal_m=res_rcm,
                            contrast_nominal=contrast(img_nom), contrast_autofocus=contrast(img_af),
                            peak_nominal=m_nom["peak"], peak_autofocus=m_af["peak"],
                            extent90_nominal_m=energy_extent(img_nom, spacing=V_md / g.prf),
                            extent90_autofocus_m=energy_extent(img_af, spacing=V_md / g.prf),
                            az_irw4_autofocus_m=m_af["az_irw4"], rg_irw4_autofocus_m=m_af["rg_irw4"],
                            az_pslr_autofocus_dB=m_af["az_pslr"],
                            az_resolution_expected_m=g.d_az / 2 * g.Ta(V_md) / T_sig))
    bias = curves["scene A"]["V_md"] - g.V          # processor bias seen on the nominal data set
    for r in af_rows:
        r["V_map_drift_bias_corrected"] = r["V_map_drift"] - bias
    # where does the small bias come from? Map Drift on noise-free simulated single targets
    for label, res in (("simulated target, 0.25 m range resolution", None),
                       ("simulated target, 2 m range resolution (narrow band)", 2.0)):
        for Vt in (200.0, 190.0):
            V_sim, h_sim, _, _ = map_drift(simulate_point_target(g, Vt, range_res=res), g)
            af_rows.append(dict(dataset=f"{label}, true V = {Vt:.0f}", V_map_drift=V_sim,
                                map_drift_iterations=len(h_sim) - 1, dV_map_drift=V_sim - Vt))

    # --- figures: nominal vs autofocused image for scenes B and C
    for fname, name in (("autofocus_scene_B.png", "scene B"),
                        ("autofocus_scene_C.png", "scene C")):
        cv = curves[name]
        V_af = cv["V_md"]
        ref = np.abs(cv["img_af"]).max()
        c0, c1 = g.col_c - 300, g.col_c + 301
        fig = plt.figure(figsize=(7.2, 5.6), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
        for ax, img, V_axis, ttl in ((axa, cv["img_nom"], g.V, f"Nominal V = {g.V:.0f} m/s: defocused"),
                                     (axb, cv["img_af"], V_af, f"Autofocused V = {V_af:.2f} m/s: refocused")):
            xs = V_axis / g.prf
            im = ax.imshow(db(img[15:125, c0:c1], ref), aspect="auto", cmap="gray", vmin=-40, vmax=0,
                           extent=[(c0 - g.col_c) * xs, (c1 - g.col_c) * xs, (125 - g.row_c) * g.dr,
                                   (15 - g.row_c) * g.dr], interpolation="nearest")
            ax.set(xlabel="azimuth x (m)", ylabel="slant range - R0 (m)", title=ttl)
        fig.colorbar(im, ax=[axa, axb], shrink=0.9, label="dB rel. to autofocused peak")
        for img, V_axis, col, ls, lab in ((cv["img_nom"], g.V, ORANGE, "--", "nominal V"),
                                         (cv["img_af"], V_af, BLUE, "-", "autofocused V")):
            xs = (np.arange(g.na) - g.col_c) * V_axis / g.prf
            proj_az = np.abs(img[50:90]).max(0)
            proj_rg = np.abs(img[:, g.col_c - 400:g.col_c + 401]).max(1)
            axc.plot(xs, db(proj_az, ref), ls, color=col, lw=1, label=lab)
            axd.plot(rr, db(proj_rg, ref), ls, color=col, lw=1, label=lab)
        axc.set(xlim=(-60, 60), ylim=(-45, 2), xlabel="azimuth x (m)", ylabel="amplitude (dB)",
                title="Azimuth profile of the scene-centre target")
        axd.set(ylim=(-45, 2), xlabel="slant range - R0 (m)", ylabel="amplitude (dB)",
                title="Range profile (max over |x| < 80 m)")
        axc.legend(loc="upper right")
        axd.legend(loc="upper left")
        for ax, s in zip((axa, axb, axc, axd), "abcd"):
            letter(ax, s)
        # Methods:
        # 1. Range-Doppler focusing with RCMC and azimuth filter built for V = 200 m/s (nominal) and for the
        #    Map-Drift estimate of V (autofocused); azimuth axis scaled with the velocity used.
        # 2. Images in dB relative to the autofocused peak; window of 601 azimuth samples x 110 range samples.
        # 3. Azimuth profile = maximum over range rows 50-89 (scene-centre target); range profile = maximum
        #    over 801 azimuth samples around the scene centre.
        fig.savefig(fig_dir / fname)
        plt.close(fig)

    # --- figure: autofocus diagnostics
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8), layout="constrained")
    for ax, name, lim in ((axs[0, 0], "scene B", 40), (axs[0, 1], "scene C", 110)):
        cv = curves[name]
        for looks, ls, lw, tag in ((cv["looks_first"], "-", 1.0, "1st iteration"),
                                   (cv["looks_last"], ":", 1.4, "converged")):
            F1, F2, f = looks
            nrm = max(F1.max(), F2.max())
            ax.plot(f, F1 / nrm, ls, color=BLUE, lw=lw, label=f"look 1 (t < 0), {tag}")
            ax.plot(f, F2 / nrm, ls, color=ORANGE, lw=lw, label=f"look 2 (t > 0), {tag}")
        ax.set(xlim=(-lim, lim), ylim=(0, 1.05), xlabel="frequency after dechirping (Hz)",
               ylabel="normalised |look spectrum|", title=f"Map Drift, {name}: looks drift by dKa T/2")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=7)
    ax = axs[1, 0]
    markers = {"scene A": "o", "scene B": "s", "scene C": "^"}
    colours = {"scene A": GREY, "scene B": BLUE, "scene C": ORANGE}
    for name in ("scene A", "scene B", "scene C"):
        h = curves[name]["hist"]
        ax.plot(np.arange(len(h)), h, marker=markers[name], ms=4, color=colours[name], label=name)
    ax.set(xlabel="Map Drift iteration", ylabel="velocity estimate (m/s)",
           title="Map Drift converges in 5-6 iterations")
    ax.legend(loc="center right")
    ax = axs[1, 1]
    for name in ("scene A", "scene B", "scene C"):
        cg = curves[name]["c_grid"]
        ax.plot(V_grid, cg / cg.max(), marker=markers[name], ms=3, color=colours[name], lw=1, label=name)
        ax.axvline(curves[name]["V_md"], color=colours[name], lw=0.8, ls=":")
    ax.set(xlabel="trial velocity (m/s)", ylabel="normalised image contrast",
           title="Contrast Optimisation: one sharp maximum per data set")
    ax.legend(loc="upper right")
    for ax, s in zip(axs.flat, "abcd"):
        letter(ax, s)
    # Methods:
    # 1. Map Drift: RCMC + dechirp with the current velocity, two half-aperture looks, FFT, |.| summed over
    #    range bins; the cross-correlation peak gives the focus-parameter error; iterate until |dV| < 1e-4 m/s.
    # 2. Panels a-b: look spectra at the first iteration (solid) and at convergence (dotted), each pair
    #    normalised to its own maximum.
    # 3. Contrast Optimisation: full RDA for each trial velocity (2 m/s grid), contrast = std(I)/mean(I);
    #    dotted vertical lines mark the Map-Drift estimates.
    fig.savefig(fig_dir / "autofocus_diagnostics.png")
    plt.close(fig)

    # ------------------------------------------------------------------ tables
    import csv

    def write_csv(path, rows_):
        keys = list(dict.fromkeys(k for r in rows_ for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            for r in rows_:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    for r in rows:
        r.pop("row", None)
        r.pop("col", None)
    write_csv(res_dir / "rda_point_target_metrics.csv", rows)
    write_csv(res_dir / "velocity_autofocus.csv", af_rows)
    (res_dir / "rda_geometry.json").write_text(json.dumps({k: float(v) for k, v in geom.items()}, indent=2))
    print(json.dumps(geom, indent=1))
    for r in rows:
        print(r["case"], {k: round(v, 4) for k, v in r.items() if k != "case"})
    for r in af_rows:
        print({k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=ROOT / "data")
    main(ap.parse_args().data)

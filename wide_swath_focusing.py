"""Wide-swath stripmap focusing (zero squint): matched filtering, weighting, depth of focus, autofocus.

The data are range compressed and range-migration corrected: every range cell
holds the azimuth chirps of the scatterers at that slant range.

1. phase history of the near- and far-range scatterers vs the parabolic approximation
2. per-range-cell matched filter (maximum azimuth resolution)
3. Hamming-weighted filter: 4-dB resolution and PSLR vs unweighted
4. single near-range filter applied everywhere: quadratic phase error (QPE) vs range cell
5. measured vs theoretical 4-dB width and peak loss for three range cells
6. grouping of range cells for QPE thresholds pi/4 and pi/8
7. autofocus (Phase Difference + range model), image contrast before/after

Usage:  python wide_swath_focusing.py [--data DATA_DIR]
Expects swath.mat in DATA_DIR (default ./data).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sar_utils import contrast, curve_metrics, cut_metrics, db, load_raw, maxpool_abs, upsample1d

ROOT = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B6B6B"
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.titlelocation": "left",
})

# ----------------------------------------------------------------------------- geometry
H, THETA, LAM, D_AZ, V, PRF, DR = 12.5e3, np.deg2rad(70.0), 0.03, 1.0, 200.0, 1000.0, 3.0
R_CENTRE = H / np.cos(THETA)
NFFT = 16384


def letter(ax, s):
    ax.text(-0.09, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


class Scene:
    def __init__(self, data):
        self.data = data
        self.nr, self.na = data.shape
        self.row_c = self.nr // 2                           # 0-based row of R_CENTRE (N/2, verified on the phase)
        self.R = R_CENTRE + (np.arange(self.nr) - self.row_c) * DR
        self.Ta = self.R * LAM / (D_AZ * V)
        self.Ka = 2 * V ** 2 / (LAM * self.R)
        self.t = (np.arange(self.na) - (self.na - 1) / 2) / PRF
        self.spec = np.fft.fft(data, n=NFFT, axis=1)
        k = np.arange(NFFT)
        self.tk = np.where(k < NFFT // 2, k, k - NFFT) / PRF

    def filter(self, Ka, Ta, window=None):
        """Azimuth compression filter conj(FFT(h)) for a parabolic chirp of rate Ka over Ta.

        Normalised by the window sum so that a unit point target focuses to peak 1."""
        sup = np.abs(self.tk) <= Ta / 2
        w = np.zeros(NFFT)
        w[sup] = 0.54 + 0.46 * np.cos(2 * np.pi * self.tk[sup] / Ta) if window == "hamming" else 1.0
        h = w * np.exp(-1j * np.pi * Ka * self.tk ** 2)
        return np.conj(np.fft.fft(h)) / w.sum()

    def focus(self, Ka_rows, Ta_rows, window=None):
        out = np.empty((self.nr, self.na), complex)
        for n in range(self.nr):
            out[n] = np.fft.ifft(self.spec[n] * self.filter(Ka_rows[n], Ta_rows[n], window))[:self.na]
        return out

    def focus_groups(self, groups):
        out = np.empty((self.nr, self.na), complex)
        for ns, ne, Kref, Tref in groups:
            out[ns:ne + 1] = np.fft.ifft(self.spec[ns:ne + 1] * self.filter(Kref, Tref)[None, :],
                                         axis=1)[:, :self.na]
        return out


def measure_row(img, n, spacing=V / PRF, os=32):
    """Azimuth impulse-response metrics of the strongest response in range cell n."""
    x = img[n]
    c = int(np.argmax(np.abs(x)))
    y = np.abs(upsample1d(x[c - 64:c + 64], os))
    cf = c - 64 + np.argmax(y) / os
    fa = np.fft.fftfreq(len(x))
    xs = np.fft.ifft(np.fft.fft(x) * np.exp(1j * 2 * np.pi * fa * (cf - round(cf))))
    m = cut_metrics(xs, int(round(cf)), spacing, os)
    m["position"] = cf
    return m


def scatterer_rows(scene, noise_power):
    """Range cells whose azimuth energy is well above the noise (a scatterer is present)."""
    e = (np.abs(scene.data) ** 2).sum(1) / (noise_power * scene.na)
    return np.nonzero(e > 2)[0], e


def aperture_span(scene, n, thr=0.5):
    m = np.convolve(np.abs(scene.data[n]) > thr, np.ones(51) / 51, "same") > 0.5
    nz = np.nonzero(m)[0]
    return np.arange(nz.min(), nz.max() + 1)


def theory_mismatch(Kn, Tn, Kf, Tf, fs=20000.0):
    """Analytical-model response |(1/Tf) int s(t) h*(t - tau) dt| for a chirp of rate Kn and
    length Tn compressed by a filter of rate Kf and length Tf (dense sampling, FFT correlation)."""
    ts = np.arange(-Tn / 2, Tn / 2, 1 / fs)
    tf = np.arange(-Tf / 2, Tf / 2, 1 / fs)
    s = np.exp(-1j * np.pi * Kn * ts ** 2)
    h = np.exp(-1j * np.pi * Kf * tf ** 2)
    n = 1 << int(np.ceil(np.log2(len(s) + len(h) - 1)))
    y = np.fft.ifft(np.fft.fft(s, n) * np.conj(np.fft.fft(h, n)))
    lags = np.arange(n)
    lags = np.where(lags < n // 2, lags, lags - n)
    tau = lags / fs + (ts[0] - tf[0])
    o = np.argsort(tau)
    return tau[o], np.abs(y[o]) / len(h)


def theory_window(window, n=4001, os=256):
    """4-dB width (in units of 1/(Ka T)) and PSLR of an aperture weighting, no phase error."""
    w = np.ones(n) if window is None else np.hamming(n)
    nf = n * os
    p = np.abs(np.fft.fftshift(np.fft.fft(w, nf))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(nf, 1 / n))
    m = curve_metrics(f, np.sqrt(p))
    k0 = int(np.argmax(p))
    yn = p / p[k0]
    i = k0
    while yn[i - 1] < yn[i]:
        i -= 1
    j = k0
    while yn[j + 1] < yn[j]:
        j += 1
    m["pslr"] = float(10 * np.log10(max(yn[:i].max(), yn[j + 1:].max())))
    return m


def make_groups(scene, thr):
    """Greedy grouping from near range: the group reference rate is the mid value of the
    group's rates, and a cell joins while the QPE at the reference aperture edge stays <= thr."""
    groups, ns = [], 0
    K = scene.Ka
    while ns < scene.nr:
        ne = ns
        while ne + 1 < scene.nr:
            Kref = (K[ns] + K[ne + 1]) / 2
            Tref = 2 * V ** 2 / (LAM * Kref) * LAM / (D_AZ * V)
            if np.pi * (K[ns] - K[ne + 1]) / 2 * (Tref / 2) ** 2 <= thr:
                ne += 1
            else:
                break
        Kref = (K[ns] + K[ne]) / 2
        Tref = 2 * V ** 2 / (LAM * Kref) * LAM / (D_AZ * V)
        groups.append((ns, ne, Kref, Tref))
        ns = ne + 1
    return groups


def phase_difference(scene, K_ref, nfft=1 << 17):
    """Phase Difference autofocus, one estimate per range cell.

    Each range line is dechirped with the current rate K_ref, the product
    s(t - T/4) s*(t + T/4) is formed over the whole record and its FFT peak
    gives the residual rate: tone frequency = dK * (lag), independent of the
    along-track position of the scatterers."""
    K_est = np.full(scene.nr, np.nan)
    quality = np.zeros(scene.nr)
    for n in range(scene.nr):
        L = int(round(scene.Ta[n] / 4 * PRF))
        sd = scene.data[n] * np.exp(1j * np.pi * K_ref[n] * scene.t ** 2)
        prod = sd[:-2 * L] * np.conj(sd[2 * L:])
        S = np.abs(np.fft.fft(prod, nfft)) ** 2
        k = int(np.argmax(S))
        km, kp = (k - 1) % nfft, (k + 1) % nfft
        kf = k + 0.5 * (S[km] - S[kp]) / (S[km] - 2 * S[k] + S[kp])
        f = (kf if kf < nfft / 2 else kf - nfft) * PRF / nfft
        K_est[n] = K_ref[n] + f / (2 * L / PRF)
        quality[n] = S[k] / np.median(S)
    return K_est, quality


def fit_inverse_rate(K_est, good, nr):
    """Robust (Huber-weighted) fit of 1/Ka = a + b n, the range dependence Ka = 2V^2/(lam R)."""
    n = np.nonzero(good)[0]
    y = 1 / K_est[good]
    A = np.vstack([np.ones(len(n)), n]).T
    w = np.ones(len(n))
    for _ in range(5):
        coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        r = y - A @ coef
        s = 1.4826 * np.median(np.abs(r)) + 1e-15
        w = np.minimum(1, 1.5 * s / np.maximum(np.abs(r), 1e-15))
    return coef, 1 / (coef[0] + coef[1] * np.arange(nr)), w


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def main(data_dir: pathlib.Path):
    fig_dir, res_dir = ROOT / "figures", ROOT / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)
    sc = Scene(load_raw(data_dir / "swath.mat"))
    summary = {}

    # noise power from range cells without scatterers
    e_rows = (np.abs(sc.data) ** 2).mean(1)
    noise_power = float(np.median(e_rows))
    rows_t, e_ratio = scatterer_rows(sc, noise_power)
    summary["noise_power_per_sample"] = noise_power
    summary["scatterer_rows"] = rows_t.tolist()
    summary["near_range_m"], summary["far_range_m"] = float(sc.R[0]), float(sc.R[-1])
    summary["Ta_near_s"], summary["Ta_far_s"] = float(sc.Ta[0]), float(sc.Ta[-1])
    summary["Ka_near"], summary["Ka_far"] = float(sc.Ka[0]), float(sc.Ka[-1])

    # ============================================================ phase vs parabolic approximation
    phase = {}
    for n in (0, sc.nr - 1):
        cc = aperture_span(sc, n)
        tt = (cc - (cc[0] + cc[-1]) / 2) / PRF
        ph = np.unwrap(np.angle(sc.data[n, cc]))
        R = sc.R[n]
        par = -4 * np.pi / LAM * (R + V ** 2 * tt ** 2 / (2 * R))
        hyp = -4 * np.pi / LAM * np.sqrt(R ** 2 + (V * tt) ** 2)
        w0 = np.abs(tt) < 0.05
        off = np.angle(np.mean(np.exp(1j * (ph[w0] - par[w0]))))
        diff = ph - par - off
        diff -= 2 * np.pi * np.round(diff[w0].mean() / (2 * np.pi))
        smooth = np.convolve(diff, np.ones(101) / 101, "same")
        approx_err = (hyp - hyp[np.argmin(np.abs(tt))]) - (par - par[np.argmin(np.abs(tt))])
        poly = np.polyfit(tt, diff, 4)
        exceed = np.nonzero(np.abs(diff) > np.pi / 4)[0]
        tdense = np.linspace(0, 6, 60001)
        trend = np.polyval([poly[0], 0, poly[2], 0, 0], tdense)
        cross_trend = tdense[np.argmax(np.abs(trend) > np.pi / 4)] if np.any(np.abs(trend) > np.pi / 4) else None
        phase[n] = dict(tt=tt, ph=ph, par=par + off, diff=diff, smooth=smooth, approx_err=approx_err)
        summary[f"phase_row{n}"] = dict(
            R_m=float(R), half_aperture_s=float(tt.max()),
            parabolic_error_at_edge_model_rad=float(np.abs(approx_err).max()),
            max_abs_diff_raw_rad=float(np.abs(diff).max()),
            max_abs_diff_smoothed_rad=float(np.abs(smooth[50:-50]).max()),
            first_t_raw_diff_exceeds_pi4_s=(float(tt[exceed[np.argmin(np.abs(tt[exceed]))]]) if len(exceed) else None),
            samples_raw_diff_exceeding_pi4=int(len(exceed)),
            diff_poly4=[float(p) for p in poly],
            quartic_coeff_theory=float(4 * np.pi / LAM * V ** 4 / (8 * R ** 3)),
            extra_Ka_from_quadratic_term=float(-poly[2] / np.pi),
            trend_crosses_pi4_at_s=None if cross_trend is None else float(cross_trend),
            model_crosses_pi4_at_s=float((LAM * R ** 3 / (2 * V ** 4)) ** 0.25),
            residual_std_rad=float(np.std(diff - np.polyval(poly, tt))))

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)
    for col, n, lab in ((0, 0, "near range (cell 0)"), (1, sc.nr - 1, f"far range (cell {sc.nr - 1})")):
        p = phase[n]
        ax = axs[0, col]
        i0 = np.argmin(np.abs(p["tt"]))
        ax.plot(p["tt"], p["ph"] - p["ph"][i0], color=GREY, lw=2.5, label="phase extracted from data")
        ax.plot(p["tt"], p["par"] - p["par"][i0], "--", color=ORANGE, lw=1, label="parabolic approximation")
        ax.set(xlabel="slow time t (s)", ylabel="phase - phase(t = 0) (rad)",
               title=f"Phase history, {lab}")
        ax.legend(loc="lower center")
        ax = axs[1, col]
        ax.plot(p["tt"], p["diff"], color=GREY, lw=0.4, alpha=0.6, label="data - parabola (raw)")
        ax.plot(p["tt"][50:-50], p["smooth"][50:-50], color=BLUE, lw=1.5, label="data - parabola (0.1 s mean)")
        ax.plot(p["tt"], p["approx_err"], "--", color=ORANGE, lw=1.2,
                label="exact hyperbola - parabola (model)")
        for s in (1, -1):
            ax.axhline(s * np.pi / 4, color="k", lw=0.8, ls=":")
        ax.text(p["tt"][0], np.pi / 4 + 0.05, "+pi/4", fontsize=7)
        ax.text(p["tt"][0], -np.pi / 4 - 0.17, "-pi/4", fontsize=7)
        ax.set(ylim=(-1.7, 1.1), xlabel="slow time t (s)", ylabel="phase difference (rad)",
               title="Difference stays inside +-pi/4 over the aperture")
        ax.legend(loc="lower center", fontsize=7, ncol=1)
    for ax, s in zip(axs.flat, "abcd"):
        letter(ax, s)
    # Methods:
    # 1. Unwrapped phase of the range cell over the scatterer's synthetic aperture (samples above 0.5 amplitude).
    # 2. Parabolic approximation -4pi/lam (R + V^2 t^2 / 2R) with nominal R, V; constant phase aligned at t = 0.
    # 3. Raw difference (thin), 101-sample running mean (thick), and the noise-free model error of the
    #    parabolic approximation with respect to the exact hyperbola (dashed).
    fig.savefig(fig_dir / "swath_phase_parabolic.png")
    plt.close(fig)

    # ============================================================ per-cell matched filter
    t0 = time.perf_counter()
    img_b = sc.focus(sc.Ka, sc.Ta)
    time_b = time.perf_counter() - t0
    # ============================================================ Hamming
    img_h = sc.focus(sc.Ka, sc.Ta, window="hamming")
    th_rect, th_ham = theory_window(None), theory_window("hamming")
    bw_m = D_AZ / 2                          # V/(Ka Ta) in metres = d/2
    rows_bc = []
    single = [n for n in rows_t if n in (0, 2, 98, 249, 299, 399, 449, 499)]
    for n in single:
        mb, mh = measure_row(img_b, n), measure_row(img_h, n)
        rows_bc.append(dict(range_cell=int(n), R_m=sc.R[n], peak_rect=mb["peak"], irw4_rect_m=mb["irw4"],
                            pslr_rect_dB=mb["pslr"], islr_rect_dB=mb["islr"], peak_hamming=mh["peak"],
                            irw4_hamming_m=mh["irw4"], pslr_hamming_dB=mh["pslr"], islr_hamming_dB=mh["islr"]))
    rows_bc.append(dict(range_cell="theory", R_m=np.nan, peak_rect=1.0, irw4_rect_m=th_rect["irw4"] * bw_m,
                        pslr_rect_dB=th_rect["pslr"], islr_rect_dB=np.nan, peak_hamming=1.0,
                        irw4_hamming_m=th_ham["irw4"] * bw_m, pslr_hamming_dB=th_ham["pslr"],
                        islr_hamming_dB=np.nan))
    write_csv(res_dir / "swath_matched_vs_hamming.csv", rows_bc)

    xa = (np.arange(sc.na) - (sc.na - 1) / 2) * V / PRF
    cw0, cw1 = int(np.searchsorted(xa, -150)), int(np.searchsorted(xa, 150))   # display window |x| < 150 m

    def overview(ax, img, ref):
        """Max-pooled (2 range cells x 2 azimuth samples) dB display of the central 300 m."""
        pooled = maxpool_abs(img[:, cw0:cw1], 2, 2)
        return ax.imshow(20 * np.log10(np.maximum(pooled, 1e-12) / ref), aspect="auto", cmap="gray",
                         vmin=-50, vmax=0, interpolation="nearest",
                         extent=[xa[cw0], xa[cw1 - 1], sc.nr - 0.5, -0.5])

    fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    im = overview(ax, img_b, np.abs(img_b).max())
    ax.set(xlabel="azimuth x (m)", ylabel="range cell",
           title="Per-cell matched filter: 25 range cells hold point scatterers (|x| < 150 m shown)")
    fig.colorbar(im, ax=ax, label="dB", shrink=0.9)
    letter(ax, "a")
    for k, (r0, r1, c0, c1, ttl) in enumerate(((145, 158, 3900, 4700, "Cells 145-157: five targets 10 m apart"),
                                                (490, 500, 4000, 4400, "Cells 490-499: far-range cluster"))):
        ax = fig.add_subplot(gs[1, k])
        ax.imshow(db(img_b[r0:r1, c0:c1], np.abs(img_b).max()), aspect="auto", cmap="gray", vmin=-50,
                  vmax=0, interpolation="nearest", extent=[xa[c0], xa[c1 - 1], r1 - 0.5, r0 - 0.5])
        ax.set(xlabel="azimuth x (m)", ylabel="range cell", title=ttl)
        letter(ax, "bc"[k])
    n_cut = 249
    pos = measure_row(img_b, n_cut)["position"]
    for k, (half, ttl) in enumerate(((3, "Range cell 249: mainlobe"), (40, "Range cell 249: sidelobes"))):
        ax = fig.add_subplot(gs[2, k])
        c = int(round(pos))
        sl = slice(c - int(half / 0.2) - 8, c + int(half / 0.2) + 9)
        ref_u = np.abs(upsample1d(img_b[n_cut, sl], 8)).max()
        for img, col, ls, lab in ((img_b, BLUE, "-", "unweighted"), (img_h, ORANGE, "--", "Hamming")):
            y = upsample1d(img[n_cut, sl], 8)
            xu = (sl.start + np.arange(len(y)) / 8 - pos) * V / PRF
            ax.plot(xu, db(y, ref_u), ls, color=col, lw=1, label=lab)
        ax.axhline(-4, color="k", lw=0.6, ls=":")
        ax.set(xlim=(-half, half), ylim=(-70 if half > 10 else -30, 2),
               xlabel="azimuth offset from target (m)", ylabel="amplitude (dB)", title=ttl)
        ax.legend(loc="upper right")
        letter(ax, "de"[k])
    # Methods:
    # 1. Each range cell compressed with its own parabolic azimuth chirp (Ka = 2V^2/(lam R), length Ta = R lam/(d V)),
    #    nominal geometry; frequency-domain correlation with 16384-point FFTs.
    # 2. Images in dB of the image maximum; panel a shows |x| < 150 m, max-pooled over 2 x 2 samples for display.
    # 3. Panels d-e: range cell 249, unweighted vs Hamming-weighted filter (both normalised to unit peak for a
    #    unit target), band-limited 8x interpolation; dotted line at -4 dB.
    fig.savefig(fig_dir / "swath_matched_hamming.png")
    plt.close(fig)

    # ============================================================ near-range filter everywhere
    K0, T0 = sc.Ka[0], sc.Ta[0]
    img_d = sc.focus(np.full(sc.nr, K0), np.full(sc.nr, T0))
    qpe_d = np.pi * np.abs(K0 - sc.Ka) * (T0 / 2) ** 2
    n_pi2 = int(np.argmax(qpe_d > np.pi / 2))
    qpe_own = np.pi * np.abs(K0 - sc.Ka) * (sc.Ta / 2) ** 2
    summary["nearfilter_first_cell_QPE_gt_pi2"] = n_pi2
    summary["nearfilter_first_cell_QPE_gt_pi2_R_m"] = float(sc.R[n_pi2])
    summary["nearfilter_QPE_cell_before_after"] = [float(qpe_d[n_pi2 - 1]), float(qpe_d[n_pi2])]
    summary["nearfilter_first_cell_QPE_gt_pi2_own_aperture"] = int(np.argmax(qpe_own > np.pi / 2))
    summary["nearfilter_QPE_far_edge_rad"] = float(qpe_d[-1])

    # ============================================================ three range cells vs theory
    rows_e = []
    curves_e = {}
    for n in (2, 98, 499):
        md, mb = measure_row(img_d, n), measure_row(img_b, n)
        tau, y = theory_mismatch(sc.Ka[n], sc.Ta[n], K0, T0)
        th = curve_metrics(tau * V, y)
        curves_e[n] = (tau, y, md)
        rows_e.append(dict(range_cell=n, R_m=sc.R[n], dKa_Hz_per_s=K0 - sc.Ka[n], QPE_edge_rad=qpe_d[n],
                           QPE_over_pi=qpe_d[n] / np.pi,
                           irw4_measured_m=md["irw4"], irw4_theory_m=th["irw4"],
                           peak_loss_measured_dB=20 * np.log10(md["peak"]),
                           peak_loss_theory_dB=20 * np.log10(th["peak"]),
                           peak_loss_vs_matched_dB=20 * np.log10(md["peak"] / mb["peak"]),
                           irw4_matched_m=mb["irw4"]))
    write_csv(res_dir / "swath_nearfilter_vs_theory.csv", rows_e)

    fig = plt.figure(figsize=(7.2, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1, 1])
    ax = fig.add_subplot(gs[0, :2])
    im = overview(ax, img_d, np.abs(img_b).max())
    ax.set(xlabel="azimuth x (m)", ylabel="range cell", title="Near-range filter everywhere: defocus grows with range")
    fig.colorbar(im, ax=ax, label="dB rel. to matched-filter peak", shrink=0.9)
    letter(ax, "a")
    ax = fig.add_subplot(gs[0, 2])
    ax.semilogy(np.arange(sc.nr), qpe_d, color=BLUE, lw=1.2)
    ax.axhline(np.pi / 2, color=ORANGE, ls="--", lw=1)
    ax.axvline(n_pi2, color=GREY, ls=":", lw=1)
    ax.text(n_pi2 + 8, 0.25, f"cell {n_pi2}\n(R = {sc.R[n_pi2] / 1e3:.3f} km)", fontsize=7)
    ax.text(300, np.pi / 2 * 1.3, "pi/2", color=ORANGE, fontsize=7)
    ax.set(ylim=(0.02, 200), xlabel="range cell", ylabel="QPE at aperture edge (rad)",
           title="Max QPE vs range cell")
    letter(ax, "b")
    for k, n in enumerate((2, 98, 499)):
        ax = fig.add_subplot(gs[1:, k])
        tau, y, md = curves_e[n]
        pos_b = measure_row(img_b, n)["position"]          # true along-track position of the target
        c = int(round(pos_b))
        half = {2: 4, 98: 15, 499: 45}[n]
        sl = slice(c - int(half / 0.2) - 8, c + int(half / 0.2) + 9)
        xu = (sl.start + np.arange((sl.stop - sl.start) * 8) / 8 - pos_b) * V / PRF
        ax.plot(xu, np.abs(upsample1d(img_d[n, sl], 8)), color=GREY, lw=2.2, label="measured, near-range filter")
        ax.plot(tau * V, y, "--", color=ORANGE, lw=1, label="theory, chirp-rate mismatch")
        ax.plot(xu, np.abs(upsample1d(img_b[n, sl], 8)), ":", color=BLUE, lw=1, label="own matched filter")
        ax.set(xlim=(-half, half), ylim=(0, 1.05), xlabel="azimuth offset from target (m)",
               ylabel="amplitude (linear)", title=f"Cell {n}: QPE = {qpe_d[n] / np.pi:.2f} pi")
        if k == 2:
            ax.legend(loc="upper left", fontsize=7)
        letter(ax, "cde"[k])
    # Methods:
    # 1. Every range cell compressed with the filter of range cell 0 (Ka0 = 2V^2/(lam R0), length Ta0).
    # 2. QPE at the edge of the processed aperture = pi |Ka0 - Ka(n)| (Ta0/2)^2; dotted line: first cell above pi/2.
    # 3. Panels c-e: measured responses (8x band-limited interpolation) vs the analytical response of a chirp of
    #    rate Ka(n), length Ta(n) correlated with the near-range filter; x measured from the target position
    #    given by the per-cell matched-filter image.
    fig.savefig(fig_dir / "swath_depth_of_focus.png")
    plt.close(fig)

    # ============================================================ grouping
    rows_f, imgs_f, qpe_f = [], {}, {}
    for label, thr in (("pi/4", np.pi / 4), ("pi/8", np.pi / 8)):
        groups = make_groups(sc, thr)
        t0 = time.perf_counter()
        img = sc.focus_groups(groups)
        t_run = time.perf_counter() - t0
        q = np.empty(sc.nr)
        for ns, ne, Kref, Tref in groups:
            q[ns:ne + 1] = np.pi * np.abs(sc.Ka[ns:ne + 1] - Kref) * (Tref / 2) ** 2
        imgs_f[label], qpe_f[label] = img, q
        sizes = [ne - ns + 1 for ns, ne, _, _ in groups]
        peaks = [measure_row(img, n)["peak"] / measure_row(img_b, n)["peak"] for n in single]
        rows_f.append(dict(threshold=label, n_groups=len(groups), cells_per_group_typical=int(np.median(sizes)),
                           max_QPE_rad=q.max(), filters_computed=len(groups), runtime_s=t_run,
                           contrast=contrast(img), worst_peak_loss_vs_b_dB=20 * np.log10(min(peaks)),
                           mean_peak_change_vs_b_dB=float(np.mean(20 * np.log10(peaks)))))
    rows_f.insert(0, dict(threshold="per-cell matched filter", n_groups=sc.nr, cells_per_group_typical=1, max_QPE_rad=0.0,
                          filters_computed=sc.nr, runtime_s=time_b, contrast=contrast(img_b),
                          worst_peak_loss_vs_b_dB=0.0, mean_peak_change_vs_b_dB=0.0))
    rows_f.append(dict(threshold="single near-range filter", n_groups=1, cells_per_group_typical=sc.nr,
                       max_QPE_rad=qpe_d.max(), filters_computed=1, runtime_s=np.nan, contrast=contrast(img_d),
                       worst_peak_loss_vs_b_dB=min(20 * np.log10(measure_row(img_d, n)["peak"] /
                                                                 measure_row(img_b, n)["peak"]) for n in single),
                       mean_peak_change_vs_b_dB=np.nan))
    write_csv(res_dir / "swath_filter_grouping.csv", rows_f)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    ax = axs[0]
    ax.plot(np.arange(sc.nr), qpe_f["pi/4"], color=BLUE, lw=1, label="groups for pi/4 (42 filters)")
    ax.plot(np.arange(sc.nr), qpe_f["pi/8"], color=ORANGE, lw=1, label="groups for pi/8 (84 filters)")
    ax.axhline(np.pi / 4, color=BLUE, ls=":", lw=0.8)
    ax.axhline(np.pi / 8, color=ORANGE, ls=":", lw=0.8)
    ax.set(xlim=(0, 120), ylim=(0, 1.0), xlabel="range cell", ylabel="QPE at aperture edge (rad)",
           title="Saw-tooth QPE inside the groups (first 120 cells)")
    ax.legend(loc="upper right", fontsize=7)
    ax = axs[1]
    labels = ["per-cell filters", "pi/8 groups", "pi/4 groups"]
    imgs = [img_b, imgs_f["pi/8"], imgs_f["pi/4"]]
    marks = ["o", "s", "^"]
    cols = [GREY, ORANGE, BLUE]
    for lab, img, mk, col in zip(labels, imgs, marks, cols):
        ax.plot(single, [20 * np.log10(measure_row(img, n)["peak"]) for n in single], mk, color=col, ms=4,
                label=lab, mfc="none" if mk == "o" else col)
    ax.set(xlabel="range cell of the target", ylabel="target peak (dB, unit target = 0)",
           title="Peak of isolated targets")
    ax.legend(loc="lower left", fontsize=7)
    for ax, s in zip(axs, "ab"):
        letter(ax, s)
    # Methods:
    # 1. Greedy grouping from near range; the group filter uses the mid value of the group's chirp rates and its
    #    aperture length; a cell joins while pi |Ka(n) - Ka_ref| (T_ref/2)^2 stays below the threshold.
    # 2. Panel b: peak amplitude of the isolated targets (range cells 0, 2, 98, 249, 299, 399, 449, 499) after
    #    per-cell, pi/8-grouped and pi/4-grouped compression; band-limited interpolation of the azimuth cut.
    fig.savefig(fig_dir / "swath_filter_grouping.png")
    plt.close(fig)

    # ============================================================ autofocus
    K_start = np.full(sc.nr, K0)
    K_est1, q1 = phase_difference(sc, K_start)
    good1 = q1 > 1e3
    coef1, K_fit1, _ = fit_inverse_rate(K_est1, good1, sc.nr)
    K_est2, q2 = phase_difference(sc, K_fit1)
    good2 = q2 > 1e3
    coef2, K_fit2, w2 = fit_inverse_rate(K_est2, good2, sc.nr)
    img_g = sc.focus(K_fit2, sc.Ta)
    img_gh = sc.focus(K_fit2, sc.Ta, window="hamming")
    b = coef2[1]
    # rate of the best-fitting parabola to the exact hyperbolic phase over each aperture:
    # the quartic term (4pi/lam) V^4 t^4 / (8 R^3) lowers the effective rate by (4/lam) V^4/(8R^3) (5/7) (Ta/2)^2
    k_eff = sc.Ka - (4 / LAM) * V ** 4 / (8 * sc.R ** 3) * (5 / 7) * (sc.Ta / 2) ** 2
    summary["autofocus_expected_Keff_minus_Knominal_near"] = float(k_eff[0] - sc.Ka[0])
    summary["autofocus_reliable_cells"] = int(good1.sum())
    summary["autofocus_quality_min_reliable"] = float(q1[good1].min())
    summary["autofocus_quality_max_rejected"] = float(q1[~good1].max())
    summary["autofocus_Kfit_minus_Knominal_near"] = float(K_fit2[0] - sc.Ka[0])
    summary["autofocus_Kfit_minus_Knominal_far"] = float(K_fit2[-1] - sc.Ka[-1])
    summary["autofocus_iteration_change_max"] = float(np.abs(K_fit2 - K_fit1).max())
    summary["autofocus_equiv_range_offset_m_at_fixed_V"] = float(coef2[0] * 2 * V ** 2 / LAM - sc.R[0])
    summary["autofocus_equiv_cell_spacing_m_at_fixed_V"] = float(b * 2 * V ** 2 / LAM)
    summary["autofocus_equiv_velocity_m_s_at_fixed_R"] = float(np.sqrt(np.mean(K_fit2 / sc.Ka)) * V)
    per_row_c = lambda img: np.array([contrast(img[n]) for n in range(sc.nr)])
    rows_g = []
    for lab, img in (("near-range filter, before autofocus", img_d),
                     ("after Phase-Difference autofocus", img_g),
                     ("nominal per-cell matched filter", img_b),
                     ("pi/8 groups", imgs_f["pi/8"]), ("pi/4 groups", imgs_f["pi/4"]),
                     ("nominal Hamming", img_h), ("autofocus + Hamming", img_gh)):
        pk = [measure_row(img, n) for n in single]
        rows_g.append(dict(image=lab, contrast=contrast(img),
                           mean_peak=float(np.mean([p["peak"] for p in pk])),
                           mean_irw4_m=float(np.mean([p["irw4"] for p in pk])),
                           mean_pslr_dB=float(np.mean([p["pslr"] for p in pk]))))
    write_csv(res_dir / "swath_autofocus_contrast.csv", rows_g)
    np.savetxt(res_dir / "swath_estimated_Ka.csv",
               np.column_stack([np.arange(sc.nr), sc.R, sc.Ka, K_est1, q1, K_fit2]), delimiter=",",
               header="range_cell,R_nominal_m,Ka_nominal,Ka_PD_first_pass,PD_quality,Ka_autofocus_model",
               comments="", fmt="%.8g")

    fig = plt.figure(figsize=(7.2, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, 0])
    nn = np.arange(sc.nr)
    ax.plot(nn[good1], (K_est1 - sc.Ka)[good1], "o", ms=4, color=BLUE, mfc="none", label="PD estimate (pass 1)")
    ax.plot(nn, K_fit2 - sc.Ka, color=ORANGE, lw=1.2, label="fitted model 1/Ka = a + b n")
    ax.plot(nn, k_eff - sc.Ka, ":", color=GREY, lw=1.2, label="best parabola to exact hyperbola")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set(xlabel="range cell", ylabel="Ka - Ka nominal (Hz/s)", ylim=(-0.02, 0.01),
           title="PD recovers the nominal range law of Ka")
    ax.legend(loc="lower left", fontsize=7)
    letter(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    cd, cg, cb = per_row_c(img_d), per_row_c(img_g), per_row_c(img_b)
    sel = np.array(single)
    ax.semilogy(sel, cd[sel], "^", color=ORANGE, ms=5, label="before (near-range filter)")
    ax.semilogy(sel, cb[sel], "o", color=GREY, ms=6, mfc="none", label="nominal per-cell filters")
    ax.semilogy(sel, cg[sel], "s", color=BLUE, ms=3.5, label="after autofocus")
    ax.set(xlabel="range cell", ylabel="contrast of the range line",
           title="Contrast per range line (isolated targets)")
    ax.legend(loc="lower left", fontsize=7)
    letter(ax, "b")
    for k, (img, ttl) in enumerate(((img_d, "Before autofocus: cells 440-499"),
                                    (img_g, "After autofocus: cells 440-499"))):
        ax = fig.add_subplot(gs[1, k])
        c0, c1 = 3700, 4700
        pooled = maxpool_abs(img[440:500, c0:c1], 1, 4)
        ax.imshow(20 * np.log10(np.maximum(pooled, 1e-12) / np.abs(img_g).max()), aspect="auto", cmap="gray",
                  vmin=-50, vmax=0, interpolation="nearest", extent=[xa[c0], xa[c1 - 1], 499.5, 439.5])
        ax.set(xlabel="azimuth x (m)", ylabel="range cell", title=ttl)
        letter(ax, "cd"[k])
    # Methods:
    # 1. Start: image compressed with the near-range filter everywhere (depth-of-focus test).
    # 2. Phase Difference per range cell: dechirp with the current rate, product s(t - T/4) s*(t + T/4), FFT peak
    #    -> residual chirp rate; cells kept when peak/median of the spectrum > 1e3 (cells with scatterers).
    # 3. Robust (Huber) fit of 1/Ka = a + b n over the kept cells, second PD pass around the fit, then every
    #    cell refocused with the fitted Ka(n) and the nominal aperture length.
    # 4. Contrast = std(|I|^2)/mean(|I|^2) of each range line; images in dB of the autofocused maximum,
    #    max-pooled over 4 azimuth samples for display.
    fig.savefig(fig_dir / "swath_pd_autofocus.png")
    plt.close(fig)

    (res_dir / "swath_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))
    for tab in (rows_bc, rows_e, rows_f, rows_g):
        for r in tab:
            print({k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=pathlib.Path, default=ROOT / "data")
    main(ap.parse_args().data)

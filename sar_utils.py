"""Shared SAR processing and measurement utilities for the RIT homework (Part I).

Conventions
-----------
* Range-compressed data are stored as ``data[range_row, azimuth_column]``.
* The echo phase convention is exp(-j 4 pi R(t) / lambda) (checked on the data).
* Every azimuth matched filter is normalised so that a unit-amplitude point
  target that is perfectly focused gives a peak of 1.
"""
from __future__ import annotations

import numpy as np
import scipy.io as sio

C_LIGHT = 3e8


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def load_raw(path):
    """Return the complex ``raw_signal`` matrix stored in a homework .mat file."""
    return sio.loadmat(path)["raw_signal"]


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def db(x, ref=None):
    a = np.abs(x)
    ref = a.max() if ref is None else ref
    return 20 * np.log10(np.maximum(a, 1e-12) / ref)


def contrast(img):
    """Intensity contrast std(I)/mean(I), I = |img|^2 (slides SAR_AUTOFOCUS-19)."""
    intensity = np.abs(img) ** 2
    return intensity.std() / intensity.mean()


def upsample1d(x, factor):
    """Band-limited (FFT zero-padding) interpolation of a 1-D complex sequence."""
    n = len(x)
    spec = np.fft.fft(x)
    padded = np.zeros(n * factor, complex)
    h = n // 2
    padded[:h] = spec[:h]
    padded[-(n - h):] = spec[h:]
    return np.fft.ifft(padded) * factor


def _crossing_width(axis, yn, k0, level_db):
    thr = 10 ** (level_db / 10)
    i = k0
    while yn[i] > thr:
        i -= 1
    j = k0
    while yn[j] > thr:
        j += 1
    left = axis[i] + (thr - yn[i]) / (yn[i + 1] - yn[i]) * (axis[i + 1] - axis[i])
    right = axis[j - 1] + (yn[j - 1] - thr) / (yn[j - 1] - yn[j]) * (axis[j] - axis[j - 1])
    return right - left


def cut_metrics(x, centre_idx, spacing, os=32, sidelobe_span=20):
    """Impulse-response metrics of a complex 1-D cut whose peak is near ``centre_idx``.

    Returns peak amplitude, 3-dB and 4-dB widths (in the units of ``spacing``),
    peak sidelobe ratio (PSLR, dB) and integrated sidelobe ratio (ISLR, dB).
    """
    y = np.abs(upsample1d(x, os)) ** 2
    k0 = centre_idx * os
    k0 = k0 - os + int(np.argmax(y[k0 - os:k0 + os]))
    yn = y / y[k0]
    axis = np.arange(len(y)) / os * spacing
    i = k0
    while yn[i - 1] < yn[i]:
        i -= 1
    j = k0
    while yn[j + 1] < yn[j]:
        j += 1
    side = np.concatenate([yn[max(i - sidelobe_span * os, 0):i], yn[j + 1:j + 1 + sidelobe_span * os]])
    span = (j - i) * 10
    total = yn[max(k0 - span, 0):k0 + span].sum()
    main = yn[i:j + 1].sum()
    return dict(peak=float(np.sqrt(y[k0])),
                irw3=float(_crossing_width(axis, yn, k0, -3)),
                irw4=float(_crossing_width(axis, yn, k0, -4)),
                pslr=float(10 * np.log10(side.max())),
                islr=float(10 * np.log10((total - main) / main)))


def curve_metrics(axis, amplitude):
    """Peak and 4-dB width of a sampled (already dense) amplitude response."""
    p = amplitude ** 2
    k0 = int(np.argmax(p))
    yn = p / p[k0]
    return dict(peak=float(amplitude[k0]), irw4=float(_crossing_width(axis, yn, k0, -4)))


def fractional_shift_2d(img, dr, da):
    """Shift the content of a 2-D image by (-dr, -da) samples (FFT phase ramps)."""
    nr, na = img.shape
    spec = np.fft.fft2(img)
    fr = np.fft.fftfreq(nr)[:, None]
    fa = np.fft.fftfreq(na)[None, :]
    return np.fft.ifft2(spec * np.exp(1j * 2 * np.pi * (fr * dr + fa * da)))


def subpixel_peak_2d(img, r, c, half=8, os=32):
    """Sub-sample position of the 2-D peak near (r, c) by 2-D FFT interpolation."""
    r0, c0 = max(r - half, 0), max(c - half, 0)
    patch = img[r0:r + half, c0:c + half]
    pr, pc = patch.shape
    spec = np.fft.fft2(patch)
    big = np.zeros((pr * os, pc * os), complex)
    hr, hc = pr // 2, pc // 2
    big[:hr, :hc] = spec[:hr, :hc]
    big[:hr, -(pc - hc):] = spec[:hr, hc:]
    big[-(pr - hr):, :hc] = spec[hr:, :hc]
    big[-(pr - hr):, -(pc - hc):] = spec[hr:, hc:]
    up = np.abs(np.fft.ifft2(big))
    i, j = np.unravel_index(np.argmax(up), up.shape)
    return r0 + i / os, c0 + j / os


def measure_point_2d(img, r, c, dx_range, dx_azimuth, win_r=40, os=32):
    """Range and azimuth impulse-response metrics of the target nearest to (r, c)."""
    rp, cp = subpixel_peak_2d(img, r, c)
    shifted = fractional_shift_2d(img, rp - round(rp), cp - round(cp))
    R, Cc = int(round(rp)), int(round(cp))
    win_r = min(win_r, R, img.shape[0] - 1 - R)
    az = cut_metrics(shifted[R, :], Cc, dx_azimuth, os)
    rg = cut_metrics(shifted[R - win_r:R + win_r + 1, Cc], win_r, dx_range, os)
    return dict(row=rp, col=cp, peak=az["peak"],
                az_irw3=az["irw3"], az_irw4=az["irw4"], az_pslr=az["pslr"], az_islr=az["islr"],
                rg_irw3=rg["irw3"], rg_irw4=rg["irw4"], rg_pslr=rg["pslr"], rg_islr=rg["islr"])


# --------------------------------------------------------------------------- #
# Part 1: range-Doppler algorithm for a scene centred on one reference range
# --------------------------------------------------------------------------- #
class Geometry1:
    """Nominal acquisition geometry of exercise 1."""

    def __init__(self, H=12.5e3, off_nadir_deg=70.0, lam=0.03, d_az=1.0, V=200.0, prf=1000.0,
                 range_spacing=0.25 / 4, range_res=0.25, nr=140, na=5760):
        self.H, self.lam, self.d_az, self.V, self.prf = H, lam, d_az, V, prf
        self.theta = np.deg2rad(off_nadir_deg)
        self.R0 = H / np.cos(self.theta)            # slant range of the scene centre
        self.dr, self.range_res = range_spacing, range_res
        self.nr, self.na = nr, na
        self.row_c, self.col_c = nr // 2, na // 2   # scene centre (0-based indices)

    def Ta(self, V=None):
        V = self.V if V is None else V
        return self.R0 * self.lam / (self.d_az * V)

    def Ka(self, V=None):
        V = self.V if V is None else V
        return 2 * V ** 2 / (self.lam * self.R0)


def rcm_doppler(fa, V, R0, lam):
    """Exact range cell migration in the range-Doppler domain (m)."""
    u = lam * fa / (2 * V)
    return R0 * (1 / np.sqrt(1 - u ** 2) - 1)


def rcmc_rd(spec_az, V, g: Geometry1, pad_r=256):
    """Range cell migration correction in the range-Doppler domain.

    ``spec_az`` is the azimuth FFT of the range-compressed data (rows = range).
    Each Doppler line is shifted up in range by RCM(fa)/dr samples using a
    range-FFT phase ramp (band-limited interpolation, range-invariant RCM).
    """
    nr, nfa = spec_az.shape
    fa = np.fft.fftfreq(nfa, 1 / g.prf)
    shift = rcm_doppler(fa, V, g.R0, g.lam) / g.dr
    s = np.fft.fft(spec_az, n=pad_r, axis=0)
    nu = np.fft.fftfreq(pad_r)[:, None]
    s = s * np.exp(1j * 2 * np.pi * nu * shift[None, :])
    return np.fft.ifft(s, axis=0)[:nr]


def azimuth_filter_1(nfft, V, g: Geometry1, Ta=None):
    """Azimuth matched filter (frequency domain) for a target at the scene-centre range.

    Reference built in slow time with the exact hyperbolic phase over the
    synthetic aperture Ta, centred on sample 0, then H = conj(FFT(h))/sum|h|^2.
    """
    Ta = g.Ta(V) if Ta is None else Ta
    k = np.arange(nfft)
    t = np.where(k < nfft // 2, k, k - nfft) / g.prf
    support = np.abs(t) <= Ta / 2
    h = np.zeros(nfft, complex)
    h[support] = np.exp(-1j * 4 * np.pi * (np.sqrt(g.R0 ** 2 + (V * t[support]) ** 2) - g.R0) / g.lam)
    return np.conj(np.fft.fft(h)) / np.sum(np.abs(h) ** 2)


def rda_focus(data, V, g: Geometry1, rcmc=True, pad_a=16384, Ta=None, return_rd=False):
    """Range-Doppler algorithm: azimuth FFT -> (RCMC) -> azimuth matched filter -> IFFT."""
    if Ta is None:
        Ta = min(g.Ta(V), data.shape[1] / g.prf)   # cannot integrate longer than the record
    spec = np.fft.fft(data, n=pad_a, axis=1)
    rd_before = spec
    if rcmc:
        spec = rcmc_rd(spec, V, g)
    img = np.fft.ifft(spec * azimuth_filter_1(pad_a, V, g, Ta)[None, :], axis=1)[:, :data.shape[1]]
    if return_rd:
        return img, rd_before, spec
    return img


def rcmc_time(data, V, g: Geometry1):
    """RCMC in the range-Doppler domain, returned in the slow-time domain."""
    spec = np.fft.fft(data, axis=1)
    return np.fft.ifft(rcmc_rd(spec, V, g), axis=1)


# ---------------------------- autofocus ------------------------------------ #
def map_drift_step(data, V, g: Geometry1, nfft=1 << 16):
    """One Map-Drift (multilook registration) estimate, slides SAR_AUTOFOCUS-13..15.

    The RCM-corrected data are dechirped with the reference built for ``V``,
    split into two half-aperture looks, Fourier transformed, and the magnitudes
    of the two looks are cross-correlated (summed over all range bins).  The
    relative shift of the looks is delta_Ka * T/2, which gives the focus
    parameter error.
    """
    s = rcmc_time(data, V, g)
    na = data.shape[1]
    T = min(g.Ta(V), na / g.prf)
    t = (np.arange(na) - g.col_c) / g.prf
    ref = np.exp(1j * 4 * np.pi * (np.sqrt(g.R0 ** 2 + (V * t) ** 2) - g.R0) / g.lam)
    sd = s * ref[None, :]
    look1 = (t >= -T / 2) & (t < 0)
    look2 = (t >= 0) & (t < T / 2)
    F1 = np.abs(np.fft.fft(sd * look1[None, :], n=nfft, axis=1))
    F2 = np.abs(np.fft.fft(sd * look2[None, :], n=nfft, axis=1))
    xc = np.fft.ifft(np.fft.fft(F1, axis=1) * np.conj(np.fft.fft(F2, axis=1)), axis=1).real.sum(0)
    lag = int(np.argmax(xc))
    y0, y1, y2 = xc[(lag - 1) % nfft], xc[lag], xc[(lag + 1) % nfft]
    lag = (lag if lag < nfft // 2 else lag - nfft) + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    df = lag * g.prf / nfft                # centroid(look 1) - centroid(look 2), Hz
    dKa = df / (T / 2)                     # Ka_true - Ka_ref
    Ka_new = g.Ka(V) + dKa
    V_new = np.sqrt(Ka_new * g.lam * g.R0 / 2)
    looks = (np.fft.fftshift(F1.sum(0)), np.fft.fftshift(F2.sum(0)),
             np.fft.fftshift(np.fft.fftfreq(nfft, 1 / g.prf)))
    return V_new, dKa, looks


def map_drift(data, g: Geometry1, V0=None, tol=1e-4, max_iter=30):
    V = g.V if V0 is None else V0
    history, looks_first, looks_last = [V], None, None
    for _ in range(max_iter):
        V_new, _, looks = map_drift_step(data, V, g)
        looks_first = looks if looks_first is None else looks_first
        looks_last = looks
        history.append(V_new)
        if abs(V_new - V) < tol:
            V = V_new
            break
        V = V_new
    return V, np.array(history), looks_first, looks_last


def contrast_optimisation(data, g: Geometry1, V_grid, tol=1e-4):
    """Contrast Optimisation autofocus (slides SAR_AUTOFOCUS-18..20).

    The full focusing chain (RCMC + azimuth compression) is run for each trial
    velocity; the image intensity contrast is maximised by a coarse grid search
    followed by a golden-section refinement.
    """
    def cost(v):
        return contrast(rda_focus(data, v, g))

    c_grid = np.array([cost(v) for v in V_grid])
    i = int(np.argmax(c_grid))
    a, b = V_grid[max(i - 1, 0)], V_grid[min(i + 1, len(V_grid) - 1)]
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = cost(c), cost(d)
    n_eval = len(V_grid) + 2
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = cost(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = cost(d)
        n_eval += 1
    return (a + b) / 2, c_grid, n_eval


def focus_2d_exact(data, V, g: Geometry1, pad_r=256, pad_a=16384):
    """Check only: range-invariant exact matched filter for the scene-centre range in the 2-D
    frequency domain (removes RCM, secondary range compression and the azimuth chirp at once).

    Phase-only filter; returns the unnormalised image (normalise with a simulated target)."""
    nr, na = data.shape
    f0, fs = C_LIGHT / g.lam, C_LIGHT / (2 * g.dr)
    S = np.fft.fft2(data, s=(pad_r, pad_a))
    fr = np.fft.fftfreq(pad_r, 1 / fs)[:, None]
    fa = np.fft.fftfreq(pad_a, 1 / g.prf)[None, :]
    D = np.sqrt((f0 + fr) ** 2 - (C_LIGHT * fa / (2 * V)) ** 2)
    band = np.abs(fa) <= g.Ka(V) * min(g.Ta(V), na / g.prf) / 2
    return np.fft.ifft2(S * np.exp(1j * 4 * np.pi * g.R0 / C_LIGHT * (D - (f0 + fr))) * band)[:nr, :na]


def maxpool_abs(img, fr=1, fa=1):
    """Block maximum of |img| (display only, so that point targets survive down-sampling)."""
    a = np.abs(img)
    nr, na = (a.shape[0] // fr) * fr, (a.shape[1] // fa) * fa
    return a[:nr, :na].reshape(nr // fr, fr, na // fa, fa).max(axis=(1, 3))


def simulate_point_target(g: Geometry1, V, R0=None, x0=0.0, range_res=None):
    """Noise-free range-compressed echo of one point target (used only as a processor check)."""
    R0 = g.R0 if R0 is None else R0
    t = (np.arange(g.na) - g.col_c) / g.prf
    Rt = np.sqrt(R0 ** 2 + (V * t - x0) ** 2)
    support = np.abs(t - x0 / V) <= R0 * g.lam / (g.d_az * V) / 2
    rgrid = g.R0 + (np.arange(g.nr) - g.row_c) * g.dr
    res = g.range_res if range_res is None else range_res
    s = np.sinc((rgrid[:, None] - Rt[None, :]) / res) * np.exp(-1j * 4 * np.pi * Rt / g.lam)[None, :]
    return s * support[None, :]

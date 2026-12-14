# Airborne SAR focusing and autofocus

**Range-Doppler processing, range cell migration correction, depth of focus and velocity estimation, in Python.**

This project implements and evaluates stripmap SAR image formation for an airborne X-band system: 3 cm wavelength, 1 m antenna, 200 m/s platform at 12.5 km altitude, 36.5 km slant range. It works on simulated, range-compressed echoes and compares every result against theory:

- **Range-Doppler focusing** of a point-target scene, with and without range cell migration correction (RCMC).
- **Velocity-error autofocus** with Map Drift and Contrast Optimisation, recovering an unknown platform velocity from the data alone.
- **Wide-swath focusing** over 1.5 km of range:
  - range-dependent matched filtering and Hamming weighting;
  - the depth of focus of a single reference filter, and grouping range cells under a phase-error budget;
  - Phase-Difference autofocus.

![Airborne side-looking SAR payload, perspective view](figures/airborne_sar_3d_view.png)

*The simulated system: a side-looking X-band SAR antenna (orange) on an aircraft flying at 200 m/s and 12.5 km altitude. The beam looks 70 deg off nadir and illuminates a point target at 36.5 km slant range over a 1.1 km synthetic aperture (faded aircraft: start and end of the aperture). Not to scale.*

![Airborne side-looking SAR payload, cross-track and along-track views](figures/airborne_sar_geometry.png)

*The same geometry in two views. Top: cross-track, with the 70 deg look angle to scale. Bottom: along-track view of the synthetic aperture; the 1.7 deg azimuth beam is drawn much wider than it is.*

Every number below is produced by the scripts in this repository and saved in [`results/`](results). Every figure is in [`figures/`](figures).

| file | purpose |
|---|---|
| `sar_utils.py` | shared tools: RDA, RCMC, matched filters, Map Drift, Contrast Optimisation, impulse-response metrics |
| `rda_velocity_autofocus.py` | range-Doppler focusing and velocity autofocus (scenes A, B, C) |
| `wide_swath_focusing.py` | wide-swath focusing, depth of focus, filter grouping and Phase-Difference autofocus |
| `geometry_illustration.py` | the two payload and acquisition-geometry illustrations above |
| `results/*.csv, *.json` | all measured values quoted below |

## Reproduce

```bash
pip install -r requirements.txt
# place scene_A.mat, scene_B.mat, scene_C.mat and swath.mat in data/ (see data/README.md)
python rda_velocity_autofocus.py   # about 2.5 min (Contrast Optimisation runs ~85 focusings per scene)
python wide_swath_focusing.py      # about 20 s
python geometry_illustration.py    # illustration, about 1 s
```

## Key results

| topic | result |
|---|---|
| RCMC requirement | migration at the aperture edge is 4.11 m, i.e. 16.4 range resolution cells (rule of thumb: < 1/4 cell) |
| RDA with RCMC | azimuth 4-dB width 0.518 m (theory 0.50 m), PSLR -13.3 dB, range 4-dB width 0.264 m |
| without RCMC | peak -12.1 dB, azimuth 4-dB width 1.63 m, range PSLR -1.9 dB, image contrast 105 -> 15 |
| velocity autofocus, scene B | Map Drift 189.977 m/s, Contrast Optimisation 189.978 m/s: **dV = -10.0 m/s (-5 %)** |
| velocity autofocus, scene C | Map Drift 159.978 m/s, Contrast Optimisation 159.979 m/s: **dV = -40.0 m/s (-20 %)** |
| parabolic phase approximation | error at the aperture edge 0.095 rad (near range) / 0.099 rad (far range), never above pi/4 inside the aperture |
| per-cell matched filter | 4-dB width 0.504-0.505 m (theory 0.504 m), PSLR -13.24 to -13.27 dB |
| Hamming weighting | 4-dB width 0.747-0.748 m (x 1.48), PSLR -39.6 to -42.1 dB (theory -42.7 dB) |
| depth of focus, one filter | QPE exceeds pi/2 from **range cell 12** (R = 35 833.6 m); 67.7 rad at far range |
| defocus: theory vs measurement | 4-dB width and peak loss agree within 0.04 m / 0.1 dB at QPE = 0.09 pi, 4.4 pi, 21.6 pi |
| filter grouping | **42 filters** for a pi/4 budget, **84 filters** for pi/8 (instead of 500) |
| Phase-Difference autofocus | image contrast **84.6 -> 177.9** (nominal per-cell filter: 177.8) |

---

## System and data

With H = 12.5 km and an off-nadir angle of 70 deg, the scene-centre slant range is R0 = H / cos 70 deg = **36 547.6 m**. The rectangular 1 m antenna gives a beamwidth lambda/d = 0.03 rad. This yields:

| quantity | value |
|---|---|
| synthetic aperture length Ds = R0 lambda/d | 1 096 m |
| synthetic aperture time Ta = Ds / V | 5.482 s (5 482 pulses at PRF = 1 kHz) |
| azimuth FM rate Ka = 2 V^2 / (lambda R0) | 72.96 Hz/s |
| Doppler bandwidth Ka Ta = 2V/d | 400 Hz (PRF = 1 000 Hz, so 2.5x oversampled) |
| azimuth resolution d/2, sample spacing V/PRF | 0.50 m, 0.20 m |
| range resolution, sample spacing (scenes A-C) | 0.25 m, 0.0625 m (4x oversampled) |
| RCM at the aperture edge (V Ta)^2 / (8 R0) | **4.11 m = 66 range samples = 16.4 resolution cells** |

Scenes A-C are 140 range x 5 760 azimuth samples. Fitting a hyperbola to the range track of the strongest echo puts the scene centre at range row 70 and azimuth column 2 880 (0-based, i.e. N/2). The fit gives V = 200.00 m/s for scene A, and the echo phase follows exp(-j 4 pi R(t) / lambda). Scenes A and B contain three point targets: one at the scene centre and two 1.80 m nearer in range, at x = 0 and x = +20 m. Scene C contains only the scene-centre target.

## 1. Range-Doppler focusing and RCM correction (scene A)

**Processing chain.**
1. Azimuth FFT of the range-compressed data, zero-padded to 16 384 samples so that the correlation is linear. In the range-Doppler domain all targets at the same range follow the same migration curve, whatever their azimuth position.
2. RCMC: each Doppler line is moved up in range by the exact migration of the scene-centre range, RCM(fa) = R0 [1/sqrt(1 - (lambda fa / 2V)^2) - 1]. The shift is a phase ramp in the range-frequency domain, i.e. band-limited sinc interpolation; the range axis is zero-padded to 256 samples to avoid wrap-around. The swath is only 9 m wide, so a single, range-invariant correction for the scene centre is used.
3. Azimuth matched filter H(fa) = conj(FFT(h)). Here h(t) = exp(-j 4 pi (R(t) - R0) / lambda) over |t| <= Ta/2 is the exact hyperbolic reference of the scene-centre target. The filter is normalised so that a unit target gives a peak of 1.
4. Azimuth IFFT.

![RCMC steps](figures/rda_rcmc_steps.png)

*Figure 1. (a) Range-compressed scene A with the nominal range history of the scene-centre target (dashed). (b) Range-Doppler domain before RCMC with the predicted migration curve. (c) After RCMC the trajectory is a straight line at the closest-approach range.*

![focused with and without RCMC](figures/rda_focus_with_without_rcmc.png)

*Figure 2. (a) Focused image with RCMC and (b) without RCMC, both in dB of the RCMC peak. (c) Azimuth and (d) range cuts through the scene-centre target.*

| scene-centre target | peak | az. 4-dB width | az. PSLR | range 4-dB width | range PSLR | image contrast |
|---|---|---|---|---|---|---|
| RDA with RCMC | 0.943 | 0.518 m | -13.27 dB | 0.264 m | -12.19 dB | 105.0 |
| azimuth compression only | 0.234 | 1.626 m | -10.76 dB | 0.366 m | -1.92 dB | 14.8 |
| ideal simulated target, same RDA | 0.963 | 0.517 m | -13.10 dB | 0.257 m | -13.19 dB | |
| ideal simulated target, exact 2-D filter | 1.000 | 0.508 m | -13.27 dB | 0.253 m | -13.31 dB | |
| scene A, exact 2-D filter (check) | 0.986 | 0.508 m | -13.25 dB | 0.257 m | -12.44 dB | |

Full table: `results/rda_point_target_metrics.csv`. Theory: 4-dB width 1/B, i.e. 0.50 m in azimuth and 0.25 m in range, with PSLR -13.26 dB.

**Discussion.**
- *With RCMC* all three targets are compressed to the expected resolution and sidelobe level. Their 4-dB widths are 0.516-0.519 m in azimuth and 0.257-0.264 m in range, with the correct positions (0 / 20 m apart in azimuth, 1.80 m in range). The two targets 1.8 m nearer are also focused, because their migration differs from the reference by a fraction of a millimetre. The range PSLR of the central target (-12.2 dB) is raised by the sidelobes of the two nearby targets; an isolated simulated target gives -13.2 dB.
- *The residual 3 % broadening and -0.33 dB peak loss* also appear on a noise-free simulated target processed the same way, so they come from the processor, not the data. Correcting RCM in the range-Doppler domain ignores range/azimuth coupling, the "secondary range compression" term. That term is not negligible here: the fractional bandwidth is 6 % (600 MHz at 10 GHz) and the Doppler band reaches +-200 Hz. The exact range-invariant matched filter in the 2-D frequency domain, exp(+j 4 pi R0/c [sqrt((f0 + fr)^2 - (c fa / 2V)^2) - (f0 + fr)]), removes RCM and coupling together. It brings the simulated target to 0.508 m / 0.253 m. It brings scene A to 0.508 m in azimuth, with a peak of 0.986 instead of 0.943 (+0.4 dB).
- *Without RCMC* the echo crosses 66 range samples during the aperture. Each range bin therefore integrates only the short part of the aperture during which the target stays in that bin. The effective Doppler bandwidth collapses, the azimuth response widens about 3x (1.63 m) and the peak drops by 12.1 dB. The range response spreads over many bins (range PSLR -1.9 dB) and the image contrast drops from 105 to 15. This agrees with the usual rule of thumb: the migration should stay below about 1/4 of a range resolution cell, but here it is 16.4 cells. RCMC is mandatory for this geometry.

## 2. Velocity-error autofocus (scenes B and C)

Scenes B and C were acquired with an along-track velocity different from the nominal 200 m/s. Focusing them with the nominal value uses the wrong RCMC curve and the wrong azimuth chirp rate.

![scene B](figures/autofocus_scene_B.png)

*Figure 3. Scene B focused (a) with the nominal velocity and (b) with the autofocus estimate. (c) Azimuth and (d) range profiles of the targets.*

The nominal image of scene B is badly defocused: the target is a 97 m-long streak (90 % of its energy) with a peak 22.8 dB below the refocused one, and the image contrast is 11.4. The autofocus result gives the size of the errors:
- *Quadratic phase error:* Ka true = 65.83 Hz/s instead of 72.96 Hz/s. At the edge of the 5.48 s reference this is pi |dKa| (T/2)^2 = **168 rad (54 pi)**, far beyond the depth-of-focus limit of pi/4.
- *Residual range migration:* the nominal RCMC under-corrects by up to 0.40 m (6.4 range samples, 1.6 resolution cells). This is why the nominal streak is also bent in range (Fig. 3a).

**Choice of autofocus techniques.** A wrong platform velocity produces a purely quadratic phase error, because Ka = 2V^2 / (lambda R0) changes and the error is constant over the aperture. Both techniques used here estimate exactly this focus parameter. Both treat V as the unknown, so every update corrects the azimuth filter and the RCMC curve together. Correcting only the filter would leave the residual migration in place.

1. **Map Drift / multilook registration** (incoherent, sub-aperture). Steps:
   - RCMC and dechirping with the current V.
   - Split into two half-aperture looks.
   - FFT each look, take |.| and cross-correlate the two looks; the correlations are summed over all range bins.
   - The relative shift of the looks is dKa T/2, so it gives the chirp-rate error, which is converted to a new V. Iterate until |dV| < 1e-4 m/s.

   It is simple, robust and does not need an isolated target.
2. **Contrast Optimisation** (incoherent, full aperture). The full chain (RCMC and azimuth compression) is run for trial velocities: a 2 m/s grid from 140 to 260 m/s, then a golden-section refinement to 1e-4 m/s. The velocity that maximises the intensity contrast std(I)/mean(I) is kept. It needs no model of the looks, but costs about 85 focusings.

Phase Gradient was not used: it targets arbitrary, high-order errors and needs many range bins with dominant scatterers, which this error does not need. Phase Difference is used for the wide-swath scene (section 3.7).

![autofocus diagnostics](figures/autofocus_diagnostics.png)

*Figure 4. (a, b) Map-Drift looks at the first iteration (solid) and after convergence (dotted). (c) Map-Drift convergence. (d) Image contrast against trial velocity (dotted lines: Map-Drift estimates).*

| scene | Map Drift V (iterations) | Contrast Opt. V | dV | contrast nominal -> autofocused | peak nominal -> autofocused | az. 4-dB width after AF |
|---|---|---|---|---|---|---|
| A (nominal, check) | 199.976 m/s (3) | 199.977 m/s | -0.02 m/s | 105.0 -> 106.1 | 0.943 -> 0.951 | 0.516 m |
| **B** | **189.977 m/s (5)** | **189.978 m/s** | **-10.02 m/s** | 11.4 -> 103.2 | 0.069 -> 0.951 | 0.517 m |
| **C** | **159.978 m/s (6)** | **159.979 m/s** | **-40.02 m/s** | 8.0 -> 153.4 | 0.041 -> 0.982 | 0.608 m |

Full table: `results/velocity_autofocus.csv`.

**Velocity error.** The two techniques agree to within 1.5 mm/s. On scene A, where the velocity is nominal, both return 199.976-199.977 m/s. This 0.024 m/s offset is a property of the processor, not of the data:
- Map Drift shows the same offset on a noise-free simulated target with 0.25 m range resolution: 199.973 m/s for a true 200 m/s, and 189.974 m/s for 190 m/s.
- It disappears when that target has 2 m range resolution: 200.000 and 190.000 m/s.

The offset therefore comes from the same wide-band range/azimuth coupling described in section 1. It corresponds to a QPE of 0.4 rad, inside the pi/4 depth of focus. Removing it gives **V_B = 190.00 m/s (dV = -10.0 m/s, -5 %)** and **V_C = 160.00 m/s (dV = -40.0 m/s, -20 %)**.

With the estimated velocity the targets of scene B are refocused to 0.517 m (the same as scene A with this processor). Their along-track positions scale correctly with the new pixel spacing V/PRF = 0.19 m.

**Scene C** has an error four times larger than scene B. The nominal QPE is 620 rad (197 pi) and the residual RCM is 1.05 m (16.7 samples, 4.2 resolution cells). The nominal image is a 296 m streak with contrast 8.0. Map Drift needs one more iteration (Fig. 4c); both techniques converge to the same velocity.

The refocused azimuth width is 0.608 m rather than 0.50 m. This is expected, not a residual error: at 160 m/s the target stays in the beam for Ta = 6.85 s, but the record is only 5.76 s long. Only 84 % of the Doppler band is integrated, and the predicted resolution is 0.50 x 6.85 / 5.76 = 0.595 m.

![scene C](figures/autofocus_scene_C.png)

*Figure 5. Scene C with the nominal velocity (a) and after autofocus (b), with azimuth (c) and range (d) profiles.*

---

## 3. Wide-swath focusing (stripmap, zero squint)

**Geometry.** 500 range cells of 3 m, 8 394 azimuth samples, range-compressed and RCM-corrected. The nominal slant range R0 = 36 547.6 m falls on range cell 250 (0-based, N/2). This was checked on the data: the quadratic phase of every isolated target matches 2V^2/(lambda R) to within 1.5e-4 Hz/s with this axis, whereas cell 249 would leave a 0.006 Hz/s bias. So R(n) = R0 + (n - 250) x 3 m:

| | near range (cell 0) | far range (cell 499) |
|---|---|---|
| slant range | 35 797.6 m | 37 294.6 m |
| aperture time Ta = R lambda / (d V) | 5.370 s | 5.594 s |
| azimuth FM rate Ka | 74.49 Hz/s | 71.50 Hz/s |

The noise power is 0.010 per sample, i.e. 20 dB SNR per sample for a unit target. Point targets occupy 25 range cells: 0-3, 97-101, 149-153, 199, 249, 299, 349, 399, 449 and 495-499. Some cells hold two or three targets at different azimuths.

### 3.1 Phase history and the parabolic approximation

The exact phase is phi(t) = -4 pi / lambda sqrt(R^2 + V^2 t^2). Its parabolic approximation is -4 pi / lambda (R + V^2 t^2 / 2R). The difference is the quartic term (4 pi / lambda) V^4 t^4 / (8 R^3):

| | near range | far range |
|---|---|---|
| half aperture | 2.685 s | 2.797 s |
| phase error of the parabolic approximation at the aperture edge (model) | **0.095 rad** | **0.099 rad** |
| data - parabola: max raw / max after 0.1 s mean | 0.31 / 0.09 rad | 0.30 / 0.12 rad |
| quartic coefficient fitted to data - parabola (theory) | 1.78e-3 (1.83e-3) rad/s^4 | 1.97e-3 (1.62e-3) rad/s^4 |
| residual after the fit (phase noise) | 0.071 rad | 0.070 rad |

![phase](figures/swath_phase_parabolic.png)

*Figure 6. (a, b) Unwrapped phase extracted from the data over the synthetic aperture, overlaid with the parabolic approximation. (c, d) Their difference (raw, 0.1 s running mean) and the noise-free error of the approximation, with the +-pi/4 limits.*

The parabolic approximation holds at every range: the largest error over the aperture is 0.1 rad, eight times below pi/4. For the near-range scatterer, the difference between the extracted phase and the parabola **never exceeds pi/4 inside the synthetic aperture**: it stays below 0.31 rad, and no sample crosses. The error grows as t^4, so it would first reach pi/4 at |t| = (lambda R^3 / 2V^4)^(1/4) = **4.55 s** (the fit to the data gives 4.58 s). That is 1.7 times the half aperture, and beyond the half-length of the data record (4.197 s).

### 3.2 Maximum-resolution focusing with a per-cell matched filter

**Method.** For every range cell n:
- Compute Ka(n) = 2V^2 / (lambda R(n)) and Ta(n) = R(n) lambda / (d V).
- Build the reference chirp exp(-j pi Ka(n) t^2) over |t| <= Ta(n)/2. Section 3.1 shows the parabolic chirp is enough.
- Take its conjugate spectrum (16 384-point FFT, so the correlation is linear and the edges do not wrap), multiply by the azimuth spectrum of the cell and inverse transform.

The filter is normalised so that a unit target gives a peak of 1.

![matched and hamming](figures/swath_matched_hamming.png)

*Figure 7. (a) Image focused with the per-cell matched filter (|x| < 150 m shown). (b) Five targets 10 m apart in cells 149-153 and (c) five targets in cells 495-499, all resolved. (d, e) Azimuth response of range cell 249, unweighted and Hamming-weighted.*

All isolated targets reach the theoretical response, from near to far range:

| | measured (8 isolated targets) | theory, rectangular aperture |
|---|---|---|
| peak (unit target) | 0.997-1.001 | 1 |
| 4-dB width | 0.5044-0.5052 m | 0.5044 m (1.009 x d/2) |
| PSLR | -13.24 to -13.27 dB | -13.26 dB |
| ISLR | -9.88 to -9.94 dB | |

The resolution is the same at every range. The aperture Ta grows with R while Ka falls as 1/R, so the Doppler bandwidth Ka Ta = 2V/d = 400 Hz is constant. The image contrast is 177.8.

### 3.3 Hamming weighting

The reference is multiplied by w(t) = 0.54 + 0.46 cos(2 pi t / Ta) over the aperture.

| (8 isolated targets) | unweighted | Hamming | theory, Hamming |
|---|---|---|---|
| 4-dB width | 0.504-0.505 m | 0.747-0.748 m | 0.7475 m |
| PSLR | -13.24 to -13.27 dB | -39.6 to -42.1 dB | -42.7 dB |
| ISLR | -9.9 dB | -32.7 to -33.4 dB | |

Full table: `results/swath_matched_vs_hamming.csv`. The Hamming window trades a 48 % wider mainlobe for sidelobes about 28 dB lower. The measured PSLR falls 0.6-3 dB short of theory because, at -40 dB, the sidelobes approach the noise floor of the compressed image. The image contrast drops from 177.8 to 157.0, since each target's energy is spread over a wider mainlobe.

### 3.4 Depth of focus of a single reference filter

When every cell is compressed with the filter of cell 0 (Ka0 = 74.49 Hz/s, Ta0 = 5.370 s), the chirp rate mismatch Ka0 - Ka(n) grows with range. The quadratic phase error at the edge of the processed aperture is QPE(n) = pi |Ka0 - Ka(n)| (Ta0/2)^2.

![depth of focus](figures/swath_depth_of_focus.png)

*Figure 8. (a) Image focused with the near-range filter everywhere. (b) QPE at the aperture edge against range cell. (c-e) Measured responses of three cells compared with theory and with each cell's own matched filter.*

- The QPE exceeds pi/2 **from range cell 12 onwards** (R = 35 833.6 m): 1.55 rad at cell 11, 1.69 rad at cell 12. Using each cell's own aperture length instead gives the same cell.
- One filter therefore keeps the focus over only the first 36 m of the 1.5 km swath. At far range the QPE is 67.7 rad (21.6 pi).
- The defocus grows steadily across the image (Fig. 8a), and the image contrast halves (84.6 against 177.8).

### 3.5 Measured against predicted defocus

The theory is the response of a chirp of rate Ka(n) and length Ta(n), correlated with the near-range reference (rate Ka0, length Ta0). This is a Fresnel integral, evaluated numerically from the analytical model (not from the data). For a small QPE it gives the classic slight broadening; for a large QPE it gives a flat-topped smear of length about |Ka0 - Ka(n)| Ta0 / Ka0 x V.

| range cell | dKa (Hz/s) | QPE at edge | 4-dB width measured | 4-dB width theory | peak loss measured | peak loss theory |
|---|---|---|---|---|---|---|
| 2 | 0.0125 | 0.28 rad (0.09 pi) | 0.507 m | 0.506 m | -0.05 dB | -0.03 dB |
| 98 | 0.607 | 13.7 rad (4.4 pi) | 7.59 m | 7.56 m | -10.84 dB | -10.73 dB |
| 499 | 2.990 | 67.7 rad (21.6 pi) | 42.14 m | 42.15 m | -17.78 dB | -17.85 dB |

Full table: `results/swath_nearfilter_vs_theory.csv`. Measured and predicted widths agree within 0.04 m and peak losses within 0.1 dB, and the full response shapes overlap (Fig. 8c-e). At cell 2 the error is well inside the depth of focus and the response is unchanged. At cells 98 and 499 the target is smeared over 15x and 84x the resolution.

### 3.6 Grouping range cells under a phase-error budget

**Method.**
- Start at the nearest cell not yet assigned. The group's filter uses the mid value of the chirp rates in the group, so the worst error is split between the two ends, and the aperture length of that reference range.
- Add the next cell as long as the QPE at the reference aperture edge, pi |Ka(n) - Ka_ref| (T_ref/2)^2, stays below the budget for every cell in the group. Then start a new group.
- Because Ka falls almost linearly over the swath, the groups have a nearly constant width in Ka. That width is proportional to the budget.

| | filters | cells per group | worst QPE | contrast | worst peak loss vs per-cell | mean 4-dB width | mean PSLR | run time |
|---|---|---|---|---|---|---|---|---|
| per-cell matched filter | 500 | 1 | 0 | 177.8 | 0 | 0.5047 m | -13.26 dB | 0.45 s |
| budget pi/8 | **84** | 6 | 0.353 rad | 177.2 | -0.07 dB | 0.5054 m | -13.14 dB | 0.22 s |
| budget pi/4 | **42** | 12 | 0.778 rad | 175.6 | -0.28 dB | 0.5082 m | -12.69 dB | 0.22 s |
| single near-range filter | 1 | 500 | 67.7 rad | 84.6 | -17.8 dB | 20.97 m | -3.4 dB | |

Full table: `results/swath_filter_grouping.csv`.

![grouping](figures/swath_filter_grouping.png)

*Figure 9. (a) Saw-tooth QPE inside the groups for the two budgets (first 120 cells). (b) Peak of the isolated targets after per-cell and grouped compression.*

**Trade-off.**
- Halving the allowed phase error doubles the number of reference functions (42 to 84). A pi/8 budget is indistinguishable from per-cell focusing: at most -0.07 dB of peak, 0.1 % wider mainlobe and contrast within 0.4 %. A pi/4 budget costs up to 0.28 dB of peak and 0.6 % of resolution, and raises the PSLR by about 0.6 dB.
- The quality loss depends on where a target sits inside its group (the saw-tooth in Fig. 9a), not on its range.
- Cost: frequency-domain compression always needs one FFT, multiply and IFFT per range cell. Grouping saves the generation and storage of the reference functions, which is 6x (pi/8) or 12x (pi/4) fewer FFTs. In this implementation that cut the run time from 0.45 s to 0.22 s (timings vary slightly between runs).
- Grouping saves much more in a time-domain correlator, in hardware, or in block processing with one 2-D operation per group. There the cost scales with the number of different filters.
- A pi/8 budget gives essentially full quality with 6 times fewer filters.

### 3.7 Phase-Difference autofocus

**Starting point:** the partially focused image of section 3.4, where the near-range filter is used everywhere. Its error is a quadratic phase that differs for every range cell.

**Method: Phase Difference (coherent, non-iterative), one estimate per range cell, followed by a physical range model.**
1. For each range cell, dechirp with the current rate. Form s(t - T/4) s*(t + T/4) over the whole record and take its FFT. Every scatterer in the cell contributes a tone at the residual rate x lag, whatever its azimuth position, so the spectral peak gives the residual chirp rate directly.
2. Keep only cells where the spectral peak exceeds 1 000 times the spectrum median. These are the 25 cells holding targets, with ratios of at least 1.08e5; noise-only cells reach at most 22.5.
3. Physics says Ka(R) = 2V^2 / (lambda R), so 1/Ka is linear in the range cell. A robust (Huber) fit of 1/Ka = a + b n over the 25 estimates gives the rate for every cell, including the 475 empty ones. Cells with two or three interfering targets (cells 1 and 99) are down-weighted automatically.
4. A second PD pass around the fitted rates changes them by less than 2e-7 Hz/s. Refocus every cell with the fitted rate.

Why this method:
- The error is purely quadratic, so a quadratic estimator such as PD is enough; Phase Gradient would add nothing.
- PD needs neither iteration nor a search.
- The fit across range uses the known physics, so 25 cells are enough to correct the whole swath.
- A Contrast Optimisation per cell would fail on the empty, noise-only cells.

![autofocus](figures/swath_pd_autofocus.png)

*Figure 10. (a) Phase-Difference estimates of Ka minus the nominal value, with the fitted model. (b) Contrast of each range line holding an isolated target. (c, d) Far-range cells before and after autofocus.*

| image | contrast | mean peak (unit target) | mean 4-dB width | mean PSLR |
|---|---|---|---|---|
| near-range filter, before autofocus | 84.6 | 0.379 | 20.97 m | -3.4 dB |
| **after Phase-Difference autofocus** | **177.9** | **0.999** | **0.5046 m** | **-13.26 dB** |
| nominal per-cell matched filter | 177.8 | 0.999 | 0.5047 m | -13.26 dB |

Full table: `results/swath_autofocus_contrast.csv`.

The autofocus restores full resolution at every range from the data alone, without the geometry: the image contrast goes from 84.6 to 177.9.

The estimated rates sit 0.0034 Hz/s below the nominal parabolic coefficient at every range (Fig. 10a). This matches the prediction of -0.0030 Hz/s: PD measures the best-fitting parabola to the exact hyperbolic phase, and the quartic term of section 3.1 lowers it slightly. For the same reason the autofocused image is marginally sharper than the nominal one (contrast 177.9 against 177.8). The fitted slope of 1/Ka corresponds to V = 199.995 m/s, the nominal velocity, so the wide-swath scene has no velocity error.

---

## Notes and limitations

- 4-dB widths are measured on 32x band-limited (FFT) interpolations of the cuts, through the 2-D peak found by sub-sample interpolation. For strongly defocused responses (section 3.5, nominal images in section 2) the "4-dB width" is the width around the highest ripple. Section 3.5 compares it with theory computed the same way.
- Scenes A-C use a range-invariant RCMC and azimuth filter for the scene centre, which is adequate for their 9 m swath. A wider swath needs range-dependent RCMC (interpolation in the range-Doppler domain) and per-range filters, as in section 3.
- The range-Doppler processor broadens the response by about 3 % and biases the velocity estimate by -0.024 m/s, because it neglects range/azimuth coupling at this 6 % fractional bandwidth. Both effects are quantified on simulated targets above and are within the depth of focus.
- The input data sets are not included; see `data/README.md`.

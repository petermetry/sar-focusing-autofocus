# Data

The input data sets are simulated, range-compressed airborne X-band SAR echoes. They are not
redistributed in this repository. To reproduce the results, place these four MATLAB files here:

| file | content | size |
|---|---|---|
| `scene_A.mat` | `raw_signal`, 140 x 5760 complex: narrow swath, three point targets, nominal velocity | 12 MB |
| `scene_B.mat` | `raw_signal`, 140 x 5760 complex: same scene, unknown along-track velocity error | 12 MB |
| `scene_C.mat` | `raw_signal`, 140 x 5760 complex: single point target, larger velocity error | 12 MB |
| `swath.mat` | `raw_signal`, 500 x 8394 complex: 1.5 km swath, range compressed and RCM corrected, with noise | 64 MB |

Rows are range samples, columns are azimuth (slow-time) samples. `*.mat` files
in this folder are ignored by git.

# Conformance with the NASA/JPL processors

Each stage of the Rust engine is run on the same input as the NASA/JPL code it
ports, and the outputs are compared. A difference is fixed by matching the
reference's algorithm, never by a branch for one scene or a looser tolerance.

## Reference versions

| Package | Version | Used for |
|---|---|---|
| ISCE3 | 0.25.23 (0.25.24 changes product metadata only) | geometry, geocoding, RTC, NISAR |
| s1-reader | 0.2.6 | Sentinel-1 SAFE, TOPS corrections |
| COMPASS | 0.5.7 | OPERA CSLC-S1 |
| RTC | 1.0.5 | OPERA RTC-S1 |
| dolphin | 0.43.1 | phase linking, unwrapping, time series |
| DISP-S1 | 0.5.20 | OPERA DISP-S1 |
| pysolid | 0.3.4 | solid earth tide |
| SNAPHU | 0.4.1 (`snaphu-py`) | unwrapping |

They install together from conda-forge (Python 3.12), with the OPERA packages
from their GitHub tags. Set `PROJ_DATA` and `GDAL_DATA` to the environment's
own `share/proj` and `share/gdal`.

## Sentinel-1 CSLC against COMPASS

`s1_cslc.py reference` runs COMPASS on a one-burst SAFE, `geocode_safe` and
`corrections_safe` (examples of `dolphin-l1`) run ours, and `s1_cslc.py`
`compare`, `corrections` and `interferogram` compare them.

T020-041087-IW2, VV, 36.5 million pixels per date:

| | 2025-05-24 | 2025-06-05 | Interferogram |
|---|---|---|---|
| Pixels in one footprint only | 0 | 0 | |
| Phase difference, median (rad) | 3.9e-5 | 4.1e-5 | 4.4e-5 |
| Phase difference, 99th percentile (rad) | 4.7e-4 | 4.8e-4 | 6.3e-4 |
| Relative amplitude, 99th percentile | 2.0e-4 | 2.2e-4 | |
| 1 − correlation | 1.1e-5 | 1.1e-5 | |

Phase and amplitude are taken over the brighter half of the pixels.

## Terrain correction and covariance against ISCE3

`covariance.py reference` runs ISCE3's area-projection geocoding with terrain
correction to gamma0, and `covariance_safe` runs ours, on 30 × 12 km of
mountains in the same burst. Footprints are identical. Relative error, 99th
percentile: area factor 3.9e-6, power 2.5e-5, off-diagonal term 2.1e-5, looks
3.5e-5, gamma-to-sigma factor 2.8e-6.

## Terrain-corrected backscatter against OPERA RTC-S1

`s1_rtc.py reference` runs RTC-S1 with its default settings and
`backscatter_safe` runs ours, from the raw burst to 30 m gamma0. T020-041087-IW2
VV, 2025-05-24, 2.03 million pixels: identical footprint, relative error 5.1e-6
at the median, 2.6e-5 at the 99th percentile and 5.0e-3 at worst.

The shadow and layover mask agrees with ISCE3's `Rdr2Geo.topo` on all but 6 of
40.6 million radar samples. RTC-S1 does not leave shadow out of its averages,
although `apply_shadow_masking` is on: ISCE3 skips that test when it is also
given the valid samples.

## Displacement against dolphin

`displacement.py reference` runs dolphin with OPERA DISP-S1's production
parameters, the `dolphin` binary runs ours, and `displacement.py compare`
compares them. T034-071054-IW3 over Houston, 20 dates, one ministack, one
SNAPHU tile, 233 × 666 output pixels, dolphin's rounding of intermediate
rasters turned off:

| | Median | 99th percentile | Largest |
|---|---|---|---|
| Linked phase, last date (rad) | 7.1e-5 | 1.5e-4 | |
| Temporal coherence | 1.1e-4 | 2.4e-4 | 0.12 |
| Phase similarity | 1.9e-6 | 1.1e-5 | 0.25 |
| Displacement, last date (m) | 5.9e-8 | 3.3e-7 | 0.038 |

The 27,190 persistent scatterers are the same. SNAPHU puts at most 3.6e-5 of
the pixels of an interferogram on another cycle, 1.2e-5 on average: its
integer costs turn the last digits of the input into a different choice at
isolated pixels.

## NISAR interferogram against the InSAR workflow

`nisar_insar.py reference` runs `nisar.workflows` with its default settings and
`interferogram_rslc` runs ours, from two RSLCs to the layers of RIFG, RUNW and
GUNW. Track 142 frame 69, frequency A HH, 3000 × 3000 samples:

| | Median | 99th percentile | Largest |
|---|---|---|---|
| Geometric offsets (px) | 2.3e-6 | 2.5e-6 | 1.7e-5 |
| Refined offsets (px) | 2.3e-6 | 3.1e-4 | 9.4e-4 |
| Wrapped phase (rad) | 5.1e-6 | 1.2e-3 | 4.3e-3 |
| Coherence | 6.0e-7 | 3.3e-5 | 2.8e-4 |
| Unwrapped phase, geocoded (rad) | 4.8e-6 | 1.2e-3 | 3.9e-3 |

Footprints, connected components and sub-swath masks are identical and no
pixel is on another cycle. The refined offsets differ where templates were
filled by triangulation: a regular grid can be
split along either diagonal, and the workflow's own values move by up to 0.012
pixel when the grid is flipped.

The interferogram's ionosphere layer is not ported yet.

## NISAR terrain-corrected covariance against GCOV

`nisar_gcov.py reference` runs `nisar.workflows.gcov` with its default settings
at 20 m and `backscatter_rslc` runs ours, on the four polarisations of the same
window: 1.01 million pixels and all ten covariance terms. Footprints are
identical. Relative error over the ten terms, 99th percentile: at most 6.2e-5,
largest 3.5e-3; looks 3.9e-5; gamma-to-sigma factor 4.8e-7.

## NISAR ionosphere in displacement against DISP-NI

`nisar_ionosphere.py` runs `estimate_pair_ionosphere` of disp-nisar v0.4.0 on two
synthetic dates with the bands on different grids, one date without side-band data at
the reference pixel. `ionosphere_screens::tests::matches_disp_ni` holds ours to within
1e-4 rad of it on every pixel. The bands' own displacement is the workflow checked
above.

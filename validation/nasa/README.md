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

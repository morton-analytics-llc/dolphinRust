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

## Static layers against COMPASS

`s1_cslc.py reference --static` runs COMPASS's static workflow and
`static_safe` runs ours. T020-041087-IW2, 41.1 million pixels: the footprints
are identical, the layover/shadow masks differ at 33 pixels, and the line of
sight differs by at most 5.2e-6 at the 99th percentile.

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

The same comparison on the forested Lolo Creek crop of `oracle_parity.json`, 57 dates and
80 × 200 output pixels, shows how far low coherence spreads those last digits. dolphin is
compared with itself, with and without its rounding of the rasters it saves:

| | Ours against dolphin | dolphin against dolphin |
|---|---|---|
| Displacement, median (m) | 4.3e-7 | 0 |
| Displacement, 95th percentile (m) | 3.3e-4 | 1.6e-4 |
| Displacement more than a quarter cycle apart | 1.0 % | 0.6 % |
| Temporal coherence, 95th percentile | 9.1e-4 | 1.2e-3 |

`oracle_parity.py gate` holds both Montana crops to that in CI.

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

## NISAR against the published products

`nisar_public.py` compares with the products NASA publishes, made by its own
production runs. Track 142 frame 69, 2025-11-20, quad-pol, a 16 × 16 km window
of `dolphin nisar`'s output from the same RSLC:

| | Median | 95th percentile | 99th percentile |
|---|---|---|---|
| GSLC phase, HH (rad) | 0.055 | 0.14 | 0.23 |
| GCOV, largest of ten terms, 60 m cells (relative) | 0.0055 | 0.030 | 0.057 |
| GUNW unwrapped phase, 2025-11-20 to 2025-12-14 (rad) | 0.084 | 0.33 | 0.56 |
| GUNW coherence | 0.035 | 0.13 | 0.21 |

The GSLC grids and footprints are identical and the coherence between the two
is 0.998 in all four polarisations. No GUNW pixel is on another cycle. The
published runs use ISCE3 0.25.21 and NASA's edited Copernicus DEM; ours uses the
public one. Our GUNW comparison grid starts 21 m from theirs.

## Sentinel-1 rates against the published DISP-S1

`disp_public.py` chains the published DISP-S1 products to one series and compares
rates pixel by pixel. Houston, frame F08882, 91 dates from 2022-01-11 to
2025-01-31, a 19.5 × 5 km strip of burst T034-071054-IW3, 86,958 pixels that
NASA's mask trusts on 90% of the dates:

| | Median | 95th percentile | 99th percentile |
|---|---|---|---|
| Rate difference, median removed (mm/yr) | 0.42 | 1.47 | 2.53 |

The two 30 m grids are 10 m apart in x. Our run also fits the DEM error.

## Sentinel-1 rates against GNSS

`ground_rates.py` applies the station and pair rules JPL validates DISP-S1 with.
Western Houston, burst T034-071054-IW2, 25 × 14 km, the same 91 dates, settings
fixed before the run: **45 pairs of ten stations, 80% within 5 mm/yr (JPL asks for
more than 68.3%), median 1.2 mm/yr**. The stations' own rates run from −12.4 to
+6.2 mm/yr. The nine pairs beyond 5 mm/yr are the nine that include ADKS, which
rises 6 mm/yr where the radar and the stations around it do not. ADKS and NETP
are mounted on borehole extensometers ([HGSD 2019 report, appendix
B](https://hgsubsidence.org/wp-content/uploads/2020/06/2019-HGSD-2020-001-AGR-Appendix-B.pdf)),
whose inner pipe stands on a plug at the bottom of the hole, so they likely follow
the deep ground and not the sinking surface the radar sees. ADKS stays in the score:
the rule was fixed before the run.

The first strip, further east, cannot settle it: its four usable stations lie
together and move alike (six pairs, all within 5 mm/yr). Its other two fail JPL's
10 mm scatter limit. Relative to HSMN, along the line of sight, mm/yr:

| Station | GNSS | Published DISP-S1 | Ours |
|---|---|---|---|
| NETP (scatter 10.6 mm) | +8.5 | +1.7 | +2.1 |
| TSFT (scatter 37.5 mm) | −22.3 | −0.9 | −0.8 |
| RDCT | −0.1 | −1.7 | −1.6 |
| CSTE | 0.0 | −1.9 | −1.7 |
| SPBH | −0.5 | −2.1 | −1.9 |

At TSFT 126 coherent pixels within about 200 m do not show the station's movement. The gap at
NETP, an extensometer station, is in NASA's product too.

## Heights against lidar

Neither satellite has a NASA/JPL tomography product, so the heights are held to
USGS 3DEP lidar (`heights.py`). A scatterer above the DEM is imaged nearer the
satellite than it stands; each height is moved to where it must stand first.
Downtown Houston, T034-071054-IW3, 91 OPERA CSLCs, vertical resolution 50 m,
survey TX_Coastal_B1_2018, coherence at least 0.6:

| | Result | By chance |
|---|---|---|
| Spread on open ground (m) | 4.2 | |
| Dominant scatterers over 20 m standing on a surface that high | 99 % | 66 % |
| Upper of two scatterers over 20 m standing on a surface that high | 83 % | 47 % |
| Pixels with a second scatterer, surface over 60 m | 10.8 % | |
| Pixels with a second scatterer, surface under 10 m | 1.3 % | |

On the forested Lolo Creek crop one pixel in 8000 has one.

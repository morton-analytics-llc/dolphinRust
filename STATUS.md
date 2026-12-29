# dolphinRust: status

What the engine does, what it has been checked against, and what is open. Releases are in
[CHANGELOG.md](CHANGELOG.md); older progress notes are in this file's git history.

## What it does

- **Sentinel-1** (`dolphin cslc`): raw IW SLC bursts from the Copernicus Data Space to
  geocoded SLCs, static layers and terrain-corrected backscatter, as COMPASS and OPERA RTC-S1
  make them.
- **NISAR** (`dolphin nisar`): raw L1 RSLC to geocoded SLCs and terrain-corrected covariance, as
  ISCE3 and `nisar.workflows` make them. `dolphin pairs` writes dated pair products.
- **Displacement** (`dolphin run`): persistent scatterers, phase linking in ministacks, burst
  stitching, unwrapping, time-series inversion and velocity, as dolphin 0.43.1 runs under OPERA
  DISP-S1 and DISP-NI. `dolphin stream` and `update_displacement` add new dates without linking
  the finished ministacks again.
- **Corrections**, all optional: ionosphere (IONEX, or NISAR's two bands), troposphere (OPERA L4),
  solid earth tide and plate motion.
- **Beyond the NASA/JPL code**: per-pixel quality layers, DEM error, seasonal and step terms in
  the velocity fit, a second scatterer per pixel, a GPU backend for phase linking (off by
  default), and the native, tophu and whirlwind unwrappers. Native is the library default; the
  `disp_s1` and `disp_nisar` settings use SNAPHU, as OPERA does.

GroundPulse runs the engine in production from a pinned submodule. Merging here deploys nothing.

## Checked against NASA/JPL

[validation/nasa/README.md](validation/nasa/README.md) has the versions, methods and numbers:

- Sentinel-1 geocoding, static layers and backscatter against COMPASS, ISCE3 and RTC-S1
- displacement against dolphin, on one burst and on two stitched bursts, with one and with two
  ministacks, on one SNAPHU tile
- NISAR interferograms, covariance and ionosphere against `nisar.workflows` and DISP-NI
- NISAR products and Sentinel-1 rates against the ones NASA publishes
- Sentinel-1 rates against GNSS by JPL's rule, and heights against lidar

CI repeats the displacement comparison on two real Montana stacks (`validation/oracle_parity.py`)
and holds the native unwrapper to SNAPHU (`validation/native_unwrap_parity.py`).
[VALIDATION.md](VALIDATION.md) is the dated record of earlier checks.

## Not compared

- SNAPHU on more than one tile
- OPERA's published CSLC-S1 and RTC-S1 products
- the ionosphere layer of NISAR interferogram products, which is not ported

## Open issues

- [#325](https://github.com/morton-analytics-llc/dolphinRust/issues/325): one low-coherence date
  can leave a whole NISAR run without its ionosphere correction. Two estimates were
  measured against Sentinel-1 rates and neither was adopted.
- [#141](https://github.com/morton-analytics-llc/dolphinRust/issues/141): a validation run on a
  real multi-date NISAR stack.
- [#126](https://github.com/morton-analytics-llc/dolphinRust/issues/126): the 80 m GNSS control
  pair in Mexico City. The burst in use has no line of sight at either station, so it needs
  another one.

## Not built

`EagerLoader` block prefetch, a complex GeoTIFF writer, the spurt unwrapper and CRLB on the GPU.

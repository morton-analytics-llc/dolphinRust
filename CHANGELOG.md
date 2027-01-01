# Changelog

All notable changes to dolphinRust are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`correction_options.split_spectrum_smoothing_m`** smooths each NISAR date's ionosphere over a
  distance on the ground instead of DISP-NI's five pixels, as a mean of the pixels both bands
  measured, with the kernel of the NISAR project's ISCE3 dispersive filter (1.5 sigma each way).
  Unset, the estimate is DISP-NI's.

### Fixed
- **`DisplacementWorkflow::disp_nisar` uses DISP-NI's 0.15 PS threshold for a first stack**, as
  `disp_nisar/main.py` sets it when no compressed SLC is given (0.2 before). The split-spectrum
  ionosphere's side band keeps 0.2, as there.
- **The NISAR ionosphere uses only pixels inside both bands' validity masks.** The series are not
  masked yet when it is estimated, and it took what they hold outside the image as phase.

### Changed
- **The processing follows the NASA/JPL code stage by stage**, checked against it on the same
  input (`validation/nasa/README.md` has the versions and the numbers): Sentinel-1 geocoding
  with COMPASS's correction terms and signs, terrain-corrected backscatter as OPERA RTC-S1 and
  NISAR GCOV make it, NISAR interferograms as `nisar.workflows` makes them, and phase linking,
  unwrapping and inversion as dolphin 0.43.1 runs under DISP-S1. `DisplacementWorkflow::disp_s1`
  and `disp_nisar` are OPERA's production settings.
- **NISAR ionosphere in displacement runs is DISP-NI's.** `correction_options.split_spectrum_ionosphere`
  is now a flag. The side band goes through the whole displacement workflow and each date's two
  displacements are split into their dispersive and non-dispersive parts, smoothed over 5 pixels.
  The per-pair 10 km low-pass, its options, its summary file and the uncertainty it added to
  `velocity_sigma` are gone.
- **Backscatter and scattering products are terrain corrected.** `dolphin cslc` and `dolphin nisar`
  add each date's covariance, in GCOV's layout, to its file (`/backscatter`); `scattering_products`
  reads it and writes gamma0 and sigma0. beta0 and the uncorrected averages are gone.
- **Static layers carry ISCE3's layover/shadow mask over the whole burst**, as CSLC-S1-STATIC does.
  `layover_shadow_mask` is 0, 1 (shadow), 2 (layover), 3 (both) or 127 (not imaged);
  `layover_shadow_mask_area` and `area_normalization_factor` are gone.
- **A run that configures no interferogram network uses nearest-3**, as dolphin 0.43.1 does;
  it was single-reference.
- **Parity with dolphin is judged on every date's displacement** (`validation/oracle_parity.py`),
  with DISP-S1's settings on both sides.

### Removed
- **NISAR residual coregistration.** Dates are geocoded from the orbit, DEM and timing corrections
  alone, as NISAR GSLC is. `process_coregistered_stack`, `NisarStackRequest::reference`,
  `offsets.rs` and `processingInformation/coregistration` are gone.
- **Steps dolphin and DISP-S1 do not have.** Acquisition screening
  (`input_options.screen_incoherent_acquisitions`), ministack-junction and per-date cycle-step
  detection (`timeseries_options.write_cycle_step_diagnostics`), loop-closure masking and
  correction (`mask_unwrap_loop_errors`, `correct_unwrap_loop_errors`), the reference rules
  `coherent_support` and `largest_component_centroid` (`reference_selection`,
  `reference_coherence_floor`), phase-bias correction (`phase_linking.correct_phase_bias`), the
  frame ramp (`correction_options.nonlinear_ramp`), COFI-PL, heuristic quality, integer
  ambiguities, earthquake steps, temporal smoothness and the fixed-cube bundle. A config that
  still sets one of these options loads, and the option does nothing.

- **Phase linking over several polarisations** (`polarimetry.channels` and the options with it).
  Displacement uses the co-polarised channel, as DISP-S1 and DISP-NI do.

### Fixed
- **Coherence at a burst seam follows dolphin.** Where a later burst had linked phase but no
  temporal coherence, the stitched layer had none either; it now keeps the earlier burst's, as
  `gdal_merge.py` does. Each burst's ministacks are averaged before stitching, and a pixel without
  coherence in one of them has none in the average.
- **More than one ministack follows dolphin.** A pixel missing in any layer, the carried
  compressed SLCs included, is left out of the whole ministack, and phase similarity is taken over
  the last ministack's dates.
- **A run whose bursts are all excluded fails with a typed error that names them** (issue #294).
  When every burst was dropped as `globally_all_nonfinite` (no finite pixel in the processing
  window), `run_displacement` reported `cslc_file_list is empty`, which points at the stack
  builder rather than at coverage. It now fails with `CoverageError::EveryBurstExcluded`, whose
  message lists each reason with its bursts and the input file count, e.g. `every burst excluded:
  globally_all_nonfinite (2 burst(s): ...); 10 input file(s)`. `cslc_file_list is empty` is kept
  for a truly empty input list. Callers that matched the old message on this path need the new
  one.
- **SNAPHU components are regrown after the ambiguity transfer, and tiled SNAPHU takes dolphin's
  region parameters** (issue #302). dolphin v0.42 regrows connected components on the
  ambiguity-transferred phase with `MINCONNCOMPFRAC 0.0001` (`unwrap/_unwrap.py:565-573`);
  dolphinRust instead zeroed the labels of interpolated pixels. With the SNAPHU backend and
  `run_interpolation`, `dolphin_unwrap::regrow_conncomps` now runs SNAPHU's `REGROWCONNCOMPS`
  mode the way snaphu-py `grow_conncomps` does. On the Lolo Creek T173 interferogram
  20241211_20250221 (OPERA DISP-S1 config) the target goes from 1 component over 23.7k labelled
  pixels to 9 over 39.1k; dolphin has 32 over 41.4k. Other backends keep the label zeroing. Tiled SNAPHU now passes `TILECOSTTHRESH 500` and
  `MINREGIONSIZE 300` (`unwrap/_snaphu_py.py:136-138`). Untiled unwraps are unchanged: re-running
  the shipped SNAPHU inputs with snaphu-py and dolphin's parameters reproduces them bit for bit.
  The one-cycle offset on that interferogram remains and does not come from SNAPHU: dolphin masks
  outside `output_options.bounds` during phase linking (`workflows/wrapped_phase.py:583-596`),
  so its wrapped phase changes in the three output pixels at the target edge, where dolphinRust's
  versioned dependency halo keeps full-frame windows. Oracle:
  `oracle/gen_unwrap_snaphu_py_v042.py`.
- **DEM-error sensitivity on NISAR GSLC, and orbit interpolation** (eo#1113).
  `timeseries_options.estimate_dem_error` failed on every NISAR stack (`l1_nisar`,
  `nisar_gslc`): the sensitivity read the OPERA CSLC `/identification` and `/metadata/orbit`
  groups, which NISAR GSLC files do not have. NISAR granules now read the orbit under
  `/science/LSAR/GSLC/metadata/orbit` (`dolphin_io::read_nisar_orbit`) and the centre of the
  `frequencyA` grid (`read_nisar_center_lonlat`), and place the platform at that centre's
  zero-Doppler time, since a NISAR frame spans about 35 s of azimuth time. Orbit states are
  now cubic-Hermite interpolated from position and velocity; the linear chord between 10 s
  state vectors sat up to about 100 m inside the orbit arc, which enters `B⊥` whenever two
  dates fall at different fractions between their state vectors (NISAR's state vectors are on
  an absolute clock). On in-house Milltown T013D GSLC (2026-07-09, 2026-11-06) the sensitivity
  is −9.0e-5 m/m (B⊥ ≈ −47 m).

### Added
- **A second scatterer in the same pixel** (`timeseries_options.separate_scatterers`).
  `second_scatterer_height.tif` is its height above the dominant one and
  `second_scatterer_power.tif` its relative power, from the second eigenvector of the pixel's
  covariance (CAESAR), with its own rate and yearly cycle fitted beside its height. The dominant scatterer's own height over the DEM is `dem_error.tif`.
- **Spatial phase coherence and adaptive neighborhood sizing kernels, a research layer** (issue
  #269; Heimpel, Hajnsek & Frey, arXiv:2611.20125). `spatial_coherence` in `dolphin-shp` gives
  the corrected spatial phase coherence `Q = (N·S − 1)/(N − 1)` of two pixels' unit-phasor series,
  the neighborhood SPC mask statistic over the direct neighbors (Eq. 14), the phase coherence
  indicator from a 24-pixel ring beyond the speckle correlation length averaged over `5×5`
  (Eq. 15), and the PCI-scaled search window `τ = 1 − η′(1 − τ_min)` with its `n_min`-nearest
  support (Eqs. 16–17). Library kernels only: no `ShpMethod`, no config field, and the
  per-sensor mask threshold and null quantile are left to the caller. Pinned by closed-form SPC,
  neighbor-count, ring-parity and lattice-point fixtures (`spatial_coherence_contract.rs`).
- **Earthquake step dates from the USGS ComCat catalog, a research layer** (issue #268;
  LiCSBAS v1.16/v1.17 earthquake offsets). `earthquake_steps` in `dolphin-timeseries` builds the
  FDSN event query URL for an AOI bounding box and acquisition window, parses ComCat's GeoJSON,
  and turns events at or above a caller-set magnitude and no deeper than a caller-set depth into
  `velocity_step_dates` entries: one per inter-acquisition gap (two events in one gap would be
  identical Heaviside columns), none outside the acquisition span (a constant column), each
  dated by the largest event's UTC day clamped strictly inside its gap so a few seconds of orbit
  jitter cannot move an acquisition across the step. On a noiseless 10-acquisition fixture with
  three steps the selected dates recover the rate to 1.3e-12 mm/yr and each step to within 1.3e-13
  (contract 1e-8); the raw event day for an event early on an acquisition day misassigns
  that acquisition and misses the rate by 213 mm/yr. Library API only: no config field or workflow
  stage calls it, and nothing fetches over the network.
- **Gaussian-weighted multilook covariance with Kish's effective number of looks, a research
  layer** (issue #177; dolphin v0.42.8 PR #734). `gaussian_weights` in `dolphin-shp` returns
  dolphin's fixed `(win_h, win_w)` Gaussian window (`σ = half/2`, center zeroed, sum 1) and
  `effective_number_of_looks` returns `(Σw)²/Σw²`, which is the neighbor count for a boolean
  mask. `estimate_stack_covariance_weighted` in `dolphin-phaselink` forms
  `Σw z_i z_j* / √(Σw|z_i|² Σw|z_j|²)` with that window. Library kernels only: there is no
  `ShpMethod::Gaussian` and the fused/GPU engine still takes boolean SHP masks. Pinned by
  closed-form window, ENL and weighted-coherence fixtures (`gaussian_contract.rs`).
- **StaMPS-style iterative PS selection and proximity weeding, a research layer** (issue #148;
  Hooper et al. 2004, 2007; not in dolphin). `select_ps_stamps` in `dolphin-ps` takes candidates
  at a relaxed `D_A < 0.4`, estimates each candidate's temporal coherence `γ` from its
  single-reference interferograms against the leave-one-out, `γ`-weighted window phasor sum of
  the other candidates (the spatially correlated deformation and atmosphere), iterates until the
  RMS change in `γ` is below 0.005, keeps `γ ≥` a caller threshold, and thins the result with
  `weed_by_proximity` (most coherent first, Chebyshev radius 1 by default). It is a library
  kernel only: `ps_options` and the pipelines still select PS by single-pass `D_A`, and the
  look-angle (DEM-error) term of StaMPS's `γ` is not estimated. `stamps_contract` pins `γ = 1`
  within 1e-9 for phase-stable candidates under an arbitrary common phase, `γ = 0` within 1e-9
  for an amplitude-stable impostor that `D_A < 0.25` admits, and the weeding invariants.
- **Estimator-agnostic heuristic phase-linking quality coefficients, a research quality layer**
  (issue #145; Heimpel, Hajnsek & Frey, arXiv:2510.24512v2; not in dolphin). `eigen_quality` in
  `dolphin-phaselink` returns the goodness-of-fit coefficient (the ED objective normalized by
  the Table 2 bounds and rescaled above the Table 3 white-noise floor) and the ambiguity
  coefficient (primary against second eigenvalue, `μ = 1/3`) for equal-weighted ED and
  ML-weighted ED (EMI, with EMI's regularized `Γ`); `closure_phase_coefficient` and
  `weighted_closure_phase_coefficient` give the a priori triplet-closure coefficients. CW-ED
  (CAESAR) is left out because the paper's published CW-ED noise floor only reproduces with
  `f_max = N`, not its own Table 2 bound `λ_max(|T|)`; dolphin's EVD (`|T| ⊙ |T|` weights) has no
  published floor. It is a library kernel only: no pipeline output carries these layers yet.
  `heuristic_quality_contract` pins exact unit coefficients on consistent coherence, exact
  `γ_A = 1` on a rank-one `Φ` and `γ_A = 0` on two identical incoherent blocks, hand-computed
  closure triplets, and the published EW/ML noise floors against Monte Carlo white noise to 0.02.
- **Geometry provenance records the caller-asserted DEM product identity** (issue #131, eo#483
  Table 5). New `correction_options.dem_product` (`name`, and optionally `surface_model`
  `dsm`/`dtm`, `vertical_accuracy {value_m, statistic: rmse|le90|le95}` and `validity_epoch`)
  is copied verbatim into `GeometryProvenance` as `dem_product_name`, `dem_surface_model`,
  `dem_vertical_accuracy_m`, `dem_vertical_accuracy_statistic` and `dem_validity_epoch`. None
  of these can be read from a GeoTIFF's geotransform or CRS, so dolphinRust records what it is
  told and infers nothing: each field's provenance names its config key with method
  `caller-asserted`, and an unasserted attribute is absent with its own reason. The block
  describes the correction DEM and is refused without `dem_file` or `nisar_ellipsoidal_dem_file`,
  with a blank name or epoch, or with a non-finite or non-positive accuracy. Unset by default and
  omitted from serialized configs while unset. Schema bumped to
  `dolphinrust-geometry-provenance/8`, method version `8.0.0`; the fixed-cube semantic gate in
  `temporal_covariance_product` pins the new pair.
- **COFI-PL covariance-fitting phase linking, a research estimator beside EVD/EMI** (issue
  #106; Vu et al., arXiv:2403.08646; not in dolphin). `process_coherence_matrix_cofi` and
  `refine_phase_cofi` in `dolphin-phaselink` fit `Ψ̃ ⊙ wwᴴ` to the coherence over unit-modulus
  `w` with the least-squares (`M = −C ⊙ |C|`) or Kullback–Leibler (`M = Ψ̃⁻¹ ⊙ C`, `Ψ̃` as EMI's
  `Γ`) criterion, by Majorization–Minimization `w ← exp(j∠((λ_max I − M)w))` from the EVD or EMI
  phase. It is a library kernel only: the phase-linking config and the fused, sequential and
  GPU paths still run EVD/EMI. `cofi_contract` pins exact recovery of `θ` from a zero-phase
  start on `C = Ψ ⊙ θθᴴ` (KL objective equal to the Fiedler bound `n`) and torus stationarity
  with no objective increase on sample coherences.
- **CF-1.8 grid mapping and dimension scales in the CSLC, GSLC and static-layer HDF5 files**
  (issue #296). `projection` now carries `grid_mapping_name`, `spatial_ref` and `crs_wkt` (WKT
  from GDAL) beside `epsg_code`; every raster on the grid names it in `grid_mapping`; the x/y
  coordinate vectors carry `standard_name`/`units`/`long_name` and are HDF5 dimension scales
  attached to the raster axes, as OPERA CSLC-S1 and NISAR GSLC write them. GDAL's netCDF driver,
  xarray and MintPy now read the CRS and geotransform. Complex layers such as `/data/VV` need
  netCDF-C 4.9.3 or later; older stacks read them from the real-valued layers on the grid.
  Metadata only; pixel values are unchanged. The `H5DS` attributes are written with the core
  HDF5 library, so no `hdf5_hl` link is needed.
- **DEM error and its one-sigma in `DisplacementOutput`** (eo#1113). With
  `timeseries_options.estimate_dem_error`, `DisplacementOutput` carries `dem_error_m` and
  `dem_error_sigma_m`, both metres relative to the reference point's own height error.
  The sigma is the independent-residual conditional OLS standard error of the DEM-error
  coefficient, `sqrt((GᵀG)⁻¹_kk · SSE / (n − p))`, from the same design matrix, residuals,
  gate (`write_velocity_uncertainty`) and code as `velocity_sigma`; it is also written to
  `dem_error_sigma.tif` beside `dem_error.tif`. The design is MintPy `dem_error.py`'s
  (Fattahi & Amelung 2013) phase-history OLS, `[B⊥/(R sin θ), 1, t, …]`, with the same sign
  (positive is a scatterer above the DEM, appearing as motion toward the satellite) but without
  the acquisition-0 gauge row. MintPy reports no uncertainty for this term. Off by default, and
  outputs with it off are unchanged.
- **Opt-in shape-consistency SHP refinement** (issue #109). `phase_linking.shp_method: glrt_shape`
  (`ShpMethod::GlrtShape`) runs the whole-stack GLRT, then keeps a neighbour only if its
  unit-normalised complex series in the ministack fits the complex angular central Gaussian
  shape of the selected set (`dolphin_shp::refine_neighbors_shape`; Yao, Frery & Balz,
  arXiv:2509.12700), at α = 0.05. The threshold is the exact quantile (Imhof integral) rather
  than the paper's Monte-Carlo bootstrap; it matches the closed-form tail to 1e-8. On the #109
  synthetic window (amplitude-matched class B, ζ = .6, η∞ = .05, 3 rad ramp, among class-A
  ζ = .95, η∞ = .2) GLRT keeps 0.888 of class B; the refinement keeps 0.053 of B and 0.970 of
  A, and rejects 0.032 of a homogeneous window. `glrt` stays the default; outputs under every
  existing method are unchanged. Not a dolphin method.
- **JPL rapid GIM fallback for the S1 ionospheric range delay** (eo GPF-02).
  `dolphin_l1::gim::GimClient::fetch` tries the JPL final map (`JPL0OPSFIN`, then legacy `jplg`)
  and, when CDDIS has none yet, the rapid map (`JPL0OPSRAP`, then legacy `jprg`), as OPERA's
  staging does. The final map lags about three days; the rapid map is out within a day, so a new
  pass no longer waits for it. `fetch` returns a `GimFile` naming the product; `StackOutput`
  carries `gim_product` per date (read back from `tec_file` for dates already current); and a
  cached rapid map is replaced once the final one is published. `GimClient::with_token` lets a
  host pass its own Earthdata token, so the run-time maps can come from this one fetcher.
  Rapid against final on the 16 S1 passes over the GroundPulse AOIs with both (T20, T173, T122,
  2026-09-27..11-29, 36 pass-AOI pairs): ΔVTEC mean +0.23, max 0.47 TECU; slant range delay
  difference max 0.77 cm = 0.0033 of a 2.33 m range pixel (the plan estimated under 0.05).
- **Opt-in incoherent-acquisition screen** (issue #274). With
  `input_options.screen_incoherent_acquisitions` (off by default; omitted from serialized configs
  while off), batch displacement runs drop, before phase linking, every acquisition whose phase is
  decorrelated from all of its temporal neighbours (`dolphin_workflows::acquisition_screening`):
  the best-neighbour 90th-percentile windowed coherence, less the same quantile at a decorrelating
  shift, below half the stack median. Screened files are listed in
  `DisplacementOutput::screened_acquisitions`, and every per-date output covers only the kept
  acquisitions. On the 57-date Missoula oracle-parity fixture it drops exactly the S1D
  2026-06-01 acquisition (excess 0.053 against a stack median of 0.443). Every interferogram then
  unwraps in at most two components (the four that touched 06-01 had 2–9), and dolphinRust's
  cycle-step fraction falls from 31.0% to 26.6% of valid pixels. The oracle-parity gate gains an
  `acquisition_screen_on` arm.
- **Opt-in integer LAD inversion** (issue #178). `dolphin_timeseries::invert_stack_l1_integer`
  ports dolphin v0.42.8's shared-threshold rounding (PR #743): integer-cycle edge observations
  are solved with the existing L1/ADMM, then every date is rounded with one common threshold,
  which never increases the LAD objective. Array API only; the displacement workflow and
  `invert_stack_l1` are unchanged. Matches dolphin's `_round_ambiguities` on 250 random cases
  (identical roundings, objective difference 0).
- **Time-varying frame ramp removal** (eo #582). `correction_options.nonlinear_ramp` (off by
  default; omitted from serialized configs while off, so existing correction digests are
  unchanged) runs `dolphin_corrections::ramp::remove_nonlinear_ramp` after the atmospheric
  corrections: the per-date plane of the temporally detrended series, fitted on valid pixels with
  temporal coherence at least 0.7. Per-pixel linear rates are unchanged by construction. On eo's
  Houston full-data site against 12 NGL pairs it cut the detrended InSAR-GNSS residual from 14.46
  to 7.88 mm (T034) and 10.10 to 5.89 mm (T143), with no pair worse and the mean rate error down
  (receipt `eo/md/reports/full-data-site-2026-11/atmos/ramp-engine.json`).
- `dolphin-corrections` examples `station_corrections` (solid-earth tide and IONEX delay at single
  points through the workflow's own functions) and `ramp_export` (the ramp removal on a validation
  export), for scoring against GNSS without rerunning a stack.
- Contract test for the solid-earth tide through the NISAR `radarGrid` LOS cube (eo #876).
- **Raw NISAR front end** (issue #230, NISAR half). `dolphin nisar` builds the geocoded NISAR
  stack from raw L1 RSLC (`NISAR_L1_RSLC_PROVISIONAL_V1`) in Rust: windowed HTTP range reads of
  the RSLC through ASF's signed URL, native-Doppler baseband sinc interpolation (937–968 Hz
  centroid on a zero-Doppler grid), left-looking geometry, NISAR TEC ionosphere (range and
  azimuth) and solid-earth tide timing corrections, JPL's 40 m GSLC lattice, written in the NISAR
  GSLC layout with LOS cube, mask, static layers and grid DEM. New `input_type: l1_nisar`
  refuses JPL GSLC files; `nisar_gslc` is now for backtests only. Against JPL GSLC on Las Vegas
  (track 5 A frame 20, 5 dates, 2048×2048 px): per-date |γ| ≥ 0.99998 (A) / 0.99992 (B), zero
  offset, interferogram phase difference 0.016–0.021 rad (A) / 0.002–0.004 rad (B). Receipts in
  `validation/results/issue230_raw_front_end/*nisar*`. `dolphin-io::read_nisar_rslc`, which
  read GSLC, is renamed `read_nisar_grid`.
- **Houston before/after for the integer loop-closure correction** (issue #142,
  `validation/issue142_houston_loop_closure.py`, receipt in
  `validation/results/issue142_houston_loop_closure/`). On the cropped Houston T034-071054-IW3
  burst of the #192 recipe (91 real OPERA CSLC dates, bandwidth-2 network, native unwrapper),
  the loop-closure gate drops the valid fraction from 0.904 to 0.823. Gate plus
  `correct_unwrap_loop_errors` brings it back to 0.893, recovering 86.6% of the pixels the gate
  masks. The three GNSS stations stay 25/25 valid in every arm, and their station-pair LOS rate
  error vs GNSS is unchanged (mean 0.72 mm/yr).
- **EDL token from repo-env credentials** (issue #229). `validation/edl_token.py` gives
  every fetch script the pasted `GP_EARTHDATA_TOKEN` while its JWT is unexpired, and otherwise
  the live token from EDL `find_or_create_token` using `EARTHDATA_USERNAME`/`EARTHDATA_PASSWORD`.
  The netrc fallback in `fetch_real.py` is removed.
- **Persistent-scatterer selection and fill, opt-in** (issue #232). `ps_options.enabled: true`
  (default `false`, a forward divergence: dolphin always runs PS) selects PS by amplitude
  dispersion below `ps_options.amp_dispersion_threshold`, and PS cells take the brightest PS's
  referenced phase and temporal coherence 1 (dolphin `fill_ps_pixels`).
  `phase_linking.mask_input_ps` leaves PS pixels out of covariance. Selection is causal: each
  ministack uses exact running amplitude statistics (`dolphin_ps::AmplitudeStats`, Chan
  pairwise merge) over every date up to its end, carried in `SequentialState`. So an NRT
  update is bit-identical to a full rerun. Per-burst `ps/<burst_id>/{ps_pixels,amp_dispersion,amp_mean}.tif`
  are written on the native grid. On the real 30-date T100 cohort the merge matches one-shot
  `calc_ps` exactly, NRT resume matches a full run bit for bit, the tiled CLI's PS mask
  matches an independent numpy D_A with zero flips, and default-config outputs are
  byte-identical to the previous release. PS is refused with
  `phase_linking.write_covariance_operator` (#233).
- **Opt-in whirlwind unwrapper** (issue #169). `unwrap_method: whirlwind` now runs
  `whirlwind-core` (Scott Staniewicz's Rust minimum-cost-flow unwrapper, BSD-3-Clause OR
  Apache-2.0, git dependency pinned to its v0.10.0 tag) in-process through a new
  `WhirlwindBackend`. Phase comes from `unwrap_linear`, and component labels from
  `components_snaphu`. It was previously refused at validation. On the real MMX1 common frame
  (12 interferograms, 352x2217) it matches SNAPHU to 0.0058–0.0729% per component (gate 0.5%)
  in 5.8 CPU-s, against 36.3 CPU-s for native with production tiles. On the synthetic dense
  1024² `unwrap_bench` it uses 8.9–10.1 CPU-s against native's 12.2–13.3 with production tiles
  (16x16), or 417 untiled. `snaphu_options` cost, init method and tiling must stay at their
  defaults with this backend. The default stays `native`. `unwrap_bench` accepts
  `BACKEND=whirlwind`.
- **`dolphin pairs` subcommand, coherence mode.** `dolphin pairs --config <yaml>` with
  `mode: coherence` writes the pair coherence `|Γ_ij|` for a planned set of acquisition
  pairs, one COG per pair named `coherence_<refYYYYMMDD>_<secYYYYMMDD>.tif`. `|Γ_ij|` comes
  from `estimate_stack_covariance` with the phase-linking `half_window` and `strides`
  semantics, so it is the off-diagonal phase linking computes and then discards; the
  contract test matches it to the full-stack covariance to max |Δ| < 1e-6 on the real
  cropped Mexico City stack. Pairs are either listed explicitly or formed from every
  date-ordered pair whose calendar-day baseline is within `tolerance_days` of a
  `pair_class_days` entry, so a gap in a 12-day series forms no pair across it. Each COG
  carries `REFERENCE_ACQUISITION_ID`, `SECONDARY_ACQUISITION_ID`, `REFERENCE_DATE`,
  `SECONDARY_DATE`, `TEMPORAL_BASELINE_DAYS` and `LAYER`. A `pairs.json` index lists each
  pair's IDs, dates, files and sha256. Optional EPSG:4326 `bounds` go through the same
  bounded-read planning as displacement runs. All acquisitions must share one grid. OPERA
  CSLC only: `input_type: nisar_gslc` fails with an explicit error.
- **`dolphin pairs` interferogram mode: NISAR split-spectrum ionosphere correction.**
  `mode: interferogram` with `input_type: nisar_gslc` forms the `frequencyA` and
  `frequencyB` interferograms `ref · conj(sec)` (the `tests/sign_convention.rs` order),
  multilooks A onto the B grid by complex averaging, unwraps both with SNAPHU, aligns B's
  integer cycles to A, estimates the ionosphere in the A interferogram with the
  main/side-band split-spectrum kernel, low-pass filters it within each connected component
  at `ionosphere_lowpass_wavelength_m`, and subtracts it. Per pair it writes
  `unwrapped`, `ionosphere`, `corrected`, `coherence` and `connected_components`; once per
  run it writes a three-band (east, north, up) ground→sensor `los_enu.tif` from the radarGrid
  LOS cube (`nisar_geometry_group`, `nisar_ellipsoidal_dem_file`). Layers add the
  `REFERENCE_CRID`, `SECONDARY_CRID`, `CENTER_FREQUENCY_A_HZ`, `CENTER_FREQUENCY_B_HZ`,
  `WAVELENGTH_M`, `IONOSPHERE_METHOD=split_spectrum_main_side_band` and `PHASE_SIGN` tags, and
  `pairs.json` gains a per-pair coherence ≥ 0.2 fraction, median coherence and ionosphere
  std, plus the `los_enu` file. `corrected` is computed in f32 from the written `unwrapped`
  and `ionosphere`, so `corrected − (unwrapped − ionosphere)` is exactly 0. `frequencyB`
  must be an integer multilook of `frequencyA`, and `strides` must equal those looks. A
  product without `frequencyB` is refused with `PairsError::MissingFrequencyB`. On a 256²
  synthetic two-band pair a planted ionosphere screen is removed to 2.4e-3 rad RMS.
  SNAPHU unwraps the two bands independently, so each connected component can carry its own
  integer-cycle offset between them, and one cycle in B moves the estimate by about 73 rad at
  NISAR L-band carriers. Before estimating, `align_side_band_cycles` computes, per
  connected component `c` of the A `connected_components` layer, `k_c = round(median((φ_B −
  (f_B/f_A)·φ_A) / 2π))` over the component's pixels where both bands are valid, and sets
  `φ_B ← φ_B − 2π·k_c`. The A labels are used because they are the written layer and A,
  multilooked from the wider band, is the better-unwrapped of the two. `pairs.json` records
  each component's `k` and `pixel_count` under `side_band_cycle_alignment`. This removes the
  inter-band ambiguity only; each component's absolute offset against ground truth remains
  and is left to downstream anchoring. With +1 and −2 cycles planted on B in two components
  of a synthetic pair, the kernel returns `k = 1` and `k = −2` and the ionosphere residual is
  under 0.01 rad RMS. Pixels outside every A connected component (SNAPHU label 0) are NaN in
  `ionosphere` and `corrected` (`unwrapped` and `coherence` are unchanged) and get no `k`;
  `pairs.json` reports `in_component_fraction`, the share of valid pixels inside a component.
  The low-pass is a normalized convolution, `G∗(x·m) / G∗m` with `m` the component's finite
  pixels, run separately per component on a field zero-padded by 3σ per axis, so offsets do not
  bleed across component edges or wrap across the image, and a valid `0.0` is data rather
  than nodata (the previous filter zero-filled and treated exact zeros as gaps). A pixel
  whose normalized weight `G∗m` is below 0.25 is NaN: a straight component edge sits at ½
  and a convex corner at ¼, so slivers narrower than about 0.6σ and islands much smaller
  than the filter scale are dropped. A smooth screen next to a 16×16 hole is recovered to
  5.6e-3 rad, and two abutting components with constant offsets keep them to 1e-9 rad.
  `σ_y` and `σ_x` are derived separately from the cutoff and the output grid's own y and x
  spacings (from the geotransform), so the cutoff holds in metres on anisotropic NISAR grids
  (e.g. 5 m × 40 m); the previous single σ from the geometric-mean spacing made the filter
  about 2.8× too narrow along y and 2.8× too wide along x there. On a 5 m × 40 m grid a
  sinusoid at the cutoff wavelength comes out at the half-power gain 1/√2 along both axes.
  B unwrapping slips that do not follow an A component boundary are removed per pixel
  (`correct_side_band_cycle_slips`): with `d = (φ_B − r·φ_A)/2π` and `d₀` the component's
  circular-mean cycle fraction, `k₁ = round(median_w(d) − d₀)`, then a re-wrap against the
  window median of the corrected field, over a ±100 m window of same-component pixels.
  `side_band_cycle_alignment` gains `cycle_slip_pixel_count`. A half-component one-cycle
  slip plus a two-cycle island under ±0.6 rad noise is restored to 1e-9 rad. On a real
  dual-band 12-day pair one in-component B slip had left a 72 rad step (low-passed
  ionosphere std 34 rad, about ten times the expected deformation phase); with the
  correction the std is 0.45 rad over the same 51% in-component area. Intersecting the A and
  B label maps instead also removed the step but kept only 5.6% of the scene, because
  SNAPHU leaves most of B at label 0.
- **Residual DEM-error term in the velocity fit** (issue #143). With
  `timeseries_options.estimate_dem_error`, the joint WLS velocity model gains one column
  `B⊥(t) / (R sin θ)` (Fattahi & Amelung 2013), scaled into LOS phase by `−4π/λ`. `B⊥(t)` is
  the along-track-corrected perpendicular baseline from acquisition 0 at the first granule's
  burst centre, from the CSLC orbits at each granule's mid zero-Doppler time. `R` and `θ` are
  the reference platform's slant range and incidence there. The fitted coefficient is
  published as `dem_error.tif` in metres relative to the reference point, and the rate no longer
  absorbs the baseline-correlated height error. The geometry is evaluated at the burst centre, so
  the height scale is up to about ±10% off at the burst's range edges; the sign and size are
  tested against directly computed ranges for a raised scatterer. Off by default. Requires OPERA CSLC inputs and `input_options.wavelength`, and
  fails the run if any granule's orbit metadata cannot be read.
- **Geometry provenance records the CSLC-shaping DEM dataset identity** (issue #167, eo#483
  Table 5). `GeometryProvenance` gains `cslc_dem_source`, read from
  `/metadata/processing_information/inputs/dem_source` on every `cslc_file_list` and
  `correction_options.geometry_files` (CSLC-S1-STATIC) granule — the DEM that shaped the CSLC
  phase itself, distinct from the existing `dem_grid_spacing_x`/`_y`/`_units`/`dem_vertical_datum`
  fields, which describe the *correction* DEM (`correction_options.dem_file` /
  `nisar_ellipsoidal_dem_file`; their doc comments now say so explicitly). Values are trimmed of
  NUL padding and incidental whitespace and required byte-identical across every granule; a
  missing or unreadable key names the offending granule, a disagreement reports the distinct
  value count, and NISAR GSLC input is explicit "not implemented" — none of this is ever
  defaulted. Schema bumped to `dolphinrust-geometry-provenance/7`, method version `7.0.0`; the
  fixed-cube semantic gate in `temporal_covariance_product` pins the new pair. New
  `dolphin-io::read_cslc_dem_source`. **Caveat:** the committed real T144 CI fixture
  (`geomprov_ci_cslc.h5`) carries no `inputs` group at all, so the exact key path is unverified
  against this repository's one real sample; the contract tests cover the absence path
  explicitly, and a `#[ignore]`-gated real-data test is ready for when real T035 granules are
  staged.
- **Geometry provenance discloses which corrections ran and the velocity time-function
  model** (issue #130). `GeometryProvenance` gains `corrections_applied` (stable names —
  `solid_earth_tide`, `plate_motion`, `ionosphere`, `troposphere`, `layover_shadow_mask` — in
  that order, empty when none ran) and `time_function_model` (composed as `linear`,
  `linear+seasonal`, `linear+seasonal+step(N)`, `linear+relaxation(N)`), both derived
  deterministically from `CorrectionOptions`, `layover_shadow_mask_files`, and
  `TimeseriesOptions`. Unlike the sourced-from-metadata fields above, there is no absent case —
  every run can state these with certainty. Schema bumped to
  `dolphinrust-geometry-provenance/6`, method version `6.0.0`; the fixed-cube semantic gate in
  `temporal_covariance_product` pins the new pair. Records older than `/6` deserialize the two
  new fields as `[]`/`""` (historical placeholders, not a reconstruction of that run).
- **Integer-cycle correction of unwrap errors from loop closure** (issue #142). The new
  `timeseries_options.correct_unwrap_loop_errors` (off by default; requires
  `mask_unwrap_loop_errors`) solves each pixel, before the loop-closure gate, for the integer
  `2π` cycles that close every triangle with the smallest total change (Yunjun et al. 2019,
  MintPy's `unwrap_error_phase_closure`) and adds them back; the gate then runs on the
  corrected stack as QC. The L1 solve is exact (min-cost circulation over the date graph) and
  a pixel is corrected only when its minimal correction is unique; ties, unevaluable loops,
  misclosures more than a quarter cycle from an integer, and inconsistent misclosures are left
  alone for the gate. Needs every sequential pair and the fan triangles a bandwidth or
  temporal-baseline network has; other networks fail before unwrapping. Writes
  `loop_closure_correction_status.tif` and `loop_closure_corrected_count.tif`;
  `loop_closure_worst_cycles.tif` is then the residual closure after correction.
  `PublicationQuality` gains `closure_corrected_pixels`, `closure_uncorrected_pixels` and
  `closure_corrected_per_band`, and the covariance unwrap-branch digest distinguishes a
  corrected branch.
- **Pre-unwrap interpolation** (`unwrap_options.run_interpolation`, dolphin's option and
  defaults: `max_radius: 51`, similarity/correlation cutoff `0.3`, 20 neighbours, alpha
  0.75). Each network interferogram's wrapped phase is interpolated from coherent neighbours
  before the unwrapper (dolphin v0.35.0 `interpolate`, matched to its oracle), and the solved
  whole-cycle ambiguities are transferred back onto every pixel's own wrapped phase, so the
  interpolated values feed the unwrapper only. Interpolated pixels carry no connected-component
  label in that interferogram, so interpolation never adds unwrap support (in place of dolphin's
  unported SNAPHU component regrow). A nonzero
  `interpolation_similarity_threshold` masks on phase similarity (computed for this purpose
  when `write_phase_similarity` is off), otherwise on per-ifg correlation.
  `unwrap_interpolated_count.tif` records, per pixel, how many interferograms were
  interpolated there. Off by default; off is the unchanged code path.
- **Datum adjustment across overlapping bounded windows** (issue #153).
  `dolphin_workflows::estimate_window_datum` takes N bounded windows from one burst stack
  (`DatumWindow`, built from a `DisplacementOutput`) and returns a constant offset per window
  for each displacement date plus a velocity offset, which put every window on one anchor's
  datum. It is a coherence-weighted least-squares adjustment over all overlaps, with weight
  `γ_a·γ_b` per shared pixel, and is anchored either to one window or to externally supplied
  anchor values. Per-overlap residual median and MAD are returned so callers can reject a bad
  seam. Pixels outside a window's reference unwrap component (#152) are excluded. Typed
  `DatumError`s cover a disconnected overlap graph, an overlap below
  `min_overlap_pixels`, and incompatible windows (date list, CRS, spacing, lattice).
- **Unwrap components for bounded runs** (issue #152). A bounded (`output_options.bounds`)
  run labels each target pixel with its joint unwrap component: pixels share a component
  when they carry the same nonzero connected-component label in every interferogram, so the
  unwrapper's own connectivity rule and correlation threshold define it, and relative
  displacement inside a component has no 2π ambiguity. `DisplacementOutput::unwrap_component`
  carries the labels (0 = none) and `unwrap_component.tif` holds them. The bounds provenance
  in `geometry_provenance.json` gains `unwrap_components` (component count, labelled pixels,
  largest-component and reference-component target fractions, reference component), and
  `AOI_PROCESSING_VERSION` moves to `1.1.0`. A new opt-in
  `output_options.min_reference_component_fraction` fails the run with
  `BoundsError::DisconnectedTarget` when less of the target shares the reference's component.
  Full-frame runs are unchanged.
- **Ministack-junction step diagnostic** (E4, 2026-09-15). On the raw inverted series —
  after `solve_time_series`, before corrections and the spatial reference — each pixel's
  phase step from the last date of one ministack to the first of the next, minus the median
  step of its unwrap connected component, in cycles. Frame statistics per boundary (fraction
  of pixels over 0.25 / 0.5 / 0.75 cycle, the share that rounds to a whole cycle, and the
  share whose wrapped step exceeds a quarter cycle) are always written to
  `geometry_provenance.json` as `ministack_junctions`; the new
  `timeseries_options.write_cycle_step_diagnostics` (off by default) also writes one
  `junction_step_cycles_NN.tif` per boundary. In a closure-exact network the wrapped
  linked-phase step is exactly the fractional part of this step, so the split separates a
  phase-linking junction defect from an unwrap integer without a second layer.
- **Per-date integer-cycle step detector** (E4, 2026-09-15; `dolphin-timeseries::cycle_steps`).
  On the same raw inverted series, for each date and pixel: the residual of the pixel's step
  against the median step of its same-component neighbours in a 5×5 window; a residual within
  0.25 cycle of a non-zero whole cycle is a detected step. Closure-consistent integer
  inconsistencies are invisible to the loop QC (every loop closed on block 1) but visible
  here. Nothing is corrected: `cycle_step_flag.tif` (per-pixel count of detected steps,
  also `DisplacementOutput::cycle_step_flag` and
  `PublicationQuality::cycle_step_flagged_pixels`) lets the host mask or annotate, and
  `geometry_provenance.json` records the rule parameters and per-date fractions (flagged,
  still-offset, and over-half-cycle) as `cycle_steps`. With
  `timeseries_options.write_cycle_step_diagnostics` the per-date `cycle_step_NN.tif` are
  written too.
- **DEM identity in geometry provenance** (issue #118, eo #483). `geometry_provenance.json`
  now records `dem_grid_spacing_x` / `dem_grid_spacing_y` (from the DEM's own affine
  geotransform), `dem_grid_spacing_units` (the DEM CRS's unit name — `degree` or `metre`,
  so a spacing is never unit-ambiguous), and `dem_vertical_datum` (the vertical CRS name,
  e.g. `EGM96 height`). Read from whichever elevation raster the run configures
  (`correction_options.dem_file`, falling back to `nisar_ellipsoidal_dem_file`). Nothing is
  inferred: a DEM with no vertical CRS leaves `dem_vertical_datum` null with an explicit
  absent reason rather than asserting ellipsoidal heights, and no DEM at all marks all four
  fields absent. Schema bumped to `dolphinrust-geometry-provenance/5`, method version
  `5.0.0`; the fixed-cube semantic gate in `temporal_covariance_product` pins the new pair.
- **Rigid tectonic plate-motion LOS correction** (issue #103). New
  `correction_options.plate_motion_model` — a plate name (e.g. `"NorthAmerica"`, matched
  case/space-insensitively against the built-in ITRF2020 PMM Euler-pole table) or an explicit
  `{omega_x_mas_per_year, omega_y_mas_per_year, omega_z_mas_per_year}` pole — subtracts the
  plate's rigid rotational velocity (`v = ω × r`, projected into line of sight, accumulated
  linearly over the stack) from displacement, the same way `solid_earth_tide` does for lunisolar
  tides: no external data file, needs `geometry_files` for the full LOS unit vector, opt-in
  and unset by default. The table is ITRF2020 PMM (Altamimi et al. 2023, 13 plates),
  checked against velocities PROJ computes from its own ITRF2020 plate-motion entries.
- **Exponential relaxation term in the velocity time-function model** (issue #102).
  `timeseries_options.velocity_relaxation: [{onset_date, tau_days}]` adds one
  `H(t − t₀)·(1 − exp(−(t − t₀)/τ))` column per entry to the joint WLS fit alongside the
  rate, seasonal, and step terms — post-seismic relaxation or aquifer recovery no longer
  aliases into the reported rate. Emits `velocity_relaxation_NN.tif` (asymptotic amplitude,
  displacement units) in list order. Onset and time constant are inputs, never fitted; a
  non-positive `tau_days` fails validation. Default empty; the linear/seasonal/step paths
  are unchanged with the term unset.

### Changed
- **Oracle parity: dolphinRust now follows dolphin v0.42 at five steps** (issue #276). On the
  deforming Lolo Creek fixture the SNAPHU path moved from cycle-step fraction 0.730, velocity
  corr 0.756 and scale 0.650 against dolphin's 0.506 to 0.455, 0.995 and 1.002.
  - **PS are selected once over the whole series** (`workflows/wrapped_phase.py:run` calls
    `ps.create_ps` over the run's stack), not per ministack from the dates seen so far. The NRT
    guarantee still holds: `update_sequential_with_ps` returns `SequentialUpdate::Updated`, equal
    to a full rerun, when the new dates leave the PS selection (mask and the PS each output cell
    is filled from) unchanged, and `SequentialUpdate::PsSetChanged` when they change it, since
    every sealed ministack was linked with the old set; the displacement update then reruns the
    burst from its CSLCs. `dolphin_ps::ps_fill_sources` is the selection `fill_ps_pixels` uses.
  - **Phase linking leaves dolphin's nodata border** (`io/_blocks.py:StridedBlockManager`,
    `round(half_window / strides)` output cells on each image edge; `phase_link/_compress.py`
    compresses only the interior). `SequentialConfig::nodata_border` places a stack in its image;
    the displacement workflow sets it for every tile and resumable run, covariance capture
    included. Border cells are nodata and the compressed SLC's matching full-resolution edge is
    zero.
  - **SNAPHU gets `NCORRLOOKS` from the phase-linking window and `MINCONNCOMPFRAC 0.001`**
    (`workflows/displacement.py:run` passes `half_window.to_looks()`;
    `unwrap/_snaphu_py.py:unwrap_snaphu_py`). `UnwrapConfig` gains `ncorrlooks` and
    `min_conncomp_frac`.
  - **L1 inverts referenced interferograms** (`timeseries.py:invert_unw_network` subtracts the
    reference pixel's phase before `invert_stack_l1`). L1 is not linear, so inverting first and
    referencing after changed the solution (0.602 vs 0.518 cycle-step fraction on dolphin's own
    unwrapped interferograms). The final reference keeps that pixel.
  - **The default reference rule is dolphin's** (`timeseries_options.reference_selection:
    dolphin`, `timeseries.py:select_reference_point`): coherence above 0.95 in the largest region
    of the unwrap-component intersection, the pixel nearest the centre of mass of the largest
    candidate region, else the coherence maximum. `coherent_support` remains selectable.
- `validation/oracle_parity.py` runs dolphinRust with `unwrap_method: snaphu`, the oracle's
  unwrapper, with loop-error masking off (dolphinRust's default; on Lolo Creek it raised the
  cycle-step fraction from 0.455 to 0.469 and lowered velocity corr to 0.951) and the default
  reference rule. New `native` subcommand and CI job `native-unwrap-parity`: the native unwrapper
  against dolphinRust-with-SNAPHU, same rows and limits.
- **Native unwrapper cost sees the phase gradient** (issue #149). Each edge now has its own
  `+1` and `-1` cycle cost: the first-unit marginal of the smooth (Gaussian) cost about the 7×7
  box-mean wrapped slope, weighted by the existing CRLB precision `γ²/(1−γ²)`. Before, both
  directions cost the same, set by coherence alone. On uniform-coherence ramps the old cost
  misrouted cuts through coherent steep slopes (0.38% of pixels wrong at 2 rad/px, γ 0.5, L4;
  72% at 2.5 rad/px, γ 0.7, L1); the new cost is ≤ 0.025% (contract
  `native_gradient_cost_contract`). Native-vs-SNAPHU disagreement on the committed dense CI scene
  goes from 0.0043% to 0%. Whirlwind's Carballo/Touzi cost was measured in the native solver and
  rejected: it left steep ramps at 0.09–3% and was worse than the old cost on the dense scenes.
- **NISAR staging geocodes in tiles** (issue #251). `geocode_band` locates, windows and
  samples the output grid in 1024 × 1024 tiles, each with its own RSLC read window. On
  T091A-F026 2026-10-06 (A+B, HH, ionosphere on) peak RSS drops from 1.81 GB to 0.92 GB and the
  CSLC, STATIC and DEM outputs are identical (`h5diff -r`: 0 differences).
- **`always_first` references each ministack to the newest carried compressed SLC** (issue
  #192). `MiniStackPlanner` gave `CompressedSlcPlan::AlwaysFirst` dolphin v0.35.0's rule: phase
  linking and compression were both referenced to index 0 of the combined ministack, the
  *oldest* carried compressed SLC. dolphin moved both to `max(0, num_compressed − 1)`, the
  *newest*, in v0.39.0 (PR #588), and the planner now matches dolphin v0.42.9: the compressed
  reference is always the newest carried compressed SLC and so is the output reference unless
  `phase_linking.output_reference_idx` is set. **Every product with three or more ministacks
  changes from the third ministack on**; one- and two-ministack products are bit-identical.
  `phase_linking.output_reference_idx: 0` now reads as unset, as dolphin's workflow reads it.
  `MiniStackPlanner::output_reference_idx` is `Option<isize>`. The old rule stays selectable
  as `compressed_slc_plan: always_first_legacy` (not a dolphin plan name) so a series or
  covariance artifact produced under it can be reproduced or continued; a resumed update must
  keep the plan that sealed its state. The covariance replay follows either rule: each block's
  reduced phase vector drops that block's own reference component instead of component 0, and
  the replay-config digest gives the new rule its own code while `always_first_legacy` keeps
  the value every earlier artifact carries. `JunctionStepSummary` gains `reference`, the
  resolved reference of the later ministack. Oracles: planner and four-ministack sequential
  fixtures from dolphin v0.42.9 and v0.35.0 are committed under `oracle/fixtures/`. Simulation
  parity with dolphin v0.42.9: `md/research/issue-192-simulation-parity-2026-11.md`. Real
  data (Houston T034-071054-IW3, 91 dates, protocol
  `md/research/issue-192-validation-protocol-2026-11.md` frozen before the run): the new rule is
  not worse than the old on any frozen metric, and no reduction in junction steps was measured.

### Fixed
- **`estimate_dem_error` no longer panics in the velocity fit.** The DEM-error sensitivity has
  one value per acquisition, but the fit runs on the post-gauge dates, so
  `estimate_velocity_with_model` asserted on a length mismatch on every run with the term on.
  The gauge date's entry (zero baseline) now leaves with the gauge date.
- **An explicit `phase_linking.output_reference_idx: 0` is index 0 again, as in dolphin's
  planner.** #192 read 0 as unset after `wrapped_phase.py:296` (`output_reference_idx or
  <default>`), but that line only picks the interferogram reference date; dolphin v0.42.9 hands
  the planner the raw value (`wrapped_phase.py:240`) and `MiniStackPlanner.plan` takes anything
  that is not `None` (`stack.py:580-582`). With `always_first` and three or more ministacks, an
  explicit 0 references phase linking to the oldest carried compressed SLC while compression
  stays on the newest; dolphinRust referenced both to the newest, so every date from the third
  ministack on moved. `SequentialConfig::output_reference_idx` is `Option<usize>`; unset keeps
  the plan default and its outputs are bit-identical. The covariance replay and
  `write_covariance_operator` accept an unset reference, or 0 under `always_first_legacy`.
  Oracle: `sequential_v0429_ref0_*` from dolphin v0.42.9 (`gen_sequential_multi.py
  --output-reference-idx 0`). Lolo T173 (61 dates, ministack 15, against dolphin v0.42.9 run with
  the same config): median per-date p95 of engine minus Python by ministack, re-referenced at the
  same pixel, was 0.65 / 0.85 / 4.03 / 7.99 mm and is 0.65 / 0.86 / 0.90 / 1.83 mm.
- **Every child process goes through `dolphin_core::process`** (eo GPF-10). `clippy.toml` denies
  `std::process::Command::{spawn, output, status}` (`disallowed_methods = "deny"` in the
  workspace lints) everywhere but `dolphin_core::process`, the one allowed site, so a plain spawn
  that hands a child this process's HDF5 file locks (#191, #214, #258, #279) fails clippy.
  `process::output_isolated` replaces `Command::output`. The lint found five plain spawns on
  main: a second copy of `spawn_isolated` in a `dolphin-workflows` test, and four `output()`
  calls in the benchmark examples; all now go through the shared module.
- **The tests' SNAPHU probe no longer holds another test's HDF5 lock.** Each test binary
  checked for SNAPHU with a plain `Command::new("snaphu").arg("--help").output()`, which hands
  the child every HDF5 file the process has open (the #191 mechanism). A probe in one test,
  forked while a parallel test was writing its CSLCs, kept that file's exclusive `flock` until
  `snaphu` exited, and the writer's reopen failed with `EAGAIN`
  (`acquisition_screening_contract::screen_off_keeps_every_acquisition`, CI on main after
  #277). The 14 copies are replaced by one `dolphin_unwrap::snaphu_available`, which spawns
  through `dolphin_core::process::spawn_isolated`.
- **Publication no longer drops a pixel for lacking an unwrap component in one interferogram**
  (PR #273 oracle parity gate). `restrict_component_mask` kept a pixel only if it had a nonzero
  component in every interferogram, and the reference's component when there was one, so one
  season of fragmented interferograms removed the pixel from the whole series: 2.4% of pixels
  survived on the 57-date Missoula stack where dolphin 0.42.0 keeps 55.2%. dolphin applies no
  such mask: its default L1 inversion (`timeseries.invert_unw_network`) never reads the
  conncomps, and they only steer `select_reference_point` (`_get_largest_conncomp_mask`), which
  dolphinRust's reference selection already mirrors. The mask is gone; 62.6% now survive.
- **The L1 inversion drops a blanked interferogram instead of the pixel.** `invert_stack_l1`
  propagated any NaN observation to every date, so each interferogram the loop-closure QC
  blanked cost the pixel its series under the production L1 solve. It now solves on the finite
  interferograms, as the L2 path already did, and is NaN only when they no longer connect every
  date.
- **Loop-closure QC never cuts a date out of a pixel's network.** Blanking both members of a
  stack-end tie, or every interferogram of one bad acquisition, left a date with no
  interferogram, and the pixel lost every date (86 of 8,000 pixels on the Missoula stack, 1.08%
  against the gate's 1%). A blanking that would split the network is not made and the loop is
  left to the L1 solve, as dolphin leaves every failed loop; an unattributable failed loop
  blanks its own three members rather than the whole pixel. The QC now removes no pixel there.
- **The oracle parity gate reads the CSLCs the right way up.** dolphin opens them through GDAL's
  netCDF driver, which reads them bottom-up, so its rasters were flipped north-south against the
  HDF5 array and dolphinRust (mean-amplitude correlation 0.04 as compared, 0.90 flipped).
  `validation/oracle_parity.py` runs the oracle with `GDAL_NETCDF_BOTTOMUP=NO`.
- **A spawn no longer races an HDF5 close-then-reopen** (issue #258). Marking descriptors
  close-on-exec (#214) left the window between `fork` and `exec`: a child forked while an HDF5
  file was open still shared its `flock` until it exec'd, so a reopen in that window failed
  with `EAGAIN`. That was the intermittent `ingests_synthesized_l4_netcdf` /
  `classic_and_netcdf4_reads_agree` failure, where the child was `raider_available`'s probe
  in a parallel test (reproduced in an Ubuntu 24.04 container, about 1 run in 40). The new
  `dolphin_core::process::spawn_isolated` holds `hdf5::sync::sync` across the spawn, which
  returns only after exec, and on Linux marks descriptors close-on-exec with one
  `close_range` call instead of one `fcntl` per possible descriptor. SNAPHU and all three
  RAiDER spawns use it; `exclude_inherited_descriptors` is now private. The quarantined
  troposphere test runs again.
- **A globally all-nonfinite burst no longer aborts the whole run** (issue #245, eo#833). A
  burst that only grazes the AOI's discovery box can have zero finite pixels on every date; the
  issue #8 / D1 check in `TiledPhaseLinkStats::finish` correctly refuses to fabricate a result
  for it, but that `Result` propagated through the burst-group dispatch loop's
  `collect::<Result<Vec<_>>>()`, so one degenerate burst failed bursts that had nothing wrong
  with them (a production Montana run lost its one scheduler retry this way after staging 1.18
  GB of crops). The new `PhaseLinkError::GloballyAllNonfinite` typed error lets the dispatch
  loop drop just that burst — with a `tracing::warn!` naming it — while any other phase-linking
  error still hard-fails the run as before. The dropped burst is recorded in
  `geometry_provenance.input_coverage.excluded_bursts` (new field, `#[serde(default)]`; schema
  unchanged, `dolphinrust-geometry-provenance/7`) by burst id and reason, not just a log line.
  Scope: the primary `run_displacement` dispatch loop only; the resumable/streaming-update
  dispatch loops are untouched.
- **Loop-closure QC rasters are no longer publication-masked** (issue #224).
  `loop_closure_bad_count.tif`, `loop_closure_worst_cycles.tif`,
  `loop_closure_correction_status.tif` and `loop_closure_corrected_count.tif` were NaN on
  every pixel the publication mask removed, and the loop-closure gate is part of that mask,
  so they could never show why a pixel was dropped: the bad count was 0 wherever it was
  finite, and the status raster held only codes 0 and 1. They are now written on the
  analysed grid (still cropped to the output bounds), as #142 documented, so codes 2 to 5
  (ambiguous, unevaluable, non-integer, inconsistent) appear where they occur. The
  `PublicationQuality` closure counts were already taken before the mask and are unchanged.
- **SNAPHU and RAiDER no longer inherit open HDF5 files** (issue #214). libhdf5 opens files
  without `O_CLOEXEC` and takes a `flock` on each. A SNAPHU or RAiDER child spawned while one
  was open held that lock until the child exited, so a later create or read-write open of the
  file failed with `EAGAIN` (the #191 failure, in production spawns). The new
  `dolphin_core::process::exclude_inherited_descriptors` marks every descriptor above 2
  close-on-exec in the child before exec, and `run_snaphu` and all three RAiDER spawns use it.
- **Geometry provenance names the NISAR native quality mask** (issue #210). With
  `input_options.input_type: nisar_gslc` and `input_options.apply_native_input_masks`, the
  GSLC's own `<frequency group>/mask` layer restricts the published validity, and
  `corrections_applied` now lists it as `native_quality_mask`, after `layover_shadow_mask` in
  the disclosure order. It was previously not listed. The field's shape and the schema
  (`dolphinrust-geometry-provenance/7`) are unchanged: this adds one stable name to the list's
  vocabulary.
- **`dolphin pairs` nodata.** A NaN input pixel used to come out of coherence mode as
  coherence 0 with no nodata set. In both modes an output pixel is now NaN when any input
  sample it is formed from is NaN, and every pair COG carries GDAL nodata NaN.
- **Native unwrapper: the network simplex keeps its spanning tree in thread arrays** (issue
  #161). The child-list tree allocated per pivot, scanned the moved subtree for membership and
  edited child lists with `retain`. The tree is now `parent`/`thread`/`rev_thread`/
  `subtree_size`/`last_descendant` arrays, as `docs/native_mcf_solver.md` specified: the
  potential update walks one thread segment, the cycle apex is found from subtree sizes, and a
  pivot re-roots the cut subtree in one pass with no allocation. The pivot rule is untouched,
  so the output is bit-identical. Single-thread CPU on the dense `unwrap_bench`: 128² 0.42 →
  0.26 s, 256² 3.88 → 1.52 s, 384² 17.3 → 5.3 s, 512² (2 ifgs) 34.0 → 9.7 s, and 1024² in
  16×16 tiles 7.40 → 4.70 s (−36% to −71%).
- **`object_store` 0.11 → 0.14 in `dolphin-ingest`** (issue #188). Moves `quick-xml` 0.37.5 →
  0.41.0, which clears RUSTSEC-2026-0194 and RUSTSEC-2026-0195 (both High) for builds with the
  `s3` feature; `cargo audit` reports no vulnerabilities. `get`/`put` now come from
  `ObjectStoreExt`. With `s3` (and in the crate's tests) the build now compiles `aws-lc-sys`,
  so it needs a C toolchain.
- **Native unwrapper no longer accepts a cost mode it ignores** (issue #160). The native solver
  has one coherence-precision cost, but `unwrap_options.snaphu_options.cost: defo` was accepted
  and silently ran it. With `unwrap_method: native`, validation now accepts only `smooth`.
  SNAPHU and tophu still take both.
- **`compressed_slc_plan: last_per_ministack` is refused across multiple ministacks** (issue
  #164). From the third ministack on, the plan referenced each ministack to the previous one's
  last date, while the sequential stitch assumed a single reference, so displacement silently
  carried the offset (−2.03 rad from date 31 on a noise-free synthetic stack). The planner now
  errors when the plan would span more than one ministack, or on a resumed stack, as
  dolphin ≥ 0.40 does. A single-ministack run still plans.
- **Disconnected interferogram networks fail at the network stage** (issue #159). A pair graph
  that splits the dates into groups with no interferogram between them, such as an acquisition
  gap wider than `max_temporal_baseline`, used to panic in the L1 inversion, return arbitrary
  post-gap offsets from the coherence-weighted L2 path, or fail after unwrap on a date no pair
  covered. The run now stops before unwrapping and names the date groups.
  `fixed_l2_pixel_map` reports `RankDeficient` for a singular normal matrix instead of returning
  an infinite condition number. New `dolphin_timeseries::network_components`.
- **The cycle-step check now flags integer-cycle discontinuities at ministack junctions**
  (issue #184). At the first date of each ministack after the first, the compressed-SLC datum
  error arrives as a patch about one phase-linking look window wide; on Fresno T137 the
  patches sit 0.5–0.84 cycle from their surroundings. The 5x5 median moved with such a patch
  and a 0.6-cycle residual missed the quarter-cycle tolerance, so `cycle_step_flag` caught 0 of
  the 37 fast cells eo #758 found stepping at junctions. At junction epochs the residual is now
  taken against a neighbourhood three look radii wide (`3 · max(ceil(half_window / stride))`
  output pixels, at least 2) and any step beyond half a cycle is flagged as `round(residual)`
  cycles; other epochs keep the 5x5 quarter-cycle rule. On the same T137 inputs the flag now
  marks 31 of those 37 cells. Diagnostic only: displacement and velocity are bit-identical.
  `detect_cycle_steps_with_junctions` is the new entry point (`detect_cycle_steps` is it with
  no junctions); `CycleStepDetection` and the `cycle_steps` provenance record gain
  `junction_epochs` and `junction_half_window` (absent in older records, read as empty/0).
  The junction steps themselves are the sequential estimator's: dolphin v0.35.0
  (`run_wrapped_phase_single` + `compress`) produces the same junction statistics on the same
  real crop.
- **`coherent_support` no longer picks a reference on the processing-grid edge** (eo #758).
  Candidates within `ceil(half_window / stride)` output pixels of the processing-grid edge
  (where the phase-linking window is clamped inward and the 3x3 support score runs off the
  grid) are excluded; a bounded target is judged by its position in the processing grid.
  Follows the intent of OPERA DISP-S1 ATBD §2.13 (no reference "at the frame boundary").
  `COHERENT_SUPPORT_METHOD_VERSION` is now `coherent-support/2`. `largest_component_centroid`
  is unchanged.
- **Goldstein filter edge cases** (issue #139): ported dolphin PR #680. The filter reflection-pads
  by half a patch, covers the trailing rows and columns the old patch grid skipped, normalises
  the overlapping-patch blend by the accumulated window weight, and treats only NaN or
  zero-magnitude pixels as empty, so valid zero-phase pixels are filtered. Contract fixture
  `crates/dolphin-filtering/tests/fixtures/goldstein_pr680.json` from
  `oracle/gen_goldstein_pr680.py`, which matches upstream's file bit-for-bit.
- **`write_velocity_uncertainty` now works with the seasonal/step time-function model**
  (issue #115). The joint post-gauge unit-precision fit emits the IID-conditional standard
  error of its rate column plus the same temporal-fit diagnostics as the linear path;
  `velocity_regression_rank` counts every configured column and a design that fails to
  factor reports its numerical rank. New estimator `time_function_post_gauge_unit_precision`
  names the path in `velocity_estimator` / `VELOCITY_ESTIMATOR`. The GNSS harness's
  `--velocity-seasonal --score` combination, previously `not_evaluable` for want of
  `velocity_sigma.tif`, now scores.

### Breaking changes
- `PublicationQuality` loses `component_rejected_pixels`, `component_rejected_per_band` and
  `component_worst_band`: publication no longer rejects pixels by component membership, so
  there is nothing to count. eo's `gp-dolphin` reads them into manifest annotations and must
  drop those reads when it bumps.
- **GLRT SHP selection now uses whole-stack amplitude statistics, as dolphin does** (issue
  #165). The sequential pass used to compare each ministack's own amplitude mean and variance
  (about 15 dates). dolphin computes one mean/dispersion pair over the whole input stack before
  the sequential pass and passes the stack's length as `nslc`, so every ministack gets the same
  neighbourhoods and the test has more samples behind it. `phase_linking.shp_method: glrt`
  (the default) now does that. The earlier behaviour is kept as a new, dolphinRust-only value,
  `shp_method: glrt_ministack` (`ShpMethod::GlrtMinistack`). Parity: on a 30-date,
  three-ministack scene dolphin v0.42.0's `run_wrapped_phase_sequential` wrote identical
  `shp_counts` for all three ministacks, and `glrt` reproduces them exactly on every compared
  pixel; per-ministack statistics differ on 48 of the 144 in each ministack
  (`oracle/gen_shp_fullstack_v042.py`). Every default run changes: fewer neighbours are
  accepted where populations differ. `rect` and `ks` runs are unchanged. Under `glrt` an
  incremental update uses every date the series has seen for the ministacks it links and
  leaves sealed ministacks alone, so it is no longer bit-identical to a full rerun;
  `glrt_ministack` keeps that identity. Covariance-operator artifacts written with GLRT before
  this change carry the config digest that `glrt_ministack` now produces, and the preregistered
  `glrt_frozen` spatial-covariance cells run as `glrt_ministack`. Code that matches on
  `ShpMethod` exhaustively needs the new arm.
- **The automatic spatial reference now sits on coherent support by default** (eo #758).
  New `timeseries_options.reference_selection` (`coherent_support` | `largest_component_centroid`)
  and `timeseries_options.reference_coherence_floor` (default 0.85). `coherent_support` follows
  dolphin v0.42's `select_reference_point`: candidates are pixels valid on every date with
  temporal coherence above the floor (strict `>`), inside the largest joint unwrap component
  (dolphin: the largest region of its connected-component intersection); the largest
  8-connected region of candidates wins. Deliberate differences from dolphin: the floor is
  configurable with default 0.85 rather than a hard-coded 0.95, and within the region the pixel
  with the highest 3×3 in-region coherence sum wins, with dolphin's nearest-to-centre-of-mass
  and then `(row, col)` as tie-breaks. An empty pool falls back to the previous rule, which
  `largest_component_centroid` keeps exactly: largest 4-connected region above
  `correlation_threshold`, pixel nearest its coherence-weighted centroid. Previously that rule
  was the only one, so on a frame of middling coherence the datum could land on decorrelated
  ground (Fresno T137: OPERA temporal coherence 0.595 at the chosen pixel).
  `geometry_provenance.json` gains `reference_selection`: method and version, requested
  method, whether it fell back, the pixel, its temporal coherence, the floor, and the
  candidate pool and region sizes. **Automatically referenced products change value unless
  the config sets `reference_selection: largest_component_centroid`.**
- **The velocity point estimator is now post-gauge unit-precision on every path** (issue
  #123). `timeseries_options.write_velocity_uncertainty` used to *select* the estimator as a
  side effect of asking for a sigma layer: with it off the pipeline emitted a full-series fit
  weighted by the stitched CRLB, with it on a post-gauge unit-precision fit. A default-config
  `velocity.tif` and the GNSS validation harness's `velocity.tif` were therefore different
  estimators, and the harness was validating one the default pipeline never produced. The
  flag now gates `velocity_sigma.tif` and the temporal diagnostics only; the point estimate
  is identical either way. `use_coherence_weights` no longer reaches the velocity fit at all
  (it still governs L2 SBAS interferogram precision) — a single-reference network is exactly
  determined, so the CRLB weights carry no empirical scale for a rate, and under a seasonal
  model they moved the MMX1−ICMX GNSS residual by 7 mm/yr on the strength of a few
  nominally precise epochs.

  **`velocity.tif` changes value for any config that did not already set
  `write_velocity_uncertainty: true`.** `VELOCITY_ESTIMATOR` becomes
  `linear_post_gauge_unit_precision` or `time_function_post_gauge_unit_precision`; the four
  `*full_series*` estimator identities are removed rather than left unreachable.
- **Acquisition identity and correction UTC are now explicit contracts** (PR #117, eo PR #534).
  `InputOptions.acquisition_metadata` carries verified acquisition UTC, `spatial_group`
  (burst/frame incl. orbit, frequency, polarization) and `grid_id` per input, and
  `CorrectionOptions.acquisition_utc` carries the verified UTC used by the
  corrected-before-reference path; empty lists retain legacy filename parsing. Velocity is
  derived from the corrected, consistently referenced series. Multiburst ionosphere/tide runs
  whose spatial groups have unequal UTC are rejected (`temporal corrections require identical
  UTC across spatial groups`) pending per-burst correction evaluation.
- **Native sensor quality masks gate publication.** `InputOptions.apply_native_input_masks`
  requires the sensor's native mask (OPERA STATIC `0=good`; NISAR GSLC subswath IDs
  `1..254=good`) at publish time; every native subpixel must pass and partially covered output
  pixels fail closed (`dolphin_io::read_native_quality_mask`). A reference pixel excluded by the
  publication masks is an error before publication, not a silent NaN series.
- **NISAR uses native radarGrid LOS geometry.** `CorrectionOptions.nisar_geometry_group` selects
  the GSLC LOS cube and `nisar_ellipsoidal_dem_file` supplies ellipsoidal heights for its
  interpolation; a NISAR run without a verified ellipsoidal DEM is rejected. OPERA runs are
  unchanged (STATIC geometry). Existing covariance exports, velocity diagnostics, and per-burst
  mask handling are preserved.

### Added
- **Per-pair perpendicular/parallel baseline** (issue #101). `dolphin_workflows::pair_baseline`
  computes the along-track-corrected perpendicular and parallel (range) baseline between two
  satellite ECEF states imaging a common ground target, matching dolphin's along-track-shift
  correction (`baseline.py` PR #681, ISCE2 issue #137 lineage). `orbit_pair_baseline` sources it
  directly from two `CslcOrbit`s and a target lon/lat, reusing the orbit ingest already built for
  geometry provenance. Standalone diagnostic — not wired into phase-linking/inversion.

### Changed
- **`PhaseAngleLinearization`'s EMI inverse is now unrepresentable instead of `expect`ed**
  (issue #98). The prepared branch state folds the EMI regularized-gamma inverse into the
  `Emi` variant that owns it, replacing a detached `branch: FixedEstimatorBranch` +
  `gamma_inverse: Option<Mat<f64>>` pair whose EMI-implies-`Some` invariant held only by
  convention. `apply` matches the variant directly; no `Option` to unwrap remains on the
  `prepare`/`apply` path. Behavior-preserving — `phase_angle_jvp` and the estimator JVP
  contract tests (error precedence for `ZeroMagnitudeBranch`, `ThresholdBoundary`,
  `EigenvalueTie`, `VanishingReference`) pass unchanged.

## [v1.6.0] — 2026-08-30

### Breaking changes
- **Velocity uncertainty is now an uncalibrated IID-conditional component.**
  `write_velocity_uncertainty` fits the finite post-gauge dates from the final corrected,
  spatially referenced displacement series with unit relative precision. `velocity_sigma`
  no longer consumes the stitched CRLB or applies the scalar AR(1) effective-N multiplier.
  `correct_velocity_temporal_correlation: true` is rejected; the field remains readable only
  for YAML compatibility. `write_velocity_uncertainty: true` currently supports only the
  linear model and rejects seasonal or step terms. The public `VelocityOutputNeff` type and
  `estimate_velocity_with_uncertainty_neff` function are replaced by
  `VelocityDiagnosticsOutput` and `estimate_velocity_with_diagnostics`. Existing consumers
  must treat the component as unavailable unless its per-pixel status is `iid_conditional`.
  Enabling the flag also changes the point velocity from the full reconstructed-series fit using
  stitched-CRLB relative precision with whole-pixel unit fallback to the unit-weighted post-gauge
  fit, so served rates can change.
  `DisplacementOutput.velocity_estimator` and `VELOCITY_ESTIMATOR` metadata expose the exact
  path. Consumers must compare both estimators in a field canary before enabling the flag.
- **Modeled but unsupported dolphin config values now fail before input I/O** (issue #50).
  The public config tree has an exhaustive `Consumed` / `Conditional` /
  `CompatibilityOnly` registry. Compatibility-only fields still deserialize and round-trip,
  but a non-default value returns a path-specific config error instead of being ignored.
  Unsupported ICU/PHASS/SPURT/Whirlwind unwrap methods, invalid SNAPHU/Tophu option strings,
  and unbounded `output_options.epsg` also fail instead of falling through or claiming an
  unimplemented CRS fallback. GroundPulse's checked-in real-dolphin YAML currently sets
  `worker_settings.threads_per_worker: 6` and must be normalized before this engine is pinned;
  its programmatic configs retain supported defaults.

### Added
- **Orbit ephemeris provenance.** Geometry provenance now reads the sourced
  `/metadata/orbit/orbit_type` field, normalizing `POEORB`/`RESORB` to `precise`/`restituted`
  while keeping missing, unknown, and mixed values explicit and non-fatal to other geometry
  metadata. The artifact schema is `dolphinrust-geometry-provenance/4`; prior `/2` and `/3`
  artifacts remain deserializable.
- **A bounded sequential source-covariance replay operator is available behind an opt-in flag**
  (issue #52). `phase_linking.write_covariance_operator` streams fixed-branch phase-link and
  compression replay blocks into `phase_covariance_operator.h5`; a SHA-256-bound JSON manifest is
  committed last. Same-pixel temporal covariance is contracted from verified primitive-source
  factors without allocating a date-by-date-by-area cube, and acquisition 0 remains an exact zero
  gauge row and column. The initial scope is full-batch CPU/f64, Rect support, `AlwaysFirst`, and
  output reference 0. The CLI capture has no source-factor model and records
  `source_model_unavailable`; the low-level API requires a matching external resolver. Artifacts
  bind exact raw-source and numeric-factor receipts, and replay preflight reserves sparse-tree,
  support-vector, and padded estimator workspace before source I/O. Artifacts
  remain `uncalibrated` and `blocked_pending_issue_54_and_53`, and GroundPulse, resumable, spatial-
  reference, and velocity consumers remain disconnected.
- **Per-pixel temporal-fit support and diagnostics.** Velocity output now retains valid-date
  count, regression rank/DOF, uncertainty status, cadence status, raw lag-1 residual
  correlation, pair count, diagnostic-only inflation, and diagnostic-only effective sample
  size. The same fields are written as co-registered rasters. Metadata states
  `TEMPORAL_GAUGE=acquisition_0_excluded`, `TEMPORAL_COVARIANCE=not_modeled`, and
  `CALIBRATION_STATUS=uncalibrated_component`. Exact-linear fits report the point estimate but
  abstain on sigma because the residual scale is zero.
- **Uncertainty COGs now carry physical-unit and spatial-reference metadata.**
  `velocity_sigma.tif` declares `m/yr` or `rad/yr`; `displacement_variance_NN.tif` declares
  `m^2` or `rad^2` and states that target/reference covariance is not modeled.
- **Per-burst layover/shadow masks now enter before covariance and phase linking** (issue
  #50). `layover_shadow_mask_files` accepts one single-band native-grid GTiff per active burst, maps
  OPERA masks by burst ID independent of list order, and rejects missing, duplicate, extra,
  unparseable, misaligned, partially covered, or changed incremental inputs. Zero, raster
  nodata, GDAL-invalid pixels, and non-finite values are invalid; every finite nonzero pixel
  is valid. A stride cell is invalid only when all of its native pixels are invalid, and that
  validity reaches every final output layer. Resumable identity binds every mask backing file
  reported by GDAL. The later unwrap `mask_file` remains independent.
  GroundPulse does not yet extract or populate these masks; caller wiring requires a separate
  released-engine integration.

### Fixed
- **Deterministic corrections now precede the final spatial reference.** Atmospheric and tide
  corrections are applied before subtracting the selected reference history. Automatic whole-
  frame and bounded selection excludes mask-invalid or non-finite displacement pixels, and the
  bounded path reselects a target-local reference and refits through the same velocity fitting
  path. The emitted CRLB is labeled as a changing-reference ministack diagnostic. Displacement
  variance is labeled as a parameter-covariance diagonal under an independent-IFG error model,
  which is uncalibrated because the interferograms share acquisitions. Full stitched-reference,
  corrected temporal, and spatial-reference covariance are not inferred from the current
  products. #52 and #54 landed in this release; #53 was closed as not planned, leaving the
  conditional-sigma boundary in place.

- **`ComparatorDiagnostics` reports the inner failure behind an adjusted-variance fallback**
  (issue #95). The optional `source_status` field preserves the exact inner error under the
  public `WeakParameterIdentification` status instead of erasing it; the field is omitted from
  successful comparator JSON, so existing consumers are unaffected.
- **Frozen-attempt spatial covariance validation is reproducible again** (issue #94).
  Per-attempt frozen DGP streams, the fixed-L2 `1e8` phase/date condition policy, and the
  `ill_conditioned` / `nondifferentiable_node` statuses were restored while keeping the
  prepared estimator/JVP cache and bounded parallel replay.
- **The temporal synthetic scorer can certify a candidate** (issue #96). `coverage_bias_interval_score/7`
  adds `oracle_calibration`, `candidate_evaluation`, and `forensic_v5` modes with familywise
  bias calibration, disjoint seed domains enforced as an interval-overlap check, and a
  hash-bound calibration receipt. `forensic_v5` cannot reach a passing verdict, so the frozen
  v5 no-go cannot be certified retroactively.

## [v1.5.0] — 2026-08-17

### Breaking changes
- **Residual output semantics changed** (issue #40 / PR #42).
  `timeseries_residual_rms.tif` now contains temporal motion-model fit residuals. Consumers
  needing the former SBAS network misclosure must read `network_misclosure_rms.tif`.
- **Unimplemented interpolation is rejected** (issue #25).
  `unwrap_options.run_interpolation: true` now fails config validation instead of silently
  widening the bounded read and doing no interpolation.

### Added
- **Post-unwrap loop-closure QC gate** (issue #24, whose re-entry gate was a design review;
  the review is in the issue and the module docs). `dolphin-timeseries::loop_closure` closes
  every triangle in the **unwrapped** interferogram network and blanks pixels whose loops
  miss closure by more than half a cycle, before the SBAS solve.
  **It is not a duplicate of the existing closure-phase layer.** That one computes
  `∠(C[k,k+1]·C[k+1,k+2]·conj(C[k,k+2]))` on the coherence matrix — wrapped phase, bounded
  to `(−π, π]` by the `.arg()` — and targets decorrelation-driven bias. An unwrapping error
  is an integer multiple of `2π`, which is exactly what that `.arg()` discards: a clean 2π
  error wraps to zero and is invisible to it. There is a test asserting precisely that.
  Connected-component labels turned out to supply the correction *granularity* and a free
  prefilter, but no cross-interferogram information, so they cannot supply the detection.
  Gated by `timeseries_options.mask_unwrap_loop_errors` (default `false`); forward
  divergence from dolphin. **A no-op on a single-reference network**, which has no loops —
  it warns rather than erroring, since that is a configuration mismatch, not bad data. Emits
  `loop_closure_bad_count.tif` and `loop_closure_worst_cycles.tif`. A pixel with no
  evaluable loop is never masked: the gate acts only on positive evidence.
- **The uncertainty layers now declare their own scale, and the product is decided** (issue
  #36). `crlb_sigma_NN.tif`, `displacement_variance_NN.tif`, and `velocity_sigma.tif` were
  emitted with nothing to distinguish a Cramér–Rao *lower bound* from a predictive sigma; a
  consumer picking the wrong one understates risk by roughly 2× at the 90% level.
  - **The documented uncertainty product is the posterior from an over-determined network**
    (`interferogram_network.max_bandwidth` set): `displacement_variance_NN.tif` per epoch,
    `velocity_sigma.tif` for the rate. CRLB is a lower bound and under-covers by
    construction. On a **single-reference** network `dof = 0`, the residual inflation is
    pinned to 1, and the posterior reduces to the CRLB bound through a geometry factor — the
    measured coverage columns are identical there (0.500 / 0.583 / 0.833), and separate only
    at `max_bandwidth: 3` (0.583 / 0.833 / 1.000). The `max_bandwidth` default stays `null`
    to match dolphin, so this is a deployment choice, not a library default.
  - **Rasters now say which case they are in.** `crlb_sigma_NN.tif` carries
    `UNCERTAINTY_SCALE=crlb_bound` plus a `DESCRIPTION` naming it a bound; the posterior
    layers carry `UNCERTAINTY_SCALE` (`empirical` / `crlb_bound`), `POSTERIOR_DOF`, and a
    matching `DESCRIPTION`. The tag is computed from the actual network
    (`n_interferograms − (n_dates − 1)`), so a single-reference run self-identifies as
    carrying no empirical scale.
  - **`use_coherence_weights` stays `true`.** The unweighted posterior's better coverage is
    an artifact, not a result: on a single-reference network weighted and unweighted
    displacement are bit-identical and the unweighted posterior collapses to a spatially
    constant, dimensionless `(AᵀA)⁻¹`. See VALIDATION.md.
- **Solid-earth-tide correction** (issue #21). `dolphin-corrections::solid_earth_tide`
  models the lunisolar solid earth tide (IERS 2010 §7.1.1 step-1 degree-2 in-phase, nominal
  `h₂ = 0.6078`, `l₂ = 0.0847`, low-precision analytic Sun/Moon ephemerides) and expresses
  it as an equivalent per-date range delay, so it sums with the ionospheric and tropospheric
  layers and goes through the same `subtract_delay` stage. Unlike those it needs **no
  external data file** — only the acquisition time from the granule name and per-pixel LOS
  geometry — so it is gated by `correction_options.solid_earth_tide` (default `false`)
  rather than a file list. Both inputs are **required, not defaulted**: the tide is
  semidiurnal, so a defaulted acquisition time could be wrong by half a cycle, and a 3-D
  displacement vector cannot be projected into line of sight from the scalar
  `incidence_angle_deg`. Emits `solid_earth_tide_NN.tif`. On the three-station GNSS frame
  the LOS tide runs −157 to +138 mm per date with a 206 mm peak differential and up to
  3.35 mm of spatial spread across the frame — the spread is why it is evaluated per pixel
  rather than sampled once at the centre like IONEX. Omitted: degree-3, out-of-phase, and
  latitude-dependent Love-number terms (each ≲ 2 mm), IERS step-2 frequency dependence, and
  **ocean tidal loading**, which is the larger remaining gap and needs an external
  loading-coefficient grid. See VALIDATION.md, including why the −195 mm/yr velocity leak
  measured on that 13-epoch window is not a general figure.
- **Opt-in seasonal and step terms in the velocity fit** (issue #22).
  `dolphin-timeseries::estimate_velocity_with_model` fits an annual sinusoid and/or
  configured Heaviside steps **jointly** with the linear rate in one weighted least-squares
  solve, so a real seasonal cycle (groundwater, thermal) or a known step (co-seismic,
  instrument change) is reported separately instead of leaking into the reported rate.
  Config-gated by `timeseries_options.velocity_seasonal` (default `false`) and
  `timeseries_options.velocity_step_dates` (default empty, `YYYY-MM-DD`, resolved against
  acquisition 0). **Forward divergence from dolphin** — dolphin's `velocity.py` is
  linear-only — following the `correct_phase_bias` / `correct_velocity_temporal_correlation`
  precedent. With both unset the model is linear and the fit stays on the untouched degree-1
  estimators; `estimate_velocity_with_model` asserts against a linear model rather than
  reimplementing the parity-critical path. Step epochs are an **input, never detected**: a
  fitted step time is a different, nonlinear estimator. New layers when enabled:
  `velocity_seasonal_amplitude.tif`, `velocity_seasonal_phase_days.tif` (`UNITTYPE=days`),
  and `velocity_step_NN.tif` in `velocity_step_dates` order. Measured on a noiseless
  −25 mm/yr series with an 8 mm annual cycle, the linear-only fit reports a rate wrong by
  2.4 mm/yr over a 360-day window and by ~34 mm/yr over a 180-day one — the error is a
  function of which part of the cycle the acquisitions sampled, not of the ground. The
  bounded/tiled path re-fits through the same front door, so the model cannot reach the
  whole-frame path and miss the tiled one. Post-seismic (exponential/logarithmic) relaxation
  is deliberately not included: it needs a relaxation time constant, which is another
  nonlinear parameter or another knob, and neither is justified before these terms have
  been used on real data.
- **SHP neighbor selection is now applied during phase linking** (issue #29).
  `phase_linking.shp_method` / `shp_alpha` were accepted in config but never reached the
  covariance kernel — `sequential.rs` passed `neighbors: None` unconditionally, so
  `dolphin-shp` had no caller and covariance always used the full rectangular window. Each
  ministack now derives the GLRT or KS mask from its **real** acquisitions (carried
  compressed SLCs are projections, not observations) and passes it through. `shp_method:
  rect` keeps the unmasked kernel and is bit-identical to the previous output; the
  dolphin-oracle fixtures were generated without `neighbor_arrays`, so their configs now
  declare `rect` explicitly rather than inheriting dolphin's GLRT default, and every oracle
  contract is unchanged. This also fixes a correctness gap: with `beta: 0.0` the estimator's
  `Γ = |C|` need not be PSD, and an indefinite `Γ` yields a NaN CRLB that
  `apply_validity_mask` propagates to every emitted layer. On the MMX1/ICMX frame the finite
  footprint goes 98.8613% → 99.3062% and the GNSS uncertainty-reliability scorer completes
  for the first time, emitting `uncertainty_reliability.{json,csv,svg}`. See VALIDATION.md.
- **The AR(1) N_eff velocity-uncertainty correction is now reachable from config** (issue
  #33). `timeseries_options.correct_velocity_temporal_correlation` (forward divergence from
  dolphin, **off by default**, following the `correct_phase_bias` precedent) routes
  `fit_velocity` through `estimate_velocity_with_uncertainty_neff`, on both the whole-frame
  and bounded/tiled paths. Velocity is bit-identical with the flag on — only σ changes. On the
  MMX1/ICMX frame the inflation factor is median 1.0623, p90 1.3007, max 2.8814, with 59.9% of
  pixels inflated and 38.3% left at 1.0 (non-positive lag-1 autocorrelation). Note it is a
  no-op at both GNSS stations, whose residual autocorrelation is negative, so this dataset
  cannot validate the correction against ground truth — see VALIDATION.md.
- **Opt-in AR(1) temporal-correlation (N_eff) velocity-uncertainty correction**
  (issue #20). `dolphin-timeseries::estimate_velocity_with_uncertainty_neff` estimates
  the lag-1 autocorrelation of the WLS velocity-fit residuals and reports
  `sigma_temporal_corrected = sigma * sqrt((1+rho)/(1-rho))` (Zhang et al. 1997 / Agram
  & Zebker 2015) alongside the existing uncorrected `sigma`, without changing it —
  matching `../eo`#206's own fix for the identical understated-uncertainty bug.
  `estimate_velocity_with_uncertainty`/`VelocityOutput` are untouched (bit-identical);
  the new `VelocityOutputNeff` is a separate opt-in output so a downstream risk-tier
  threshold never moves without a reviewed follow-up. Analytic AR(1) contract fixture
  validates the inflation factor against the closed-form value and confirms it
  converges to a no-op at zero correlation.
- **Identifier-free temporal input-coverage provenance.** Geometry provenance advances to
  `dolphinrust-geometry-provenance/3` and records the versioned tile policy, aggregate and
  per-burst tile counts using stable ordinals, and final valid-pixel fraction. The workflow
  also exposes an explicit output validity mask and emits aggregate INFO coverage telemetry;
  source paths, acquisition identifiers, object keys, and AOI geometry are excluded.
- **Reliability and uncertainty outputs** (issues #12–#16). Unwrapping now retains actual
  per-interferogram connected-component labels and writes `conncomp_NN.tif`; L2 SBAS uses
  per-observation CRLB precision by default and exposes an opt-in posterior covariance API,
  displacement variance, residual RMS, and velocity sigma without allocating a covariance
  cube. CRLB rasters retain radians and now declare `UNITTYPE=rad`. The MMX1/ICMX harness runs
  weighted/unweighted A/B configurations and regenerates JSON/CSV/SVG 68/90/95% reliability
  artifacts with GNSS, CRLB-only, posterior-only, and combined uncertainty kept separate.
- **Distinct phase-linking coherence output** (issues #7 and #9). Optional
  `phase_linking.calc_average_coh` computes dolphin v0.35.0's bounded internal per-date
  `mean_j |C_ij|` values inside the fused per-pixel pass, excludes carried compressed-SLC
  pseudo-dates, and emits their real-date-weighted mean as `phase_linking_coherence.tif`.
  `DisplacementOutput` and geometry provenance expose the layer separately from estimator-fit
  `temporal_coherence.tif`; disabled output is explicit rather than an alias. Analytic,
  pinned-oracle, fused/staged, tiled/whole, multiburst, NRT, raster, and provenance contracts
  cover the full path.
- **Per-pixel LOS geometry ingest from OPERA CSLC-S1-STATIC.** The atmospheric-correction
  stage no longer projects zenith→line-of-sight with a single scalar `incidence_angle_deg`:
  when `correction_options.geometry_files` are supplied (per-burst CSLC-S1-STATIC granules),
  `dolphin-io::read_los_layers` reads the ground→sensor LOS unit-vector components
  (`/data/los_east`, `/data/los_north`), and `dolphin-corrections::resolve_los_geometry`
  reprojects + mosaics them onto the frame grid (first-covered-burst wins), deriving
  `up = sqrt(max(0, 1−e²−n²))` and per-pixel incidence `acos(up)` — character-identical to
  dolphin `atmosphere/ionosphere.py`. The iono/tropo slant then uses per-pixel `1/up`; with
  no geometry files the scalar path is **exactly bit-identical** to before. The resolved
  `LosGeometry{east,north,up}` is exposed on `DisplacementOutput.los_geometry` as the front
  door for the MMX1-colocated GPS ground-truth harness. Coverage is **fail-loud**: a frame
  extending beyond the supplied STATIC footprint (or a NaN/nodata hole) is a hard error, never
  a silent 0°/nadir pixel. Design: `md/design/per-pixel-los-geometry.md`; follow-up harness:
  `md/research/gps-feasibility-spike.md` §3.
- **Geometry-provenance artifact for GroundPulse asc/desc gating** (issue #1). dolphinRust
  now emits a machine-readable provenance record alongside each displacement run
  (orbit_direction, incidence_angle_deg, heading_deg, native range/azimuth spacing, the
  phase-linking coherence artifact key, and a `geometry_provenance` block naming source
  metadata keys + method version), sourced from real CSLC/product metadata — no guessed
  defaults. Absent provenance is represented explicitly so a consumer keeps asc/desc
  decomposition disabled when either geometry side lacks incidence/heading. New
  `dolphin-io::cslc_metadata` reader + `dolphin-workflows::provenance`; fixture-backed
  contract test. Design: `md/design/geometry-provenance.md`.

### Changed
- **GroundPulse can select a reduced serialization policy without changing the scientific
  run** (PR #46). `DisplacementOutputPolicy::GroundPulse` preserves the same computed arrays
  and provenance in memory while writing only the phase-linking-coherence raster consumed by
  GroundPulse; the existing CLI and NISAR paths retain full output by default. The controlled
  GroundPulse Docker comparison measured high-water memory down 5.46% and S3 requests down
  from 38 to 32.
- **Phase-linking covariance — row-separable box-sum** (`dolphin-phaselink::covariance`).
  The unmasked rectangular-window path (`neighbors: None`, which was the entire
  production path until SHP selection was wired in — see issue #29)
  now reuses per-output-row vertical sums across the row's output columns and sums each
  window directly in fixed left-to-right order, instead of re-reading the full
  `win_h×win_w` window per pixel. Targets the overlapping-window redundancy
  (~`win_w/strides.x`, ≈3.8× at dolphin defaults). The SHP-masked path is unchanged
  (retained direct kernel). Accumulation order differs from the direct kernel, so the
  result matches to the crate's coherence tolerance (~1e-4), **not** bit-exactly; the
  new `covariance_sliding_contract` pins that. Both the staged and fused unmasked paths
  share the one kernel, and each window's numerator depends only on its own samples, so
  `fused==staged` and `tiled==whole` stay **bit-identical**. Wall-clock speedup asserted
  by design, not yet benched. Vertical cross-row incremental (~3.7× more) is a follow-up.

### Fixed
- **The GNSS scorer now reports the pipeline's velocity model instead of being blind to it**
  (issue #44). The existing common-GNSS-epoch displacement polyfit remains as an independent
  estimator, while `insar_velocity_raster_mm_yr` and `difference_raster_mm_yr` sample
  `velocity.tif` at the declared station pixels. Optional seasonal amplitude/phase rasters are
  reported per station and every velocity scalar names its estimator. On the saved 2018
  MMX1-ICMX A/B, the unchanged polyfit is -262.0050 mm/yr in both runs; the raster-derived
  residual moves from -11.5075 to -5.7378 mm/yr with the seasonal model, whose station
  amplitudes are 24.9781 and 25.6244 mm.
- **Validation token tests no longer read the developer's real `.env`** (issue #47).
  Earthdata token resolution accepts an explicit env-file path while retaining process-token
  first, env-file second, and netrc fallback last. The exact local suite passes 32 tests with
  a real repository `.env` present before #44 adds its 33rd contract.
- **A scored GNSS validation run now always leaves a receipt describing itself** (issue #43).
  `validation/run_gps_ground_truth.py`'s `--score` branch wrote `gps_ground_truth.json` and
  returned without ever writing `run_receipt.json` — the only path in `execute()` that skipped
  it. A run root that previously failed (e.g. on a coverage gate) and was then re-scored to a
  pass kept the earlier failure's receipt (`status: "not_evaluable"`) sitting next to a passing
  `gps_ground_truth.json`; a fresh run root that passed on the first try got no receipt at all.
  The receipt is the only artifact carrying `commit`/`recipe_sha256`/`fixture_manifest_sha256`
  provenance, so either way a reader of `run_receipt.json` saw the wrong run or none. The three
  terminal paths in `execute()` now share `write_run_receipt`/`finalize_score_run`, so every
  path writes exactly one receipt matching the outcome that just happened; the scored path's
  receipt status is `gps.score_common_frame`'s own `"pass"`/`"fail"`, not the unrelated
  `"complete"`/`"not_evaluable"`/`"error"` vocabulary of the non-scored paths. Contract:
  `test_scored_pass_overwrites_stale_failure_receipt` (a stale failure receipt is replaced by a
  pass) and `test_score_run_without_prior_receipt_still_writes_one` (a fresh run root gains a
  receipt) in `validation/tests/test_gps_runner.py`.
- **`timeseries_residual_rms.tif` now carries the temporal motion-model fit residual it was
  always named for, and the SBAS network-inversion misclosure it actually served has its own
  raster** (issue #40, cross-repo signal from `../eo`#316). `SpatialProducts::timeseries_residual_rad`
  was populated from `InversionProducts::residual_rms` — the L2 network-inversion misclosure
  RMS (`A·φ = Δφ`) — not from the per-pixel scatter of displacement around the fitted velocity
  model that `dolphin-timeseries::velocity_model` / `estimate_velocity_with_uncertainty` already
  computed and `fit_velocity` discarded. Two consequences on `main`: the raster was **absent
  entirely** on the default `TimeseriesMethod::L1` path and on plain L2 without
  `write_posterior_uncertainty` (the misclosure quantity is `None` there), and where present it
  answered "did the interferogram network close," not "does displacement fit the model" — the
  two can and do diverge (a redundant, perfectly-closing network can still phase-link a
  temporally inconsistent epoch). `timeseries_residual_rms.tif` / `DisplacementOutput::
  timeseries_residual_rms` now carries the temporal-fit residual on every velocity path that
  computes a model fit (weighted linear, seasonal, step); it stays absent only on the
  unweighted-linear fast path, which computes no fit statistics at all (matching `velocity_sigma`'s
  existing rule there). The network misclosure is unchanged in value and semantics but renamed
  to `network_misclosure_rms.tif` / `DisplacementOutput::network_misclosure_rms`, still `Some`
  only for `write_posterior_uncertainty` L2 runs. **Breaking output-schema change**: a consumer
  reading `timeseries_residual_rms.tif` for the old (network-misclosure) meaning must switch to
  `network_misclosure_rms.tif` — flagged for `../eo`'s `gp-dolphin::sample_output`, the direct
  consumer named in `../eo`#316. Analytic contract
  (`network_misclosure_and_temporal_fit_residual_are_decoupled`): an over-determined network with
  zero misclosure but a motion-model-inconsistent epoch shows the two residuals moving
  independently, proving they were never the same quantity.
- **`unwrap_options.run_interpolation` is now rejected instead of silently ignored** (issue
  #25). `PreprocessOptions` round-trips a dolphin YAML and `crop.rs` already reserves
  `max_radius` of AOI halo for the stage, but no pre-unwrap interpolation exists — so
  setting the flag widened every bounded read and changed nothing. It now fails config
  validation, following the `correct_velocity_temporal_correlation` precedent (#37).
  dolphin's own default is `false`, so nothing that round-trips a real dolphin config is
  affected.
- **An unconfigured `interferogram_network` no longer fails the run** (found while working
  issue #25). `build_network` on an all-`None` network returned zero pairs and
  `finish_displacement` aborted with "interferogram_network produced no pairs" — a bare
  config could not run at all, where both dolphin versions fall back to a network. The
  fallback is the pinned dolphin v0.35.0 one (`InterferogramNetwork._check_zero_parameters`):
  single-reference on date 0, which is also what every oracle fixture config already states,
  so no contract changes. dolphin v0.42.0 moved its fallback to nearest-3
  (`max_bandwidth = 3`) — an output-changing default that stays out pending the re-pin
  decision; see PLAYBOOK §Elevated questions for the full v0.35-vs-v0.42 default diff.
- **The STATIC identity check no longer rejects the along-track neighbour the LOS mosaic
  needs** (issue #39). `verify_static_consistency` required every
  `correction_options.geometry_files` granule's `burst_id` to be in the CSLC stack's burst
  set — incompatible with the multi-burst LOS mosaic the same code advertises, because a
  frame legitimately extends past the valid LOS of the bursts being processed. On the
  three-station GNSS fixture that clips burst `008704`'s north-west corner by 309,940 pixels
  (3.21%) and needs `008705`, which is by definition not in the stack. The failure was silent:
  LOS marked absent, the scalar `incidence_angle_deg` (37°) substituted, and with troposphere
  enabled the zenith→slant projection used `1/cos 37° = 1.252` instead of the true per-pixel
  `1/up ≈ 1.18` — a ~6% error in the applied correction. The rule is now same **track** and
  pass; a different track is still rejected (the same frame intersects T041, T078 and T143).
  Because a neighbour's LOS is now mosaicked in, `resolve_los_geometry` checks rather than
  trusts first-covered-burst-wins: overlapping granules must agree to a median 1° over their
  shared pixels, else the new `CorrectionError::GeometryOverlapMismatch`.
- **A pixel with no usable CRLB no longer loses its displacement** (issue #34). The NaN bound
  on a singular `Γ` is correct and matches dolphin v0.42, but it reached the observation
  precisions as a **zero weight**, making the normal equations singular and destroying the
  displacement, after which `apply_validity_mask` blanked every other layer. A missing weight
  is missing information, not evidence the data is bad: such a pixel now weights uniformly
  and keeps displacement, velocity, and temporal coherence, while `crlb_sigma`,
  `velocity_sigma`, and `displacement_variance` still read as absent there. For a
  single-reference network the SBAS system is exactly determined, so weights cancel and the
  fallback is identical to the weighted solution; it is only an estimator change for an
  over-determined network (`max_bandwidth` set). On the MMX1/ICMX frame displacement coverage
  goes 99.3062% → **100%**, with uncertainty layers NaN at exactly the 0.69% unbounded pixels.
- **Locally empty phase-linking tiles now remain nodata instead of aborting a usable AOI.**
  Tiled processing skips a tile when any acquisition has no finite complex support in its
  dependency window, initializes every output layer as nodata, and links the remaining tiles.
  It still fails when an acquisition is empty across the whole burst or when no tile has
  complete temporal support. Multi-burst mosaics now allow finite overlap to replace nodata
  without letting a later burst's nodata erase earlier valid pixels.
- **All-non-finite phase-linking input now fails loudly** (issue #8). A stack containing an
  acquisition with no finite complex samples returns an error before covariance/estimation,
  matching pinned dolphin v0.35.0's `PhaseLinkRuntimeError` instead of allowing a zero
  coherence matrix to masquerade as `temporal_coherence=1.0` / zero displacement. Partially
  valid inputs retain the existing dolphin-compatible masking behavior.
- **`auto_tile_opt_in_holds_oracle_parity` compared against the wrong estimator.** The gate
  loaded the fixture config without pinning `use_coherence_weights`, which became default-true
  in the reliability wave, so it fitted a CRLB-weighted velocity and compared it to the
  unweighted dolphin oracle (velocity error 0.446 against a 1e-2 bar). Displacement still
  matched because the single-reference SBAS system is exactly determined and therefore
  weight-invariant. The gate now pins the estimator like `displacement_contract.rs`, so
  auto-tiling is the only variable. This never reached CI: `oracle/fixtures/*` is gitignored,
  so the oracle-parity gates skip there and had been green-by-skip.
- **Flaky HDF5 unit tests in `dolphin-io`.** `hdf5-metno` links a non-thread-safe HDF5, so
  parallel test threads creating/opening HDF5 fixtures raced and corrupted global library
  state (intermittent `geo`/`nisar`/geometry failures). HDF5-touching unit tests now serialize
  through a shared test lock.

### Deferred
- iono **ground→ionospheric-shell (450 km) incidence mapping** (pre-existing divergence from
  dolphin, not introduced here; the per-pixel path reproduces today's *ground*-incidence
  behavior); `local_incidence_angle` ingest; nearest-vs-bilinear resample at burst seams
  (single-burst consumer unaffected). See the design doc's Deferred section.

### Changed
- **The GNSS harness supports frames wider than one burst.** `crop_real.py` crops every
  covering CSLC-S1-STATIC granule instead of exactly one, clamping a partially-overlapping
  neighbour to its intersection, and the runner passes them all as
  `correction_options.geometry_files` for `dolphin-corrections` to mosaic. Needed because a
  three-station frame clips the primary burst's valid LOS at a corner (3.21% of pixels), which
  the fail-loud coverage gate correctly rejects. Only same-track neighbours are admissible.

- **Tropospheric delay is now taken at each pixel's terrain elevation** (issue #38). The real
  OPERA L4 product resolves delay over 145 height levels and GDAL maps each to a band, so the
  reader's `rasterband(1)` used the −500 m level rather than the terrain — over-stating the
  epoch-relative differential delay by 1.9–7.5× at ~2250 m. `correction_options.dem_file` now
  drives per-pixel linear interpolation between the two bracketing levels, and a
  height-resolved granule supplied *without* a DEM is rejected rather than silently
  mis-corrected. On the MMX1/ICMX/MXTX frame the MMX1−MXTX relative differential delay comes
  out at 31.4 mm against 30.4 mm computed independently in Python, versus 68.1 mm from the old
  band-1 path.

### Known limitations
- **The MMX1/ICMX coverage numbers are indicative, not a calibration claim.** Twelve
  temporally correlated epochs quantize every 68/90/95 bin at 8.3%, from one station pair on
  one burst. The CRLB columns under-cover **by construction** — a Cramér–Rao *lower* bound
  used as a predicted σ must under-predict the spread. The unweighted posterior is **not** an
  alternative: on an exactly-determined single-reference network it collapses to a spatially
  constant `(AᵀA)⁻¹` geometry factor with no physical scale. On that network the residual-based
  inflation is inert (`dof = 0`, residual RMS ~3e-18), so **no layer carries empirical
  scale** — the posterior column is bit-for-bit the CRLB column there. An over-determined
  network restores it: scored A/B on the same GNSS truth, `max_bandwidth: 3` moves
  posterior-only coverage from 0.500/0.583/0.833 to **0.583/0.833/1.000** and velocity
  agreement from −3.319 to −2.243 mm/yr. Recommendation: carry the over-determined posterior
  as the uncertainty product; the library default stays `null` to match dolphin, so this is a
  deployment choice (issue #36). Truth-set limits in issue #35.

## [v1.4.0] — 2026-06-18

### Changed
- **Phase-linking covariance — ~2.4× faster** (Phase 3), no accuracy change. The per-pixel
  sample-coherence matrix (`dolphin-phaselink::covariance`, the #1 hot path) now reduces via a
  direct **Hermitian** product — summing only the upper triangle over contiguous sample rows and
  mirroring the lower — instead of ndarray's generic complex `dot` (which has no SIMD/BLAS path for
  `Complex<f64>`) plus a per-pixel conjugate-transpose allocation. Real-frame phase-linking is
  **2.38× faster** (host-controlled same-session A/B: 3.07 → 1.29 s; throughput 432 → 1028
  kpix·slc/s) and beats the committed pre-R1 baseline (2.01 s) absolutely. The coherence matrix is
  Hermitian by construction so the result is identical; `covariance_matches_oracle` (≤1e-4) and all
  analytic/quality/GPU/sign contracts stay green. Measurements + methodology in `bench/PERF.md`.

### Added
- **3D-unwrap-ready dispatch interface** (Phase 5), `dolphin-workflows::unwrap_backend`. The unwrap
  backend is now behind a **network-level** `UnwrapBackend` trait — it receives the linked phase +
  date pairs (not pre-formed independent 2D interferograms), so a future spurt-style 3D
  spatiotemporal solver can implement the trait and unwrap the whole stack jointly without any
  pipeline change. The shipped backends `SnaphuBackend` and `TophuBackend` implement it via the
  unchanged per-ifg loop; **output is bit-identical** (the end-to-end oracle contract still passes
  through the new dispatch; trait seam covered by `unwrap_backend_contract.rs`). No spurt port — the
  interface only. The `ref·conj(sec)` ifg sign convention is preserved (guarded by
  `sign_convention.rs`).
- **Phase-bias / non-closure correction** (Phase 4), `dolphin-phaselink::phasebias` — Michaelides
  et al. (RSE 2022). **Not in Python dolphin** (leads the oracle). The nearest-neighbour closure of
  the coherence matrix satisfies `Ξ_k = β_k + β_{k+1}`; a per-pixel first-order constant
  bias-velocity `β̄ = mean_k(Ξ_k)/2` is subtracted from the linked series (`θ_n ← θ_n·e^{−j n β̄}`)
  before the interferogram network. Opt-in via `phase_linking.correct_phase_bias` (**off by
  default** → default output and the oracle/sign contracts are unchanged; forces closure
  computation when on). Validated by an analytic fixture (constant bias recovered to <1e-9, zero
  residual) and a **measured non-closure reduction 0.800 → 0.095 rad (8.4×)** on a 100-date series;
  wired end-to-end (`run_displacement`). Numbers in VALIDATION.md.
- **NRT incremental displacement — end-to-end front door** (Phase 2b). `run_displacement_resumable`
  returns a `DisplacementState` (per-burst resumable phase-linking state + the files consumed);
  `update_displacement` folds newly-arrived acquisitions into the series — re-phase-linking only
  each burst's open trailing ministack + new ones via the carried compressed SLC, then recomputing
  the non-causal downstream (ifg network → SNAPHU unwrap → SBAS → velocity) from the updated phase
  history. The result is **bit-identical to a full `run_displacement`** of the extended stack
  (max|Δ| = 0 through unwrap + inversion; `nrt_displacement_contract.rs`). Exposed as a
  `dolphin stream --config <yaml> --initial <N>` CLI subcommand (process an initial window, then
  fold each later acquisition in, rewriting outputs). An update must extend every burst (a SAR pass
  yields one CSLC per burst) and the prior files must be a date-ordered prefix.
- **NRT incremental ministack updates** (Phase 2), in `dolphin-workflows::sequential`. Sequential
  phase-linking is feed-forward — a ministack reads only the compressed SLCs of prior ministacks
  and its own real SLCs — so a ministack that has filled to `ministack_size` ("sealed") never
  changes when later acquisitions arrive. `run_sequential_resumable` returns a `SequentialState`
  (sealed ministacks' products + the open trailing ministack's raw SLCs); `update_sequential`
  folds in newly-arrived acquisitions by re-phase-linking **only** the open ministack and any new
  ones, carrying the sealed compressed SLCs. The result is **bit-identical** to a full rerun of
  the extended stack — `cpx_phase`, compressed SLCs, stitched temporal coherence, CRLB, and
  closure all match with max|Δ| = 0 (`tests/nrt_incremental_contract.rs`: block update,
  one-at-a-time streaming, and the sealed-boundary edge case). `MiniStackPlanner::plan_with_offset`
  resumes the carry-forward batch accounting for the tail. The non-causal downstream (ifg network
  → unwrap → timeseries → velocity) recomputes from the updated phase history; the operational
  speedup is in skipping re-phase-linking the sealed history of a long stack.

## [v1.3.0] — 2026-06-17

### Added
- **Atmospheric corrections — ionospheric + tropospheric** (second half of v1.3.0), in the new
  `dolphin-corrections` crate. Both produce a per-acquisition range delay (meters) on the frame
  grid; the apply stage subtracts the per-date delay (relative to acquisition 0) from the
  inverted LOS-phase series **before velocity**. **Off by default** (opt-in via correction
  files, matching dolphin) — with none configured, `run_displacement` output is unchanged.
  - **Ionosphere (`dolphin-corrections::ionosphere`)** — IONEX GNSS TEC maps → L-band range
    delay via the closed-form `delay = TEC_LOS·K/f²` (`K = 40.31`; Yunjun et al. 2022 / Chen &
    Zebker 2012), **scaled to the configured carrier** (`1/f²`). The dominant L-band term:
    `(f_C/f_L)² ≈ 18×` C-band for the same TEC. Closed-form contract green; **validated on a
    real IGS final GIM from CDDIS** — 56.5 TECU → 14.4 m L-band delay (18.5× C-band).
  - **Troposphere (`dolphin-corrections::troposphere`)** — OPERA L4 (`OPERA_L4_TROPO-ZENITH_V1`)
    netCDF ingest via GDAL's `NETCDF:` driver, then a **reprojecting resample**: same-CRS grids
    take the bilinear path, cross-CRS grids (global EPSG:4326 product → UTM frame) take the new
    `warp_to_frame` (GDAL bilinear `reproject`), zenith→slant by `1/cos(inc)`. Synthesized-fixture
    and 4326→UTM warp contracts green (analytic delay recovered at known frame pixels `< 5e-3 m`,
    bare-warp + end-to-end through `build_troposphere`); the old CRS-mismatch `warn!` path is gone.
    **Real granule validated end-to-end on a real UTM frame** — the global EPSG:4326
    `OPERA_L4_TROPO-ZENITH_V1` granule warps onto the real Mexico City UTM 32614 384² frame:
    applied zenith mean **2.553 m** (slant@39° ≈ 3.285 m), physically consistent with the city's
    ~2.2 km altitude vs the 2.79 m sea-level centre. `DelayGrid` now carries the source CRS WKT;
    a CRS-less L4 grid spanning geographic-degree ranges is assigned EPSG:4326 (the plate-carrée
    product spec). See `VALIDATION.md`.
  - **RAiDER fallback (`dolphin-corrections::raider`)** — subprocess + GDAL ingest, **gated
    behind a `raider_available()` check like SNAPHU**; returns `RaiderUnavailable` rather than
    being stubbed when RAiDER is absent. The L4 path is primary.
  - `correction_options` config mirrors dolphin's `ionosphere_files` / `geometry_files` /
    `dem_file` (a dolphin YAML round-trips); `troposphere_files` (direct OPERA-L4 ingest),
    `incidence_angle_deg`, and `troposphere_variable` (default `"total"` = hydrostatic + wet)
    are **forward divergences** — dolphin derives troposphere from a DEM via RAiDER and has no
    `troposphere_files`. Layers surface on `DisplacementOutput.{ionosphere_delay,
    troposphere_delay}` and as `ionosphere_NN.tif` / `troposphere_NN.tif` COGs.
  - `dolphin-io::grid_centroid_lonlat` — frame-centre (lon, lat) via a CRS transform, to sample
    the coarse global IONEX grid at the frame.
- **NISAR / L-band geocoded-SLC ingest path** (first half of v1.3.0) — reads a NISAR L-band
  GSLC stack end-to-end into a displacement product.
  - `dolphin-io::nisar` — `read_nisar_rslc` / `read_nisar_stack` read the NISAR complex-`f32`
    `{r, i}` compound grid as `Cf32`; `read_nisar_geotransform` derives the affine transform
    from the NISAR `xCoordinates`/`yCoordinates` arrays and the `projection.epsg_code`
    attribute (GDAL returns identity for this layout). Contract test vs a synthesized
    NISAR-layout fixture (pixel values, grid shape, geotransform, EPSG).
  - **De-risk correction:** the prompt assumed NISAR was a *complex-int16* compound; the real
    `NISAR_L2_GSLC_BETA_V1` granule is **complex-`f32` `{r, i}`** (same layout as OPERA), so
    the only NISAR-specific code is the geocoding metadata reader. Validated end-to-end on a
    real 7.2 GB granule (reader + geotransform/EPSG) — see `VALIDATION.md`.
  - `input_options.input_type: InputType { opera_cslc (default) | nisar_gslc }` selects the
    reader. **Forward divergence** — dolphin v0.35.0 has no product-type field (it dispatches
    by workflow entrypoint); legacy YAML round-trips to `opera_cslc`.
  - L-band wavelength (≈0.2384 m) threads through `input_options.wavelength` to the `−λ/4π`
    velocity scaling (`velocity_uses_nisar_wavelength` proves the NISAR λ is used, not the S1
    default). No new solver — L-band is a parameter change.
  - End-to-end contract (`nisar_e2e_contract`): a multi-acquisition synthesized NISAR stack
    runs through `run_displacement` → typed output + COGs, grid/EPSG/geotransform correct.
  - **Limitation:** geometrically correct but **atmospherically uncorrected**. Ionospheric
    (~16× the C-band effect) + tropospheric corrections are a separate later v1.3.0 loop.

### Fixed
- **Interferogram sign convention — inverted LOS sign in v1.0.0–v1.2.0, now corrected.**
  `displacement.rs::unwrap_pair` formed the ifg as `sec·conj(ref)`; dolphin **production**
  (`interferogram.py`) forms `ref·conj(sec)`. The reversed order **globally inverted the LOS
  displacement *and* velocity sign of every release v1.0.0–v1.2.0** — subsidence read as uplift
  and vice-versa. It was invisible because the oracle generator (`oracle/gen_displacement.py`)
  carried the *same* inversion, so the sign-sensitive contracts proved Rust agreed with a
  flipped oracle, not with production. **Impact for eo:** the `velocity_mm_yr` sign (subsidence
  vs uplift) that drives GroundPulse risk tiers was inverted in v1.0–v1.2 and is now correct.
  Fixed in `e1db05a`; the oracle was corrected in lockstep (`2c85a79`). Backfilled this release
  with an **always-on analytic sign guard** (`sign_convention`, proven to go red if `unwrap_pair`
  is reverted) and a **gated real-data test** (`sign_real_data`, `SIGN_REF_PROD_IFG`) confirming
  dolphinRust matches a full production `dolphin run` on the F38502/Corcoran subsidence bowl —
  displacement correlation **−0.97 → +0.99** before/after the fix. See `VALIDATION.md`
  §"Interferogram sign convention".

## [Unreleased] — v1.2.0

### Added
- **CRLB uncertainty + sequential closure-phase quality layers** (`dolphin-phaselink`),
  validated against a **forward dolphin oracle v0.42.0** used *only* for these two layers
  (existing kernels stay validated at v0.35.0).
  - `crlb::estimate_crlb` — per-date Cramér–Rao σ from the Fisher information of the
    coherence model (`X = 2L·(Γ⊙Γ⁻¹−I)`, σ = `sqrt(diag(inv(ΘᵀXΘ+εI)))`), CPU `faer`/f64.
    Singular / fully-decorrelated Γ → `NaN` past the reference date (the v0.42 fix). This is
    the physical per-pixel uncertainty that feeds GroundPulse's `confidence_score`.
  - `closure::estimate_closure_phases` — nearest-neighbour triplet non-closure
    `∠(C[k,k+1]·C[k+1,k+2]·conj(C[k,k+2]))`; the prerequisite signal for phase-bias work.
  - Surfaced on `DisplacementOutput` (`crlb_sigma`, `closure_phase`, both `Option<Array3<f64>>`)
    and written as per-band COGs (`crlb_sigma_NN.tif`, `closure_phase_NN.tif`), sharing the
    grid CRS/geotransform; produced end-to-end by `run_displacement`.
  - Config flags match dolphin: `phase_linking.write_crlb` (default **on**),
    `phase_linking.write_closure_phase` (default **off**) — a real dolphin YAML round-trips.
  - Contracts: `quality_v042_contract` (CRLB σ + closure max |Δ| < 1e-4 vs v0.42.0;
    singular-Γ NaN matches; analytic consistency checks). GPU CRLB is a later follow-up.
- **tophu-style multi-scale unwrapping** (`dolphin-unwrap::unwrap_multiscale`) — OPERA's
  production multi-scale strategy driven over the existing SNAPHU wrapper: **coherence-weighted**
  coarse multilook (low-trust blocks masked + filled from trusted neighbours) → single SNAPHU
  unwrap → nearest upsample → overlapping tiled SNAPHU (rayon) → **overlap-based inter-tile
  cycle reconciliation** (maximum-reliability spanning forest over the coherent overlaps) →
  **feathered tile merge**. **Opt-in** via `unwrap_method: tophu`; **SNAPHU stays the default
  and the default build is behaviourally unchanged.**
  - Config: dolphin's `tophu_options` block (`ntiles`, `downsample_factor`, `init_method`,
    `cost`) is now modeled, so a real dolphin YAML round-trips it; new `UnwrapMethod::Tophu`
    routes the unwrap network through it (dolphin reserves its `multiscale_unwrap` for
    ICU/PHASS — we expose it driving the SNAPHU solver we ship).
  - Contracts: ramp recovery within the raw-SNAPHU envelope, coarse-pass round-trip, planted
    inter-tile 2π jump resolved, 2×2-grid loop-consistency, coherence-weighted-coarse-tracks-
    truth, fill, tile-cover, and up-sample unit tests.
  - **Measured win** (`bench/UNWRAP.md`): on the frozen large low-coherence scenes tophu now
    **beats** raw SNAPHU on all three metrics on both scenes — discontinuities −9 % on both,
    gross-cycle-error −10 % on the steep+decorr-ring scene, rms ≤ raw on both. The scenes,
    noise model, seeds and metrics are unchanged from the earlier honest-loss measurement;
    only the algorithm changed (coherence-weighted coarse + overlap-graph merge + feathered
    seams replacing the per-tile snap-to-coarse). Prefer tophu for large partly-decorrelated
    scenes; SNAPHU stays the simpler default for small/coherent scenes.
- **Per-ministack temporal-coherence stitching** (`dolphin-workflows::sequential`) — the
  cross-ministack temporal-coherence reduction is now dolphin's NaN-aware mean
  (`numpy.nanmean`, `_average_or_rename`) rather than a plain mean. Equal on all-finite
  layers (parity preserved), but a pixel masked/decorrelated in some ministacks now averages
  only the finite ones instead of being diluted toward zero — matching dolphin on
  many-ministack frames and closing the per-band CRLB/closure concatenation caveat. Contract
  `stitching_and_quality_match_oracle_multiministack` vs v0.42 oracle (`gen_stitch_v042.py`)
  on a 2-ministack stack: stitched temp_coh + concatenated CRLB + closure all < 1e-3.

## [Unreleased] — v1.1.0

### Added
- **GPU compute backend — first-class** (`wgpu`/Metal, f32; compiled into the **default
  build**). Runtime-selected via `worker_settings.compute_backend` (`auto` / `cpu` / `gpu`):
  `auto` uses the GPU at/above the ~128² crossover and the CPU below; **no GPU adapter,
  unsupported `nslc`, or a `no-gpu` build → automatic CPU fallback with a warning, never a
  panic.** The CPU (`faer`, f64) path stays the correctness reference. Covariance + EVD/EMI
  run in-shader (one thread per pixel); GPU covariance supports the SHP neighbor mask and the
  EMI β regularization. EMI uses an **all-pixel-accurate hybrid**: the kernel flags
  ill-conditioned / near-degenerate / borderline-PD pixels (bottom eigengap, Rayleigh
  wrong-mode guard, coherence floor, min Cholesky pivot) and the host recomputes that minority
  on f64 `faer`. Real Mexico 384² stack: **max Δφ 0.607 mm across every pixel, no π-rad tail**
  (EVD 0.176 mm). `MAX_NSLC` lifted 16→32 via deterministic threadgroup scratch (bit-identical
  run-to-run). Wired through `run_displacement` (`dolphin_phaselink::ComputeEngine`). Build
  CPU-only with `--no-default-features --features no-gpu`. Honest speed: end-to-end on an
  *integrated* M2 Pro the GPU is ~0.66× on the real stack (slower) and ~1.09× on synthetic
  stacks above ~192² — the value is correctness + portability to discrete NVIDIA/AMD (same WGSL,
  unchanged). See `bench/GPU.md` and `VALIDATION.md`.
- **Auto spatial reference-point selection** (dolphin v0.36 center-of-mass): the displacement
  series is referenced to a stable pixel — `timeseries_options.reference_point` if set, else
  the quality-weighted center of mass of the largest high-coherence region
  (`dolphin_timeseries::select_reference_point` / `reference_to_point`). The chosen point is
  exposed on `DisplacementOutput::reference_point`. The pinned v0.35.0 oracle uses `argmin`
  (no center-of-mass), so selection is contract-tested analytically.
- **Speed baseline** (`bench/`): reproducible dolphinRust-vs-dolphin benchmark with per-stage
  `tracing` timing in `run_displacement` (`RUST_LOG=info`). Real-frame phase-linking 3.6×,
  end-to-end 2.0× (unwrap-bound by an emulated snaphu binary). See `bench/README.md`.

### Validated
- **Velocity absolute scale on a real deforming scene** (B4): Mexico City burst
  T005-008704-IW1 — velocity TLS (orthogonal) slope ≈1.03 vs the oracle with matching
  magnitude, closing the documented real-data scale gap. See `VALIDATION.md`.

### Integration
- **GroundPulse (eo) adoption**: a `gp-dolphin` crate + standalone worker in `../eo`
  (branch `feature/gp-dolphin-rust`) calls `run_displacement` in-process via
  `spawn_blocking`, lands a velocity COG via `gp-storage`, and writes
  `displacement_aoi_summary` + `aoi_raster_products` rows in PostGIS. One real OPERA
  frame ran end-to-end. Isolated as its own Cargo workspace because dolphinRust's
  `hdf5-metno` (system HDF5 2.x) cannot share a binary graph with eo's static
  `hdf5-sys` (HDF5 1.x). Unpushed, pending review.

## [1.0.0] — 2026-06-16

First complete build: an end-to-end, library-first Rust rebuild of the OPERA / DISP-S1
displacement pipeline, validated against Python `dolphin` v0.35.0 as a reference oracle to
physically-meaningful tolerances.

### Added
- **End-to-end displacement pipeline** (`dolphin_workflows::run_displacement`): read CSLC
  stack → sequential phase linking (EVD/EMI) → interferogram network → SNAPHU unwrap →
  SBAS inversion → velocity. Synchronous and runtime-agnostic (no tokio) for `spawn_blocking`.
- **Typed public result** (`DisplacementOutput`): displacement cube, velocity (raster units),
  `velocity_mm_yr`, temporal coherence, acquisition days, EPSG, and geotransform — returned
  in memory and mirrored to disk.
- **L1/ADMM inversion** (dolphin's default least-absolute-deviations) alongside L2 weighted
  least squares; config-driven via `timeseries_options.method` (default L1). Matches the
  dolphin oracle to < 1.5e-6 on a redundant network.
- **Physical velocity** in mm/yr: acquisition dates are parsed from CSLC filenames
  (`input_options.cslc_date_fmt`) to derive real temporal baselines, and LOS phase is
  converted via `−λ/4π` (`input_options.wavelength`, else the Sentinel-1 default).
- **Temporal coherence** quality layer (ministack-averaged, dolphin's
  `temporal_coherence_average`), surfaced in the result and written as a raster.
- **Cloud-Optimized GeoTIFF outputs** (tiled, DEFLATE, overviews) for velocity, temporal
  coherence, and per-date displacement, sharing the CSLC grid's CRS + geotransform
  (`dolphin_io::read_geotransform` reads OPERA coordinate arrays + EPSG).
- **`dolphin` CLI** — a thin wrapper over `run_displacement` consuming a genuine dolphin
  `DisplacementWorkflow` YAML unchanged.
- **Real-data validation harness** (`validation/run.sh`, `compare.py`) and per-kernel oracle
  contract tests for every numerical crate.
- **Docs**: README quickstart (CLI + library), `docs/usage.md` integration guide (incl. the
  `spawn_blocking` pattern and output schema), and a runnable
  `crates/dolphin-workflows/examples/run_synthetic.rs`.
- `#![warn(missing_docs)]` on every crate; `cargo doc --no-deps` is clean.

### Validation
- Per-kernel contracts vs dolphin v0.35.0 `.npy` fixtures all pass (phase-link eigenvector
  overlap > 0.999, coherence < 1e-4, L1 < 1.5e-6).
- End-to-end synthetic single-burst equivalence: displacement corr 1.0000 / demeaned
  RMS ≤ 0.05 rad; velocity absolute scale a = 1.0000 (noise-free) → 0.9997 (realistic speckle).
- Real OPERA tier (4 bursts incl. Central Valley): config compatibility PASS; engine
  agreement PASS (displacement RMS residual ≤ 0.008 rad, matching velocity magnitude +
  temporal coherence). Reproducer: `validation/{fetch_real,crop_real,scan_coherence}.py`,
  `run_real.sh`.

### Changed
- **The GNSS harness supports frames wider than one burst.** `crop_real.py` crops every
  covering CSLC-S1-STATIC granule instead of exactly one, clamping a partially-overlapping
  neighbour to its intersection, and the runner passes them all as
  `correction_options.geometry_files` for `dolphin-corrections` to mosaic. Needed because a
  three-station frame clips the primary burst's valid LOS at a corner (3.21% of pixels), which
  the fail-loud coverage gate correctly rejects. Only same-track neighbours are admissible.

- **Tropospheric delay is now taken at each pixel's terrain elevation** (issue #38). The real
  OPERA L4 product resolves delay over 145 height levels and GDAL maps each to a band, so the
  reader's `rasterband(1)` used the −500 m level rather than the terrain — over-stating the
  epoch-relative differential delay by 1.9–7.5× at ~2250 m. `correction_options.dem_file` now
  drives per-pixel linear interpolation between the two bracketing levels, and a
  height-resolved granule supplied *without* a DEM is rejected rather than silently
  mis-corrected. On the MMX1/ICMX/MXTX frame the MMX1−MXTX relative differential delay comes
  out at 31.4 mm against 30.4 mm computed independently in Python, versus 68.1 mm from the old
  band-1 path. Superseded detail of the original guard (issue #38). GDAL exposes each of the real product's 145 height levels as a
  band, so reading `rasterband(1)` used the −500 m level rather than the terrain. Measured at
  the MMX1/ICMX/MXTX stations (~2250 m), that over-states the epoch-relative differential
  delay by 1.9–7.5× — enabling `troposphere_files` today would have applied a correction about
  twice too large and read as "correction doesn't help". Selecting the level needs a DEM;
  until then the reader fails loudly, as the LOS-coverage gate already does.

### Known limitations / deferred
- **Real-data velocity absolute scale under strong signal** not independently pinned (sampled
  coherent scenes were tectonically stable); scale confirmed on the synthetic tier.
- Multi-burst stitching is implemented but not yet exercised on a real multi-burst frame.
- CRLB / closure-phase rasters, complex-GeoTIFF (CFloat32) writer, NISAR custom geotransform,
  `EagerLoader` prefetch, and tophu/spurt/whirlwind unwrappers are deferred (see STATUS.md).

[Unreleased]: https://github.com/morton-analytics-llc/dolphinRust/compare/v1.6.0...HEAD
[v1.6.0]: https://github.com/morton-analytics-llc/dolphinRust/compare/v1.5.0...v1.6.0
[v1.5.0]: https://github.com/morton-analytics-llc/dolphinRust/compare/v1.4.0...v1.5.0
[1.0.0]: https://github.com/morton-analytics-llc/dolphinRust/releases/tag/v1.0.0

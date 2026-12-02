# dolphin-corrections — atmospheric phase corrections

Ionospheric + tropospheric range-delay modelling and the apply stage that subtracts
per-date delay from the displacement time series. Scientific reference: dolphin
`atmosphere/` (Yunjun et al. 2022; Chen & Zebker 2012). CPU only — this is delay
modelling + raster subtraction, no solver.

## Domain

- **Physical terms → apparent LOS displacement.** Workflow correction builders produce
  per-acquisition **meters toward the sensor** on the frame grid. Tropospheric
  path excess is negated; tide is positive ENU·LOS; ionospheric phase advance stays
  positive. The apply stage subtracts the apparent displacement
  *relative to acquisition 0* (the series' own reference) from the LOS-phase series via
  `φ = d · (-4π/λ)` — the inverse of the pipeline's `phase → displacement` factor
  `-λ/4π` — so corrected displacement = `measured − relative_delay` exactly. Needs
  `input_options.wavelength`; corrections error without it.

- **Ionosphere (dispersive, `1/f²`).** From GNSS IONEX vertical-TEC maps:
  `delay = TEC_LOS · K / f²` with `K = 40.31`, TEC in el/m² (1 TECU = 1e16), `f` the
  radar carrier. Zenith→LOS uses the thin-shell refraction angle (Yunjun eq. 8). At
  vertical incidence this is the exact analytic anchor `delay = vtec·1e16·K/f²`. **This
  is the dominant L-band term**: `delay ∝ 1/f²`, so NISAR L-band (`f≈1.257 GHz`) is
  `(f_C/f_L)² ≈ 18×` the Sentinel-1 C-band (`f≈5.405 GHz`) effect for the same TEC —
  always scale to the *configured* λ, never a C-band constant. IONEX is coarse
  (2.5°×5°), so VTEC is sampled once at the frame centre per date (`grid_centroid_lonlat`
  → lon/lat; acquisition time-of-day from the granule name) and projected to a uniform
  delay grid. **IONEX rules (typed `IonexError`, `ionosphere.rs`):** map times are the
  `EPOCH OF CURRENT MAP` records, never `first + n·INTERVAL`; they must strictly increase
  and match the header's `EPOCH OF FIRST/LAST MAP` (`EpochOrder` / `EpochMismatch`); an
  acquisition outside `[first, last]` is `TemporalCoverage`, never an extrapolation; a raw
  `9999` cell is missing before the `EXPONENT` scaling (never `999.9` TECU); and any
  positive trilinear weight on a missing cell makes the sample `MissingTec`, not a number.
  Contract fixture: `tests/fixtures/IGS0OPSFIN_20230010000_01D_02H_GIM.maps01_13.INX`
  (two genuine IGS GIM maps; its COMMENT records list the source lines kept).

- **Troposphere (non-dispersive).** Same delay in meters for L- and C-band. GroundPulse
  policy (settled 2026-11-03): serve uncorrected by default; HRRR via RAiDER primary, OPERA
  TROPO (HRES) backup; adopt per site only when it beats uncorrected against GNSS. Code path
  for the OPERA product: the public OPERA L4 tropospheric netCDF (DISP-S1-aligned), read via GDAL's
  `NETCDF:` driver and resampled onto the frame grid — `resample_bilinear` when the
  product shares the frame CRS, `warp_to_frame` (GDAL bilinear `reproject`) when it
  differs (the global EPSG:4326 L4 product → a UTM frame). The L4 grid carries no CRS
  through GDAL's NETCDF driver, so a geographic-degree-range geotransform is assigned
  EPSG:4326 (the plate-carrée product). AOI-local runs transform the densified target
  envelope into the source CRS and read only its native window plus one bilinear halo;
  missing CRS, incomplete coverage, and target-intersecting nodata fail closed. Fallback: RAiDER
  (`raider.py` subprocess) — **gated behind an availability check like SNAPHU, never
  stubbed**; absent ⇒ `RaiderUnavailable` and the path is skipped (deferred), not faked.

- **Solid earth tide (`solid_earth_tide.rs`, issue #21).** Not a propagation delay — real
  lunisolar ground motion — but it enters a repeat-pass measurement the same way, so it is
  computed as an **equivalent range delay** (`−(Δr · l̂)`, `l̂` ground→sensor). The
  workflow negates that range effect before summing it with the signed iono/tropo
  apparent displacements for `subtract_delay`. IERS 2010 §7.1.1 step-1 degree-2 in-phase,
  `h₂ = 0.6078`, `l₂ = 0.0847`, with Astronomical-Almanac low-precision Sun/Moon ephemerides
  (mean equinox of date, so precession cancels against GMST rather than accumulating).
  **Needs no external file** — only the granule's `YYYYMMDDThhmmss` and per-pixel LOS — so
  it is flag-gated (`correction_options.solid_earth_tide`, off by default) rather than
  file-gated, and `is_enabled()` accounts for it. Both inputs are hard requirements: the
  tide is semidiurnal (a defaulted time can be half a cycle wrong) and a 3-D vector cannot
  be projected into LOS from a scalar incidence. Evaluated **per pixel** — it varies ~3 mm
  across a 100 km frame, so the IONEX-style single centre sample would discard real signal;
  lon/lat comes from bilinear interpolation of the four frame corners, whose error is tens
  of meters and therefore ~0.003 mm of tide. The ephemeris is hoisted out of the pixel loop
  (it dominates otherwise: 153 s → 13 s on a 9.7 Mpx × 13-date frame). Ocean tidal loading
  is **not** modelled.

- **Per-pixel LOS geometry (`geometry.rs`).** Ingests the **CSLC-S1-STATIC**-layout layers
  (built in-house by `dolphin-l1::static_layers` in production) — ground→sensor LOS unit-vector components (`/data/los_east`, `/data/los_north`, f32,
  read by `dolphin-io::read_los_layers`) and resolves them onto the frame grid, replacing the
  scalar `incidence_angle_deg` when supplied. `up = +sqrt(max(0, 1−e²−n²))`, ellipsoidal
  incidence `= acos(up)·180/π` (character-identical to dolphin `atmosphere/ionosphere.py`; this
  is the ellipsoid-normal angle the zenith→slant `1/cos` mapping needs — **not**
  `local_incidence_angle`, which is terrain-relative). Atmospheric slant is then per-pixel
  `1/up`. **CSLC-S1-STATIC is per-burst**, so a multi-burst frame needs the per-burst granule
  list, mosaicked (first-covered-burst wins). Granules that overlap must **agree** there —
  median LOS angle difference ≤ 1° over the shared pixels, else `GeometryOverlapMismatch`; the
  provenance identity check is track-scoped, not burst-scoped, so the along-track neighbour
  STATIC a frame needs is accepted and this is what keeps it honest (#39).
  **Nodata rule matches dolphin (`nodata=0`):** every
  component is reprojected via `warp_to_frame` (GDAL fills off-coverage with exactly 0), so a
  frame pixel is valid iff `east≠0 || north≠0` and finite; for S1 (incidence 30–46°) a valid
  pixel always has a substantial e/n, so `(0,0)` uniquely marks fill. Frame pixels no granule
  covers are **masked** — NaN in all three components, so nodata in every downstream product,
  never interpolated and never a silent 0°/nadir pixel — and counted
  (`LosGeometry::outside_static` → provenance `outside_static_pixel_count` /
  `outside_static_fraction`). The run is refused (`GeometryCoverage`) only when the outside
  fraction exceeds `LosCoverageOptions::max_outside_static_fraction` (default 10%,
  `DEFAULT_MAX_OUTSIDE_STATIC_FRACTION`): eo's corridor frames ran 0.3% and 0.6% past the one
  STATIC granule staged per burst (an edge strip, masked), while 31.4% outside is a third of
  the frame with no geometry — a wrong or missing granule, refused. `resolve_los_geometry`
  uses the default; `resolve_los_geometry_with_options` takes the gate. The resolved
  `LosGeometry{east,north,up}` is also the front door for the GPS ENU→LOS harness
  (`d_los = d_e·east + d_n·north + d_u·up`, ground→sensor). Design + deferrals (iono ground→shell
  mapping, seam nearest-resample): `md/design/per-pixel-los-geometry.md`.

## Config (dolphin parity + forward divergence)

`CorrectionOptions` mirrors dolphin's `ionosphere_files` / `geometry_files` / `dem_file`
so a dolphin YAML round-trips. `troposphere_files` (direct OPERA-L4 ingest),
`incidence_angle_deg`, `troposphere_variable` are dolphinRust-only — dolphin instead
derives troposphere from `dem_file` via RAiDER. **Both corrections are opt-in (off by
default)**: empty file lists ⇒ no-op ⇒ output bit-identical to the uncorrected run.

## Conventions

- Correction math is proven on analytic/synthesized fixtures (closed-form TEC→delay,
  IONEX parse, synthesized L4 netCDF) regardless of network. **Real-source fetch (IONEX
  from CDDIS, OPERA L4 from ASF/PODAAC, RAiDER) is best-effort and deferred-with-receipts
  if unreachable** — see VALIDATION.md. Never stub a source.
- Keep delay functions pure and small; the apply stage is the only mutator.

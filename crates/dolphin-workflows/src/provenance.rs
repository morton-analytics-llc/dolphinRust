//! Geometry-provenance artifact (dolphinRust #1 / eo #120).
//!
//! Assembles per-run geometry provenance from real product metadata — never from
//! config knobs, filename guesses, or platform nominals — and writes it as
//! `geometry_provenance.json` beside the rasters. Absent provenance is explicit:
//! a `null` scalar always pairs with an `absent` entry carrying the reason, and
//! `decomposition_geometry_complete` is the fail-safe bit GroundPulse gates
//! asc/desc decomposition on. The one exception is DEM product identity, which no
//! raster carries: it is recorded verbatim from the caller's
//! `correction_options.dem_product` assertion and labelled as such. Design + per-field sources:
//! `md/design/geometry-provenance.md`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;
use dolphin_core::config::DisplacementWorkflow;
use dolphin_corrections::geometry::OutsideStatic;
use dolphin_corrections::LosGeometry;
use dolphin_io::{
    read_cslc_burst_metadata, read_cslc_dem_source, read_cslc_identification, read_cslc_orbit,
    read_cslc_orbit_type, CslcBurstMetadata, CslcIdentification, CslcOrbit,
};
use serde::{Deserialize, Serialize};

use crate::crop::ProcessingBoundsProvenance;
use crate::phase_steps::{CycleStepProvenance, JunctionProvenance};

/// Artifact filename inside `work_directory`.
pub const GEOMETRY_PROVENANCE_FILENAME: &str = "geometry_provenance.json";

const SCHEMA: &str = "dolphinrust-geometry-provenance/8";
const METHOD_VERSION: &str = "8.0.0";

/// Stable `corrections_applied` names, in disclosure order (issue #130 / eo#483).
const CORRECTION_SOLID_EARTH_TIDE: &str = "solid_earth_tide";
const CORRECTION_PLATE_MOTION: &str = "plate_motion";
const CORRECTION_IONOSPHERE: &str = "ionosphere";
const CORRECTION_TROPOSPHERE: &str = "troposphere";
/// Per-date frame plane of the temporally detrended series (`correction_options.nonlinear_ramp`).
const CORRECTION_NONLINEAR_RAMP: &str = "nonlinear_ramp";
const CORRECTION_LAYOVER_SHADOW_MASK: &str = "layover_shadow_mask";
/// NISAR GSLC `<frequency group>/mask` applied at publication (#210).
const CORRECTION_NATIVE_QUALITY_MASK: &str = "native_quality_mask";
/// Versioned rule used to turn locally incomplete temporal tiles into nodata.
pub const INPUT_COVERAGE_POLICY_VERSION: &str = "complete-temporal-tile/1";
/// Genuine coherence-matrix-magnitude raster, distinct from estimator-fit
/// `temporal_coherence.tif`; relative to `work_directory`.
const PHASE_LINKING_COHERENCE_KEY: &str = "phase_linking_coherence.tif";
const PHASE_SIMILARITY_KEY: &str = "phase_similarity.tif";
const DATETIME_FORMAT: &str = "%Y-%m-%d %H:%M:%S%.f";

const HEADING_SPREAD_GATE_DEG: f64 = 1.0;
const RANGE_SPACING_GATE_M: f64 = 1e-6;
const AZIMUTH_SPACING_GATE_M: f64 = 0.1;
const TIME_OF_DAY_GATE_S: f64 = 60.0;
/// Single-subswath incidence spreads are ~1.6° std; cross-subswath mixes exceed
/// 4° — a frame-level scalar incidence is not a safe decomposition input there.
const INCIDENCE_SPREAD_GATE_DEG: f64 = 3.0;

const WGS84_A_M: f64 = 6_378_137.0;
const WGS84_B_M: f64 = 6_356_752.314_245;

/// Machine-readable geometry provenance for one displacement run. Scalar `None`
/// always pairs with an `Absent` entry in `geometry_provenance.fields`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometryProvenance {
    /// Schema identifier (`dolphinrust-geometry-provenance/8`).
    pub schema: String,
    /// Derivation method version.
    pub method_version: String,
    /// `ascending`/`descending`, normalized lowercase.
    pub orbit_direction: Option<String>,
    /// Orbit ephemeris class: `precise` or `restituted` when sourced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_ephemeris_class: Option<String>,
    /// Spatial mean ellipsoidal incidence over the output grid, degrees.
    pub incidence_angle_deg: Option<f64>,
    /// Population std of the per-pixel incidence, degrees.
    pub incidence_angle_spread_deg: Option<f64>,
    /// Minimum per-pixel incidence, degrees.
    pub incidence_angle_min_deg: Option<f64>,
    /// Maximum per-pixel incidence, degrees.
    pub incidence_angle_max_deg: Option<f64>,
    /// Frame pixels outside every supplied CSLC-S1-STATIC granule, masked to
    /// nodata in every product (never interpolated); present when LOS resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outside_static_pixel_count: Option<usize>,
    /// `outside_static_pixel_count / frame_pixels`; the run is refused above the
    /// resolver's `max_outside_static_fraction` gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outside_static_fraction: Option<f64>,
    /// Platform-velocity azimuth in the scene-center ENU frame, degrees clockwise
    /// from geographic north, `[0, 360)`.
    pub heading_deg: Option<f64>,
    /// Native slant-range pixel spacing, meters.
    pub native_range_spacing_m: Option<f64>,
    /// Ground-projected azimuth line spacing, meters.
    pub native_azimuth_spacing_m: Option<f64>,
    /// Zero-doppler mid-time seconds-of-day (UTC), mean across granules.
    pub acquisition_time_of_day_utc_s: Option<f64>,
    /// DEM pixel width, in the units of the DEM's own horizontal CRS. Describes
    /// the **correction** DEM (`correction_options.dem_file` /
    /// `nisar_ellipsoidal_dem_file`) used for atmospheric/geometric correction —
    /// not the DEM that shaped the CSLC phase itself; see
    /// [`Self::cslc_dem_source`] for that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_grid_spacing_x: Option<f64>,
    /// DEM pixel height (magnitude), same units as [`Self::dem_grid_spacing_x`].
    /// Describes the correction DEM; see [`Self::dem_grid_spacing_x`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_grid_spacing_y: Option<f64>,
    /// CRS unit the DEM grid spacings are expressed in (e.g. `degree`, `metre`).
    /// Describes the correction DEM; see [`Self::dem_grid_spacing_x`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_grid_spacing_units: Option<String>,
    /// Vertical CRS name carried by the DEM (e.g. `EGM96 height`), when it has
    /// one. Never inferred: a DEM with no vertical CRS leaves this absent rather
    /// than asserting ellipsoidal heights. Describes the correction DEM; see
    /// [`Self::dem_grid_spacing_x`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_vertical_datum: Option<String>,
    /// CSLC-shaping DEM dataset identity (e.g. `"Copernicus DEM 30 m (WGS84
    /// ellipsoid)"`), read from `/metadata/processing_information/inputs/dem_source`
    /// on every CSLC and CSLC-S1-STATIC granule — the DEM that actually shaped the
    /// CSLC phase, distinct from the correction-DEM fields above (issue #167,
    /// eo#483 Table 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cslc_dem_source: Option<String>,
    /// Dataset name of the correction DEM as asserted by the caller in
    /// `correction_options.dem_product` (issue #131, eo#483 Table 5). Recorded
    /// verbatim, never inferred from the raster; absent when not asserted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_product_name: Option<String>,
    /// `dsm` or `dtm`, as asserted; see [`Self::dem_product_name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_surface_model: Option<String>,
    /// Stated vertical accuracy in metres, as asserted; read it with
    /// [`Self::dem_vertical_accuracy_statistic`]. See [`Self::dem_product_name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_vertical_accuracy_m: Option<f64>,
    /// `rmse`, `le90` or `le95`: the statistic [`Self::dem_vertical_accuracy_m`] is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_vertical_accuracy_statistic: Option<String>,
    /// Period the DEM heights represent, as asserted; see [`Self::dem_product_name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dem_validity_epoch: Option<String>,
    /// Artifact key of the phase-linking coherence raster, relative to
    /// `work_directory`; absent when `calc_average_coh` is disabled.
    pub phase_linking_coherence: Option<String>,
    /// Artifact key of the spatial phase-similarity raster, relative to
    /// `work_directory`; absent when `write_phase_similarity` is disabled.
    pub phase_similarity: Option<String>,
    /// Fail-safe decomposition gate: `orbit_direction`, `incidence_angle_deg`, and
    /// `heading_deg` all sourced AND incidence spread within the gate.
    pub decomposition_geometry_complete: bool,
    /// AOI target/analysis/read-window contract; absent for full-frame runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processing_bounds: Option<ProcessingBoundsProvenance>,
    /// Aggregate, identifier-free receipt for temporal input coverage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_coverage: Option<InputCoverageProvenance>,
    /// Per-pixel step across each ministack boundary, summarized over the
    /// analysis frame before the publication masks (E4, 2026-09-15). Absent
    /// only for products assembled without an inverted series.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ministack_junctions: Option<JunctionProvenance>,
    /// Per-date integer-cycle steps detected inside connected components on the
    /// same raw series, summarized over the analysis frame (E4, 2026-09-15).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle_steps: Option<CycleStepProvenance>,
    /// Correction categories enabled on this run, in a fixed disclosure order;
    /// empty (never null) when none ran (issue #130 / eo#483 Table 5). Computed
    /// directly from `CorrectionOptions`, `layover_shadow_mask_files` and
    /// `input_options.apply_native_input_masks` — every
    /// current run can state this with certainty, so unlike the geometry fields
    /// above there is no absent case. An artifact written before this field
    /// existed deserializes it as an empty, historical vec, not a reconstruction.
    #[serde(default)]
    pub corrections_applied: Vec<String>,
    /// The velocity time-function model composed from `TimeseriesOptions`, e.g.
    /// `"linear"`, `"linear+seasonal"`, `"linear+seasonal+step(2)"`,
    /// `"linear+relaxation(1)"` (issue #130 / eo#483 Table 5). Customer-facing
    /// string; the composition order is fixed by [`time_function_model`]. An
    /// artifact written before this field existed deserializes it as `""`.
    #[serde(default)]
    pub time_function_model: String,
    /// How the final spatial reference pixel was chosen. Absent only for
    /// products published without a spatial reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_selection: Option<ReferenceSelectionProvenance>,
    /// Per-field source files/keys/method — the block eo persists as JSONB.
    pub geometry_provenance: ProvenanceBlock,
}

/// The final spatial reference and the rule that chose it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceSelectionProvenance {
    /// Rule that produced the pixel: `configured` (`timeseries_options.reference_point`),
    /// `largest_component_centroid`, or `coherent_support`. A `coherent_support`
    /// run that fell back reports `largest_component_centroid` here.
    pub method: String,
    /// Versioned identity of `method`.
    pub method_version: String,
    /// The rule the config asked for (`timeseries_options.reference_selection`);
    /// `configured` when a fixed `reference_point` was set.
    pub requested_method: String,
    /// True when `coherent_support` found no candidate and the legacy rule chose.
    pub fell_back: bool,
    /// Reference row on the output grid.
    pub row: usize,
    /// Reference column on the output grid.
    pub col: usize,
    /// Temporal coherence at the reference pixel.
    pub temporal_coherence: f64,
    /// Coherence floor of the `coherent_support` candidate pool; absent for
    /// the other rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence_floor: Option<f64>,
    /// Pixels in the `coherent_support` candidate pool (0 when it fell back);
    /// absent for the other rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_pool_pixels: Option<usize>,
    /// Pixels in the 8-connected candidate region the reference was drawn from;
    /// absent unless `coherent_support` chose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_region_pixels: Option<usize>,
}

/// Identifier-free coverage receipt for one displacement output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputCoverageProvenance {
    /// Versioned tile-validity policy.
    pub policy_version: String,
    /// Total number of planned phase-linking tiles across included bursts.
    pub total_tiles: usize,
    /// Tiles with complete temporal support that were phase-linked.
    pub linked_tiles: usize,
    /// Tiles emitted as nodata because at least one acquisition was locally empty.
    pub nodata_tiles: usize,
    /// Per-burst aggregate counts, using stable planner ordinals only.
    pub bursts: Vec<BurstCoverageProvenance>,
    /// Number of pixels in the final target grid.
    pub output_pixels: usize,
    /// Final target pixels with complete temporal support.
    pub valid_pixels: usize,
    /// `valid_pixels / output_pixels`, or zero for an empty grid.
    pub valid_fraction: f64,
    /// Bursts dropped from this run entirely (never phase-linked, never
    /// stitched) because every acquisition was non-finite everywhere in the
    /// burst (issue #245 / eo#833) — a burst that only grazes the AOI's
    /// discovery box. Additive field: an artifact written before it existed
    /// deserializes it as empty, not a reconstruction. Schema unchanged
    /// (dolphinrust-geometry-provenance/7): purely informational, gates
    /// nothing downstream.
    #[serde(default)]
    pub excluded_bursts: Vec<ExcludedBurstProvenance>,
}

/// Aggregate temporal-coverage counts for one planned burst.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BurstCoverageProvenance {
    /// Stable zero-based burst position in the planner input.
    pub burst_index: usize,
    /// Number of selected acquisitions in the burst.
    pub acquisition_count: usize,
    /// Total planned tiles for the burst.
    pub total_tiles: usize,
    /// Tiles with complete temporal support.
    pub linked_tiles: usize,
    /// Tiles emitted as nodata for incomplete temporal support.
    pub nodata_tiles: usize,
}

/// A burst dropped from a run before stitching, and why (issue #245 / eo#833).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludedBurstProvenance {
    /// Stable zero-based burst position in the planner input.
    pub burst_index: usize,
    /// The burst's identifier (e.g. `T078-165678-IW1`).
    pub burst_id: String,
    /// Stable machine-readable reason, e.g. `globally_all_nonfinite`.
    pub reason: String,
}

/// The nested provenance block naming source metadata keys + method version.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceBlock {
    /// Derivation method version (self-contained copy for JSONB persistence).
    pub method_version: String,
    /// Per-field provenance, keyed by the top-level scalar name.
    pub fields: BTreeMap<String, FieldProvenance>,
}

/// Where one exported field came from — or why it is absent.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FieldProvenance {
    /// Read/derived from real product metadata.
    Sourced {
        /// Granule filenames the value was read from.
        source_files: Vec<String>,
        /// HDF5 keys involved.
        source_keys: Vec<String>,
        /// Derivation method (versioned by `method_version`).
        method: String,
        /// Raw product string before normalization, where applicable.
        #[serde(skip_serializing_if = "Option::is_none")]
        raw_value: Option<String>,
        /// Caveat that does not invalidate sourcing (e.g. spread-gate breach).
        #[serde(skip_serializing_if = "Option::is_none")]
        note: Option<String>,
    },
    /// Not sourceable — never defaulted.
    Absent {
        /// Why (missing keys, inconsistency, unsupported input type, …).
        reason: String,
    },
}

/// Per-granule metadata bundle (all three groups read successfully).
struct GranuleMeta {
    name: String,
    ident: CslcIdentification,
    burst: CslcBurstMetadata,
    orbit: CslcOrbit,
}

/// Per-granule derived geometry.
struct GranuleGeometry {
    heading_deg: f64,
    azimuth_spacing_m: f64,
    time_of_day_s: f64,
}

/// Assemble the run's geometry provenance from the config's input granules and the
/// resolved per-pixel LOS geometry (when CSLC-S1-STATIC layers were supplied).
#[must_use]
pub fn assemble_geometry_provenance(
    cfg: &DisplacementWorkflow,
    los: Option<&LosGeometry>,
) -> GeometryProvenance {
    assemble_geometry_provenance_with_bounds(cfg, los, None)
}

/// Assemble geometry provenance with the optional AOI-local processing-window
/// contract produced by the bounded planner.
#[must_use]
pub fn assemble_geometry_provenance_with_bounds(
    cfg: &DisplacementWorkflow,
    los: Option<&LosGeometry>,
    processing_bounds: Option<ProcessingBoundsProvenance>,
) -> GeometryProvenance {
    assemble_geometry_provenance_with_coverage(
        cfg,
        los,
        los.map(LosGeometry::outside_static),
        processing_bounds,
        None,
    )
}

/// Assemble geometry plus identifier-free input-coverage provenance.
///
/// `outside_static` is the resolver's count, taken before the publication
/// validity mask NaNs the geometry at every pixel it masks; deriving it from
/// `los` here would count those too.
#[must_use]
pub fn assemble_geometry_provenance_with_coverage(
    cfg: &DisplacementWorkflow,
    los: Option<&LosGeometry>,
    outside_static: Option<OutsideStatic>,
    processing_bounds: Option<ProcessingBoundsProvenance>,
    input_coverage: Option<InputCoverageProvenance>,
) -> GeometryProvenance {
    let mut fields = BTreeMap::new();
    let cslc = read_granules(cfg, &mut fields);
    let orbit_direction = orbit_direction(&cslc, &mut fields);
    let orbit_ephemeris_class = orbit_ephemeris_class(cfg, &mut fields);
    let cslc_dem_source = cslc_dem_source(cfg, &mut fields);
    let heading_deg = heading(&cslc, &mut fields);
    let native_range_spacing_m = range_spacing(&cslc, &mut fields);
    let native_azimuth_spacing_m = azimuth_spacing(&cslc, &mut fields);
    let acquisition_time_of_day_utc_s = time_of_day(&cslc, &mut fields);
    let dem = dem_identity(cfg, &mut fields);
    let dem_product = dem_product(cfg, &mut fields);
    let incidence = incidence(cfg, los, &cslc, &mut fields);

    for (field, prov) in &fields {
        if let FieldProvenance::Absent { reason } = prov {
            tracing::warn!(field, reason, "geometry provenance field absent");
        }
    }
    let incidence_ok = incidence.is_some_and(|s| s.std_deg <= INCIDENCE_SPREAD_GATE_DEG);
    // Time-of-day rides on the same derivation as heading; when granules are
    // readable it can only be absent through its consistency gate, which signals a
    // mixed stack (e.g. an adjacent relative orbit slipped in) — withhold safety.
    GeometryProvenance {
        schema: SCHEMA.into(),
        method_version: METHOD_VERSION.into(),
        orbit_direction: orbit_direction.clone(),
        orbit_ephemeris_class,
        cslc_dem_source,
        incidence_angle_deg: incidence.map(|s| s.mean_deg),
        incidence_angle_spread_deg: incidence.map(|s| s.std_deg),
        incidence_angle_min_deg: incidence.map(|s| s.min_deg),
        incidence_angle_max_deg: incidence.map(|s| s.max_deg),
        outside_static_pixel_count: outside_static.map(|outside| outside.pixel_count),
        outside_static_fraction: outside_static.map(|outside| outside.fraction),
        heading_deg,
        native_range_spacing_m,
        native_azimuth_spacing_m,
        acquisition_time_of_day_utc_s,
        dem_grid_spacing_x: dem.grid_spacing_x,
        dem_grid_spacing_y: dem.grid_spacing_y,
        dem_grid_spacing_units: dem.grid_spacing_units,
        dem_vertical_datum: dem.vertical_datum,
        dem_product_name: dem_product.name,
        dem_surface_model: dem_product.surface_model,
        dem_vertical_accuracy_m: dem_product.vertical_accuracy_m,
        dem_vertical_accuracy_statistic: dem_product.vertical_accuracy_statistic,
        dem_validity_epoch: dem_product.validity_epoch,
        phase_linking_coherence: cfg
            .phase_linking
            .calc_average_coh
            .then(|| PHASE_LINKING_COHERENCE_KEY.into()),
        phase_similarity: cfg
            .phase_linking
            .write_phase_similarity
            .then(|| PHASE_SIMILARITY_KEY.into()),
        decomposition_geometry_complete: orbit_direction.is_some()
            && heading_deg.is_some()
            && acquisition_time_of_day_utc_s.is_some()
            && incidence_ok,
        processing_bounds,
        input_coverage,
        ministack_junctions: None,
        cycle_steps: None,
        corrections_applied: corrections_applied(cfg),
        time_function_model: time_function_model(cfg),
        reference_selection: None,
        geometry_provenance: ProvenanceBlock {
            method_version: METHOD_VERSION.into(),
            fields,
        },
    }
}

/// Write the artifact into `dir` (unconditionally, overwriting any previous run's
/// file — a stale artifact would misattribute prior provenance to this run).
///
/// # Errors
/// Propagates serialization and filesystem errors; a failed write fails the run.
pub fn write_geometry_provenance(dir: &Path, prov: &GeometryProvenance) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    let json = serde_json::to_string_pretty(prov)?;
    std::fs::write(dir.join(GEOMETRY_PROVENANCE_FILENAME), json + "\n")?;
    Ok(())
}

/// Correction categories this run's `CorrectionOptions`,
/// `layover_shadow_mask_files` and native input masks actually enable, in a
/// fixed disclosure order.
/// Deterministic from config alone: every current run can state this with
/// certainty, so (unlike the geometry fields above) there is no absent case.
fn corrections_applied(cfg: &DisplacementWorkflow) -> Vec<String> {
    let corrections = &cfg.correction_options;
    let mut applied = Vec::new();
    if corrections.solid_earth_tide {
        applied.push(CORRECTION_SOLID_EARTH_TIDE.into());
    }
    if corrections.plate_motion_model.is_some() {
        applied.push(CORRECTION_PLATE_MOTION.into());
    }
    if !corrections.ionosphere_files.is_empty() || corrections.split_spectrum_ionosphere.is_some() {
        applied.push(CORRECTION_IONOSPHERE.into());
    }
    if !corrections.troposphere_files.is_empty() || !corrections.troposphere_epochs.is_empty() {
        applied.push(CORRECTION_TROPOSPHERE.into());
    }
    if corrections.nonlinear_ramp {
        applied.push(CORRECTION_NONLINEAR_RAMP.into());
    }
    // Native OPERA masks read the same STATIC `layover_shadow_mask` at
    // publication (#195); NISAR's native mask is the GSLC's own quality layer,
    // disclosed under its own name (#210).
    let native_masks = cfg.input_options.apply_native_input_masks;
    let nisar = cfg.input_options.input_type.is_nisar();
    if !cfg.layover_shadow_mask_files.is_empty() || (native_masks && !nisar) {
        applied.push(CORRECTION_LAYOVER_SHADOW_MASK.into());
    }
    if native_masks && nisar {
        applied.push(CORRECTION_NATIVE_QUALITY_MASK.into());
    }
    applied
}

/// The velocity time-function model composed from `TimeseriesOptions`, in the
/// fixed order `linear` + `seasonal` + `step(n)` + `relaxation(n)`.
fn time_function_model(cfg: &DisplacementWorkflow) -> String {
    let timeseries = &cfg.timeseries_options;
    let mut model = String::from("linear");
    if timeseries.velocity_seasonal {
        model.push_str("+seasonal");
    }
    if !timeseries.velocity_step_dates.is_empty() {
        model.push_str(&format!("+step({})", timeseries.velocity_step_dates.len()));
    }
    if !timeseries.velocity_relaxation.is_empty() {
        model.push_str(&format!(
            "+relaxation({})",
            timeseries.velocity_relaxation.len()
        ));
    }
    model
}

/// Fields whose provenance comes from the CSLC acquisition granules.
const CSLC_FIELDS: [&str; 5] = [
    "orbit_direction",
    "heading_deg",
    "native_range_spacing_m",
    "native_azimuth_spacing_m",
    "acquisition_time_of_day_utc_s",
];

const ORBIT_EPHEMERIS_FIELD: &[&str] = &["orbit_ephemeris_class"];

const CSLC_DEM_SOURCE_FIELD: &[&str] = &["cslc_dem_source"];
const CSLC_DEM_SOURCE_KEY: &str = "/metadata/processing_information/inputs/dem_source";

/// Fields read from the run's DEM raster.
const DEM_FIELDS: [&str; 4] = [
    "dem_grid_spacing_x",
    "dem_grid_spacing_y",
    "dem_grid_spacing_units",
    "dem_vertical_datum",
];

/// The DEM subset that comes from the geotransform + horizontal CRS together.
const DEM_GRID_FIELDS: &[&str] = &[
    "dem_grid_spacing_x",
    "dem_grid_spacing_y",
    "dem_grid_spacing_units",
];

/// `Sourced` entry with no raw value or note (the common case).
fn sourced(source_files: Vec<String>, source_keys: Vec<String>, method: &str) -> FieldProvenance {
    FieldProvenance::Sourced {
        source_files,
        source_keys,
        method: method.into(),
        raw_value: None,
        note: None,
    }
}

/// Mark `names` absent with a shared `reason`; returns `None` for tail-position use.
fn mark_absent<T>(
    fields: &mut BTreeMap<String, FieldProvenance>,
    names: &[&str],
    reason: &str,
) -> Option<T> {
    for name in names {
        fields.insert(
            (*name).into(),
            FieldProvenance::Absent {
                reason: reason.into(),
            },
        );
    }
    None
}

/// Read all three metadata groups from every CSLC granule. On any failure, mark
/// every CSLC-derived field absent (sourced requires the full stack readable) and
/// return `None`.
fn read_granules(
    cfg: &DisplacementWorkflow,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<Vec<GranuleMeta>> {
    if cfg.input_options.input_type.is_nisar() {
        let reason = "NISAR GSLC geometry metadata mapping not implemented";
        return mark_absent(fields, &CSLC_FIELDS, reason);
    }
    if cfg.cslc_file_list.is_empty() {
        return mark_absent(fields, &CSLC_FIELDS, "cslc_file_list is empty");
    }
    let read = |path: &PathBuf| -> Result<GranuleMeta, String> {
        let name = granule_name(path);
        let context = |e: dolphin_io::IoError| format!("granule {name}: {e}");
        Ok(GranuleMeta {
            ident: read_cslc_identification(path).map_err(context)?,
            burst: read_cslc_burst_metadata(path).map_err(context)?,
            orbit: read_cslc_orbit(path).map_err(context)?,
            name: granule_name(path),
        })
    };
    match cfg.cslc_file_list.iter().map(read).collect() {
        Ok(granules) => Some(granules),
        Err(reason) => mark_absent(fields, &CSLC_FIELDS, &reason),
    }
}

fn granule_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into(),
    )
}

fn granule_names(granules: &[GranuleMeta]) -> Vec<String> {
    granules.iter().map(|g| g.name.clone()).collect()
}

/// Read and classify `/metadata/orbit/orbit_type` independently from the
/// geometry metadata bundle. Missing or invalid orbit class never erases other
/// readable geometry provenance.
fn orbit_ephemeris_class(
    cfg: &DisplacementWorkflow,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<String> {
    if cfg.input_options.input_type.is_nisar() {
        return mark_absent(
            fields,
            ORBIT_EPHEMERIS_FIELD,
            "NISAR GSLC orbit ephemeris class mapping not implemented",
        );
    }
    if cfg.cslc_file_list.is_empty() {
        return mark_absent(fields, ORBIT_EPHEMERIS_FIELD, "cslc_file_list is empty");
    }
    let mut raw_values = Vec::with_capacity(cfg.cslc_file_list.len());
    for path in &cfg.cslc_file_list {
        let name = granule_name(path);
        match read_cslc_orbit_type(path) {
            Ok(value) => raw_values.push(value),
            Err(error) => {
                return mark_absent(
                    fields,
                    ORBIT_EPHEMERIS_FIELD,
                    &format!("granule {name}: orbit_type unreadable ({error})"),
                );
            }
        }
    }
    let normalized = raw_values
        .iter()
        .map(|value| {
            value
                .trim_matches(|character: char| {
                    character == '\0' || character.is_ascii_whitespace()
                })
                .to_ascii_uppercase()
        })
        .collect::<Vec<_>>();
    let Some(first) = normalized.first() else {
        return mark_absent(fields, ORBIT_EPHEMERIS_FIELD, "orbit_type values are empty");
    };
    let class = match first.as_str() {
        "POEORB" => "precise",
        "RESORB" => "restituted",
        _ => {
            return mark_absent(
                fields,
                ORBIT_EPHEMERIS_FIELD,
                &format!("unrecognized orbit_type values {raw_values:?}"),
            );
        }
    };
    if normalized.iter().any(|value| value != first) {
        return mark_absent(
            fields,
            ORBIT_EPHEMERIS_FIELD,
            &format!("orbit_type inconsistent across granules: {raw_values:?}"),
        );
    }
    fields.insert(
        "orbit_ephemeris_class".into(),
        FieldProvenance::Sourced {
            source_files: cfg.cslc_file_list.iter().map(|path| granule_name(path)).collect(),
            source_keys: vec!["/metadata/orbit/orbit_type".into()],
            method: "read scalar per granule, case-insensitive consistency; POEORB=precise, RESORB=restituted".into(),
            raw_value: Some(raw_values[0].clone()),
            note: None,
        },
    );
    Some(class.into())
}

/// Read and classify `/metadata/processing_information/inputs/dem_source` across
/// every CSLC and CSLC-S1-STATIC granule — the DEM that shaped the CSLC phase,
/// read independently from the identification/orbit/burst metadata bundle so one
/// missing or unreadable key never erases other readable geometry provenance.
fn cslc_dem_source(
    cfg: &DisplacementWorkflow,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<String> {
    if cfg.input_options.input_type.is_nisar() {
        return mark_absent(
            fields,
            CSLC_DEM_SOURCE_FIELD,
            "NISAR GSLC dem_source mapping not implemented",
        );
    }
    let granules: Vec<&PathBuf> = cfg
        .cslc_file_list
        .iter()
        .chain(cfg.correction_options.geometry_files.iter())
        .collect();
    if granules.is_empty() {
        return mark_absent(
            fields,
            CSLC_DEM_SOURCE_FIELD,
            "cslc_file_list and geometry_files are both empty",
        );
    }
    let mut names = Vec::with_capacity(granules.len());
    let mut raw_values = Vec::with_capacity(granules.len());
    for path in granules {
        let name = granule_name(path);
        match read_cslc_dem_source(path) {
            Ok(value) => {
                names.push(name);
                raw_values.push(value);
            }
            Err(error) => {
                return mark_absent(
                    fields,
                    CSLC_DEM_SOURCE_FIELD,
                    &format!("granule {name}: dem_source unreadable ({error})"),
                );
            }
        }
    }
    let trimmed: Vec<&str> = raw_values
        .iter()
        .map(|value| {
            value.trim_matches(|character: char| {
                character == '\0' || character.is_ascii_whitespace()
            })
        })
        .collect();
    let Some(&first) = trimmed.first() else {
        return mark_absent(fields, CSLC_DEM_SOURCE_FIELD, "dem_source values are empty");
    };
    if trimmed.iter().any(|&value| value != first) {
        let distinct = trimmed
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        return mark_absent(
            fields,
            CSLC_DEM_SOURCE_FIELD,
            &format!("mixed dem_source across granules ({distinct} distinct values)"),
        );
    }
    fields.insert(
        "cslc_dem_source".into(),
        FieldProvenance::Sourced {
            source_files: names,
            source_keys: vec![CSLC_DEM_SOURCE_KEY.into()],
            method:
                "read scalar per CSLC/STATIC granule, trim NUL/whitespace, require byte-identical"
                    .into(),
            raw_value: Some(raw_values[0].clone()),
            note: None,
        },
    );
    Some(first.to_string())
}

/// Fields recorded from the caller's `correction_options.dem_product`.
const DEM_PRODUCT_FIELDS: [&str; 5] = [
    "dem_product_name",
    "dem_surface_model",
    "dem_vertical_accuracy_m",
    "dem_vertical_accuracy_statistic",
    "dem_validity_epoch",
];

const DEM_PRODUCT_METHOD: &str =
    "caller-asserted in correction_options.dem_product, recorded verbatim; not read from the raster";

/// DEM product identity as asserted by the caller.
#[derive(Default)]
struct DemProductIdentity {
    name: Option<String>,
    surface_model: Option<String>,
    vertical_accuracy_m: Option<f64>,
    vertical_accuracy_statistic: Option<String>,
    validity_epoch: Option<String>,
}

/// Record `correction_options.dem_product` verbatim, attributing each field
/// to its config key and the DEM file it describes; every unasserted attribute
/// is absent under its own key.
fn dem_product(
    cfg: &DisplacementWorkflow,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> DemProductIdentity {
    let options = &cfg.correction_options;
    let Some(product) = &options.dem_product else {
        mark_absent::<()>(
            fields,
            &DEM_PRODUCT_FIELDS,
            "correction_options.dem_product not supplied",
        );
        return DemProductIdentity::default();
    };
    let dem_files: Vec<String> = options
        .dem_file
        .as_ref()
        .or(options.nisar_ellipsoidal_dem_file.as_ref())
        .map(|path| granule_name(path))
        .into_iter()
        .collect();
    let mut record = |field: &str, key: &str, asserted: bool| {
        let provenance = if asserted {
            sourced(
                dem_files.clone(),
                vec![format!("correction_options.dem_product.{key}")],
                DEM_PRODUCT_METHOD,
            )
        } else {
            FieldProvenance::Absent {
                reason: format!("correction_options.dem_product.{key} not supplied"),
            }
        };
        fields.insert(field.into(), provenance);
    };
    let accuracy = product.vertical_accuracy;
    record("dem_product_name", "name", true);
    record(
        "dem_surface_model",
        "surface_model",
        product.surface_model.is_some(),
    );
    record(
        "dem_vertical_accuracy_m",
        "vertical_accuracy.value_m",
        accuracy.is_some(),
    );
    record(
        "dem_vertical_accuracy_statistic",
        "vertical_accuracy.statistic",
        accuracy.is_some(),
    );
    record(
        "dem_validity_epoch",
        "validity_epoch",
        product.validity_epoch.is_some(),
    );
    DemProductIdentity {
        name: Some(product.name.clone()),
        surface_model: product.surface_model.map(|model| model.as_str().into()),
        vertical_accuracy_m: accuracy.map(|accuracy| accuracy.value_m),
        vertical_accuracy_statistic: accuracy.map(|accuracy| accuracy.statistic.as_str().into()),
        validity_epoch: product.validity_epoch.clone(),
    }
}

/// DEM identity read from the configured elevation raster itself.
#[derive(Default)]
struct DemIdentity {
    grid_spacing_x: Option<f64>,
    grid_spacing_y: Option<f64>,
    grid_spacing_units: Option<String>,
    vertical_datum: Option<String>,
}

/// Grid spacing and vertical CRS of the run's DEM, read from the file's own
/// geotransform and spatial reference. `dem_file` wins when both DEM paths are
/// set; the NISAR ellipsoidal DEM is the fallback so a NISAR run is not blank.
fn dem_identity(
    cfg: &DisplacementWorkflow,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> DemIdentity {
    let options = &cfg.correction_options;
    let Some(path) = options
        .dem_file
        .as_ref()
        .or(options.nisar_ellipsoidal_dem_file.as_ref())
    else {
        mark_absent::<()>(
            fields,
            &DEM_FIELDS,
            "no DEM configured (correction_options.dem_file and \
             correction_options.nisar_ellipsoidal_dem_file are both unset)",
        );
        return DemIdentity::default();
    };
    let name = granule_name(path);
    let grid = match read_dem_grid(path) {
        Ok(grid) => grid,
        Err(reason) => {
            mark_absent::<()>(fields, &DEM_FIELDS, &format!("DEM {name}: {reason}"));
            return DemIdentity::default();
        }
    };
    for field in DEM_GRID_FIELDS {
        fields.insert(
            (*field).into(),
            sourced(
                vec![name.clone()],
                vec!["GDAL:geotransform".into(), "GDAL:spatial_ref".into()],
                "pixel width/height from the affine geotransform; unit name from the DEM's own CRS",
            ),
        );
    }
    let Some(vertical_datum) = grid.vertical_datum else {
        mark_absent::<()>(
            fields,
            &["dem_vertical_datum"],
            &format!("DEM {name}: no vertical CRS on the file's spatial reference"),
        );
        return DemIdentity {
            grid_spacing_x: Some(grid.spacing_x),
            grid_spacing_y: Some(grid.spacing_y),
            grid_spacing_units: Some(grid.units),
            vertical_datum: None,
        };
    };
    fields.insert(
        "dem_vertical_datum".into(),
        FieldProvenance::Sourced {
            source_files: vec![name],
            source_keys: vec!["GDAL:spatial_ref/VERT_CS".into()],
            method: "vertical CRS name of the DEM's compound spatial reference".into(),
            raw_value: Some(vertical_datum.clone()),
            note: None,
        },
    );
    DemIdentity {
        grid_spacing_x: Some(grid.spacing_x),
        grid_spacing_y: Some(grid.spacing_y),
        grid_spacing_units: Some(grid.units),
        vertical_datum: Some(vertical_datum),
    }
}

struct DemGrid {
    spacing_x: f64,
    spacing_y: f64,
    units: String,
    vertical_datum: Option<String>,
}

/// Open the DEM and read its grid spacing, CRS unit name, and vertical CRS name.
/// Every failure is a reason string; nothing here is defaulted.
fn read_dem_grid(path: &Path) -> Result<DemGrid, String> {
    let dataset = gdal::Dataset::open(path).map_err(|error| format!("unreadable ({error})"))?;
    let geotransform = dataset
        .geo_transform()
        .map_err(|error| format!("no geotransform ({error})"))?;
    let spatial_ref = dataset
        .spatial_ref()
        .map_err(|error| format!("no spatial reference ({error})"))?;
    let units = dem_units(&spatial_ref).ok_or_else(|| {
        "spatial reference is neither projected nor geographic, so the grid spacing has no \
         nameable unit"
            .to_string()
    })?;
    Ok(DemGrid {
        spacing_x: geotransform[1].abs(),
        spacing_y: geotransform[5].abs(),
        units,
        vertical_datum: spatial_ref
            .get_attr_value("VERT_CS", 0)
            .ok()
            .flatten()
            .filter(|name| !name.is_empty()),
    })
}

fn dem_units(spatial_ref: &gdal::spatial_ref::SpatialRef) -> Option<String> {
    match spatial_ref.is_projected() {
        true => spatial_ref.linear_units_name(),
        false => spatial_ref
            .is_geographic()
            .then(|| spatial_ref.angular_units_name())
            .flatten(),
    }
}

/// `/identification/orbit_pass_direction`, case-insensitive, all granules agreeing.
fn orbit_direction(
    cslc: &Option<Vec<GranuleMeta>>,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<String> {
    let granules = cslc.as_ref()?;
    let raw: Vec<&str> = granules
        .iter()
        .map(|g| g.ident.orbit_pass_direction.as_str())
        .collect();
    let normalized: Vec<String> = raw.iter().map(|v| v.to_ascii_lowercase()).collect();
    let value = &normalized[0];
    if !matches!(value.as_str(), "ascending" | "descending") {
        return mark_absent(
            fields,
            &["orbit_direction"],
            &format!("unrecognized orbit_pass_direction {:?}", raw[0]),
        );
    }
    if normalized.iter().any(|v| v != value) {
        return mark_absent(
            fields,
            &["orbit_direction"],
            &format!("orbit_pass_direction inconsistent across granules: {raw:?}"),
        );
    }
    fields.insert(
        "orbit_direction".into(),
        FieldProvenance::Sourced {
            source_files: granule_names(granules),
            source_keys: vec!["/identification/orbit_pass_direction".into()],
            method: "read scalar per granule, case-insensitive consistency".into(),
            raw_value: Some(raw[0].into()),
            note: None,
        },
    );
    Some(value.clone())
}

/// Keys behind the per-granule orbit-geometry derivation.
fn orbit_geometry_keys() -> Vec<String> {
    [
        "/metadata/orbit/time",
        "/metadata/orbit/velocity_x",
        "/metadata/orbit/velocity_y",
        "/metadata/orbit/velocity_z",
        "/metadata/orbit/position_x",
        "/metadata/orbit/position_y",
        "/metadata/orbit/position_z",
        "/metadata/orbit/reference_epoch",
        "/identification/zero_doppler_start_time",
        "/identification/zero_doppler_end_time",
        "/metadata/processing_information/input_burst_metadata/center",
    ]
    .map(String::from)
    .to_vec()
}

/// Derive per-granule geometry, or mark `fields` absent with the failing reason.
fn derived_geometry(
    cslc: &Option<Vec<GranuleMeta>>,
    fields: &mut BTreeMap<String, FieldProvenance>,
    for_fields: &[&str],
) -> Option<Vec<GranuleGeometry>> {
    let granules = cslc.as_ref()?;
    match granules.iter().map(granule_geometry).collect() {
        Ok(derived) => Some(derived),
        Err(reason) => mark_absent(fields, for_fields, &reason),
    }
}

/// Platform-velocity heading in scene-center ENU: circular mean across granules.
fn heading(
    cslc: &Option<Vec<GranuleMeta>>,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<f64> {
    let derived = derived_geometry(cslc, fields, &["heading_deg"])?;
    let headings: Vec<f64> = derived.iter().map(|d| d.heading_deg).collect();
    let (mean, max_dev) = circular_mean_deg(&headings);
    if !mean.is_finite() || max_dev > HEADING_SPREAD_GATE_DEG {
        let reason = format!(
            "heading spread {max_dev:.3}° exceeds {HEADING_SPREAD_GATE_DEG}° gate (or non-finite)"
        );
        return mark_absent(fields, &["heading_deg"], &reason);
    }
    let method = "ECEF velocity linearly interpolated at mid zero-doppler time, rotated to ENU \
                  at scene center (geodetic lat); atan2(v_e, v_n); vector-sum circular mean \
                  across granules";
    fields.insert(
        "heading_deg".into(),
        sourced(granule_names(cslc.as_ref()?), orbit_geometry_keys(), method),
    );
    Some(mean)
}

/// `range_pixel_spacing`: a constant of the acquisition mode; exact agreement.
fn range_spacing(
    cslc: &Option<Vec<GranuleMeta>>,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<f64> {
    let granules = cslc.as_ref()?;
    let values: Vec<f64> = granules
        .iter()
        .map(|g| g.burst.range_pixel_spacing_m)
        .collect();
    let (min, max) = min_max(&values);
    // `any(!finite)` (not `min.is_finite()`): f64::min/max swallow NaN, so a NaN
    // sample would otherwise pass the gate and serialize a sourced-looking null.
    if values.iter().any(|v| !v.is_finite()) || min <= 0.0 || max - min > RANGE_SPACING_GATE_M {
        let reason = format!(
            "range_pixel_spacing non-finite, non-positive, or inconsistent across granules \
             ({min}..{max})"
        );
        return mark_absent(fields, &["native_range_spacing_m"], &reason);
    }
    let keys =
        vec!["/metadata/processing_information/input_burst_metadata/range_pixel_spacing".into()];
    fields.insert(
        "native_range_spacing_m".into(),
        sourced(
            granule_names(granules),
            keys,
            "read scalar per granule, exact consistency (slant-range spacing)",
        ),
    );
    Some(values[0])
}

/// Ground-projected azimuth line spacing: mean across granules.
fn azimuth_spacing(
    cslc: &Option<Vec<GranuleMeta>>,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<f64> {
    let derived = derived_geometry(cslc, fields, &["native_azimuth_spacing_m"])?;
    let values: Vec<f64> = derived.iter().map(|d| d.azimuth_spacing_m).collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let max_dev = values.iter().map(|v| (v - mean).abs()).fold(0.0, f64::max);
    if !mean.is_finite() || mean <= 0.0 || max_dev > AZIMUTH_SPACING_GATE_M {
        let reason = format!(
            "azimuth spacing deviation {max_dev:.4} m exceeds {AZIMUTH_SPACING_GATE_M} m gate \
             (or non-finite/non-positive)"
        );
        return mark_absent(fields, &["native_azimuth_spacing_m"], &reason);
    }
    let mut keys = orbit_geometry_keys();
    keys.push("/metadata/processing_information/input_burst_metadata/azimuth_time_interval".into());
    let method = "azimuth_time_interval × |v_ecef| × r_earth(lat)/|r_platform| (ground-projected \
                  azimuth line spacing); mean across granules";
    fields.insert(
        "native_azimuth_spacing_m".into(),
        sourced(granule_names(cslc.as_ref()?), keys, method),
    );
    Some(mean)
}

/// Zero-doppler mid-time seconds-of-day: mean across granules.
fn time_of_day(
    cslc: &Option<Vec<GranuleMeta>>,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<f64> {
    let derived = derived_geometry(cslc, fields, &["acquisition_time_of_day_utc_s"])?;
    let values: Vec<f64> = derived.iter().map(|d| d.time_of_day_s).collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let max_dev = values.iter().map(|v| (v - mean).abs()).fold(0.0, f64::max);
    if !mean.is_finite() || max_dev > TIME_OF_DAY_GATE_S {
        let reason = format!(
            "zero-doppler time-of-day deviation {max_dev:.1} s exceeds {TIME_OF_DAY_GATE_S} s \
             gate (or non-finite)"
        );
        return mark_absent(fields, &["acquisition_time_of_day_utc_s"], &reason);
    }
    let keys = vec![
        "/identification/zero_doppler_start_time".into(),
        "/identification/zero_doppler_end_time".into(),
    ];
    fields.insert(
        "acquisition_time_of_day_utc_s".into(),
        sourced(
            granule_names(cslc.as_ref()?),
            keys,
            "mid zero-doppler time seconds-of-day (UTC); mean across granules",
        ),
    );
    Some(mean)
}

/// Incidence stats from the resolved per-pixel LOS — never from the
/// `correction_options.incidence_angle_deg` atmospheric knob.
fn incidence(
    cfg: &DisplacementWorkflow,
    los: Option<&LosGeometry>,
    cslc: &Option<Vec<GranuleMeta>>,
    fields: &mut BTreeMap<String, FieldProvenance>,
) -> Option<dolphin_corrections::geometry::IncidenceStats> {
    const FIELD: &[&str] = &["incidence_angle_deg"];
    if cfg.correction_options.geometry_files.is_empty() {
        let reason = "correction_options.geometry_files not supplied (no CSLC-S1-STATIC geometry)";
        return mark_absent(fields, FIELD, reason);
    }
    let Some(stats) = los.and_then(LosGeometry::incidence_stats) else {
        return mark_absent(fields, FIELD, "per-pixel LOS geometry not resolved");
    };
    if !(stats.mean_deg.is_finite() && stats.std_deg.is_finite()) {
        return mark_absent(fields, FIELD, "incidence statistics non-finite");
    }
    // A wrong-track/wrong-pass STATIC yields plausible incidence (up is
    // sign-insensitive) — cross-check its identity against the CSLC stack.
    let consistency_note = if cfg.input_options.input_type.is_nisar() {
        if cfg
            .correction_options
            .geometry_files
            .iter()
            .any(|p| !cfg.cslc_file_list.contains(p))
        {
            return mark_absent(
                fields,
                FIELD,
                "NISAR geometry must come from the immutable GSLC inputs",
            );
        }
        None
    } else {
        match cslc.as_ref() {
            Some(granules) => {
                if let Err(reason) =
                    verify_static_consistency(&cfg.correction_options.geometry_files, granules)
                {
                    return mark_absent(fields, FIELD, &reason);
                }
                None
            }
            None => Some(
                "consistency with CSLC stack unverified (CSLC identification unreadable); \
             decomposition gate is closed via the CSLC-derived fields anyway"
                    .to_string(),
            ),
        }
    };
    let spread_note = (stats.std_deg > INCIDENCE_SPREAD_GATE_DEG).then(|| {
        format!(
            "incidence spread {:.2}° > {INCIDENCE_SPREAD_GATE_DEG}° gate (multi-subswath \
             frame?) — decomposition_geometry_complete withheld",
            stats.std_deg
        )
    });
    let note = match (spread_note, consistency_note) {
        (Some(a), Some(b)) => Some(format!("{a}; {b}")),
        (a, b) => a.or(b),
    };
    fields.insert(
        "incidence_angle_deg".into(),
        FieldProvenance::Sourced {
            source_files: cfg
                .correction_options
                .geometry_files
                .iter()
                .map(|p| granule_name(p))
                .collect(),
            source_keys: cfg
                .correction_options
                .nisar_geometry_group
                .as_ref()
                .map_or_else(
                    || vec!["/data/los_east".into(), "/data/los_north".into()],
                    |group| {
                        vec![
                            format!("{group}/losUnitVectorX"),
                            format!("{group}/losUnitVectorY"),
                        ]
                    },
                ),
            method: "mean/std/min/max over finite pixels of degrees(acos(los_up)), \
                 up = +sqrt(1−e²−n²), on the resolved output grid"
                .into(),
            raw_value: None,
            note,
        },
    );
    Some(stats)
}

/// Verify each CSLC-S1-STATIC granule belongs to the same pass and **track** as
/// the CSLC stack (STATIC products carry the same `/identification` group). A
/// mismatched STATIC would otherwise source plausible-but-wrong incidence.
///
/// Burst identity is deliberately *not* required: a frame can extend past the
/// valid LOS of the bursts whose CSLCs are being processed, and covering it needs
/// the along-track neighbour STATIC — whose burst is by definition not in the
/// stack (#39). Track identity is the physical requirement; a same-track
/// neighbour's LOS is checked against the mosaic in the overlap by
/// [`dolphin_corrections::geometry::resolve_los_geometry`].
fn verify_static_consistency(
    geometry_files: &[PathBuf],
    granules: &[GranuleMeta],
) -> Result<(), String> {
    let stack_passes: Vec<String> = granules
        .iter()
        .map(|g| g.ident.orbit_pass_direction.to_ascii_lowercase())
        .collect();
    let stack_tracks: Vec<String> = granules
        .iter()
        .map(|g| burst_track(&g.ident.burst_id))
        .collect();
    for path in geometry_files {
        let name = granule_name(path);
        let ident = read_cslc_identification(path)
            .map_err(|e| format!("STATIC granule {name}: identification unreadable ({e}) — cannot verify pass/track consistency"))?;
        let pass = ident.orbit_pass_direction.to_ascii_lowercase();
        if !stack_passes.contains(&pass) {
            return Err(format!(
                "STATIC granule {name} orbit_pass_direction {:?} does not match the CSLC stack",
                ident.orbit_pass_direction
            ));
        }
        let track = burst_track(&ident.burst_id);
        if !stack_tracks.contains(&track) {
            return Err(format!(
                "STATIC granule {name} track {track:?} (burst_id {:?}) is not on the CSLC stack's \
                 track set {stack_tracks:?}",
                normalize_burst_id(&ident.burst_id)
            ));
        }
    }
    Ok(())
}

/// Normalize a burst id for comparison (`T144-308011-IW2` ≡ `t144_308011_iw2`).
fn normalize_burst_id(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

/// Track prefix of a burst id (`T144-308011-IW2` → `t144`). Falls back to the
/// whole normalized id when the id carries no separator, so an unparseable id
/// stays strict rather than matching everything.
fn burst_track(raw: &str) -> String {
    let normalized = normalize_burst_id(raw);
    normalized
        .split_once('_')
        .map_or(normalized.clone(), |(track, _)| track.to_string())
}

/// Heading, azimuth spacing, and time-of-day for one granule.
fn granule_geometry(g: &GranuleMeta) -> Result<GranuleGeometry, String> {
    let context = |what: &str| format!("granule {}: {what}", g.name);
    let epoch = parse_datetime(&g.orbit.reference_epoch)
        .ok_or_else(|| context("unparseable orbit reference_epoch"))?;
    let start = parse_datetime(&g.ident.zero_doppler_start_time)
        .ok_or_else(|| context("unparseable zero_doppler_start_time"))?;
    let end = parse_datetime(&g.ident.zero_doppler_end_time)
        .ok_or_else(|| context("unparseable zero_doppler_end_time"))?;
    let mid = start + (end - start) / 2;
    let t_mid_s = seconds_between(epoch, mid);
    if g.orbit.time_s.len() < 2 {
        return Err(context("fewer than 2 orbit state vectors"));
    }
    // Out-of-span interpolation would silently clamp to an edge state vector and
    // produce a plausible-but-wrong sourced heading.
    let (t_first, t_last) = (g.orbit.time_s[0], g.orbit.time_s[g.orbit.time_s.len() - 1]);
    if !t_mid_s.is_finite() || t_mid_s < t_first || t_mid_s > t_last {
        return Err(context(&format!(
            "mid zero-doppler time {t_mid_s:.1}s outside orbit state-vector span \
             [{t_first:.1}, {t_last:.1}]s"
        )));
    }
    let velocity = interp3_clamped(&g.orbit.time_s, &g.orbit.velocity_mps, t_mid_s);
    let position = interp3_clamped(&g.orbit.time_s, &g.orbit.position_m, t_mid_s);
    let [lon_deg, lat_deg] = g.burst.center_lonlat_deg;
    let heading_deg = enu_heading_deg(velocity, lon_deg.to_radians(), lat_deg.to_radians());
    let azimuth_spacing_m = g.burst.azimuth_time_interval_s
        * norm3(velocity)
        * (geocentric_radius_m(lat_deg.to_radians()) / norm3(position));
    let midnight = mid
        .date()
        .and_hms_opt(0, 0, 0)
        .ok_or_else(|| context("bad date"))?;
    Ok(GranuleGeometry {
        heading_deg,
        azimuth_spacing_m,
        time_of_day_s: seconds_between(midnight, mid),
    })
}

fn parse_datetime(raw: &str) -> Option<NaiveDateTime> {
    NaiveDateTime::parse_from_str(raw.trim(), DATETIME_FORMAT).ok()
}

fn seconds_between(from: NaiveDateTime, to: NaiveDateTime) -> f64 {
    (to - from)
        .num_microseconds()
        .map_or(f64::NAN, |us| us as f64 / 1e6)
}

/// `numpy.interp`-style clamped linear interpolation of `[x, y, z]` samples.
fn interp3_clamped(t: &[f64], values: &[[f64; 3]], x: f64) -> [f64; 3] {
    let hi = t.partition_point(|&ti| ti < x).clamp(1, t.len() - 1);
    let lo = hi - 1;
    let span = t[hi] - t[lo];
    let frac = if span == 0.0 {
        0.0
    } else {
        ((x - t[lo]) / span).clamp(0.0, 1.0)
    };
    std::array::from_fn(|i| values[lo][i] + frac * (values[hi][i] - values[lo][i]))
}

/// Velocity azimuth (degrees clockwise from north, `[0, 360)`) in the ENU frame at
/// geodetic `(lon, lat)`.
fn enu_heading_deg(v: [f64; 3], lon_rad: f64, lat_rad: f64) -> f64 {
    let east = [-lon_rad.sin(), lon_rad.cos(), 0.0];
    let north = [
        -lat_rad.sin() * lon_rad.cos(),
        -lat_rad.sin() * lon_rad.sin(),
        lat_rad.cos(),
    ];
    let dot = |a: [f64; 3]| a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    dot(east).atan2(dot(north)).to_degrees().rem_euclid(360.0)
}

/// WGS84 geocentric radius at geodetic latitude.
fn geocentric_radius_m(lat_rad: f64) -> f64 {
    let (a, b) = (WGS84_A_M, WGS84_B_M);
    let (cos, sin) = (lat_rad.cos(), lat_rad.sin());
    let num = (a * a * cos).powi(2) + (b * b * sin).powi(2);
    let den = (a * cos).powi(2) + (b * sin).powi(2);
    (num / den).sqrt()
}

fn norm3(v: [f64; 3]) -> f64 {
    v.iter().map(|c| c * c).sum::<f64>().sqrt()
}

/// Vector-sum circular mean (degrees, `[0, 360)`) and the max angular deviation of
/// any sample from it.
fn circular_mean_deg(headings: &[f64]) -> (f64, f64) {
    let (sin, cos) = headings
        .iter()
        .map(|h| h.to_radians().sin_cos())
        .fold((0.0, 0.0), |(s, c), (hs, hc)| (s + hs, c + hc));
    let mean = sin.atan2(cos).to_degrees().rem_euclid(360.0);
    let max_dev = headings
        .iter()
        .map(|h| ((h - mean).rem_euclid(360.0) + 540.0).rem_euclid(360.0) - 180.0)
        .fold(0.0, |acc: f64, d: f64| acc.max(d.abs()));
    (mean, max_dev)
}

fn min_max(values: &[f64]) -> (f64, f64) {
    values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        })
}

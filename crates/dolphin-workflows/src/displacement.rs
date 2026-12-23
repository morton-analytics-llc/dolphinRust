//! End-to-end displacement pipeline (port of `workflows/displacement.py`).
//!
//! Order: group inputs by burst → per-burst sequential phase linking → stitch
//! bursts onto the frame grid → ifg network → SNAPHU unwrap → SBAS inversion →
//! velocity → write COGs. Single-burst stacks take the stitch identity path.
//! Synchronous; the host app bridges to its runtime.

use std::collections::BTreeMap;
use std::ffi::CStr;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use dolphin_core::config::{
    CompressedSlcPlan, ComputeBackend, DisplacementWorkflow, InputType, ReferenceSelectionMethod,
    TimeseriesMethod, TimeseriesOptions, UnwrapMethod,
};
use dolphin_core::{BlockIndices, Cf32, Cf64, HalfWindow, Strides};
use dolphin_io::{
    covariance_identity_index_peak_bytes, covariance_source_model_identity_digest,
    read_aligned_raster_window, read_cslc_shape, read_cslc_window, read_geotransform,
    read_nisar_geotransform, read_nisar_window, recover_incomplete_covariance_operator,
    write_raster, write_raster_with_metadata, CovarianceBurstPlan, CovarianceOperatorBlock,
    CovarianceOperatorGrid, CovarianceOperatorMetadata, CovarianceOperatorPlan,
    CovarianceOperatorWriter, CovarianceReplayStatus, GeoInfo, SourceReplayIdentity,
    StitchedCovarianceStatus,
};
use dolphin_phaselink::polarimetric::{PolarimetricMethod, PolarimetricParams};
use dolphin_phaselink::{
    all_non_finite_acquisition_indices, correct_phase_bias, estimate_bias_velocity, ComputeEngine,
};
use dolphin_ps::PsResult;

use dolphin_timeseries::{
    build_network, check_correction_network, correct_loop_closure_errors,
    estimate_velocity_with_diagnostics, estimate_velocity_with_model,
    estimate_velocity_with_uncertainty, get_incidence_matrix, invert_stack, invert_stack_l1,
    invert_stack_with_uncertainty, loop_closure_qc, mask_failed_loops, network_triplets,
    reference_to_point, select_coherent_reference_point, select_dolphin_reference_point,
    select_reference_point, L1Config, LoopClosureQc, NetworkConfig, PixelCorrection,
    RelaxationTerm, VelocityCadenceStatus, VelocityModel, VelocityUncertaintyStatus,
    COHERENT_SUPPORT_METHOD_VERSION, DEFAULT_CLOSURE_TOLERANCE_CYCLES, DOLPHIN_CANDIDATE_THRESHOLD,
};
use dolphin_timeseries::{
    detect_cycle_steps_with_junctions, CycleStepDetection, DEFAULT_CYCLE_STEP_HALF_WINDOW,
    DEFAULT_CYCLE_STEP_TOLERANCE_CYCLES, JUNCTION_SUPPORT_LOOK_RADII, MIN_CYCLE_STEP_NEIGHBOURS,
};
use dolphin_unwrap::native::NativeConfig;
use dolphin_unwrap::{CostMode, InitMethod, TophuConfig, UnwrapConfig, WhirlwindConfig};
use ndarray::{s, Array2, Array3, ArrayView2, ArrayView3, ArrayViewMut2, Axis};
use sha2::{Digest, Sha256};

use crate::acquisition_screening::screen_inputs;
use crate::burst::{
    burst_offset, frame_grid, resolve_layover_shadow_masks, workflow_groups, BurstGeo, FrameGrid,
};
use crate::corrections::{apply_corrections, apply_corrections_with_ownership, CorrectionLayers};
use crate::covariance_artifact::{
    finalize_covariance_artifact, preflight_covariance_artifact_disk_with_identity_index,
    CovarianceArtifactDiskAdmission, CovarianceArtifactManifest, CovarianceArtifactTransaction,
};
use crate::crop::{plan_bounds, BoundedPlan, BurstWindow};
use crate::cslc_covariance_source::{
    empirical_factor_config, CslcCovarianceManifest, CslcCovarianceSourceResolver,
    CslcCovarianceValidityReader, CSLC_COVARIANCE_SOURCE_MODEL,
    CSLC_COVARIANCE_SOURCE_MODEL_VERSION, CSLC_COVARIANCE_SOURCE_PROVIDER,
    CSLC_COVARIANCE_SOURCE_PROVIDER_VERSION,
};
use crate::dates::parse_date;
use crate::phase_steps::{
    junction_epochs, junction_steps, step_components, CycleStepProvenance, JunctionProvenance,
    JunctionStep, MinistackReference,
};
use crate::provenance::{
    BurstCoverageProvenance, ExcludedBurstProvenance, GeometryProvenance, InputCoverageProvenance,
    ReferenceSelectionProvenance, INPUT_COVERAGE_POLICY_VERSION,
};
use crate::sequential::{
    run_sequential_masked_with_covariance_capture,
    run_sequential_masked_with_covariance_capture_and_source_factors, run_sequential_polarimetric,
    run_sequential_resumable_with_ps, run_sequential_with_covariance_capture,
    run_sequential_with_covariance_capture_and_source_factors, update_sequential_with_ps,
    NodataBorder, PlacedConfig, PsSelection, SequentialConfig, SequentialCovarianceCaptureRequest,
    SequentialOutput, SequentialState, SequentialUpdate,
};
use crate::sequential_covariance::{
    sequential_replay_config_digest, sequential_replay_kernel_digest,
};
use crate::spatial_reference_covariance_output::{
    correction_order_digest, unwrap_branch_digest, BurstOutputMapping, CapturedReplayTile,
    FixedL2WorkflowInputs, ProductionCovarianceReplayContext, ProductionCovarianceState,
    NO_BURST_OWNER,
};
use crate::tiling::{plan_tiles, TilePlan};
use crate::unwrap_backend::{
    unwrap_phase_correlated_network, CorrelatedNetworkUnwrap, InterpolationPlan,
    NativeUnwrapBackend, SnaphuBackend, TophuBackend, UnwrapBackend, WhirlwindBackend,
};
use dolphin_corrections::LosGeometry;

/// Sentinel-1 C-band radar wavelength (m); used to express velocity in mm/yr
/// when the config carries no explicit `input_options.wavelength`.
const SENTINEL1_WAVELENGTH_M: f64 = 0.055_465_76;
const MIN_SEAM_SUPPORT: usize = 4;
const MIN_SEAM_COHERENCE: f64 = 0.5;
const MASK_PREFLIGHT_STRIPE_ROWS: usize = 1_024;
const COVARIANCE_BRANCH_TOLERANCE: f64 = 1e-10;

/// Typed failure from multi-burst phase-offset reconciliation.
#[derive(Debug, thiserror::Error)]
pub enum StitchError {
    /// A burst overlap exists geometrically but does not contain enough stable,
    /// coherent, finite samples to estimate a phase offset for one acquisition.
    #[error("burst {burst_index} acquisition {acquisition_index} has only {support} stable overlap samples; at least {required} are required")]
    InsufficientOffsetSupport {
        /// Zero-based burst index in stitch order.
        burst_index: usize,
        /// Zero-based acquisition index.
        acquisition_index: usize,
        /// Valid overlap sample count.
        support: usize,
        /// Required sample count.
        required: usize,
    },
}

/// Typed failure from a single burst's phase-linking stage. Distinguishing
/// [`Self::GloballyAllNonfinite`] by type (rather than string-matching the
/// error) lets the burst-group dispatch loop drop just that burst instead of
/// failing the whole run (issue #245 / eo#833), while any other phase-linking
/// failure still hard-fails as before.
#[derive(Debug, thiserror::Error)]
pub enum PhaseLinkError {
    /// Every tile saw these acquisition ordinals non-finite everywhere in the
    /// burst; dolphinRust #8/D1 refuses to fabricate a result for them.
    #[error("burst has globally all-nonfinite acquisition ordinals {ordinals:?}")]
    GloballyAllNonfinite {
        /// Zero-based acquisition ordinals with no finite sample anywhere.
        ordinals: Vec<usize>,
    },
}

/// Typed failure when the inputs leave nothing to process (issue #294).
#[derive(Debug, thiserror::Error)]
pub enum CoverageError {
    /// `cslc_file_list` was not empty, but every burst was excluded before
    /// stitching, so the run has no phase-linked burst to continue from.
    #[error("every burst excluded: {}", summarize_exclusions(.excluded, *.files))]
    EveryBurstExcluded {
        /// The exclusion record of each burst, in planner order.
        excluded: Vec<ExcludedBurstProvenance>,
        /// Input files across the excluded bursts.
        files: usize,
    },
}

/// `globally_all_nonfinite (2 bursts: A, B)`, one clause per reason, plus the
/// input file count.
fn summarize_exclusions(excluded: &[ExcludedBurstProvenance], files: usize) -> String {
    let mut by_reason: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for burst in excluded {
        by_reason
            .entry(burst.reason.as_str())
            .or_default()
            .push(burst.burst_id.as_str());
    }
    let clauses: Vec<String> = by_reason
        .iter()
        .map(|(reason, ids)| format!("{reason} ({} burst(s): {})", ids.len(), ids.join(", ")))
        .collect();
    format!("{}; {files} input file(s)", clauses.join("; "))
}

/// Point estimator used for the emitted linear velocity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VelocityEstimator {
    /// Finite post-gauge dates, ordinary least squares.
    LinearPostGaugeUnitPrecision,
    /// Finite post-gauge dates with configured seasonal/step terms, ordinary
    /// least squares.
    TimeFunctionPostGaugeUnitPrecision,
}

impl VelocityEstimator {
    pub(crate) const fn metadata_value(self) -> &'static str {
        match self {
            Self::LinearPostGaugeUnitPrecision => "linear_post_gauge_unit_precision",
            Self::TimeFunctionPostGaugeUnitPrecision => "time_function_post_gauge_unit_precision",
        }
    }
}

/// Publication eligibility and executed closure QC, not scientific qualification.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PublicationQuality {
    /// Whether the published series carries a final spatial reference.
    pub spatial_reference: SpatialReferenceStatus,
    /// disabled, unavailable_no_triangles, or evaluated.
    pub closure_qc_status: &'static str,
    /// Analysed pixels the closure QC left unjudged because a loop through them
    /// fell in a component triple below `MIN_ROOT_PIXELS`; `None` unless it ran.
    pub closure_unjudged_small_triple_pixels: Option<usize>,
    /// Component triples, over every loop, too small to contribute a root;
    /// `None` unless the closure QC ran.
    pub closure_small_root_triples: Option<usize>,
    /// Analysed pixels the integer-cycle correction repaired before the
    /// closure QC; `None` unless the correction ran.
    pub closure_corrected_pixels: Option<usize>,
    /// Analysed pixels with a whole-cycle loop misclosure the correction left
    /// alone because it was ambiguous, non-integer or inconsistent; `None`
    /// unless the correction ran.
    pub closure_uncorrected_pixels: Option<usize>,
    /// Pixels corrected in each interferogram, indexed like
    /// `interferogram_pairs`; `None` unless the correction ran.
    pub closure_corrected_per_band: Option<Vec<usize>>,
    /// Published pixels carrying at least one detected whole-cycle step
    /// against their neighbours (E4); the per-pixel counts are
    /// [`DisplacementOutput::cycle_step_flag`].
    pub cycle_step_flagged_pixels: usize,
}

/// The final spatial reference of a published product.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SpatialReferenceStatus {
    /// The series and velocity are relative to `reference_point`.
    Selected,
    /// No displacement-valid pixel survived the publication masks, so nothing
    /// could serve as the datum: the product is published entirely as nodata,
    /// with the reason, rather than failing the run.
    Unavailable {
        /// What emptied the eligible set, with the counts behind it.
        reason: String,
    },
}

/// Displacement pipeline outputs (in-memory mirror of the written rasters).
pub struct DisplacementOutput {
    /// Actual publication mask and QC evidence.
    pub publication_quality: PublicationQuality,
    /// Per-date cumulative displacement, `(n_dates-1, rows, cols)`, referenced
    /// to acquisition 0. Units are meters when `input_options.wavelength` is set,
    /// otherwise radians of wrapped LOS phase.
    pub displacement: Array3<f64>,
    /// Linear velocity per pixel in raster units/year (m/yr with wavelength,
    /// else rad/yr), `(rows, cols)`.
    pub velocity: Array2<f64>,
    /// Exact point-estimator identity for [`Self::velocity`] and
    /// [`Self::velocity_mm_yr`].
    pub velocity_estimator: VelocityEstimator,
    /// Linear LOS ground velocity per pixel in **mm/yr**. GroundPulse may retain
    /// this as local motion evidence, but it is not asset response or asset risk.
    /// Derived from the LOS phase rate via `-λ/4π`, using the config wavelength
    /// or the Sentinel-1 default, `(rows, cols)`.
    pub velocity_mm_yr: Array2<f64>,
    /// Independent-residual conditional linear-rate standard error in the same
    /// units/year as `velocity`. This is not total or field-calibrated uncertainty.
    pub velocity_sigma: Option<Array2<f64>>,
    /// Residual DEM error per pixel in **metres** (Fattahi & Amelung 2013),
    /// fitted jointly with the velocity, relative to the reference point's own
    /// height error, like the displacement it is fitted from. Positive is a
    /// scatterer above the DEM. `Some` only when
    /// `timeseries_options.estimate_dem_error` is set, `(rows, cols)`.
    pub dem_error_m: Option<Array2<f64>>,
    /// Independent-residual conditional one-sigma standard error of
    /// [`Self::dem_error_m`] in **metres**, from the same design matrix and
    /// residuals as [`Self::velocity_sigma`] and under the same gate. `Some`
    /// only when `timeseries_options.estimate_dem_error` and
    /// `write_velocity_uncertainty` are both set; `NaN` wherever
    /// [`Self::velocity_sigma`]'s fit sigma is, including the reference point.
    pub dem_error_sigma_m: Option<Array2<f64>>,
    /// Per-pixel temporal-fit support and non-inferential correlation diagnostics.
    pub velocity_diagnostics: Option<VelocityTemporalDiagnostics>,
    /// L2 network-parameter covariance diagonal under an independent-IFG error
    /// assumption, in the same units squared as `displacement`. Interferograms
    /// sharing acquisitions are correlated, so this is not a calibrated posterior
    /// or independent empirical uncertainty.
    pub displacement_variance: Option<Array3<f64>>,
    /// SBAS network-inversion misclosure RMS (residual of `A*phi = dphi` in the
    /// same units as `displacement`) — how well the interferogram network
    /// closed. `Some` only for `write_posterior_uncertainty` L2 runs. Distinct
    /// from `timeseries_residual_rms` (issue #40): a network can close perfectly
    /// while displacement still fits the temporal model badly, and vice versa.
    pub network_misclosure_rms: Option<Array2<f64>>,
    /// Temporal motion-model fit residual RMS in the same units as
    /// `displacement`: the per-pixel scatter of displacement around the fitted
    /// rate (+ seasonal/step terms, when configured). `None` only on the
    /// unweighted-linear fast path (no `use_coherence_weights` /
    /// `write_velocity_uncertainty` / time-function model configured).
    pub timeseries_residual_rms: Option<Array2<f64>>,
    /// Interferogram date-index pairs corresponding to unwrap output bands.
    pub interferogram_pairs: Vec<(usize, usize)>,
    /// Per-interferogram connected-component labels.
    pub unwrap_connected_components: Array3<u32>,
    /// Bounded runs only: joint unwrap component per target pixel (0 = none).
    /// Pixels share a component when they carry the same nonzero label in every
    /// interferogram, so their relative displacement has no 2π ambiguity; the
    /// offset between components is arbitrary. Written as `unwrap_component.tif`.
    pub unwrap_component: Option<Array2<u32>>,
    /// Temporal coherence per pixel in `[0, 1]`, stitched across ministacks by
    /// NaN-aware mean (dolphin's `temporal_coherence_average` = `numpy.nanmean`);
    /// a phase-quality mask, `(rows, cols)`.
    pub temporal_coherence: Array2<f64>,
    /// Mean coherence-matrix magnitude across real acquisitions, distinct from
    /// estimator-fit temporal coherence. `None` unless `calc_average_coh` is on.
    pub phase_linking_coherence: Option<Array2<f64>>,
    /// Spatial neighbour-phase agreement per pixel (Wang et al. 2022 eq. 5),
    /// `(rows, cols)`. A distinct QA signal from the temporal/coherence layers:
    /// it falls at phase discontinuities and on isolated scatterers. `Some` only
    /// when `phase_linking.write_phase_similarity` is set.
    pub phase_similarity: Option<Array2<f64>>,
    /// Pixels with complete temporal input support after burst mosaicking and trim.
    pub validity_mask: Array2<bool>,
    /// Number of dates at which the pixel's step differed from its connected
    /// component's neighbourhood by a whole number of cycles, `(rows, cols)`;
    /// `0` where none was detected or the pixel is unpublished. Detected on the
    /// raw inverted series and never corrected: a mask or annotation input for
    /// the host, written as `cycle_step_flag.tif`.
    pub cycle_step_flag: Array2<u32>,
    /// Per-ministack marginal CRLB phase-estimate σ (radians), stitched as
    /// `(n_dates, rows, cols)`. Band 0 is a structural gauge zero and later
    /// ministacks use changing compressed references; cross-date covariance is
    /// not propagated. This is a quality diagnostic, not global per-date or
    /// predictive uncertainty. `None` when `phase_linking.write_crlb` is off.
    pub crlb_sigma: Option<Array3<f64>>,
    /// Per-triplet nearest-neighbour closure phase (radians), band-major; the
    /// non-closure diagnostic. `None` unless `phase_linking.write_closure_phase`
    /// is on (dolphin defaults it off).
    pub closure_phase: Option<Array3<f64>>,
    /// Acquisition dates as decimal days from acquisition 0, length `n_dates`.
    pub acquisition_days: Vec<f64>,
    /// Input files `input_options.screen_incoherent_acquisitions` dropped before
    /// phase linking, in input order. Every per-date array above covers only the
    /// remaining acquisitions. Empty when the screen is off or dropped nothing.
    pub screened_acquisitions: Vec<PathBuf>,
    /// EPSG code of the output grid (`None` if neither the CSLC metadata nor the
    /// config supplied one).
    pub epsg: Option<u32>,
    /// GDAL affine geotransform `[origin_x, dx, 0, origin_y, 0, dy]` shared by all
    /// output rasters (read from the CSLC grid, else an identity placeholder).
    pub geotransform: [f64; 6],
    /// Spatial reference pixel `(row, col)` the series is referenced to: the
    /// configured `timeseries_options.reference_point`, else the auto-selected
    /// center-of-mass point, or `None` if no coherent pixel was found.
    pub reference_point: Option<(usize, usize)>,
    /// Per-date ionospheric phase advance (meters toward sensor), `(n_dates, rows, cols)`, that was
    /// subtracted from the series. `None` unless `correction_options.ionosphere_files`
    /// were supplied. The dominant L-band atmospheric term (`1/f²`-scaled).
    pub ionosphere_delay: Option<Array3<f64>>,
    /// Per-date displacement (meters, same axis, grid, mask and spatial reference as
    /// `displacement`) before any `correction_options` term was subtracted.
    /// `None` when no correction is configured, in which case `displacement` is
    /// already uncorrected. Validation evidence for comparing like with like
    /// against uncorrected references (e.g. OPERA DISP-S1 `/displacement`).
    pub uncorrected_displacement: Option<Array3<f64>>,
    /// Per-date negative tropospheric path excess (meters toward sensor), `(n_dates, rows, cols)`, that was
    /// subtracted from the series relative to acquisition 0. `None` unless timed
    /// or per-date tropospheric inputs were supplied.
    pub troposphere_delay: Option<Array3<f64>>,
    /// Per-date solid-earth-tide ENU·LOS displacement (meters toward sensor),
    /// `(n_dates, rows, cols)`, subtracted relative to acquisition 0. `None` unless
    /// `correction_options.solid_earth_tide` was set. Not a propagation delay —
    /// real lunisolar ground motion projected toward the sensor.
    pub solid_earth_tide_delay: Option<Array3<f64>>,
    /// Per-pixel LOS unit-vector geometry (east/north/up) on the output grid. `None`
    /// unless `correction_options.geometry_files` (CSLC-S1-STATIC) were supplied. The
    /// front door for the GPS ground-truth harness's ENU→LOS projection.
    pub los_geometry: Option<LosGeometry>,
    /// Geometry provenance for asc/desc decomposition gating (dolphinRust #1 /
    /// eo #120), mirrored on disk as `geometry_provenance.json`. Always present;
    /// unsourceable fields are explicitly absent inside it, never defaulted.
    pub geometry_provenance: GeometryProvenance,
}

/// Temporal-fit evidence emitted with [`DisplacementOutput::velocity_sigma`].
/// Correlation-derived fields are diagnostics only and never rescale the standard error.
#[derive(Debug, PartialEq)]
pub struct VelocityTemporalDiagnostics {
    /// Number of finite post-gauge dates used by the fit.
    pub valid_date_count: Array2<u32>,
    /// Rank of the temporal design: intercept, rate, and any configured
    /// seasonal/step columns.
    pub regression_rank: Array2<u32>,
    /// Residual degrees of freedom, `valid_date_count - regression_rank`.
    pub regression_dof: Array2<u32>,
    /// Availability and interpretation of the conditional standard error.
    pub uncertainty_status: Array2<VelocityUncertaintyStatus>,
    /// Raw lag-one correlation of standardized residuals.
    pub lag1_rho: Array2<f64>,
    /// Number of adjacent residual pairs used for `lag1_rho`.
    pub correlation_pair_count: Array2<u32>,
    /// Cadence classification gating lag-one diagnostics.
    pub cadence_status: Array2<VelocityCadenceStatus>,
    /// Whether the lag-one diagnostics passed their support gates.
    pub correlation_available: Array2<bool>,
    /// Diagnostic-only no-deflation factor; it does not rescale `velocity_sigma`.
    pub diagnostic_inflation_factor: Array2<f64>,
    /// Diagnostic-only effective sample size clamped to `[1, valid_date_count]`.
    pub diagnostic_effective_sample_size: Array2<f64>,
}

/// Current and high-water resident memory from Linux procfs, in KiB. Zeros mean
/// the platform does not expose procfs; diagnostics remain portable and safe.
fn memory_kib() -> (u64, u64) {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .map_or((0, 0), |status| parse_memory_kib(&status))
}

fn parse_memory_kib(status: &str) -> (u64, u64) {
    let value = |key: &str| {
        status.lines().find_map(|line| {
            line.strip_prefix(key)?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
    };
    (value("VmRSS:").unwrap_or(0), value("VmHWM:").unwrap_or(0))
}

/// Run `f`, emitting start/completion wall-clock and RSS breadcrumbs under
/// `stage` at INFO so native termination can be assigned to a stage.
fn timed<T>(stage: &str, f: impl FnOnce() -> T) -> T {
    let (rss_kib, peak_rss_kib) = memory_kib();
    tracing::info!(stage, event = "start", rss_kib, peak_rss_kib, "stage start");
    let t0 = Instant::now();
    let out = f();
    let (rss_kib, peak_rss_kib) = memory_kib();
    tracing::info!(
        stage,
        event = "complete",
        elapsed_s = t0.elapsed().as_secs_f64(),
        rss_kib,
        peak_rss_kib,
        "stage complete"
    );
    out
}

/// Run the displacement workflow from a parsed config.
///
/// # Errors
/// Returns `Err` on I/O, phase-linking, unwrapping, date-parsing, or config problems.
pub fn run_displacement(cfg: &DisplacementWorkflow) -> Result<DisplacementOutput> {
    run_displacement_with_output_policy(cfg, DisplacementOutputPolicy::Full)
}

/// Under `input_type: l1_cslc` (the default), refuse any OPERA product in
/// the stack, and under `l1_nisar` any JPL NISAR product: production input
/// is built from raw Sentinel-1 bursts or NISAR RSLC.
fn require_raw_inputs(cfg: &DisplacementWorkflow) -> Result<()> {
    let check = match cfg.input_options.input_type {
        InputType::L1Cslc => dolphin_io::require_not_opera,
        InputType::L1Nisar => dolphin_io::require_raw_nisar,
        InputType::OperaCslc | InputType::NisarGslc => return Ok(()),
    };
    for path in &cfg.cslc_file_list {
        check(path)?;
    }
    Ok(())
}

/// A NISAR run's wavelength is the product's: `c / centerFrequency` of the
/// `input_options.subdataset` band, which must be the same in every acquisition. A
/// configured `input_options.wavelength` that differs from it is refused rather than
/// silently mis-scaling every rate. Other inputs are returned unchanged.
///
/// # Errors
/// Unreadable band metadata, acquisitions on different carriers, or a configured
/// wavelength that is not the product's.
fn with_product_wavelength(
    cfg: &DisplacementWorkflow,
) -> Result<std::borrow::Cow<'_, DisplacementWorkflow>> {
    let subdataset = match (
        cfg.input_options.input_type.is_nisar(),
        cfg.input_options.subdataset.as_deref(),
    ) {
        (true, Some(subdataset)) => subdataset,
        _ => return Ok(std::borrow::Cow::Borrowed(cfg)),
    };
    let mut frequency = None;
    for path in &cfg.cslc_file_list {
        let hz = dolphin_io::nisar::read_nisar_band_metadata(path, subdataset)
            .with_context(|| format!("reading {subdataset} centerFrequency of {}", path.display()))?
            .center_frequency_hz;
        anyhow::ensure!(
            frequency.is_none_or(|first| first == hz),
            "{} is on a {hz} Hz carrier, the stack's first acquisition on {} Hz",
            path.display(),
            frequency.unwrap_or_default()
        );
        frequency = Some(hz);
    }
    let Some(hz) = frequency else {
        return Ok(std::borrow::Cow::Borrowed(cfg));
    };
    let product = dolphin_corrections::ionosphere::SPEED_OF_LIGHT / hz;
    if let Some(configured) = cfg.input_options.wavelength {
        anyhow::ensure!(
            ((configured - product) / product).abs() < 1e-6,
            "input_options.wavelength {configured} m is not the product's {subdataset} \
             carrier c/{hz} Hz = {product} m"
        );
    }
    let mut resolved = cfg.clone();
    resolved.input_options.wavelength = Some(product);
    Ok(std::borrow::Cow::Owned(resolved))
}

/// Runtime-only serialization policy for a displacement run.
///
/// This is deliberately separate from scientific configuration: it changes only
/// which already-computed arrays are serialized into the work directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplacementOutputPolicy {
    /// Emit every compatibility, diagnostic, correction, and provenance file.
    Full,
    /// Emit only the phase-linking-coherence raster consumed by GroundPulse.
    GroundPulse,
}

/// Run the displacement workflow with an explicit runtime-only serialization policy.
///
/// # Errors
/// Returns `Err` on I/O, phase-linking, unwrapping, date-parsing, or config problems.
pub fn run_displacement_with_output_policy(
    cfg: &DisplacementWorkflow,
    output_policy: DisplacementOutputPolicy,
) -> Result<DisplacementOutput> {
    let cfg = &with_product_wavelength(cfg)?;
    validate_config(cfg)?;
    anyhow::ensure!(
        !cfg.phase_linking.write_covariance_operator
            || output_policy == DisplacementOutputPolicy::Full,
        "phase_linking.write_covariance_operator is unavailable under the GroundPulse output policy"
    );
    require_raw_inputs(cfg)?;
    validate_common_burst_dates(cfg, &workflow_groups(cfg)?)?;
    let inputs = timed("acquisition_screening", || screen_inputs(cfg))?;
    let mut output = run_screened_displacement(&inputs.config, output_policy)?;
    output.screened_acquisitions = inputs.screened;
    Ok(output)
}

/// [`run_displacement_with_output_policy`] on the acquisitions the screen kept.
fn run_screened_displacement(
    cfg: &DisplacementWorkflow,
    output_policy: DisplacementOutputPolicy,
) -> Result<DisplacementOutput> {
    validate_config(cfg)?;
    require_raw_inputs(cfg)?;
    let groups = workflow_groups(cfg)?;
    validate_common_burst_dates(cfg, &groups)?;
    let masks = resolve_layover_shadow_masks(
        cfg.input_options.input_type,
        &groups,
        &cfg.layover_shadow_mask_files,
    )?;
    let layouts = source_layouts(cfg, &groups)?;
    let acquisitions = groups.values().map(Vec::len).max().unwrap_or(0);
    let crop = plan_bounds(cfg, &layouts, acquisitions)?;
    let prepared_masks = preflight_included_burst_masks(cfg, &groups, &masks, crop.as_ref())?;
    let mut covariance = match cfg.phase_linking.write_covariance_operator {
        true => Some(CovarianceCaptureArtifact::create(
            cfg,
            &groups,
            crop.as_ref(),
        )?),
        false => None,
    };
    // One compute engine for the whole run: it acquires a single GPU context (if
    // selected and available) and is reused across every burst + ministack.
    let engine = ComputeEngine::new(configured_compute_backend(cfg));
    let (bursts, excluded_bursts) = timed("phase_linking", || -> Result<_> {
        let mut bursts = Vec::with_capacity(groups.len());
        let mut excluded_bursts = Vec::new();
        for (index, (id, idxs)) in groups.iter().enumerate() {
            let Some(window) = crop
                .as_ref()
                .map_or(Some(None), |plan| plan.windows[index].map(Some))
            else {
                continue;
            };
            let result = link_one_burst(
                cfg,
                idxs,
                id,
                index,
                &engine,
                window,
                prepared_masks[id].as_ref(),
                covariance.as_mut(),
            );
            match classify_burst_outcome(result, id, index)? {
                Ok(link) => bursts.push(link),
                Err(excluded) => excluded_bursts.push(excluded),
            }
        }
        Ok((bursts, excluded_bursts))
    })?;
    let covariance_replay = covariance
        .map(|covariance| covariance.finish(prepared_masks))
        .transpose()?;
    let output = finish_displacement(
        cfg,
        bursts,
        &excluded_bursts,
        crop.as_ref(),
        output_policy,
        covariance_replay,
    )?;
    if cfg.polarimetry.write_scattering_products {
        timed("scattering_products", || {
            crate::scattering::write_scattering_products(
                cfg,
                crate::scattering::OutputGrid {
                    epsg: output.epsg,
                    geotransform: output.geotransform,
                    shape: output.temporal_coherence.dim(),
                },
                output.los_geometry.as_ref(),
            )
        })?;
    }
    Ok(output)
}

/// Classifies one burst's `link_one_burst` outcome for the dispatch loop: a
/// usable [`BurstLink`], or — when the only failure is
/// [`PhaseLinkError::GloballyAllNonfinite`] (every acquisition non-finite
/// everywhere in the burst, e.g. a burst that only grazes the AOI) — an
/// excluded-burst provenance record, with a warning identifying the burst.
/// Any other error still aborts the run.
fn classify_burst_outcome(
    result: Result<BurstLink>,
    burst_id: &str,
    burst_index: usize,
) -> Result<std::result::Result<BurstLink, ExcludedBurstProvenance>> {
    let error = match result {
        Ok(link) => return Ok(Ok(link)),
        Err(error) => error,
    };
    let Some(PhaseLinkError::GloballyAllNonfinite { ordinals }) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<PhaseLinkError>())
    else {
        return Err(error);
    };
    tracing::warn!(
        burst_id,
        burst_index,
        acquisition_ordinals = ?ordinals,
        "dropping burst from this run: every acquisition is non-finite everywhere \
         in the burst (issue #245 / eo#833)"
    );
    Ok(Err(ExcludedBurstProvenance {
        burst_index,
        burst_id: burst_id.to_owned(),
        reason: "globally_all_nonfinite".to_owned(),
    }))
}

/// The first linked burst's dates. With no linked burst, a run whose bursts
/// were all excluded fails with [`CoverageError::EveryBurstExcluded`]; only a
/// truly empty input list reports `cslc_file_list is empty`.
fn first_burst_days(
    bursts: &[BurstLink],
    excluded_bursts: &[ExcludedBurstProvenance],
    groups: &BTreeMap<String, Vec<usize>>,
) -> Result<Vec<f64>> {
    if let Some(first) = bursts.first() {
        return Ok(first.days.clone());
    }
    anyhow::ensure!(!excluded_bursts.is_empty(), "cslc_file_list is empty");
    let files = excluded_bursts
        .iter()
        .filter_map(|burst| groups.get(&burst.burst_id))
        .map(Vec::len)
        .sum();
    Err(CoverageError::EveryBurstExcluded {
        excluded: excluded_bursts.to_vec(),
        files,
    }
    .into())
}

/// Shared downstream tail: stitch bursts → ifg network → SNAPHU unwrap → SBAS
/// inversion → atmospheric corrections → reference → velocity → write COGs.
/// Identical for a full run and an incremental update — both feed it the same
/// per-burst phase-linking products, so both produce the same output.
#[allow(clippy::too_many_lines)]
fn finish_displacement(
    cfg: &DisplacementWorkflow,
    bursts: Vec<BurstLink>,
    excluded_bursts: &[ExcludedBurstProvenance],
    crop: Option<&BoundedPlan>,
    output_policy: DisplacementOutputPolicy,
    covariance_replay: Option<ProductionCovarianceReplayContext>,
) -> Result<DisplacementOutput> {
    let groups = workflow_groups(cfg)?;
    let days = first_burst_days(&bursts, excluded_bursts, &groups)?;
    if output_policy == DisplacementOutputPolicy::Full {
        write_burst_ps_products(cfg, &groups, &bursts)?;
    }
    let stitched = timed("stitch", || {
        stitch_bursts(
            bursts,
            cfg.phase_linking.write_covariance_operator,
            cfg.correction_options.is_enabled() && groups.len() > 1,
        )
    })?;
    let mut validity_mask = stitched.validity_mask;
    let burst_coverage = stitched.coverage;
    let mut pl = stitched.pl;
    for ((row, col), valid) in validity_mask.indexed_iter_mut() {
        *valid &= pl
            .slice(s![.., row, col])
            .iter()
            .all(|z| z.is_finite() && z.norm_sqr() > 0.0);
    }
    if cfg.phase_linking.correct_phase_bias {
        apply_phase_bias(&mut pl, stitched.closure_phase.as_ref())?;
    }
    // Spatial neighbour-phase agreement, computed on the stitched linked phase
    // (single-reference ifgs) the way dolphin runs `create_similarities` on its
    // stitched rasters, not per-burst.
    // Pre-unwrap interpolation reads the same layer, as dolphin's workflow passes
    // its stitched similarity raster to the unwrap stage.
    let needs_similarity =
        cfg.phase_linking.write_phase_similarity || interpolation_uses_similarity(cfg);
    let phase_similarity = needs_similarity.then(|| {
        timed("phase_similarity", || {
            dolphin_phaselink::estimate_phase_similarity(
                pl.view(),
                cfg.phase_linking.phase_similarity_search_radius,
                dolphin_phaselink::PhaseSimilaritySummary::Median,
                Some(validity_mask.view()),
            )
        })
    });
    let temporal_coherence = stitched.temp_coh;
    let epsg = (stitched.geo.epsg != 0).then_some(stitched.geo.epsg);
    let geotransform = stitched.geo.geotransform;
    anyhow::ensure!(
        days.len() == pl.dim().0,
        "parsed {} dates but phase-linking produced {} acquisitions",
        days.len(),
        pl.dim().0
    );
    // Cheap precondition, checked before the expensive stages: LOS geometry is
    // otherwise resolved during corrections, which runs after unwrapping and
    // inversion, so an uncovered frame surfaced ~90 minutes into a real 52-date
    // run having already paid for all of it.
    timed("geometry_precheck", || {
        crate::corrections::verify_geometry_coverage(
            &cfg.correction_options,
            epsg.unwrap_or(0),
            geotransform,
            temporal_coherence.dim(),
            Some(validity_mask.view()),
        )
    })?;
    let pairs = timed("network", || network(cfg, &days));
    anyhow::ensure!(!pairs.is_empty(), "interferogram_network produced no pairs");
    ensure_connected_network(&pairs, &days)?;
    if cfg.timeseries_options.correct_unwrap_loop_errors {
        check_correction_network(&pairs)?;
    }
    let configured_reference = checked_configured_analysis_reference(
        cfg.timeseries_options.reference_point,
        crop,
        temporal_coherence.view(),
        validity_mask.view(),
    )?;

    let CorrelatedNetworkUnwrap {
        output: unwrap,
        interpolated_count: unwrap_interpolated_count,
    } = timed("unwrap", || {
        unwrap_network(
            cfg,
            pl.view(),
            &pairs,
            validity_mask.view(),
            phase_similarity.as_ref().map(Array2::view),
            geotransform,
            epsg,
        )
    })?;
    let (mut inversion, loop_closure, inversion_reference) = solve_time_series(
        cfg,
        unwrap.unwrapped,
        unwrap.connected_components.view(),
        &pairs,
        stitched.crlb_sigma.as_ref(),
        cfg.phase_linking.write_covariance_operator,
        |unwrapped| {
            final_spatial_reference(
                cfg,
                configured_reference,
                temporal_coherence.view(),
                validity_mask.view(),
                unwrapped,
                unwrap.connected_components.view(),
            )
        },
    )?;
    // Per-date step diagnostics belong here, on the raw inverted series: the
    // corrections would smear an integer step and the spatial reference would
    // add one pixel's own step to every other pixel's.
    let phase_steps = timed("phase_steps", || {
        phase_step_diagnostics(
            cfg,
            inversion.displacement.view(),
            unwrap.connected_components.view(),
            &pairs,
        )
    })?;
    // Atmospheric corrections subtract per-date delay from the inverted series
    // before the final spatial reference and velocity. Reference selection runs
    // on the corrected series so it cannot choose a high-coherence pixel whose
    // displacement became non-finite.
    let date_files = first_burst_files(cfg, &groups);
    let (corrections, analysis_reference, uncorrected_rad) = timed("corrections", || {
        correct_then_reference(
            &mut inversion.displacement,
            corrections_change_series(&cfg.correction_options),
            |displacement| {
                correct_and_reference(
                    cfg,
                    displacement,
                    &date_files,
                    &pairs,
                    GeoInfo {
                        epsg: epsg.unwrap_or(0),
                        geotransform,
                    },
                    None,
                    stitched.ownership.as_ref().map(|owners| owners.view()),
                    validity_mask.view(),
                    Some((&days, temporal_coherence.view())),
                )
            },
            |displacement| {
                // The series is already relative to the inversion's reference;
                // keep that pixel while the corrected series is valid there.
                if let Some(selected) = inversion_reference.filter(|(point, _)| {
                    reference_pixel_is_valid(validity_mask.view(), displacement, *point)
                }) {
                    return Ok(Some(selected));
                }
                final_spatial_reference(
                    cfg,
                    configured_reference,
                    temporal_coherence.view(),
                    validity_mask.view(),
                    displacement,
                    unwrap.connected_components.view(),
                )
            },
        )
    })?;
    let analysis_reference_point = analysis_reference.map(|(point, _)| point);
    let production_covariance = if cfg.phase_linking.write_covariance_operator {
        let backend_config = serde_json::to_vec(&cfg.unwrap_options)
            .context("serializing production unwrap configuration")?;
        Some(ProductionCovarianceState {
            replay_context: covariance_replay,
            fixed_l2_inputs: inversion.fixed_l2_inputs.take(),
            ownership: stitched
                .ownership
                .context("covariance output requires retained burst ownership")?,
            seam_rotations: stitched
                .seam_rotations
                .context("covariance output requires retained seam rotations")?,
            source_burst_ids: groups.keys().cloned().collect(),
            burst_output_mappings: stitched
                .burst_output_mappings
                .context("covariance output requires burst coordinate mappings")?,
            analysis_origin: (0, 0),
            correction_order_digest: correction_order_digest(
                &cfg.correction_options,
                cfg.input_options.wavelength,
                &corrections,
            )?,
            unwrap_branch_digest: unwrap_branch_digest(
                cfg.unwrap_options.unwrap_method,
                &backend_config,
                &pairs,
                validity_mask.view(),
                unwrap.connected_components.view(),
                cfg.timeseries_options.mask_unwrap_loop_errors,
                cfg.timeseries_options.correct_unwrap_loop_errors,
            ),
        })
    } else {
        None
    };
    let (velocity_model, fit) = frame_velocity(
        cfg,
        inversion.displacement.view(),
        &days,
        analysis_reference_point,
        validity_mask.view(),
        &date_files,
    )?;
    let spatial = SpatialProducts {
        disp_rad: inversion.displacement,
        disp_rad_uncorrected: uncorrected_rad,
        vel_rad: fit.velocity,
        velocity_estimator: fit.estimator,
        velocity_model,
        velocity_terms: fit.terms,
        loop_closure,
        junctions: phase_steps.junctions,
        cycle_steps: phase_steps.cycle_steps,
        temporal_coherence,
        validity_mask,
        burst_coverage,
        phase_linking_coherence: stitched.phase_linking_coherence,
        phase_similarity: phase_similarity.filter(|_| cfg.phase_linking.write_phase_similarity),
        unwrap_interpolated_count,
        crlb_sigma: stitched.crlb_sigma,
        closure_phase: stitched.closure_phase,
        corrections,
        posterior_variance_rad: inversion.posterior_variance,
        network_misclosure_rad: inversion.network_misclosure_rms,
        timeseries_residual_rad: fit.residual_rms,
        velocity_sigma_rad: fit.sigma,
        velocity_diagnostics: fit.diagnostics,
        interferogram_pairs: pairs,
        unwrap_connected_components: unwrap.connected_components,
        geotransform,
        reference_point: analysis_reference_point,
        reference_selection: analysis_reference.map(|(_, selection)| selection),
        production_covariance,
    };
    emit_displacement(
        cfg,
        days,
        epsg,
        crop,
        spatial,
        output_policy,
        excluded_bursts,
    )
}

/// Write each burst's native-grid PS mask, amplitude dispersion and mean to
/// `ps/<burst_id>/`, with dolphin's nodata values (255, 0, 0).
fn write_burst_ps_products(
    cfg: &DisplacementWorkflow,
    groups: &BTreeMap<String, Vec<usize>>,
    bursts: &[BurstLink],
) -> Result<()> {
    let strides = cfg.output_options.strides;
    for burst in bursts {
        let Some(ps) = burst.ps.as_ref() else {
            continue;
        };
        let id = groups
            .keys()
            .nth(burst.coverage.burst_index)
            .context("PS burst ordinal outside the burst groups")?;
        let dir = cfg.work_directory.join("ps").join(id);
        std::fs::create_dir_all(&dir)?;
        let geo = burst.geo.geo;
        let mut gt = geo.geotransform;
        gt[1] /= strides.x as f64;
        gt[5] /= strides.y as f64;
        let epsg = Some(geo.epsg);
        write_raster(
            &dir.join("ps_pixels.tif"),
            ps.ps.view(),
            gt,
            epsg,
            Some(255.0),
        )?;
        write_raster(
            &dir.join("amp_dispersion.tif"),
            ps.amp_dispersion.view(),
            gt,
            epsg,
            Some(0.0),
        )?;
        write_raster(
            &dir.join("amp_mean.tif"),
            ps.amp_mean.view(),
            gt,
            epsg,
            Some(0.0),
        )?;
    }
    Ok(())
}

/// The configured reference, checked against the corrected series, else the
/// best displacement-valid pixel meeting the coherence threshold. Velocity
/// uncertainty needs that datum, so its absence fails the run — unless no
/// displacement-valid pixel is left at all (the loop-closure gate can mask a
/// whole frame), in which case there is nothing to reference and the product
/// goes on to publish as unavailable rather than die.
fn final_spatial_reference(
    cfg: &DisplacementWorkflow,
    configured_reference: Option<(usize, usize)>,
    temporal_coherence: ArrayView2<f64>,
    validity_mask: ArrayView2<bool>,
    displacement: ArrayView3<f64>,
    connected_components: ArrayView3<u32>,
) -> Result<Option<SelectedReference>> {
    if let Some(point) = configured_reference {
        anyhow::ensure!(
            reference_pixel_is_valid(validity_mask, displacement, point),
            "timeseries_options.reference_point has non-finite corrected displacement"
        );
        return Ok(Some((point, ReferenceSelection::CONFIGURED)));
    }
    let selected = select_valid_reference_point(
        &cfg.timeseries_options,
        EdgeHalo::of(cfg, (0, 0), temporal_coherence.dim()),
        temporal_coherence,
        validity_mask,
        displacement,
        connected_components,
    );
    if selected.is_none() && cfg.timeseries_options.write_velocity_uncertainty {
        let referenceable = referenceable_pixel_count(Some(validity_mask), displacement);
        anyhow::ensure!(
            referenceable == 0,
            "velocity uncertainty requires a displacement-valid final spatial reference meeting \
             the coherence threshold ({referenceable} of {} analysed pixels are \
             displacement-valid; none meets it)",
            validity_mask.len()
        );
        tracing::warn!(
            stage = "reference",
            analysed_pixels = validity_mask.len(),
            "no pixel is valid on every date; the product will publish without a spatial reference"
        );
    }
    Ok(selected)
}

/// Pixels that can carry the spatial reference: inside the validity mask (when
/// one is given) and finite on every date. The reference stage and the
/// velocity fit both decide "nothing to reference, publish as unavailable" on
/// this count reaching zero, so neither can admit a frame the other refuses.
fn referenceable_pixel_count(
    validity_mask: Option<ArrayView2<bool>>,
    displacement: ArrayView3<f64>,
) -> usize {
    let (_, rows, cols) = displacement.dim();
    (0..rows)
        .flat_map(|row| (0..cols).map(move |col| (row, col)))
        .filter(|&point| {
            validity_mask.is_none_or(|mask| mask[point])
                && displacement
                    .axis_iter(Axis(0))
                    .all(|band| band[point].is_finite())
        })
        .count()
}

fn correct_then_reference(
    displacement: &mut Array3<f64>,
    keep_uncorrected: bool,
    correct: impl FnOnce(&mut Array3<f64>) -> Result<CorrectionLayers>,
    select_reference: impl FnOnce(ArrayView3<f64>) -> Result<Option<SelectedReference>>,
) -> Result<(
    CorrectionLayers,
    Option<SelectedReference>,
    Option<Array3<f64>>,
)> {
    let mut uncorrected = keep_uncorrected.then(|| displacement.clone());
    let corrections = correct(displacement)?;
    let reference = select_reference(displacement.view())?;
    if let Some((point, _)) = reference {
        reference_to_point(displacement, point);
        if let Some(series) = uncorrected.as_mut() {
            reference_to_point(series, point);
        }
    }
    Ok((corrections, reference, uncorrected))
}

/// Whether any `correction_options` term changes the series, so an uncorrected copy
/// differs from the published one.
fn corrections_change_series(options: &dolphin_core::config::CorrectionOptions) -> bool {
    options.is_enabled() || options.nonlinear_ramp || options.split_spectrum_ionosphere.is_some()
}

fn reference_pixel_is_valid(
    validity_mask: ArrayView2<bool>,
    displacement: ArrayView3<f64>,
    point: (usize, usize),
) -> bool {
    validity_mask[point]
        && displacement
            .axis_iter(Axis(0))
            .all(|band| band[point].is_finite())
}

/// How the current spatial reference was chosen. Its final coordinates and
/// coherence are filled in at publication, after any bounded trim or
/// publication-mask re-selection has moved it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ReferenceSelection {
    method: &'static str,
    method_version: &'static str,
    fell_back: bool,
    coherence_floor: Option<f64>,
    candidate_pool_pixels: Option<usize>,
    candidate_region_pixels: Option<usize>,
}

/// A reference pixel with the rule that chose it.
type SelectedReference = ((usize, usize), ReferenceSelection);

impl ReferenceSelection {
    const CONFIGURED: Self = Self {
        method: "configured",
        method_version: "configured/1",
        fell_back: false,
        coherence_floor: None,
        candidate_pool_pixels: None,
        candidate_region_pixels: None,
    };
    const DOLPHIN: Self = Self {
        method: "dolphin",
        method_version: "dolphin-v0.42-select-reference-point/1",
        fell_back: false,
        coherence_floor: Some(DOLPHIN_CANDIDATE_THRESHOLD),
        candidate_pool_pixels: None,
        candidate_region_pixels: None,
    };
    const LARGEST_COMPONENT_CENTROID: Self = Self {
        method: "largest_component_centroid",
        method_version: "largest-component-centroid/1",
        fell_back: false,
        coherence_floor: None,
        candidate_pool_pixels: None,
        candidate_region_pixels: None,
    };

    fn provenance(
        self,
        cfg: &DisplacementWorkflow,
        (row, col): (usize, usize),
        temporal_coherence: f64,
    ) -> ReferenceSelectionProvenance {
        let requested_method = match (
            cfg.timeseries_options.reference_point,
            cfg.timeseries_options.reference_selection,
        ) {
            (Some(_), _) => "configured",
            (None, ReferenceSelectionMethod::LargestComponentCentroid) => {
                "largest_component_centroid"
            }
            (None, ReferenceSelectionMethod::CoherentSupport) => "coherent_support",
            (None, ReferenceSelectionMethod::Dolphin) => "dolphin",
        };
        ReferenceSelectionProvenance {
            method: self.method.into(),
            method_version: self.method_version.into(),
            requested_method: requested_method.into(),
            fell_back: self.fell_back,
            row,
            col,
            temporal_coherence,
            coherence_floor: self.coherence_floor,
            candidate_pool_pixels: self.candidate_pool_pixels,
            candidate_region_pixels: self.candidate_region_pixels,
        }
    }
}

/// Output pixels near the processing-grid edge that `coherent_support` may not
/// choose as the reference.
///
/// The grid edge is where the processing window was cut, not where the data end.
/// Within `half_window / stride` output pixels of it the phase-linking window is
/// clamped inward (`window_origin_row` / `window_origin_col` in
/// dolphin-phaselink), so the pixel's coherence describes an off-centre
/// neighbourhood, and the 3x3 support score that ranks candidates runs off the
/// grid. OPERA DISP-S1 chooses its reference so that it is not "an outlier PS
/// pixel at the frame boundary" (ATBD JPL D-108765 Rev A, section 2.13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EdgeHalo {
    rows: usize,
    cols: usize,
    /// Position of the searched grid's (0, 0) in the processing grid.
    origin: (usize, usize),
    /// Processing-grid shape.
    grid: (usize, usize),
}

impl EdgeHalo {
    /// No exclusion.
    #[cfg(test)]
    const NONE: Self = Self {
        rows: 0,
        cols: 0,
        origin: (0, 0),
        grid: (usize::MAX, usize::MAX),
    };

    /// Halo of `cfg`'s phase-linking window on a search grid whose (0, 0) sits at
    /// `origin` of the `grid`-shaped processing grid.
    fn of(cfg: &DisplacementWorkflow, origin: (usize, usize), grid: (usize, usize)) -> Self {
        let half = cfg.phase_linking.half_window;
        let strides = cfg.output_options.strides;
        Self {
            rows: half.y.div_ceil(strides.y.max(1)),
            cols: half.x.div_ceil(strides.x.max(1)),
            origin,
            grid,
        }
    }

    fn excludes(&self, (r, c): (usize, usize)) -> bool {
        let (r, c) = (r + self.origin.0, c + self.origin.1);
        r < self.rows
            || r + self.rows >= self.grid.0
            || c < self.cols
            || c + self.cols >= self.grid.1
    }
}

/// Automatic reference among pixels valid on every date, by the configured
/// rule. `coherent_support` also confines candidates to the largest joint unwrap
/// component, as dolphin 0.42 `select_reference_point` restricts candidates to
/// the largest region of its connected-component intersection; with no labelled
/// pixel it proceeds without that restriction, as dolphin does. An empty
/// candidate pool falls back to `largest_component_centroid`, recorded as such.
fn select_valid_reference_point(
    options: &TimeseriesOptions,
    edge_halo: EdgeHalo,
    quality: ArrayView2<f64>,
    validity_mask: ArrayView2<bool>,
    displacement: ArrayView3<f64>,
    connected_components: ArrayView3<u32>,
) -> Option<SelectedReference> {
    let grid = quality.dim();
    let (_, component_rows, component_cols) = connected_components.dim();
    if grid != validity_mask.dim()
        || grid != (displacement.dim().1, displacement.dim().2)
        || grid != (component_rows, component_cols)
    {
        return None;
    }
    let eligible_quality = Array2::from_shape_fn(grid, |point| {
        if reference_pixel_is_valid(validity_mask, displacement, point) {
            quality[point]
        } else {
            f64::NAN
        }
    });
    let legacy = |selection: ReferenceSelection| {
        select_reference_point(eligible_quality.view(), options.correlation_threshold)
            .map(|point| (point, selection))
    };
    if options.reference_selection == ReferenceSelectionMethod::LargestComponentCentroid {
        return legacy(ReferenceSelection::LARGEST_COMPONENT_CENTROID);
    }
    if options.reference_selection == ReferenceSelectionMethod::Dolphin {
        // Candidates must be finite on every band: dolphin masks a pixel's
        // output when any input is missing, and a reference there would leave
        // the series unreferenced. Its conncomp intersection drops nodata
        // (`.filled(0)`).
        let in_conncomps = Array2::from_shape_fn(grid, |(row, col)| {
            connected_components
                .axis_iter(Axis(0))
                .all(|labels| labels[(row, col)] > 0)
        });
        return select_dolphin_reference_point(
            eligible_quality.view(),
            DOLPHIN_CANDIDATE_THRESHOLD,
            Some(in_conncomps.view()),
        )
        .map(|point| (point, ReferenceSelection::DOLPHIN));
    }
    let floor = options.reference_coherence_floor;
    let labels = crate::crop::label_unwrap_components(connected_components, validity_mask);
    let has_labels = labels.iter().any(|&label| label != 0);
    let support_quality = Array2::from_shape_fn(grid, |point| {
        if (has_labels && labels[point] != 1) || edge_halo.excludes(point) {
            f64::NAN
        } else {
            eligible_quality[point]
        }
    });
    if let Some(chosen) = select_coherent_reference_point(support_quality.view(), floor) {
        return Some((
            chosen.point,
            ReferenceSelection {
                method: "coherent_support",
                method_version: COHERENT_SUPPORT_METHOD_VERSION,
                fell_back: false,
                coherence_floor: Some(floor),
                candidate_pool_pixels: Some(chosen.pool_pixels),
                candidate_region_pixels: Some(chosen.region_pixels),
            },
        ));
    }
    tracing::warn!(
        stage = "reference",
        coherence_floor = floor,
        "no displacement-valid pixel in the largest unwrap component exceeds the reference \
         coherence floor; falling back to largest_component_centroid"
    );
    legacy(ReferenceSelection {
        fell_back: true,
        coherence_floor: Some(floor),
        candidate_pool_pixels: Some(0),
        ..ReferenceSelection::LARGEST_COMPONENT_CENTROID
    })
}

struct InversionProducts {
    displacement: Array3<f64>,
    fixed_l2_inputs: Option<FixedL2WorkflowInputs>,
    posterior_variance: Option<Array3<f64>>,
    /// L2 SBAS network-inversion misclosure RMS (residual of `A*phi = dphi`) —
    /// how well the interferogram network closed, not how well displacement
    /// fits a temporal motion model (issue #40; that quantity is
    /// [`VelocityFit::residual_rms`]). `Some` only for
    /// `write_posterior_uncertainty` L2 runs.
    network_misclosure_rms: Option<Array2<f64>>,
}

fn invert_time_series(
    cfg: &DisplacementWorkflow,
    incidence: ArrayView2<f64>,
    dphi: ArrayView3<f64>,
    crlb_sigma: Option<&Array3<f64>>,
    pairs: &[(usize, usize)],
    retain_fixed_l2_inputs: bool,
) -> Result<InversionProducts> {
    anyhow::ensure!(
        !(cfg.timeseries_options.write_posterior_uncertainty
            && cfg.timeseries_options.method == TimeseriesMethod::L1),
        "posterior uncertainty is available only for L2 timeseries inversion"
    );
    let precision = if cfg.timeseries_options.method == TimeseriesMethod::L2
        && (cfg.timeseries_options.use_coherence_weights
            || cfg.timeseries_options.write_posterior_uncertainty)
    {
        Some(if cfg.timeseries_options.use_coherence_weights {
            let sigma = crlb_sigma
                .context("coherence weighting requires internally computed CRLB")?
                .view();
            interferogram_precisions(sigma, pairs, uncertainty_valid(sigma).view())
        } else {
            Array3::ones(dphi.dim())
        })
    } else {
        None
    };
    let mut products = match cfg.timeseries_options.method {
        TimeseriesMethod::L1 => InversionProducts {
            displacement: invert_stack_l1(incidence, dphi, L1Config::default()),
            fixed_l2_inputs: None,
            posterior_variance: None,
            network_misclosure_rms: None,
        },
        TimeseriesMethod::L2 if cfg.timeseries_options.write_posterior_uncertainty => {
            let output = invert_stack_with_uncertainty(
                incidence,
                dphi,
                precision
                    .as_ref()
                    .context("posterior uncertainty requires L2 observation precision")?
                    .view(),
            );
            // Uniform weights recover the displacement at an unbounded pixel but
            // do not yield a posterior it can stand behind, so blank it there.
            let mut posterior_variance = output.posterior_variance;
            if let Some(sigma) = crlb_sigma {
                let valid = uncertainty_valid(sigma.view());
                for mut band in posterior_variance.outer_iter_mut() {
                    clear_unbounded_uncertainty_2d(&mut band, valid.view());
                }
            }
            InversionProducts {
                displacement: output.phase,
                fixed_l2_inputs: None,
                posterior_variance: Some(posterior_variance),
                network_misclosure_rms: Some(output.residual_rms),
            }
        }
        TimeseriesMethod::L2 => InversionProducts {
            displacement: invert_stack(incidence, dphi, precision.as_ref().map(Array3::view)),
            fixed_l2_inputs: None,
            posterior_variance: None,
            network_misclosure_rms: None,
        },
    };
    if retain_fixed_l2_inputs && cfg.timeseries_options.method == TimeseriesMethod::L2 {
        products.fixed_l2_inputs = Some(FixedL2WorkflowInputs::new(
            incidence.to_owned(),
            dphi.to_owned(),
            precision,
        )?);
    }
    Ok(products)
}

/// Pixels that fit the `correction_options.nonlinear_ramp` plane: valid and at
/// least this temporally coherent (the floor measured on Houston, eo #582).
const RAMP_FIT_COHERENCE_FLOOR: f64 = 0.7;

#[allow(clippy::too_many_arguments)]
fn correct_and_reference(
    cfg: &DisplacementWorkflow,
    displacement: &mut Array3<f64>,
    date_files: &[PathBuf],
    pairs: &[(usize, usize)],
    geo: GeoInfo,
    reference: Option<(usize, usize)>,
    ownership: Option<ArrayView3<'_, u32>>,
    support: ArrayView2<'_, bool>,
    ramp_fit: Option<(&[f64], ArrayView2<'_, f64>)>,
) -> Result<CorrectionLayers> {
    let mut options = cfg.correction_options.clone();
    if !cfg.input_options.acquisition_metadata.is_empty() {
        options.acquisition_utc = date_files
            .iter()
            .map(|path| {
                cfg.input_options
                    .acquisition_metadata
                    .iter()
                    .find(|m| m.path == *path)
                    .map(|m| m.acquisition_utc)
                    .context("missing verified acquisition UTC")
            })
            .collect::<Result<Vec<_>>>()?;
    }
    let mut corrections = if let Some(ownership) = ownership.filter(|_| options.is_enabled()) {
        let groups = workflow_groups(cfg)?;
        let group_options = groups
            .values()
            .enumerate()
            .map(|(index, indices)| {
                let files = burst_files(cfg, indices);
                let mut options = options.clone();
                options.acquisition_utc = files
                    .iter()
                    .map(|path| {
                        cfg.input_options
                            .acquisition_metadata
                            .iter()
                            .find(|record| record.path == *path)
                            .map(|record| record.acquisition_utc)
                            .or_else(|| {
                                crate::corrections::acq_utc_datetime(path)
                                    .map(|time| time.and_utc())
                            })
                            .context("missing actual spatial-group acquisition UTC")
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((u32::try_from(index)?, options, files))
            })
            .collect::<Result<Vec<_>>>()?;
        apply_corrections_with_ownership(
            &group_options,
            cfg.input_options.wavelength,
            displacement,
            ownership,
            geo,
            Some(support),
        )?
    } else {
        apply_corrections(
            &options,
            cfg.input_options.wavelength,
            displacement,
            date_files,
            geo.epsg,
            geo.geotransform,
            Some(support),
        )?
    };
    if let Some(split) = &cfg.correction_options.split_spectrum_ionosphere {
        let estimate = subtract_split_spectrum_ionosphere(
            cfg,
            split,
            displacement,
            date_files,
            &options.acquisition_utc,
            pairs,
            geo,
        )?;
        if let Some(estimate) = estimate {
            corrections.ionosphere = Some(estimate.delay);
            corrections.ionosphere_velocity_sigma = Some(estimate.velocity_sigma_rad_yr);
        }
    }
    if cfg.correction_options.nonlinear_ramp {
        let (days, temporal_coherence) = ramp_fit.context(
            "correction_options.nonlinear_ramp needs acquisition days and temporal coherence",
        )?;
        let fit = ndarray::Zip::from(support)
            .and(temporal_coherence)
            .map_collect(|&valid, &coherence| valid && coherence >= RAMP_FIT_COHERENCE_FLOOR);
        dolphin_corrections::ramp::remove_nonlinear_ramp(displacement, days, fit.view())
            .context("removing the time-varying frame ramp")?;
    }
    if let Some(point) = reference {
        reference_to_point(displacement, point);
    }
    Ok(corrections)
}

/// Estimate the NISAR split-spectrum ionosphere on the run's network
/// ([`crate::ionosphere_screens`]) and subtract it from the inverted series. Returns
/// the per-date delay (apparent LOS metres) for output and the rate σ it adds, or `None`
/// with the series untouched when the dates could not be solved.
fn subtract_split_spectrum_ionosphere(
    cfg: &DisplacementWorkflow,
    split: &dolphin_core::config::SplitSpectrumIonosphere,
    displacement: &mut Array3<f64>,
    date_files: &[PathBuf],
    acquisition_utc: &[chrono::DateTime<chrono::Utc>],
    pairs: &[(usize, usize)],
    geo: GeoInfo,
) -> Result<Option<crate::ionosphere_screens::SplitSpectrumDelay>> {
    let wavelength = cfg
        .input_options
        .wavelength
        .context("split-spectrum ionosphere needs the run wavelength")?;
    let acquisition_utc = match acquisition_utc.is_empty() {
        false => acquisition_utc.to_vec(),
        true => date_files
            .iter()
            .map(|path| {
                crate::corrections::acq_utc_datetime(path)
                    .map(|time| time.and_utc())
                    .with_context(|| format!("acquisition time of {}", path.display()))
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let (_, rows, cols) = displacement.dim();
    let delay = timed("split_spectrum_ionosphere", || {
        crate::ionosphere_screens::split_spectrum_delay(
            cfg,
            split,
            date_files,
            &acquisition_utc,
            pairs,
            geo,
            (rows, cols),
            wavelength,
        )
    })?;
    if let Some(delay) = &delay {
        dolphin_corrections::subtract_delay(displacement, delay.delay.view(), wavelength)?;
    }
    Ok(delay)
}

/// Optional velocity time-function terms, in the same phase units (rad) as the
/// velocity fit — except `seasonal_phase_days`, which is days. Empty unless
/// `timeseries_options.velocity_seasonal` / `velocity_step_dates` /
/// `velocity_relaxation` are configured.
#[derive(Debug, Clone, Default)]
struct VelocityTerms {
    seasonal_amplitude_rad: Option<Array2<f64>>,
    seasonal_phase_days: Option<Array2<f64>>,
    step_magnitude_rad: Vec<Array2<f64>>,
    relaxation_amplitude_rad: Vec<Array2<f64>>,
    /// Residual DEM error in metres (unit-independent of the phase series).
    dem_error_m: Option<Array2<f64>>,
    /// Conditional one-sigma of `dem_error_m`, metres; present only on the
    /// path that emits the velocity sigma.
    dem_error_sigma_m: Option<Array2<f64>>,
}

/// Rate, one-sigma, and optional time-function terms in one place, so the
/// whole-frame and bounded/tiled paths cannot drift apart.
struct VelocityFit {
    velocity: Array2<f64>,
    estimator: VelocityEstimator,
    sigma: Option<Array2<f64>>,
    diagnostics: Option<VelocityTemporalDiagnostics>,
    /// Temporal motion-model fit residual RMS: the per-pixel scatter of
    /// displacement around the fitted rate (+ seasonal/step terms), in the same
    /// units as `displacement` (issue #40). Distinct from the SBAS
    /// network-inversion misclosure (`InversionProducts::network_misclosure_rms`)
    /// — a network can close perfectly while still carrying a phase history the
    /// model fits badly, and vice versa. `None` on the unweighted-linear fast
    /// path, which computes no fit statistics at all (matching `sigma`'s rule
    /// there).
    residual_rms: Option<Array2<f64>>,
    terms: VelocityTerms,
}

/// The configured time-function model, with step dates and relaxation onsets
/// resolved to decimal days from acquisition 0 — the same origin
/// [`acquisition_days`] gives the `days` the fit runs against. `date_files` is the
/// first burst's files in date order.
///
/// # Errors
/// Returns `Err` if a step or onset date is not `YYYY-MM-DD`, a relaxation time
/// constant is not positive and finite, or the acquisition-0 date is unparseable.
/// A term the user asked for and did not get is a wrong answer, not a degraded
/// one, so this fails the run rather than dropping the term.
fn velocity_model(cfg: &DisplacementWorkflow, date_files: &[PathBuf]) -> Result<VelocityModel> {
    let options = &cfg.timeseries_options;
    let model = VelocityModel {
        seasonal: options.velocity_seasonal,
        step_days: Vec::new(),
        relaxation: Vec::new(),
        dem_error_sensitivity: Vec::new(),
    };
    if model.is_linear()
        && options.velocity_step_dates.is_empty()
        && options.velocity_relaxation.is_empty()
        && !options.estimate_dem_error
    {
        return Ok(model);
    }
    let first = date_files
        .first()
        .context("velocity time-function model requires at least one acquisition")?;
    let anchor = if cfg.input_options.acquisition_metadata.is_empty() {
        parse_date(first, &cfg.input_options.cslc_date_fmt)?
    } else {
        cfg.input_options
            .acquisition_metadata
            .iter()
            .find(|m| m.path == *first)
            .context("missing acquisition UTC for velocity model")?
            .acquisition_utc
            .date_naive()
    };
    let days_from_anchor = |field: &str, raw: &str| -> Result<f64> {
        let date = chrono::NaiveDate::parse_from_str(raw.trim(), "%Y-%m-%d")
            .with_context(|| format!("timeseries_options.{field}: {raw:?} is not YYYY-MM-DD"))?;
        Ok((date - anchor).num_days() as f64)
    };
    let step_days = options
        .velocity_step_dates
        .iter()
        .map(|raw| days_from_anchor("velocity_step_dates", raw))
        .collect::<Result<Vec<f64>>>()?;
    let relaxation = options
        .velocity_relaxation
        .iter()
        .map(|term| {
            anyhow::ensure!(
                term.tau_days.is_finite() && term.tau_days > 0.0,
                "timeseries_options.velocity_relaxation: tau_days must be positive and finite, got {}",
                term.tau_days
            );
            Ok(RelaxationTerm {
                onset_days: days_from_anchor("velocity_relaxation", &term.onset_date)?,
                tau_days: term.tau_days,
            })
        })
        .collect::<Result<Vec<RelaxationTerm>>>()?;
    let dem_error_sensitivity = match options.estimate_dem_error {
        true => {
            let wavelength = cfg.input_options.wavelength.context(
                "timeseries_options.estimate_dem_error requires input_options.wavelength",
            )?;
            // The fit runs on LOS phase; displacement = phase · (−λ/4π).
            let phase_per_metre = -4.0 * std::f64::consts::PI / wavelength;
            crate::baseline::dem_error_sensitivity(
                date_files,
                cfg.input_options.input_type.is_nisar(),
            )
            .map_err(|reason| anyhow::anyhow!("timeseries_options.estimate_dem_error: {reason}"))?
            .into_iter()
            .map(|metres_per_metre| metres_per_metre * phase_per_metre)
            .collect()
        }
        false => Vec::new(),
    };
    Ok(VelocityModel {
        step_days,
        relaxation,
        dem_error_sensitivity,
        ..model
    })
}

/// Every emitted layer scaled from LOS phase (rad) to displacement units, kept
/// together so `emit_displacement` reads as a sequence of steps.
struct ScaledOutputs {
    displacement: Array3<f64>,
    uncorrected_displacement: Option<Array3<f64>>,
    velocity: Array2<f64>,
    velocity_mm_yr: Array2<f64>,
    displacement_variance: Option<Array3<f64>>,
    network_misclosure_rms: Option<Array2<f64>>,
    timeseries_residual_rms: Option<Array2<f64>>,
    velocity_sigma: Option<Array2<f64>>,
    seasonal_amplitude: Option<Array2<f64>>,
    step_magnitude: Vec<Array2<f64>>,
    relaxation_amplitude: Vec<Array2<f64>>,
    dem_error_m: Option<Array2<f64>>,
    dem_error_sigma_m: Option<Array2<f64>>,
}

fn scale_outputs(cfg: &DisplacementWorkflow, spatial: &SpatialProducts) -> ScaledOutputs {
    let phase_to_disp = cfg
        .input_options
        .wavelength
        .map_or(1.0, |w| -w / (4.0 * std::f64::consts::PI));
    let scaled_terms = scale_velocity_terms(&spatial.velocity_terms, phase_to_disp);
    ScaledOutputs {
        displacement: spatial.disp_rad.mapv(|phase| phase * phase_to_disp),
        uncorrected_displacement: spatial
            .disp_rad_uncorrected
            .as_ref()
            .map(|series| series.mapv(|phase| phase * phase_to_disp)),
        velocity: spatial.vel_rad.mapv(|rate| rate * phase_to_disp),
        velocity_mm_yr: spatial
            .vel_rad
            .mapv(|rate| rate * mm_per_rad(cfg.input_options.wavelength)),
        // Variance is squared displacement; a sigma and an RMS are magnitudes.
        displacement_variance: spatial
            .posterior_variance_rad
            .as_ref()
            .map(|v| v.mapv(|value| value * phase_to_disp * phase_to_disp)),
        network_misclosure_rms: spatial
            .network_misclosure_rad
            .as_ref()
            .map(|v| v.mapv(|value| value * phase_to_disp.abs())),
        timeseries_residual_rms: spatial
            .timeseries_residual_rad
            .as_ref()
            .map(|v| v.mapv(|value| value * phase_to_disp.abs())),
        // The split-spectrum screens' estimation error adds in quadrature.
        velocity_sigma: spatial.velocity_sigma_rad.as_ref().map(|v| {
            let total =
                match &spatial.corrections.ionosphere_velocity_sigma {
                    Some(iono) => ndarray::Zip::from(v).and(iono).map_collect(|&fit, &added| {
                        match added.is_finite() {
                            true => fit.hypot(added),
                            false => fit,
                        }
                    }),
                    None => v.clone(),
                };
            total.mapv(|value| value * phase_to_disp.abs())
        }),
        seasonal_amplitude: scaled_terms.seasonal_amplitude_rad,
        step_magnitude: scaled_terms.step_magnitude_rad,
        relaxation_amplitude: scaled_terms.relaxation_amplitude_rad,
        dem_error_m: scaled_terms.dem_error_m,
        dem_error_sigma_m: scaled_terms.dem_error_sigma_m,
    }
}

/// Seasonal amplitude, step magnitudes, and relaxation amplitudes from phase
/// (rad) to displacement units, returned in the same container so the caller
/// cannot pair them up wrong. All are series quantities, so they take the same
/// factor as displacement itself; the seasonal amplitude is unsigned, a step and a
/// relaxation are signed. The seasonal peak day needs no scaling — it is already
/// days — and is carried through unchanged.
fn scale_velocity_terms(terms: &VelocityTerms, phase_to_disp: f64) -> VelocityTerms {
    let signed = |layers: &[Array2<f64>]| -> Vec<Array2<f64>> {
        layers
            .iter()
            .map(|values| values.mapv(|value| value * phase_to_disp))
            .collect()
    };
    VelocityTerms {
        seasonal_amplitude_rad: terms
            .seasonal_amplitude_rad
            .as_ref()
            .map(|values| values.mapv(|value| value * phase_to_disp.abs())),
        seasonal_phase_days: terms.seasonal_phase_days.clone(),
        step_magnitude_rad: signed(&terms.step_magnitude_rad),
        relaxation_amplitude_rad: signed(&terms.relaxation_amplitude_rad),
        dem_error_m: terms.dem_error_m.clone(),
        dem_error_sigma_m: terms.dem_error_sigma_m.clone(),
    }
}

/// Loop-closure QC on the unwrapped network, then the SBAS solve. The QC runs
/// first because a 2π unwrap error is a confident wrong number in the solve, and
/// it is invisible to the wrapped closure-phase layer (#24).
const JUNCTION_STEP_NOTE: &str = "Per-pixel phase step from the last date of one ministack to the \
first of the next, on the inverted series before corrections and the spatial reference, minus \
the median step of the pixels of its unwrap connected component within a neighbourhood three \
look windows wide. Its fractional part is the wrapped linked-phase step; a whole number of \
cycles is an integer-cycle disagreement with its surroundings. Diagnostic only.";

const CYCLE_STEP_FLAG_NOTE: &str = "Number of dates at which the pixel's phase step into the date \
differed from the median step of its unwrap connected component within a 5x5 neighbourhood by a \
whole number of cycles (within 0.25 cycle), or, at the first date of each ministack after the \
first, by more than half a cycle from the median of a neighbourhood three look windows wide, on \
the inverted series before corrections and the spatial reference. 0 = none detected or \
unpublished. Never corrected; a mask or annotation input.";

const CYCLE_STEP_NOTE: &str =
    "Detected whole-cycle step of the pixel into this acquisition against \
the median step of its unwrap connected component within a 5x5 neighbourhood (at a ministack \
junction: beyond half a cycle from the median of a neighbourhood three look windows wide), in \
cycles; 0 = none detected or not judged. File index NN is the acquisition index the step lands on.";

/// Per-date step diagnostics on the raw inverted series (E4, 2026-09-15).
struct PhaseStepProducts {
    junctions: Vec<JunctionStep>,
    cycle_steps: CycleStepDetection,
}

/// The per-pixel step across every ministack boundary, and the per-date
/// whole-cycle step detector, both on the raw inverted series (E4,
/// 2026-09-15). The boundaries come from the same planner that sequenced
/// phase linking, so they are the junctions the compressed-SLC chain actually
/// crossed; a single ministack yields no junction entries.
fn phase_step_diagnostics(
    cfg: &DisplacementWorkflow,
    series: ArrayView3<f64>,
    connected_components: ArrayView3<u32>,
    pairs: &[(usize, usize)],
) -> Result<PhaseStepProducts> {
    let n_dates = series.dim().0 + 1;
    let plan = crate::sequential::planner_for(n_dates, &sequential_config(cfg))
        .and_then(|planner| planner.plan(cfg.phase_linking.ministack_size))
        .map_err(anyhow::Error::msg)?;
    let epochs = junction_epochs(&plan);
    let components = step_components(pairs, connected_components, series);
    let mut junctions = junction_steps(
        series,
        components.view(),
        &epochs,
        junction_cycle_step_half_window(cfg),
    );
    for (junction, block) in junctions.iter_mut().zip(plan.iter().skip(1)) {
        junction.summary.reference =
            Some(MinistackReference::of(block).map_err(anyhow::Error::msg)?);
    }
    for junction in &junctions {
        tracing::info!(
            stage = "phase_steps",
            epoch = junction.summary.epoch,
            evaluable = junction.summary.evaluable_pixels,
            over_half_cycle = junction.summary.fraction_over_half_cycle,
            integer_cycle = junction.summary.fraction_integer_cycle,
            linked_over_quarter = junction.summary.fraction_linked_over_quarter_cycle,
            "ministack junction step"
        );
    }
    let cycle_steps = detect_cycle_steps_with_junctions(
        series,
        components.view(),
        DEFAULT_CYCLE_STEP_HALF_WINDOW,
        DEFAULT_CYCLE_STEP_TOLERANCE_CYCLES,
        &epochs,
        junction_cycle_step_half_window(cfg),
    );
    let flagged_pixels = cycle_steps
        .step_count
        .iter()
        .filter(|&&count| count > 0)
        .count();
    let worst = cycle_steps
        .per_date
        .iter()
        .max_by(|a, b| a.flagged_fraction.total_cmp(&b.flagged_fraction));
    tracing::info!(
        stage = "phase_steps",
        flagged_pixels,
        worst_epoch = worst.map(|date| date.epoch),
        worst_flagged_fraction = worst.map(|date| date.flagged_fraction),
        "whole-cycle steps against the neighbourhood"
    );
    Ok(PhaseStepProducts {
        junctions,
        cycle_steps,
    })
}

/// Junction-rule neighbourhood half-width in output pixels: three phase-linking
/// look radii (half-window over stride, rounded up, on the wider axis), and no
/// narrower than the plain rule. The compressed-SLC datum error at a junction is
/// correlated over one look window, so the support must reach well past it.
fn junction_cycle_step_half_window(cfg: &DisplacementWorkflow) -> usize {
    let half = cfg.phase_linking.half_window;
    let strides = cfg.output_options.strides;
    let radius = half
        .y
        .div_ceil(strides.y.max(1))
        .max(half.x.div_ceil(strides.x.max(1)));
    (JUNCTION_SUPPORT_LOOK_RADII * radius).max(DEFAULT_CYCLE_STEP_HALF_WINDOW)
}

/// Loop-closure QC, then the inversion. For the L1 norm the unwrapped
/// interferograms are first referenced to the pixel `select_reference` picks on
/// them, as dolphin v0.42 `timeseries.py:run` selects its reference before
/// `invert_unw_network`, which subtracts the reference pixel's phase from every
/// interferogram (`stack - ref_data`) before `invert_stack_l1`. L1 is not linear,
/// so referencing after the inversion gives a different solution; for L2 the
/// two orders agree and nothing is referenced here.
fn solve_time_series(
    cfg: &DisplacementWorkflow,
    mut dphi_rad: Array3<f64>,
    connected_components: ArrayView3<u32>,
    pairs: &[(usize, usize)],
    crlb_sigma: Option<&Array3<f64>>,
    retain_fixed_l2_inputs: bool,
    select_reference: impl FnOnce(ArrayView3<f64>) -> Result<Option<SelectedReference>>,
) -> Result<(
    InversionProducts,
    Option<LoopClosureQc>,
    Option<SelectedReference>,
)> {
    let loop_closure = timed("loop_closure", || {
        apply_loop_closure_qc(cfg, &mut dphi_rad, connected_components, pairs)
    })?;
    let inversion_reference = match cfg.timeseries_options.method {
        TimeseriesMethod::L1 => select_reference(dphi_rad.view())?,
        TimeseriesMethod::L2 => None,
    };
    if let Some((point, _)) = inversion_reference {
        reference_to_point(&mut dphi_rad, point);
    }
    let incidence = get_incidence_matrix(pairs);
    let inversion = timed("timeseries", || {
        invert_time_series(
            cfg,
            incidence.view(),
            dphi_rad.view(),
            crlb_sigma,
            pairs,
            retain_fixed_l2_inputs,
        )
    })?;
    Ok((inversion, loop_closure, inversion_reference))
}

/// Run the opt-in post-unwrap loop-closure QC and blank the failing pixels,
/// after the opt-in integer-cycle correction (issue #142) when that is on.
/// Returns the QC layers for output, or `None` when the gate is off or the
/// network has no loops to close. The QC needs no spatial reference: each
/// loop's shared integer-cycle root is removed per unwrap component inside
/// `loop_closure_qc`, and referencing to a pixel first would only add that
/// pixel's sub-cycle noise to every residual.
///
/// # Errors
/// If the connected-component labels are not the shape of the unwrapped stack.
fn apply_loop_closure_qc(
    cfg: &DisplacementWorkflow,
    dphi_rad: &mut Array3<f64>,
    connected_components: ArrayView3<u32>,
    pairs: &[(usize, usize)],
) -> Result<Option<LoopClosureQc>> {
    if !cfg.timeseries_options.mask_unwrap_loop_errors {
        return Ok(None);
    }
    if network_triplets(pairs).is_empty() {
        tracing::warn!(
            stage = "loop_closure",
            "mask_unwrap_loop_errors is set but the interferogram network has no closed \
             triangles (single-reference?) — nothing to check; set \
             interferogram_network.max_bandwidth or max_temporal_baseline"
        );
        return Ok(None);
    }
    let correction = cfg
        .timeseries_options
        .correct_unwrap_loop_errors
        .then(|| correct_loop_closure_errors(dphi_rad, connected_components, pairs))
        .transpose()?;
    if let Some(correction) = correction.as_ref() {
        tracing::info!(
            stage = "loop_closure",
            corrected_pixels = correction.count(PixelCorrection::Corrected),
            ambiguous_pixels = correction.count(PixelCorrection::Ambiguous),
            unevaluable_pixels = correction.count(PixelCorrection::Unevaluable),
            non_integer_pixels = correction.count(PixelCorrection::NonInteger),
            inconsistent_pixels = correction.count(PixelCorrection::Inconsistent),
            "integer-cycle loop-closure correction, pixels corrected per band: {:?}",
            correction.corrected_per_band
        );
    }
    let mut qc = loop_closure_qc(
        dphi_rad.view(),
        connected_components,
        pairs,
        DEFAULT_CLOSURE_TOLERANCE_CYCLES,
    )?;
    qc.correction = correction;
    let failed = qc.failed_mask().iter().filter(|&&bad| bad).count();
    let masked = qc.masked_pixel_mask().iter().filter(|&&bad| bad).count();
    let masked_interferogram_values = qc.masked_interferograms.iter().filter(|&&m| m).count();
    tracing::info!(
        stage = "loop_closure",
        failed_loop_pixels = failed,
        masked_pixels = masked,
        masked_interferogram_values,
        pixels = qc.bad_loop_count.len(),
        unjudged_small_triple_pixels = qc.unjudged_small_triple_pixels,
        small_root_triples = qc.small_root_triples,
        min_root_pixels = dolphin_timeseries::MIN_ROOT_PIXELS,
        "blanked the interferograms failed loops were attributed to; masked pixels whose failures could not be attributed"
    );
    mask_failed_loops(dphi_rad, &qc);
    Ok(Some(qc))
}

/// Resolve the configured time-function model and fit the whole-frame velocity.
fn frame_velocity(
    cfg: &DisplacementWorkflow,
    displacement: ArrayView3<f64>,
    days: &[f64],
    reference_point: Option<(usize, usize)>,
    validity_mask: ArrayView2<bool>,
    date_files: &[PathBuf],
) -> Result<(VelocityModel, VelocityFit)> {
    let model = velocity_model(cfg, date_files)?;
    let fit = timed("velocity", || {
        fit_velocity(
            cfg,
            displacement,
            days,
            reference_point,
            Some(validity_mask),
            &model,
        )
    })?;
    Ok((model, fit))
}

/// The velocity point estimate is the post-gauge, unit-precision fit on every
/// path (issue #123). `write_velocity_uncertainty` gates the sigma layer and the
/// temporal diagnostics — it never selects a different estimator, and
/// `use_coherence_weights` no longer reaches this fit at all: the stitched CRLB
/// has no empirical scale in a single-reference network, so weighting by it let a
/// few nominally precise epochs carry the rate.
fn fit_velocity(
    cfg: &DisplacementWorkflow,
    displacement: ArrayView3<f64>,
    days: &[f64],
    reference_point: Option<(usize, usize)>,
    validity_mask: Option<ArrayView2<bool>>,
    model: &VelocityModel,
) -> Result<VelocityFit> {
    anyhow::ensure!(
        days.len() == displacement.dim().0 + 1,
        "velocity dates do not match the displacement series"
    );
    anyhow::ensure!(
        model.dem_error_sensitivity.is_empty() || model.dem_error_sensitivity.len() == days.len(),
        "DEM-error sensitivity does not match the velocity dates"
    );
    // The gauge date is the series' own zero by construction; the fit is over the
    // dates that carry evidence. The DEM-error sensitivity is per acquisition
    // like `days`, and its gauge entry (zero baseline) leaves with the gauge date.
    let post_gauge_days = &days[1..];
    let post_gauge_model = VelocityModel {
        dem_error_sensitivity: model
            .dem_error_sensitivity
            .get(1..)
            .map_or_else(Vec::new, <[f64]>::to_vec),
        ..model.clone()
    };
    let model = &post_gauge_model;
    let precision = displacement.mapv(|value| f64::from(value.is_finite()));
    if !cfg.timeseries_options.write_velocity_uncertainty {
        return Ok(point_estimate_only(
            post_gauge_days,
            displacement,
            precision.view(),
            model,
        ));
    }
    match reference_point {
        Some(reference) => anyhow::ensure!(
            displacement
                .axis_iter(Axis(0))
                .all(|band| band[reference] == 0.0),
            "velocity uncertainty requires an exact zero at the final spatial reference"
        ),
        // A series with no referenceable pixel has nothing to reference; the
        // fit below reports every pixel unavailable, which is the truthful
        // product. Same predicate as `final_spatial_reference`.
        None => {
            let referenceable = referenceable_pixel_count(validity_mask, displacement);
            anyhow::ensure!(
                referenceable == 0,
                "velocity uncertainty requires a final spatial reference point ({referenceable} \
                 of {} pixels are valid on every date)",
                displacement.dim().1 * displacement.dim().2
            );
        }
    }
    if !model.is_linear() {
        return Ok(fit_post_gauge_velocity_with_model(
            post_gauge_days,
            displacement,
            precision.view(),
            model,
        ));
    }
    let output =
        estimate_velocity_with_diagnostics(post_gauge_days, displacement, precision.view());
    Ok(VelocityFit {
        velocity: output.velocity,
        estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
        sigma: Some(output.sigma),
        diagnostics: Some(VelocityTemporalDiagnostics {
            valid_date_count: output.valid_date_count,
            regression_rank: output.rank,
            regression_dof: output.regression_dof,
            uncertainty_status: output.uncertainty_status,
            lag1_rho: output.lag1_rho,
            correlation_pair_count: output.correlation_pair_count,
            cadence_status: output.cadence_status,
            correlation_available: output.correlation_available,
            diagnostic_inflation_factor: output.diagnostic_inflation_factor,
            diagnostic_effective_sample_size: output.diagnostic_effective_sample_size,
        }),
        residual_rms: Some(output.residual_rms),
        terms: VelocityTerms::default(),
    })
}

/// The same post-gauge unit-precision fit without the sigma layer or the
/// correlation diagnostics. The velocity is bit-identical to the gated path —
/// both run the one shared per-pixel weighted fit.
fn point_estimate_only(
    post_gauge_days: &[f64],
    displacement: ArrayView3<f64>,
    precision: ArrayView3<f64>,
    model: &VelocityModel,
) -> VelocityFit {
    if !model.is_linear() {
        return fit_velocity_with_model(
            post_gauge_days,
            displacement,
            Some(precision),
            model,
            VelocityEstimator::TimeFunctionPostGaugeUnitPrecision,
        );
    }
    let output = estimate_velocity_with_uncertainty(post_gauge_days, displacement, precision);
    VelocityFit {
        velocity: output.velocity,
        estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
        sigma: None,
        diagnostics: None,
        residual_rms: Some(output.residual_rms),
        terms: VelocityTerms::default(),
    }
}

/// The joint seasonal/step fit on the finite post-gauge dates with unit relative
/// precision — the time-function counterpart of the linear IID-conditional
/// component, emitting the same sigma and temporal-fit diagnostics.
fn fit_post_gauge_velocity_with_model(
    days: &[f64],
    post_gauge: ArrayView3<f64>,
    precision: ArrayView3<f64>,
    model: &VelocityModel,
) -> VelocityFit {
    let output = estimate_velocity_with_model(days, post_gauge, Some(precision), model);
    VelocityFit {
        velocity: output.velocity,
        estimator: VelocityEstimator::TimeFunctionPostGaugeUnitPrecision,
        sigma: Some(output.sigma),
        diagnostics: Some(VelocityTemporalDiagnostics {
            valid_date_count: output.valid_date_count,
            regression_rank: output.rank,
            regression_dof: output.regression_dof,
            uncertainty_status: output.uncertainty_status,
            lag1_rho: output.lag1_rho,
            correlation_pair_count: output.correlation_pair_count,
            cadence_status: output.cadence_status,
            correlation_available: output.correlation_available,
            diagnostic_inflation_factor: output.diagnostic_inflation_factor,
            diagnostic_effective_sample_size: output.diagnostic_effective_sample_size,
        }),
        residual_rms: Some(output.residual_rms),
        terms: VelocityTerms {
            seasonal_amplitude_rad: output.seasonal_amplitude,
            seasonal_phase_days: output.seasonal_phase_days,
            step_magnitude_rad: output.step_magnitude,
            relaxation_amplitude_rad: output.relaxation_amplitude,
            dem_error_m: output.dem_error,
            dem_error_sigma_m: output.dem_error_sigma,
        },
    }
}

/// The joint seasonal/step fit on the full reconstructed series. Conditional
/// standard-error output is gated by `write_velocity_uncertainty` and lives on
/// the post-gauge path, so this returns point estimates and residuals.
fn fit_velocity_with_model(
    days: &[f64],
    series: ArrayView3<f64>,
    precision: Option<ArrayView3<f64>>,
    model: &VelocityModel,
    estimator: VelocityEstimator,
) -> VelocityFit {
    let output = estimate_velocity_with_model(days, series, precision, model);
    VelocityFit {
        velocity: output.velocity,
        estimator,
        sigma: None,
        diagnostics: None,
        // Unlike sigma, the residual is not gated by write_velocity_uncertainty:
        // estimate_velocity_with_model always computes it as part of the fit, so
        // reporting it here costs nothing extra.
        residual_rms: Some(output.residual_rms),
        terms: VelocityTerms {
            seasonal_amplitude_rad: output.seasonal_amplitude,
            seasonal_phase_days: output.seasonal_phase_days,
            step_magnitude_rad: output.step_magnitude,
            relaxation_amplitude_rad: output.relaxation_amplitude,
            dem_error_m: output.dem_error,
            dem_error_sigma_m: None,
        },
    }
}

struct SpatialProducts {
    disp_rad: Array3<f64>,
    /// `disp_rad` before corrections, kept on the same reference, mask and trim.
    disp_rad_uncorrected: Option<Array3<f64>>,
    vel_rad: Array2<f64>,
    velocity_estimator: VelocityEstimator,
    velocity_model: VelocityModel,
    velocity_terms: VelocityTerms,
    loop_closure: Option<LoopClosureQc>,
    /// Per-pixel step across each ministack boundary (E4), analysis frame.
    junctions: Vec<JunctionStep>,
    /// Per-date whole-cycle steps against the neighbourhood (E4), analysis frame.
    cycle_steps: CycleStepDetection,
    temporal_coherence: Array2<f64>,
    validity_mask: Array2<bool>,
    burst_coverage: Vec<BurstCoverageProvenance>,
    phase_linking_coherence: Option<Array2<f64>>,
    /// Spatial phase-similarity quality raster, if enabled.
    phase_similarity: Option<Array2<f64>>,
    /// Per-pixel count of interferograms whose wrapped phase was interpolated
    /// before unwrapping; `None` unless `run_interpolation`.
    unwrap_interpolated_count: Option<Array2<u32>>,
    crlb_sigma: Option<Array3<f64>>,
    closure_phase: Option<Array3<f64>>,
    corrections: CorrectionLayers,
    geotransform: [f64; 6],
    reference_point: Option<(usize, usize)>,
    /// How `reference_point` was chosen; `None` exactly when it is `None`.
    reference_selection: Option<ReferenceSelection>,
    posterior_variance_rad: Option<Array3<f64>>,
    /// SBAS network-inversion misclosure RMS (see
    /// `InversionProducts::network_misclosure_rms`) — how well the
    /// interferogram network closed.
    network_misclosure_rad: Option<Array2<f64>>,
    /// Temporal motion-model fit residual RMS (see `VelocityFit::residual_rms`)
    /// — how well displacement fits the configured velocity model. Distinct from
    /// `network_misclosure_rad` (issue #40).
    timeseries_residual_rad: Option<Array2<f64>>,
    velocity_sigma_rad: Option<Array2<f64>>,
    velocity_diagnostics: Option<VelocityTemporalDiagnostics>,
    interferogram_pairs: Vec<(usize, usize)>,
    unwrap_connected_components: Array3<u32>,
    production_covariance: Option<ProductionCovarianceState>,
}

fn restrict_publication_mask(
    cfg: &DisplacementWorkflow,
    geo: GeoInfo,
    validity: &mut Array2<bool>,
) -> Result<()> {
    if let Some(path) = &cfg.mask_file {
        let mask =
            read_aligned_raster_window::<f64>(path, geo.geotransform, geo.epsg, validity.dim())?;
        ndarray::Zip::from(&mut *validity)
            .and(&mask)
            .for_each(|valid, &value| *valid &= value == 1.0);
    }
    if cfg.input_options.apply_native_input_masks {
        let nisar = cfg.input_options.input_type.is_nisar();
        let files = if nisar {
            &cfg.cslc_file_list
        } else {
            &cfg.correction_options.geometry_files
        };
        anyhow::ensure!(
            !files.is_empty(),
            "native input masks require immutable sensor mask sources"
        );
        let dataset = if nisar {
            let subdataset = cfg
                .input_options
                .subdataset
                .as_deref()
                .context("NISAR mask requires explicit polarization subdataset")?;
            format!(
                "{}/mask",
                subdataset
                    .rsplit_once('/')
                    .context("invalid NISAR subdataset")?
                    .0
            )
        } else {
            "/data/layover_shadow_mask".to_owned()
        };
        let mut coverage = Array2::from_elem(validity.dim(), false);
        for path in files {
            let (good, covered) = dolphin_io::quality_mask::read_native_quality_mask(
                path,
                &dataset,
                nisar,
                geo,
                validity.dim(),
            )?;
            ndarray::Zip::from(&mut *validity)
                .and(&mut coverage)
                .and(&good)
                .and(&covered)
                .for_each(|valid, any, &good, &covered| {
                    *any |= covered;
                    if covered {
                        *valid &= good;
                    } else if nisar {
                        *valid = false;
                    }
                });
        }
        ndarray::Zip::from(&mut *validity)
            .and(&coverage)
            .for_each(|valid, &covered| *valid &= covered);
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn emit_displacement(
    cfg: &DisplacementWorkflow,
    days: Vec<f64>,
    epsg: Option<u32>,
    crop: Option<&BoundedPlan>,
    mut spatial: SpatialProducts,
    output_policy: DisplacementOutputPolicy,
    excluded_bursts: &[ExcludedBurstProvenance],
) -> Result<DisplacementOutput> {
    if let Some(plan) = crop {
        spatial.trim(plan.target_in_analysis, &days, cfg)?;
    }
    // Counted before the validity mask blanks the QC layers at the pixels it masked.
    let cycle_step_flagged_analysis_pixels = spatial
        .cycle_steps
        .step_count
        .iter()
        .filter(|&&count| count > 0)
        .count();
    let closure_masked = spatial
        .loop_closure
        .as_ref()
        .map(|qc| qc.masked_pixel_mask().iter().filter(|&&bad| bad).count());
    let closure_correction = spatial
        .loop_closure
        .as_ref()
        .and_then(|qc| qc.correction.as_ref());
    let closure_corrected_pixels =
        closure_correction.map(|correction| correction.count(PixelCorrection::Corrected));
    let closure_uncorrected_pixels = closure_correction.map(|correction| {
        [
            PixelCorrection::Ambiguous,
            PixelCorrection::NonInteger,
            PixelCorrection::Inconsistent,
        ]
        .into_iter()
        .map(|status| correction.count(status))
        .sum()
    });
    let closure_corrected_per_band =
        closure_correction.map(|correction| correction.corrected_per_band.clone());
    // Likewise the geometry: after the mask, NaN `up` marks every masked pixel,
    // not only those outside the STATIC granule. With output bounds set,
    // `spatial.trim` has already cropped the geometry, so the count and
    // fraction are over the published grid, not the analysis grid.
    let outside_static = spatial
        .corrections
        .los_geometry
        .as_ref()
        .map(LosGeometry::outside_static);
    spatial.apply_validity_mask();
    restrict_publication_mask(
        cfg,
        GeoInfo {
            epsg: epsg.unwrap_or(0),
            geotransform: spatial.geotransform,
        },
        &mut spatial.validity_mask,
    )?;
    let unwrap_component = crop.map(|_| {
        crate::crop::label_unwrap_components(
            spatial.unwrap_connected_components.view(),
            spatial.validity_mask.view(),
        )
    });
    // The datum must survive the publication quality masks: every published velocity is
    // relative to the reference pixel, so a reference sitting in layover/shadow — or
    // outside the native STATIC coverage — makes the whole field untrustworthy. The
    // reference is chosen from coherence alone, before these masks exist, so it can land
    // on a pixel they later exclude. Re-select among pixels that survive them and
    // re-reference, rather than failing a run that has already done all its work.
    let spatial_reference = if spatial
        .reference_point
        .is_none_or(|point| !spatial.validity_mask.get(point).copied().unwrap_or(false))
    {
        let selected = select_valid_reference_point(
            &cfg.timeseries_options,
            EdgeHalo::of(cfg, (0, 0), spatial.temporal_coherence.dim()),
            spatial.temporal_coherence.view(),
            spatial.validity_mask.view(),
            spatial.disp_rad.view(),
            spatial.unwrap_connected_components.view(),
        );
        match selected {
            Some((point, selection)) => {
                spatial.rereference_to(point, &days, cfg)?;
                spatial.reference_selection = Some(selection);
                SpatialReferenceStatus::Selected
            }
            None => {
                // Pixels survive but none meets the threshold: still a configuration
                // failure. Nothing survives at all: a product with nothing to reference,
                // published as such (T035-073278-IW1, 2026-09-15: the loop-closure gate
                // masked 156,429 of 156,429 pixels and the run died here instead).
                anyhow::ensure!(
                    !spatial.validity_mask.iter().any(|&valid| valid),
                    "no pixel surviving the publication quality masks meets the configured reference coherence threshold"
                );
                let analysed = spatial.validity_mask.len();
                let closure = closure_masked.map_or(String::new(), |masked| {
                    format!("; loop closure masked {masked} of {analysed} analysed pixels")
                });
                let reason = format!(
                    "no displacement-valid pixel survives the publication masks \
                     (of {analysed} analysed pixels{closure})"
                );
                tracing::warn!(
                    stage = "publication",
                    reason,
                    "publishing without a spatial reference"
                );
                SpatialReferenceStatus::Unavailable { reason }
            }
        }
    } else {
        SpatialReferenceStatus::Selected
    };
    let unwrap_component_census = unwrap_component.as_ref().map(|labels| {
        crate::crop::unwrap_component_provenance(labels.view(), spatial.reference_point)
    });
    if let (Some(census), Some(minimum)) = (
        unwrap_component_census.as_ref(),
        cfg.output_options.min_reference_component_fraction,
    ) {
        // Without a reference the product is already published as Unavailable.
        if census.reference_component.is_some()
            && census.reference_component_target_fraction < minimum
        {
            return Err(crate::crop::BoundsError::DisconnectedTarget {
                fraction: census.reference_component_target_fraction,
                minimum,
            }
            .into());
        }
    }
    spatial.apply_validity_mask();
    let publication_quality = PublicationQuality {
        spatial_reference,
        closure_qc_status: if !cfg.timeseries_options.mask_unwrap_loop_errors {
            "disabled"
        } else if spatial.loop_closure.is_some() {
            "evaluated"
        } else {
            "unavailable_no_triangles"
        },
        closure_unjudged_small_triple_pixels: spatial
            .loop_closure
            .as_ref()
            .map(|qc| qc.unjudged_small_triple_pixels),
        closure_small_root_triples: spatial
            .loop_closure
            .as_ref()
            .map(|qc| qc.small_root_triples),
        closure_corrected_pixels,
        closure_uncorrected_pixels,
        closure_corrected_per_band,
        cycle_step_flagged_pixels: spatial
            .cycle_steps
            .step_count
            .iter()
            .filter(|&&count| count > 0)
            .count(),
    };
    if let Some(covariance) = spatial.production_covariance.as_mut() {
        covariance.correction_order_digest = correction_order_digest(
            &cfg.correction_options,
            cfg.input_options.wavelength,
            &spatial.corrections,
        )?;
        let backend_config = serde_json::to_vec(&cfg.unwrap_options)
            .context("serializing final covariance unwrap configuration")?;
        covariance.unwrap_branch_digest = unwrap_branch_digest(
            cfg.unwrap_options.unwrap_method,
            &backend_config,
            &spatial.interferogram_pairs,
            spatial.validity_mask.view(),
            spatial.unwrap_connected_components.view(),
            cfg.timeseries_options.mask_unwrap_loop_errors,
            cfg.timeseries_options.correct_unwrap_loop_errors,
        );
    }
    if let (Some(variance), Some(point)) = (
        spatial.posterior_variance_rad.as_mut(),
        spatial.reference_point,
    ) {
        reference_variance_to_point(variance, point);
    }
    if let Some(covariance) = spatial.production_covariance.take() {
        let reference = spatial
            .reference_point
            .context("production spatial covariance requires a final analysis reference")?;
        let output_epsg = epsg.context("production spatial covariance requires an exact CRS")?;
        timed("spatial_reference_covariance", || {
            covariance.emit(
                cfg,
                &sequential_config(cfg),
                spatial.validity_mask.view(),
                reference,
                output_epsg,
                spatial.geotransform,
                &days,
            )
        })?;
    }
    let scaled = scale_outputs(cfg, &spatial);
    let quality = QualityLayers {
        network_residual_dof: spatial
            .interferogram_pairs
            .len()
            .saturating_sub(spatial.disp_rad.dim().0),
        phase_linking_coherence: spatial.phase_linking_coherence.as_ref(),
        phase_similarity: spatial.phase_similarity.as_ref(),
        unwrap_interpolated_count: spatial.unwrap_interpolated_count.as_ref(),
        crlb_sigma: cfg
            .phase_linking
            .write_crlb
            .then_some(spatial.crlb_sigma.as_ref())
            .flatten(),
        closure_phase: spatial.closure_phase.as_ref(),
        displacement_variance: scaled.displacement_variance.as_ref(),
        network_misclosure_rms: scaled.network_misclosure_rms.as_ref(),
        timeseries_residual_rms: scaled.timeseries_residual_rms.as_ref(),
        velocity_sigma: scaled.velocity_sigma.as_ref(),
        velocity_diagnostics: spatial.velocity_diagnostics.as_ref(),
        connected_components: &spatial.unwrap_connected_components,
        velocity_terms: VelocityTermLayers {
            seasonal_amplitude: scaled.seasonal_amplitude.as_ref(),
            seasonal_phase_days: spatial.velocity_terms.seasonal_phase_days.as_ref(),
            step_magnitude: &scaled.step_magnitude,
            relaxation_amplitude: &scaled.relaxation_amplitude,
            dem_error_m: scaled.dem_error_m.as_ref(),
            dem_error_sigma_m: scaled.dem_error_sigma_m.as_ref(),
        },
        loop_closure: spatial.loop_closure.as_ref(),
        junction_steps: cfg
            .timeseries_options
            .write_cycle_step_diagnostics
            .then_some(spatial.junctions.as_slice()),
        cycle_step_flag: Some(&spatial.cycle_steps.step_count),
        cycle_steps: cfg
            .timeseries_options
            .write_cycle_step_diagnostics
            .then_some(&spatial.cycle_steps.steps),
    };
    let input_coverage = summarize_input_coverage(&spatial, excluded_bursts);
    let mut geometry_provenance = crate::provenance::assemble_geometry_provenance_with_coverage(
        cfg,
        spatial.corrections.los_geometry.as_ref(),
        outside_static,
        crop.map(|plan| crate::crop::ProcessingBoundsProvenance {
            unwrap_components: unwrap_component_census.clone(),
            ..plan.provenance.clone()
        }),
        Some(input_coverage),
    );
    geometry_provenance.ministack_junctions = Some(JunctionProvenance {
        ministack_size: cfg.phase_linking.ministack_size,
        half_window: spatial.cycle_steps.junction_half_window,
        junctions: spatial
            .junctions
            .iter()
            .map(|junction| junction.summary.clone())
            .collect(),
    });
    geometry_provenance.reference_selection = spatial
        .reference_point
        .zip(spatial.reference_selection)
        .map(|(point, selection)| {
            selection.provenance(cfg, point, spatial.temporal_coherence[point])
        });
    geometry_provenance.cycle_steps = Some(CycleStepProvenance {
        half_window: DEFAULT_CYCLE_STEP_HALF_WINDOW,
        tolerance_cycles: DEFAULT_CYCLE_STEP_TOLERANCE_CYCLES,
        min_neighbours: MIN_CYCLE_STEP_NEIGHBOURS,
        junction_epochs: spatial.cycle_steps.junction_epochs.clone(),
        junction_half_window: spatial.cycle_steps.junction_half_window,
        flagged_pixels: cycle_step_flagged_analysis_pixels,
        per_date: spatial.cycle_steps.per_date.clone(),
    });
    timed("write", || -> Result<()> {
        match output_policy {
            DisplacementOutputPolicy::Full => {
                write_outputs(
                    cfg,
                    scaled.displacement.view(),
                    scaled.velocity.view(),
                    spatial.velocity_estimator,
                    spatial.temporal_coherence.view(),
                    quality,
                    epsg,
                    spatial.geotransform,
                )?;
                write_correction_outputs(cfg, &spatial.corrections, epsg, spatial.geotransform)?;
                if let Some(labels) = unwrap_component.as_ref() {
                    write_raster(
                        &cfg.work_directory.join("unwrap_component.tif"),
                        labels.view(),
                        spatial.geotransform,
                        epsg,
                        Some(0.0),
                    )?;
                }
                crate::provenance::write_geometry_provenance(
                    &cfg.work_directory,
                    &geometry_provenance,
                )?;
                if let Some(geometry) = spatial.corrections.los_geometry.as_ref() {
                    crate::fixed_cube::write_fixed_cube_bundle(
                        cfg,
                        &days,
                        spatial.velocity_estimator,
                        scaled.velocity_sigma.is_some(),
                        spatial.validity_mask.view(),
                        geometry,
                        spatial.reference_point,
                        epsg,
                        spatial.geotransform,
                    )?;
                }
                write_temporal_products_if_referenced(
                    cfg,
                    &publication_quality.spatial_reference,
                    &days,
                    spatial.corrections.los_geometry.is_some(),
                )
            }
            DisplacementOutputPolicy::GroundPulse => {
                std::fs::create_dir_all(&cfg.work_directory)?;
                if let Some(coherence) = quality.phase_linking_coherence {
                    write_raster(
                        &cfg.work_directory.join("phase_linking_coherence.tif"),
                        coherence.mapv(|value| value as f32).view(),
                        spatial.geotransform,
                        epsg,
                        None,
                    )?;
                }
                Ok(())
            }
        }
    })?;
    Ok(DisplacementOutput {
        publication_quality,
        displacement: scaled.displacement,
        velocity: scaled.velocity,
        velocity_estimator: spatial.velocity_estimator,
        velocity_mm_yr: scaled.velocity_mm_yr,
        velocity_sigma: scaled.velocity_sigma,
        dem_error_m: scaled.dem_error_m,
        dem_error_sigma_m: scaled.dem_error_sigma_m,
        velocity_diagnostics: spatial.velocity_diagnostics,
        displacement_variance: scaled.displacement_variance,
        network_misclosure_rms: scaled.network_misclosure_rms,
        timeseries_residual_rms: scaled.timeseries_residual_rms,
        interferogram_pairs: spatial.interferogram_pairs,
        unwrap_connected_components: spatial.unwrap_connected_components,
        unwrap_component,
        temporal_coherence: spatial.temporal_coherence,
        phase_linking_coherence: spatial.phase_linking_coherence,
        phase_similarity: spatial.phase_similarity,
        validity_mask: spatial.validity_mask,
        cycle_step_flag: spatial.cycle_steps.step_count,
        crlb_sigma: cfg
            .phase_linking
            .write_crlb
            .then_some(spatial.crlb_sigma)
            .flatten(),
        closure_phase: spatial.closure_phase,
        acquisition_days: days,
        screened_acquisitions: Vec::new(),
        epsg,
        geotransform: spatial.geotransform,
        reference_point: spatial.reference_point,
        ionosphere_delay: spatial.corrections.ionosphere,
        uncorrected_displacement: scaled.uncorrected_displacement,
        troposphere_delay: spatial.corrections.troposphere,
        solid_earth_tide_delay: spatial.corrections.solid_earth_tide,
        los_geometry: spatial.corrections.los_geometry,
        geometry_provenance,
    })
}

/// Corrected temporal inference (REML) is scoped to the fixed-cube receipt's
/// reference point. A product published without a spatial reference has none,
/// so the stage is skipped with the reason rather than failing a run whose
/// products are already on disk.
fn write_temporal_products_if_referenced(
    cfg: &DisplacementWorkflow,
    spatial_reference: &SpatialReferenceStatus,
    days: &[f64],
    geometry_present: bool,
) -> Result<()> {
    if cfg.timeseries_options.temporal_uncertainty.method
        != dolphin_core::config::TemporalUncertaintyMethod::RemlCovarianceParameterAdjustedScalar
    {
        return Ok(());
    }
    if let SpatialReferenceStatus::Unavailable { reason } = spatial_reference {
        tracing::warn!(
            stage = "temporal_uncertainty",
            reason,
            "skipping corrected temporal inference: the product has no spatial reference"
        );
        return Ok(());
    }
    anyhow::ensure!(
        geometry_present,
        "corrected temporal inference requires a completed fixed-cube receipt"
    );
    let displacement_rasters =
        temporal_product_displacement_rasters(&cfg.work_directory, days.len())?;
    crate::temporal_covariance_product::write_temporal_covariance_products(
        &cfg.work_directory,
        &displacement_rasters,
        days,
        &cfg.timeseries_options.temporal_uncertainty,
    )?;
    Ok(())
}

fn temporal_product_displacement_rasters(
    directory: &Path,
    acquisition_count: usize,
) -> Result<Vec<PathBuf>> {
    let persisted_count = acquisition_count
        .checked_sub(1)
        .context("temporal inference requires a gauge acquisition")?;
    Ok((0..persisted_count)
        .map(|date| directory.join(format!("displacement_{date:02}.tif")))
        .collect())
}

fn summarize_input_coverage(
    spatial: &SpatialProducts,
    excluded_bursts: &[ExcludedBurstProvenance],
) -> InputCoverageProvenance {
    let output_pixels = spatial.validity_mask.len();
    let valid_pixels = spatial.validity_mask.iter().filter(|&&valid| valid).count();
    let sum =
        |pick: fn(&BurstCoverageProvenance) -> usize| spatial.burst_coverage.iter().map(pick).sum();
    let total_tiles = sum(|burst| burst.total_tiles);
    let linked_tiles = sum(|burst| burst.linked_tiles);
    let nodata_tiles = sum(|burst| burst.nodata_tiles);
    let valid_fraction = if output_pixels == 0 {
        0.0
    } else {
        valid_pixels as f64 / output_pixels as f64
    };
    tracing::info!(
        stage = "input_coverage",
        total_tiles,
        linked_tiles,
        nodata_tiles,
        output_pixels,
        valid_pixels,
        valid_fraction,
        coverage_policy = INPUT_COVERAGE_POLICY_VERSION,
        "input coverage complete"
    );
    InputCoverageProvenance {
        policy_version: INPUT_COVERAGE_POLICY_VERSION.into(),
        total_tiles,
        linked_tiles,
        nodata_tiles,
        bursts: spatial.burst_coverage.clone(),
        output_pixels,
        valid_pixels,
        valid_fraction,
        excluded_bursts: excluded_bursts.to_vec(),
    }
}

impl SpatialProducts {
    /// Move the datum to `global` and re-fit velocity through the same front door, so
    /// every path that re-references produces a consistent time function. Re-referencing
    /// shifts every date's displacement, which shifts the temporal-fit residual too; the
    /// network misclosure is unaffected (it is computed upstream, from the inversion,
    /// before re-referencing).
    fn rereference_to(
        &mut self,
        global: (usize, usize),
        days: &[f64],
        cfg: &DisplacementWorkflow,
    ) -> Result<()> {
        reference_to_point(&mut self.disp_rad, global);
        if let Some(series) = self.disp_rad_uncorrected.as_mut() {
            reference_to_point(series, global);
        }
        // Re-fit through the same front door as the whole-frame path, so the
        // configured time-function model cannot reach one and not the other.
        let fit = fit_velocity(
            cfg,
            self.disp_rad.view(),
            days,
            Some(global),
            Some(self.validity_mask.view()),
            &self.velocity_model,
        )
        .context("velocity re-fit after re-referencing")?;
        self.vel_rad = fit.velocity;
        self.velocity_estimator = fit.estimator;
        self.velocity_sigma_rad = fit.sigma;
        self.velocity_diagnostics = fit.diagnostics;
        // Re-referencing shifts every date's displacement, which shifts the
        // temporal-fit residual too; the network misclosure is unaffected (it
        // is computed upstream, from the inversion, before re-referencing).
        self.timeseries_residual_rad = fit.residual_rms;
        self.velocity_terms = fit.terms;
        self.reference_point = Some(global);
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn apply_validity_mask(&mut self) {
        ndarray::Zip::from(&mut self.validity_mask)
            .and(&self.vel_rad)
            .for_each(|valid, &velocity| *valid &= (velocity as f32).is_finite());
        for epoch in self.disp_rad.axis_iter(Axis(0)) {
            ndarray::Zip::from(&mut self.validity_mask)
                .and(epoch)
                .for_each(|valid, &displacement| *valid &= (displacement as f32).is_finite());
        }
        // Pixels outside every STATIC granule carry NaN geometry. With atmospheric
        // corrections on, `1/up` NaNs their displacement and the rows above catch
        // them; a geometry-only run needs the intersection stated.
        if let Some(geometry) = self.corrections.los_geometry.as_ref() {
            ndarray::Zip::from(&mut self.validity_mask)
                .and(&geometry.up)
                .for_each(|valid, &up| *valid &= up.is_finite());
        }
        let mask = &self.validity_mask;
        mask3_f64(&mut self.disp_rad, mask);
        if let Some(series) = self.disp_rad_uncorrected.as_mut() {
            mask3_f64(series, mask);
        }
        mask2_f64(&mut self.vel_rad, mask);
        mask2_f64(&mut self.temporal_coherence, mask);
        if let Some(layer) = self.phase_linking_coherence.as_mut() {
            mask2_f64(layer, mask);
        }
        if let Some(layer) = self.phase_similarity.as_mut() {
            mask2_f64(layer, mask);
        }
        if let Some(layer) = self.crlb_sigma.as_mut() {
            mask3_f64(layer, mask);
        }
        if let Some(layer) = self.closure_phase.as_mut() {
            mask3_f64(layer, mask);
        }
        if let Some(layer) = self.posterior_variance_rad.as_mut() {
            mask3_f64(layer, mask);
        }
        if let Some(layer) = self.network_misclosure_rad.as_mut() {
            mask2_f64(layer, mask);
        }
        if let Some(layer) = self.timeseries_residual_rad.as_mut() {
            mask2_f64(layer, mask);
        }
        if let Some(layer) = self.velocity_sigma_rad.as_mut() {
            mask2_f64(layer, mask);
        }
        for junction in &mut self.junctions {
            mask2_f64(&mut junction.step_cycles, mask);
        }
        mask3_value(&mut self.cycle_steps.steps, mask, 0);
        mask2_value(&mut self.cycle_steps.step_count, mask, 0);
        if let Some(diagnostics) = self.velocity_diagnostics.as_mut() {
            mask2_value(&mut diagnostics.valid_date_count, mask, 0);
            mask2_value(&mut diagnostics.regression_rank, mask, 0);
            mask2_value(&mut diagnostics.regression_dof, mask, 0);
            mask2_value(
                &mut diagnostics.uncertainty_status,
                mask,
                VelocityUncertaintyStatus::Unavailable,
            );
            mask2_f64(&mut diagnostics.lag1_rho, mask);
            mask2_value(&mut diagnostics.correlation_pair_count, mask, 0);
            mask2_value(
                &mut diagnostics.cadence_status,
                mask,
                VelocityCadenceStatus::Unavailable,
            );
            mask2_value(&mut diagnostics.correlation_available, mask, false);
            mask2_f64(&mut diagnostics.diagnostic_inflation_factor, mask);
            mask2_f64(&mut diagnostics.diagnostic_effective_sample_size, mask);
        }
        let terms = &mut self.velocity_terms;
        for layer in terms
            .seasonal_amplitude_rad
            .iter_mut()
            .chain(terms.seasonal_phase_days.iter_mut())
            .chain(terms.step_magnitude_rad.iter_mut())
            .chain(terms.relaxation_amplitude_rad.iter_mut())
            .chain(terms.dem_error_m.iter_mut())
            .chain(terms.dem_error_sigma_m.iter_mut())
        {
            mask2_f64(layer, mask);
        }
        // Loop-closure QC stays on the analysed grid (#224). The gate is part
        // of this mask, so masking its layers would erase why a pixel was dropped.
        if let Some(layer) = self.corrections.ionosphere.as_mut() {
            mask3_f64(layer, mask);
        }
        if let Some(layer) = self.corrections.ionosphere_velocity_sigma.as_mut() {
            mask2_f64(layer, mask);
        }
        if let Some(layer) = self.corrections.troposphere.as_mut() {
            mask3_f64(layer, mask);
        }
        if let Some(layer) = self.corrections.solid_earth_tide.as_mut() {
            mask3_f64(layer, mask);
        }
        if let Some(geometry) = self.corrections.los_geometry.as_mut() {
            mask2_f64(&mut geometry.east, mask);
            mask2_f64(&mut geometry.north, mask);
            mask2_f64(&mut geometry.up, mask);
        }
        mask3_value(&mut self.unwrap_connected_components, mask, 0);
    }

    #[allow(clippy::too_many_lines)]
    fn trim(
        &mut self,
        target: BlockIndices,
        days: &[f64],
        cfg: &DisplacementWorkflow,
    ) -> Result<()> {
        // A halo reference is scientifically valid for analysis but cannot be
        // represented by a target-local coordinate. Re-reference to a coherent
        // target pixel before trimming so the emitted reference is always real.
        if self.reference_point.is_none_or(|(row, col)| {
            row < target.row_start
                || row >= target.row_stop
                || col < target.col_start
                || col >= target.col_stop
        }) {
            let target_coherence = self.temporal_coherence.slice(s![
                target.row_start..target.row_stop,
                target.col_start..target.col_stop
            ]);
            let target_validity = self.validity_mask.slice(s![
                target.row_start..target.row_stop,
                target.col_start..target.col_stop
            ]);
            let target_displacement = self.disp_rad.slice(s![
                ..,
                target.row_start..target.row_stop,
                target.col_start..target.col_stop
            ]);
            let target_components = self.unwrap_connected_components.slice(s![
                ..,
                target.row_start..target.row_stop,
                target.col_start..target.col_stop
            ]);
            let (local, selection) = select_valid_reference_point(
                &cfg.timeseries_options,
                EdgeHalo::of(
                    cfg,
                    (target.row_start, target.col_start),
                    self.temporal_coherence.dim(),
                ),
                target_coherence,
                target_validity,
                target_displacement,
                target_components,
            )
            .context(
                "bounded target has no displacement-valid pixel meeting the configured reference coherence threshold",
            )?;
            let global = (target.row_start + local.0, target.col_start + local.1);
            self.rereference_to(global, days, cfg)
                .context("bounded velocity re-fit after re-referencing")?;
            self.reference_selection = Some(selection);
        }
        self.disp_rad = trim3(&self.disp_rad, target);
        self.disp_rad_uncorrected = self
            .disp_rad_uncorrected
            .take()
            .map(|series| trim3(&series, target));
        self.vel_rad = trim2(&self.vel_rad, target);
        self.velocity_terms.seasonal_amplitude_rad = self
            .velocity_terms
            .seasonal_amplitude_rad
            .take()
            .map(|layer| trim2(&layer, target));
        self.velocity_terms.seasonal_phase_days = self
            .velocity_terms
            .seasonal_phase_days
            .take()
            .map(|layer| trim2(&layer, target));
        self.velocity_terms.step_magnitude_rad =
            std::mem::take(&mut self.velocity_terms.step_magnitude_rad)
                .iter()
                .map(|layer| trim2(layer, target))
                .collect();
        self.velocity_terms.relaxation_amplitude_rad =
            std::mem::take(&mut self.velocity_terms.relaxation_amplitude_rad)
                .iter()
                .map(|layer| trim2(layer, target))
                .collect();
        self.velocity_terms.dem_error_m = self
            .velocity_terms
            .dem_error_m
            .take()
            .map(|layer| trim2(&layer, target));
        self.velocity_terms.dem_error_sigma_m = self
            .velocity_terms
            .dem_error_sigma_m
            .take()
            .map(|layer| trim2(&layer, target));
        self.temporal_coherence = trim2(&self.temporal_coherence, target);
        self.validity_mask = trim2(&self.validity_mask, target);
        self.phase_linking_coherence = self
            .phase_linking_coherence
            .take()
            .map(|layer| trim2(&layer, target));
        self.phase_similarity = self
            .phase_similarity
            .take()
            .map(|layer| trim2(&layer, target));
        self.unwrap_interpolated_count = self
            .unwrap_interpolated_count
            .take()
            .map(|layer| trim2(&layer, target));
        self.crlb_sigma = self.crlb_sigma.take().map(|layer| trim3(&layer, target));
        self.closure_phase = self.closure_phase.take().map(|layer| trim3(&layer, target));
        self.posterior_variance_rad = self
            .posterior_variance_rad
            .take()
            .map(|layer| trim3(&layer, target));
        self.network_misclosure_rad = self
            .network_misclosure_rad
            .take()
            .map(|layer| trim2(&layer, target));
        self.timeseries_residual_rad = self
            .timeseries_residual_rad
            .take()
            .map(|layer| trim2(&layer, target));
        self.velocity_sigma_rad = self
            .velocity_sigma_rad
            .take()
            .map(|layer| trim2(&layer, target));
        if let Some(diagnostics) = self.velocity_diagnostics.as_mut() {
            diagnostics.valid_date_count = trim2(&diagnostics.valid_date_count, target);
            diagnostics.regression_rank = trim2(&diagnostics.regression_rank, target);
            diagnostics.regression_dof = trim2(&diagnostics.regression_dof, target);
            diagnostics.uncertainty_status = trim2(&diagnostics.uncertainty_status, target);
            diagnostics.lag1_rho = trim2(&diagnostics.lag1_rho, target);
            diagnostics.correlation_pair_count = trim2(&diagnostics.correlation_pair_count, target);
            diagnostics.cadence_status = trim2(&diagnostics.cadence_status, target);
            diagnostics.correlation_available = trim2(&diagnostics.correlation_available, target);
            diagnostics.diagnostic_inflation_factor =
                trim2(&diagnostics.diagnostic_inflation_factor, target);
            diagnostics.diagnostic_effective_sample_size =
                trim2(&diagnostics.diagnostic_effective_sample_size, target);
        }
        if let Some(qc) = self.loop_closure.as_mut() {
            qc.bad_loop_count = trim2(&qc.bad_loop_count, target);
            qc.evaluable_loop_count = trim2(&qc.evaluable_loop_count, target);
            qc.worst_residual_cycles = trim2(&qc.worst_residual_cycles, target);
            qc.masked_interferograms = trim3(&qc.masked_interferograms, target);
            if let Some(correction) = qc.correction.as_mut() {
                correction.status = trim2(&correction.status, target);
                correction.corrected_interferogram_count =
                    trim2(&correction.corrected_interferogram_count, target);
            }
        }
        for junction in &mut self.junctions {
            junction.step_cycles = trim2(&junction.step_cycles, target);
        }
        self.cycle_steps.steps = trim3(&self.cycle_steps.steps, target);
        self.cycle_steps.step_count = trim2(&self.cycle_steps.step_count, target);
        self.unwrap_connected_components = trim3(&self.unwrap_connected_components, target);
        if let Some(covariance) = self.production_covariance.as_mut() {
            covariance.trim(target);
        }
        trim_corrections(&mut self.corrections, target);
        self.reference_point = trim_reference(self.reference_point, target);
        self.geotransform =
            offset_geotransform(self.geotransform, target.row_start, target.col_start);
        Ok(())
    }
}

/// One burst's phase-linking products, carried until stitched onto the frame.
struct BurstLink {
    /// Linked phase history `(n_dates, out_rows, out_cols)`.
    pl: Array3<Cf64>,
    /// Temporal coherence `(out_rows, out_cols)`.
    temp_coh: Array2<f64>,
    ministack_lengths: Vec<usize>,
    ministack_temporal_coherence: Vec<Array2<f64>>,
    /// Distinct phase-linking coherence `(out_rows, out_cols)`, if enabled.
    phase_linking_coherence: Option<Array2<f64>>,
    /// Per-date CRLB σ `(n_dates, out_rows, out_cols)`, if enabled.
    crlb_sigma: Option<Array3<f64>>,
    /// Per-triplet closure phase (band-major), if enabled.
    closure_phase: Option<Array3<f64>>,
    validity_mask: Array2<bool>,
    coverage: BurstCoverageProvenance,
    /// Burst footprint on the output grid.
    geo: BurstGeo,
    /// Acquisition decimal-days for this burst's dates.
    days: Vec<f64>,
    /// Global output-grid origin used by captured replay IDs.
    covariance_output_origin: Option<(u64, u64)>,
    /// Native-grid PS mask, amplitude dispersion and mean, if PS is enabled.
    ps: Option<PsResult>,
}

struct CovarianceCaptureArtifact {
    writer: Option<CovarianceOperatorWriter>,
    scratch_path: PathBuf,
    metadata: CovarianceOperatorMetadata,
    disk_admission: CovarianceArtifactDiskAdmission,
    source_manifest_digest: [u8; 32],
    source_model_version_digest: [u8; 32],
    source_model_hash: [u8; 32],
    source_manifest: CslcCovarianceManifest,
    replay_tiles: Vec<CapturedReplayTile>,
    operator_block_byte_cap: u64,
    transaction: CovarianceArtifactTransaction,
}

struct CovarianceArtifactProjection {
    hdf5_bytes: u64,
    identity_index_peak_bytes: u64,
    operator_block_byte_cap: u64,
    plan: CovarianceOperatorPlan,
}

impl CovarianceCaptureArtifact {
    fn create(
        cfg: &DisplacementWorkflow,
        groups: &BTreeMap<String, Vec<usize>>,
        crop: Option<&BoundedPlan>,
    ) -> Result<Self> {
        std::fs::create_dir_all(&cfg.work_directory)?;
        let transaction = CovarianceArtifactTransaction::acquire(&cfg.work_directory)?;
        let scratch_path = cfg
            .work_directory
            .join("phase_covariance_operator.h5.scratch");
        recover_incomplete_covariance_operator(&scratch_path)
            .context("recovering prior covariance scratch artifact")?;
        let subdataset = cfg
            .input_options
            .subdataset
            .clone()
            .context("input_options.subdataset is required for covariance source capture")?;
        let source_manifest = CslcCovarianceManifest::capture(
            cfg.input_options.input_type,
            subdataset,
            &cfg.cslc_file_list,
        )?;
        let source_manifest_digest = source_manifest.digest();
        let source_model_version_digest = covariance_source_model_identity_digest(
            CSLC_COVARIANCE_SOURCE_PROVIDER,
            CSLC_COVARIANCE_SOURCE_PROVIDER_VERSION,
            CSLC_COVARIANCE_SOURCE_MODEL,
            CSLC_COVARIANCE_SOURCE_MODEL_VERSION,
        );
        let source_model_hash =
            *empirical_factor_config(&cfg.phase_linking.empirical_source_factor)?.config_digest();
        let projection = projected_covariance_artifact(
            cfg,
            groups,
            crop,
            source_manifest_digest,
            source_model_version_digest,
        )?;
        let disk_admission = preflight_covariance_artifact_disk_with_identity_index(
            &cfg.work_directory,
            projection.hdf5_bytes,
            projection.identity_index_peak_bytes,
        )?;
        let included_bursts = crop.map_or(groups.len(), |plan| {
            plan.windows
                .iter()
                .filter(|window| window.is_some())
                .count()
        });
        let metadata = CovarianceOperatorMetadata {
            producer_commit: option_env!("DOLPHIN_GIT_COMMIT").map(str::to_owned),
            normalized_config_digest: format!(
                "sha256:{}",
                hex_digest(sequential_replay_config_digest(&sequential_config(cfg)))
            ),
            kernel_digest: format!("sha256:{}", hex_digest(sequential_replay_kernel_digest())),
            source: SourceReplayIdentity {
                manifest_digest: Some(format!("sha256:{}", hex_digest(source_manifest_digest))),
                provider: Some(CSLC_COVARIANCE_SOURCE_PROVIDER.to_owned()),
                provider_version: Some(CSLC_COVARIANCE_SOURCE_PROVIDER_VERSION.to_owned()),
                model: Some(CSLC_COVARIANCE_SOURCE_MODEL.to_owned()),
                model_version: Some(CSLC_COVARIANCE_SOURCE_MODEL_VERSION.to_owned()),
                model_version_digest: Some(format!(
                    "sha256:{}",
                    hex_digest(source_model_version_digest)
                )),
                model_receipt_digest: Some(format!("sha256:{}", hex_digest(source_model_hash))),
            },
            replay_status: CovarianceReplayStatus::Replayable,
            stitched_status: match included_bursts {
                0 | 1 => StitchedCovarianceStatus::NotStitched,
                _ => StitchedCovarianceStatus::UnsupportedSeamCovariance,
            },
            ..CovarianceOperatorMetadata::default()
        };
        let writer = CovarianceOperatorWriter::create_with_identity_index_disk_cap(
            &scratch_path,
            &metadata,
            &projection.plan,
            projection.identity_index_peak_bytes,
        )
        .context("creating covariance operator scratch artifact")?;
        Ok(Self {
            writer: Some(writer),
            scratch_path,
            metadata,
            disk_admission,
            source_manifest_digest,
            source_model_version_digest,
            source_model_hash,
            source_manifest,
            replay_tiles: Vec::new(),
            operator_block_byte_cap: projection.operator_block_byte_cap,
            transaction,
        })
    }

    fn finish(
        mut self,
        masks: BTreeMap<String, Option<PreparedBurstMask>>,
    ) -> Result<ProductionCovarianceReplayContext> {
        self.source_manifest
            .verify_unchanged()
            .context("verifying immutable CSLC members before covariance finalization")?;
        let write_receipt = self
            .writer
            .take()
            .context("covariance operator writer was already finalized")?
            .finish()
            .context("finishing covariance operator HDF5")?;
        anyhow::ensure!(
            write_receipt.peak_identity_index_disk_bytes
                <= self.disk_admission.projected_identity_index_peak_bytes,
            "covariance identity-index peak exceeded its preflight projection"
        );
        self.source_manifest
            .verify_unchanged()
            .context("verifying immutable CSLC members before covariance commit")?;
        let operator_manifest: CovarianceArtifactManifest = finalize_covariance_artifact(
            &self.transaction,
            &self.scratch_path,
            &self.metadata,
            self.disk_admission,
            &write_receipt,
        )?;
        Ok(ProductionCovarianceReplayContext {
            source_manifest: self.source_manifest,
            operator_manifest,
            tiles: self.replay_tiles,
            masks,
            operator_block_byte_cap: self.operator_block_byte_cap,
        })
    }
}

struct TileCovarianceCapture<'a> {
    burst_id: String,
    source_origin: (usize, usize),
    source_manifest_digest: [u8; 32],
    source_model_version_digest: [u8; 32],
    member_indices: Vec<usize>,
    processed_shape: (usize, usize),
    source_resolver: Option<CslcCovarianceSourceResolver<'a>>,
    replay_tiles: &'a mut Vec<CapturedReplayTile>,
    sink: &'a mut dyn CovarianceBlockSink,
}

trait CovarianceBlockSink {
    fn write_block(&mut self, block: CovarianceOperatorBlock) -> Result<(), &'static str>;
}

impl CovarianceBlockSink for CovarianceOperatorWriter {
    fn write_block(&mut self, block: CovarianceOperatorBlock) -> Result<(), &'static str> {
        CovarianceOperatorWriter::write_block(self, &block)
            .map_err(|_| "writing covariance operator block")
    }
}

#[cfg(test)]
impl CovarianceBlockSink for Vec<CovarianceOperatorBlock> {
    fn write_block(&mut self, block: CovarianceOperatorBlock) -> Result<(), &'static str> {
        self.push(block);
        Ok(())
    }
}

impl TileCovarianceCapture<'_> {
    fn request(
        &mut self,
        plan: &TilePlan,
        strides: dolphin_core::Strides,
        native_validity: Option<ArrayView2<'_, bool>>,
    ) -> Result<SequentialCovarianceCaptureRequest> {
        let grids = covariance_tile_plan(self.source_origin, plan, strides)?;
        let request = SequentialCovarianceCaptureRequest {
            burst_id: self.burst_id.clone(),
            source_manifest_digest: self.source_manifest_digest,
            source_model_version_digest: self.source_model_version_digest,
            native_grid: grids.native_grid,
            output_grid: grids.output_grid,
            owned_output_grid: grids.owned_output_grid,
            branch_tolerance: COVARIANCE_BRANCH_TOLERANCE,
        };
        if let Some(resolver) = self.source_resolver.as_mut() {
            resolver.set_tile_grid(request.native_grid);
        }
        let native_shape = (plan.read.height(), plan.read.width());
        self.replay_tiles.push(CapturedReplayTile {
            request: request.clone(),
            member_indices: self.member_indices.clone(),
            processed_origin: self.source_origin,
            processed_shape: self.processed_shape,
            native_validity: native_validity.map_or_else(
                || Array2::from_elem(native_shape, true),
                |mask| mask.to_owned(),
            ),
            num_real_dates: self.member_indices.len(),
        });
        Ok(request)
    }
}

fn covariance_tile_plan(
    source_origin: (usize, usize),
    plan: &TilePlan,
    strides: dolphin_core::Strides,
) -> Result<dolphin_io::CovarianceTilePlan> {
    let native_row = source_origin
        .0
        .checked_add(plan.read.row_start)
        .context("covariance native row origin overflow")?;
    let native_col = source_origin
        .1
        .checked_add(plan.read.col_start)
        .context("covariance native column origin overflow")?;
    anyhow::ensure!(
        native_row % strides.y == 0 && native_col % strides.x == 0,
        "covariance bounded/tiled source origin is not on the output stride lattice"
    );
    let output_shape = strides.out_shape((plan.read.height(), plan.read.width()));
    let output_row = native_row / strides.y;
    let output_col = native_col / strides.x;
    Ok(dolphin_io::CovarianceTilePlan {
        native_grid: covariance_grid(
            (native_row, native_col),
            (plan.read.height(), plan.read.width()),
            (1, 1),
        )?,
        output_grid: covariance_grid(
            (output_row, output_col),
            output_shape,
            (strides.y, strides.x),
        )?,
        owned_output_grid: covariance_grid(
            (
                output_row
                    .checked_add(plan.local_row0)
                    .context("covariance owned output row overflow")?,
                output_col
                    .checked_add(plan.local_col0)
                    .context("covariance owned output column overflow")?,
            ),
            (plan.out.height(), plan.out.width()),
            (strides.y, strides.x),
        )?,
    })
}

fn covariance_grid(
    origin: (usize, usize),
    shape: (usize, usize),
    strides: (usize, usize),
) -> Result<CovarianceOperatorGrid> {
    Ok(CovarianceOperatorGrid {
        row_start: u64::try_from(origin.0).context("covariance grid row origin exceeds u64")?,
        col_start: u64::try_from(origin.1).context("covariance grid column origin exceeds u64")?,
        rows: u32::try_from(shape.0).context("covariance grid rows exceed u32")?,
        cols: u32::try_from(shape.1).context("covariance grid columns exceed u32")?,
        stride_y: u32::try_from(strides.0).context("covariance grid row stride exceeds u32")?,
        stride_x: u32::try_from(strides.1).context("covariance grid column stride exceeds u32")?,
    })
}

#[allow(clippy::too_many_lines)]
fn projected_covariance_artifact(
    cfg: &DisplacementWorkflow,
    groups: &BTreeMap<String, Vec<usize>>,
    crop: Option<&BoundedPlan>,
    source_manifest_digest: [u8; 32],
    source_model_version_digest: [u8; 32],
) -> Result<CovarianceArtifactProjection> {
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to size the covariance artifact")?;
    let strides = cfg.output_options.strides;
    let support_rows = (cfg.phase_linking.half_window.y as u128)
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .context("covariance support row count overflow")?;
    let support_cols = (cfg.phase_linking.half_window.x as u128)
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .context("covariance support column count overflow")?;
    let support_slots = support_rows
        .checked_mul(support_cols)
        .context("covariance support area overflow")?;
    let support_bytes = support_slots.div_ceil(8);
    let max_phase_components =
        cfg.phase_linking
            .ministack_size
            .checked_add(cfg.phase_linking.max_num_compressed)
            .context("covariance phase-component count overflow")? as u128;
    let mut projected = 16_u128 * 1024 * 1024;
    let mut identity_records = 0_u128;
    let mut operator_block_byte_cap = 0_u128;
    let mut burst_plans = Vec::new();
    for (burst_index, (burst_id, indices)) in groups.iter().enumerate() {
        let Some(&first_index) = indices.first() else {
            continue;
        };
        let bounded = crop.and_then(|plan| plan.windows[burst_index]);
        if crop.is_some() && bounded.is_none() {
            continue;
        }
        let source = burst_source_window(&cfg.cslc_file_list[first_index], subdataset, bounded)?;
        let shape = (source.height(), source.width());
        let window_rows = cfg
            .phase_linking
            .half_window
            .y
            .checked_mul(2)
            .and_then(|value| value.checked_add(1))
            .context("covariance Rect row window overflow")?;
        let window_cols = cfg
            .phase_linking
            .half_window
            .x
            .checked_mul(2)
            .and_then(|value| value.checked_add(1))
            .context("covariance Rect column window overflow")?;
        anyhow::ensure!(
            window_rows <= shape.0 && window_cols <= shape.1,
            "covariance Rect support exceeds the bounded source grid"
        );
        let sequential_plan =
            crate::sequential::planner_for(indices.len(), &sequential_config(cfg))
                .and_then(|planner| planner.plan(cfg.phase_linking.ministack_size))
                .map_err(anyhow::Error::msg)?;
        let depth = sequential_plan.len();
        let source_dates_by_generation = sequential_plan
            .iter()
            .map(|block| {
                let stop = block
                    .real_start
                    .checked_add(block.num_real)
                    .context("covariance generation date range overflow")?;
                (block.real_start..stop)
                    .map(|date| {
                        u32::try_from(date).context("covariance generation date exceeds u32")
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let (block_rows, block_cols) = cfg.worker_settings.block_shape;
        let out_block = (
            (block_rows / strides.y).max(1),
            (block_cols / strides.x).max(1),
        );
        let tiles = plan_tiles(
            shape,
            strides,
            cfg.phase_linking.half_window,
            depth,
            out_block,
        );
        let mut planned_tiles = Vec::with_capacity(tiles.len());
        for tile in tiles {
            let native_area = tile.read.height() as u128 * tile.read.width() as u128;
            let output_shape = strides.out_shape((tile.read.height(), tile.read.width()));
            let output_area = output_shape.0 as u128 * output_shape.1 as u128;
            let native_payload = native_area
                .checked_mul(16 + 16 + 8 + 8 + 32 + 32 + 8 + 4 + 2)
                .and_then(|bytes| bytes.checked_add(native_area.div_ceil(8)))
                .context("covariance native payload projection overflow")?;
            let phase_bytes = max_phase_components
                .checked_mul(8)
                .context("covariance phase payload projection overflow")?;
            let output_payload = output_area
                .checked_mul(8 + 8 + 8 + 2 + phase_bytes + support_bytes)
                .context("covariance output payload projection overflow")?;
            let numeric_payload = native_payload
                .checked_add(output_payload)
                .context("covariance block payload projection overflow")?;
            let projected_block = numeric_payload
                .checked_mul(2)
                .and_then(|bytes| bytes.checked_add(256 * 1024))
                .context("covariance HDF5 block projection overflow")?;
            operator_block_byte_cap = operator_block_byte_cap.max(projected_block);
            projected = projected
                .checked_add(
                    (depth as u128)
                        .checked_mul(projected_block)
                        .context("covariance artifact projection overflow")?,
                )
                .context("covariance artifact projection overflow")?;
            let identities_per_block = native_area
                .checked_mul(2)
                .and_then(|records| records.checked_add(output_area))
                .context("covariance identity record projection overflow")?;
            identity_records = identity_records
                .checked_add(
                    (depth as u128)
                        .checked_mul(identities_per_block)
                        .context("covariance identity projection overflow")?,
                )
                .context("covariance identity projection overflow")?;
            planned_tiles.push(covariance_tile_plan(
                (source.row_start, source.col_start),
                &tile,
                strides,
            )?);
        }
        burst_plans.push(CovarianceBurstPlan {
            burst_id: burst_id.clone(),
            source_dates_by_generation,
            tiles: planned_tiles,
        });
    }
    let identity_records =
        u64::try_from(identity_records).context("covariance identity projection exceeds u64")?;
    Ok(CovarianceArtifactProjection {
        hdf5_bytes: u64::try_from(projected)
            .context("covariance artifact projection exceeds u64")?,
        identity_index_peak_bytes: covariance_identity_index_peak_bytes(identity_records)
            .context("projecting covariance identity-index peak")?,
        operator_block_byte_cap: u64::try_from(operator_block_byte_cap)
            .context("covariance operator block projection exceeds u64")?,
        plan: CovarianceOperatorPlan {
            source_manifest_digest,
            source_model_version_digest,
            bursts: burst_plans,
        },
    })
}

fn hex_digest(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Phase-link a single burst from the CSLC files at `idxs` in `cfg.cslc_file_list`.
///
/// Block-tiled: the burst is read and phase-linked one tile at a time (see
/// [`crate::tiling`]) so peak memory is bounded by a tile (block + halo) and its
/// `N×N` coherence cube, never the whole stack. The result is bit-identical to a
/// whole-burst run.
#[allow(clippy::too_many_arguments)]
fn link_one_burst(
    cfg: &DisplacementWorkflow,
    idxs: &[usize],
    burst_id: &str,
    burst_index: usize,
    engine: &ComputeEngine,
    bounded: Option<BurstWindow>,
    mask: Option<&PreparedBurstMask>,
    covariance: Option<&mut CovarianceCaptureArtifact>,
) -> Result<BurstLink> {
    let files = burst_files(cfg, idxs);
    let days = acquisition_days(cfg, &files)?;
    let subdataset = cfg
        .input_options
        .subdataset
        .clone()
        .context("input_options.subdataset is required to read CSLC HDF5")?;
    let source = burst_source_window(&files[0], &subdataset, bounded)?;
    let tile_capture = match covariance {
        Some(artifact) => {
            let initial_grid = CovarianceOperatorGrid {
                row_start: source.row_start as u64,
                col_start: source.col_start as u64,
                rows: u32::try_from(source.height()).context("source rows exceed u32")?,
                cols: u32::try_from(source.width()).context("source columns exceed u32")?,
                stride_y: 1,
                stride_x: 1,
            };
            let source_resolver = artifact.source_manifest.resolver(
                idxs,
                burst_id,
                (source.row_start, source.col_start),
                (source.height(), source.width()),
                initial_grid,
                &cfg.phase_linking.empirical_source_factor,
                artifact.source_model_version_digest,
                mask.map(|value| value as &dyn CslcCovarianceValidityReader),
            )?;
            anyhow::ensure!(
                source_resolver.source_identity().source_model_hash == artifact.source_model_hash,
                "covariance source-factor receipt changed after artifact creation"
            );
            Some(TileCovarianceCapture {
                burst_id: burst_id.to_owned(),
                source_origin: (source.row_start, source.col_start),
                source_manifest_digest: artifact.source_manifest_digest,
                source_model_version_digest: artifact.source_model_version_digest,
                member_indices: idxs.to_vec(),
                processed_shape: (source.height(), source.width()),
                source_resolver: Some(source_resolver),
                replay_tiles: &mut artifact.replay_tiles,
                sink: artifact
                    .writer
                    .as_mut()
                    .expect("unfinished covariance writer"),
            })
        }
        None => None,
    };
    let tiled = phase_link_tiled_impl(
        cfg,
        (source.height(), source.width()),
        files.len(),
        engine,
        |block| {
            read_linking_tile(
                cfg,
                &files,
                &subdataset,
                offset_block(block, source.row_start, source.col_start),
            )
        },
        |block| {
            mask.as_ref()
                .map_or(Ok(None), |mask| mask.reader.read(block).map(Some))
        },
        tile_capture,
    )
    .with_context(|| format!("burst ordinal {burst_index} phase linking failed"))?;
    let mut link = burst_link(
        cfg,
        tiled.output,
        days,
        &files[0],
        (source.row_start, source.col_start),
    )?;
    link.validity_mask = tiled.validity_mask;
    link.coverage = BurstCoverageProvenance {
        burst_index,
        acquisition_count: files.len(),
        total_tiles: tiled.total_tiles,
        linked_tiles: tiled.linked_tiles,
        nodata_tiles: tiled.nodata_tiles,
    };
    Ok(link)
}

struct TiledPhaseLinkOutput {
    output: SequentialOutput,
    validity_mask: Array2<bool>,
    total_tiles: usize,
    linked_tiles: usize,
    nodata_tiles: usize,
}

struct TiledPhaseLinkStats {
    acquisition_has_finite: Vec<bool>,
    total_tiles: usize,
    linked_tiles: usize,
    nodata_tiles: usize,
    read_s: f64,
    compute_s: f64,
}

impl TiledPhaseLinkStats {
    fn finish(self, acc: TiledOutput) -> Result<TiledPhaseLinkOutput> {
        let globally_empty: Vec<usize> = self
            .acquisition_has_finite
            .iter()
            .enumerate()
            .filter_map(|(ordinal, &seen)| (!seen).then_some(ordinal))
            .collect();
        if !globally_empty.is_empty() {
            return Err(PhaseLinkError::GloballyAllNonfinite {
                ordinals: globally_empty,
            }
            .into());
        }
        anyhow::ensure!(
            self.linked_tiles > 0,
            "burst has no tile with complete temporal support"
        );
        tracing::info!(
            stage = "pl_breakdown",
            read_s = self.read_s,
            compute_s = self.compute_s,
            total_tiles = self.total_tiles,
            linked_tiles = self.linked_tiles,
            nodata_tiles = self.nodata_tiles,
            coverage_policy = INPUT_COVERAGE_POLICY_VERSION,
            "stage complete"
        );
        let validity_mask = acc.validity_mask.clone();
        Ok(TiledPhaseLinkOutput {
            output: acc.into_output(),
            validity_mask,
            total_tiles: self.total_tiles,
            linked_tiles: self.linked_tiles,
            nodata_tiles: self.nodata_tiles,
        })
    }
}

/// Phase-link a burst tile-by-tile, assembling the per-tile sequential outputs
/// into the whole-burst [`SequentialOutput`]. `read_tile` fetches one tile's
/// input (block + halo) across all epochs as `Cf64`; tiling guarantees each
/// output pixel sees the same window it would in a whole-burst run, so the
/// assembled result is bit-identical.
#[cfg(test)]
fn phase_link_tiled(
    cfg: &DisplacementWorkflow,
    full_shape: (usize, usize),
    nslc: usize,
    engine: &ComputeEngine,
    read_tile: impl Fn(BlockIndices) -> Result<Array3<Cf64>>,
    read_mask: impl Fn(BlockIndices) -> Result<Option<Array2<bool>>>,
) -> Result<TiledPhaseLinkOutput> {
    phase_link_tiled_impl(cfg, full_shape, nslc, engine, read_tile, read_mask, None)
}

#[allow(clippy::too_many_lines)]
fn phase_link_tiled_impl(
    cfg: &DisplacementWorkflow,
    full_shape: (usize, usize),
    nslc: usize,
    engine: &ComputeEngine,
    read_tile: impl Fn(BlockIndices) -> Result<Array3<Cf64>>,
    read_mask: impl Fn(BlockIndices) -> Result<Option<Array2<bool>>>,
    mut covariance: Option<TileCovarianceCapture<'_>>,
) -> Result<TiledPhaseLinkOutput> {
    let strides = cfg.output_options.strides;
    let half = cfg.phase_linking.half_window;
    let (bh, bw) = cfg.worker_settings.block_shape;
    let out_block = ((bh / strides.y).max(1), (bw / strides.x).max(1));
    // A written pixel's data dependency cone spans `num_ministacks` half-windows
    // (each ministack's carried compressed SLC is itself window-based); the halo
    // must cover that or interior seams corrupt. div_ceil is an exact upper bound
    // on the planner's ministack count.
    let depth = nslc.div_ceil(cfg.phase_linking.ministack_size.max(1));
    let mut acc = TiledOutput::new(
        nslc,
        full_shape,
        strides,
        cfg.phase_linking.write_crlb,
        cfg.phase_linking.calc_average_coh,
        cfg.ps_options.enabled,
    );
    let plans = plan_tiles(full_shape, strides, half, depth, out_block);
    let tile_count = plans.len();
    let mut stats = TiledPhaseLinkStats {
        acquisition_has_finite: vec![false; nslc],
        total_tiles: tile_count,
        linked_tiles: 0,
        nodata_tiles: 0,
        read_s: 0.0,
        compute_s: 0.0,
    };
    let base_cfg = sequential_config(cfg);
    for (tile_offset, plan) in plans.into_iter().enumerate() {
        let tile_index = tile_offset + 1;
        let (rss_kib, peak_rss_kib) = memory_kib();
        tracing::debug!(
            stage = "phase_linking_tile",
            event = "start",
            tile_index,
            tile_count,
            nslc,
            input_rows = plan.read.height(),
            input_cols = plan.read.width(),
            output_rows = plan.out.height(),
            output_cols = plan.out.width(),
            stride_y = strides.y,
            stride_x = strides.x,
            phase_linking_coherence = cfg.phase_linking.calc_average_coh,
            rss_kib,
            peak_rss_kib,
            "phase-linking tile start"
        );
        let t_read = Instant::now();
        let stack = read_tile(plan.read)?;
        let tile_mask = read_mask(plan.read)?;
        stats.read_s += t_read.elapsed().as_secs_f64();
        let all_masked = tile_mask
            .as_ref()
            .is_some_and(|mask| !mask.iter().any(|valid| *valid));
        let missing = record_finite_acquisitions(
            primary_channel(cfg, stack.view()),
            &mut stats.acquisition_has_finite,
        );
        let (rss_kib, peak_rss_kib) = memory_kib();
        tracing::debug!(
            stage = "phase_linking_tile",
            event = "read_complete",
            tile_index,
            tile_count,
            rss_kib,
            peak_rss_kib,
            "phase-linking tile read complete"
        );
        if !(missing.is_empty() || all_masked && covariance.is_some()) {
            anyhow::ensure!(
                covariance.is_none(),
                "covariance operator capture requires finite source data for every acquisition in every owned tile; missing ordinals {missing:?}"
            );
            stats.nodata_tiles += 1;
            acc.place_nodata(&plan);
            continue;
        }
        if all_masked && covariance.is_none() {
            stats.nodata_tiles += 1;
            acc.place_nodata(&plan);
            continue;
        }
        let t_pl = Instant::now();
        let valid_mask = tile_mask.as_ref().map(Array2::view);
        let seq_cfg = base_cfg.placed(nodata_border(
            cfg,
            (
                plan.out.row_start - plan.local_row0,
                plan.out.col_start - plan.local_col0,
            ),
            full_shape,
        ));
        let out = match covariance.as_mut() {
            Some(capture) => {
                let request = capture.request(&plan, cfg.output_options.strides, valid_mask)?;
                match (valid_mask, capture.source_resolver.as_mut()) {
                    (Some(mask), Some(resolver)) => {
                        run_sequential_masked_with_covariance_capture_and_source_factors(
                            stack.view(),
                            mask,
                            seq_cfg,
                            engine,
                            &request,
                            resolver,
                            |block| capture.sink.write_block(block),
                        )
                    }
                    (None, Some(resolver)) => {
                        run_sequential_with_covariance_capture_and_source_factors(
                            stack.view(),
                            seq_cfg,
                            engine,
                            &request,
                            resolver,
                            |block| capture.sink.write_block(block),
                        )
                    }
                    (Some(mask), None) => run_sequential_masked_with_covariance_capture(
                        stack.view(),
                        mask,
                        seq_cfg,
                        engine,
                        &request,
                        |block| capture.sink.write_block(block),
                    ),
                    (None, None) => run_sequential_with_covariance_capture(
                        stack.view(),
                        seq_cfg,
                        engine,
                        &request,
                        |block| capture.sink.write_block(block),
                    ),
                }
                .map_err(|error| anyhow::anyhow!(error))?
            }
            None => phase_link(cfg, seq_cfg, stack.view(), engine, valid_mask)?,
        };
        stats.compute_s += t_pl.elapsed().as_secs_f64();
        let (rss_kib, peak_rss_kib) = memory_kib();
        tracing::debug!(
            stage = "phase_linking_tile",
            event = "compute_complete",
            tile_index,
            tile_count,
            rss_kib,
            peak_rss_kib,
            "phase-linking tile compute complete"
        );
        acc.place(&plan, &out)?;
        stats.linked_tiles += 1;
        let (rss_kib, peak_rss_kib) = memory_kib();
        tracing::debug!(
            stage = "phase_linking_tile",
            event = "complete",
            tile_index,
            tile_count,
            rss_kib,
            peak_rss_kib,
            "phase-linking tile complete"
        );
    }
    // Sub-breakdown of the `phase_linking` stage: windowed CSLC read vs the
    // covariance+estimator compute, summed across tiles (wall, not exclusive CPU).
    stats.finish(acc)
}

fn record_finite_acquisitions(stack: ArrayView3<Cf64>, seen: &mut [bool]) -> Vec<usize> {
    let missing = all_non_finite_acquisition_indices(stack);
    let mut locally_finite = vec![true; seen.len()];
    for &ordinal in &missing {
        locally_finite[ordinal] = false;
    }
    for (global, local) in seen.iter_mut().zip(locally_finite) {
        *global |= local;
    }
    missing
}

/// Polarimetric options the workflow can honour.
fn validate_polarimetry(cfg: &DisplacementWorkflow) -> Result<()> {
    let polarimetry = &cfg.polarimetry;
    if polarimetry.channels.is_empty() {
        return Ok(());
    }
    anyhow::ensure!(
        polarimetry.max_iterations > 0,
        "polarimetry.max_iterations must be at least 1"
    );
    anyhow::ensure!(
        !cfg.phase_linking.write_covariance_operator,
        "polarimetry.channels cannot be combined with phase_linking.write_covariance_operator: \
         the covariance source replay reads a single channel"
    );
    anyhow::ensure!(
        cfg.phase_linking.shp_method == dolphin_core::config::ShpMethod::Rect,
        "polarimetry.channels requires phase_linking.shp_method = rect"
    );
    let primary = cfg
        .input_options
        .subdataset
        .as_deref()
        .and_then(|s| s.rsplit('/').next())
        .unwrap_or_default();
    let mut seen = std::collections::BTreeSet::from([primary]);
    for channel in &polarimetry.channels {
        anyhow::ensure!(
            seen.insert(channel.as_str()),
            "polarimetry.channels repeats {channel} (or the input_options.subdataset channel)"
        );
    }
    Ok(())
}

/// The phase-linking input of one tile: the configured channel, or, with
/// `polarimetry.channels`, every channel stacked channel-major along the date
/// axis (`(channels · nslc, h, w)`, co-pol first) for [`phase_link`] to split.
fn read_linking_tile(
    cfg: &DisplacementWorkflow,
    files: &[PathBuf],
    subdataset: &str,
    block: BlockIndices,
) -> Result<Array3<Cf64>> {
    let input_type = cfg.input_options.input_type;
    let mut channels = vec![read_burst_tile(input_type, files, subdataset, block)?];
    for channel in &cfg.polarimetry.channels {
        let dataset = channel_subdataset(subdataset, channel)?;
        channels.push(
            read_burst_tile(input_type, files, &dataset, block)
                .with_context(|| format!("reading polarimetric channel {dataset}"))?,
        );
    }
    match channels.len() {
        1 => Ok(channels.remove(0)),
        _ => {
            let views: Vec<ArrayView3<Cf64>> = channels.iter().map(Array3::view).collect();
            Ok(ndarray::concatenate(Axis(0), &views)?)
        }
    }
}

/// Number of channels [`read_linking_tile`] stacks.
fn channel_count(cfg: &DisplacementWorkflow) -> usize {
    1 + cfg.polarimetry.channels.len()
}

/// The co-pol (first) channel of a [`read_linking_tile`] stack.
fn primary_channel<'a>(
    cfg: &DisplacementWorkflow,
    stack: ArrayView3<'a, Cf64>,
) -> ArrayView3<'a, Cf64> {
    let nslc = stack.dim().0 / channel_count(cfg);
    stack.slice_move(s![..nslc, .., ..])
}

/// `subdataset` with its last path component replaced by `channel`
/// (`/data/VV` + `VH` → `/data/VH`).
pub(crate) fn channel_subdataset(subdataset: &str, channel: &str) -> Result<String> {
    let (group, _) = subdataset
        .rsplit_once('/')
        .with_context(|| format!("subdataset {subdataset} has no group to find {channel} in"))?;
    Ok(format!("{group}/{channel}"))
}

/// Read one tile's input (`block`, including halo) across all `files` epochs as a
/// `(nslc, h, w)` `Cf64` stack. Each epoch is read as a `Cf32` window and upcast
/// in place — the global `Cf32→Cf64` doubling of the whole-burst load is gone;
/// only one tile (plus one transient `Cf32` window) is ever resident.
pub(crate) fn read_burst_tile(
    input_type: InputType,
    files: &[std::path::PathBuf],
    subdataset: &str,
    block: BlockIndices,
) -> Result<Array3<Cf64>> {
    let reader = match input_type {
        InputType::OperaCslc | InputType::L1Cslc => read_cslc_window,
        InputType::NisarGslc | InputType::L1Nisar => read_nisar_window,
    };
    let mut tile = Array3::<Cf64>::zeros((files.len(), block.height(), block.width()));
    for (k, path) in files.iter().enumerate() {
        let window = reader(path, subdataset, block)?;
        upcast_into(tile.index_axis_mut(Axis(0), k), window.view());
    }
    Ok(tile)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BurstMaskState {
    path: PathBuf,
    semantic_fingerprint: [u8; 32],
    file_fingerprint: [u8; 32],
    effective_dataset_fingerprint: [u8; 32],
}

pub(crate) struct PreparedBurstMask {
    path: PathBuf,
    semantic_fingerprint: [u8; 32],
    reader: BurstMaskReader,
    canonical_reader: BurstMaskReader,
}

impl CslcCovarianceValidityReader for PreparedBurstMask {
    fn read_validity(
        &self,
        block: BlockIndices,
    ) -> std::result::Result<Array2<bool>, crate::sequential_covariance::SequentialReplayError>
    {
        self.canonical_reader.read(block).map_err(|_| {
            crate::sequential_covariance::SequentialReplayError::Provider(
                crate::sequential_covariance::ReplayStatus::SourceUnavailable,
                "reading canonical source-factor validity failed",
            )
        })
    }
}

struct PreparedUpdateMask {
    prepared: Option<PreparedBurstMask>,
    state: Option<BurstMaskState>,
}

impl PreparedBurstMask {
    fn resumable_state(&self) -> Result<BurstMaskState> {
        let file = capture_mask_file(&self.path)?;
        Ok(BurstMaskState {
            path: file.path,
            semantic_fingerprint: self.semantic_fingerprint,
            file_fingerprint: file.fingerprint,
            effective_dataset_fingerprint: file.effective_dataset_fingerprint,
        })
    }
}

struct BurstMaskReader {
    path: PathBuf,
    geotransform: [f64; 6],
    epsg: u32,
    shape: (usize, usize),
}

impl BurstMaskReader {
    fn read(&self, block: BlockIndices) -> Result<Array2<bool>> {
        anyhow::ensure!(
            block.row_start <= block.row_stop
                && block.col_start <= block.col_stop
                && block.row_stop <= self.shape.0
                && block.col_stop <= self.shape.1,
            "layover/shadow mask '{}' read window exceeds the processed burst grid",
            self.path.display()
        );
        let target_geotransform =
            offset_geotransform(self.geotransform, block.row_start, block.col_start);
        let values = read_aligned_raster_window::<f64>(
            &self.path,
            target_geotransform,
            self.epsg,
            (block.height(), block.width()),
        )
        .with_context(|| format!("reading layover/shadow mask '{}'", self.path.display()))?;
        Ok(values.mapv(|value| value.is_finite() && value != 0.0))
    }

    fn full_block(&self) -> BlockIndices {
        BlockIndices {
            row_start: 0,
            row_stop: self.shape.0,
            col_start: 0,
            col_stop: self.shape.1,
        }
    }
}

fn preflight_burst_mask(
    cfg: &DisplacementWorkflow,
    first_cslc: &Path,
    mask_path: Option<&Path>,
    source: BlockIndices,
) -> Result<Option<PreparedBurstMask>> {
    let Some(path) = mask_path else {
        return Ok(None);
    };
    ensure_gtiff_mask(path)?;
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to align a layover/shadow mask")?;
    let source_geo = match cfg.input_options.input_type {
        InputType::OperaCslc | InputType::L1Cslc => read_geotransform(first_cslc, subdataset),
        InputType::NisarGslc | InputType::L1Nisar => {
            read_nisar_geotransform(first_cslc, subdataset)
        }
    }
    .context("reading source georeference for layover/shadow mask alignment")?;
    anyhow::ensure!(
        source_geo.epsg != 0,
        "layover/shadow mask '{}' requires a sourced CSLC EPSG",
        path.display()
    );
    let reader = BurstMaskReader {
        path: path.to_path_buf(),
        geotransform: offset_geotransform(
            source_geo.geotransform,
            source.row_start,
            source.col_start,
        ),
        epsg: source_geo.epsg,
        shape: (source.height(), source.width()),
    };
    let canonical_shape = read_cslc_shape(first_cslc, subdataset)
        .context("reading canonical CSLC grid for source-factor validity")?;
    let canonical_reader = BurstMaskReader {
        path: path.to_path_buf(),
        geotransform: source_geo.geotransform,
        epsg: source_geo.epsg,
        shape: canonical_shape,
    };
    let strides = cfg.output_options.strides;
    anyhow::ensure!(
        strides.y > 0 && strides.x > 0,
        "output_options.strides must be positive"
    );
    let looked_extent = (
        reader.shape.0 / strides.y * strides.y,
        reader.shape.1 / strides.x * strides.x,
    );
    let semantic_fingerprint = preflight_mask_semantics(&reader, looked_extent)?;
    Ok(Some(PreparedBurstMask {
        path: path.to_path_buf(),
        semantic_fingerprint,
        reader,
        canonical_reader,
    }))
}

fn preflight_mask_semantics(
    reader: &BurstMaskReader,
    looked_extent: (usize, usize),
) -> Result<[u8; 32]> {
    anyhow::ensure!(
        looked_extent.0 <= reader.shape.0 && looked_extent.1 <= reader.shape.1,
        "layover/shadow mask '{}' effective grid exceeds the processed burst grid",
        reader.path.display()
    );
    let mut hasher = Sha256::new();
    hasher.update(b"dolphinRust:layover-shadow-validity:v2\0");
    hasher.update(reader.epsg.to_le_bytes());
    for value in reader.geotransform {
        hasher.update(value.to_bits().to_le_bytes());
    }
    hasher.update((reader.shape.0 as u64).to_le_bytes());
    hasher.update((reader.shape.1 as u64).to_le_bytes());
    hasher.update((looked_extent.0 as u64).to_le_bytes());
    hasher.update((looked_extent.1 as u64).to_le_bytes());
    let mut any_valid = false;
    let mut row_bytes = Vec::with_capacity(reader.shape.1);
    for row_start in (0..reader.shape.0).step_by(MASK_PREFLIGHT_STRIPE_ROWS) {
        let stripe = reader.read(BlockIndices {
            row_start,
            row_stop: (row_start + MASK_PREFLIGHT_STRIPE_ROWS).min(reader.shape.0),
            col_start: 0,
            col_stop: reader.shape.1,
        })?;
        for (local_row, row) in stripe.rows().into_iter().enumerate() {
            row_bytes.clear();
            row_bytes.extend(row.iter().map(|&valid| u8::from(valid)));
            if row_start + local_row < looked_extent.0 {
                any_valid |= row_bytes[..looked_extent.1].iter().any(|&valid| valid != 0);
            }
            hasher.update(&row_bytes);
        }
    }
    anyhow::ensure!(
        any_valid,
        "layover/shadow mask '{}' has no valid pixel in the processed burst window",
        reader.path.display()
    );
    Ok(hasher.finalize().into())
}

fn preflight_included_burst_masks(
    cfg: &DisplacementWorkflow,
    groups: &BTreeMap<String, Vec<usize>>,
    masks: &BTreeMap<String, Option<PathBuf>>,
    crop: Option<&BoundedPlan>,
) -> Result<BTreeMap<String, Option<PreparedBurstMask>>> {
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to align a layover/shadow mask")?;
    groups
        .iter()
        .enumerate()
        .filter_map(|(index, (id, idxs))| {
            let bounded = crop
                .as_ref()
                .map_or(Some(None), |plan| plan.windows[index].map(Some))?;
            Some((|| {
                let prepared = match masks[id].as_deref() {
                    Some(mask_path) => {
                        let first = &cfg.cslc_file_list[idxs[0]];
                        let source = burst_source_window(first, subdataset, bounded)?;
                        preflight_burst_mask(cfg, first, Some(mask_path), source)?
                    }
                    None => None,
                };
                Ok((id.clone(), prepared))
            })())
        })
        .collect()
}

fn burst_source_window(
    first_file: &Path,
    subdataset: &str,
    bounded: Option<BurstWindow>,
) -> Result<BlockIndices> {
    let full_shape = read_cslc_shape(first_file, subdataset)?;
    Ok(bounded.map_or(
        BlockIndices {
            row_start: 0,
            row_stop: full_shape.0,
            col_start: 0,
            col_stop: full_shape.1,
        },
        |window| window.source,
    ))
}

fn fingerprint_mask_file(path: &Path) -> Result<[u8; 32]> {
    let mut file = std::fs::File::open(path).with_context(|| {
        format!(
            "layover/shadow mask '{}' must be std::fs-readable to bind resumable state",
            path.display()
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1_024];
    loop {
        let count = file.read(&mut buffer).with_context(|| {
            format!(
                "reading layover/shadow mask '{}' for resumable identity",
                path.display()
            )
        })?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher.finalize().into())
}

fn ensure_gtiff_mask(path: &Path) -> Result<gdal::Dataset> {
    let dataset = gdal::Dataset::open(path)
        .with_context(|| format!("opening layover/shadow mask '{}'", path.display()))?;
    let driver = dataset.driver().short_name();
    anyhow::ensure!(
        driver == "GTiff",
        "layover/shadow mask '{}' must use the GDAL GTiff driver for stable file identity; found {driver}",
        path.display()
    );
    anyhow::ensure!(
        dataset.raster_count() == 1,
        "layover/shadow mask '{}' must have exactly one raster band; found {}",
        path.display(),
        dataset.raster_count()
    );
    Ok(dataset)
}

fn capture_mask_file(path: &Path) -> Result<MaskFileState> {
    let dataset = ensure_gtiff_mask(path)?;
    Ok(MaskFileState {
        path: path.to_path_buf(),
        fingerprint: fingerprint_mask_file(path)?,
        effective_dataset_fingerprint: fingerprint_mask_effective_dataset(&dataset)?,
    })
}

fn fingerprint_mask_effective_dataset(dataset: &gdal::Dataset) -> Result<[u8; 32]> {
    let band = dataset
        .rasterband(1)
        .context("opening the layover/shadow mask band for resumable identity")?;
    let geotransform = dataset
        .geo_transform()
        .context("reading the layover/shadow mask geotransform for resumable identity")?;
    let spatial_ref = dataset
        .spatial_ref()
        .context("reading the layover/shadow mask CRS for resumable identity")?;
    let epsg = spatial_ref
        .auth_code()
        .context("reading the layover/shadow mask EPSG for resumable identity")?;
    let spatial_wkt = spatial_ref
        .to_wkt()
        .context("serializing the layover/shadow mask CRS for resumable identity")?;
    let nodata = band.no_data_value();
    let mask_flags = band
        .mask_flags()
        .context("reading the layover/shadow validity contract for resumable identity")?;
    let _mask_band = band
        .open_mask_band()
        .context("opening the layover/shadow validity band for resumable identity")?;

    // SAFETY: GDAL owns the null-terminated string list. Every entry is copied
    // before the matching CSLDestroy call, and the dataset remains open.
    let raw_files = unsafe { gdal_sys::GDALGetFileList(dataset.c_dataset()) };
    anyhow::ensure!(
        !raw_files.is_null(),
        "GDAL did not report the files backing the layover/shadow mask"
    );
    let files = (|| -> Result<Vec<PathBuf>> {
        let mut paths = Vec::new();
        let mut index = 0;
        loop {
            // SAFETY: GDALGetFileList returns a null-terminated CSL string list.
            let raw_path = unsafe { *raw_files.add(index) };
            if raw_path.is_null() {
                break;
            }
            // SAFETY: each non-null CSL entry is a valid null-terminated string.
            let path = unsafe { CStr::from_ptr(raw_path) }
                .to_str()
                .context("GDAL reported a non-UTF8 layover/shadow mask file")?;
            paths.push(PathBuf::from(path));
            index += 1;
        }
        Ok(paths)
    })();
    // SAFETY: raw_files came from GDALGetFileList and has not been freed.
    unsafe { gdal_sys::CSLDestroy(raw_files) };

    let mut files = files?;
    files.sort_unstable();
    files.dedup();
    anyhow::ensure!(
        !files.is_empty(),
        "GDAL reported no files backing the layover/shadow mask"
    );
    let mut hasher = Sha256::new();
    hasher.update(b"dolphinRust:gtiff-mask-effective-dataset:v1\0");
    let (cols, rows) = dataset.raster_size();
    hasher.update((rows as u64).to_le_bytes());
    hasher.update((cols as u64).to_le_bytes());
    hasher.update((band.band_type() as u32).to_le_bytes());
    hasher.update(band.color_interpretation().c_int().to_le_bytes());
    for coefficient in geotransform {
        hasher.update(coefficient.to_bits().to_le_bytes());
    }
    hasher.update(epsg.to_le_bytes());
    hasher.update((spatial_wkt.len() as u64).to_le_bytes());
    hasher.update(spatial_wkt.as_bytes());
    match nodata {
        Some(value) => {
            hasher.update([1]);
            hasher.update(value.to_bits().to_le_bytes());
        }
        None => hasher.update([0]),
    }
    hasher.update([
        u8::from(mask_flags.is_all_valid()),
        u8::from(mask_flags.is_per_dataset()),
        u8::from(mask_flags.is_alpha()),
        u8::from(mask_flags.is_nodata()),
    ]);
    for file in files {
        let encoded = file.as_os_str().as_encoded_bytes();
        hasher.update((encoded.len() as u64).to_le_bytes());
        hasher.update(encoded);
        hasher.update(fingerprint_mask_file(&file)?);
    }
    Ok(hasher.finalize().into())
}

/// Upcast a `Cf32` window into a `Cf64` destination view (the only place the
/// stack is widened — per tile, not per whole burst).
fn upcast_into(dst: ArrayViewMut2<Cf64>, src: ndarray::ArrayView2<Cf32>) {
    ndarray::Zip::from(dst)
        .and(src)
        .for_each(|d, z| *d = Cf64::new(z.re as f64, z.im as f64));
}

fn offset_block(block: BlockIndices, row_offset: usize, col_offset: usize) -> BlockIndices {
    BlockIndices {
        row_start: block.row_start + row_offset,
        row_stop: block.row_stop + row_offset,
        col_start: block.col_start + col_offset,
        col_stop: block.col_stop + col_offset,
    }
}

fn trim2<T: Clone>(array: &Array2<T>, block: BlockIndices) -> Array2<T> {
    array.slice(s![block.rows(), block.cols()]).to_owned()
}

fn trim3<T: Clone>(array: &Array3<T>, block: BlockIndices) -> Array3<T> {
    array.slice(s![.., block.rows(), block.cols()]).to_owned()
}

fn trim_corrections(corrections: &mut CorrectionLayers, block: BlockIndices) {
    corrections.ionosphere = corrections
        .ionosphere
        .take()
        .map(|layer| trim3(&layer, block));
    corrections.ionosphere_velocity_sigma = corrections
        .ionosphere_velocity_sigma
        .take()
        .map(|layer| layer.slice(s![block.rows(), block.cols()]).to_owned());
    corrections.troposphere = corrections
        .troposphere
        .take()
        .map(|layer| trim3(&layer, block));
    corrections.solid_earth_tide = corrections
        .solid_earth_tide
        .take()
        .map(|layer| trim3(&layer, block));
    corrections.los_geometry = corrections.los_geometry.take().map(|geometry| LosGeometry {
        east: trim2(&geometry.east, block),
        north: trim2(&geometry.north, block),
        up: trim2(&geometry.up, block),
    });
}

fn trim_reference(point: Option<(usize, usize)>, block: BlockIndices) -> Option<(usize, usize)> {
    let (row, col) = point?;
    (block.rows().contains(&row) && block.cols().contains(&col))
        .then_some((row - block.row_start, col - block.col_start))
}

fn configured_analysis_reference(
    point: Option<(usize, usize)>,
    crop: Option<&BoundedPlan>,
    analysis_shape: (usize, usize),
) -> Result<Option<(usize, usize)>> {
    let Some((row, col)) = point else {
        return Ok(None);
    };
    let Some(plan) = crop else {
        anyhow::ensure!(
            row < analysis_shape.0 && col < analysis_shape.1,
            "timeseries reference_point falls outside the output grid"
        );
        return Ok(Some((row, col)));
    };
    let [analysis_row, analysis_col] = plan.provenance.analysis_pixel_offset;
    anyhow::ensure!(
        row >= analysis_row && col >= analysis_col,
        "timeseries reference_point falls outside the bounded analysis domain"
    );
    let local = (row - analysis_row, col - analysis_col);
    anyhow::ensure!(
        local.0 < analysis_shape.0 && local.1 < analysis_shape.1,
        "timeseries reference_point falls outside the bounded analysis domain"
    );
    Ok(Some(local))
}

fn checked_configured_analysis_reference(
    point: Option<(usize, usize)>,
    crop: Option<&BoundedPlan>,
    temporal_coherence: ArrayView2<f64>,
    validity_mask: ArrayView2<bool>,
) -> Result<Option<(usize, usize)>> {
    let reference = configured_analysis_reference(point, crop, temporal_coherence.dim())?;
    if let Some((row, col)) = reference {
        anyhow::ensure!(
            validity_mask[(row, col)] && temporal_coherence[(row, col)].is_finite(),
            "timeseries_options.reference_point resolves to a layover/shadow-invalid pixel"
        );
    }
    Ok(reference)
}

fn offset_geotransform(gt: [f64; 6], row: usize, col: usize) -> [f64; 6] {
    [
        gt[0] + col as f64 * gt[1] + row as f64 * gt[2],
        gt[1],
        gt[2],
        gt[3] + col as f64 * gt[4] + row as f64 * gt[5],
        gt[4],
        gt[5],
    ]
}

/// Accumulates per-tile sequential outputs into the whole-burst grid. The
/// per-tile compressed SLCs are not assembled (the batch path never consumes
/// them); the closure layer is allocated lazily once its band count is known.
struct TiledOutput {
    cpx: Array3<Cf64>,
    temp_coh: Array2<f64>,
    ministack_lengths: Vec<usize>,
    ministack_temporal_coherence: Vec<Array2<f64>>,
    phase_linking_coherence: Option<Array2<f64>>,
    crlb: Option<Array3<f64>>,
    closure: Option<Array3<f64>>,
    validity_mask: Array2<bool>,
    out_shape: (usize, usize),
    /// Native-grid PS products, filled from each linked tile's owned region.
    ps: Option<PsResult>,
    strides: Strides,
}

impl TiledOutput {
    fn new(
        nslc: usize,
        full_shape: (usize, usize),
        strides: Strides,
        want_crlb: bool,
        want_average_coherence: bool,
        want_ps: bool,
    ) -> Self {
        let out_shape = strides.out_shape(full_shape);
        let (or, oc) = out_shape;
        Self {
            ps: want_ps.then(|| PsResult {
                amp_mean: Array2::zeros(full_shape),
                amp_dispersion: Array2::zeros(full_shape),
                ps: Array2::from_elem(full_shape, 255),
            }),
            strides,
            cpx: Array3::from_elem((nslc, or, oc), Cf64::new(f64::NAN, f64::NAN)),
            temp_coh: Array2::from_elem((or, oc), f64::NAN),
            ministack_lengths: Vec::new(),
            ministack_temporal_coherence: Vec::new(),
            phase_linking_coherence: want_average_coherence
                .then(|| Array2::from_elem((or, oc), f64::NAN)),
            crlb: want_crlb.then(|| Array3::from_elem((nslc, or, oc), f64::NAN)),
            closure: None,
            validity_mask: Array2::from_elem((or, oc), false),
            out_shape,
        }
    }

    /// Copy the (halo-trimmed) tile output into its global output rectangle.
    fn place(&mut self, plan: &TilePlan, out: &SequentialOutput) -> Result<()> {
        let (h, w) = (plan.out.height(), plan.out.width());
        let g = (plan.out.row_start, plan.out.col_start);
        let l = (plan.local_row0, plan.local_col0);
        let (_, lor, loc) = out.cpx_phase.dim();
        anyhow::ensure!(
            l.0 + h <= lor && l.1 + w <= loc,
            "tile kernel output smaller than its written region"
        );
        if self.ministack_lengths.is_empty() {
            self.ministack_lengths = out.ministack_lengths.clone();
            self.ministack_temporal_coherence = out
                .ministack_temporal_coherence
                .iter()
                .map(|_| Array2::from_elem(self.out_shape, f64::NAN))
                .collect();
        }
        anyhow::ensure!(
            self.ministack_lengths == out.ministack_lengths,
            "phase-link tiles have differing ministack partitions"
        );
        anyhow::ensure!(
            self.ministack_temporal_coherence.len() == out.ministack_temporal_coherence.len(),
            "phase-link tile coherence layers differ from its partition"
        );
        for (dst, src) in self
            .ministack_temporal_coherence
            .iter_mut()
            .zip(&out.ministack_temporal_coherence)
        {
            dst.slice_mut(s![g.0..g.0 + h, g.1..g.1 + w])
                .assign(&src.slice(s![l.0..l.0 + h, l.1..l.1 + w]));
        }
        assign_block3(&mut self.cpx, &out.cpx_phase, g, l, (h, w));
        self.temp_coh
            .slice_mut(s![g.0..g.0 + h, g.1..g.1 + w])
            .assign(&out.temporal_coherence.slice(s![l.0..l.0 + h, l.1..l.1 + w]));
        if let (Some(dst), Some(src)) = (
            self.phase_linking_coherence.as_mut(),
            out.phase_linking_coherence.as_ref(),
        ) {
            dst.slice_mut(s![g.0..g.0 + h, g.1..g.1 + w])
                .assign(&src.slice(s![l.0..l.0 + h, l.1..l.1 + w]));
        }
        if let (Some(dst), Some(src)) = (self.crlb.as_mut(), out.crlb_sigma.as_ref()) {
            assign_block3(dst, src, g, l, (h, w));
        }
        if let Some(src) = out.closure_phase.as_ref() {
            let (or, oc) = self.out_shape;
            let dst = self
                .closure
                .get_or_insert_with(|| Array3::from_elem((src.dim().0, or, oc), f64::NAN));
            assign_block3(dst, src, g, l, (h, w));
        }
        self.validity_mask
            .slice_mut(s![g.0..g.0 + h, g.1..g.1 + w])
            .assign(&out.validity_mask.slice(s![l.0..l.0 + h, l.1..l.1 + w]));
        if let (Some(dst), Some(src)) = (self.ps.as_mut(), out.ps.as_ref()) {
            place_native_ps(dst, src, plan, self.strides, self.out_shape)?;
        }
        Ok(())
    }

    fn place_nodata(&mut self, plan: &TilePlan) {
        let g = (plan.out.row_start, plan.out.col_start);
        let (h, w) = (plan.out.height(), plan.out.width());
        self.validity_mask
            .slice_mut(s![g.0..g.0 + h, g.1..g.1 + w])
            .fill(false);
    }

    fn into_output(self) -> SequentialOutput {
        SequentialOutput {
            cpx_phase: self.cpx,
            compressed_slcs: Vec::new(),
            temporal_coherence: self.temp_coh,
            ministack_lengths: self.ministack_lengths,
            ministack_temporal_coherence: self.ministack_temporal_coherence,
            phase_linking_coherence: self.phase_linking_coherence,
            crlb_sigma: self.crlb,
            closure_phase: self.closure,
            validity_mask: self.validity_mask,
            ps: self.ps,
        }
    }
}

/// Copy a tile's PS products for the native pixels its output cells own. The
/// last row/column of tiles also owns whatever trailing partial stride it read;
/// a partial stride no tile read stays nodata.
fn place_native_ps(
    dst: &mut PsResult,
    src: &PsResult,
    plan: &TilePlan,
    strides: Strides,
    out_shape: (usize, usize),
) -> Result<()> {
    let owned = |start: usize, stop: usize, stride: usize, out_len: usize, read_stop: usize| {
        let end = if stop == out_len {
            read_stop
        } else {
            stop * stride
        };
        (start * stride, end)
    };
    let (r0, r1) = owned(
        plan.out.row_start,
        plan.out.row_stop,
        strides.y,
        out_shape.0,
        plan.read.row_stop,
    );
    let (c0, c1) = owned(
        plan.out.col_start,
        plan.out.col_stop,
        strides.x,
        out_shape.1,
        plan.read.col_stop,
    );
    let (lr, lc) = (r0 - plan.read.row_start, c0 - plan.read.col_start);
    let (h, w) = (r1 - r0, c1 - c0);
    anyhow::ensure!(
        lr + h <= src.ps.dim().0 && lc + w <= src.ps.dim().1,
        "tile PS products smaller than the native region it owns"
    );
    let local = s![lr..lr + h, lc..lc + w];
    let global = s![r0..r1, c0..c1];
    dst.ps.slice_mut(global).assign(&src.ps.slice(local));
    dst.amp_mean
        .slice_mut(global)
        .assign(&src.amp_mean.slice(local));
    dst.amp_dispersion
        .slice_mut(global)
        .assign(&src.amp_dispersion.slice(local));
    Ok(())
}

/// Assign a `(h, w)` block of a band-major `(bands, rows, cols)` array from the
/// `l`-offset region of `src` into the `g`-offset region of `dst`.
fn assign_block3<T: Clone>(
    dst: &mut Array3<T>,
    src: &Array3<T>,
    g: (usize, usize),
    l: (usize, usize),
    hw: (usize, usize),
) {
    let (h, w) = hw;
    dst.slice_mut(s![.., g.0..g.0 + h, g.1..g.1 + w])
        .assign(&src.slice(s![.., l.0..l.0 + h, l.1..l.1 + w]));
}

/// Build a [`BurstLink`] from a burst's sequential output, validating the
/// date/acquisition count and resolving its footprint on the output grid.
fn burst_link(
    cfg: &DisplacementWorkflow,
    out: SequentialOutput,
    days: Vec<f64>,
    first_file: &Path,
    source_offset: (usize, usize),
) -> Result<BurstLink> {
    let (_, rows, cols) = out.cpx_phase.dim();
    anyhow::ensure!(
        days.len() == out.cpx_phase.dim().0,
        "parsed {} dates but phase-linking produced {} acquisitions",
        days.len(),
        out.cpx_phase.dim().0
    );
    let covariance_output_origin = if cfg.phase_linking.write_covariance_operator {
        let strides = cfg.output_options.strides;
        anyhow::ensure!(
            source_offset.0.is_multiple_of(strides.y) && source_offset.1.is_multiple_of(strides.x),
            "covariance burst origin is not on the output stride lattice"
        );
        Some((
            u64::try_from(source_offset.0 / strides.y)
                .context("covariance output row origin exceeds u64")?,
            u64::try_from(source_offset.1 / strides.x)
                .context("covariance output column origin exceeds u64")?,
        ))
    } else {
        None
    };
    Ok(BurstLink {
        ps: out.ps,
        pl: out.cpx_phase,
        temp_coh: out.temporal_coherence,
        ministack_lengths: out.ministack_lengths,
        ministack_temporal_coherence: out.ministack_temporal_coherence,
        phase_linking_coherence: out.phase_linking_coherence,
        crlb_sigma: out.crlb_sigma,
        closure_phase: out.closure_phase,
        validity_mask: out.validity_mask,
        coverage: BurstCoverageProvenance {
            burst_index: 0,
            acquisition_count: days.len(),
            total_tiles: 1,
            linked_tiles: 1,
            nodata_tiles: 0,
        },
        geo: resolve_burst_geo(cfg, first_file, rows, cols, source_offset)?,
        days,
        covariance_output_origin,
    })
}

fn mask2_f64(values: &mut Array2<f64>, mask: &Array2<bool>) {
    ndarray::Zip::from(values)
        .and(mask)
        .for_each(|value, &valid| {
            if !valid {
                *value = f64::NAN;
            }
        });
}

fn mask2_value<T: Clone>(values: &mut Array2<T>, mask: &Array2<bool>, fill: T) {
    ndarray::Zip::from(values)
        .and(mask)
        .for_each(|value, &valid| {
            if !valid {
                *value = fill.clone();
            }
        });
}

fn mask3_f64(values: &mut Array3<f64>, mask: &Array2<bool>) {
    mask3_value(values, mask, f64::NAN);
}

fn mask3_value<T: Clone>(values: &mut Array3<T>, mask: &Array2<bool>, fill: T) {
    for mut band in values.axis_iter_mut(Axis(0)) {
        ndarray::Zip::from(&mut band)
            .and(mask)
            .for_each(|value, &valid| {
                if !valid {
                    *value = fill.clone();
                }
            });
    }
}

/// Persisted state for an NRT incremental displacement update: per-burst
/// resumable phase-linking state and the files consumed so far. Obtain it from
/// [`run_displacement_resumable`] and thread it through [`update_displacement`].
///
/// Opaque; the same config (phase-linking parameters, strides, input type) must
/// be used across the resumed series. Configured layover/shadow masks must use
/// the GDAL `GTiff` driver; resumable identity binds every effective backing
/// file reported by GDAL.
pub struct DisplacementState {
    input_groups: BTreeMap<String, InputGroupState>,
    bursts: Vec<BurstState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct InputGroupState {
    files: Vec<PathBuf>,
    mask: Option<MaskFileState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MaskFileState {
    path: PathBuf,
    fingerprint: [u8; 32],
    effective_dataset_fingerprint: [u8; 32],
}

/// One burst's resumable state.
struct BurstState {
    /// Burst id (the `group_by_burst` key).
    id: String,
    /// CSLC files consumed so far, in date order.
    files: Vec<PathBuf>,
    /// Footprint on the output grid (stable across updates).
    geo: BurstGeo,
    /// Full-resolution source read window used by the latest completed run.
    source_window: BlockIndices,
    /// Resolved native terrain-validity contract used by the initial run.
    mask: Option<BurstMaskState>,
    /// Sequential phase-linking carry (sealed ministacks + open trailing SLCs).
    seq: SequentialState,
}

/// Phase-link a single burst, also returning its resumable [`SequentialState`].
fn link_one_burst_resumable(
    cfg: &DisplacementWorkflow,
    idxs: &[usize],
    engine: &ComputeEngine,
    bounded: Option<BurstWindow>,
    burst_index: usize,
    mask: Option<&PreparedBurstMask>,
) -> Result<(
    BurstLink,
    SequentialState,
    BlockIndices,
    Option<BurstMaskState>,
)> {
    let files = burst_files(cfg, idxs);
    let days = acquisition_days(cfg, &files)?;
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to read CSLC HDF5")?;
    let source = burst_source_window(&files[0], subdataset, bounded)?;
    let mask_state = mask.map(PreparedBurstMask::resumable_state).transpose()?;
    anyhow::ensure!(
        cfg.polarimetry.channels.is_empty(),
        "polarimetry.channels is unsupported for resumable runs: run the stack in batch"
    );
    let stack = read_burst_tile(cfg.input_options.input_type, &files, subdataset, source)?;
    let native_validity = mask
        .as_ref()
        .map(|mask| mask.reader.read(mask.reader.full_block()))
        .transpose()?;
    let (out, state) = run_sequential_resumable_with_ps(
        stack.view(),
        native_validity.as_ref().map(Array2::view),
        sequential_config(cfg).placed(nodata_border(
            cfg,
            (0, 0),
            (source.height(), source.width()),
        )),
        ps_selection(cfg),
        engine,
    )
    .map_err(anyhow::Error::msg)?;
    let mut link = burst_link(
        cfg,
        out,
        days,
        &files[0],
        (source.row_start, source.col_start),
    )?;
    link.coverage.burst_index = burst_index;
    link.coverage.acquisition_count = files.len();
    Ok((link, state, source, mask_state))
}

/// The CSLC files for a burst's indices into `cfg.cslc_file_list`.
fn burst_files(cfg: &DisplacementWorkflow, idxs: &[usize]) -> Vec<PathBuf> {
    idxs.iter()
        .map(|&i| cfg.cslc_file_list[i].clone())
        .collect()
}

fn acquisition_days(cfg: &DisplacementWorkflow, files: &[PathBuf]) -> Result<Vec<f64>> {
    crate::dates::acquisition_days(files, &cfg.input_options)
        .context("parsing acquisition dates from CSLC filenames")
}

fn validate_common_burst_dates(
    cfg: &DisplacementWorkflow,
    groups: &BTreeMap<String, Vec<usize>>,
) -> Result<()> {
    if !cfg.input_options.acquisition_metadata.is_empty() {
        return workflow_groups(cfg).map(|_| ());
    }
    let mut axes = Vec::with_capacity(groups.len());
    for (id, indices) in groups {
        let files = burst_files(cfg, indices);
        acquisition_days(cfg, &files).with_context(|| format!("burst {id}"))?;
        let dates = files
            .iter()
            .map(|file| parse_date(file, &cfg.input_options.cslc_date_fmt))
            .collect::<Result<Vec<_>>>()?;
        axes.push((id, dates));
    }
    let Some((reference_id, reference_dates)) = axes.first() else {
        return Ok(());
    };
    for (id, dates) in axes.iter().skip(1) {
        anyhow::ensure!(
            dates == reference_dates,
            "bursts have different ordered acquisition dates: {reference_id} and {id}"
        );
    }
    Ok(())
}

fn capture_input_groups(
    cfg: &DisplacementWorkflow,
    groups: &BTreeMap<String, Vec<usize>>,
    masks: &BTreeMap<String, Option<PathBuf>>,
) -> Result<BTreeMap<String, InputGroupState>> {
    groups
        .iter()
        .map(|(id, idxs)| {
            let mask = masks[id].as_deref().map(capture_mask_file).transpose()?;
            Ok((
                id.clone(),
                InputGroupState {
                    files: burst_files(cfg, idxs),
                    mask,
                },
            ))
        })
        .collect()
}

fn validate_updated_input_groups(
    previous: &BTreeMap<String, InputGroupState>,
    cfg: &DisplacementWorkflow,
    groups: &BTreeMap<String, Vec<usize>>,
    masks: &BTreeMap<String, Option<PathBuf>>,
) -> Result<BTreeMap<String, InputGroupState>> {
    anyhow::ensure!(
        previous.keys().eq(groups.keys()),
        "incremental update must preserve the active burst-group set"
    );
    for (id, idxs) in groups {
        let files = burst_files(cfg, idxs);
        let prior = &previous[id];
        anyhow::ensure!(
            files.starts_with(&prior.files),
            "burst {id}: prior files must be a date-ordered prefix of the updated list"
        );
        anyhow::ensure!(
            files.len() > prior.files.len(),
            "burst {id}: no new acquisitions; an update must extend every burst"
        );
        match (&prior.mask, &masks[id]) {
            (None, None) => {}
            (Some(old), Some(path)) if old.path == *path => {}
            _ => anyhow::bail!(
                "burst {id}: layover/shadow mask path or mapping changed during an incremental update"
            ),
        }
    }
    let current = capture_input_groups(cfg, groups, masks)?;
    for (id, prior) in previous {
        if prior.mask != current[id].mask {
            anyhow::bail!(
                "burst {id}: layover/shadow mask file or valid-pixel content changed during an incremental update"
            );
        }
    }
    Ok(current)
}

fn preflight_update_masks(
    state: &DisplacementState,
    cfg: &DisplacementWorkflow,
    groups: &BTreeMap<String, Vec<usize>>,
    masks: &BTreeMap<String, Option<PathBuf>>,
) -> Result<BTreeMap<String, PreparedUpdateMask>> {
    groups
        .iter()
        .map(|(id, idxs)| {
            let previous = state
                .bursts
                .iter()
                .find(|burst| burst.id == *id)
                .with_context(|| format!("burst {id} is new; updates must not introduce bursts"))?;
            let first = &cfg.cslc_file_list[idxs[0]];
            let prepared =
                preflight_burst_mask(cfg, first, masks[id].as_deref(), previous.source_window)?;
            let current = prepared
                .as_ref()
                .map(PreparedBurstMask::resumable_state)
                .transpose()?;
            match (&previous.mask, &current) {
                (None, None) => {}
                (Some(old), Some(new)) if old == new => {}
                _ => anyhow::bail!(
                    "burst {id}: layover/shadow mask path, mapping, grid, or valid-pixel content changed during an incremental update"
                ),
            }
            Ok((
                id.clone(),
                PreparedUpdateMask {
                    prepared,
                    state: current,
                },
            ))
        })
        .collect()
}

fn source_layouts(
    cfg: &DisplacementWorkflow,
    groups: &std::collections::BTreeMap<String, Vec<usize>>,
) -> Result<Vec<BurstGeo>> {
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to inspect CSLC grids")?;
    groups
        .values()
        .map(|indices| {
            let first = indices
                .first()
                .and_then(|&index| cfg.cslc_file_list.get(index))
                .context("burst has no CSLC files")?;
            let source_shape = read_cslc_shape(first, subdataset)?;
            let output_shape = cfg.output_options.strides.out_shape(source_shape);
            resolve_burst_geo(cfg, first, output_shape.0, output_shape.1, (0, 0))
        })
        .collect()
}

/// Run the displacement workflow and also return the [`DisplacementState`] needed
/// to fold in later acquisitions via [`update_displacement`]. The
/// [`DisplacementOutput`] is identical to [`run_displacement`]'s.
///
/// # Errors
/// Same as [`run_displacement`].
pub fn run_displacement_resumable(
    cfg: &DisplacementWorkflow,
) -> Result<(DisplacementOutput, DisplacementState)> {
    let cfg = &with_product_wavelength(cfg)?;
    validate_config(cfg)?;
    anyhow::ensure!(
        !cfg.phase_linking.write_covariance_operator,
        "phase_linking.write_covariance_operator is supported only by full batch displacement runs"
    );
    refuse_acquisition_screen(cfg)?;
    let groups = workflow_groups(cfg)?;
    validate_common_burst_dates(cfg, &groups)?;
    let masks = resolve_layover_shadow_masks(
        cfg.input_options.input_type,
        &groups,
        &cfg.layover_shadow_mask_files,
    )?;
    let input_groups = capture_input_groups(cfg, &groups, &masks)?;
    let layouts = source_layouts(cfg, &groups)?;
    let acquisitions = groups.values().map(Vec::len).max().unwrap_or(0);
    let crop = plan_bounds(cfg, &layouts, acquisitions)?;
    let prepared_masks = preflight_included_burst_masks(cfg, &groups, &masks, crop.as_ref())?;
    require_raw_inputs(cfg)?;
    let engine = ComputeEngine::new(configured_compute_backend(cfg));
    let mut bursts = Vec::with_capacity(groups.len());
    let mut states = Vec::with_capacity(groups.len());
    let linked = timed("phase_linking", || -> Result<Vec<_>> {
        groups
            .iter()
            .enumerate()
            .filter_map(|(index, (id, idxs))| {
                let window = crop
                    .as_ref()
                    .map_or(Some(None), |plan| plan.windows[index].map(Some))?;
                Some((|| {
                    let (link, seq, source, mask) = link_one_burst_resumable(
                        cfg,
                        idxs,
                        &engine,
                        window,
                        index,
                        prepared_masks[id].as_ref(),
                    )?;
                    Ok((id.clone(), burst_files(cfg, idxs), link, seq, source, mask))
                })())
            })
            .collect()
    })?;
    for (id, files, link, seq, source_window, mask) in linked {
        states.push(BurstState {
            id,
            files,
            geo: link.geo,
            source_window,
            mask,
            seq,
        });
        bursts.push(link);
    }
    let output = finish_displacement(
        cfg,
        bursts,
        &[],
        crop.as_ref(),
        DisplacementOutputPolicy::Full,
        None,
    )?;
    Ok((
        output,
        DisplacementState {
            input_groups,
            bursts: states,
        },
    ))
}

/// Fold newly-arrived acquisitions into an existing displacement series. `cfg`
/// carries the **full extended** `cslc_file_list` (the prior files as a prefix
/// plus the new ones); `update_displacement` re-phase-links only each burst's
/// open trailing ministack + new ministacks (carrying the sealed compressed SLCs
/// in `state`), then recomputes the non-causal downstream. The result equals
/// [`run_displacement`] on the extended stack.
///
/// A streaming update must extend **every** burst by ≥1 acquisition (a new SAR
/// pass yields one CSLC per burst), and the prior files must be a date-ordered
/// prefix of the new list. `cfg` must match the run that produced `state`.
///
/// # Errors
/// Returns `Err` if a burst is missing/empty/not-a-prefix in the new list, or on
/// the usual I/O / phase-linking / unwrap / date-parsing failures.
pub fn update_displacement(
    state: &DisplacementState,
    cfg: &DisplacementWorkflow,
) -> Result<(DisplacementOutput, DisplacementState)> {
    validate_config(cfg)?;
    anyhow::ensure!(
        !cfg.phase_linking.write_covariance_operator,
        "phase_linking.write_covariance_operator is unsupported for resumable updates"
    );
    // The carried compressed SLCs were formed from the earlier stack projected
    // onto mechanisms estimated without the new epochs; projecting the new
    // epochs onto re-estimated mechanisms would break the datum between them.
    anyhow::ensure!(
        cfg.polarimetry.channels.is_empty(),
        "polarimetry.channels is unsupported for incremental updates: rerun the stack in batch"
    );
    refuse_acquisition_screen(cfg)?;
    let groups = workflow_groups(cfg)?;
    validate_common_burst_dates(cfg, &groups)?;
    let masks = resolve_layover_shadow_masks(
        cfg.input_options.input_type,
        &groups,
        &cfg.layover_shadow_mask_files,
    )?;
    let input_groups = validate_updated_input_groups(&state.input_groups, cfg, &groups, &masks)?;
    if cfg.output_options.bounds.is_some() {
        return run_displacement_resumable(cfg);
    }
    let prepared_masks = preflight_update_masks(state, cfg, &groups, &masks)?;
    require_raw_inputs(cfg)?;
    let engine = ComputeEngine::new(configured_compute_backend(cfg));
    let mut bursts = Vec::with_capacity(groups.len());
    let mut states = Vec::with_capacity(groups.len());
    let updated = timed("phase_linking", || -> Result<Vec<_>> {
        groups
            .iter()
            .enumerate()
            .map(|(index, (id, idxs))| {
                update_one_burst(state, cfg, id, idxs, &engine, index, &prepared_masks[id])
            })
            .collect()
    })?;
    for (link, st) in updated {
        states.push(st);
        bursts.push(link);
    }
    let output = finish_displacement(cfg, bursts, &[], None, DisplacementOutputPolicy::Full, None)?;
    Ok((
        output,
        DisplacementState {
            input_groups,
            bursts: states,
        },
    ))
}

fn update_one_burst(
    state: &DisplacementState,
    cfg: &DisplacementWorkflow,
    id: &str,
    idxs: &[usize],
    engine: &ComputeEngine,
    burst_index: usize,
    mask: &PreparedUpdateMask,
) -> Result<(BurstLink, BurstState)> {
    let files = burst_files(cfg, idxs);
    let prev = state
        .bursts
        .iter()
        .find(|b| b.id == id)
        .with_context(|| format!("burst {id} is new; updates must not introduce bursts"))?;
    anyhow::ensure!(
        files.starts_with(&prev.files),
        "burst {id}: prior files must be a date-ordered prefix of the updated list"
    );
    let new_files = &files[prev.files.len()..];
    anyhow::ensure!(
        !new_files.is_empty(),
        "burst {id}: no new acquisitions; an update must extend every burst"
    );
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to read CSLC HDF5")?;
    let new_stack = read_burst_tile(
        cfg.input_options.input_type,
        new_files,
        subdataset,
        prev.source_window,
    )?;
    let native_validity = mask
        .prepared
        .as_ref()
        .map(|mask| mask.reader.read(mask.reader.full_block()))
        .transpose()?;
    let native_validity = native_validity.as_ref().map(Array2::view);
    let base_cfg = sequential_config(cfg);
    let seq_cfg = base_cfg.placed(nodata_border(
        cfg,
        (0, 0),
        (prev.source_window.height(), prev.source_window.width()),
    ));
    let update = update_sequential_with_ps(
        &prev.seq,
        new_stack.view(),
        native_validity,
        seq_cfg,
        ps_selection(cfg),
        engine,
    )
    .map_err(anyhow::Error::msg)?;
    let (out, seq) = match update {
        SequentialUpdate::Updated(result) => *result,
        SequentialUpdate::PsSetChanged => {
            let stack = read_burst_tile(
                cfg.input_options.input_type,
                &files,
                subdataset,
                prev.source_window,
            )?;
            run_sequential_resumable_with_ps(
                stack.view(),
                native_validity,
                seq_cfg,
                ps_selection(cfg),
                engine,
            )
            .map_err(anyhow::Error::msg)?
        }
    };
    let days = acquisition_days(cfg, &files)?;
    let mut link = burst_link(
        cfg,
        out,
        days,
        &files[0],
        (prev.source_window.row_start, prev.source_window.col_start),
    )?;
    link.coverage.burst_index = burst_index;
    link.coverage.acquisition_count = files.len();
    let next = BurstState {
        id: id.to_string(),
        files,
        geo: prev.geo,
        source_window: prev.source_window,
        mask: mask.state.clone(),
        seq,
    };
    Ok((link, next))
}

fn validate_config(cfg: &DisplacementWorkflow) -> Result<()> {
    cfg.validate_supported_options()?;
    validate_polarimetry(cfg)?;
    validate_acquisition_screen(cfg)?;
    anyhow::ensure!(
        !cfg.timeseries_options.correct_unwrap_loop_errors
            || cfg.timeseries_options.mask_unwrap_loop_errors,
        "timeseries_options.correct_unwrap_loop_errors requires mask_unwrap_loop_errors: \
         the gate is the QC on the corrected stack"
    );
    if cfg.phase_linking.write_covariance_operator {
        anyhow::ensure!(
            cfg.phase_linking.max_num_compressed > 0,
            "phase_linking.write_covariance_operator requires max_num_compressed > 0"
        );
        anyhow::ensure!(
            cfg.worker_settings.compute_backend == ComputeBackend::Cpu,
            "phase_linking.write_covariance_operator requires the CPU f64 backend"
        );
        anyhow::ensure!(
            match cfg.phase_linking.output_reference_idx {
                None => true,
                Some(0) => {
                    cfg.phase_linking.compressed_slc_plan == CompressedSlcPlan::AlwaysFirstLegacy
                }
                Some(_) => false,
            },
            "phase_linking.write_covariance_operator requires output_reference_idx unset \
             (or 0 with always_first_legacy)"
        );
        anyhow::ensure!(
            matches!(
                cfg.phase_linking.compressed_slc_plan,
                CompressedSlcPlan::AlwaysFirst | CompressedSlcPlan::AlwaysFirstLegacy
            ),
            "phase_linking.write_covariance_operator requires compressed_slc_plan = always_first or always_first_legacy"
        );
        anyhow::ensure!(
            !cfg.phase_linking.correct_phase_bias,
            "phase_linking.write_covariance_operator requires correct_phase_bias = false"
        );
        anyhow::ensure!(
            cfg.timeseries_options.method == TimeseriesMethod::L2,
            "phase_linking.write_covariance_operator requires timeseries_options.method = l2"
        );
    }
    Ok(())
}

fn configured_compute_backend(cfg: &DisplacementWorkflow) -> ComputeBackend {
    cfg.worker_settings.compute_backend
}

/// The frame-grid mosaic of the per-burst phase-linking products.
struct Stitched {
    /// Linked phase history `(n_dates, rows, cols)`.
    pl: Array3<Cf64>,
    /// Temporal coherence `(rows, cols)`.
    temp_coh: Array2<f64>,
    /// Distinct phase-linking coherence `(rows, cols)`, if enabled.
    phase_linking_coherence: Option<Array2<f64>>,
    /// Per-date CRLB σ `(n_dates, rows, cols)`, if enabled.
    crlb_sigma: Option<Array3<f64>>,
    /// Per-triplet closure phase (band-major), if enabled.
    closure_phase: Option<Array3<f64>>,
    validity_mask: Array2<bool>,
    /// Date-wise source-burst owner under the exact finite-overwrite rule.
    ownership: Option<Array3<u32>>,
    /// Applied acquisition-wise seam rotations keyed by source-burst index.
    seam_rotations: Option<Vec<(u32, Vec<Cf64>)>>,
    /// Mapping from stitched-frame coordinates to captured output coordinates.
    burst_output_mappings: Option<Vec<BurstOutputMapping>>,
    coverage: Vec<BurstCoverageProvenance>,
    /// Frame grid georeferencing.
    geo: GeoInfo,
}

/// Mosaic the per-burst phase-linking products onto the frame grid. A single
/// burst is returned as-is (identity path).
#[allow(clippy::too_many_lines)]
fn stitch_bursts(
    mut bursts: Vec<BurstLink>,
    retain_covariance_lineage: bool,
    retain_correction_ownership: bool,
) -> Result<Stitched> {
    anyhow::ensure!(!bursts.is_empty(), "no bursts to stitch");
    let block_lengths = bursts[0].ministack_lengths.clone();
    for burst in &bursts {
        anyhow::ensure!(
            !block_lengths.is_empty()
                && block_lengths.iter().all(|&length| length > 0)
                && burst.ministack_lengths == block_lengths
                && block_lengths.iter().sum::<usize>() == burst.pl.dim().0
                && burst.ministack_temporal_coherence.len() == block_lengths.len()
                && burst
                    .ministack_temporal_coherence
                    .iter()
                    .all(|layer| layer.dim() == burst.temp_coh.dim()),
            "burst coherence layers differ from the phase ministack partition"
        );
    }
    if bursts.len() == 1 {
        let b = bursts.remove(0);
        let owner =
            u32::try_from(b.coverage.burst_index).context("source burst index exceeds u32")?;
        let ownership = (retain_covariance_lineage || retain_correction_ownership).then(|| {
            b.pl.mapv(|value| {
                if value.re.is_finite() && value.im.is_finite() {
                    owner
                } else {
                    NO_BURST_OWNER
                }
            })
        });
        let seam_rotations = retain_covariance_lineage
            .then(|| vec![(owner, vec![Cf64::new(1.0, 0.0); b.pl.dim().0])]);
        let burst_output_mappings = if retain_covariance_lineage {
            Some(vec![BurstOutputMapping {
                owner,
                frame_origin: (0, 0),
                output_origin: b
                    .covariance_output_origin
                    .context("covariance-linked burst lacks a captured output origin")?,
                shape: (b.pl.dim().1, b.pl.dim().2),
            }])
        } else {
            None
        };
        return Ok(Stitched {
            pl: b.pl,
            temp_coh: b.temp_coh,
            phase_linking_coherence: b.phase_linking_coherence,
            crlb_sigma: b.crlb_sigma,
            closure_phase: b.closure_phase,
            validity_mask: b.validity_mask,
            ownership,
            seam_rotations,
            burst_output_mappings,
            coverage: vec![b.coverage],
            geo: b.geo.geo,
        });
    }
    let geos: Vec<BurstGeo> = bursts.iter().map(|b| b.geo).collect();
    let frame = frame_grid(&geos)?;
    let nslc = bursts[0].pl.dim().0;
    let mut pl = Array3::<Cf64>::from_elem(
        (nslc, frame.rows, frame.cols),
        Cf64::new(f64::NAN, f64::NAN),
    );
    let mut temp_coh = Array2::<f64>::from_elem((frame.rows, frame.cols), f64::NAN);
    let mut covered = Array2::<bool>::from_elem((frame.rows, frame.cols), false);
    let mut block_quality: Vec<_> = block_lengths
        .iter()
        .map(|_| Array2::from_elem((frame.rows, frame.cols), f64::NAN))
        .collect();
    let mut mixed_quality: Vec<_> = block_lengths
        .iter()
        .map(|_| Array2::from_elem((frame.rows, frame.cols), false))
        .collect();
    let mut ownership = (retain_covariance_lineage || retain_correction_ownership)
        .then(|| Array3::<u32>::from_elem((nslc, frame.rows, frame.cols), NO_BURST_OWNER));
    let mut seam_rotations = retain_covariance_lineage.then(|| Vec::with_capacity(bursts.len()));
    let mut burst_output_mappings =
        retain_covariance_lineage.then(|| Vec::with_capacity(bursts.len()));
    for (burst_index, b) in bursts.iter_mut().enumerate() {
        anyhow::ensure!(b.pl.dim().0 == nslc, "bursts have differing date counts");
        let off = burst_offset(&frame, &b.geo);
        let rotations = if burst_index > 0 {
            level_burst_offsets(
                &pl,
                &temp_coh,
                &covered,
                b,
                off,
                burst_index,
                retain_covariance_lineage,
            )?
        } else {
            retain_covariance_lineage.then(|| vec![Cf64::new(1.0, 0.0); nslc])
        };
        let owner =
            u32::try_from(b.coverage.burst_index).context("source burst index exceeds u32")?;
        if let (Some(seams), Some(rotations)) = (seam_rotations.as_mut(), rotations) {
            seams.push((owner, rotations));
        }
        if let Some(mappings) = burst_output_mappings.as_mut() {
            mappings.push(BurstOutputMapping {
                owner,
                frame_origin: off,
                output_origin: b
                    .covariance_output_origin
                    .context("covariance-linked burst lacks a captured output origin")?,
                shape: (b.pl.dim().1, b.pl.dim().2),
            });
        }
        let mut start = 0;
        for (block, &length) in block_lengths.iter().enumerate() {
            for row in 0..b.pl.dim().1 {
                for col in 0..b.pl.dim().2 {
                    let count =
                        b.pl.slice(s![start..start + length, row, col])
                            .iter()
                            .filter(|z| z.re.is_finite() && z.im.is_finite())
                            .count();
                    let point = (off.0 + row, off.1 + col);
                    if count == length {
                        block_quality[block][point] =
                            b.ministack_temporal_coherence[block][(row, col)];
                        mixed_quality[block][point] = false;
                    } else if count != 0 {
                        block_quality[block][point] = f64::NAN;
                        mixed_quality[block][point] = true;
                    }
                }
            }
            start += length;
        }
        match ownership.as_mut() {
            Some(ownership) => {
                paste3_finite_complex_with_owner(&mut pl, ownership, &b.pl, off, owner);
            }
            None => paste3_finite_complex(&mut pl, &b.pl, off),
        }
        for (point, quality) in temp_coh.indexed_iter_mut() {
            let (sum, count) = block_quality
                .iter()
                .map(|layer| layer[point])
                .filter(|value| value.is_finite())
                .fold((0.0, 0usize), |(sum, count), value| {
                    (sum + value, count + 1)
                });
            *quality = if mixed_quality.iter().any(|mixed| mixed[point]) || count == 0 {
                f64::NAN
            } else {
                sum / count as f64
            };
        }
        let (rows, cols) = b.temp_coh.dim();
        let mut target = covered.slice_mut(s![off.0..off.0 + rows, off.1..off.1 + cols]);
        ndarray::Zip::from(&mut target)
            .and(&b.validity_mask)
            .for_each(|dst, &src| *dst |= src);
    }
    let crlb_sigma = stitch_layer(&bursts, &frame, |b| b.crlb_sigma.as_ref());
    let closure_phase = stitch_layer(&bursts, &frame, |b| b.closure_phase.as_ref());
    let phase_linking_coherence =
        stitch_optional_2d(&bursts, &frame, |b| b.phase_linking_coherence.as_ref());
    Ok(Stitched {
        pl,
        temp_coh,
        phase_linking_coherence,
        crlb_sigma,
        closure_phase,
        validity_mask: covered,
        ownership,
        seam_rotations,
        burst_output_mappings,
        coverage: bursts.iter().map(|burst| burst.coverage.clone()).collect(),
        geo: frame.geo,
    })
}

fn paste2_finite(frame: &mut Array2<f64>, burst: &Array2<f64>, offset: (usize, usize)) {
    let (row, col) = offset;
    let (rows, cols) = burst.dim();
    let mut target = frame.slice_mut(s![row..row + rows, col..col + cols]);
    ndarray::Zip::from(&mut target)
        .and(burst)
        .for_each(|dst, &src| {
            if src.is_finite() {
                *dst = src;
            }
        });
}

fn paste3_finite_complex_with_owner(
    frame: &mut Array3<Cf64>,
    ownership: &mut Array3<u32>,
    burst: &Array3<Cf64>,
    offset: (usize, usize),
    owner: u32,
) {
    let (row, col) = offset;
    let (_, rows, cols) = burst.dim();
    let target = frame.slice_mut(s![.., row..row + rows, col..col + cols]);
    let owner_target = ownership.slice_mut(s![.., row..row + rows, col..col + cols]);
    ndarray::Zip::from(target)
        .and(owner_target)
        .and(burst)
        .for_each(|dst, dst_owner, &src| {
            if src.re.is_finite() && src.im.is_finite() {
                *dst = src;
                *dst_owner = owner;
            }
        });
}

fn paste3_finite_complex(frame: &mut Array3<Cf64>, burst: &Array3<Cf64>, offset: (usize, usize)) {
    let (row, col) = offset;
    let (_, rows, cols) = burst.dim();
    let mut target = frame.slice_mut(s![.., row..row + rows, col..col + cols]);
    ndarray::Zip::from(&mut target)
        .and(burst)
        .for_each(|dst, &src| {
            if src.re.is_finite() && src.im.is_finite() {
                *dst = src;
            }
        });
}

/// Rotate every acquisition of `burst` onto the phase datum already established
/// in `frame`. The circular mean uses only finite, nonzero samples whose temporal
/// coherence is stable on both sides of the seam.
fn level_burst_offsets(
    frame: &Array3<Cf64>,
    frame_coherence: &Array2<f64>,
    covered: &Array2<bool>,
    burst: &mut BurstLink,
    offset: (usize, usize),
    burst_index: usize,
    capture_rotations: bool,
) -> std::result::Result<Option<Vec<Cf64>>, StitchError> {
    let (_, rows, cols) = burst.pl.dim();
    let mut rotations = capture_rotations.then(|| Vec::with_capacity(burst.pl.dim().0));
    for acquisition_index in 0..burst.pl.dim().0 {
        let mut sum = Cf64::new(0.0, 0.0);
        let mut support = 0;
        for row in 0..rows {
            for col in 0..cols {
                let global = (offset.0 + row, offset.1 + col);
                let existing = frame[(acquisition_index, global.0, global.1)];
                let candidate = burst.pl[(acquisition_index, row, col)];
                let stable = covered[global]
                    && frame_coherence[global].is_finite()
                    && frame_coherence[global] >= MIN_SEAM_COHERENCE
                    && burst.temp_coh[(row, col)].is_finite()
                    && burst.temp_coh[(row, col)] >= MIN_SEAM_COHERENCE;
                if stable
                    && existing.re.is_finite()
                    && existing.im.is_finite()
                    && candidate.re.is_finite()
                    && candidate.im.is_finite()
                    && existing.norm_sqr() > 0.0
                    && candidate.norm_sqr() > 0.0
                {
                    sum += (existing * candidate.conj()) / (existing.norm() * candidate.norm());
                    support += 1;
                }
            }
        }
        if support < MIN_SEAM_SUPPORT || sum.norm_sqr() == 0.0 {
            return Err(StitchError::InsufficientOffsetSupport {
                burst_index,
                acquisition_index,
                support,
                required: MIN_SEAM_SUPPORT,
            });
        }
        let rotation = Cf64::from_polar(1.0, sum.arg());
        if let Some(rotations) = rotations.as_mut() {
            rotations.push(rotation);
        }
        burst
            .pl
            .index_axis_mut(Axis(0), acquisition_index)
            .mapv_inplace(|value| value * rotation);
    }
    Ok(rotations)
}

/// Mosaic an optional per-burst 2D layer onto the frame grid.
fn stitch_optional_2d(
    bursts: &[BurstLink],
    frame: &FrameGrid,
    pick: impl Fn(&BurstLink) -> Option<&Array2<f64>>,
) -> Option<Array2<f64>> {
    pick(bursts.first()?)?;
    let mut out = Array2::<f64>::from_elem((frame.rows, frame.cols), f64::NAN);
    for burst in bursts {
        paste2_finite(&mut out, pick(burst)?, burst_offset(frame, &burst.geo));
    }
    Some(out)
}

/// Mosaic an optional per-burst band-major layer onto the frame grid; `None`
/// when the layer is disabled (no burst carries it).
fn stitch_layer(
    bursts: &[BurstLink],
    frame: &FrameGrid,
    pick: impl Fn(&BurstLink) -> Option<&Array3<f64>>,
) -> Option<Array3<f64>> {
    let bands = pick(bursts.first()?)?.dim().0;
    let mut out = Array3::<f64>::from_elem((bands, frame.rows, frame.cols), f64::NAN);
    for b in bursts {
        let layer = pick(b)?;
        let off = burst_offset(frame, &b.geo);
        let (_, rows, cols) = layer.dim();
        let mut target = out.slice_mut(s![.., off.0..off.0 + rows, off.1..off.1 + cols]);
        ndarray::Zip::from(&mut target)
            .and(layer)
            .for_each(|dst, &src| {
                if src.is_finite() {
                    *dst = src;
                }
            });
    }
    Some(out)
}

/// Burst footprint on the output grid: the CSLC geotransform (scaled by the
/// output strides for multilooking), else the config EPSG + identity placeholder.
fn resolve_burst_geo(
    cfg: &DisplacementWorkflow,
    path: &Path,
    rows: usize,
    cols: usize,
    source_offset: (usize, usize),
) -> Result<BurstGeo> {
    let geo_reader = match cfg.input_options.input_type {
        InputType::OperaCslc | InputType::L1Cslc => read_geotransform,
        InputType::NisarGslc | InputType::L1Nisar => read_nisar_geotransform,
    };
    let geo = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to source the burst georeference")
        .and_then(|sds| geo_reader(path, sds).context("reading required source georeference"))?;
    anyhow::ensure!(geo.epsg != 0, "source georeference has no valid EPSG");
    let (epsg, mut gt) = (geo.epsg, geo.geotransform);
    gt = offset_geotransform(gt, source_offset.0, source_offset.1);
    let (sx, sy) = (
        cfg.output_options.strides.x as f64,
        cfg.output_options.strides.y as f64,
    );
    Ok(BurstGeo {
        geo: GeoInfo {
            epsg,
            geotransform: [gt[0], gt[1] * sx, 0.0, gt[3], 0.0, gt[5] * sy],
        },
        rows,
        cols,
    })
}

/// Sequential phase linking over the stack; returns the linked phase history,
/// the averaged temporal coherence, and the optional CRLB / closure layers.
fn phase_link(
    cfg: &DisplacementWorkflow,
    seq_cfg: PlacedConfig<'_>,
    stack: ArrayView3<Cf64>,
    engine: &ComputeEngine,
    valid_mask: Option<ArrayView2<bool>>,
) -> Result<SequentialOutput> {
    if !cfg.polarimetry.channels.is_empty() {
        let nslc = stack.dim().0 / channel_count(cfg);
        let channels: Vec<ArrayView3<Cf64>> = (0..channel_count(cfg))
            .map(|p| stack.slice(s![p * nslc..(p + 1) * nslc, .., ..]))
            .collect();
        return run_sequential_polarimetric(
            &channels,
            valid_mask,
            seq_cfg,
            polarimetric_params(cfg),
            ps_selection(cfg),
        )
        .map_err(anyhow::Error::msg);
    }
    run_sequential_resumable_with_ps(stack, valid_mask, seq_cfg, ps_selection(cfg), engine)
        .map(|(output, _)| output)
        .map_err(anyhow::Error::msg)
}

/// Subtract the phase-bias (non-closure) cumulative bias from the stitched linked
/// phase, estimated from the closure-phase layer (Michaelides et al. 2022). Opt-in
/// via `phase_linking.correct_phase_bias`; the closure layer is forced on with it.
fn apply_phase_bias(pl: &mut Array3<Cf64>, closure: Option<&Array3<f64>>) -> Result<()> {
    let closure = closure.context("phase-bias correction requires the closure-phase layer")?;
    let beta = estimate_bias_velocity(closure.view());
    correct_phase_bias(pl, beta.view());
    Ok(())
}

/// The workflow's polarimetric mechanism-selection parameters.
fn polarimetric_params(cfg: &DisplacementWorkflow) -> PolarimetricParams {
    let polarimetry = &cfg.polarimetry;
    PolarimetricParams {
        method: match polarimetry.method {
            dolphin_core::config::PolarimetricMethod::Esm => PolarimetricMethod::Esm,
            dolphin_core::config::PolarimetricMethod::Best => PolarimetricMethod::Best,
        },
        max_lag: polarimetry
            .max_lag
            .unwrap_or_else(|| cfg.phase_linking.ministack_size.saturating_sub(1)),
        max_iterations: polarimetry.max_iterations,
    }
}

/// Map the workflow config onto the sequential-estimator config (shared by the
/// batch and incremental phase-linking paths).
fn sequential_config(cfg: &DisplacementWorkflow) -> SequentialConfig {
    SequentialConfig {
        ministack_size: cfg.phase_linking.ministack_size,
        max_num_compressed: cfg.phase_linking.max_num_compressed,
        half_window: cfg.phase_linking.half_window,
        strides: cfg.output_options.strides,
        use_evd: cfg.phase_linking.use_evd,
        beta: cfg.phase_linking.beta,
        zero_correlation_threshold: cfg.phase_linking.zero_correlation_threshold,
        output_reference_idx: cfg.phase_linking.output_reference_idx,
        compressed_slc_plan: cfg.phase_linking.compressed_slc_plan,
        compute_crlb: cfg.phase_linking.write_crlb || cfg.timeseries_options.use_coherence_weights,
        // The phase-bias correction consumes the closure layer, so force it on
        // when the correction is enabled even if the raster isn't written.
        compute_closure_phase: cfg.phase_linking.write_closure_phase
            || cfg.phase_linking.correct_phase_bias,
        compute_average_coherence: cfg.phase_linking.calc_average_coh,
        shp_method: cfg.phase_linking.shp_method,
        shp_alpha: cfg.phase_linking.shp_alpha,
    }
}

/// dolphin's nodata border for a stack whose output cell `(0, 0)` is output
/// cell `origin` of an image of native shape `image_shape`.
fn nodata_border(
    cfg: &DisplacementWorkflow,
    origin: (usize, usize),
    image_shape: (usize, usize),
) -> NodataBorder {
    NodataBorder {
        origin,
        out_shape: cfg.output_options.strides.out_shape(image_shape),
    }
}

/// `ps_options` as the sequential estimator's PS selection; `None` when off.
fn ps_selection(cfg: &DisplacementWorkflow) -> Option<PsSelection> {
    cfg.ps_options.enabled.then_some(PsSelection {
        amp_dispersion_threshold: cfg.ps_options.amp_dispersion_threshold,
        mask_input_ps: cfg.phase_linking.mask_input_ps,
    })
}

/// Resumable and incremental runs extend a fixed date prefix, which a screen
/// that drops dates would break.
fn refuse_acquisition_screen(cfg: &DisplacementWorkflow) -> Result<()> {
    anyhow::ensure!(
        !cfg.input_options.screen_incoherent_acquisitions,
        "input_options.screen_incoherent_acquisitions is supported only by batch displacement runs"
    );
    Ok(())
}

/// The acquisition screen renumbers dates, so it cannot run with options that
/// name a date by its position in `cslc_file_list` (other than the first).
fn validate_acquisition_screen(cfg: &DisplacementWorkflow) -> Result<()> {
    if !cfg.input_options.screen_incoherent_acquisitions {
        return Ok(());
    }
    let first_or_unset = |index: Option<usize>| index.unwrap_or(0) == 0;
    anyhow::ensure!(
        cfg.interferogram_network.indexes.is_none()
            && first_or_unset(cfg.interferogram_network.reference_idx)
            && first_or_unset(cfg.phase_linking.output_reference_idx),
        "input_options.screen_incoherent_acquisitions renumbers dates; it cannot be combined \
         with interferogram_network.indexes or a nonzero reference_idx/output_reference_idx"
    );
    anyhow::ensure!(
        !cfg.phase_linking.write_covariance_operator,
        "input_options.screen_incoherent_acquisitions is unavailable with \
         phase_linking.write_covariance_operator"
    );
    Ok(())
}

/// Refuse, before unwrapping, a pair graph the SBAS inversion cannot solve:
/// every date must be reachable from every other through interferograms.
fn ensure_connected_network(pairs: &[(usize, usize)], days: &[f64]) -> Result<()> {
    let components = dolphin_timeseries::network_components(days.len(), pairs);
    if components.len() <= 1 {
        return Ok(());
    }
    let groups: Vec<String> = components
        .iter()
        .map(|dates| {
            let span = |date: usize| format!("{date} (day {})", days[date]);
            match dates.as_slice() {
                [only] => span(*only),
                [first, .., last] => format!("{}..{}", span(*first), span(*last)),
                [] => String::new(),
            }
        })
        .collect();
    anyhow::bail!(
        "interferogram_network is disconnected into {} groups of dates with no pair between them: {}; widen max_bandwidth or max_temporal_baseline to bridge the gap",
        components.len(),
        groups.join(" | ")
    )
}

/// Build the interferogram index pairs from the config and real baselines.
fn network(cfg: &DisplacementWorkflow, days: &[f64]) -> Vec<(usize, usize)> {
    let configured = &cfg.interferogram_network;
    // An entirely unconfigured network means single-reference on date 0, not "no
    // interferograms" — parity with pinned dolphin v0.35.0's
    // `InterferogramNetwork._check_zero_parameters`. Without the fallback a bare
    // config produces zero pairs and the run fails where dolphin's would succeed.
    // v0.42.0 moved this fallback to nearest-3 (`max_bandwidth = 3`), an
    // output-changing default change tracked as issue #25 / PLAYBOOK §Elevated
    // questions; dolphinRust holds the pinned behavior until that is decided.
    let unconfigured = configured.reference_idx.is_none()
        && configured.max_bandwidth.is_none()
        && configured.max_temporal_baseline.is_none()
        && configured.indexes.is_none();
    let net = NetworkConfig {
        reference_idx: match unconfigured {
            true => Some(0),
            false => configured.reference_idx,
        },
        max_bandwidth: configured.max_bandwidth,
        max_temporal_baseline: configured.max_temporal_baseline,
        indexes: configured.indexes.clone(),
    };
    build_network(days.len(), days, &net)
}

/// Unwrap the interferogram network with the configured backend (dispatched
/// through the [`UnwrapBackend`] trait — a 3D spatiotemporal solver can drop in
/// as a new backend without changing this code).
fn unwrap_network(
    cfg: &DisplacementWorkflow,
    pl: ArrayView3<Cf64>,
    pairs: &[(usize, usize)],
    validity_mask: ArrayView2<bool>,
    phase_similarity: Option<ArrayView2<f64>>,
    geotransform: [f64; 6],
    epsg: Option<u32>,
) -> Result<CorrelatedNetworkUnwrap> {
    let (_, rows, cols) = pl.dim();
    anyhow::ensure!(
        validity_mask.dim() == (rows, cols),
        "phase-link validity shape differs from unwrap grid"
    );
    let scratch = cfg.work_directory.join("scratch");
    std::fs::create_dir_all(&scratch)?;
    let configured_mask = analysis_mask(cfg, geotransform, epsg, (rows, cols))?;
    let support = unwrap_support(validity_mask, configured_mask.view());
    let masked_phase = support
        .iter()
        .any(|&kept| !kept)
        .then(|| apply_phase_masks(pl, support.view()));
    let backend = unwrap_backend(cfg, (rows, cols));
    // Bound network unwrap concurrency: N concurrent SNAPHU processes + N scratch
    // sets. Pinning the pool caps peak memory and keeps the block-tiled RSS win.
    let pool = unwrap_pool(cfg.unwrap_options.n_parallel_jobs)?;
    let phases = masked_phase
        .as_ref()
        .map_or_else(|| pl.view(), |values| values.view());
    let interpolation = interpolation_plan(cfg, phase_similarity)?;
    let mut unwrapped = pool.install(|| {
        unwrap_phase_correlated_network(
            backend.as_ref(),
            phases,
            pairs,
            support.view(),
            interpolation.as_ref(),
            &scratch,
        )
    })?;
    // A zero-filled pixel reaches the unwrapper as flat phase and can come back
    // labelled; the loop-closure roots key on labels and would take its zero
    // residual as evidence, so no pixel off support keeps a component.
    mask3_value(&mut unwrapped.output.connected_components, &support, 0);
    Ok(unwrapped)
}

/// Whether pre-unwrap interpolation tests phase similarity (dolphin v0.35.0: a
/// nonzero similarity threshold replaces the correlation test).
fn interpolation_uses_similarity(cfg: &DisplacementWorkflow) -> bool {
    cfg.unwrap_options.run_interpolation
        && cfg
            .unwrap_options
            .preprocess_options
            .interpolation_similarity_threshold
            != 0.0
}

/// The pre-unwrap interpolation the config asks for, if any.
fn interpolation_plan<'a>(
    cfg: &DisplacementWorkflow,
    phase_similarity: Option<ArrayView2<'a, f64>>,
) -> Result<Option<InterpolationPlan<'a>>> {
    if !cfg.unwrap_options.run_interpolation {
        return Ok(None);
    }
    let options = &cfg.unwrap_options.preprocess_options;
    if !interpolation_uses_similarity(cfg) {
        return Ok(Some(InterpolationPlan {
            similarity: None,
            cutoff: options.interpolation_cor_threshold,
            max_radius: options.max_radius,
        }));
    }
    let similarity =
        phase_similarity.context("pre-unwrap interpolation requires the phase-similarity layer")?;
    Ok(Some(InterpolationPlan {
        similarity: Some(similarity),
        cutoff: options.interpolation_similarity_threshold,
        max_radius: options.max_radius,
    }))
}

/// Pixels that reach the unwrapper with their phase-linked value: those the
/// phase-link marked valid and, when the configured mask is applied, those it
/// keeps. Every other pixel is zero-filled before unwrapping.
fn unwrap_support(
    phase_link_validity: ArrayView2<bool>,
    configured_mask: ArrayView2<bool>,
) -> Array2<bool> {
    Array2::from_shape_fn(phase_link_validity.dim(), |point| {
        phase_link_validity[point] && configured_mask[point]
    })
}

fn apply_phase_masks(pl: ArrayView3<Cf64>, support: ArrayView2<bool>) -> Array3<Cf64> {
    let mut values = pl.to_owned();
    for ((row, col), &kept) in support.indexed_iter() {
        if !kept {
            values.slice_mut(s![.., row, col]).fill(Cf64::new(0.0, 0.0));
        }
    }
    values
}

fn analysis_mask(
    cfg: &DisplacementWorkflow,
    geotransform: [f64; 6],
    epsg: Option<u32>,
    shape: (usize, usize),
) -> Result<Array2<bool>> {
    if !cfg.unwrap_options.zero_where_masked {
        return Ok(Array2::from_elem(shape, true));
    }
    let Some(path) = cfg.mask_file.as_ref() else {
        return Ok(Array2::from_elem(shape, true));
    };
    let epsg = epsg.context("mask_file requires a sourced output EPSG")?;
    let mask = read_aligned_raster_window::<u8>(path, geotransform, epsg, shape)
        .context("reading configured aligned mask")?;
    Ok(mask.mapv(|value| value != 0))
}

/// Rayon pool sizing the ifg-network unwrap fan-out. `n_parallel_jobs` is
/// dolphin's knob: `<= 0` means all available cores, else clamp to the core count.
fn unwrap_pool(n_parallel_jobs: i64) -> Result<rayon::ThreadPool> {
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let n = match n_parallel_jobs {
        j if j <= 0 => avail,
        j => (j as usize).min(avail),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .context("building unwrap thread pool")
}

/// Build the unwrap backend from the config: native, tophu or whirlwind when
/// selected, else SNAPHU.
/// `grid` is the unwrap grid `(rows, cols)`, used only for opt-in auto-tiling.
fn unwrap_backend(cfg: &DisplacementWorkflow, grid: (usize, usize)) -> Box<dyn UnwrapBackend> {
    match cfg.unwrap_options.unwrap_method {
        UnwrapMethod::Tophu => Box::new(TophuBackend(tophu_config(cfg))),
        UnwrapMethod::Native => Box::new(NativeUnwrapBackend(native_config(cfg, grid))),
        UnwrapMethod::Whirlwind => Box::new(WhirlwindBackend(WhirlwindConfig::default())),
        _ => Box::new(SnaphuBackend(unwrap_config(cfg, grid))),
    }
}

/// Map the config to the native unwrapper. Native auto-tiles *finely* by default
/// (`native_tiling`): unlike SNAPHU, its per-tile network simplex is superlinear
/// in residues-per-tile, so small tiles slash CPU·s (~8x at 1024^2) with no
/// accuracy loss (the per-region seam reconciliation holds). An explicit
/// `snaphu_options.ntiles` override still wins; conncomp masking uses the
/// `NativeConfig` defaults.
fn native_config(cfg: &DisplacementWorkflow, grid: (usize, usize)) -> NativeConfig {
    let snaphu = &cfg.unwrap_options.snaphu_options;
    let tile = match snaphu.ntiles {
        (1, 1) => native_tiling(grid),
        ntiles => Some(ntiles),
    };
    NativeConfig {
        cost: cost_mode(&snaphu.cost),
        tile,
        ..NativeConfig::default()
    }
}

/// Native auto-tiling: keep every core at least `TARGET_TILE` pixels per axis.
/// The former 48-pixel floor was the microbenchmark throughput optimum, but the
/// MMX1 common-frame live contract exposed unstable seam-graph branches at that
/// granularity (2.90-11.73% cycle disagreement). A 64-pixel floor holds the
/// shipped <=0.5% SNAPHU-parity bar while retaining fine-grained MCF solves.
/// Grids below `2 * TARGET_TILE` per axis stay untiled.
fn native_tiling((rows, cols): (usize, usize)) -> Option<(usize, usize)> {
    const TARGET_TILE: usize = 64;
    let per_axis = |n: usize| (n / TARGET_TILE).max(1);
    let tiles = (per_axis(rows), per_axis(cols));
    (tiles != (1, 1)).then_some(tiles)
}

/// Map the config's SNAPHU options to the unwrap wrapper config. When
/// `auto_tile` is set, `ntiles`/`nproc` are derived from the grid + cores
/// (opt-in; changes numerics), otherwise the explicit config values are used.
fn unwrap_config(cfg: &DisplacementWorkflow, grid: (usize, usize)) -> UnwrapConfig {
    let snaphu = &cfg.unwrap_options.snaphu_options;
    let (ntiles, nproc) = match snaphu.auto_tile {
        true => auto_tiling(grid),
        false => (snaphu.ntiles, snaphu.n_parallel_tiles),
    };
    UnwrapConfig {
        cost: cost_mode(&snaphu.cost),
        init: init_method(&snaphu.init_method),
        ntiles,
        tile_overlap: snaphu.tile_overlap,
        nproc,
        snaphu_path: "snaphu".to_string(),
        // dolphin v0.42 `workflows/displacement.py:run` passes the phase-linking
        // window's looks, and `unwrap/_snaphu_py.py:unwrap_snaphu_py` a 0.001
        // minimum component fraction.
        ncorrlooks: Some(phase_linking_looks(cfg.phase_linking.half_window)),
        min_conncomp_frac: Some(0.001),
    }
}

/// Looks in one phase-linking window, dolphin `HalfWindow.to_looks()` product.
fn phase_linking_looks(half: HalfWindow) -> f64 {
    ((2 * half.y + 1) * (2 * half.x + 1)) as f64
}

/// Conservative auto-tiling: split a large grid so each tile stays `>= MIN_TILE`
/// pixels per side, capping the tile count per axis at the core count, and run
/// the tiles in parallel (`nproc = ntiles_row * ntiles_col`). Grids smaller than
/// `2 * MIN_TILE` on an axis are left untiled, so small scenes are unchanged.
fn auto_tiling((rows, cols): (usize, usize)) -> ((usize, usize), usize) {
    const MIN_TILE: usize = 512;
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let per_axis = |n: usize| (n / MIN_TILE).clamp(1, avail);
    let ntiles = (per_axis(rows), per_axis(cols));
    (ntiles, ntiles.0 * ntiles.1)
}

/// Map the config's tophu options to the multi-scale driver config. dolphin's
/// `TophuOptions` carries no tile overlap; we add a fixed halo (clamped per tile)
/// so the fine pass has boundary context for the 2π-reconciled merge.
fn tophu_config(cfg: &DisplacementWorkflow) -> TophuConfig {
    let t = &cfg.unwrap_options.tophu_options;
    TophuConfig {
        downsample_factor: t.downsample_factor,
        ntiles: t.ntiles,
        tile_overlap: TophuConfig::default().tile_overlap,
        cost: cost_mode(&t.cost),
        init: init_method(&t.init_method),
        snaphu_path: "snaphu".to_string(),
    }
}

/// SNAPHU cost mode from the config string (`defo` → deformation, else smooth).
fn cost_mode(cost: &str) -> CostMode {
    match cost {
        "defo" => CostMode::Defo,
        _ => CostMode::Smooth,
    }
}

/// SNAPHU init method from the config string (`mst` → MST, else MCF).
fn init_method(init: &str) -> InitMethod {
    match init {
        "mst" => InitMethod::Mst,
        _ => InitMethod::Mcf,
    }
}

/// LOS-phase (rad) → displacement (mm) factor `-λ/4π · 1000`, falling back to
/// the Sentinel-1 wavelength when the config supplies none.
fn mm_per_rad(wavelength: Option<f64>) -> f64 {
    -wavelength.unwrap_or(SENTINEL1_WAVELENGTH_M) / (4.0 * std::f64::consts::PI) * 1000.0
}

/// Propagate an independent-pixel approximation through spatial referencing.
/// The selected reference is identically zero; every other pixel receives the
/// reference pixel's temporal variance in quadrature.
fn reference_variance_to_point(variance: &mut Array3<f64>, point: (usize, usize)) {
    let reference: Vec<_> = variance
        .axis_iter(Axis(0))
        .map(|band| band[point])
        .collect();
    for ((date, row, col), value) in variance.indexed_iter_mut() {
        if (row, col) == point {
            *value = 0.0;
        } else {
            *value += reference[date];
        }
    }
}

/// Pixels whose CRLB is usable on every date, i.e. that have a bound at all.
///
/// A singular `Γ` yields a NaN bound — correct, and matched to dolphin v0.42 by
/// `quality_v042_contract`. But a missing bound is missing *information*, not
/// evidence the data is bad, so such a pixel weights uniformly rather than
/// collapsing to zero weight (issue #34).
fn uncertainty_valid(sigma: ArrayView3<f64>) -> Array2<bool> {
    let (dates, rows, cols) = sigma.dim();
    Array2::from_shape_fn((rows, cols), |(r, c)| {
        (0..dates).all(|date| sigma[(date, r, c)].is_finite())
    })
}

/// Uniform weight for a pixel with no usable bound. For a single-reference
/// network the SBAS system is exactly determined, so weights cancel and this is
/// *identical* to the weighted solution; it is only a real estimator change for
/// an over-determined network (`max_bandwidth` set).
const UNIFORM_PRECISION: f64 = 1.0;

fn interferogram_precisions(
    sigma: ArrayView3<f64>,
    pairs: &[(usize, usize)],
    valid: ArrayView2<bool>,
) -> Array3<f64> {
    let (_, rows, cols) = sigma.dim();
    Array3::from_shape_fn((pairs.len(), rows, cols), |(k, r, c)| {
        let (i, j) = pairs[k];
        let variance = sigma[(i, r, c)].powi(2) + sigma[(j, r, c)].powi(2);
        match valid[(r, c)] && variance.is_finite() {
            true => 1.0 / variance.max(1e-12),
            false => UNIFORM_PRECISION,
        }
    })
}

/// Blank a diagonal network-covariance band wherever the pixel has no usable bound.
fn clear_unbounded_uncertainty_2d(
    layer: &mut ndarray::ArrayViewMut2<f64>,
    valid: ArrayView2<bool>,
) {
    ndarray::Zip::from(layer)
        .and(valid)
        .for_each(|value, &usable| {
            if !usable {
                *value = f64::NAN;
            }
        });
}

/// Write the velocity, temporal-coherence, per-date displacement, and (when
/// enabled) per-band CRLB σ + closure-phase rasters as GeoTIFFs, all sharing the
/// resolved geotransform + EPSG.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn write_outputs(
    cfg: &DisplacementWorkflow,
    displacement: ArrayView3<f64>,
    velocity: ArrayView2<f64>,
    velocity_estimator: VelocityEstimator,
    temporal_coherence: ArrayView2<f64>,
    quality: QualityLayers,
    epsg: Option<u32>,
    gt: [f64; 6],
) -> Result<()> {
    let dir = &cfg.work_directory;
    std::fs::create_dir_all(dir)?;
    let write_f32 = |name: &str, a: ArrayView2<f64>| {
        write_raster(&dir.join(name), a.mapv(|v| v as f32).view(), gt, epsg, None)
    };
    let write_f32_with_metadata = |name: &str, a: ArrayView2<f64>, metadata: &[(&str, &str)]| {
        write_raster_with_metadata(
            &dir.join(name),
            a.mapv(|v| v as f32).view(),
            gt,
            epsg,
            None,
            metadata,
        )
    };
    let temporal_support_tags = [
        ("EVIDENCE_SCOPE", "post_gauge_temporal_fit"),
        ("EVIDENCE_ROLE", "fit_support"),
        ("TEMPORAL_GAUGE", "acquisition_0_excluded"),
        ("TEMPORAL_COVARIANCE", "not_modeled"),
        ("CALIBRATION_STATUS", "not_calibrated"),
    ];
    let temporal_diagnostic_tags = [
        ("EVIDENCE_SCOPE", "post_gauge_temporal_fit"),
        ("EVIDENCE_ROLE", "diagnostic_only"),
        ("INFERENTIAL_USE", "prohibited"),
        ("TEMPORAL_GAUGE", "acquisition_0_excluded"),
        ("TEMPORAL_COVARIANCE", "not_modeled"),
        ("CALIBRATION_STATUS", "not_calibrated"),
    ];
    let (velocity_unit, variance_unit) = match cfg.input_options.wavelength {
        Some(_) => ("m/yr", "m^2"),
        None => ("rad/yr", "rad^2"),
    };
    let network_dof_text = quality.network_residual_dof.to_string();
    let network_covariance_tags = [
        ("UNITTYPE", variance_unit),
        (
            "UNCERTAINTY_SCOPE",
            "independent_ifg_parameter_covariance_diagonal_approximation",
        ),
        ("IFG_ERROR_ASSUMPTION", "independent"),
        (
            "SPATIAL_COVARIANCE",
            "target_reference_covariance_not_modeled",
        ),
        (
            "SPATIAL_REFERENCE_PROPAGATION",
            "independent_pixel_variances_added",
        ),
        ("NETWORK_RESIDUAL_DOF", network_dof_text.as_str()),
        ("CALIBRATION_STATUS", "not_calibrated"),
        ("DESCRIPTION", NETWORK_COVARIANCE_NOTE),
    ];
    write_raster_with_metadata(
        &dir.join("velocity.tif"),
        velocity.mapv(|v| v as f32).view(),
        gt,
        epsg,
        None,
        &[
            ("UNITTYPE", velocity_unit),
            ("VELOCITY_ESTIMATOR", velocity_estimator.metadata_value()),
        ],
    )?;
    if let Some(sigma) = quality.velocity_sigma {
        write_raster_with_metadata(
            &dir.join("velocity_sigma.tif"),
            sigma.mapv(|v| v as f32).view(),
            gt,
            epsg,
            None,
            &[
                ("UNITTYPE", velocity_unit),
                ("UNCERTAINTY_COMPONENT", "independent_residual_conditional"),
                ("TEMPORAL_GAUGE", "acquisition_0_excluded"),
                ("TEMPORAL_COVARIANCE", "not_modeled"),
                ("CALIBRATION_STATUS", "uncalibrated_component"),
                ("DESCRIPTION", VELOCITY_CONDITIONAL_SE_NOTE),
            ],
        )?;
    }
    if let Some(diagnostics) = quality.velocity_diagnostics {
        write_f32_with_metadata(
            "velocity_valid_date_count.tif",
            diagnostics.valid_date_count.mapv(f64::from).view(),
            &temporal_support_tags,
        )?;
        write_f32_with_metadata(
            "velocity_regression_rank.tif",
            diagnostics.regression_rank.mapv(f64::from).view(),
            &temporal_support_tags,
        )?;
        write_f32_with_metadata(
            "velocity_regression_dof.tif",
            diagnostics.regression_dof.mapv(f64::from).view(),
            &temporal_support_tags,
        )?;
        write_raster_with_metadata(
            &dir.join("velocity_uncertainty_status.tif"),
            diagnostics
                .uncertainty_status
                .mapv(|status| status as u8)
                .view(),
            gt,
            epsg,
            None,
            &[
                ("EVIDENCE_SCOPE", "post_gauge_temporal_fit"),
                ("EVIDENCE_ROLE", "component_status"),
                ("TEMPORAL_GAUGE", "acquisition_0_excluded"),
                ("TEMPORAL_COVARIANCE", "not_modeled"),
                ("CALIBRATION_STATUS", "uncalibrated_component"),
                ("VALUE_MAP", "0=unavailable;1=iid_conditional"),
            ],
        )?;
        write_f32_with_metadata(
            "velocity_lag1_rho.tif",
            diagnostics.lag1_rho.view(),
            &temporal_diagnostic_tags,
        )?;
        write_f32_with_metadata(
            "velocity_correlation_pair_count.tif",
            diagnostics.correlation_pair_count.mapv(f64::from).view(),
            &temporal_diagnostic_tags,
        )?;
        write_raster_with_metadata(
            &dir.join("velocity_cadence_status.tif"),
            diagnostics
                .cadence_status
                .mapv(|status| status as u8)
                .view(),
            gt,
            epsg,
            None,
            &[
                ("EVIDENCE_SCOPE", "post_gauge_temporal_fit"),
                ("EVIDENCE_ROLE", "diagnostic_only"),
                ("INFERENTIAL_USE", "prohibited"),
                ("TEMPORAL_GAUGE", "acquisition_0_excluded"),
                ("TEMPORAL_COVARIANCE", "not_modeled"),
                ("CALIBRATION_STATUS", "not_calibrated"),
                (
                    "VALUE_MAP",
                    "0=unavailable;1=regular_contiguous;2=irregular;3=missing",
                ),
            ],
        )?;
        write_raster_with_metadata(
            &dir.join("velocity_correlation_available.tif"),
            diagnostics.correlation_available.mapv(u8::from).view(),
            gt,
            epsg,
            None,
            &temporal_diagnostic_tags,
        )?;
        write_f32_with_metadata(
            "velocity_diagnostic_inflation_factor.tif",
            diagnostics.diagnostic_inflation_factor.view(),
            &temporal_diagnostic_tags,
        )?;
        write_f32_with_metadata(
            "velocity_diagnostic_effective_sample_size.tif",
            diagnostics.diagnostic_effective_sample_size.view(),
            &temporal_diagnostic_tags,
        )?;
    }
    if let Some(residual) = quality.timeseries_residual_rms {
        write_f32("timeseries_residual_rms.tif", residual.view())?;
    }
    if let Some(misclosure) = quality.network_misclosure_rms {
        write_f32("network_misclosure_rms.tif", misclosure.view())?;
    }
    write_f32("temporal_coherence.tif", temporal_coherence)?;
    if let Some(coherence) = quality.phase_linking_coherence {
        write_f32("phase_linking_coherence.tif", coherence.view())?;
    }
    if let Some(similarity) = quality.phase_similarity {
        write_f32("phase_similarity.tif", similarity.view())?;
    }
    write_bands(&write_f32, displacement, "displacement")?;
    if let Some(crlb) = quality.crlb_sigma {
        for band in 0..crlb.dim().0 {
            write_raster_with_metadata(
                &dir.join(format!("crlb_sigma_{band:02}.tif")),
                crlb.index_axis(Axis(0), band).mapv(|v| v as f32).view(),
                gt,
                epsg,
                None,
                &[
                    ("UNITTYPE", "rad"),
                    ("UNCERTAINTY_SCALE", "crlb_bound"),
                    ("UNCERTAINTY_SCOPE", "per_ministack_marginal_crlb"),
                    ("TEMPORAL_COVARIANCE", "not_propagated"),
                    ("CALIBRATION_STATUS", "not_calibrated"),
                    ("INFERENCE_READY", "false"),
                    ("DESCRIPTION", CRLB_BOUND_NOTE),
                ],
            )?;
        }
    }
    if let Some(closure) = quality.closure_phase {
        write_bands(&write_f32, closure.view(), "closure_phase")?;
    }
    if let Some(amplitude) = quality.velocity_terms.seasonal_amplitude {
        write_f32("velocity_seasonal_amplitude.tif", amplitude.view())?;
    }
    if let Some(phase) = quality.velocity_terms.seasonal_phase_days {
        write_raster_with_metadata(
            &dir.join("velocity_seasonal_phase_days.tif"),
            phase.mapv(|v| v as f32).view(),
            gt,
            epsg,
            None,
            &[("UNITTYPE", "days")],
        )?;
    }
    for (k, step) in quality.velocity_terms.step_magnitude.iter().enumerate() {
        write_f32(&format!("velocity_step_{k:02}.tif"), step.view())?;
    }
    for (k, relaxation) in quality
        .velocity_terms
        .relaxation_amplitude
        .iter()
        .enumerate()
    {
        write_f32(
            &format!("velocity_relaxation_{k:02}.tif"),
            relaxation.view(),
        )?;
    }
    write_dem_error_layers(dir, &quality.velocity_terms, gt, epsg)?;
    if let Some(qc) = quality.loop_closure {
        write_f32("loop_closure_bad_count.tif", qc.bad_loop_count.view())?;
        write_f32(
            "loop_closure_worst_cycles.tif",
            qc.worst_residual_cycles.view(),
        )?;
        if let Some(correction) = qc.correction.as_ref() {
            write_f32(
                "loop_closure_correction_status.tif",
                correction.status.view(),
            )?;
            write_f32(
                "loop_closure_corrected_count.tif",
                correction.corrected_interferogram_count.view(),
            )?;
        }
    }
    for junction in quality.junction_steps.unwrap_or_default() {
        write_f32_with_metadata(
            &format!("junction_step_cycles_{:02}.tif", junction.summary.epoch),
            junction.step_cycles.view(),
            &[("UNITTYPE", "cycles"), ("DESCRIPTION", JUNCTION_STEP_NOTE)],
        )?;
    }
    if let Some(count) = quality.unwrap_interpolated_count {
        write_raster_with_metadata(
            &dir.join("unwrap_interpolated_count.tif"),
            count.view(),
            gt,
            epsg,
            None,
            &[
                ("UNITTYPE", "count"),
                ("DESCRIPTION", UNWRAP_INTERPOLATED_COUNT_NOTE),
            ],
        )?;
    }
    if let Some(flag) = quality.cycle_step_flag {
        write_raster_with_metadata(
            &dir.join("cycle_step_flag.tif"),
            flag.view(),
            gt,
            epsg,
            None,
            &[("UNITTYPE", "count"), ("DESCRIPTION", CYCLE_STEP_FLAG_NOTE)],
        )?;
    }
    for (k, band) in quality
        .cycle_steps
        .into_iter()
        .flat_map(|steps| steps.axis_iter(Axis(0)).enumerate())
    {
        write_raster_with_metadata(
            &dir.join(format!("cycle_step_{:02}.tif", k + 1)),
            band.mapv(i16::from).view(),
            gt,
            epsg,
            None,
            &[("UNITTYPE", "cycles"), ("DESCRIPTION", CYCLE_STEP_NOTE)],
        )?;
    }
    if let Some(variance) = quality.displacement_variance {
        for band in 0..variance.dim().0 {
            write_raster_with_metadata(
                &dir.join(format!("displacement_variance_{band:02}.tif")),
                variance.index_axis(Axis(0), band).mapv(|v| v as f32).view(),
                gt,
                epsg,
                None,
                &network_covariance_tags,
            )?;
        }
    }
    for band in 0..quality.connected_components.dim().0 {
        write_raster(
            &dir.join(format!("conncomp_{band:02}.tif")),
            quality.connected_components.index_axis(Axis(0), band),
            gt,
            epsg,
            Some(0.0),
        )?;
    }
    Ok(())
}

/// The first burst's input files in date order (the dates the series is built on),
/// used to time-stamp frame corrections. For a multi-burst mosaic this retains
/// the reference burst timing approximation. Mirrors how `days` is taken from the first
/// burst; `groups` is a `BTreeMap`, so `.values().next()` is the first burst.
fn first_burst_files(
    cfg: &DisplacementWorkflow,
    groups: &std::collections::BTreeMap<String, Vec<usize>>,
) -> Vec<PathBuf> {
    groups
        .values()
        .next()
        .map(|idxs| {
            idxs.iter()
                .map(|&i| cfg.cslc_file_list[i].clone())
                .collect()
        })
        .unwrap_or_default()
}

/// Write per-date apparent LOS corrections (meters toward sensor) as `{kind}_NN.tif` COGs.
fn write_correction_outputs(
    cfg: &DisplacementWorkflow,
    corrections: &CorrectionLayers,
    epsg: Option<u32>,
    gt: [f64; 6],
) -> Result<()> {
    let dir = &cfg.work_directory;
    let write_f32 = |name: &str, a: ArrayView2<f64>| {
        write_raster(&dir.join(name), a.mapv(|v| v as f32).view(), gt, epsg, None)
    };
    if let Some(iono) = &corrections.ionosphere {
        write_bands(&write_f32, iono.view(), "ionosphere")?;
    }
    if let Some(tropo) = &corrections.troposphere {
        write_bands(&write_f32, tropo.view(), "troposphere")?;
    }
    if let Some(tide) = &corrections.solid_earth_tide {
        write_bands(&write_f32, tide.view(), "solid_earth_tide")?;
    }
    Ok(())
}

/// In-band note on `crlb_sigma_NN.tif`. The bound is correct and matches dolphin;
/// what it is not is a predictive sigma, and a consumer reading the band without
/// this would have no way to know (#36).
const CRLB_BOUND_NOTE: &str =
    "Per-ministack marginal Cramer-Rao lower bound on phase-linking sigma. The sequential \
     cube changes compressed temporal reference and omits cross-date covariance, so it is a \
     quality diagnostic, not global per-date covariance or predictive uncertainty.";

const NETWORK_COVARIANCE_NOTE: &str =
    "Network-parameter covariance diagonal under an independent-interferogram error \
     assumption. Interferograms sharing acquisitions are correlated, so network residual DOF \
     is algebraic diagnostics rather than independent empirical evidence. Spatial referencing \
     adds target and reference variances but omits their covariance. Do not use this product as \
     calibrated uncertainty.";

const VELOCITY_CONDITIONAL_SE_NOTE: &str =
    "Independent-residual conditional slope standard error from the final corrected and \
     spatially referenced displacement series, excluding the structural acquisition-0 gauge. \
     Temporal covariance and total field calibration are not included.";

/// `dem_error.tif` and, on the sigma-emitting path, `dem_error_sigma.tif`, both
/// in metres relative to the reference point.
fn write_dem_error_layers(
    dir: &std::path::Path,
    terms: &VelocityTermLayers,
    gt: [f64; 6],
    epsg: Option<u32>,
) -> Result<()> {
    if let Some(dem_error) = terms.dem_error_m {
        write_raster_with_metadata(
            &dir.join("dem_error.tif"),
            dem_error.mapv(|v| v as f32).view(),
            gt,
            epsg,
            None,
            &[("UNITTYPE", "m")],
        )?;
    }
    if let Some(sigma) = terms.dem_error_sigma_m {
        write_raster_with_metadata(
            &dir.join("dem_error_sigma.tif"),
            sigma.mapv(|v| v as f32).view(),
            gt,
            epsg,
            None,
            &[
                ("UNITTYPE", "m"),
                ("UNCERTAINTY_COMPONENT", "independent_residual_conditional"),
                ("TEMPORAL_GAUGE", "acquisition_0_excluded"),
                ("TEMPORAL_COVARIANCE", "not_modeled"),
                ("CALIBRATION_STATUS", "uncalibrated_component"),
                ("DESCRIPTION", DEM_ERROR_CONDITIONAL_SE_NOTE),
            ],
        )?;
    }
    Ok(())
}

const DEM_ERROR_CONDITIONAL_SE_NOTE: &str =
    "Independent-residual conditional standard error of the residual DEM-error coefficient \
     (metres, relative to the reference point), from the same design matrix and residuals as \
     velocity_sigma.tif, excluding the structural acquisition-0 gauge. Temporal covariance, the \
     burst-centre baseline geometry and total field calibration are not included.";

const UNWRAP_INTERPOLATED_COUNT_NOTE: &str =
    "Interferograms whose wrapped phase at this pixel was replaced by neighbour \
     interpolation before unwrapping (unwrap_options.run_interpolation). The \
     interpolated phase fed the unwrapper only: published displacement is the \
     pixel's own wrapped phase plus the solved whole-cycle ambiguity, keeps \
     every quality mask, and carries no connected-component label in those \
     interferograms.";

/// The optional per-pixel quality layers written alongside displacement.
struct QualityLayers<'a> {
    /// Algebraic residual degrees of freedom of the SBAS network solve,
    /// `n_interferograms - (n_dates - 1)`.
    network_residual_dof: usize,
    phase_linking_coherence: Option<&'a Array2<f64>>,
    phase_similarity: Option<&'a Array2<f64>>,
    unwrap_interpolated_count: Option<&'a Array2<u32>>,
    crlb_sigma: Option<&'a Array3<f64>>,
    closure_phase: Option<&'a Array3<f64>>,
    displacement_variance: Option<&'a Array3<f64>>,
    network_misclosure_rms: Option<&'a Array2<f64>>,
    timeseries_residual_rms: Option<&'a Array2<f64>>,
    velocity_sigma: Option<&'a Array2<f64>>,
    velocity_diagnostics: Option<&'a VelocityTemporalDiagnostics>,
    connected_components: &'a Array3<u32>,
    /// Seasonal amplitude in displacement units, peak day, and per-step
    /// magnitudes — present only when the time-function model is configured.
    velocity_terms: VelocityTermLayers<'a>,
    /// Post-unwrap loop-closure QC, present only when the gate ran.
    loop_closure: Option<&'a LoopClosureQc>,
    /// Ministack-junction step rasters, present only when
    /// `write_cycle_step_diagnostics` is set.
    junction_steps: Option<&'a [JunctionStep]>,
    /// Per-pixel count of detected whole-cycle steps; always written.
    cycle_step_flag: Option<&'a Array2<u32>>,
    /// Per-date detected steps, present only when `write_cycle_step_diagnostics`
    /// is set.
    cycle_steps: Option<&'a Array3<i8>>,
}

/// Emitted form of [`VelocityTerms`], already scaled to displacement units.
#[derive(Default)]
struct VelocityTermLayers<'a> {
    seasonal_amplitude: Option<&'a Array2<f64>>,
    seasonal_phase_days: Option<&'a Array2<f64>>,
    step_magnitude: &'a [Array2<f64>],
    relaxation_amplitude: &'a [Array2<f64>],
    dem_error_m: Option<&'a Array2<f64>>,
    dem_error_sigma_m: Option<&'a Array2<f64>>,
}

/// Write each band of a `(bands, rows, cols)` layer as `{prefix}_NN.tif`.
fn write_bands(
    write_f32: &impl Fn(&str, ArrayView2<f64>) -> dolphin_io::Result<()>,
    layer: ArrayView3<f64>,
    prefix: &str,
) -> Result<()> {
    for t in 0..layer.dim().0 {
        let band = layer.index_axis(ndarray::Axis(0), t);
        write_f32(&format!("{prefix}_{t:02}.tif"), band)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn publication_masks_restrict_support() {
        let path = std::env::temp_dir().join("configured_publication_mask.tif");
        let geo = GeoInfo {
            epsg: 32611,
            geotransform: [0.0, 30.0, 0.0, 60.0, 0.0, -30.0],
        };
        let mask = ndarray::arr2(&[[1u8, 0], [1, 1]]);
        write_raster(&path, mask.view(), geo.geotransform, Some(geo.epsg), None).unwrap();
        let cfg = DisplacementWorkflow {
            mask_file: Some(path.clone()),
            ..Default::default()
        };
        let mut valid = Array2::from_elem((2, 2), true);
        restrict_publication_mask(&cfg, geo, &mut valid).unwrap();
        assert_eq!(valid, mask.mapv(|v| v == 1));
        // A reference pixel excluded here is no longer an error: `emit_displacement`
        // re-selects the datum among the pixels that survive these masks.
        std::fs::remove_file(path).unwrap();
        // A missing mask raster is still a hard error.
        assert!(restrict_publication_mask(&cfg, geo, &mut valid).is_err());
    }

    use super::*;
    use dolphin_core::config::{
        CompressedSlcPlan, InterferogramNetwork, ShpMethod, VelocityRelaxation,
    };
    use dolphin_core::{HalfWindow, Strides};

    #[test]
    fn temporal_product_uses_only_persisted_post_gauge_displacement_names() {
        let directory = Path::new("/tmp/dolphin-temporal-product-contract");
        let paths = temporal_product_displacement_rasters(directory, 4).unwrap();
        assert_eq!(
            paths,
            [
                directory.join("displacement_00.tif"),
                directory.join("displacement_01.tif"),
                directory.join("displacement_02.tif"),
            ]
        );
        assert!(temporal_product_displacement_rasters(directory, 0).is_err());
    }

    /// Spawn `command` with captured output through
    /// [`dolphin_core::process::spawn_isolated`], so it holds none of this
    /// process's HDF5 file locks (#191).
    fn spawn_isolated(command: &mut std::process::Command) -> std::process::Child {
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        dolphin_core::process::spawn_isolated(command).unwrap()
    }

    /// #191: a child spawned while an HDF5 file is open must not keep that
    /// file's lock, or the parent cannot reopen the file while the child runs.
    #[test]
    fn isolated_child_does_not_hold_hdf5_file_locks() {
        use std::io::Read;
        let _hdf5 = crate::corrections::hdf5_guard();
        let path = std::env::temp_dir().join(format!(
            "dolphin_isolated_child_lock_{}.h5",
            std::process::id()
        ));
        let file = hdf5::File::create(&path).unwrap();
        let mut child = spawn_isolated(
            std::process::Command::new("sh").args(["-c", "echo ready; exec sleep 30"]),
        );
        // The shell prints once its own exec has completed, and `sleep` keeps
        // whatever the shell still holds.
        let mut ready = [0_u8; 6];
        let stdout = child.stdout.as_mut().unwrap();
        stdout.read_exact(&mut ready).unwrap();
        drop(file);
        let reopened = hdf5::File::open_rw(&path).map(drop);
        child.kill().unwrap();
        child.wait().unwrap();
        std::fs::remove_file(&path).unwrap();
        reopened.expect("a live child holds the lock on a file its parent closed");
    }

    fn run_isolated_hdf5_test(name: &str) {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args(["--ignored", "--exact", name, "--test-threads=1"]);
        let child = {
            let _hdf5 = crate::corrections::hdf5_guard();
            spawn_isolated(&mut command)
        };
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "isolated HDF5 contract failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// A config whose velocity path is the unweighted degree-1 fit — the branch
    /// the bounded-trim reference-reselection tests exercise.
    fn unweighted_cfg(correlation_threshold: f64) -> DisplacementWorkflow {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.correlation_threshold = correlation_threshold;
        cfg.timeseries_options.use_coherence_weights = false;
        cfg.timeseries_options.write_velocity_uncertainty = false;
        cfg.timeseries_options.correct_velocity_temporal_correlation = false;
        cfg
    }

    fn seam_burst(phase_offset: f64, coherence: f64) -> BurstLink {
        BurstLink {
            pl: Array3::from_shape_fn((2, 3, 3), |(date, _, _)| {
                Cf64::from_polar(1.0, date as f64 * 0.2 + phase_offset)
            }),
            temp_coh: Array2::from_elem((3, 3), coherence),
            ministack_lengths: vec![2],
            ministack_temporal_coherence: vec![Array2::from_elem((3, 3), coherence)],
            phase_linking_coherence: None,
            crlb_sigma: None,
            closure_phase: None,
            validity_mask: Array2::from_elem((3, 3), true),
            coverage: BurstCoverageProvenance {
                burst_index: 0,
                acquisition_count: 2,
                total_tiles: 1,
                linked_tiles: 1,
                nodata_tiles: 0,
            },
            geo: BurstGeo {
                geo: GeoInfo {
                    epsg: 32611,
                    geotransform: [0.0, 30.0, 0.0, 90.0, 0.0, -30.0],
                },
                rows: 3,
                cols: 3,
            },
            days: vec![0.0, 12.0],
            covariance_output_origin: Some((0, 0)),
            ps: None,
        }
    }

    #[test]
    fn fresh_network_closure_is_invariant_to_interferogram_gauge() {
        let mut cfg = DisplacementWorkflow {
            work_directory: std::env::temp_dir().join(format!(
                "dolphin_closure_gauge_contract_{}",
                std::process::id()
            )),
            ..DisplacementWorkflow::default()
        };
        cfg.cslc_file_list = dated_files(&["20230101", "20230113", "20230125", "20230206"]);
        cfg.interferogram_network.max_bandwidth = Some(2);
        cfg.unwrap_options.unwrap_method = UnwrapMethod::Native;
        cfg.timeseries_options.use_coherence_weights = false;
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        cfg.timeseries_options.write_velocity_uncertainty = true;
        cfg.timeseries_options.reference_point = Some((0, 0));
        let mut burst = seam_burst(0.0, 0.9);
        burst.pl = Array3::from_shape_fn((4, 3, 3), |(date, row, _)| {
            Cf64::from_polar(1.0, date as f64 * (2.0 + row as f64 * 0.1))
        });
        burst.days = vec![0.0, 12.0, 24.0, 36.0];
        burst.coverage.acquisition_count = 4;
        burst.ministack_lengths = vec![4];
        let out = finish_displacement(
            &cfg,
            vec![burst],
            &[],
            None,
            DisplacementOutputPolicy::Full,
            None,
        )
        .expect("consistent spatial gradients must survive arbitrary IFG phase gauges");
        assert!(out.velocity_mm_yr.iter().all(|value| value.is_finite()));
        for ((date, row, _), value) in out.displacement.indexed_iter() {
            assert!(
                (value + (date + 1) as f64 * row as f64 * 0.1).abs() < 1e-5,
                "date={date} row={row} value={value}"
            );
        }
        let qc =
            gdal::Dataset::open(cfg.work_directory.join("loop_closure_bad_count.tif")).unwrap();
        let count = qc.rasterband(1).unwrap().read_band_as::<f64>().unwrap();
        assert!(count.data().iter().all(|&n| n == 0.0));
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    /// The junction support is three look radii on the wider axis (the eo
    /// Fresno geometry: half-window 6x12 over strides 3x6 is a radius of two
    /// output pixels, so a 13x13 support) and never narrower than the plain
    /// 5x5 rule.
    #[test]
    fn junction_cycle_step_support_spans_three_look_radii() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.phase_linking.half_window = HalfWindow { y: 6, x: 12 };
        cfg.output_options.strides = Strides { y: 3, x: 6 };
        assert_eq!(junction_cycle_step_half_window(&cfg), 6);
        cfg.phase_linking.half_window = HalfWindow { y: 5, x: 11 };
        assert_eq!(junction_cycle_step_half_window(&cfg), 6);
        cfg.phase_linking.half_window = HalfWindow { y: 1, x: 1 };
        cfg.output_options.strides = Strides { y: 1, x: 1 };
        assert_eq!(junction_cycle_step_half_window(&cfg), 3);
        cfg.phase_linking.half_window = HalfWindow { y: 0, x: 0 };
        assert_eq!(
            junction_cycle_step_half_window(&cfg),
            DEFAULT_CYCLE_STEP_HALF_WINDOW
        );
    }

    /// The ministack boundaries the planner crossed are diagnosed on the raw
    /// inverted series and always recorded in the provenance; the per-junction
    /// rasters are opt-in.
    #[test]
    fn ministack_junction_steps_reach_provenance_and_opt_in_rasters() {
        let run = |write_rasters: bool| {
            let mut cfg = DisplacementWorkflow {
                work_directory: std::env::temp_dir().join(format!(
                    "dolphin_junction_steps_{write_rasters}_{}",
                    std::process::id()
                )),
                ..DisplacementWorkflow::default()
            };
            cfg.cslc_file_list = dated_files(&["20230101", "20230113", "20230125", "20230206"]);
            cfg.interferogram_network.max_bandwidth = Some(2);
            cfg.unwrap_options.unwrap_method = UnwrapMethod::Native;
            cfg.timeseries_options.use_coherence_weights = false;
            cfg.timeseries_options.reference_point = Some((0, 0));
            cfg.phase_linking.ministack_size = 2;
            cfg.timeseries_options.write_cycle_step_diagnostics = write_rasters;
            let mut burst = seam_burst(0.0, 0.9);
            burst.pl = Array3::from_shape_fn((4, 3, 3), |(date, row, _)| {
                Cf64::from_polar(1.0, date as f64 * (2.0 + row as f64 * 0.1))
            });
            burst.days = vec![0.0, 12.0, 24.0, 36.0];
            burst.coverage.acquisition_count = 4;
            burst.ministack_lengths = vec![4];
            let out = finish_displacement(
                &cfg,
                vec![burst],
                &[],
                None,
                DisplacementOutputPolicy::Full,
                None,
            )
            .unwrap();
            (cfg, out)
        };
        let (cfg, out) = run(false);
        // The fixture pins `timeseries_options.reference_point`.
        let reference = out.geometry_provenance.reference_selection.clone().unwrap();
        let point = (reference.row, reference.col);
        assert_eq!(Some(point), out.reference_point);
        assert_eq!(reference.method, "configured");
        assert_eq!(reference.temporal_coherence, out.temporal_coherence[point]);
        let written_path = cfg
            .work_directory
            .join(crate::provenance::GEOMETRY_PROVENANCE_FILENAME);
        assert!(std::fs::read_to_string(written_path)
            .unwrap()
            .contains("\"reference_selection\""));
        let junctions = out
            .geometry_provenance
            .ministack_junctions
            .expect("junction statistics are always recorded");
        assert_eq!(junctions.ministack_size, 2);
        let epochs: Vec<usize> = junctions.junctions.iter().map(|j| j.epoch).collect();
        assert_eq!(
            epochs,
            vec![2],
            "four dates in ministacks of two cross one boundary"
        );
        assert_eq!(junctions.junctions[0].evaluable_pixels, 9);
        assert_eq!(junctions.junctions[0].fraction_over_quarter_cycle, 0.0);
        assert_eq!(junctions.junctions[0].fraction_integer_cycle, 0.0);
        assert!(!cfg
            .work_directory
            .join("junction_step_cycles_02.tif")
            .exists());
        let cycle_steps = out
            .geometry_provenance
            .cycle_steps
            .expect("cycle-step statistics are always recorded");
        assert_eq!(cycle_steps.flagged_pixels, 0);
        assert_eq!(cycle_steps.half_window, DEFAULT_CYCLE_STEP_HALF_WINDOW);
        assert_eq!(cycle_steps.junction_epochs, vec![2]);
        assert_eq!(
            [cycle_steps.junction_half_window, junctions.half_window],
            [junction_cycle_step_half_window(&cfg); 2]
        );
        let epochs: Vec<usize> = cycle_steps.per_date.iter().map(|d| d.epoch).collect();
        assert_eq!(epochs, vec![1, 2, 3]);
        // A 3x3 frame leaves every pixel at least four same-component
        // neighbours, so every step index judges the whole frame.
        assert!(cycle_steps.per_date.iter().all(|d| d.evaluable_pixels == 9));
        assert_eq!(out.publication_quality.cycle_step_flagged_pixels, 0);
        assert_eq!(out.cycle_step_flag, Array2::<u32>::zeros((3, 3)));
        let flag = dolphin_io::read_raster::<u32>(&cfg.work_directory.join("cycle_step_flag.tif"))
            .unwrap();
        assert_eq!(flag.data, Array2::<u32>::zeros((3, 3)));
        assert!(!cfg.work_directory.join("cycle_step_02.tif").exists());
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();

        let (cfg, _) = run(true);
        let raster =
            dolphin_io::read_raster::<f32>(&cfg.work_directory.join("junction_step_cycles_02.tif"))
                .unwrap();
        assert_eq!(raster.data.dim(), (3, 3));
        // The row gradient of 0.1 rad/date puts every pixel within 0.02 cycle
        // of the component median.
        assert!(raster.data.iter().all(|value| value.abs() < 0.02));
        for epoch in 1..=3 {
            let steps = dolphin_io::read_raster::<i16>(
                &cfg.work_directory
                    .join(format!("cycle_step_{epoch:02}.tif")),
            )
            .unwrap();
            assert_eq!(steps.data, Array2::<i16>::zeros((3, 3)));
        }
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    #[test]
    fn multiburst_leveling_removes_injected_phase_offset() {
        let frame = Array3::from_shape_fn((2, 3, 3), |(date, _, _)| {
            Cf64::from_polar(1.0, date as f64 * 0.2)
        });
        let coherence = Array2::from_elem((3, 3), 0.9);
        let covered = Array2::from_elem((3, 3), true);
        let mut burst = seam_burst(0.7, 0.9);
        level_burst_offsets(&frame, &coherence, &covered, &mut burst, (0, 0), 1, false).unwrap();
        for (actual, expected) in burst.pl.iter().zip(frame.iter()) {
            assert!((*actual - *expected).norm() < 1e-12);
        }
    }

    #[test]
    fn multiburst_leveling_fails_typed_when_stable_support_is_insufficient() {
        let frame = Array3::from_elem((2, 3, 3), Cf64::new(1.0, 0.0));
        let coherence = Array2::from_elem((3, 3), 0.9);
        let covered = Array2::from_elem((3, 3), true);
        let mut burst = seam_burst(0.7, 0.1);
        let error = level_burst_offsets(&frame, &coherence, &covered, &mut burst, (0, 0), 1, false)
            .unwrap_err();
        assert!(matches!(
            error,
            StitchError::InsufficientOffsetSupport { support: 0, .. }
        ));
    }

    #[test]
    fn multiburst_leveling_skips_nodata_but_uses_remaining_overlap() {
        let mut frame = Array3::from_shape_fn((2, 3, 3), |(date, _, _)| {
            Cf64::from_polar(1.0, date as f64 * 0.2)
        });
        frame[(0, 0, 0)] = Cf64::new(f64::NAN, f64::NAN);
        let coherence = Array2::from_elem((3, 3), 0.9);
        let covered = Array2::from_elem((3, 3), true);
        let mut burst = seam_burst(-0.4, 0.9);
        burst.pl[(1, 0, 1)] = Cf64::new(0.0, 0.0);
        level_burst_offsets(&frame, &coherence, &covered, &mut burst, (0, 0), 1, false).unwrap();
        assert!((burst.pl[(0, 1, 1)] - frame[(0, 1, 1)]).norm() < 1e-12);
        assert!((burst.pl[(1, 1, 1)] - frame[(1, 1, 1)]).norm() < 1e-12);
    }

    #[test]
    fn multiburst_complete_overwrite_restores_known_quality() {
        let first = seam_burst(0.0, 0.9);
        let mut partial = seam_burst(0.4, 0.8);
        partial.pl[(0, 0, 0)] = Cf64::new(f64::NAN, f64::NAN);
        partial.coverage.burst_index = 1;
        let mut complete = seam_burst(0.6, 0.7);
        complete.coverage.burst_index = 2;
        let output = stitch_bursts(vec![first, partial, complete], true, false).unwrap();
        assert_eq!(output.temp_coh[(0, 0)], 0.7);
        assert!(output
            .ownership
            .unwrap()
            .slice(s![.., 0, 0])
            .iter()
            .all(|owner| *owner == 2));
    }

    #[test]
    fn multiburst_coherence_follows_complementary_ministack_owners() {
        let mut first = seam_burst(0.0, 0.55);
        first.ministack_lengths = vec![1, 1];
        first.ministack_temporal_coherence = vec![
            Array2::from_elem((3, 3), 0.9),
            Array2::from_elem((3, 3), 0.2),
        ];
        let mut second = seam_burst(0.4, 0.8);
        second.ministack_lengths = vec![1, 1];
        second.ministack_temporal_coherence = vec![
            Array2::from_elem((3, 3), 0.8),
            Array2::from_elem((3, 3), f64::NAN),
        ];
        // Keep enough shared pixels to establish the unchanged scalar seam gauge.
        second.pl[(1, 0, 0)] = Cf64::new(f64::NAN, f64::NAN);
        second.ministack_temporal_coherence[1].fill(0.8);
        second.ministack_temporal_coherence[1][(0, 0)] = f64::NAN;
        second.coverage.burst_index = 1;
        let stitched = stitch_bursts(vec![first, second], true, false).unwrap();
        assert_eq!(stitched.temp_coh[(0, 0)], 0.5);
        assert!(stitched
            .pl
            .slice(s![.., 0, 0])
            .iter()
            .all(|z| z.is_finite()));
        let owners = stitched.ownership.unwrap();
        assert_eq!(owners[(0, 0, 0)], 1);
        assert_eq!(owners[(1, 0, 0)], 0);
    }

    #[test]
    fn multiburst_stitch_does_not_overwrite_finite_overlap_with_nodata() {
        let first = seam_burst(0.0, 0.9);
        let expected = first.pl[(0, 0, 0)];
        let mut second = seam_burst(0.4, 0.9);
        second.pl[(0, 0, 0)] = Cf64::new(f64::NAN, f64::NAN);
        second.temp_coh[(0, 0)] = f64::NAN;
        second.validity_mask[(0, 0)] = false;
        second.coverage.burst_index = 1;
        let stitched = stitch_bursts(vec![first, second], true, false).unwrap();
        assert_eq!(stitched.pl[(0, 0, 0)], expected);
        assert!(stitched.temp_coh[(0, 0)].is_nan());
        assert!(stitched.validity_mask[(0, 0)]);
        let ownership = stitched.ownership.unwrap();
        assert_eq!(ownership[(0, 0, 0)], 0);
        assert_eq!(ownership[(1, 0, 0)], 1);
        assert_eq!(stitched.seam_rotations.unwrap().len(), 2);
        assert_eq!(
            crate::spatial_reference_covariance_output::same_constant_owner(
                ownership.view(),
                (0, 0),
                (0, 1),
            ),
            None,
            "date-varying overlap ownership must abstain"
        );
    }

    #[test]
    fn disabled_covariance_capture_does_not_retain_frame_lineage() {
        let stitched = stitch_bursts(vec![seam_burst(0.0, 0.9)], false, false).unwrap();
        assert!(stitched.ownership.is_none());
        let corrected = stitch_bursts(vec![seam_burst(0.0, 0.9)], false, true).unwrap();
        assert!(corrected.ownership.is_some());
        assert!(corrected.burst_output_mappings.is_none());
        assert!(stitched.seam_rotations.is_none());
    }

    #[test]
    fn covariance_retains_the_exact_post_loop_qc_l2_observation_branch() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.method = TimeseriesMethod::L2;
        cfg.timeseries_options.use_coherence_weights = false;
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        let pairs = vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)];
        let phase = [0.0, 1.3, 2.9, 4.1];
        // 16 pixels (the root floor) closing exactly, and one whose (1, 2)
        // interferogram carries a cycle error the loop QC masks.
        let mut dphi = Array3::from_shape_fn((pairs.len(), 4, 4), |(k, _, _)| {
            let (i, j) = pairs[k];
            phase[j] - phase[i]
        });
        dphi[(2, 0, 1)] += std::f64::consts::TAU;
        let components = Array3::from_elem(dphi.dim(), 1);
        let (inversion, qc, _) =
            solve_time_series(&cfg, dphi, components.view(), &pairs, None, true, |_| {
                Ok(None)
            })
            .unwrap();
        assert!(qc.is_some());
        let retained = inversion.fixed_l2_inputs.unwrap();
        assert_eq!(
            retained
                .pixel_map((0, 0))
                .unwrap()
                .valid_observation_indices(),
            &[0, 1, 2, 3, 4]
        );
        assert_eq!(
            retained
                .pixel_map((0, 1))
                .unwrap()
                .valid_observation_indices(),
            &[0, 1, 3, 4]
        );
    }
    #[test]
    fn proc_status_memory_parser_is_bounded_and_path_free() {
        let status = "Name:\tdolphin\nVmHWM:\t  65432 kB\nVmRSS:\t  54321 kB\n";
        assert_eq!(parse_memory_kib(status), (54_321, 65_432));
        assert_eq!(parse_memory_kib("Name:\tdolphin\n"), (0, 0));
    }

    #[test]
    fn bounded_trim_keeps_corrections_and_static_geometry_aligned() {
        let values = Array3::from_shape_fn((2, 6, 8), |(t, r, c)| (t * 100 + r * 10 + c) as f64);
        let geometry = LosGeometry {
            east: Array2::from_shape_fn((6, 8), |(r, c)| (r * 10 + c) as f64),
            north: Array2::from_shape_fn((6, 8), |(r, c)| -(r as f64 * 10.0 + c as f64)),
            up: Array2::from_elem((6, 8), 0.8),
        };
        let mut corrections = CorrectionLayers {
            ionosphere: Some(values.clone()),
            troposphere: Some(values),
            solid_earth_tide: None,
            plate_motion: None,
            ionosphere_velocity_sigma: None,
            los_geometry: Some(geometry),
        };
        let target = BlockIndices {
            row_start: 2,
            row_stop: 5,
            col_start: 3,
            col_stop: 7,
        };
        trim_corrections(&mut corrections, target);
        let ionosphere = corrections.ionosphere.unwrap();
        let los = corrections.los_geometry.unwrap();
        assert_eq!(ionosphere.dim(), (2, 3, 4));
        assert_eq!(los.east.dim(), (3, 4));
        assert_eq!(ionosphere[(1, 0, 0)], 123.0);
        assert_eq!(los.east[(0, 0)], 23.0);
        assert_eq!(los.north[(2, 3)], -46.0);
    }

    #[test]
    #[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
    fn validity_mask_propagates_nodata_through_every_output_layer() {
        let mut validity_mask = Array2::from_elem((2, 2), true);
        validity_mask[(0, 0)] = false;
        let mut velocity = Array2::from_elem((2, 2), 1.0);
        velocity[(1, 1)] = f64::NAN;
        let mut displacement = Array3::from_elem((2, 2, 2), 1.0);
        displacement[(1, 0, 1)] = f64::MAX;
        let mut products = SpatialProducts {
            disp_rad_uncorrected: None,
            disp_rad: displacement,
            vel_rad: velocity,
            velocity_estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
            velocity_model: VelocityModel::default(),
            velocity_terms: VelocityTerms {
                seasonal_amplitude_rad: Some(Array2::from_elem((2, 2), 1.0)),
                seasonal_phase_days: Some(Array2::from_elem((2, 2), 2.0)),
                step_magnitude_rad: vec![
                    Array2::from_elem((2, 2), 3.0),
                    Array2::from_elem((2, 2), 4.0),
                ],
                relaxation_amplitude_rad: vec![Array2::from_elem((2, 2), 5.0)],
                dem_error_m: Some(Array2::from_elem((2, 2), 6.0)),
                dem_error_sigma_m: Some(Array2::from_elem((2, 2), 7.0)),
            },
            loop_closure: Some(LoopClosureQc {
                bad_loop_count: Array2::from_elem((2, 2), 1.0),
                evaluable_loop_count: Array2::from_elem((2, 2), 2.0),
                worst_residual_cycles: Array2::from_elem((2, 2), 3.0),
                unjudged_small_triple_pixels: 0,
                small_root_triples: 0,
                masked_interferograms: Array3::from_elem((1, 2, 2), true),
                correction: Some(dolphin_timeseries::LoopClosureCorrection {
                    status: Array2::from_elem(
                        (2, 2),
                        f64::from(PixelCorrection::Unevaluable as u8),
                    ),
                    corrected_interferogram_count: Array2::from_elem((2, 2), 4.0),
                    corrected_per_band: Vec::new(),
                }),
            }),
            junctions: Vec::new(),
            cycle_steps: CycleStepDetection::unjudged(2, 2),
            temporal_coherence: Array2::from_elem((2, 2), 1.0),
            validity_mask,
            burst_coverage: Vec::new(),
            phase_linking_coherence: Some(Array2::from_elem((2, 2), 1.0)),
            phase_similarity: Some(Array2::from_elem((2, 2), 1.0)),
            unwrap_interpolated_count: None,
            crlb_sigma: Some(Array3::from_elem((2, 2, 2), 1.0)),
            closure_phase: Some(Array3::from_elem((1, 2, 2), 1.0)),
            corrections: CorrectionLayers {
                ionosphere: Some(Array3::from_elem((2, 2, 2), 1.0)),
                troposphere: Some(Array3::from_elem((2, 2, 2), 1.0)),
                solid_earth_tide: None,
                plate_motion: None,
                ionosphere_velocity_sigma: None,
                los_geometry: Some(LosGeometry {
                    east: Array2::from_elem((2, 2), 1.0),
                    north: Array2::from_elem((2, 2), 1.0),
                    up: Array2::from_elem((2, 2), 1.0),
                }),
            },
            geotransform: [0.0; 6],
            reference_point: None,
            reference_selection: None,
            posterior_variance_rad: Some(Array3::from_elem((2, 2, 2), 1.0)),
            network_misclosure_rad: Some(Array2::from_elem((2, 2), 1.0)),
            timeseries_residual_rad: Some(Array2::from_elem((2, 2), 1.0)),
            velocity_sigma_rad: Some(Array2::from_elem((2, 2), 1.0)),
            velocity_diagnostics: Some(VelocityTemporalDiagnostics {
                valid_date_count: Array2::from_elem((2, 2), 8),
                regression_rank: Array2::from_elem((2, 2), 2),
                regression_dof: Array2::from_elem((2, 2), 6),
                uncertainty_status: Array2::from_elem(
                    (2, 2),
                    VelocityUncertaintyStatus::IidConditional,
                ),
                lag1_rho: Array2::from_elem((2, 2), 0.5),
                correlation_pair_count: Array2::from_elem((2, 2), 7),
                cadence_status: Array2::from_elem((2, 2), VelocityCadenceStatus::RegularContiguous),
                correlation_available: Array2::from_elem((2, 2), true),
                diagnostic_inflation_factor: Array2::from_elem((2, 2), 1.5),
                diagnostic_effective_sample_size: Array2::from_elem((2, 2), 4.0),
            }),
            interferogram_pairs: Vec::new(),
            unwrap_connected_components: Array3::from_elem((2, 2, 2), 1),
            production_covariance: None,
        };

        products.apply_validity_mask();

        for (row, col) in [(0, 0), (0, 1), (1, 1)] {
            assert!(!products.validity_mask[(row, col)]);
            assert!(products.vel_rad[(row, col)].is_nan());
            assert!(products.temporal_coherence[(row, col)].is_nan());
            assert!(products.phase_similarity.as_ref().unwrap()[(row, col)].is_nan());
            assert!(products.phase_linking_coherence.as_ref().unwrap()[(row, col)].is_nan());
            assert!(products.network_misclosure_rad.as_ref().unwrap()[(row, col)].is_nan());
            assert!(products.timeseries_residual_rad.as_ref().unwrap()[(row, col)].is_nan());
            assert!(products.velocity_sigma_rad.as_ref().unwrap()[(row, col)].is_nan());
            let diagnostics = products.velocity_diagnostics.as_ref().unwrap();
            assert_eq!(diagnostics.valid_date_count[(row, col)], 0);
            assert_eq!(
                diagnostics.uncertainty_status[(row, col)],
                VelocityUncertaintyStatus::Unavailable
            );
            assert!(!diagnostics.correlation_available[(row, col)]);
            assert!(diagnostics.lag1_rho[(row, col)].is_nan());
            assert!(products
                .velocity_terms
                .seasonal_amplitude_rad
                .as_ref()
                .unwrap()[(row, col)]
                .is_nan());
            assert!(products
                .velocity_terms
                .seasonal_phase_days
                .as_ref()
                .unwrap()[(row, col)]
                .is_nan());
            assert!(products
                .velocity_terms
                .step_magnitude_rad
                .iter()
                .all(|layer| layer[(row, col)].is_nan()));
            assert!(products
                .velocity_terms
                .relaxation_amplitude_rad
                .iter()
                .all(|layer| layer[(row, col)].is_nan()));
            assert!(products.velocity_terms.dem_error_m.as_ref().unwrap()[(row, col)].is_nan());
            assert!(
                products.velocity_terms.dem_error_sigma_m.as_ref().unwrap()[(row, col)].is_nan()
            );
            // Loop-closure QC describes the analysed grid (#224): the gate is
            // part of the publication mask, so masking these layers would hide
            // why a pixel was dropped.
            let loop_closure = products.loop_closure.as_ref().unwrap();
            assert_eq!(loop_closure.bad_loop_count[(row, col)], 1.0);
            assert_eq!(loop_closure.evaluable_loop_count[(row, col)], 2.0);
            assert_eq!(loop_closure.worst_residual_cycles[(row, col)], 3.0);
            let correction = loop_closure.correction.as_ref().unwrap();
            assert_eq!(
                correction.status[(row, col)],
                f64::from(PixelCorrection::Unevaluable as u8)
            );
            assert_eq!(correction.corrected_interferogram_count[(row, col)], 4.0);
            for band in 0..2 {
                assert!(products.disp_rad[(band, row, col)].is_nan());
                assert!(products.crlb_sigma.as_ref().unwrap()[(band, row, col)].is_nan());
                assert!(
                    products.posterior_variance_rad.as_ref().unwrap()[(band, row, col)].is_nan()
                );
                assert!(
                    products.corrections.ionosphere.as_ref().unwrap()[(band, row, col)].is_nan()
                );
                assert!(
                    products.corrections.troposphere.as_ref().unwrap()[(band, row, col)].is_nan()
                );
                assert_eq!(products.unwrap_connected_components[(band, row, col)], 0);
            }
            assert!(products.closure_phase.as_ref().unwrap()[(0, row, col)].is_nan());
            let geometry = products.corrections.los_geometry.as_ref().unwrap();
            assert!(geometry.east[(row, col)].is_nan());
            assert!(geometry.north[(row, col)].is_nan());
            assert!(geometry.up[(row, col)].is_nan());
        }
        assert!(products.validity_mask[(1, 0)]);
        assert_eq!(products.vel_rad[(1, 0)], 1.0);
        assert_eq!(
            products
                .velocity_terms
                .seasonal_amplitude_rad
                .as_ref()
                .unwrap()[(1, 0)],
            1.0
        );
        assert_eq!(
            products.loop_closure.as_ref().unwrap().bad_loop_count[(1, 0)],
            1.0
        );
    }

    #[test]
    fn bounded_trim_reselects_a_target_valid_reference_when_original_is_in_halo() {
        let mut products = SpatialProducts {
            disp_rad_uncorrected: None,
            disp_rad: Array3::from_shape_fn((2, 6, 8), |(date, row, col)| {
                date as f64 + row as f64 * 0.1 + col as f64 * 0.01
            }),
            vel_rad: Array2::zeros((6, 8)),
            velocity_estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
            velocity_model: VelocityModel::default(),
            velocity_terms: VelocityTerms::default(),
            loop_closure: Some(LoopClosureQc {
                bad_loop_count: Array2::from_shape_fn((6, 8), |(row, col)| (row * 10 + col) as f64),
                evaluable_loop_count: Array2::from_elem((6, 8), 2.0),
                worst_residual_cycles: Array2::from_elem((6, 8), 0.25),
                unjudged_small_triple_pixels: 0,
                small_root_triples: 0,
                masked_interferograms: Array3::from_elem((1, 6, 8), false),
                correction: None,
            }),
            junctions: Vec::new(),
            cycle_steps: CycleStepDetection::unjudged(6, 8),
            temporal_coherence: Array2::from_elem((6, 8), 0.9),
            validity_mask: Array2::from_elem((6, 8), true),
            burst_coverage: Vec::new(),
            phase_linking_coherence: None,
            phase_similarity: Some(Array2::from_elem((6, 8), 0.75)),
            unwrap_interpolated_count: None,
            crlb_sigma: None,
            closure_phase: None,
            corrections: CorrectionLayers {
                ionosphere: None,
                troposphere: None,
                solid_earth_tide: None,
                plate_motion: None,
                ionosphere_velocity_sigma: None,
                los_geometry: None,
            },
            geotransform: [0.0, 30.0, 0.0, 180.0, 0.0, -30.0],
            reference_point: Some((0, 0)),
            reference_selection: Some(ReferenceSelection::CONFIGURED),
            posterior_variance_rad: None,
            network_misclosure_rad: None,
            timeseries_residual_rad: None,
            velocity_sigma_rad: None,
            velocity_diagnostics: None,
            interferogram_pairs: Vec::new(),
            unwrap_connected_components: Array3::zeros((0, 6, 8)),
            production_covariance: None,
        };
        let target = BlockIndices {
            row_start: 2,
            row_stop: 5,
            col_start: 3,
            col_stop: 7,
        };
        let mut cfg = unweighted_cfg(0.5);
        cfg.timeseries_options.write_velocity_uncertainty = true;
        products.trim(target, &[0.0, 12.0, 24.0], &cfg).unwrap();
        products.apply_validity_mask();
        assert_eq!(products.phase_similarity.as_ref().unwrap().dim(), (3, 4));
        let reference = products.reference_point.expect("target reference");
        assert!(reference.0 < 3 && reference.1 < 4);
        assert!(products
            .disp_rad
            .slice(s![.., reference.0, reference.1])
            .iter()
            .all(|value| value.abs() < 1e-12));
        let diagnostics = products.velocity_diagnostics.as_ref().unwrap();
        assert_eq!(diagnostics.valid_date_count.dim(), (3, 4));
        assert_eq!(diagnostics.valid_date_count[(0, 0)], 2);
        assert!(products.velocity_sigma_rad.as_ref().unwrap()[reference].is_nan());
        let qc = products.loop_closure.as_ref().unwrap();
        assert_eq!(qc.bad_loop_count.dim(), (3, 4));
        assert_eq!(qc.evaluable_loop_count.dim(), (3, 4));
        assert_eq!(qc.worst_residual_cycles.dim(), (3, 4));
        assert_eq!(qc.masked_interferograms.dim(), (1, 3, 4));
        assert_eq!(qc.bad_loop_count[(0, 0)], 23.0);
    }

    #[test]
    fn bounded_trim_rejects_target_without_a_displacement_valid_reference() {
        let mut displacement = Array3::zeros((2, 4, 4));
        displacement.slice_mut(s![.., 1..4, 1..4]).fill(f64::NAN);
        let mut products = SpatialProducts {
            disp_rad_uncorrected: None,
            disp_rad: displacement,
            vel_rad: Array2::zeros((4, 4)),
            velocity_estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
            velocity_model: VelocityModel::default(),
            velocity_terms: VelocityTerms::default(),
            loop_closure: None,
            junctions: Vec::new(),
            cycle_steps: CycleStepDetection::unjudged(4, 4),
            temporal_coherence: Array2::from_elem((4, 4), 0.9),
            validity_mask: Array2::from_elem((4, 4), true),
            burst_coverage: Vec::new(),
            phase_linking_coherence: None,
            phase_similarity: None,
            unwrap_interpolated_count: None,
            crlb_sigma: None,
            closure_phase: None,
            corrections: CorrectionLayers {
                ionosphere: None,
                troposphere: None,
                solid_earth_tide: None,
                plate_motion: None,
                ionosphere_velocity_sigma: None,
                los_geometry: None,
            },
            geotransform: [0.0, 30.0, 0.0, 120.0, 0.0, -30.0],
            reference_point: Some((0, 0)),
            reference_selection: Some(ReferenceSelection::CONFIGURED),
            posterior_variance_rad: None,
            network_misclosure_rad: None,
            timeseries_residual_rad: None,
            velocity_sigma_rad: None,
            velocity_diagnostics: None,
            interferogram_pairs: Vec::new(),
            unwrap_connected_components: Array3::zeros((0, 4, 4)),
            production_covariance: None,
        };
        let error = products
            .trim(
                BlockIndices {
                    row_start: 1,
                    row_stop: 4,
                    col_start: 1,
                    col_stop: 4,
                },
                &[0.0, 12.0, 24.0],
                &unweighted_cfg(0.5),
            )
            .unwrap_err();
        assert!(error.to_string().contains(
            "no displacement-valid pixel meeting the configured reference coherence threshold"
        ));
    }

    #[test]
    fn configured_reference_translates_from_full_frame_to_analysis() {
        let plan = BoundedPlan {
            windows: Vec::new(),
            target_in_analysis: BlockIndices {
                row_start: 2,
                row_stop: 8,
                col_start: 3,
                col_stop: 9,
            },
            provenance: crate::crop::ProcessingBoundsProvenance {
                processing_method: crate::crop::AOI_PROCESSING_METHOD.into(),
                processing_method_version: crate::crop::AOI_PROCESSING_VERSION.into(),
                requested_target_bounds: [0.0; 4],
                requested_bounds_epsg: 32611,
                actual_output_bounds: [0.0; 4],
                actual_analysis_bounds: [0.0; 4],
                actual_read_bounds: [0.0; 4],
                output_epsg: 32611,
                target_pixel_offset: [12, 23],
                analysis_pixel_offset: [10, 20],
                analysis_halo_pixels: [2, 3],
                halo_policy_version: crate::crop::HALO_POLICY_VERSION.into(),
                native_reads: Vec::new(),
                unwrap_components: None,
            },
        };
        assert_eq!(
            configured_analysis_reference(Some((14, 25)), Some(&plan), (10, 12)).unwrap(),
            Some((4, 5))
        );
        assert!(configured_analysis_reference(Some((9, 25)), Some(&plan), (10, 12)).is_err());
    }

    #[test]
    fn aligned_mask_crs_mismatch_fails_explicitly() {
        let path = std::env::temp_dir().join("dolphin_bounds_wrong_crs_mask.tif");
        let mask = Array2::from_elem((8, 8), 1_u8);
        write_raster(
            &path,
            mask.view(),
            [0.0, 30.0, 0.0, 240.0, 0.0, -30.0],
            Some(32610),
            Some(0.0),
        )
        .unwrap();
        let mut cfg = DisplacementWorkflow {
            mask_file: Some(path),
            ..Default::default()
        };
        cfg.unwrap_options.zero_where_masked = true;
        let error = analysis_mask(
            &cfg,
            [0.0, 30.0, 0.0, 240.0, 0.0, -30.0],
            Some(32611),
            (8, 8),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("differs from target EPSG"));
    }

    #[test]
    fn sole_valid_pixel_in_dropped_stride_remainder_fails_precompute() {
        let path = std::env::temp_dir().join(format!(
            "dolphin_stride_remainder_mask_{}.tif",
            std::process::id()
        ));
        let mut values = Array2::zeros((5, 5));
        values[(4, 4)] = 1.0_f64;
        let geotransform = [0.0, 30.0, 0.0, 150.0, 0.0, -30.0];
        write_raster(&path, values.view(), geotransform, Some(32611), Some(0.0)).unwrap();
        let reader = BurstMaskReader {
            path: path.clone(),
            geotransform,
            epsg: 32611,
            shape: (5, 5),
        };
        let error = preflight_mask_semantics(&reader, (4, 4)).unwrap_err();
        assert!(error.to_string().contains(&path.display().to_string()));
        assert!(
            error
                .to_string()
                .contains("has no valid pixel in the processed burst window"),
            "{error}"
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn semantic_fingerprint_includes_trailing_stride_support() {
        let base = std::env::temp_dir().join(format!(
            "dolphin_stride_remainder_identity_{}",
            std::process::id()
        ));
        let first_path = base.with_extension("first.tif");
        let second_path = base.with_extension("second.tif");
        let geotransform = [0.0, 30.0, 0.0, 150.0, 0.0, -30.0];
        let mut first = Array2::zeros((5, 5));
        first[(0, 0)] = 1.0_f64;
        let mut second = first.clone();
        second[(4, 4)] = 1.0;
        write_raster(
            &first_path,
            first.view(),
            geotransform,
            Some(32611),
            Some(0.0),
        )
        .unwrap();
        write_raster(
            &second_path,
            second.view(),
            geotransform,
            Some(32611),
            Some(0.0),
        )
        .unwrap();
        let reader = |path: &Path| BurstMaskReader {
            path: path.to_path_buf(),
            geotransform,
            epsg: 32611,
            shape: (5, 5),
        };
        let first_fingerprint = preflight_mask_semantics(&reader(&first_path), (4, 4)).unwrap();
        let second_fingerprint = preflight_mask_semantics(&reader(&second_path), (4, 4)).unwrap();
        assert_ne!(first_fingerprint, second_fingerprint);
        std::fs::remove_file(first_path).unwrap();
        std::fs::remove_file(second_path).unwrap();
    }

    #[test]
    fn mask_is_not_read_when_zero_where_masked_is_false() {
        let cfg = DisplacementWorkflow {
            mask_file: Some(std::env::temp_dir().join("does-not-exist.tif")),
            ..Default::default()
        };
        let mask = analysis_mask(
            &cfg,
            [0.0, 30.0, 0.0, 240.0, 0.0, -30.0],
            Some(32611),
            (8, 8),
        )
        .unwrap();
        assert!(mask.iter().all(|&value| value));
    }

    #[test]
    fn unwrap_mask_without_configured_raster_preserves_structural_support() {
        let cfg = DisplacementWorkflow::default();
        let mask = analysis_mask(
            &cfg,
            [0.0, 30.0, 0.0, 60.0, 0.0, -30.0],
            Some(32611),
            (2, 2),
        )
        .unwrap();
        let validity = ndarray::array![[true, false], [true, true]];
        assert_eq!(unwrap_support(validity.view(), mask.view()), validity);
    }

    #[test]
    fn posterior_uncertainty_supports_unweighted_l2_and_rejects_l1() {
        let incidence = ndarray::array![[1.0], [1.0]];
        let dphi = Array3::from_shape_vec((2, 1, 1), vec![1.0, 2.0]).unwrap();
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.method = TimeseriesMethod::L2;
        cfg.timeseries_options.use_coherence_weights = false;
        cfg.timeseries_options.write_posterior_uncertainty = true;
        let output =
            invert_time_series(&cfg, incidence.view(), dphi.view(), None, &[(0, 1)], false)
                .expect("unweighted posterior");
        assert!(output.posterior_variance.is_some());
        cfg.timeseries_options.method = TimeseriesMethod::L1;
        let error = invert_time_series(&cfg, incidence.view(), dphi.view(), None, &[(0, 1)], false)
            .err()
            .expect("L1 must reject posterior output");
        assert!(error.to_string().contains("only for L2"));
    }

    #[test]
    fn corrections_precede_the_final_spatial_reference() {
        let mut displacement =
            Array3::from_shape_vec((2, 1, 2), vec![10.0, 3.0, 20.0, 5.0]).unwrap();
        let corrections = Array3::from_shape_vec((2, 1, 2), vec![1.0, 4.0, 2.0, 1.0]).unwrap();

        let (_, _, uncorrected) = correct_then_reference(
            &mut displacement,
            true,
            |series| {
                *series -= &corrections;
                Ok(CorrectionLayers {
                    ionosphere: None,
                    troposphere: None,
                    solid_earth_tide: None,
                    plate_motion: None,
                    ionosphere_velocity_sigma: None,
                    los_geometry: None,
                })
            },
            |_| Ok(Some(((0, 1), ReferenceSelection::CONFIGURED))),
        )
        .unwrap();

        assert_eq!(
            displacement,
            Array3::from_shape_vec((2, 1, 2), vec![10.0, 0.0, 14.0, 0.0]).unwrap()
        );
        assert_eq!(
            uncorrected,
            Some(Array3::from_shape_vec((2, 1, 2), vec![7.0, 0.0, 15.0, 0.0]).unwrap()),
            "the uncorrected copy keeps the corrected series' spatial reference"
        );
    }

    fn reference_options(method: ReferenceSelectionMethod) -> TimeseriesOptions {
        TimeseriesOptions {
            correlation_threshold: 0.5,
            reference_selection: method,
            ..TimeseriesOptions::default()
        }
    }

    const BOTH_REFERENCE_METHODS: [ReferenceSelectionMethod; 2] = [
        ReferenceSelectionMethod::LargestComponentCentroid,
        ReferenceSelectionMethod::CoherentSupport,
    ];

    #[test]
    fn automatic_reference_skips_a_nonfinite_displacement_candidate() {
        let quality = Array2::from_elem((5, 5), 0.9);
        let validity = Array2::from_elem((5, 5), true);
        let components = Array3::<u32>::ones((2, 5, 5));
        let mut displacement = Array3::from_elem((3, 5, 5), 1.0);
        displacement[(1, 2, 2)] = f64::NAN;

        for method in BOTH_REFERENCE_METHODS {
            let (reference, _) = select_valid_reference_point(
                &reference_options(method),
                EdgeHalo::NONE,
                quality.view(),
                validity.view(),
                displacement.view(),
                components.view(),
            )
            .expect("another coherent finite reference remains");

            assert_ne!(reference, (2, 2), "{method:?}");
            assert!(reference_pixel_is_valid(
                validity.view(),
                displacement.view(),
                reference
            ));
        }
    }

    #[test]
    fn automatic_reference_abstains_when_every_displacement_candidate_is_invalid() {
        let quality = Array2::from_elem((3, 3), 0.9);
        let validity = Array2::from_elem((3, 3), true);
        let components = Array3::<u32>::ones((2, 3, 3));
        let displacement = Array3::from_elem((2, 3, 3), f64::NAN);

        for method in BOTH_REFERENCE_METHODS {
            assert_eq!(
                select_valid_reference_point(
                    &reference_options(method),
                    EdgeHalo::NONE,
                    quality.view(),
                    validity.view(),
                    displacement.view(),
                    components.view(),
                ),
                None,
                "{method:?}"
            );
        }
    }

    /// Regression: with `largest_component_centroid` the workflow picks exactly
    /// what it picked before `coherent_support` existed (pins recorded from the
    /// pre-change code on this fixture), whatever the coherence floor says.
    #[test]
    fn legacy_reference_option_reproduces_the_original_choice() {
        let mut quality =
            Array2::from_shape_fn((12, 15), |(r, c)| ((r * 7 + c * 13) % 17) as f64 / 17.0);
        quality[(5, 6)] = f64::NAN;
        quality[(0, 0)] = f64::NAN;
        let validity = Array2::from_elem((12, 15), true);
        let components = Array3::<u32>::ones((3, 12, 15));
        let displacement = Array3::<f64>::zeros((2, 12, 15));
        for (threshold, expected) in [(0.2, (6, 7)), (0.5, (1, 2)), (0.8, (0, 5))] {
            let options = TimeseriesOptions {
                correlation_threshold: threshold,
                reference_selection: ReferenceSelectionMethod::LargestComponentCentroid,
                reference_coherence_floor: 0.1,
                ..TimeseriesOptions::default()
            };
            let (point, selection) = select_valid_reference_point(
                &options,
                EdgeHalo::NONE,
                quality.view(),
                validity.view(),
                displacement.view(),
                components.view(),
            )
            .unwrap();
            assert_eq!(point, expected, "threshold {threshold}");
            assert_eq!(selection, ReferenceSelection::LARGEST_COMPONENT_CENTROID);
        }
    }

    /// With no pixel above the floor, `coherent_support` returns the legacy
    /// choice and records that it fell back.
    #[test]
    fn coherent_support_falls_back_to_the_legacy_rule_and_records_it() {
        let mut quality = Array2::from_elem((5, 7), 0.6);
        quality[(0, 0)] = 0.84;
        let validity = Array2::from_elem((5, 7), true);
        let components = Array3::<u32>::ones((2, 5, 7));
        let displacement = Array3::<f64>::zeros((2, 5, 7));
        let options = reference_options(ReferenceSelectionMethod::CoherentSupport);
        let (point, selection) = select_valid_reference_point(
            &options,
            EdgeHalo::NONE,
            quality.view(),
            validity.view(),
            displacement.view(),
            components.view(),
        )
        .unwrap();
        let legacy = select_reference_point(quality.view(), options.correlation_threshold);
        assert_eq!(Some(point), legacy);
        assert!(selection.fell_back);
        assert_eq!(selection.method, "largest_component_centroid");
        assert_eq!(selection.coherence_floor, Some(0.85));
        assert_eq!(selection.candidate_pool_pixels, Some(0));
        assert_eq!(selection.candidate_region_pixels, None);
    }

    /// `coherent_support` draws from the largest joint unwrap component (the
    /// region publication keeps), even when a bigger coherent patch sits in a
    /// smaller component, and records its pool and region sizes.
    #[test]
    fn coherent_support_stays_in_the_largest_unwrap_component() {
        let (rows, cols) = (6, 10);
        let mut quality = Array2::from_elem((rows, cols), 0.5);
        // Columns 0..=6 are unwrap component 1 in every interferogram; columns
        // 7..=9 are component 2 in the second one, so they form a smaller joint
        // component. The coherent patch there is larger than the one in the
        // main component.
        for r in 0..rows {
            for c in 7..cols {
                quality[(r, c)] = 0.95;
            }
        }
        for r in 1..=2 {
            for c in 1..=2 {
                quality[(r, c)] = 0.9;
            }
        }
        let mut components = Array3::<u32>::ones((2, rows, cols));
        components.slice_mut(s![1, .., 7..]).fill(2);
        let validity = Array2::from_elem((rows, cols), true);
        let displacement = Array3::<f64>::zeros((2, rows, cols));
        let options = reference_options(ReferenceSelectionMethod::CoherentSupport);
        let (point, selection) = select_valid_reference_point(
            &options,
            EdgeHalo::NONE,
            quality.view(),
            validity.view(),
            displacement.view(),
            components.view(),
        )
        .unwrap();
        assert!(
            (1..=2).contains(&point.0) && (1..=2).contains(&point.1),
            "{point:?}"
        );
        assert_eq!(selection.method, "coherent_support");
        assert_eq!(selection.method_version, COHERENT_SUPPORT_METHOD_VERSION);
        assert!(!selection.fell_back);
        assert_eq!(selection.candidate_pool_pixels, Some(4));
        assert_eq!(selection.candidate_region_pixels, Some(4));
        // The legacy rule ignores both coherence and unwrap components.
        let (legacy, _) = select_valid_reference_point(
            &reference_options(ReferenceSelectionMethod::LargestComponentCentroid),
            EdgeHalo::NONE,
            quality.view(),
            validity.view(),
            displacement.view(),
            components.view(),
        )
        .unwrap();
        assert_ne!(legacy, point);
    }

    /// The halo is the phase-linking half-window in output pixels, rounded up:
    /// OPERA-like half-window (7, 14) at strides (3, 6) gives three rows and
    /// three columns, measured in the processing grid.
    #[test]
    fn edge_halo_is_the_phase_linking_half_window_in_output_pixels() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.phase_linking.half_window = dolphin_core::HalfWindow { y: 7, x: 14 };
        cfg.output_options.strides = dolphin_core::Strides { y: 3, x: 6 };
        let halo = EdgeHalo::of(&cfg, (0, 0), (20, 30));
        assert_eq!((halo.rows, halo.cols), (3, 3));
        for point in [(0, 10), (2, 10), (17, 10), (10, 0), (10, 2), (10, 27)] {
            assert!(halo.excludes(point), "{point:?}");
        }
        for point in [(3, 3), (16, 26), (10, 15)] {
            assert!(!halo.excludes(point), "{point:?}");
        }
        // A bounded target is judged by its place in the processing grid.
        let target = EdgeHalo::of(&cfg, (5, 5), (20, 30));
        assert!(!target.excludes((0, 0)));
        assert!(target.excludes((12, 0)));
    }

    /// eo #758, Fresno T144: `coherent_support` chose row 3 of the grid, on a
    /// coherent strip that the processing-window cut runs through. A coherent
    /// region touching the edge must yield an interior pixel; without the halo
    /// the top-ranked pixel sits on the edge.
    #[test]
    fn coherent_support_keeps_the_reference_off_the_grid_edge() {
        let (rows, cols) = (12, 12);
        let mut quality = Array2::from_elem((rows, cols), 0.5);
        // A coherent strip down the full height of columns 4..=7, strongest
        // in the top rows where the processing window was cut.
        for r in 0..rows {
            for c in 4..=7 {
                quality[(r, c)] = if r < 2 { 0.99 } else { 0.9 };
            }
        }
        let validity = Array2::from_elem((rows, cols), true);
        let components = Array3::<u32>::ones((2, rows, cols));
        let displacement = Array3::<f64>::zeros((2, rows, cols));
        let options = reference_options(ReferenceSelectionMethod::CoherentSupport);
        let select = |halo| {
            select_valid_reference_point(
                &options,
                halo,
                quality.view(),
                validity.view(),
                displacement.view(),
                components.view(),
            )
            .unwrap()
        };
        let (unguarded, _) = select(EdgeHalo::NONE);
        assert!(
            unguarded.0 < 2,
            "fixture must put the unguarded pick on the edge: {unguarded:?}"
        );
        let halo = EdgeHalo {
            rows: 3,
            cols: 3,
            origin: (0, 0),
            grid: (rows, cols),
        };
        let (point, selection) = select(halo);
        assert!(!halo.excludes(point), "{point:?}");
        assert!((4..=7).contains(&point.1), "{point:?}");
        assert_eq!(selection.method, "coherent_support");
        assert!(!selection.fell_back);
        assert_eq!(selection.method_version, COHERENT_SUPPORT_METHOD_VERSION);
    }

    /// Issue #40: the SBAS network-inversion misclosure and the temporal
    /// motion-model fit residual are different physical quantities and must not
    /// share one field. A redundant network whose interferograms are perfectly
    /// consistent (zero misclosure) can still carry a phase history a linear
    /// velocity model fits badly — proving the two residuals move independently.
    #[test]
    fn network_misclosure_and_temporal_fit_residual_are_decoupled() {
        // True per-date phase, referenced to date 0: a sharp late jump breaks the
        // linear velocity model even though every interferogram in this
        // over-determined network is exactly consistent with it.
        let days = [0.0, 12.0, 24.0, 36.0];
        let true_phi = [0.0_f64, 1.0, 1.2, 5.0];
        let pairs = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)];
        let incidence = get_incidence_matrix(&pairs);
        let dphi = Array3::from_shape_fn((pairs.len(), 1, 1), |(k, _, _)| {
            let (a, b) = pairs[k];
            true_phi[b] - true_phi[a]
        });

        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.method = TimeseriesMethod::L2;
        cfg.timeseries_options.use_coherence_weights = false;
        cfg.timeseries_options.write_posterior_uncertainty = true;
        let inversion =
            invert_time_series(&cfg, incidence.view(), dphi.view(), None, &pairs, false)
                .expect("redundant, well-conditioned network");
        let misclosure = inversion
            .network_misclosure_rms
            .as_ref()
            .expect("posterior uncertainty computes the network misclosure")[(0, 0)];
        assert!(
            misclosure < 1e-9,
            "a perfectly consistent network must show ~0 misclosure, got {misclosure}"
        );

        // The same true phase history as a velocity-fit input: date 0 is the
        // dropped reference (implicit zero), dates 1..3 are the fitted bands.
        let series = Array3::from_shape_fn((3, 1, 2), |(d, _, col)| match col {
            0 => true_phi[d + 1],
            _ => 0.0,
        });
        cfg.timeseries_options.write_velocity_uncertainty = true;
        let fit = fit_velocity(
            &cfg,
            series.view(),
            &days,
            Some((0, 1)),
            None,
            &VelocityModel::default(),
        )
        .unwrap();
        let temporal_residual = fit.residual_rms.expect("weighted fit reports a residual")[(0, 0)];
        assert!(
            temporal_residual > 0.5,
            "a late jump must leave the linear model a large residual, got {temporal_residual}"
        );
    }

    /// The legacy scalar N_eff correction is retained only for YAML compatibility.
    #[test]
    fn scalar_temporal_correlation_correction_is_rejected() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.correct_velocity_temporal_correlation = true;

        let error = validate_config(&cfg).unwrap_err();
        assert!(error
            .to_string()
            .contains("correct_velocity_temporal_correlation"));
        assert!(error.to_string().contains("not supported"));
        cfg.timeseries_options.write_velocity_uncertainty = true;
        assert!(validate_config(&cfg).is_err());
    }

    /// The stitched CRLB cube is a per-ministack quality diagnostic, not a global
    /// temporal covariance. Velocity evidence therefore fits post-gauge dates with
    /// unit precision and is invariant to the CRLB input.
    #[test]
    fn velocity_uncertainty_excludes_the_gauge_and_does_not_consume_crlb() {
        let days: Vec<f64> = (0..6).map(|t| f64::from(t) * 12.0).collect();
        let target = [0.2, 1.0, 1.4, 2.8, 2.5];
        let displacement = Array3::from_shape_fn((5, 1, 2), |(t, _, col)| match col {
            0 => target[t],
            _ => 0.0,
        });
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.write_velocity_uncertainty = true;
        let linear = VelocityModel::default();
        let fit = fit_velocity(
            &cfg,
            displacement.view(),
            &days,
            Some((0, 1)),
            None,
            &linear,
        )
        .unwrap();

        assert_eq!(
            fit.estimator,
            VelocityEstimator::LinearPostGaugeUnitPrecision
        );
        let sigma = fit.sigma.as_ref().unwrap();
        assert!(sigma[(0, 0)].is_finite());
        assert!(sigma[(0, 1)].is_nan(), "the spatial reference must abstain");
        let diagnostics = fit.diagnostics.as_ref().unwrap();
        assert_eq!(diagnostics.valid_date_count[(0, 0)], 5);
        assert_eq!(diagnostics.regression_rank[(0, 0)], 2);
        assert_eq!(diagnostics.regression_dof[(0, 0)], 3);
        assert_eq!(
            diagnostics.uncertainty_status[(0, 0)],
            VelocityUncertaintyStatus::IidConditional
        );
        assert_eq!(
            diagnostics.cadence_status[(0, 0)],
            VelocityCadenceStatus::RegularContiguous
        );
    }

    /// Issue #115: the IID-conditional component is available with a seasonal
    /// model — same post-gauge unit-precision gauge, sigma from the rate column of
    /// the joint fit, full diagnostics, and the spatial reference still abstains.
    #[test]
    fn velocity_uncertainty_is_emitted_for_the_seasonal_model() {
        let days: Vec<f64> = (0..13).map(|t| f64::from(t) * 36.0).collect();
        let omega = std::f64::consts::TAU / 365.25;
        let displacement = Array3::from_shape_fn((12, 1, 2), |(t, _, col)| match col {
            0 => {
                let day = days[t + 1];
                0.01 * day + 0.5 * (omega * day).cos() + ((t * 5) % 3) as f64 * 0.1
            }
            _ => 0.0,
        });
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.write_velocity_uncertainty = true;
        cfg.timeseries_options.velocity_seasonal = true;
        let seasonal = VelocityModel {
            seasonal: true,
            step_days: Vec::new(),
            relaxation: Vec::new(),
            dem_error_sensitivity: Vec::new(),
        };
        let fit = fit_velocity(
            &cfg,
            displacement.view(),
            &days,
            Some((0, 1)),
            None,
            &seasonal,
        )
        .unwrap();

        assert!(validate_config(&cfg).is_ok());
        assert_eq!(
            fit.estimator,
            VelocityEstimator::TimeFunctionPostGaugeUnitPrecision
        );
        let sigma = fit.sigma.as_ref().unwrap();
        assert!(sigma[(0, 0)].is_finite() && sigma[(0, 0)] > 0.0);
        assert!(sigma[(0, 1)].is_nan(), "the spatial reference must abstain");
        assert!(fit.terms.seasonal_amplitude_rad.is_some());
        let diagnostics = fit.diagnostics.as_ref().unwrap();
        assert_eq!(diagnostics.valid_date_count[(0, 0)], 12);
        assert_eq!(diagnostics.regression_rank[(0, 0)], 4);
        assert_eq!(diagnostics.regression_dof[(0, 0)], 8);
        assert_eq!(
            diagnostics.uncertainty_status[(0, 0)],
            VelocityUncertaintyStatus::IidConditional
        );
        assert_eq!(
            diagnostics.uncertainty_status[(0, 1)],
            VelocityUncertaintyStatus::Unavailable
        );
        assert_eq!(
            diagnostics.cadence_status[(0, 0)],
            VelocityCadenceStatus::RegularContiguous
        );
    }

    /// Fit through the production front door — these contracts are about the
    /// rate the pipeline actually emits, not a bare solver call.
    fn fitted_velocity(disp: ArrayView3<f64>, days: &[f64]) -> Array2<f64> {
        fit_velocity(
            &DisplacementWorkflow::default(),
            disp,
            days,
            None,
            None,
            &VelocityModel::default(),
        )
        .unwrap()
        .velocity
    }

    fn seasonal_model() -> VelocityModel {
        VelocityModel {
            seasonal: true,
            step_days: Vec::new(),
            relaxation: Vec::new(),
            dem_error_sensitivity: Vec::new(),
        }
    }

    /// Issue #123: `write_velocity_uncertainty` gates the sigma layer, nothing
    /// else. The fixture is the one that used to expose the estimator migration —
    /// a served rate that moved by more than 1 rad/yr between the two paths — so
    /// a regression to flag-dependent estimator selection fails here loudly.
    #[test]
    fn velocity_uncertainty_flag_gates_sigma_without_moving_the_point_estimate() {
        let days: Vec<f64> = (0..6).map(|t| f64::from(t) * 12.0).collect();
        let target = [10.0, 11.0, 12.0, 13.0, 14.0];
        let displacement = Array3::from_shape_fn((5, 1, 2), |(date, _, col)| match col {
            0 => target[date],
            _ => 0.0,
        });
        for model in [VelocityModel::default(), seasonal_model()] {
            let mut cfg = DisplacementWorkflow::default();
            let point_only =
                fit_velocity(&cfg, displacement.view(), &days, Some((0, 1)), None, &model).unwrap();

            cfg.timeseries_options.write_velocity_uncertainty = true;
            let with_sigma =
                fit_velocity(&cfg, displacement.view(), &days, Some((0, 1)), None, &model).unwrap();

            assert_eq!(point_only.estimator, with_sigma.estimator);
            assert_eq!(point_only.velocity, with_sigma.velocity);
            assert!(point_only.sigma.is_none());
            assert!(with_sigma.sigma.is_some());
        }
    }

    /// The emitted estimator is post-gauge unit-precision on both paths, under
    /// both temporal models — the identity eo persists and
    /// `validate_fixed_cube_semantics` pins.
    #[test]
    fn the_point_estimator_is_always_post_gauge_unit_precision() {
        let days: Vec<f64> = (0..6).map(|t| f64::from(t) * 12.0).collect();
        let displacement = Array3::from_shape_fn((5, 1, 2), |(date, _, col)| match col {
            0 => 10.0 + date as f64,
            _ => 0.0,
        });
        for (model, expected) in [
            (
                VelocityModel::default(),
                VelocityEstimator::LinearPostGaugeUnitPrecision,
            ),
            (
                seasonal_model(),
                VelocityEstimator::TimeFunctionPostGaugeUnitPrecision,
            ),
        ] {
            let mut cfg = DisplacementWorkflow::default();
            for uncertainty in [false, true] {
                cfg.timeseries_options.write_velocity_uncertainty = uncertainty;
                let fit =
                    fit_velocity(&cfg, displacement.view(), &days, Some((0, 1)), None, &model)
                        .unwrap();
                assert_eq!(fit.estimator, expected, "uncertainty={uncertainty}");
            }
        }
    }

    /// `use_coherence_weights` still governs interferogram precision upstream, but
    /// it no longer reaches the velocity fit: the CRLB has no empirical scale in a
    /// single-reference network, so weighting by it was letting a few nominally
    /// precise epochs carry the rate.
    #[test]
    fn coherence_weights_no_longer_reach_the_velocity_fit() {
        let days: Vec<f64> = (0..6).map(|t| f64::from(t) * 12.0).collect();
        let target = [10.0, 11.0, 12.0, 13.0, 14.0];
        let displacement = Array3::from_shape_fn((5, 1, 2), |(date, _, col)| match col {
            0 => target[date],
            _ => 0.0,
        });
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.use_coherence_weights = true;
        let weighted = fit_velocity(
            &cfg,
            displacement.view(),
            &days,
            Some((0, 1)),
            None,
            &VelocityModel::default(),
        )
        .unwrap();

        cfg.timeseries_options.use_coherence_weights = false;
        let unweighted = fit_velocity(
            &cfg,
            displacement.view(),
            &days,
            Some((0, 1)),
            None,
            &VelocityModel::default(),
        )
        .unwrap();

        assert_eq!(weighted.estimator, unweighted.estimator);
        assert_eq!(weighted.velocity, unweighted.velocity);
    }

    /// Issue #34: a NaN CRLB is a missing *bound*, not evidence the data is bad.
    /// dolphin v0.42 NaNs a singular block deliberately (matched by
    /// `quality_v042_contract`), so the bound is right — but mapping it to a zero
    /// weight makes the normal equations singular and destroys the displacement
    /// too. Such a pixel falls back to uniform weights instead.
    #[test]
    fn a_pixel_with_no_usable_bound_falls_back_to_uniform_weights() {
        // Two pixels, two dates; the second pixel's bound is missing on one date.
        let mut sigma = Array3::from_elem((2, 1, 2), 2.0);
        sigma[(1, 0, 1)] = f64::NAN;
        let valid = uncertainty_valid(sigma.view());
        assert_eq!(valid, ndarray::array![[true, false]]);

        // The bounded pixel keeps 1/sigma^2; the unbounded one goes uniform.
        let pairs = [(0, 1)];
        let ifg = interferogram_precisions(sigma.view(), &pairs, valid.view());
        assert!(
            ifg.iter().all(|value| value.is_finite() && *value > 0.0),
            "no interferogram weight may be zero or non-finite: {ifg:?}"
        );
        assert!((ifg[(0, 0, 1)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn velocity_estimator_identity_reaches_the_raster_metadata() {
        let days = [0.0, 12.0, 24.0, 36.0];
        let values = [5.0, 1.0, 8.0];
        let displacement = Array3::from_shape_fn((3, 1, 2), |(date, _, _)| values[date]);
        let cfg = DisplacementWorkflow {
            work_directory: std::env::temp_dir().join("dolphin_mixed_velocity_precision"),
            ..Default::default()
        };
        let _ = std::fs::remove_dir_all(&cfg.work_directory);
        let fit = fit_velocity(
            &cfg,
            displacement.view(),
            &days,
            None,
            None,
            &VelocityModel::default(),
        )
        .unwrap();
        assert_eq!(
            fit.estimator,
            VelocityEstimator::LinearPostGaugeUnitPrecision
        );

        let connected_components = Array3::<u32>::zeros((0, 1, 2));
        write_outputs(
            &cfg,
            displacement.view(),
            fit.velocity.view(),
            fit.estimator,
            Array2::from_elem((1, 2), 0.9).view(),
            QualityLayers {
                network_residual_dof: 0,
                phase_linking_coherence: None,
                phase_similarity: None,
                unwrap_interpolated_count: None,
                crlb_sigma: None,
                closure_phase: None,
                displacement_variance: None,
                network_misclosure_rms: None,
                timeseries_residual_rms: None,
                velocity_sigma: None,
                velocity_diagnostics: None,
                connected_components: &connected_components,
                velocity_terms: VelocityTermLayers::default(),
                loop_closure: None,
                junction_steps: None,
                cycle_step_flag: None,
                cycle_steps: None,
            },
            Some(32611),
            [0.0, 30.0, 0.0, 30.0, 0.0, -30.0],
        )
        .unwrap();
        use gdal::Metadata;
        let dataset = gdal::Dataset::open(cfg.work_directory.join("velocity.tif")).unwrap();
        assert_eq!(
            dataset.metadata_item("VELOCITY_ESTIMATOR", "").as_deref(),
            Some("linear_post_gauge_unit_precision")
        );
        let _ = std::fs::remove_dir_all(&cfg.work_directory);
    }

    /// Conditional velocity evidence requires the final spatial reference to have
    /// been applied exactly; an absent or merely finite candidate is not enough.
    #[test]
    fn velocity_uncertainty_requires_an_exact_final_spatial_reference() {
        let days = [0.0, 12.0, 24.0, 36.0];
        let mut displacement =
            Array3::from_shape_fn((3, 1, 2), |(date, _, col)| (date + col) as f64);
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.write_velocity_uncertainty = true;
        let model = VelocityModel::default();

        let missing = fit_velocity(&cfg, displacement.view(), &days, None, None, &model)
            .err()
            .expect("missing reference must fail");
        assert!(missing.to_string().contains("spatial reference point"));

        displacement[(1, 0, 1)] = f64::NAN;
        let nonzero = fit_velocity(&cfg, displacement.view(), &days, Some((0, 1)), None, &model)
            .err()
            .expect("nonzero reference must fail");
        assert!(nonzero.to_string().contains("exact zero"));
    }

    /// Zero-filled pixels are flat phase to the unwrapper and may come back with
    /// a component; the closure roots key on labels, so nothing off support keeps one.
    #[test]
    fn unwrap_output_carries_no_label_off_support() {
        let mut cfg = DisplacementWorkflow {
            work_directory: std::env::temp_dir().join(format!(
                "dolphin_unwrap_support_labels_{}",
                std::process::id()
            )),
            ..DisplacementWorkflow::default()
        };
        cfg.unwrap_options.unwrap_method = UnwrapMethod::Native;
        let pairs = vec![(0, 1), (1, 2), (0, 2)];
        let pl = Array3::from_shape_fn((3, 4, 4), |(date, row, col)| {
            Cf64::from_polar(1.0, date as f64 * (0.3 + 0.05 * (row + col) as f64))
        });
        // More than half the grid is off support.
        let validity = Array2::from_shape_fn((4, 4), |(row, col)| row < 2 && col < 3);
        let output = unwrap_network(
            &cfg,
            pl.view(),
            &pairs,
            validity.view(),
            None,
            [0.0, 30.0, 0.0, 120.0, 0.0, -30.0],
            Some(32611),
        )
        .unwrap()
        .output;
        for ((_, row, col), &label) in output.connected_components.indexed_iter() {
            assert!(
                validity[(row, col)] || label == 0,
                "label {label} at ({row}, {col})"
            );
        }
        assert!(output
            .connected_components
            .indexed_iter()
            .any(|((_, row, col), &label)| validity[(row, col)] && label != 0));
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    /// With no pixel finite on every date there is nothing to reference; the
    /// uncertainty fit still runs and reports every pixel unavailable instead of
    /// failing the run. A referenceable pixel without a reference is still an
    /// error.
    #[test]
    fn velocity_uncertainty_without_a_reference_needs_an_empty_series() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.write_velocity_uncertainty = true;
        let days = [0.0, 12.0, 24.0, 36.0];
        let empty = Array3::from_elem((3, 2, 2), f64::NAN);
        let fit = fit_velocity(
            &cfg,
            empty.view(),
            &days,
            None,
            None,
            &VelocityModel::default(),
        )
        .expect("an empty series publishes as unavailable");
        assert!(fit.velocity.iter().all(|v| v.is_nan()));
        assert!(fit.sigma.expect("sigma layer").iter().all(|v| v.is_nan()));
        assert!(fit
            .diagnostics
            .expect("diagnostics")
            .uncertainty_status
            .iter()
            .all(|&status| status == VelocityUncertaintyStatus::Unavailable));

        let mut finite = empty;
        finite.slice_mut(s![.., 1, 1]).fill(0.2);
        let error = fit_velocity(
            &cfg,
            finite.view(),
            &days,
            None,
            None,
            &VelocityModel::default(),
        )
        .err()
        .expect("a finite series still needs its reference");
        assert!(error
            .to_string()
            .contains("requires a final spatial reference point"));
    }

    /// Every pixel finite on some dates and NaN on others, or finite everywhere
    /// but masked: nothing can carry the reference, so the reference stage and
    /// the velocity fit must agree that the product publishes as unavailable,
    /// rather than the first warning and the second dying.
    #[test]
    fn partially_finite_frame_publishes_as_unavailable() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.write_velocity_uncertainty = true;
        let days = [0.0, 12.0, 24.0, 36.0];
        let coherence = Array2::from_elem((2, 2), 0.9);
        let mut validity = Array2::from_elem((2, 2), true);
        // Each pixel is NaN on a different date and finite on the others.
        let mut displacement = Array3::from_shape_fn((3, 2, 2), |(date, row, col)| {
            match date == (row * 2 + col) % 3 {
                true => f64::NAN,
                false => 0.1 * (date + 1) as f64,
            }
        });
        for masked_finite in [false, true] {
            if masked_finite {
                // A pixel finite on every date but outside the validity mask.
                displacement.slice_mut(s![.., 1, 1]).fill(0.2);
                validity[(1, 1)] = false;
            }
            let selected = final_spatial_reference(
                &cfg,
                None,
                coherence.view(),
                validity.view(),
                displacement.view(),
                Array3::<u32>::ones((2, 2, 2)).view(),
            )
            .expect("no referenceable pixel is unavailable, not an error");
            assert_eq!(selected, None);
            let fit = fit_velocity(
                &cfg,
                displacement.view(),
                &days,
                None,
                Some(validity.view()),
                &VelocityModel::default(),
            )
            .expect("the frame publishes as unavailable (masked_finite={masked_finite})");
            assert!(fit.sigma.is_some());
        }
    }

    /// The final reference is required for velocity uncertainty while any
    /// displacement-valid pixel exists; once none does, its absence is a typed
    /// outcome for publication rather than a terminal failure.
    #[test]
    fn final_reference_is_unavailable_only_when_nothing_is_displacement_valid() {
        let mut cfg = DisplacementWorkflow::default();
        // A threshold rule: dolphin's falls back to the coherence maximum, so it
        // always finds a reference while any pixel is referenceable.
        cfg.timeseries_options.reference_selection = ReferenceSelectionMethod::CoherentSupport;
        cfg.timeseries_options.write_velocity_uncertainty = true;
        cfg.timeseries_options.correlation_threshold = 0.5;
        let coherence = Array2::from_elem((2, 2), 0.3);
        let validity = Array2::from_elem((2, 2), true);
        let finite = Array3::zeros((2, 2, 2));
        let components = Array3::<u32>::ones((2, 2, 2));
        let error = final_spatial_reference(
            &cfg,
            None,
            coherence.view(),
            validity.view(),
            finite.view(),
            components.view(),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("requires a displacement-valid final spatial reference"));

        let empty = Array3::from_elem((2, 2, 2), f64::NAN);
        let selected = final_spatial_reference(
            &cfg,
            None,
            coherence.view(),
            validity.view(),
            empty.view(),
            components.view(),
        )
        .unwrap();
        assert_eq!(selected, None);
    }

    /// A frame the loop-closure gate masked entirely publishes as an unavailable
    /// product with the reason in its provenance, rather than dying on the
    /// reference selection.
    #[test]
    fn fully_masked_frame_publishes_as_unavailable_with_provenance() {
        let mut cfg = unweighted_cfg(0.5);
        cfg.work_directory = std::env::temp_dir().join(format!(
            "dolphin_unavailable_product_{}",
            std::process::id()
        ));
        cfg.timeseries_options.write_velocity_uncertainty = true;
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        let pairs = vec![(0, 1), (1, 2), (0, 2)];
        let products = SpatialProducts {
            disp_rad_uncorrected: None,
            disp_rad: Array3::from_elem((2, 2, 2), f64::NAN),
            vel_rad: Array2::from_elem((2, 2), f64::NAN),
            velocity_estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
            velocity_model: VelocityModel::default(),
            velocity_terms: VelocityTerms::default(),
            loop_closure: Some(LoopClosureQc {
                bad_loop_count: Array2::from_elem((2, 2), 1.0),
                evaluable_loop_count: Array2::from_elem((2, 2), 1.0),
                worst_residual_cycles: Array2::from_elem((2, 2), 1.0),
                unjudged_small_triple_pixels: 0,
                small_root_triples: 0,
                masked_interferograms: Array3::from_elem((1, 2, 2), true),
                correction: None,
            }),
            junctions: Vec::new(),
            cycle_steps: CycleStepDetection::unjudged(2, 2),
            temporal_coherence: Array2::from_elem((2, 2), 0.9),
            validity_mask: Array2::from_elem((2, 2), true),
            burst_coverage: Vec::new(),
            phase_linking_coherence: None,
            phase_similarity: None,
            unwrap_interpolated_count: None,
            crlb_sigma: None,
            closure_phase: None,
            corrections: CorrectionLayers {
                ionosphere: None,
                troposphere: None,
                solid_earth_tide: None,
                plate_motion: None,
                ionosphere_velocity_sigma: None,
                los_geometry: None,
            },
            geotransform: [0.0, 30.0, 0.0, 60.0, 0.0, -30.0],
            reference_point: None,
            reference_selection: None,
            posterior_variance_rad: None,
            network_misclosure_rad: None,
            timeseries_residual_rad: None,
            velocity_sigma_rad: Some(Array2::from_elem((2, 2), f64::NAN)),
            velocity_diagnostics: None,
            interferogram_pairs: pairs.clone(),
            unwrap_connected_components: Array3::from_elem((3, 2, 2), 1),
            production_covariance: None,
        };
        let out = emit_displacement(
            &cfg,
            vec![0.0, 12.0, 24.0],
            Some(32611),
            None,
            products,
            DisplacementOutputPolicy::GroundPulse,
            &[],
        )
        .expect("a fully masked frame publishes rather than fails");
        assert_eq!(out.reference_point, None);
        assert!(out.validity_mask.iter().all(|&valid| !valid));
        let quality = &out.publication_quality;
        assert_eq!(quality.closure_qc_status, "evaluated");
        match &quality.spatial_reference {
            SpatialReferenceStatus::Unavailable { reason } => {
                assert!(
                    reason.contains("loop closure masked 4 of 4"),
                    "reason should name the closure mask: {reason}"
                );
            }
            SpatialReferenceStatus::Selected => panic!("no reference can exist"),
        }
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    /// A 4×4 frame with `outside` pixels NaN in the LOS geometry (outside every
    /// STATIC granule) and `masked` more with a non-finite velocity; every velocity
    /// and displacement is finite elsewhere.
    fn geometry_masked_products(
        outside: &[(usize, usize)],
        masked: &[(usize, usize)],
    ) -> SpatialProducts {
        let mut up = Array2::from_elem((4, 4), 0.8);
        let mut east = Array2::from_elem((4, 4), 0.6);
        for &point in outside {
            up[point] = f64::NAN;
            east[point] = f64::NAN;
        }
        let mut velocity = Array2::from_elem((4, 4), 0.1);
        for &point in masked {
            velocity[point] = f64::NAN;
        }
        SpatialProducts {
            disp_rad_uncorrected: None,
            disp_rad: Array3::from_shape_fn((2, 4, 4), |(date, row, col)| {
                0.1 * (date + 1) as f64 + 0.01 * (row * 4 + col) as f64
            }),
            vel_rad: velocity,
            velocity_estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
            velocity_model: VelocityModel::default(),
            velocity_terms: VelocityTerms::default(),
            loop_closure: None,
            junctions: Vec::new(),
            cycle_steps: CycleStepDetection::unjudged(4, 4),
            temporal_coherence: Array2::from_elem((4, 4), 0.9),
            validity_mask: Array2::from_elem((4, 4), true),
            burst_coverage: Vec::new(),
            phase_linking_coherence: None,
            phase_similarity: None,
            unwrap_interpolated_count: None,
            crlb_sigma: None,
            closure_phase: None,
            corrections: CorrectionLayers {
                ionosphere: None,
                troposphere: None,
                solid_earth_tide: None,
                plate_motion: None,
                ionosphere_velocity_sigma: None,
                los_geometry: Some(LosGeometry {
                    east,
                    north: Array2::zeros((4, 4)),
                    up,
                }),
            },
            geotransform: [0.0, 30.0, 0.0, 120.0, 0.0, -30.0],
            reference_point: None,
            reference_selection: None,
            posterior_variance_rad: None,
            network_misclosure_rad: None,
            timeseries_residual_rad: None,
            velocity_sigma_rad: None,
            velocity_diagnostics: None,
            interferogram_pairs: vec![(0, 1), (1, 2), (0, 2)],
            unwrap_connected_components: Array3::from_elem((3, 4, 4), 1),
            production_covariance: None,
        }
    }

    /// Corrected temporal inference (REML) is scoped to the fixed-cube receipt's
    /// reference. A product published without a spatial reference has none, so
    /// the temporal stage is skipped with the reason logged, instead of the run
    /// dying there after the "publishing without a spatial reference" warning.
    #[test]
    fn unavailable_product_skips_corrected_temporal_inference() {
        let mut cfg = unweighted_cfg(0.5);
        cfg.work_directory = std::env::temp_dir().join(format!(
            "dolphin_unavailable_skips_temporal_{}",
            std::process::id()
        ));
        cfg.timeseries_options.temporal_uncertainty.method =
            dolphin_core::config::TemporalUncertaintyMethod::RemlCovarianceParameterAdjustedScalar;
        let masked: Vec<(usize, usize)> = (0..16).map(|index| (index / 4, index % 4)).collect();
        let products = geometry_masked_products(&[], &masked);
        let out = emit_displacement(
            &cfg,
            vec![0.0, 12.0, 24.0],
            Some(32611),
            None,
            products,
            DisplacementOutputPolicy::Full,
            &[],
        )
        .expect("an unavailable product skips the temporal stage rather than failing");
        assert!(matches!(
            out.publication_quality.spatial_reference,
            SpatialReferenceStatus::Unavailable { .. }
        ));
        assert_eq!(out.reference_point, None);
        assert!(cfg.work_directory.join("velocity.tif").is_file());
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    /// The provenance's outside-STATIC count is the resolver's, taken before the
    /// validity mask NaNs the geometry at every pixel it masks: two pixels outside
    /// the granule and ten more masked for a non-finite velocity report two.
    #[test]
    fn outside_static_provenance_counts_only_the_resolver_mask() {
        let mut cfg = unweighted_cfg(0.5);
        cfg.work_directory = std::env::temp_dir().join(format!(
            "dolphin_outside_static_count_{}",
            std::process::id()
        ));
        let outside = [(0, 0), (3, 3)];
        let masked: Vec<(usize, usize)> = (0..16)
            .map(|index| (index / 4, index % 4))
            .filter(|point| !outside.contains(point))
            .take(10)
            .collect();
        let products = geometry_masked_products(&outside, &masked);
        let out = emit_displacement(
            &cfg,
            vec![0.0, 12.0, 24.0],
            Some(32611),
            None,
            products,
            DisplacementOutputPolicy::GroundPulse,
            &[],
        )
        .unwrap();
        assert_eq!(out.geometry_provenance.outside_static_pixel_count, Some(2));
        assert_eq!(
            out.geometry_provenance.outside_static_fraction,
            Some(2.0 / 16.0)
        );
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    /// A geometry-only run (no atmospheric correction to NaN the displacement at
    /// pixels without LOS) still publishes with the outside-STATIC pixels masked:
    /// geometry finiteness is part of the validity mask, so the fixed-cube writer
    /// never sees a valid pixel with non-finite geometry.
    #[test]
    fn geometry_only_run_masks_outside_static_pixels_before_publication() {
        let mut cfg = unweighted_cfg(0.5);
        cfg.work_directory = std::env::temp_dir().join(format!(
            "dolphin_geometry_only_outside_static_{}",
            std::process::id()
        ));
        let outside = [(0, 0), (3, 3)];
        let products = geometry_masked_products(&outside, &[]);
        let out = emit_displacement(
            &cfg,
            vec![0.0, 12.0, 24.0],
            Some(32611),
            None,
            products,
            DisplacementOutputPolicy::Full,
            &[],
        )
        .expect("outside-STATIC pixels are masked, not a write-time error");
        for (point, &valid) in out.validity_mask.indexed_iter() {
            assert_eq!(valid, !outside.contains(&point), "validity at {point:?}");
        }
        assert!(out.velocity[(0, 0)].is_nan() && out.velocity[(3, 3)].is_nan());
        assert!(cfg
            .work_directory
            .join("velocity_validity_mask.tif")
            .is_file());
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    /// A bounded plan whose target is the whole 4×4 analysis grid, so `trim`
    /// leaves the arrays unchanged.
    fn whole_grid_plan() -> BoundedPlan {
        BoundedPlan {
            windows: Vec::new(),
            target_in_analysis: BlockIndices {
                row_start: 0,
                row_stop: 4,
                col_start: 0,
                col_stop: 4,
            },
            provenance: crate::crop::ProcessingBoundsProvenance {
                processing_method: crate::crop::AOI_PROCESSING_METHOD.into(),
                processing_method_version: crate::crop::AOI_PROCESSING_VERSION.into(),
                requested_target_bounds: [0.0, 0.0, 120.0, 120.0],
                requested_bounds_epsg: 32611,
                actual_output_bounds: [0.0, 0.0, 120.0, 120.0],
                actual_analysis_bounds: [0.0, 0.0, 120.0, 120.0],
                actual_read_bounds: [0.0, 0.0, 120.0, 120.0],
                output_epsg: 32611,
                target_pixel_offset: [0, 0],
                analysis_pixel_offset: [0, 0],
                analysis_halo_pixels: [0, 0],
                halo_policy_version: crate::crop::HALO_POLICY_VERSION.into(),
                native_reads: Vec::new(),
                unwrap_components: None,
            },
        }
    }

    /// Two coherent blobs (columns 0-1 and column 3) split by a decorrelated
    /// column every unwrapper labelled 0.
    fn split_products() -> SpatialProducts {
        let mut products = geometry_masked_products(&[], &[]);
        products.reference_point = Some((0, 0));
        products.unwrap_connected_components =
            Array3::from_shape_fn((3, 4, 4), |(_, _, col)| match col {
                0 | 1 => 1,
                2 => 0,
                _ => 2,
            });
        products
    }

    /// #152: the split target yields two unwrap components, the reference sits in
    /// the larger one, and the census lands in the bounds provenance.
    #[test]
    fn bounded_run_labels_split_target_into_two_unwrap_components() {
        let mut cfg = unweighted_cfg(0.5);
        cfg.work_directory = std::env::temp_dir().join(format!(
            "dolphin_unwrap_component_split_{}",
            std::process::id()
        ));
        let plan = whole_grid_plan();
        let out = emit_displacement(
            &cfg,
            vec![0.0, 12.0, 24.0],
            Some(32611),
            Some(&plan),
            split_products(),
            DisplacementOutputPolicy::Full,
            &[],
        )
        .unwrap();
        let labels = out.unwrap_component.as_ref().expect("bounded run labels");
        for ((_, col), &label) in labels.indexed_iter() {
            assert_eq!(label, [1, 1, 0, 2][col], "column {col}");
        }
        let census = out
            .geometry_provenance
            .processing_bounds
            .as_ref()
            .and_then(|bounds| bounds.unwrap_components.clone())
            .expect("component census");
        assert_eq!(census.component_count, 2);
        assert_eq!(census.labelled_pixels, 12);
        assert_eq!(census.reference_component, Some(1));
        assert_eq!(census.reference_component_target_fraction, 0.5);
        assert_eq!(census.largest_component_target_fraction, 0.5);
        assert!(cfg.work_directory.join("unwrap_component.tif").is_file());
        std::fs::remove_dir_all(&cfg.work_directory).unwrap();
    }

    /// #152: with a minimum above the reference component's share, the bounded
    /// run fails closed with the typed error.
    #[test]
    fn bounded_run_below_reference_component_minimum_fails_closed() {
        let mut cfg = unweighted_cfg(0.5);
        cfg.output_options.min_reference_component_fraction = Some(0.6);
        let plan = whole_grid_plan();
        let error = emit_displacement(
            &cfg,
            vec![0.0, 12.0, 24.0],
            Some(32611),
            Some(&plan),
            split_products(),
            DisplacementOutputPolicy::GroundPulse,
            &[],
        )
        .err()
        .expect("half the target is outside the reference component");
        match error.downcast_ref::<crate::crop::BoundsError>() {
            Some(crate::crop::BoundsError::DisconnectedTarget { fraction, minimum }) => {
                assert_eq!((*fraction, *minimum), (0.5, 0.6));
            }
            other => panic!("expected DisconnectedTarget, got {other:?}: {error:#}"),
        }
    }

    /// #152: a fully coherent target is one component covering all of it, and
    /// every other output matches the same products published without bounds;
    /// the full-frame path carries no component layer.
    #[test]
    fn coherent_bounded_target_is_one_component_and_otherwise_unchanged() {
        let mut cfg = unweighted_cfg(0.5);
        cfg.output_options.min_reference_component_fraction = Some(1.0);
        let publish = |plan: Option<&BoundedPlan>| {
            let mut products = geometry_masked_products(&[], &[]);
            products.reference_point = Some((0, 0));
            emit_displacement(
                &cfg,
                vec![0.0, 12.0, 24.0],
                Some(32611),
                plan,
                products,
                DisplacementOutputPolicy::GroundPulse,
                &[],
            )
            .unwrap()
        };
        let plan = whole_grid_plan();
        let bounded = publish(Some(&plan));
        let full = publish(None);
        assert_eq!(
            bounded.unwrap_component.as_ref(),
            Some(&Array2::from_elem((4, 4), 1))
        );
        let census = bounded
            .geometry_provenance
            .processing_bounds
            .as_ref()
            .and_then(|bounds| bounds.unwrap_components.clone())
            .unwrap();
        assert_eq!(census.component_count, 1);
        assert_eq!(census.reference_component_target_fraction, 1.0);
        assert!(full.unwrap_component.is_none());
        assert!(full.geometry_provenance.processing_bounds.is_none());
        let bits = |values: &Array3<f64>| values.mapv(f64::to_bits);
        assert_eq!(bits(&bounded.displacement), bits(&full.displacement));
        assert_eq!(
            bounded.velocity.mapv(f64::to_bits),
            full.velocity.mapv(f64::to_bits)
        );
        assert_eq!(bounded.validity_mask, full.validity_mask);
        assert_eq!(bounded.reference_point, full.reference_point);
    }

    #[test]
    fn spatial_reference_variance_includes_reference_pixel() {
        let mut variance = Array3::from_shape_vec((1, 1, 3), vec![1.0, 4.0, 9.0]).unwrap();
        reference_variance_to_point(&mut variance, (0, 1));
        assert_eq!(
            variance,
            Array3::from_shape_vec((1, 1, 3), vec![5.0, 0.0, 13.0]).unwrap()
        );
    }

    #[test]
    fn terrain_and_enabled_unwrap_masks_zero_linked_phase_before_interferograms() {
        let phase = Array3::from_elem((2, 2, 2), Cf64::new(1.0, 1.0));
        let validity = ndarray::array![[true, true], [false, true]];
        let mask = ndarray::array![[true, false], [true, true]];
        let support = unwrap_support(validity.view(), mask.view());
        assert_eq!(support, ndarray::array![[true, false], [false, true]]);
        let masked = apply_phase_masks(phase.view(), support.view());
        assert_eq!(masked[(0, 0, 1)], Cf64::new(0.0, 0.0));
        assert_eq!(masked[(1, 0, 1)], Cf64::new(0.0, 0.0));
        assert_eq!(masked[(0, 1, 0)], Cf64::new(0.0, 0.0));
        assert_eq!(masked[(1, 1, 0)], Cf64::new(0.0, 0.0));
        assert_eq!(masked[(1, 1, 1)], Cf64::new(1.0, 1.0));
    }

    #[test]
    fn native_tiling_keeps_mmx1_common_frame_above_stable_core_floor() {
        assert_eq!(
            native_tiling((352, 2217)),
            Some((5, 34)),
            "MMX1 live parity fails with the old 7x46 approximately 48px cores"
        );
    }

    /// A deterministic complex stack with spatial + temporal structure, so the
    /// coherence estimate is non-degenerate and tile boundaries actually matter.
    fn synth_stack(nslc: usize, rows: usize, cols: usize) -> Array3<Cf64> {
        Array3::from_shape_fn((nslc, rows, cols), |(t, r, c)| {
            let phase = 0.20 * t as f64 * (c as f64 / cols as f64)
                + 0.05 * r as f64
                + 0.30 * ((r * 7 + c * 3 + t) % 5) as f64;
            let amp = 1.0 + 0.1 * ((r + c + t) % 3) as f64;
            Cf64::from_polar(amp, phase)
        })
    }

    /// Config exercising both quality layers, with a small block so the burst
    /// tiles into several interior + edge tiles in both axes.
    fn tiled_cfg(
        strides: Strides,
        half: HalfWindow,
        block: (usize, usize),
    ) -> DisplacementWorkflow {
        let mut cfg = DisplacementWorkflow::default();
        cfg.phase_linking.ministack_size = 4;
        cfg.phase_linking.half_window = half;
        cfg.phase_linking.write_crlb = true;
        cfg.phase_linking.write_closure_phase = true;
        cfg.phase_linking.calc_average_coh = true;
        cfg.output_options.strides = strides;
        cfg.worker_settings.block_shape = block;
        cfg.worker_settings.compute_backend = ComputeBackend::Cpu;
        cfg
    }

    fn assert_c64_eq(a: ArrayView3<Cf64>, b: ArrayView3<Cf64>, what: &str) {
        assert_eq!(a.dim(), b.dim(), "{what}: shape");
        let (_, nr, nc) = a.dim();
        let mut diffs = 0;
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x == y || (x.re.is_nan() && x.im.is_nan() && y.re.is_nan() && y.im.is_nan()) {
                continue;
            }
            let (band, r, c) = (i / (nr * nc), (i / nc) % nr, i % nc);
            if diffs < 12 {
                eprintln!("{what} @ band {band} ({r},{c}): {x} != {y}");
            }
            diffs += 1;
        }
        assert_eq!(diffs, 0, "{what}: {diffs} differing elements");
    }

    fn assert_f64_eq(a: ArrayView3<f64>, b: ArrayView3<f64>, what: &str) {
        assert_eq!(a.dim(), b.dim(), "{what}: shape");
        let bit = |v: f64| v.to_bits();
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(x == y || bit(*x) == bit(*y), "{what}: {x} != {y}");
        }
    }

    /// Config exercising both quality layers. `block` is small so the burst
    /// tiles into many interior + edge seams in both axes.
    fn run_case(
        nslc: usize,
        dims: (usize, usize),
        strides: Strides,
        half: HalfWindow,
        block: (usize, usize),
    ) {
        let cfg = tiled_cfg(strides, half, block);
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let stack = synth_stack(nslc, dims.0, dims.1);
        let base_cfg = sequential_config(&cfg);
        let whole_cfg = base_cfg.placed(nodata_border(&cfg, (0, 0), dims));
        let whole = phase_link(&cfg, whole_cfg, stack.view(), &engine, None).unwrap();
        let tiled = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |b| Ok(stack.slice(s![.., b.rows(), b.cols()]).to_owned()),
            |_| Ok(None),
        )
        .unwrap();
        assert_eq!(tiled.nodata_tiles, 0);
        assert_eq!(tiled.linked_tiles, tiled.total_tiles);
        assert_eq!(tiled.validity_mask, whole.validity_mask);
        let tiled = tiled.output;
        assert_c64_eq(tiled.cpx_phase.view(), whole.cpx_phase.view(), "cpx_phase");
        assert_eq!(tiled.ministack_lengths, whole.ministack_lengths);
        assert_eq!(
            tiled.ministack_temporal_coherence.len(),
            whole.ministack_temporal_coherence.len()
        );
        for (a, b) in tiled
            .ministack_temporal_coherence
            .iter()
            .zip(&whole.ministack_temporal_coherence)
        {
            assert_f64_eq(
                a.view().insert_axis(Axis(0)),
                b.view().insert_axis(Axis(0)),
                "ministack_coherence",
            );
        }

        assert_f64_eq(
            tiled.temporal_coherence.view().insert_axis(Axis(0)),
            whole.temporal_coherence.view().insert_axis(Axis(0)),
            "temporal_coherence",
        );
        assert_f64_eq(
            tiled
                .phase_linking_coherence
                .as_ref()
                .unwrap()
                .view()
                .insert_axis(Axis(0)),
            whole
                .phase_linking_coherence
                .as_ref()
                .unwrap()
                .view()
                .insert_axis(Axis(0)),
            "phase_linking_coherence",
        );
        assert_f64_eq(
            tiled.crlb_sigma.as_ref().unwrap().view(),
            whole.crlb_sigma.as_ref().unwrap().view(),
            "crlb_sigma",
        );
        assert_f64_eq(
            tiled.closure_phase.as_ref().unwrap().view(),
            whole.closure_phase.as_ref().unwrap().view(),
            "closure_phase",
        );
    }

    #[test]
    fn tiled_covariance_capture_streams_blocks_without_changing_phase_output() {
        let strides = Strides { y: 2, x: 2 };
        let half = HalfWindow { y: 1, x: 1 };
        let dims = (8, 8);
        let mut cfg = tiled_cfg(strides, half, (4, 4));
        cfg.phase_linking.ministack_size = 3;
        cfg.phase_linking.max_num_compressed = 2;
        cfg.phase_linking.shp_method = ShpMethod::Rect;
        cfg.phase_linking.use_evd = true;
        let stack = Array3::from_shape_fn((6, dims.0, dims.1), |(date, row, col)| {
            let amplitude = 1.0 + 0.07 * date as f64 + 0.01 * (row + col) as f64;
            let phase = 0.11 * date as f64 + 0.017 * row as f64 - 0.013 * col as f64;
            Cf64::from_polar(amplitude, phase)
        });
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let expected = phase_link_tiled(
            &cfg,
            dims,
            6,
            &engine,
            |block| Ok(stack.slice(s![.., block.rows(), block.cols()]).to_owned()),
            |_| Ok(None),
        )
        .unwrap();

        let source_manifest_digest = [3; 32];
        let source_model_version_digest = [4; 32];
        let mut blocks = Vec::new();
        let mut replay_tiles = Vec::new();
        let captured = phase_link_tiled_impl(
            &cfg,
            dims,
            6,
            &engine,
            |block| Ok(stack.slice(s![.., block.rows(), block.cols()]).to_owned()),
            |_| Ok(None),
            Some(TileCovarianceCapture {
                burst_id: "fixture-burst".to_owned(),
                source_origin: (0, 0),
                source_manifest_digest,
                source_model_version_digest,
                member_indices: (0..6).collect(),
                processed_shape: dims,
                source_resolver: None,
                replay_tiles: &mut replay_tiles,
                sink: &mut blocks,
            }),
        )
        .unwrap();

        assert_c64_eq(
            captured.output.cpx_phase.view(),
            expected.output.cpx_phase.view(),
            "captured cpx_phase",
        );
        let tile_count = plan_tiles(dims, strides, half, 2, (2, 2)).len();
        assert_eq!(blocks.len(), tile_count * 2);
        assert_eq!(replay_tiles.len(), tile_count);
        assert!(replay_tiles.iter().all(
            |tile| tile.num_real_dates == 6 && tile.native_validity.iter().all(|valid| *valid)
        ));
        assert!(blocks.iter().all(|block| {
            block.burst_id == "fixture-burst"
                && block.owned_output_grid.rows > 0
                && block.owned_output_grid.cols > 0
        }));
        let mut source_ids = BTreeMap::new();
        let mut shared_overlap = false;
        for block in blocks.iter().filter(|block| block.generation == 0) {
            let columns = block.native_grid.cols as usize;
            for (local, &source_id) in block.source_ids.iter().enumerate() {
                let key = (
                    block.native_grid.row_start + (local / columns) as u64,
                    block.native_grid.col_start + (local % columns) as u64,
                );
                if let Some(previous) = source_ids.insert(key, source_id) {
                    assert_eq!(previous, source_id, "overlap source identity drifted");
                    shared_overlap = true;
                }
            }
        }
        assert!(
            shared_overlap,
            "fixture must exercise an overlapping tile halo"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    #[ignore = "run through the isolated wrapper to avoid GDAL/HDF5 process-global races"]
    fn tiled_covariance_capture_accepts_all_masked_nonfinite_tiles_with_production_resolver_isolated(
    ) {
        let dims = (8, 16);
        let mut cfg = tiled_cfg(Strides { y: 1, x: 1 }, HalfWindow { y: 1, x: 1 }, (4, 4));
        cfg.phase_linking.ministack_size = 2;
        cfg.phase_linking.max_num_compressed = 1;
        cfg.phase_linking.shp_method = ShpMethod::Rect;
        cfg.phase_linking.use_evd = true;
        cfg.phase_linking.empirical_source_factor.half_window = HalfWindow { y: 1, x: 1 };
        let mut raw = Array3::from_shape_fn((4, dims.0, dims.1), |(date, row, col)| {
            Cf32::new(
                1.0 + date as f32 * 0.1 + row as f32 * 0.01,
                0.5 + col as f32 * 0.02,
            )
        });
        raw.slice_mut(s![.., .., ..8])
            .fill(Cf32::new(f32::NAN, f32::NAN));
        let stack = raw.mapv(|value| Cf64::new(f64::from(value.re), f64::from(value.im)));
        let mut validity = Array2::from_elem(dims, true);
        validity.slice_mut(s![.., ..8]).fill(false);
        struct TestValidity<'a>(&'a Array2<bool>);
        impl CslcCovarianceValidityReader for TestValidity<'_> {
            fn read_validity(
                &self,
                block: BlockIndices,
            ) -> std::result::Result<
                Array2<bool>,
                crate::sequential_covariance::SequentialReplayError,
            > {
                Ok(self.0.slice(s![block.rows(), block.cols()]).to_owned())
            }
        }
        let root = std::env::temp_dir().join(format!(
            "dolphin_displacement_masked_source_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let paths = (0..4)
            .map(|date| root.join(format!("source_{date}.h5")))
            .collect::<Vec<_>>();
        for (date, path) in paths.iter().enumerate() {
            let file = hdf5::File::create(path).unwrap();
            file.new_dataset_builder()
                .with_data(&raw.index_axis(Axis(0), date))
                .create("data")
                .unwrap();
        }
        let manifest =
            CslcCovarianceManifest::capture(InputType::OperaCslc, "/data", &paths).unwrap();
        let source_model_version_digest = covariance_source_model_identity_digest(
            CSLC_COVARIANCE_SOURCE_PROVIDER,
            CSLC_COVARIANCE_SOURCE_PROVIDER_VERSION,
            CSLC_COVARIANCE_SOURCE_MODEL,
            CSLC_COVARIANCE_SOURCE_MODEL_VERSION,
        );
        let initial_grid = CovarianceOperatorGrid {
            row_start: 0,
            col_start: 0,
            rows: dims.0 as u32,
            cols: dims.1 as u32,
            stride_y: 1,
            stride_x: 1,
        };
        let test_validity = TestValidity(&validity);
        let source_resolver = manifest
            .resolver(
                &[0, 1, 2, 3],
                "masked-fixture",
                (0, 0),
                dims,
                initial_grid,
                &cfg.phase_linking.empirical_source_factor,
                source_model_version_digest,
                Some(&test_validity),
            )
            .unwrap();
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let mut blocks = Vec::new();
        let mut replay_tiles = Vec::new();
        let captured = phase_link_tiled_impl(
            &cfg,
            dims,
            4,
            &engine,
            |block| Ok(stack.slice(s![.., block.rows(), block.cols()]).to_owned()),
            |block| {
                Ok(Some(
                    validity.slice(s![block.rows(), block.cols()]).to_owned(),
                ))
            },
            Some(TileCovarianceCapture {
                burst_id: "masked-fixture".to_owned(),
                source_origin: (0, 0),
                source_manifest_digest: manifest.digest(),
                source_model_version_digest,
                member_indices: vec![0, 1, 2, 3],
                processed_shape: dims,
                source_resolver: Some(source_resolver),
                replay_tiles: &mut replay_tiles,
                sink: &mut blocks,
            }),
        )
        .unwrap();

        assert!(captured.validity_mask.iter().any(|valid| !*valid));
        assert!(captured.validity_mask.iter().any(|valid| *valid));
        assert!(replay_tiles
            .iter()
            .any(|tile| tile.native_validity.iter().any(|valid| !*valid)));
        assert!(blocks.iter().any(|block| {
            block
                .status
                .iter()
                .all(|status| *status == dolphin_io::CovarianceOperatorStatus::Masked)
        }));
        assert!(blocks.iter().all(|block| block
            .source_factor_digests
            .chunks_exact(32)
            .all(|receipt| receipt.iter().any(|byte| *byte != 0))));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn tiled_covariance_capture_accepts_all_masked_nonfinite_tiles_with_production_resolver() {
        run_isolated_hdf5_test(
            "displacement::tests::tiled_covariance_capture_accepts_all_masked_nonfinite_tiles_with_production_resolver_isolated",
        );
    }

    #[test]
    fn locally_empty_edge_tile_becomes_nodata_without_aborting_burst() {
        use std::cell::Cell;

        let dims = (17, 19);
        let nslc = 5;
        let cfg = tiled_cfg(Strides { y: 1, x: 1 }, HalfWindow { y: 1, x: 1 }, (8, 8));
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let stack = synth_stack(nslc, dims.0, dims.1);
        let calls = Cell::new(0_usize);
        let tiled = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |block| {
                let mut tile = stack.slice(s![.., block.rows(), block.cols()]).to_owned();
                if calls.replace(calls.get() + 1) == 0 {
                    tile.index_axis_mut(Axis(0), 2)
                        .fill(Cf64::new(f64::NAN, f64::NAN));
                }
                Ok(tile)
            },
            |_| Ok(None),
        )
        .unwrap();
        assert_eq!(tiled.nodata_tiles, 1);
        assert!(tiled.linked_tiles > 0);
        assert!(tiled.validity_mask.iter().any(|valid| *valid));
        assert!(tiled.validity_mask.iter().any(|valid| !*valid));
        for ((_, row, col), value) in tiled.output.cpx_phase.indexed_iter() {
            if !tiled.validity_mask[(row, col)] {
                assert!(value.re.is_nan() && value.im.is_nan());
            }
        }
    }

    #[test]
    fn masked_tiled_phase_link_matches_whole_and_skips_invalid_tiles() {
        let dims = (40, 50);
        let nslc = 8;
        let cfg = tiled_cfg(Strides { y: 2, x: 2 }, HalfWindow { y: 2, x: 3 }, (12, 12));
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let stack = synth_stack(nslc, dims.0, dims.1);
        let mut valid = Array2::from_elem(dims, false);
        valid.slice_mut(s![10..30, 12..38]).fill(true);

        let base_cfg = sequential_config(&cfg);
        let whole_cfg = base_cfg.placed(nodata_border(&cfg, (0, 0), dims));
        let whole = phase_link(&cfg, whole_cfg, stack.view(), &engine, Some(valid.view())).unwrap();
        let tiled = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |block| Ok(stack.slice(s![.., block.rows(), block.cols()]).to_owned()),
            |block| Ok(Some(valid.slice(s![block.rows(), block.cols()]).to_owned())),
        )
        .unwrap();
        assert!(tiled.nodata_tiles > 0, "fixture must skip invalid tiles");
        assert!(tiled.linked_tiles > 0, "fixture must retain valid tiles");
        assert_eq!(tiled.validity_mask, whole.validity_mask);
        let tiled = tiled.output;
        assert_c64_eq(
            tiled.cpx_phase.view(),
            whole.cpx_phase.view(),
            "masked phase",
        );
        assert_f64_eq(
            tiled.temporal_coherence.view().insert_axis(Axis(0)),
            whole.temporal_coherence.view().insert_axis(Axis(0)),
            "masked temporal coherence",
        );
        assert_f64_eq(
            tiled
                .phase_linking_coherence
                .as_ref()
                .unwrap()
                .view()
                .insert_axis(Axis(0)),
            whole
                .phase_linking_coherence
                .as_ref()
                .unwrap()
                .view()
                .insert_axis(Axis(0)),
            "masked phase-linking coherence",
        );
        assert_f64_eq(
            tiled.crlb_sigma.as_ref().unwrap().view(),
            whole.crlb_sigma.as_ref().unwrap().view(),
            "masked CRLB",
        );
        assert_f64_eq(
            tiled.closure_phase.as_ref().unwrap().view(),
            whole.closure_phase.as_ref().unwrap().view(),
            "masked closure",
        );
    }

    #[test]
    fn masked_nondivisible_tiled_phase_link_matches_whole_burst() {
        let dims = (5, 5);
        let nslc = 6;
        let cfg = tiled_cfg(Strides { y: 2, x: 2 }, HalfWindow { y: 1, x: 1 }, (2, 2));
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let stack = synth_stack(nslc, dims.0, dims.1);
        let mut valid = Array2::from_elem(dims, true);
        valid[(0, 0)] = false;
        let base_cfg = sequential_config(&cfg);
        let whole_cfg = base_cfg.placed(nodata_border(&cfg, (0, 0), dims));
        let whole = phase_link(&cfg, whole_cfg, stack.view(), &engine, Some(valid.view())).unwrap();
        let tiled = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |block| Ok(stack.slice(s![.., block.rows(), block.cols()]).to_owned()),
            |block| Ok(Some(valid.slice(s![block.rows(), block.cols()]).to_owned())),
        )
        .unwrap();

        assert_eq!(tiled.validity_mask, whole.validity_mask);
        assert_c64_eq(
            tiled.output.cpx_phase.view(),
            whole.cpx_phase.view(),
            "nondivisible masked phase",
        );
        assert_f64_eq(
            tiled.output.temporal_coherence.view().insert_axis(Axis(0)),
            whole.temporal_coherence.view().insert_axis(Axis(0)),
            "nondivisible masked temporal coherence",
        );
        assert_f64_eq(
            tiled.output.crlb_sigma.as_ref().unwrap().view(),
            whole.crlb_sigma.as_ref().unwrap().view(),
            "nondivisible masked CRLB",
        );
        assert_f64_eq(
            tiled.output.closure_phase.as_ref().unwrap().view(),
            whole.closure_phase.as_ref().unwrap().view(),
            "nondivisible masked closure",
        );
    }

    #[test]
    fn globally_empty_acquisition_reports_safe_ordinal() {
        let dims = (17, 19);
        let nslc = 5;
        let cfg = tiled_cfg(Strides { y: 1, x: 1 }, HalfWindow { y: 1, x: 1 }, (8, 8));
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let stack = synth_stack(nslc, dims.0, dims.1);
        let error = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |block| {
                let mut tile = stack.slice(s![.., block.rows(), block.cols()]).to_owned();
                tile.index_axis_mut(Axis(0), 3)
                    .fill(Cf64::new(f64::NAN, f64::NAN));
                Ok(tile)
            },
            |_| Ok(None),
        )
        .err()
        .expect("globally empty acquisition must fail");
        assert!(error.to_string().contains("ordinals [3]"));
    }

    #[test]
    fn no_tile_with_complete_temporal_support_fails_explicitly() {
        use std::cell::Cell;

        let dims = (17, 19);
        let nslc = 5;
        let cfg = tiled_cfg(Strides { y: 1, x: 1 }, HalfWindow { y: 1, x: 1 }, (8, 8));
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let stack = synth_stack(nslc, dims.0, dims.1);
        let calls = Cell::new(0_usize);
        let error = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |block| {
                let mut tile = stack.slice(s![.., block.rows(), block.cols()]).to_owned();
                let ordinal = calls.replace(calls.get() + 1) % 2;
                tile.index_axis_mut(Axis(0), ordinal)
                    .fill(Cf64::new(f64::NAN, f64::NAN));
                Ok(tile)
            },
            |_| Ok(None),
        )
        .err()
        .expect("no complete tile must fail");
        assert!(error
            .to_string()
            .contains("no tile with complete temporal support"));
    }

    /// Contract (the load-bearing one): block-tiled phase linking is BIT-IDENTICAL
    /// to a whole-burst run for every output layer, including the clamped raster
    /// border. The halo/trim math makes tiling a pure refactor; any drift is an
    /// indexing bug, not tolerance. Stressed across strides (border margin sizes),
    /// ministack depth (compressed-SLC dependency cone), and tiny blocks (many
    /// seams).
    #[test]
    fn tiled_phase_link_is_bit_identical_to_whole_burst() {
        // ministack_size is 4 (see tiled_cfg); nslc spans 1..=4 ministacks.
        run_case(
            6,
            (40, 50),
            Strides { y: 1, x: 1 },
            HalfWindow { y: 3, x: 4 },
            (16, 16),
        );
        run_case(
            8,
            (90, 110),
            Strides { y: 2, x: 2 },
            HalfWindow { y: 3, x: 5 },
            (12, 12),
        );
        run_case(
            10,
            (90, 110),
            Strides { y: 1, x: 1 },
            HalfWindow { y: 4, x: 6 },
            (20, 20),
        );
        run_case(
            14,
            (96, 96),
            Strides { y: 3, x: 3 },
            HalfWindow { y: 2, x: 4 },
            (18, 18),
        );
    }

    #[test]
    fn atmospheric_correction_preserves_reference_and_known_velocity() {
        for wavelength in [SENTINEL1_WAVELENGTH_M, 0.238403545] {
            let dir =
                std::env::temp_dir().join(format!("dolphin_reference_atmosphere_{wavelength}"));
            std::fs::create_dir_all(&dir).unwrap();
            let gt = [500_000.0, 30.0, 0.0, 4_200_000.0, 0.0, -30.0];
            let mut cfg = DisplacementWorkflow::default();
            cfg.input_options.wavelength = Some(wavelength);
            cfg.correction_options.incidence_angle_deg = 0.0;
            cfg.correction_options.troposphere_variable = "Band1".into();
            let days = [0.0, 12.0, 24.0];
            for t in 0..3 {
                let path = dir.join(format!("delay_{t}.nc"));
                let raster = dir.join(format!("delay_{t}.tif"));
                let delay =
                    Array2::from_shape_fn((3, 3), |(_, c)| 0.01 * t as f64 * (1.0 + c as f64));
                write_raster(&raster, delay.view(), gt, Some(32611), None).unwrap();
                let src = gdal::Dataset::open(&raster).unwrap();
                hdf5::sync::sync(|| {
                    src.create_copy(
                        &gdal::DriverManager::get_driver_by_name("netCDF").unwrap(),
                        &path,
                        &Default::default(),
                    )
                })
                .unwrap();
                cfg.correction_options.troposphere_files.push(path);
            }
            let scale = -4.0 * std::f64::consts::PI / wavelength;
            let mut disp = Array3::from_shape_fn((2, 3, 3), |(t, _, c)| {
                (0.008 * c as f64 * days[t + 1] / 365.25 - 0.01 * (t + 1) as f64 * (1.0 + c as f64))
                    * scale
            });
            let support = Array2::from_elem((disp.dim().1, disp.dim().2), true);
            correct_and_reference(
                &cfg,
                &mut disp,
                &[],
                &[],
                GeoInfo {
                    epsg: 32611,
                    geotransform: gt,
                },
                Some((1, 0)),
                None,
                support.view(),
                None,
            )
            .unwrap();
            assert!(disp
                .slice(ndarray::s![.., 1, 0])
                .iter()
                .all(|v| v.abs() < 1e-12));
            let fit = fit_velocity(
                &cfg,
                disp.view(),
                &days,
                Some((1, 0)),
                None,
                &VelocityModel::default(),
            )
            .unwrap();
            assert!((fit.velocity[(1, 2)] / scale - 0.016).abs() < 1e-8);
            assert!(fit.residual_rms.unwrap().iter().all(|r| r.abs() < 1e-8));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// Contract: a noise-free phase series carrying a known LOS rate is recovered
    /// as exactly that rate in mm/yr, using the real temporal baselines — not the
    /// old hardcoded 12-day cadence. Exercises `velocity_of` + `mm_per_rad`, the
    /// two pieces the pipeline composes for `velocity_mm_yr`.
    #[test]
    fn recovers_injected_rate_in_mm_per_yr() {
        let wavelength = SENTINEL1_WAVELENGTH_M; // explicit S1 config
        let injected_mm_yr = -8.0; // subsidence, LOS
                                   // disp(t) [m] = rate * (days/365.25); phase = disp * (-4π/λ).
        let days = [0.0, 12.0, 24.0, 36.0, 48.0, 60.0];
        let phase_per_m = -4.0 * std::f64::consts::PI / wavelength;
        let rate_m_yr = injected_mm_yr / 1000.0;
        // displacement-series bands are dates 1..n (date 0 is the implicit zero ref).
        let bands: Vec<f64> = days[1..]
            .iter()
            .map(|&d| rate_m_yr * (d / 365.25) * phase_per_m)
            .collect();
        let disp = Array3::from_shape_fn((bands.len(), 1, 1), |(t, _, _)| bands[t]);

        let vel_rad = fitted_velocity(disp.view(), &days);
        let got_mm_yr = vel_rad[(0, 0)] * mm_per_rad(Some(wavelength));
        assert!(
            (got_mm_yr - injected_mm_yr).abs() < 1e-6,
            "recovered {got_mm_yr} mm/yr, injected {injected_mm_yr}"
        );
    }

    /// NISAR L-band center wavelength (m): c / 1.2575 GHz ≈ 0.2384.
    const NISAR_WAVELENGTH_M: f64 = 0.238_403_545;

    /// Contract (DoD #3): the velocity→mm/yr scaling uses the configured NISAR
    /// L-band λ, not the S1 default. A known LOS rate is recovered only when
    /// `mm_per_rad` is fed the NISAR wavelength; feeding the S1 default mis-scales
    /// it by the λ ratio (≈4.3×).
    #[test]
    fn velocity_uses_nisar_wavelength() {
        let injected_mm_yr = -8.0; // subsidence, LOS
        let days = [0.0, 12.0, 24.0, 36.0, 48.0, 60.0];
        let phase_per_m = -4.0 * std::f64::consts::PI / NISAR_WAVELENGTH_M;
        let rate_m_yr = injected_mm_yr / 1000.0;
        let bands: Vec<f64> = days[1..]
            .iter()
            .map(|&d| rate_m_yr * (d / 365.25) * phase_per_m)
            .collect();
        let disp = Array3::from_shape_fn((bands.len(), 1, 1), |(t, _, _)| bands[t]);
        let vel_rad = fitted_velocity(disp.view(), &days);

        let got_nisar = vel_rad[(0, 0)] * mm_per_rad(Some(NISAR_WAVELENGTH_M));
        assert!(
            (got_nisar - injected_mm_yr).abs() < 1e-6,
            "NISAR λ recovers {injected_mm_yr}, got {got_nisar}"
        );
        // mm_per_rad ∝ λ, so the S1 default mis-scales by λ_S1 / λ_NISAR ≈ 0.23×.
        let got_s1_default = vel_rad[(0, 0)] * mm_per_rad(None);
        let ratio = SENTINEL1_WAVELENGTH_M / NISAR_WAVELENGTH_M;
        assert!(
            (got_s1_default / got_nisar - ratio).abs() < 1e-6,
            "S1-default scaling differs from NISAR by the λ ratio"
        );
    }

    /// The old bug: assuming a 12-day cadence on a non-12-day stack mis-scales the
    /// rate by the cadence ratio. Real baselines must make the result cadence-free.
    #[test]
    fn rate_is_independent_of_cadence() {
        let phase_per_yr = 5.0; // arbitrary rad/yr
        let mk = |days: &[f64]| {
            let bands: Vec<f64> = days[1..]
                .iter()
                .map(|&d| phase_per_yr * d / 365.25)
                .collect();
            let disp = Array3::from_shape_fn((bands.len(), 1, 1), |(t, _, _)| bands[t]);
            fitted_velocity(disp.view(), days)[(0, 0)]
        };
        let v12 = mk(&[0.0, 12.0, 24.0, 36.0]);
        let v6 = mk(&[0.0, 6.0, 12.0, 18.0]);
        assert!((v12 - phase_per_yr).abs() < 1e-9);
        assert!((v6 - phase_per_yr).abs() < 1e-9);
    }

    /// Network DOF never upgrades correlated interferograms into independent
    /// empirical evidence, and the velocity component carries separate metadata.
    #[test]
    #[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
    fn uncertainty_layers_declare_scope_without_an_empirical_claim() {
        let dir = std::env::temp_dir().join("dolphin_uncertainty_scale_tags");
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = DisplacementWorkflow {
            work_directory: dir.clone(),
            ..Default::default()
        };
        let gt = [0.0, 30.0, 0.0, 120.0, 0.0, -30.0];
        let displacement = Array3::<f64>::zeros((2, 2, 2));
        let variance = Array3::from_elem((2, 2, 2), 4.0);
        let sigma = Array2::from_elem((2, 2), 2.0);
        let crlb = Array3::from_elem((2, 2, 2), 1.0);
        let conncomp = Array3::<u32>::zeros((0, 2, 2));
        let diagnostics = VelocityTemporalDiagnostics {
            valid_date_count: Array2::from_elem((2, 2), 8),
            regression_rank: Array2::from_elem((2, 2), 2),
            regression_dof: Array2::from_elem((2, 2), 6),
            uncertainty_status: Array2::from_elem(
                (2, 2),
                VelocityUncertaintyStatus::IidConditional,
            ),
            lag1_rho: Array2::from_elem((2, 2), 0.4),
            correlation_pair_count: Array2::from_elem((2, 2), 7),
            cadence_status: Array2::from_elem((2, 2), VelocityCadenceStatus::RegularContiguous),
            correlation_available: Array2::from_elem((2, 2), true),
            diagnostic_inflation_factor: Array2::from_elem((2, 2), 1.2),
            diagnostic_effective_sample_size: Array2::from_elem((2, 2), 5.0),
        };

        let write = |dof: usize| {
            write_outputs(
                &cfg,
                displacement.view(),
                Array2::zeros((2, 2)).view(),
                VelocityEstimator::LinearPostGaugeUnitPrecision,
                Array2::from_elem((2, 2), 0.9).view(),
                QualityLayers {
                    network_residual_dof: dof,
                    phase_linking_coherence: None,
                    phase_similarity: None,
                    unwrap_interpolated_count: None,
                    crlb_sigma: Some(&crlb),
                    closure_phase: None,
                    displacement_variance: Some(&variance),
                    network_misclosure_rms: None,
                    timeseries_residual_rms: None,
                    velocity_sigma: Some(&sigma),
                    velocity_diagnostics: Some(&diagnostics),
                    connected_components: &conncomp,
                    velocity_terms: VelocityTermLayers::default(),
                    loop_closure: None,
                    junction_steps: None,
                    cycle_step_flag: None,
                    cycle_steps: None,
                },
                Some(32614),
                gt,
            )
            .unwrap();
        };
        let tag = |name: &str, key: &str| {
            use gdal::Metadata;
            gdal::Dataset::open(dir.join(name))
                .unwrap()
                .metadata_item(key, "")
                .unwrap_or_default()
        };

        write(0);
        assert_eq!(
            tag("velocity_sigma.tif", "UNCERTAINTY_COMPONENT"),
            "independent_residual_conditional"
        );
        assert_eq!(
            tag("velocity_sigma.tif", "TEMPORAL_GAUGE"),
            "acquisition_0_excluded"
        );
        assert_eq!(
            tag("velocity_sigma.tif", "CALIBRATION_STATUS"),
            "uncalibrated_component"
        );
        assert_eq!(tag("velocity.tif", "UNITTYPE"), "rad/yr");
        assert_eq!(
            tag("velocity.tif", "VELOCITY_ESTIMATOR"),
            "linear_post_gauge_unit_precision"
        );
        assert_eq!(tag("velocity_sigma.tif", "UNITTYPE"), "rad/yr");
        assert!(tag("velocity_sigma.tif", "POSTERIOR_DOF").is_empty());
        assert_eq!(
            tag("displacement_variance_00.tif", "UNCERTAINTY_SCOPE"),
            "independent_ifg_parameter_covariance_diagonal_approximation"
        );
        assert_eq!(
            tag("displacement_variance_00.tif", "IFG_ERROR_ASSUMPTION"),
            "independent"
        );
        assert_eq!(tag("displacement_variance_00.tif", "UNITTYPE"), "rad^2");
        assert_eq!(
            tag("displacement_variance_00.tif", "SPATIAL_COVARIANCE"),
            "target_reference_covariance_not_modeled"
        );
        assert_eq!(
            tag(
                "displacement_variance_00.tif",
                "SPATIAL_REFERENCE_PROPAGATION"
            ),
            "independent_pixel_variances_added"
        );
        assert_eq!(
            tag("displacement_variance_00.tif", "NETWORK_RESIDUAL_DOF"),
            "0"
        );
        assert_eq!(tag("crlb_sigma_00.tif", "UNCERTAINTY_SCALE"), "crlb_bound");
        assert_eq!(
            tag("crlb_sigma_00.tif", "UNCERTAINTY_SCOPE"),
            "per_ministack_marginal_crlb"
        );
        assert_eq!(
            tag("crlb_sigma_00.tif", "TEMPORAL_COVARIANCE"),
            "not_propagated"
        );
        assert_eq!(
            tag("crlb_sigma_00.tif", "CALIBRATION_STATUS"),
            "not_calibrated"
        );
        assert_eq!(tag("crlb_sigma_00.tif", "INFERENCE_READY"), "false");
        assert!(tag("crlb_sigma_00.tif", "DESCRIPTION").contains("not global per-date"));
        assert_eq!(tag("crlb_sigma_00.tif", "UNITTYPE"), "rad");
        assert_eq!(
            tag("velocity_uncertainty_status.tif", "VALUE_MAP"),
            "0=unavailable;1=iid_conditional"
        );
        assert_eq!(
            tag("velocity_cadence_status.tif", "VALUE_MAP"),
            "0=unavailable;1=regular_contiguous;2=irregular;3=missing"
        );
        assert_eq!(
            tag("velocity_valid_date_count.tif", "EVIDENCE_ROLE"),
            "fit_support"
        );
        assert_eq!(
            tag("velocity_lag1_rho.tif", "EVIDENCE_ROLE"),
            "diagnostic_only"
        );
        assert_eq!(
            tag(
                "velocity_diagnostic_inflation_factor.tif",
                "INFERENTIAL_USE"
            ),
            "prohibited"
        );
        for name in [
            "velocity_uncertainty_status.tif",
            "velocity_cadence_status.tif",
            "velocity_correlation_available.tif",
        ] {
            let dataset = gdal::Dataset::open(dir.join(name)).unwrap();
            assert!(
                dataset.rasterband(1).unwrap().no_data_value().is_none(),
                "zero is valid data in {name}"
            );
        }
        assert!(dir.join("velocity_valid_date_count.tif").exists());
        assert!(dir
            .join("velocity_diagnostic_effective_sample_size.tif")
            .exists());
        for (name, expected) in [
            ("velocity_sigma.tif", 2.0_f32),
            ("displacement_variance_00.tif", 4.0_f32),
        ] {
            let dataset = gdal::Dataset::open(dir.join(name)).unwrap();
            assert_eq!(dataset.raster_size(), (2, 2));
            assert_eq!(dataset.geo_transform().unwrap(), gt);
            assert_eq!(dataset.spatial_ref().unwrap().auth_code().unwrap(), 32614);
            assert!(dataset.rasterband(1).unwrap().no_data_value().is_none());
            let raster = dolphin_io::read_raster::<f32>(&dir.join(name)).unwrap();
            assert!(raster.data.iter().all(|&value| value == expected));
        }

        write(3);
        assert_eq!(
            tag("displacement_variance_01.tif", "UNCERTAINTY_SCOPE"),
            "independent_ifg_parameter_covariance_diagonal_approximation"
        );
        assert_eq!(
            tag("displacement_variance_01.tif", "NETWORK_RESIDUAL_DOF"),
            "3"
        );
        assert_eq!(
            tag("displacement_variance_01.tif", "CALIBRATION_STATUS"),
            "not_calibrated"
        );
        assert!(tag("displacement_variance_01.tif", "DESCRIPTION")
            .contains("rather than independent empirical evidence"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uncertainty_cogs_preserve_meter_scaling_and_units() {
        let dir = std::env::temp_dir().join("dolphin_uncertainty_meter_units");
        let _ = std::fs::remove_dir_all(&dir);
        let mut cfg = DisplacementWorkflow {
            work_directory: dir.clone(),
            ..Default::default()
        };
        cfg.input_options.wavelength = Some(2.0 * std::f64::consts::PI);
        let spatial = SpatialProducts {
            disp_rad_uncorrected: None,
            disp_rad: Array3::zeros((1, 2, 2)),
            vel_rad: Array2::from_elem((2, 2), 6.0),
            velocity_estimator: VelocityEstimator::LinearPostGaugeUnitPrecision,
            velocity_model: VelocityModel::default(),
            velocity_terms: VelocityTerms::default(),
            loop_closure: None,
            junctions: Vec::new(),
            cycle_steps: CycleStepDetection::unjudged(2, 2),
            temporal_coherence: Array2::from_elem((2, 2), 0.9),
            validity_mask: Array2::from_elem((2, 2), true),
            burst_coverage: Vec::new(),
            phase_linking_coherence: None,
            phase_similarity: None,
            unwrap_interpolated_count: None,
            crlb_sigma: None,
            closure_phase: None,
            corrections: CorrectionLayers {
                ionosphere: None,
                troposphere: None,
                solid_earth_tide: None,
                plate_motion: None,
                ionosphere_velocity_sigma: None,
                los_geometry: None,
            },
            geotransform: [0.0, 30.0, 0.0, 60.0, 0.0, -30.0],
            reference_point: Some((0, 0)),
            reference_selection: Some(ReferenceSelection::CONFIGURED),
            posterior_variance_rad: Some(Array3::from_elem((1, 2, 2), 4.0)),
            network_misclosure_rad: None,
            timeseries_residual_rad: None,
            velocity_sigma_rad: Some(Array2::from_elem((2, 2), 2.0)),
            velocity_diagnostics: None,
            interferogram_pairs: vec![(0, 1)],
            unwrap_connected_components: Array3::zeros((0, 2, 2)),
            production_covariance: None,
        };
        let scaled = scale_outputs(&cfg, &spatial);
        write_outputs(
            &cfg,
            scaled.displacement.view(),
            scaled.velocity.view(),
            spatial.velocity_estimator,
            spatial.temporal_coherence.view(),
            QualityLayers {
                network_residual_dof: 0,
                phase_linking_coherence: None,
                phase_similarity: None,
                unwrap_interpolated_count: None,
                crlb_sigma: None,
                closure_phase: None,
                displacement_variance: scaled.displacement_variance.as_ref(),
                network_misclosure_rms: None,
                timeseries_residual_rms: None,
                velocity_sigma: scaled.velocity_sigma.as_ref(),
                velocity_diagnostics: None,
                connected_components: &spatial.unwrap_connected_components,
                velocity_terms: VelocityTermLayers::default(),
                loop_closure: None,
                junction_steps: None,
                cycle_step_flag: None,
                cycle_steps: None,
            },
            Some(32614),
            spatial.geotransform,
        )
        .unwrap();

        for (name, expected, unit) in [
            ("velocity.tif", -3.0_f32, "m/yr"),
            ("velocity_sigma.tif", 1.0_f32, "m/yr"),
            ("displacement_variance_00.tif", 1.0_f32, "m^2"),
        ] {
            use gdal::Metadata;
            let dataset = gdal::Dataset::open(dir.join(name)).unwrap();
            assert_eq!(dataset.metadata_item("UNITTYPE", "").as_deref(), Some(unit));
            assert_eq!(dataset.raster_size(), (2, 2));
            assert_eq!(dataset.geo_transform().unwrap(), spatial.geotransform);
            assert_eq!(dataset.spatial_ref().unwrap().auth_code().unwrap(), 32614);
            assert!(dataset.rasterband(1).unwrap().no_data_value().is_none());
            let raster = dolphin_io::read_raster::<f32>(&dir.join(name)).unwrap();
            assert!(raster.data.iter().all(|&value| value == expected));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Issue #25, found by diffing dolphin v0.35.0's and v0.42.0's config
    /// defaults: an unconfigured `interferogram_network` produced **zero pairs**
    /// and failed the run, where dolphin falls back to a network. dolphinRust
    /// holds the pinned v0.35.0 behavior — single-reference on date 0.
    #[test]
    fn unconfigured_network_falls_back_to_single_reference() {
        let cfg = DisplacementWorkflow::default();
        assert_eq!(cfg.interferogram_network, Default::default());
        let pairs = network(&cfg, &[0.0, 12.0, 24.0, 36.0]);
        assert_eq!(pairs, vec![(0, 1), (0, 2), (0, 3)]);
    }

    /// The fallback must not fire when any option is set — a config asking for
    /// nearest-2 must not silently also get the single-reference pairs.
    #[test]
    fn configured_network_does_not_get_the_fallback() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.interferogram_network.max_bandwidth = Some(2);
        let pairs = network(&cfg, &[0.0, 12.0, 24.0, 36.0]);
        assert_eq!(pairs, vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]);
    }

    #[test]
    fn workflow_network_options_map_to_network_builder() {
        let days = [0.0, 5.0, 20.0, 45.0];
        let cases = [
            (
                InterferogramNetwork {
                    reference_idx: Some(1),
                    ..Default::default()
                },
                vec![(0, 1), (1, 2), (1, 3)],
            ),
            (
                InterferogramNetwork {
                    max_bandwidth: Some(1),
                    ..Default::default()
                },
                vec![(0, 1), (1, 2), (2, 3)],
            ),
            (
                InterferogramNetwork {
                    max_temporal_baseline: Some(15.0),
                    ..Default::default()
                },
                vec![(0, 1), (1, 2)],
            ),
            (
                InterferogramNetwork {
                    indexes: Some(vec![(0, 3), (1, 3)]),
                    ..Default::default()
                },
                vec![(0, 3), (1, 3)],
            ),
        ];
        for (configured, expected) in cases {
            let cfg = DisplacementWorkflow {
                interferogram_network: configured,
                ..Default::default()
            };
            assert_eq!(network(&cfg, &days), expected);
        }
    }

    #[test]
    fn workflow_date_format_maps_to_acquisition_parser() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.input_options.cslc_date_fmt = "%Y-%m-%d".into();
        let files = [
            PathBuf::from("burst_2024-01-02.h5"),
            PathBuf::from("burst_2024-01-17.h5"),
        ];
        assert_eq!(acquisition_days(&cfg, &files).unwrap(), vec![0.0, 15.0]);
    }

    /// `run_interpolation` is accepted and takes pinned dolphin v0.35.0's mask
    /// choice: a nonzero similarity threshold replaces the correlation test, and
    /// zero falls back to per-interferogram correlation.
    #[test]
    fn run_interpolation_maps_to_pinned_mask_choice() {
        let mut cfg = DisplacementWorkflow::default();
        assert!(interpolation_plan(&cfg, None).unwrap().is_none());
        assert!(!interpolation_uses_similarity(&cfg));
        cfg.unwrap_options.run_interpolation = true;
        validate_config(&cfg).unwrap();
        assert!(interpolation_uses_similarity(&cfg));
        let similarity = Array2::from_elem((2, 2), 0.5);
        let plan = interpolation_plan(&cfg, Some(similarity.view()))
            .unwrap()
            .unwrap();
        assert!(plan.similarity.is_some());
        assert_eq!((plan.cutoff, plan.max_radius), (0.3, 51));
        assert!(interpolation_plan(&cfg, None).is_err());
        let options = &mut cfg.unwrap_options.preprocess_options;
        options.interpolation_similarity_threshold = 0.0;
        options.interpolation_cor_threshold = 0.25;
        let plan = interpolation_plan(&cfg, None).unwrap().unwrap();
        assert!(plan.similarity.is_none());
        assert_eq!(plan.cutoff, 0.25);
        cfg.unwrap_options
            .preprocess_options
            .interpolation_cor_threshold = 1.5;
        let error = validate_config(&cfg).unwrap_err().to_string();
        assert!(error.contains("interpolation_cor_threshold"), "{error}");
    }

    #[test]
    fn covariance_operator_rejects_unsupported_producer_scope_before_io() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.phase_linking.write_covariance_operator = true;
        cfg.timeseries_options.method = TimeseriesMethod::L2;
        cfg.phase_linking.shp_method = ShpMethod::Rect;
        for method in [ShpMethod::Rect, ShpMethod::Glrt, ShpMethod::Ks] {
            cfg.phase_linking.shp_method = method;
            validate_config(&cfg)
                .expect("Rect, GLRT, and KS capture share the frozen source-factor identity");
        }

        cfg.phase_linking.max_num_compressed = 0;
        assert!(validate_config(&cfg)
            .unwrap_err()
            .to_string()
            .contains("max_num_compressed > 0"));
        cfg.phase_linking.max_num_compressed = 10;

        cfg.worker_settings.compute_backend = ComputeBackend::Gpu;
        assert!(validate_config(&cfg)
            .unwrap_err()
            .to_string()
            .contains("CPU f64"));
        cfg.worker_settings.compute_backend = ComputeBackend::Cpu;

        cfg.phase_linking.output_reference_idx = Some(1);
        assert!(validate_config(&cfg)
            .unwrap_err()
            .to_string()
            .contains("output_reference_idx unset"));
        cfg.phase_linking.output_reference_idx = Some(0);
        assert!(validate_config(&cfg)
            .unwrap_err()
            .to_string()
            .contains("output_reference_idx unset"));
        cfg.phase_linking.output_reference_idx = None;

        cfg.phase_linking.compressed_slc_plan = CompressedSlcPlan::FirstPerMinistack;
        assert!(validate_config(&cfg)
            .unwrap_err()
            .to_string()
            .contains("compressed_slc_plan = always_first"));
        cfg.phase_linking.compressed_slc_plan = CompressedSlcPlan::AlwaysFirstLegacy;
        validate_config(&cfg).expect("the replay follows either always_first reference rule");
        cfg.phase_linking.compressed_slc_plan = CompressedSlcPlan::AlwaysFirst;

        cfg.phase_linking.correct_phase_bias = true;
        assert!(validate_config(&cfg)
            .unwrap_err()
            .to_string()
            .contains("correct_phase_bias = false"));
        cfg.phase_linking.correct_phase_bias = false;

        cfg.timeseries_options.method = TimeseriesMethod::L1;
        assert!(validate_config(&cfg)
            .unwrap_err()
            .to_string()
            .contains("timeseries_options.method = l2"));
    }

    #[test]
    #[ignore = "run through the isolated wrapper to avoid GDAL/HDF5 process-global races"]
    fn covariance_finalization_rehashes_original_manifest_before_commit_isolated() {
        let root = std::env::temp_dir().join(format!(
            "dolphin_covariance_final_manifest_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let paths = (0..3)
            .map(|date| root.join(format!("source_{date}.h5")))
            .collect::<Vec<_>>();
        for (date, path) in paths.iter().enumerate() {
            let values = Array2::from_shape_fn((5, 5), |(row, col)| {
                Cf32::new(1.0 + date as f32 + row as f32 * 0.1, col as f32 * 0.2)
            });
            let file = hdf5::File::create(path).unwrap();
            file.new_dataset_builder()
                .with_data(&values)
                .create("data")
                .unwrap();
        }
        let mut cfg = DisplacementWorkflow {
            work_directory: root.join("work"),
            cslc_file_list: paths.clone(),
            ..DisplacementWorkflow::default()
        };
        cfg.input_options.subdataset = Some("/data".to_owned());
        cfg.phase_linking.half_window = HalfWindow { y: 1, x: 1 };
        cfg.phase_linking.empirical_source_factor.half_window = HalfWindow { y: 1, x: 1 };
        cfg.output_options.strides = Strides { y: 1, x: 1 };
        let groups = BTreeMap::from([("burst".to_owned(), vec![0, 1, 2])]);
        let artifact = CovarianceCaptureArtifact::create(&cfg, &groups, None).unwrap();

        let changed = Array2::from_elem((5, 5), Cf32::new(99.0, -3.0));
        let file = hdf5::File::create(&paths[1]).unwrap();
        file.new_dataset_builder()
            .with_data(&changed)
            .create("data")
            .unwrap();
        drop(file);

        let error = artifact
            .finish(BTreeMap::new())
            .err()
            .expect("manifest mutation must fail")
            .to_string();
        assert!(error.contains("immutable CSLC members"), "{error}");
        assert!(!cfg
            .work_directory
            .join(crate::covariance_artifact::COVARIANCE_OPERATOR_FILENAME)
            .exists());
        assert!(!cfg
            .work_directory
            .join(crate::covariance_artifact::COVARIANCE_OPERATOR_MANIFEST_FILENAME)
            .exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn covariance_finalization_rehashes_original_manifest_before_commit() {
        run_isolated_hdf5_test(
            "displacement::tests::covariance_finalization_rehashes_original_manifest_before_commit_isolated",
        );
    }

    #[test]
    fn covariance_operator_rejects_groundpulse_and_resumable_modes_before_source_io() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.phase_linking.write_covariance_operator = true;
        cfg.phase_linking.shp_method = ShpMethod::Rect;
        cfg.timeseries_options.method = TimeseriesMethod::L2;
        cfg.cslc_file_list = vec![PathBuf::from("definitely-missing-covariance-source.h5")];

        let error =
            run_displacement_with_output_policy(&cfg, DisplacementOutputPolicy::GroundPulse)
                .err()
                .expect("GroundPulse covariance capture must fail")
                .to_string();
        assert!(error.contains("GroundPulse output policy"), "{error}");

        let error = run_displacement_resumable(&cfg)
            .err()
            .expect("resumable covariance capture must fail")
            .to_string();
        assert!(error.contains("full batch"), "{error}");
    }

    /// Issue #192: an unset output reference plans dolphin v0.42.9's
    /// `always_first` rule, the newest carried compressed SLC, and the junction
    /// provenance records the reference each later ministack actually used. An
    /// explicit 0 references the output to the oldest carried compressed SLC
    /// while compression stays on the newest (`stack.py:568-591`).
    #[test]
    fn default_workflow_references_the_newest_compressed_slc_and_records_it() {
        let references = |cfg: &DisplacementWorkflow| {
            let series = Array3::<f64>::zeros((59, 2, 2));
            let components = Array3::<u32>::ones((59, 2, 2));
            let pairs: Vec<(usize, usize)> = (0..59).map(|k| (k, k + 1)).collect();
            phase_step_diagnostics(cfg, series.view(), components.view(), &pairs)
                .unwrap()
                .junctions
                .iter()
                .map(|junction| {
                    let reference = junction.summary.reference.unwrap();
                    (
                        reference.num_compressed,
                        reference.output_reference_idx,
                        reference.compressed_reference_idx,
                    )
                })
                .collect::<Vec<_>>()
        };
        let mut cfg = DisplacementWorkflow::default();
        cfg.phase_linking.ministack_size = 15;
        cfg.phase_linking.max_num_compressed = 5;
        assert_eq!(cfg.phase_linking.output_reference_idx, None);
        assert_eq!(
            cfg.phase_linking.compressed_slc_plan,
            CompressedSlcPlan::AlwaysFirst
        );
        let newest = vec![(1, 0, 0), (2, 1, 1), (3, 2, 2)];
        assert_eq!(references(&cfg), newest);
        cfg.phase_linking.output_reference_idx = Some(0);
        assert_eq!(
            references(&cfg),
            vec![(1, 0, 0), (2, 0, 1), (3, 0, 2)],
            "an explicit 0 is index 0, as in dolphin's planner"
        );
        cfg.phase_linking.output_reference_idx = None;

        cfg.phase_linking.compressed_slc_plan = CompressedSlcPlan::AlwaysFirstLegacy;
        assert_eq!(references(&cfg), vec![(1, 0, 0), (2, 0, 0), (3, 0, 0)]);
    }

    #[test]
    fn workflow_phase_linking_options_map_to_sequential_config() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.phase_linking.ministack_size = 7;
        cfg.phase_linking.max_num_compressed = 3;
        cfg.phase_linking.output_reference_idx = Some(4);
        cfg.phase_linking.half_window = HalfWindow { y: 5, x: 6 };
        cfg.phase_linking.use_evd = true;
        cfg.phase_linking.beta = 0.17;
        cfg.phase_linking.zero_correlation_threshold = 0.23;
        cfg.phase_linking.shp_method = ShpMethod::Ks;
        cfg.phase_linking.shp_alpha = 0.007;
        cfg.phase_linking.compressed_slc_plan = CompressedSlcPlan::LastPerMinistack;
        cfg.phase_linking.write_crlb = false;
        cfg.phase_linking.write_closure_phase = false;
        cfg.phase_linking.calc_average_coh = true;
        cfg.phase_linking.correct_phase_bias = true;
        cfg.output_options.strides = Strides { y: 2, x: 3 };
        cfg.timeseries_options.use_coherence_weights = false;
        cfg.timeseries_options.write_velocity_uncertainty = false;

        let mapped = sequential_config(&cfg);
        assert_eq!(mapped.ministack_size, 7);
        assert_eq!(mapped.max_num_compressed, 3);
        assert_eq!(mapped.output_reference_idx, Some(4));
        assert_eq!(mapped.half_window, HalfWindow { y: 5, x: 6 });
        assert_eq!(mapped.strides, Strides { y: 2, x: 3 });
        assert!(mapped.use_evd);
        assert_eq!(mapped.beta, 0.17);
        assert_eq!(mapped.zero_correlation_threshold, 0.23);
        assert_eq!(mapped.shp_method, ShpMethod::Ks);
        assert_eq!(mapped.shp_alpha, 0.007);
        assert_eq!(
            mapped.compressed_slc_plan,
            CompressedSlcPlan::LastPerMinistack
        );
        assert!(!mapped.compute_crlb);
        assert!(mapped.compute_closure_phase, "phase-bias forces closure");
        assert!(mapped.compute_average_coherence);

        cfg.phase_linking.correct_phase_bias = false;
        cfg.phase_linking.write_closure_phase = true;
        cfg.timeseries_options.use_coherence_weights = true;
        let forced = sequential_config(&cfg);
        assert!(forced.compute_crlb, "coherence weighting forces CRLB");
        assert!(forced.compute_closure_phase, "write flag maps to closure");
    }

    #[test]
    fn workflow_compute_backend_maps_to_every_engine_entry() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.worker_settings.compute_backend = ComputeBackend::Gpu;
        assert_eq!(configured_compute_backend(&cfg), ComputeBackend::Gpu);
    }

    #[test]
    fn worker_block_shape_controls_phase_link_tile_count() {
        let dims = (24, 24);
        let nslc = 5;
        let stack = synth_stack(nslc, dims.0, dims.1);
        let engine = ComputeEngine::new(ComputeBackend::Cpu);
        let mut cfg = tiled_cfg(Strides { y: 1, x: 1 }, HalfWindow { y: 1, x: 1 }, (8, 8));
        let small = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |block| Ok(stack.slice(s![.., block.rows(), block.cols()]).to_owned()),
            |_| Ok(None),
        )
        .unwrap();
        cfg.worker_settings.block_shape = (64, 64);
        let large = phase_link_tiled(
            &cfg,
            dims,
            nslc,
            &engine,
            |block| Ok(stack.slice(s![.., block.rows(), block.cols()]).to_owned()),
            |_| Ok(None),
        )
        .unwrap();
        assert!(small.total_tiles > large.total_tiles);
    }

    #[test]
    fn native_unwrap_options_map_to_backend_config() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.unwrap_options.snaphu_options.ntiles = (3, 4);
        cfg.unwrap_options.snaphu_options.cost = "defo".into();
        let mapped = native_config(&cfg, (4_096, 4_096));
        assert_eq!(mapped.tile, Some((3, 4)), "explicit tiles override auto");
        assert!(matches!(mapped.cost, CostMode::Defo));
    }

    #[test]
    fn snaphu_unwrap_options_map_to_backend_config_and_auto_tile() {
        let mut cfg = DisplacementWorkflow::default();
        let options = &mut cfg.unwrap_options.snaphu_options;
        options.ntiles = (2, 3);
        options.tile_overlap = (11, 13);
        options.n_parallel_tiles = 5;
        options.init_method = "mst".into();
        options.cost = "defo".into();
        let explicit = unwrap_config(&cfg, (2_048, 1_536));
        assert_eq!(explicit.ntiles, (2, 3));
        assert_eq!(explicit.tile_overlap, (11, 13));
        assert_eq!(explicit.nproc, 5);
        assert!(matches!(explicit.init, InitMethod::Mst));
        assert!(matches!(explicit.cost, CostMode::Defo));

        cfg.unwrap_options.snaphu_options.auto_tile = true;
        let auto = unwrap_config(&cfg, (2_048, 1_536));
        let (expected_tiles, expected_processes) = auto_tiling((2_048, 1_536));
        assert_eq!(auto.ntiles, expected_tiles);
        assert_eq!(auto.nproc, expected_processes);
        assert_eq!(auto.tile_overlap, (11, 13));
    }

    #[test]
    fn tophu_unwrap_options_map_to_backend_config() {
        let mut cfg = DisplacementWorkflow::default();
        let options = &mut cfg.unwrap_options.tophu_options;
        options.ntiles = (4, 5);
        options.downsample_factor = (6, 7);
        options.init_method = "mst".into();
        options.cost = "defo".into();
        let mapped = tophu_config(&cfg);
        assert_eq!(mapped.ntiles, (4, 5));
        assert_eq!(mapped.downsample_factor, (6, 7));
        assert_eq!(mapped.tile_overlap, TophuConfig::default().tile_overlap);
        assert!(matches!(mapped.init, InitMethod::Mst));
        assert!(matches!(mapped.cost, CostMode::Defo));
    }

    #[test]
    fn unsupported_worker_config_fails_before_io_at_every_entry_point() {
        let missing = PathBuf::from("missing_worker_config_contract.h5");
        let mut worker_cfg = DisplacementWorkflow {
            cslc_file_list: vec![missing.clone()],
            ..Default::default()
        };
        worker_cfg.worker_settings.threads_per_worker = 2;
        let mut stride_cfg = worker_cfg.clone();
        stride_cfg.worker_settings.threads_per_worker = 1;
        stride_cfg.output_options.strides.y = 0;
        let state = DisplacementState {
            input_groups: BTreeMap::new(),
            bursts: Vec::new(),
        };
        for (path, cfg) in [
            ("worker_settings.threads_per_worker", worker_cfg),
            ("output_options.strides.y", stride_cfg),
        ] {
            let errors = [
                run_displacement(&cfg).err().expect("batch config guard"),
                run_displacement_resumable(&cfg)
                    .err()
                    .expect("resumable config guard"),
                update_displacement(&state, &cfg)
                    .err()
                    .expect("update config guard"),
            ];
            for error in errors {
                assert!(error.to_string().contains(path), "{error}");
            }
        }
        assert!(!missing.exists(), "fixture must remain nonexistent");
    }

    #[test]
    fn incremental_update_rejects_removed_layover_shadow_mask_before_io() {
        let mut cfg = tiled_cfg(Strides { y: 1, x: 1 }, HalfWindow { y: 1, x: 1 }, (8, 8));
        let old = PathBuf::from("cslc_20230101.h5");
        let new = PathBuf::from("cslc_20230113.h5");
        cfg.cslc_file_list = vec![old.clone(), new];
        let state = DisplacementState {
            input_groups: BTreeMap::from([(
                "single".into(),
                InputGroupState {
                    files: vec![old],
                    mask: Some(MaskFileState {
                        path: PathBuf::from("layover_shadow_mask.tif"),
                        fingerprint: [0; 32],
                        effective_dataset_fingerprint: [0; 32],
                    }),
                },
            )]),
            bursts: Vec::new(),
        };

        let error = match update_displacement(&state, &cfg) {
            Err(error) => error,
            Ok(_) => panic!("removing a configured mask must fail"),
        };
        assert!(error.to_string().contains("layover/shadow mask"), "{error}");
        assert!(error.to_string().contains("changed"), "{error}");
    }

    #[test]
    fn configured_mask_requires_gtiff_driver() {
        let path = std::env::temp_dir().join(format!(
            "dolphinrust_mask_driver_{}.vrt",
            std::process::id()
        ));
        std::fs::write(
            &path,
            r#"<VRTDataset rasterXSize="1" rasterYSize="1"><VRTRasterBand dataType="Byte" band="1"/></VRTDataset>"#,
        )
        .unwrap();
        let error = ensure_gtiff_mask(&path).unwrap_err();
        assert!(error.to_string().contains("GTiff"), "{error}");
        assert!(error.to_string().contains("VRT"), "{error}");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn configured_mask_requires_exactly_one_raster_band() {
        let path = std::env::temp_dir().join(format!(
            "dolphinrust_mask_band_count_{}.tif",
            std::process::id()
        ));
        let driver = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let dataset = driver
            .create_with_band_type::<u8, _>(&path, 2, 2, 2)
            .unwrap();
        drop(dataset);
        let error = ensure_gtiff_mask(&path).unwrap_err();
        assert!(
            error.to_string().contains("exactly one raster band"),
            "{error}"
        );
        assert!(error.to_string().contains("found 2"), "{error}");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn mask_identity_tracks_gdal_reported_case_variant_world_file() {
        let path = std::env::temp_dir().join(format!(
            "dolphinrust_mask_effective_files_{}.BIN",
            std::process::id()
        ));
        let world_path = path.with_extension("BNW");
        let driver = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut dataset = driver
            .create_with_band_type::<u8, _>(&path, 2, 2, 1)
            .unwrap();
        dataset
            .set_spatial_ref(&gdal::spatial_ref::SpatialRef::from_epsg(32611).unwrap())
            .unwrap();
        drop(dataset);

        std::fs::write(&world_path, b"30\n0\n0\n-30\n15\n45\n").unwrap();
        let baseline = capture_mask_file(&path).unwrap();
        let dataset = ensure_gtiff_mask(&path).unwrap();
        assert_eq!(
            dataset.geo_transform().unwrap(),
            [0.0, 30.0, 0.0, 60.0, 0.0, -30.0]
        );

        std::fs::write(&world_path, b"30\n0\n0\n-30\n45\n45\n").unwrap();
        let changed = capture_mask_file(&path).unwrap();
        assert_ne!(
            changed.effective_dataset_fingerprint,
            baseline.effective_dataset_fingerprint
        );

        std::fs::write(&world_path, b"30\n0\n0\n-30\n15\n45\n").unwrap();
        assert_eq!(capture_mask_file(&path).unwrap(), baseline);
        std::fs::remove_file(&world_path).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn mask_identity_binds_effective_grid_when_gdal_precedence_changes() {
        struct ConfigGuard(&'static str);

        impl Drop for ConfigGuard {
            fn drop(&mut self) {
                let _ = gdal::config::clear_thread_local_config_option(self.0);
            }
        }

        const OPTION: &str = "GDAL_GEOREF_SOURCES";
        let _guard = ConfigGuard(OPTION);
        let path = std::env::temp_dir().join(format!(
            "dolphinrust_mask_georef_precedence_{}.tif",
            std::process::id()
        ));
        let mut aux_path = path.as_os_str().to_os_string();
        aux_path.push(".aux.xml");
        let aux_path = PathBuf::from(aux_path);
        let driver = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut dataset = driver
            .create_with_band_type::<u8, _>(&path, 2, 2, 1)
            .unwrap();
        dataset
            .set_geo_transform(&[0.0, 30.0, 0.0, 60.0, 0.0, -30.0])
            .unwrap();
        dataset
            .set_spatial_ref(&gdal::spatial_ref::SpatialRef::from_epsg(32611).unwrap())
            .unwrap();
        drop(dataset);
        std::fs::write(
            &aux_path,
            br#"<PAMDataset>
  <SRS dataAxisToSRSAxisMapping="1,2">EPSG:4326</SRS>
  <GeoTransform>100, 2, 0, 200, 0, -2</GeoTransform>
</PAMDataset>
"#,
        )
        .unwrap();

        gdal::config::set_thread_local_config_option(OPTION, "PAM,INTERNAL").unwrap();
        let pam_first = capture_mask_file(&path).unwrap();
        gdal::config::set_thread_local_config_option(OPTION, "INTERNAL,PAM").unwrap();
        let internal_first = capture_mask_file(&path).unwrap();
        assert_eq!(pam_first.fingerprint, internal_first.fingerprint);
        assert_ne!(
            pam_first.effective_dataset_fingerprint,
            internal_first.effective_dataset_fingerprint
        );

        gdal::config::clear_thread_local_config_option(OPTION).unwrap();
        std::fs::remove_file(aux_path).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn group_contracts_bind_masks_for_every_active_burst_before_cslc_io() {
        let mask_path = std::env::temp_dir().join(format!(
            "dolphinrust_group_mask_identity_{}.tif",
            std::process::id()
        ));
        let geotransform = [0.0, 30.0, 0.0, 60.0, 0.0, -30.0];
        write_raster(
            &mask_path,
            Array2::from_elem((2, 2), 1_u8).view(),
            geotransform,
            Some(32611),
            Some(0.0),
        )
        .unwrap();
        let a0 = PathBuf::from("missing_a_20230101.h5");
        let b0 = PathBuf::from("missing_b_20230101.h5");
        let a1 = PathBuf::from("missing_a_20230113.h5");
        let b1 = PathBuf::from("missing_b_20230113.h5");
        let mut cfg = DisplacementWorkflow {
            cslc_file_list: vec![a0.clone(), b0.clone()],
            ..Default::default()
        };
        let initial_groups =
            BTreeMap::from([("a".into(), vec![0_usize]), ("b".into(), vec![1_usize])]);
        let masks = BTreeMap::from([("a".into(), None), ("b".into(), Some(mask_path.clone()))]);
        let previous = capture_input_groups(&cfg, &initial_groups, &masks).unwrap();
        assert_eq!(previous.len(), 2, "crop-excluded groups must remain bound");

        cfg.cslc_file_list = vec![a0, b0, a1, b1];
        let updated_groups = BTreeMap::from([
            ("a".into(), vec![0_usize, 2]),
            ("b".into(), vec![1_usize, 3]),
        ]);
        validate_updated_input_groups(&previous, &cfg, &updated_groups, &masks).unwrap();
        std::fs::remove_file(&mask_path).unwrap();
        write_raster(
            &mask_path,
            Array2::from_elem((2, 2), 2_u8).view(),
            geotransform,
            Some(32611),
            Some(0.0),
        )
        .unwrap();
        let error =
            validate_updated_input_groups(&previous, &cfg, &updated_groups, &masks).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("file or valid-pixel content changed"),
            "{error}"
        );
        assert!(
            cfg.cslc_file_list.iter().all(|path| !path.exists()),
            "the contract must not need CSLC I/O"
        );
        std::fs::remove_file(mask_path).unwrap();
    }

    #[test]
    fn bounded_update_rejects_external_mask_sidecar_mutation_before_cslc_io() {
        let mask_path = std::env::temp_dir().join(format!(
            "dolphinrust_bounded_sidecar_identity_{}.tif",
            std::process::id()
        ));
        let mut sidecar_path = mask_path.as_os_str().to_os_string();
        sidecar_path.push(".msk");
        let sidecar_path = PathBuf::from(sidecar_path);
        let geotransform = [0.0, 30.0, 0.0, 60.0, 0.0, -30.0];
        write_raster(
            &mask_path,
            Array2::from_elem((2, 2), 1_u8).view(),
            geotransform,
            Some(32611),
            Some(0.0),
        )
        .unwrap();
        write_raster(
            &sidecar_path,
            Array2::from_elem((2, 2), 1_u8).view(),
            geotransform,
            Some(32611),
            Some(0.0),
        )
        .unwrap();
        let old_cslc = PathBuf::from("missing_cslc_20230101.h5");
        let new_cslc = PathBuf::from("missing_cslc_20230113.h5");
        let mut initial = DisplacementWorkflow {
            cslc_file_list: vec![old_cslc.clone()],
            layover_shadow_mask_files: vec![mask_path.clone()],
            ..Default::default()
        };
        initial.output_options.bounds = Some((0.0, 0.0, 30.0, 30.0));
        initial.output_options.bounds_epsg = Some(32611);
        initial.output_options.epsg = Some(32611);
        let initial_groups = workflow_groups(&initial).unwrap();
        let initial_masks = resolve_layover_shadow_masks(
            initial.input_options.input_type,
            &initial_groups,
            &initial.layover_shadow_mask_files,
        )
        .unwrap();
        let state = DisplacementState {
            input_groups: capture_input_groups(&initial, &initial_groups, &initial_masks).unwrap(),
            bursts: Vec::new(),
        };
        let main_fingerprint = fingerprint_mask_file(&mask_path).unwrap();

        std::fs::remove_file(&sidecar_path).unwrap();
        write_raster(
            &sidecar_path,
            Array2::from_elem((2, 2), 2_u8).view(),
            geotransform,
            Some(32611),
            Some(0.0),
        )
        .unwrap();
        let mut updated = initial;
        updated.cslc_file_list.push(new_cslc.clone());
        let error = match update_displacement(&state, &updated) {
            Ok(_) => panic!("external mask sidecar mutation must fail"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("file or valid-pixel content changed"),
            "{error}"
        );
        assert_eq!(fingerprint_mask_file(&mask_path).unwrap(), main_fingerprint);
        assert!(!new_cslc.exists(), "fixture must fail before new-CSLC I/O");
        std::fs::remove_file(sidecar_path).unwrap();
        std::fs::remove_file(mask_path).unwrap();
    }

    /// #143: the DEM-error term is built from the CSLC orbits, so a granule
    /// without readable orbit metadata fails the run instead of dropping the
    /// term, and the default model carries no DEM-error column.
    #[test]
    fn dem_error_term_fails_closed_without_orbit_metadata() {
        let files = vec![
            PathBuf::from("missing_cslc_20230101.h5"),
            PathBuf::from("missing_cslc_20230113.h5"),
        ];
        let mut cfg = DisplacementWorkflow::default();
        assert!(velocity_model(&cfg, &files)
            .unwrap()
            .dem_error_sensitivity
            .is_empty());
        cfg.input_options.wavelength = Some(0.055);
        cfg.timeseries_options.estimate_dem_error = true;
        let error = velocity_model(&cfg, &files).unwrap_err().to_string();
        assert!(
            error.contains("estimate_dem_error") && error.contains("missing_cslc_20230101.h5"),
            "{error}"
        );
    }

    /// #159: a network split by an acquisition gap fails at the network stage,
    /// naming both sides, instead of panicking or publishing arbitrary offsets
    /// after unwrapping.
    #[test]
    fn disconnected_network_fails_before_unwrapping() {
        let days = [0.0, 12.0, 24.0, 108.0, 120.0];
        let error = ensure_connected_network(&[(0, 1), (1, 2), (0, 2), (3, 4)], &days)
            .unwrap_err()
            .to_string();
        assert!(error.contains("disconnected into 2 groups"), "{error}");
        assert!(error.contains("0 (day 0)..2 (day 24)"), "{error}");
        assert!(error.contains("3 (day 108)..4 (day 120)"), "{error}");
        ensure_connected_network(&[(0, 1), (1, 2), (2, 3), (3, 4)], &days).unwrap();
    }

    /// #140 (dolphin PR #674/#700): upstream rejects a real SLC dated on the most
    /// recent compressed SLC's reference date. Here compressed SLCs are only
    /// carried state whose reference is one of the prior real acquisitions, so
    /// that case is an update that repeats a prior date, and it fails before any
    /// CSLC I/O.
    #[test]
    fn update_repeating_a_prior_acquisition_date_fails_before_cslc_io() {
        let prior = vec![
            PathBuf::from("t001_000001_iw1_20230101.h5"),
            PathBuf::from("t001_000001_iw1_20230113.h5"),
        ];
        let initial = DisplacementWorkflow {
            cslc_file_list: prior.clone(),
            ..Default::default()
        };
        let groups = workflow_groups(&initial).unwrap();
        let masks = resolve_layover_shadow_masks(
            initial.input_options.input_type,
            &groups,
            &initial.layover_shadow_mask_files,
        )
        .unwrap();
        let state = DisplacementState {
            input_groups: capture_input_groups(&initial, &groups, &masks).unwrap(),
            bursts: Vec::new(),
        };
        let mut updated = initial;
        updated
            .cslc_file_list
            .push(PathBuf::from("t001_000001_iw1_20230113_reprocessed.h5"));
        let error = match update_displacement(&state, &updated) {
            Ok(_) => panic!("a repeated acquisition date must fail"),
            Err(error) => format!("{error:#}"),
        };
        assert!(error.contains("unique and strictly increasing"), "{error}");
        assert!(updated.cslc_file_list.iter().all(|path| !path.exists()));
    }

    /// Issue #24: the gate is off by default, so the unwrapped stack reaches the
    /// solve untouched.
    #[test]
    fn loop_closure_gate_is_off_by_default() {
        let cfg = DisplacementWorkflow::default();
        let pairs = vec![(0, 1), (1, 2), (0, 2)];
        let mut dphi = Array3::from_shape_fn((3, 2, 2), |(k, _, _)| k as f64);
        let original = dphi.clone();
        let components = one_component(&dphi);
        assert!(
            apply_loop_closure_qc(&cfg, &mut dphi, components.view(), &pairs)
                .unwrap()
                .is_none()
        );
        assert_eq!(dphi, original);
    }

    /// Enabled on a single-reference network it is a no-op with a warning, not an
    /// error: there are no loops to close, and that is a configuration mismatch
    /// rather than bad data.
    #[test]
    fn loop_closure_gate_is_a_no_op_without_loops() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        let pairs = vec![(0, 1), (0, 2), (0, 3)];
        let mut dphi = Array3::from_shape_fn((3, 2, 2), |(k, _, _)| k as f64);
        let original = dphi.clone();
        let components = one_component(&dphi);
        assert!(
            apply_loop_closure_qc(&cfg, &mut dphi, components.view(), &pairs)
                .unwrap()
                .is_none()
        );
        assert_eq!(dphi, original);
    }

    /// Enabled on a network with loops, a 2π error is masked out of the
    /// interferogram that carries it before the solve sees it.
    #[test]
    fn loop_closure_gate_masks_a_cycle_error() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        let pairs = vec![(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)];
        let phase = [0.0, 1.3, 2.9, 4.1];
        let mut dphi = Array3::from_shape_fn((pairs.len(), 4, 4), |(k, _, _)| {
            let (i, j) = pairs[k];
            phase[j] - phase[i]
        });
        dphi[(2, 1, 1)] += std::f64::consts::TAU;
        let components = one_component(&dphi);

        let qc = apply_loop_closure_qc(&cfg, &mut dphi, components.view(), &pairs)
            .unwrap()
            .expect("qc ran");
        assert!(qc.bad_loop_count[(1, 1)] > 0.0);
        for (k, value) in dphi.slice(s![.., 1, 1]).iter().enumerate() {
            assert_eq!(value.is_nan(), k == 2, "interferogram {:?}", pairs[k]);
        }
        assert!(dphi.slice(s![.., 0, 0]).iter().all(|v| v.is_finite()));
    }

    /// Issue #142: with the correction on, the same kind of error on a
    /// redundant network is repaired before the gate, so the gate passes the
    /// pixel with its true values and the QC carries the correction's record.
    #[test]
    fn loop_closure_correction_repairs_before_the_gate() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        cfg.timeseries_options.correct_unwrap_loop_errors = true;
        let pairs = build_network(
            6,
            &[0.0, 12.0, 24.0, 36.0, 48.0, 60.0],
            &NetworkConfig {
                max_bandwidth: Some(2),
                ..Default::default()
            },
        );
        let phase = [0.0, 1.3, 2.9, 3.4, 5.0, 6.1];
        let clean = Array3::from_shape_fn((pairs.len(), 5, 5), |(k, _, _)| {
            let (i, j) = pairs[k];
            phase[j] - phase[i]
        });
        let mut dphi = clean.clone();
        let erred = pairs.iter().position(|&pair| pair == (2, 3)).unwrap();
        dphi[(erred, 1, 1)] -= std::f64::consts::TAU;
        let components = one_component(&dphi);

        let qc = apply_loop_closure_qc(&cfg, &mut dphi, components.view(), &pairs)
            .unwrap()
            .expect("qc ran");
        assert!(!qc.failed_mask().iter().any(|&bad| bad));
        assert!((&dphi - &clean).iter().all(|v| v.abs() < 1e-12));
        let correction = qc.correction.expect("correction ran");
        assert_eq!(correction.corrected_interferogram_count[(1, 1)], 1.0);
        assert_eq!(correction.corrected_per_band[erred], 1);
    }

    /// The correction has no QC of its own: it is refused without the gate.
    #[test]
    fn loop_closure_correction_requires_the_gate() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.correct_unwrap_loop_errors = true;
        let error = validate_config(&cfg).unwrap_err().to_string();
        assert!(
            error.contains("requires mask_unwrap_loop_errors"),
            "{error}"
        );
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        validate_config(&cfg).unwrap();
    }

    /// No pixel is exempt from unwrap errors. Referencing every interferogram to
    /// one pixel before closure charged that pixel's error to every other pixel's
    /// loops (T013-026608-IW2, 2026-09-14: 41,835 of 41,850 pixels masked). Only
    /// the pixel with the error may be flagged, whatever its position.
    #[test]
    fn closure_does_not_inherit_the_reference_pixels_error() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        let pairs = vec![(0, 1), (0, 2), (1, 2)];
        let phase = [0.0, 1.3, 2.9];
        let mut phases = Array3::from_shape_fn((pairs.len(), 4, 5), |(k, _, col)| {
            let (i, j) = pairs[k];
            phase[j] - phase[i] + col as f64 * 0.1 + [0.0, std::f64::consts::TAU, 0.0][k]
        });
        phases[(2, 0, 0)] += std::f64::consts::TAU;
        let components = one_component(&phases);
        let qc = apply_loop_closure_qc(&cfg, &mut phases, components.view(), &pairs)
            .unwrap()
            .unwrap();
        let flagged: Vec<(usize, usize)> = qc
            .failed_mask()
            .indexed_iter()
            .filter(|(_, &bad)| bad)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(flagged, vec![(0, 0)]);
        assert!(phases.slice(s![.., 1, 2]).iter().all(|v| v.is_finite()));
    }

    /// Closure is judged on the observations as unwrapped. Subtracting a
    /// reference pixel first added that pixel's sub-cycle noise to every other
    /// pixel's residual; without it, noise at one pixel stays at that pixel.
    #[test]
    fn one_pixels_noise_stays_out_of_every_other_residual() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.mask_unwrap_loop_errors = true;
        let pairs = vec![(0, 1), (0, 2), (1, 2)];
        let phase = [0.0, 1.3, 2.9];
        let mut phases = Array3::from_shape_fn((pairs.len(), 4, 4), |(k, _, _)| {
            let (i, j) = pairs[k];
            phase[j] - phase[i]
        });
        phases[(1, 0, 0)] += 0.4 * std::f64::consts::TAU;
        let components = one_component(&phases);
        let qc = apply_loop_closure_qc(&cfg, &mut phases, components.view(), &pairs)
            .unwrap()
            .unwrap();
        assert!((qc.worst_residual_cycles[(0, 0)] - 0.4).abs() < 1e-12);
        for (index, &worst) in qc.worst_residual_cycles.indexed_iter() {
            if index != (0, 0) {
                assert!(worst < 1e-12, "{index:?} carries {worst} cycles");
            }
        }
        assert!(phases.iter().all(|v| v.is_finite()));
    }

    /// Every interferogram unwrapped as one connected component.
    fn one_component(unwrapped: &Array3<f64>) -> Array3<u32> {
        Array3::from_elem(unwrapped.dim(), 1)
    }

    fn dated_files(dates: &[&str]) -> Vec<PathBuf> {
        dates
            .iter()
            .map(|d| PathBuf::from(format!("/x/cslc_{d}.h5")))
            .collect()
    }

    /// Issue #22, default path: with neither knob set the model is linear, so the
    /// velocity fit stays on the parity-critical degree-1 estimator and no
    /// time-function layer is produced.
    #[test]
    fn default_config_leaves_the_velocity_model_linear() {
        let cfg = DisplacementWorkflow::default();
        let files = dated_files(&["20230104", "20230116"]);
        let model = velocity_model(&cfg, &files).unwrap();
        assert!(model.is_linear());

        let days = vec![0.0, 12.0];
        let displacement = Array3::from_shape_fn((1, 1, 1), |_| 0.5);
        let fit = fit_velocity(&cfg, displacement.view(), &days, None, None, &model).unwrap();
        assert!(fit.terms.seasonal_amplitude_rad.is_none());
        assert!(fit.terms.step_magnitude_rad.is_empty());
    }

    /// Relaxation onsets resolve against acquisition 0 like step dates, and the
    /// time constant passes through unchanged (issue #102).
    #[test]
    fn relaxation_terms_resolve_onset_and_tau() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.velocity_relaxation = vec![VelocityRelaxation {
            onset_date: "2023-03-05".into(),
            tau_days: 45.0,
        }];
        let files = dated_files(&["20230104", "20230609"]);
        let model = velocity_model(&cfg, &files).unwrap();
        assert!(!model.is_linear());
        assert_eq!(
            model.relaxation,
            vec![RelaxationTerm {
                onset_days: 60.0,
                tau_days: 45.0,
            }]
        );
    }

    /// A relaxation with a non-positive time constant is not a model, so the run
    /// fails instead of fitting a degenerate column.
    #[test]
    fn non_positive_relaxation_tau_fails_the_run() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.velocity_relaxation = vec![VelocityRelaxation {
            onset_date: "2023-03-05".into(),
            tau_days: 0.0,
        }];
        let error = velocity_model(&cfg, &dated_files(&["20230104"])).unwrap_err();
        assert!(error.to_string().contains("tau_days"), "{error}");
        cfg.timeseries_options.velocity_relaxation[0].onset_date = "05/03/2023".into();
        cfg.timeseries_options.velocity_relaxation[0].tau_days = 45.0;
        let error = velocity_model(&cfg, &dated_files(&["20230104"])).unwrap_err();
        assert!(error.to_string().contains("velocity_relaxation"), "{error}");
    }

    /// Step dates are resolved against acquisition 0, the same origin `days` uses.
    #[test]
    fn step_dates_resolve_to_days_from_acquisition_zero() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.velocity_step_dates = vec!["2023-01-04".into(), "2023-03-05".into()];
        let files = dated_files(&["20230104", "20230609"]);
        let model = velocity_model(&cfg, &files).unwrap();
        assert!(!model.is_linear());
        assert_eq!(model.step_days, vec![0.0, 60.0]);
    }

    /// A step the user asked for and did not get is a wrong answer, not a degraded
    /// one — a malformed date fails the run instead of dropping the term.
    #[test]
    fn malformed_step_date_fails_the_run() {
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.velocity_step_dates = vec!["04/01/2023".into()];
        let error = velocity_model(&cfg, &dated_files(&["20230104"])).unwrap_err();
        assert!(error.to_string().contains("velocity_step_dates"), "{error}");
    }

    /// The configured model reaches `fit_velocity`, separates the seasonal cycle
    /// from the rate, and emits its terms — where the linear fit on the same series
    /// reports a rate biased by the cycle.
    #[test]
    fn seasonal_model_separates_the_cycle_from_the_rate() {
        let days: Vec<f64> = (0..16).map(|t| f64::from(t) * 12.0).collect();
        let (rate_per_year, amplitude) = (5.0, 2.0);
        let omega = std::f64::consts::TAU / 365.25;
        // `fit_velocity` prepends the zero reference epoch, so the stack carries
        // dates 1..n and must evaluate to zero at day 0 — which this series does.
        let displacement = Array3::from_shape_fn((days.len() - 1, 1, 1), |(t, _, _)| {
            let time = days[t + 1];
            rate_per_year * time / 365.25 + amplitude * ((omega * time).cos() - 1.0)
        });
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.velocity_seasonal = true;
        let model = velocity_model(&cfg, &dated_files(&["20230104"])).unwrap();

        let seasonal = fit_velocity(&cfg, displacement.view(), &days, None, None, &model).unwrap();
        assert!(
            (seasonal.velocity[(0, 0)] - rate_per_year).abs() < 1e-6,
            "rate {} != {rate_per_year}",
            seasonal.velocity[(0, 0)]
        );
        let recovered = seasonal.terms.seasonal_amplitude_rad.expect("amplitude")[(0, 0)];
        assert!(
            (recovered - amplitude).abs() < 1e-6,
            "amplitude {recovered}"
        );
        assert!(seasonal.sigma.is_none());

        cfg.timeseries_options.velocity_seasonal = false;
        let linear = fit_velocity(
            &cfg,
            displacement.view(),
            &days,
            None,
            None,
            &VelocityModel::default(),
        )
        .unwrap();
        assert!(
            (linear.velocity[(0, 0)] - rate_per_year).abs() > 1.0,
            "fixture must show the linear fit absorbing the cycle, got {}",
            linear.velocity[(0, 0)]
        );
    }

    /// eo#1113: a per-acquisition DEM-error sensitivity (zero at acquisition 0)
    /// reaches the post-gauge fit; the recovered height error is within three
    /// sigma of the truth, and the sigma is the analytic OLS standard error of
    /// that coefficient on the post-gauge design `[1, t, s(t)]` (MintPy
    /// `dem_error.py` fits the same columns). The reference pixel, zero on every
    /// date, gets a zero height error and the same `NaN` sigma as its rate.
    #[test]
    fn dem_error_and_its_sigma_match_the_analytic_ols_fit() {
        let n: u32 = 40;
        let days: Vec<f64> = (0..n).map(|k| 12.0 * f64::from(k)).collect();
        // B⊥ within ±150 m over R sin θ = 550 km, in LOS phase per metre of
        // height at the Sentinel-1 wavelength.
        let phase_per_metre = -4.0 * std::f64::consts::PI / 0.055_465_763;
        let sensitivity: Vec<f64> = (0..n)
            .map(|k| 150.0 * (2.3 * f64::from(k)).sin() / 550_000.0 * phase_per_metre)
            .collect();
        let (rate_per_day, height_m) = (2.0 / 365.25, 15.0);
        let noise = |k: u32| 0.3 * (f64::from((k * k * 37) % 101) / 101.0 - 0.5);
        let signal =
            |k: usize| rate_per_day * days[k] + height_m * sensitivity[k] + noise(k as u32);
        let displacement = Array3::from_shape_fn((days.len() - 1, 1, 2), |(t, _, col)| match col {
            0 => 0.0,
            _ => signal(t + 1),
        });
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.write_velocity_uncertainty = true;
        let model = VelocityModel {
            dem_error_sensitivity: sensitivity.clone(),
            ..VelocityModel::default()
        };
        let fit =
            fit_velocity(&cfg, displacement.view(), &days, Some((0, 0)), None, &model).unwrap();
        let dem_error = fit.terms.dem_error_m.expect("DEM error fitted");
        let dem_error_sigma = fit
            .terms
            .dem_error_sigma_m
            .expect("DEM-error sigma emitted");

        // Analytic OLS on the post-gauge rows: β = N⁻¹Gᵀy, N = GᵀG, and
        // se(β₂) = sqrt(N⁻¹₂₂ · SSE / (m − 3)), N⁻¹ by the adjugate.
        let rows: Vec<[f64; 3]> = (1..days.len())
            .map(|k| [1.0, days[k], sensitivity[k]])
            .collect();
        let y: Vec<f64> = (1..days.len()).map(signal).collect();
        let normal: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| rows.iter().map(|g| g[i] * g[j]).sum())
        });
        let cofactor = |i: usize, j: usize| {
            let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
            let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
            normal[r0][c0] * normal[r1][c1] - normal[r0][c1] * normal[r1][c0]
        };
        let det: f64 = (0..3).map(|j| normal[0][j] * cofactor(0, j)).sum();
        let inverse: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| cofactor(j, i) / det));
        let gty: [f64; 3] =
            std::array::from_fn(|i| rows.iter().zip(&y).map(|(g, v)| g[i] * v).sum());
        let beta: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| inverse[i][j] * gty[j]).sum());
        let sse: f64 = rows
            .iter()
            .zip(&y)
            .map(|(g, v)| (v - (0..3).map(|i| g[i] * beta[i]).sum::<f64>()).powi(2))
            .sum();
        let expected_sigma = (inverse[2][2] * sse / (rows.len() - 3) as f64).sqrt();

        let (recovered, sigma) = (dem_error[(0, 1)], dem_error_sigma[(0, 1)]);
        assert!(
            (recovered - beta[2]).abs() < 1e-9 * beta[2].abs(),
            "{recovered} vs {}",
            beta[2]
        );
        assert!(
            (sigma - expected_sigma).abs() < 1e-9 * expected_sigma,
            "{sigma} vs analytic {expected_sigma}"
        );
        assert!(
            (recovered - height_m).abs() < 3.0 * sigma && sigma < 1.0,
            "{recovered} ± {sigma} m vs {height_m} m"
        );
        assert_eq!(dem_error[(0, 0)], 0.0);
        assert!(dem_error_sigma[(0, 0)].is_nan());
        assert!(fit.sigma.expect("velocity sigma")[(0, 0)].is_nan());
    }

    /// With `estimate_dem_error` off the model carries no sensitivity: neither
    /// DEM-error layer exists, on either fit path, and the rate, its sigma and the
    /// residual are bit-identical to the time-function estimator called directly
    /// on the post-gauge series.
    #[test]
    fn dem_error_off_emits_no_dem_layers_and_leaves_the_fit_unchanged() {
        let days: Vec<f64> = (0..16).map(|t| f64::from(t) * 12.0).collect();
        let displacement = Array3::from_shape_fn((days.len() - 1, 1, 2), |(t, _, col)| {
            let time = days[t + 1];
            match col {
                0 => 0.0,
                _ => 0.02 * time + (0.017 * time).cos() + 0.1 * (1.3 * time).sin(),
            }
        });
        let mut cfg = DisplacementWorkflow::default();
        cfg.timeseries_options.velocity_seasonal = true;
        let model = velocity_model(&cfg, &dated_files(&["20230104"])).unwrap();
        assert!(model.dem_error_sensitivity.is_empty());
        for write_sigma in [false, true] {
            cfg.timeseries_options.write_velocity_uncertainty = write_sigma;
            let fit =
                fit_velocity(&cfg, displacement.view(), &days, Some((0, 0)), None, &model).unwrap();
            assert!(fit.terms.dem_error_m.is_none());
            assert!(fit.terms.dem_error_sigma_m.is_none());
            let precision = displacement.mapv(|value| f64::from(value.is_finite()));
            let direct = estimate_velocity_with_model(
                &days[1..],
                displacement.view(),
                Some(precision.view()),
                &model,
            );
            let bits = |a: &Array2<f64>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&fit.velocity), bits(&direct.velocity));
            assert_eq!(
                bits(fit.residual_rms.as_ref().unwrap()),
                bits(&direct.residual_rms)
            );
            match write_sigma {
                true => assert_eq!(bits(fit.sigma.as_ref().unwrap()), bits(&direct.sigma)),
                false => assert!(fit.sigma.is_none()),
            }
        }
    }

    /// The bounded/tiled path re-fits through the same front door, so a configured
    /// model reaches it too — a step is recovered after re-referencing, not lost.
    #[test]
    fn bounded_trim_refits_with_the_configured_model() {
        let days: Vec<f64> = (0..12).map(|t| f64::from(t) * 12.0).collect();
        let step_day = 60.0;
        let mut products = SpatialProducts {
            // Signal scales with row so re-referencing (which subtracts the
            // reference pixel's whole series) leaves a recoverable row-to-row
            // difference rather than a flat zero.
            disp_rad_uncorrected: None,
            disp_rad: Array3::from_shape_fn((days.len() - 1, 4, 4), |(t, row, _)| {
                let time = days[t + 1];
                let scale = row as f64 + 1.0;
                (0.01 * time + f64::from(time >= step_day) * 3.0) * scale
            }),
            vel_rad: Array2::zeros((4, 4)),
            velocity_estimator: VelocityEstimator::TimeFunctionPostGaugeUnitPrecision,
            velocity_model: VelocityModel {
                seasonal: false,
                step_days: vec![step_day],
                relaxation: Vec::new(),
                dem_error_sensitivity: Vec::new(),
            },
            loop_closure: None,
            junctions: Vec::new(),
            cycle_steps: CycleStepDetection::unjudged(4, 4),
            velocity_terms: VelocityTerms::default(),
            temporal_coherence: Array2::from_elem((4, 4), 0.9),
            validity_mask: Array2::from_elem((4, 4), true),
            burst_coverage: Vec::new(),
            phase_linking_coherence: None,
            phase_similarity: None,
            unwrap_interpolated_count: None,
            crlb_sigma: None,
            closure_phase: None,
            corrections: CorrectionLayers {
                ionosphere: None,
                troposphere: None,
                solid_earth_tide: None,
                plate_motion: None,
                ionosphere_velocity_sigma: None,
                los_geometry: None,
            },
            geotransform: [0.0, 30.0, 0.0, 120.0, 0.0, -30.0],
            // In the halo, so trim re-selects a reference and re-fits.
            reference_point: Some((0, 0)),
            reference_selection: Some(ReferenceSelection::CONFIGURED),
            posterior_variance_rad: None,
            network_misclosure_rad: None,
            timeseries_residual_rad: None,
            velocity_sigma_rad: None,
            velocity_diagnostics: None,
            interferogram_pairs: Vec::new(),
            unwrap_connected_components: Array3::zeros((0, 4, 4)),
            production_covariance: None,
        };
        let target = BlockIndices {
            row_start: 1,
            row_stop: 4,
            col_start: 1,
            col_stop: 4,
        };
        products.trim(target, &days, &unweighted_cfg(0.5)).unwrap();

        let step = products
            .velocity_terms
            .step_magnitude_rad
            .first()
            .expect("step layer");
        assert_eq!(step.dim(), (3, 3), "terms are trimmed with the rest");
        // Re-referencing removes a common offset, so the recoverable quantity is
        // the row-to-row difference: one row of scale is exactly one step of 3.0.
        assert!(
            (step[(1, 0)] - step[(0, 0)] - 3.0).abs() < 1e-9,
            "step magnitude gradient {} -> {}",
            step[(0, 0)],
            step[(1, 0)]
        );
        let rate_gradient = products.vel_rad[(1, 0)] - products.vel_rad[(0, 0)];
        assert!(
            (rate_gradient - 0.01 * 365.25).abs() < 1e-9,
            "rate gradient {rate_gradient} — the step must not leak into it"
        );
    }
}

#[cfg(test)]
mod polarimetry_contract {
    use super::*;
    use dolphin_core::config::ShpMethod;

    fn polarimetric_cfg() -> DisplacementWorkflow {
        let mut cfg = DisplacementWorkflow::default();
        cfg.input_options.subdataset = Some("/science/LSAR/GSLC/grids/frequencyA/HH".into());
        cfg.phase_linking.shp_method = ShpMethod::Rect;
        cfg.polarimetry.channels = vec!["HV".into()];
        cfg
    }

    /// The configurations the polarimetric path cannot honour are refused up
    /// front, not silently run single-channel.
    #[test]
    fn unsupported_polarimetric_configurations_are_rejected() {
        assert!(validate_polarimetry(&polarimetric_cfg()).is_ok());
        let mut repeated = polarimetric_cfg();
        repeated.polarimetry.channels = vec!["HH".into()];
        assert!(validate_polarimetry(&repeated).is_err());
        let mut adaptive = polarimetric_cfg();
        adaptive.phase_linking.shp_method = ShpMethod::Glrt;
        assert!(validate_polarimetry(&adaptive).is_err());
        let mut operator = polarimetric_cfg();
        operator.phase_linking.write_covariance_operator = true;
        assert!(validate_polarimetry(&operator).is_err());
        let mut no_iterations = polarimetric_cfg();
        no_iterations.polarimetry.max_iterations = 0;
        assert!(validate_polarimetry(&no_iterations).is_err());
    }

    /// The channel dataset path swaps only the polarisation component.
    #[test]
    fn channel_subdataset_replaces_the_polarisation() {
        assert_eq!(
            channel_subdataset("/science/LSAR/GSLC/grids/frequencyA/HH", "HV").unwrap(),
            "/science/LSAR/GSLC/grids/frequencyA/HV"
        );
        assert_eq!(channel_subdataset("/data/VV", "VH").unwrap(), "/data/VH");
    }

    /// One channel through the polarimetric driver is the single-channel
    /// sequential estimator, ministack by ministack, so enabling the path
    /// changes nothing until a second channel is added.
    #[test]
    fn single_channel_polarimetric_run_matches_sequential() {
        let (nslc, rows, cols) = (8, 12, 12);
        let mut state = 7u64;
        let stack = Array3::from_shape_fn((nslc, rows, cols), |_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let a = (state >> 11) as f64 / (1u64 << 53) as f64;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = (state >> 11) as f64 / (1u64 << 53) as f64;
            Cf64::from_polar(1.0 + a, 6.0 * b)
        });
        let mut cfg = polarimetric_cfg();
        cfg.phase_linking.ministack_size = 4;
        cfg.phase_linking.half_window = dolphin_core::HalfWindow { y: 2, x: 2 };
        cfg.output_options.strides = dolphin_core::Strides { y: 1, x: 1 };
        let seq = sequential_config(&cfg);
        let engine = ComputeEngine::new(dolphin_core::config::ComputeBackend::Cpu);
        let single = crate::sequential::run_sequential(stack.view(), &seq, &engine).unwrap();
        let polar = run_sequential_polarimetric(
            &[stack.view()],
            None,
            &seq,
            polarimetric_params(&cfg),
            None,
        )
        .unwrap();
        let phase = (&single.cpx_phase - &polar.cpx_phase)
            .iter()
            .map(|z| z.norm())
            .fold(0.0, f64::max);
        assert!(phase < 1e-9, "phase diff {phase}");
        let coherence = (&single.temporal_coherence - &polar.temporal_coherence)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(coherence < 1e-9, "temporal coherence diff {coherence}");
    }
}

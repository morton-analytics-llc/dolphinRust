//! Sequential (Ansari et al. 2017) phase-linking loop — port of
//! `workflows/sequential.py`.
//!
//! [`MiniStackPlanner`] partitions the stack; each ministack is phase-linked
//! over `[carried compressed SLCs] ++ [real SLCs]`, then compressed to one SLC
//! carried into the next ministack. The per-real-date linked phases are
//! concatenated into the end-to-end phase history.
//!
//! ## NRT incremental updates
//! Because the loop is feed-forward — ministack `N` reads only the compressed
//! SLCs of ministacks `< N` and its own real SLCs, never future data — a
//! ministack that has filled to `ministack_size` ("sealed") never changes when
//! later acquisitions arrive. [`run_sequential_resumable`] returns a
//! [`SequentialState`] capturing the sealed ministacks' products plus the raw
//! SLCs of the still-open trailing ministack; [`update_sequential`] folds in new
//! acquisitions by re-phase-linking only the open ministack and any new ones,
//! producing a [`SequentialOutput`] **bit-identical** to a full rerun of the
//! extended stack (verified by `tests/nrt_incremental_contract.rs`). This is the
//! phase-linking-stage half of NRT; the non-causal downstream (ifg network →
//! unwrap → timeseries → velocity) recomputes from the updated phase history.

use std::collections::BTreeMap;

use dolphin_core::config::{CompressedSlcPlan, ShpMethod};
use dolphin_core::{Cf64, HalfWindow, StridedBlockManager, Strides};
use dolphin_io::covariance::{
    covariance_operator_block_sha256, CovarianceGenerationBlockIdentity,
    CovarianceGenerationIdentity, CovarianceGenerationRegistry,
    COVARIANCE_GENERATION_REGISTRY_SCHEMA_VERSION,
};
use dolphin_io::{
    CovarianceOperatorBlock, CovarianceOperatorBlockReader, CovarianceOperatorPlan,
    CovarianceOperatorWriter,
};
use dolphin_phaselink::polarimetric::{link_polarimetric, PolarimetricParams};
use dolphin_phaselink::{
    compress, compress_with_replay, AverageCoherenceAggregate, CompressionReplayGrid,
    ComputeEngine, FusedParams, PhaseReplayGrid, ResolvedBackend,
};
use dolphin_ps::{fill_ps_pixels, ps_fill_sources, AmplitudeStats, PsResult};
use dolphin_shp::{estimate_neighbors_glrt, estimate_neighbors_ks, refine_neighbors_shape};
use dolphin_stack::{MiniStack, MiniStackPlanner};
use ndarray::{concatenate, s, Array2, Array3, Array4, ArrayView2, ArrayView3, Axis};
use sha2::{Digest, Sha256};

pub use crate::sequential_covariance::SequentialCovarianceCaptureRequest;
use crate::sequential_covariance::{
    build_covariance_operator_block, sequential_replay_kernel_digest, ReplayBackend,
    ReplayExecutionScope, SequentialReplayError, SequentialReplayTopology,
};

/// Configuration for a sequential phase-linking run.
#[derive(Debug, Clone, Copy)]
pub struct SequentialConfig {
    /// Number of real SLCs per ministack.
    pub ministack_size: usize,
    /// Maximum compressed SLCs carried into a ministack.
    pub max_num_compressed: usize,
    /// Covariance estimation half-window (rows, cols).
    pub half_window: HalfWindow,
    /// Output downsampling strides (rows, cols).
    pub strides: Strides,
    /// Use eigenvalue decomposition (EVD) instead of EMI phase linking.
    pub use_evd: bool,
    /// Coherence-matrix regularization weight (EMI `beta`).
    pub beta: f64,
    /// Coherence values at or below this are treated as zero.
    pub zero_correlation_threshold: f64,
    /// Configured phase-linking output reference, an index into each combined
    /// (carried compressed, then real) ministack. `None` selects the plan's
    /// default: the newest carried compressed SLC under
    /// [`CompressedSlcPlan::AlwaysFirst`], index 0 under the other plans.
    /// `Some(0)` is index 0, the oldest carried compressed SLC, as dolphin
    /// v0.42.9 `MiniStackPlanner.plan` takes any value that is not `None`
    /// (`stack.py:580-591`).
    pub output_reference_idx: Option<usize>,
    /// Strategy for choosing each ministack's compressed-SLC reference.
    pub compressed_slc_plan: CompressedSlcPlan,
    /// Produce the per-date CRLB σ layer (dolphin `write_crlb`).
    pub compute_crlb: bool,
    /// Produce the per-triplet closure-phase layer (dolphin `write_closure_phase`).
    pub compute_closure_phase: bool,
    /// Produce the distinct phase-linking-coherence layer from dolphin's
    /// per-date average coherence magnitudes.
    pub compute_average_coherence: bool,
    /// Statistical test selecting the SHP neighbors covariance averages over.
    /// [`ShpMethod::Rect`] uses the full rectangular window.
    pub shp_method: ShpMethod,
    /// Significance level (false-alarm probability) for the SHP test.
    pub shp_alpha: f64,
}

impl SequentialConfig {
    /// This config for a stack placed in an image under `border`.
    pub fn placed(&self, border: NodataBorder) -> PlacedConfig<'_> {
        PlacedConfig {
            config: self,
            nodata_border: Some(border),
        }
    }
}

/// A [`SequentialConfig`] with where its stack sits in the image whose edge
/// carries dolphin's phase-linking nodata border. A bare `&SequentialConfig`
/// converts to one with no border, which fills every output cell.
#[derive(Debug, Clone, Copy)]
pub struct PlacedConfig<'a> {
    /// The estimator settings.
    pub config: &'a SequentialConfig,
    /// The stack's place under dolphin's nodata border; `None` for no border.
    pub nodata_border: Option<NodataBorder>,
}

impl<'a> From<&'a SequentialConfig> for PlacedConfig<'a> {
    fn from(config: &'a SequentialConfig) -> Self {
        Self {
            config,
            nodata_border: None,
        }
    }
}

impl<'a> From<&PlacedConfig<'a>> for PlacedConfig<'a> {
    fn from(placed: &PlacedConfig<'a>) -> Self {
        *placed
    }
}

impl std::ops::Deref for PlacedConfig<'_> {
    type Target = SequentialConfig;

    fn deref(&self) -> &SequentialConfig {
        self.config
    }
}

/// dolphin's phase-linking nodata border, placed on one stack's grid.
///
/// dolphin v0.42 `io/_blocks.py:StridedBlockManager` iterates output blocks
/// inside a margin of `round(half_window / strides)` output cells on every
/// image edge (`_get_out_nodata_size`, `get_trimming_block`), so
/// `workflows/single.py:run_wrapped_phase_single` never writes those cells, and
/// `phase_link/_compress.py:compress` runs only on the matching full-resolution
/// interior (`in_trim`), leaving the compressed SLC's edge at zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodataBorder {
    /// Image output cell of this stack's output cell `(0, 0)`.
    pub origin: (usize, usize),
    /// Output grid shape of the whole image.
    pub out_shape: (usize, usize),
}

/// A stack's cells and native pixels inside the [`NodataBorder`].
struct BorderInterior {
    out: Array2<bool>,
    native: Array2<bool>,
}

impl BorderInterior {
    /// The interior of a `native_shape` stack under `cfg`, or `None` without a
    /// border.
    fn of(cfg: &PlacedConfig<'_>, native_shape: (usize, usize)) -> Option<Self> {
        let border = cfg.nodata_border?;
        let (margin_y, margin_x) =
            StridedBlockManager::new(native_shape, native_shape, cfg.strides, cfg.half_window)
                .output_margin();
        let rows = margin_y..border.out_shape.0.saturating_sub(margin_y);
        let cols = margin_x..border.out_shape.1.saturating_sub(margin_x);
        let (sy, sx) = (cfg.strides.y, cfg.strides.x);
        Some(Self {
            out: Array2::from_shape_fn(cfg.strides.out_shape(native_shape), |(r, c)| {
                rows.contains(&(border.origin.0 + r)) && cols.contains(&(border.origin.1 + c))
            }),
            native: Array2::from_shape_fn(native_shape, |(r, c)| {
                rows.contains(&((border.origin.0 * sy + r) / sy))
                    && cols.contains(&((border.origin.1 * sx + c) / sx))
            }),
        })
    }

    /// Zero the border cells' linked phase before compression, so compression
    /// takes nothing from them (dolphin compresses only the interior).
    fn blank_phase(&self, cpx: &mut Array3<Cf64>) {
        for ((row, col), _) in self.out.indexed_iter().filter(|(_, inside)| !**inside) {
            cpx.slice_mut(s![.., row, col]).fill(Cf64::new(0.0, 0.0));
        }
    }

    /// After compression: border cells become nodata and the compressed SLC's
    /// native edge zero, as dolphin's unwritten raster blocks read back.
    fn blank_products(&self, result: &mut MinistackResult) {
        apply_output_validity(result, self.out.view());
        self.blank_compressed(&mut result.compressed);
    }

    fn blank_compressed(&self, compressed: &mut Array2<Cf64>) {
        ndarray::Zip::from(compressed)
            .and(&self.native)
            .for_each(|value, &inside| {
                if !inside {
                    *value = Cf64::new(0.0, 0.0);
                }
            });
    }
}

/// Output validity of a run: layover/shadow validity and the nodata border.
fn output_validity(
    valid_mask: Option<ArrayView2<bool>>,
    native_shape: (usize, usize),
    cfg: &PlacedConfig<'_>,
) -> Array2<bool> {
    let mut validity = looked_validity(valid_mask, native_shape, cfg.strides);
    if let Some(interior) = BorderInterior::of(cfg, native_shape) {
        validity.zip_mut_with(&interior.out, |valid, &inside| *valid &= inside);
    }
    validity
}

/// Persistent-scatterer options for [`run_sequential_resumable_with_ps`] and
/// [`update_sequential_with_ps`].
///
/// PS are selected once from the amplitude statistics of every real date of
/// the series and used in every ministack, as dolphin does. An NRT update stays
/// bit-identical to a full rerun: when the new dates leave the PS selection
/// unchanged the sealed ministacks are reused, and when they change it the
/// update reports [`SequentialUpdate::PsSetChanged`] so the caller reruns the
/// series. PS cells take the brightest PS's phase and temporal coherence 1, as
/// in dolphin's `fill_ps_pixels`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsSelection {
    /// Amplitude dispersion below which a pixel is PS.
    pub amp_dispersion_threshold: f64,
    /// Exclude PS pixels from covariance estimation (dolphin `mask_input_ps`).
    pub mask_input_ps: bool,
}

/// Output of a sequential run.
pub struct SequentialOutput {
    /// Per-date linked phase (unit magnitude), `(nslc, out_rows, out_cols)`.
    pub cpx_phase: Array3<Cf64>,
    /// Compressed SLC produced by each ministack, `(rows, cols)` each.
    pub compressed_slcs: Vec<Array2<Cf64>>,
    /// Temporal coherence stitched across ministacks by NaN-aware mean
    /// (dolphin's `temporal_coherence_average` = `numpy.nanmean`), `(out_rows,
    /// out_cols)`. 1.0 = perfect phase consistency.
    pub temporal_coherence: Array2<f64>,
    /// Real-acquisition count in each coherence ministack.
    pub ministack_lengths: Vec<usize>,
    /// Temporal coherence before the cross-ministack mean, on the output grid.
    pub ministack_temporal_coherence: Vec<Array2<f64>>,
    /// Mean coherence-matrix magnitude across real acquisition dates,
    /// `(out_rows, out_cols)`. `None` unless requested.
    pub phase_linking_coherence: Option<Array2<f64>>,
    /// Per-date CRLB σ (radians), `(nslc, out_rows, out_cols)` — real dates only,
    /// concatenated across ministacks. `None` when `compute_crlb` is off.
    pub crlb_sigma: Option<Array3<f64>>,
    /// Per-ministack nearest-neighbour closure phase (radians), band-major,
    /// concatenated across ministacks. `None` when `compute_closure_phase` is off.
    pub closure_phase: Option<Array3<f64>>,
    /// Output-grid validity after reducing an optional native layover/shadow
    /// mask. A stride cell is valid when any native pixel in it is valid.
    pub validity_mask: Array2<bool>,
    /// Native-grid PS mask, amplitude dispersion and mean over every date;
    /// `None` unless the run selected PS.
    pub ps: Option<PsResult>,
}

/// Persisted state for an NRT incremental update: the outputs of the **sealed**
/// (full) ministacks of a prior run, plus the raw real SLCs of the still-open
/// trailing ministack. Sequential phase-linking is feed-forward — a sealed
/// ministack never changes when later acquisitions arrive — so carrying this
/// state lets [`update_sequential`] fold in new SLCs without re-phase-linking the
/// sealed history, yielding a result **bit-identical** to a full rerun.
///
/// Opaque by design; obtain it from [`run_sequential_resumable`] and thread it
/// through [`update_sequential`]. The same [`SequentialConfig`] must be used
/// across the resumed sequence.
#[derive(Clone)]
pub struct SequentialState {
    /// Native semantic validity used by the state-producing run. `None` means
    /// the unmasked API; `Some` retains even an all-valid configured mask so an
    /// update cannot mix masked and unmasked state.
    native_validity: Option<Array2<bool>>,
    /// Compressed SLC of each sealed ministack, in order (the carry-forward).
    sealed_compressed: Vec<Array2<Cf64>>,
    /// Per-real-date linked phase of each sealed ministack.
    sealed_phases: Vec<Array3<Cf64>>,
    /// Temporal coherence of each sealed ministack (kept per-ministack so the
    /// cross-ministack `nanmean` stitch stays exact under incremental updates).
    sealed_temp_coh: Vec<Array2<f64>>,
    /// Finite sum/count aggregates for sealed ministacks' real-date coherence.
    sealed_average_coherence: Vec<AverageCoherenceAggregate>,
    /// Per-sealed-ministack CRLB σ layers (empty when CRLB is off).
    sealed_crlb: Vec<Array3<f64>>,
    /// Per-sealed-ministack closure-phase layers (empty when closure is off).
    sealed_closure: Vec<Array3<f64>>,
    /// Raw real SLCs of the open trailing ministack, `(n_open, rows, cols)`;
    /// `n_open = 0` when the prior run ended exactly on a ministack boundary.
    open_real_slcs: Array3<Cf64>,
    /// Amplitude sums over every real date of the series so far, sealed and
    /// open; `Some` only for [`ShpMethod::Glrt`], which tests whole-stack
    /// statistics.
    amplitude_sums: Option<AmplitudeSums>,
    /// PS options of the state-producing run, so an update cannot change them.
    ps_selection: Option<PsSelection>,
    /// PS amplitude statistics over the sealed ministacks' real dates; the open
    /// ministack's dates are folded in again by the update that reruns it.
    ps_stats: Option<AmplitudeStats>,
    /// The PS selection every sealed ministack was linked with.
    ps_choice: Option<PsChoice>,
}

/// What a PS selection changes in phase linking: the mask (input masking) and
/// the PS each output cell is filled from.
#[derive(Clone, PartialEq)]
struct PsChoice {
    mask: Array2<bool>,
    sources: Array2<Option<(usize, usize)>>,
}

/// Result of an NRT update with PS.
pub enum SequentialUpdate {
    /// The series products and the state to continue from.
    Updated(Box<(SequentialOutput, SequentialState)>),
    /// The new dates changed the whole-series PS selection, which every sealed
    /// ministack was linked with, so those ministacks must be recomputed: rerun
    /// the series from its raw acquisitions.
    PsSetChanged,
}

/// Running per-pixel amplitude sums over the real acquisitions of a series.
/// Dates are added one at a time in acquisition order, so a full run and an
/// incremental update that have seen the same dates hold identical sums.
#[derive(Clone)]
struct AmplitudeSums {
    count: usize,
    sum: Array2<f64>,
    sum_of_squares: Array2<f64>,
}

impl AmplitudeSums {
    /// `prior` (or nothing) with every date of `slcs` added.
    fn extended(prior: Option<&Self>, slcs: ArrayView3<Cf64>) -> Self {
        let (_, rows, cols) = slcs.dim();
        let mut sums = prior.cloned().unwrap_or_else(|| Self {
            count: 0,
            sum: Array2::zeros((rows, cols)),
            sum_of_squares: Array2::zeros((rows, cols)),
        });
        for date in slcs.outer_iter() {
            ndarray::Zip::from(&mut sums.sum)
                .and(&mut sums.sum_of_squares)
                .and(&date)
                .for_each(|sum, squares, value| {
                    *sum += value.norm();
                    *squares += value.norm_sqr();
                });
        }
        sums.count += slcs.dim().0;
        sums
    }

    /// The GLRT's inputs: amplitude mean, population variance and date count.
    fn statistics(&self) -> ShpStatistics {
        let count = self.count as f64;
        let mean = &self.sum / count;
        let variance = ndarray::Zip::from(&self.sum_of_squares)
            .and(&mean)
            .map_collect(|&squares, &mean| (squares / count - mean * mean).max(0.0));
        ShpStatistics {
            mean,
            variance,
            nslc: self.count,
        }
    }
}

/// Amplitude mean, variance and sample count for the GLRT SHP test.
struct ShpStatistics {
    mean: Array2<f64>,
    variance: Array2<f64>,
    nslc: usize,
}

/// Amplitude sums over `prior`'s dates plus `slcs`, when the configured SHP
/// test takes its statistics from the whole stack ([`ShpMethod::Glrt`] and
/// [`ShpMethod::GlrtShape`]); `None` for every other method, which reads the
/// ministack alone.
fn full_stack_amplitude_sums(
    cfg: &SequentialConfig,
    prior: Option<&AmplitudeSums>,
    slcs: ArrayView3<Cf64>,
) -> Option<AmplitudeSums> {
    uses_full_stack_statistics(cfg).then(|| AmplitudeSums::extended(prior, slcs))
}

/// Whether the GLRT compares whole-stack amplitude statistics.
fn uses_full_stack_statistics(cfg: &SequentialConfig) -> bool {
    matches!(cfg.shp_method, ShpMethod::Glrt | ShpMethod::GlrtShape)
}

/// An update needs the prior dates' amplitude sums whenever the SHP test uses
/// whole-stack statistics and the series already holds dates.
fn prior_amplitude_sums_are_missing(state: &SequentialState, cfg: &SequentialConfig) -> bool {
    uses_full_stack_statistics(cfg)
        && state.amplitude_sums.is_none()
        && (!state.sealed_compressed.is_empty() || state.open_real_slcs.dim().0 > 0)
}

/// Immutable source revision supplied to one resumable covariance capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequentialCovarianceRevision {
    /// Complete ordered source-manifest digest for the artifact revision.
    pub full_source_manifest_digest: [u8; 32],
    /// Prior complete revision digest; absent only for initial capture.
    pub prior_full_source_manifest_digest: Option<[u8; 32]>,
    /// Exact ordered member digest for each generation in the complete plan.
    pub generation_source_manifest_digests: Vec<[u8; 32]>,
    /// Exact numeric source-model/configuration receipt.
    pub source_model_receipt_digest: [u8; 32],
}

/// Header-only NRT operator plan used to create a streaming writer before capture.
#[derive(Debug, Clone)]
pub struct SequentialCovarianceCapturePlan {
    operator_plan: CovarianceOperatorPlan,
    generation_registry: CovarianceGenerationRegistry,
}

impl SequentialCovarianceCapturePlan {
    /// Complete operator plan for writer creation.
    #[must_use]
    pub const fn operator_plan(&self) -> &CovarianceOperatorPlan {
        &self.operator_plan
    }

    /// Provisional all-open registry; the writer records block hashes during capture.
    #[must_use]
    pub const fn generation_registry(&self) -> &CovarianceGenerationRegistry {
        &self.generation_registry
    }
}

/// Resumable sequential output plus exact covariance-generation continuity.
#[derive(Clone)]
pub struct SequentialCovarianceState {
    sequential: SequentialState,
    normalized_config_digest: [u8; 32],
    kernel_digest: [u8; 32],
    source_model_version_digest: [u8; 32],
    source_model_receipt_digest: [u8; 32],
    mask_digest: [u8; 32],
    full_source_manifest_digest: [u8; 32],
    operator_plan: CovarianceOperatorPlan,
    generation_registry: CovarianceGenerationRegistry,
}

impl SequentialCovarianceState {
    /// Complete writer plan for this artifact revision.
    #[must_use]
    pub const fn operator_plan(&self) -> &CovarianceOperatorPlan {
        &self.operator_plan
    }

    /// Sealed-prefix/open-tail generation identities for this revision.
    #[must_use]
    pub const fn generation_registry(&self) -> &CovarianceGenerationRegistry {
        &self.generation_registry
    }

    /// Complete immutable source revision digest.
    #[must_use]
    pub const fn full_source_manifest_digest(&self) -> [u8; 32] {
        self.full_source_manifest_digest
    }

    /// Raw real acquisitions retained for recapturing the open tail.
    #[must_use]
    pub fn open_real_slcs(&self) -> ArrayView3<'_, Cf64> {
        self.sequential.open_real_slcs.view()
    }

    /// Seal complete generations in a writer after every planned block was streamed.
    ///
    /// # Errors
    /// Returns when a planned generation is missing/incomplete or the writer's
    /// recorded registry differs from this completed state.
    pub fn seal_writer_generations(
        &self,
        writer: &mut CovarianceOperatorWriter,
    ) -> Result<(), SequentialReplayError> {
        for identity in self
            .generation_registry
            .generations
            .iter()
            .filter(|identity| identity.sealed)
        {
            writer.seal_generation(&identity.burst_id, identity.generation)?;
        }
        if writer.generation_registry() != Some(&self.generation_registry) {
            return Err(SequentialReplayError::Invalid(
                "completed covariance state differs from the streaming writer",
            ));
        }
        Ok(())
    }
}

/// Per-ministack products accumulated by [`drive`] over a (sub)sequence.
struct Drive {
    compressed: Vec<Array2<Cf64>>,
    phases: Vec<Array3<Cf64>>,
    temp_coh: Vec<Array2<f64>>,
    average_coherence: Vec<AverageCoherenceAggregate>,
    crlb: Vec<Array3<f64>>,
    closure: Vec<Array3<f64>>,
    /// PS statistics through the last sealed ministack processed (or the seed).
    ps_sealed: Option<AmplitudeStats>,
    /// PS statistics through the last ministack processed (or the seed).
    ps_final: Option<AmplitudeStats>,
    /// The PS selection the processed ministacks were linked with.
    ps_choice: Option<PsChoice>,
}

/// The run's PS inputs: the mask (`true` = PS, native grid) and mean amplitude
/// used to pick the brightest PS in each output cell.
struct MinistackPs {
    mask: Array2<bool>,
    mean: Array2<f64>,
    mask_input: bool,
}

/// PS selected once for a run, with the running statistics it came from.
struct RunPs {
    selected: MinistackPs,
    choice: PsChoice,
    /// Statistics through the last sealed ministack (or the seed).
    sealed: Option<AmplitudeStats>,
    /// Statistics over every date: the seed plus every planned ministack.
    total: AmplitudeStats,
}

/// `prior` with `real`'s amplitudes folded in (`real` alone without a prior).
fn merge_ps_stats(
    prior: Option<&AmplitudeStats>,
    real: ArrayView3<Cf64>,
) -> Result<AmplitudeStats, &'static str> {
    let batch = AmplitudeStats::from_stack(real).map_err(|_| "PS amplitude count overflows")?;
    match prior {
        Some(prior) => prior
            .merge(&batch)
            .map_err(|_| "PS amplitude statistics differ from the stack grid"),
        None => Ok(batch),
    }
}

/// Select PS once from every real date of the run, merged with the statistics
/// seeded from earlier runs, for use in every ministack. dolphin v0.42
/// `workflows/wrapped_phase.py:run` builds its PS file with `ps.create_ps` over
/// the whole run's stack (merged with existing amplitude files) before
/// sequential phase linking; selecting per ministack from only the dates seen so
/// far marks noisy short-baseline "PS" and swaps their linked phase for raw
/// phase. Statistics fold ministack by ministack, so a full run and an update
/// over the same dates hold identical sums.
fn run_ps(
    seed: Option<&AmplitudeStats>,
    plans: &[MiniStack],
    real_stack: ArrayView3<Cf64>,
    cfg: &SequentialConfig,
    valid_mask: Option<ArrayView2<bool>>,
    selection: PsSelection,
) -> Result<RunPs, &'static str> {
    let mut total = seed.cloned();
    let mut sealed = seed.cloned();
    for &ms in plans {
        let real = real_stack.slice(s![ms.real_start..ms.real_start + ms.num_real, .., ..]);
        total = Some(merge_ps_stats(total.as_ref(), real)?);
        if ms.num_real >= cfg.ministack_size {
            sealed.clone_from(&total);
        }
    }
    let total = total.ok_or("PS selection needs at least one acquisition")?;
    let mask = native_ps(&total, selection.amp_dispersion_threshold, valid_mask)
        .ps
        .mapv(|flag| flag == 1);
    let (_, rows, cols) = real_stack.dim();
    let sources = ps_fill_sources(
        mask.view(),
        total.mean.view(),
        cfg.strides.out_shape((rows, cols)),
        cfg.strides,
    );
    Ok(RunPs {
        selected: MinistackPs {
            mask: mask.clone(),
            mean: total.mean.clone(),
            mask_input: selection.mask_input_ps,
        },
        choice: PsChoice { mask, sources },
        sealed,
        total,
    })
}

/// PS products from `stats`, with layover/shadow-invalid pixels as nodata.
fn native_ps(
    stats: &AmplitudeStats,
    threshold: f64,
    valid_mask: Option<ArrayView2<bool>>,
) -> PsResult {
    let mut ps = stats.to_ps(threshold);
    let Some(valid) = valid_mask else {
        return ps;
    };
    ndarray::Zip::from(&mut ps.ps)
        .and(&mut ps.amp_mean)
        .and(&mut ps.amp_dispersion)
        .and(valid)
        .for_each(|flag, mean, dispersion, &valid| {
            if !valid {
                (*flag, *mean, *dispersion) = (255, 0.0, 0.0);
            }
        });
    ps
}

/// Phase-link + compress each planned ministack of `real_stack`, carrying the
/// compressed SLCs forward (seeded with `seed_compressed` from already-sealed
/// ministacks). Returns only the products of the ministacks it processed.
#[allow(clippy::too_many_arguments)]
fn drive(
    plans: &[MiniStack],
    real_stack: ArrayView3<Cf64>,
    seed_compressed: &[Array2<Cf64>],
    valid_mask: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    engine: &ComputeEngine,
    shp_statistics: Option<&ShpStatistics>,
    ps: Option<&RunPs>,
) -> Result<Drive, &'static str> {
    let mut carry: Vec<Array2<Cf64>> = seed_compressed.to_vec();
    let mut out = Drive {
        compressed: Vec::new(),
        phases: Vec::new(),
        temp_coh: Vec::new(),
        average_coherence: Vec::new(),
        crlb: Vec::new(),
        closure: Vec::new(),
        ps_sealed: ps.and_then(|ps| ps.sealed.clone()),
        ps_final: ps.map(|ps| ps.total.clone()),
        ps_choice: ps.map(|ps| ps.choice.clone()),
    };
    for &ms in plans {
        let combined = assemble(&carry, real_stack, ms);
        let r = link_and_compress(
            combined.view(),
            ms,
            valid_mask,
            cfg,
            engine,
            shp_statistics,
            ps.map(|ps| &ps.selected),
        )?;
        out.phases
            .push(r.cpx.slice(s![ms.num_compressed.., .., ..]).to_owned());
        carry.push(r.compressed.clone());
        out.compressed.push(r.compressed);
        out.temp_coh.push(r.temp_coh);
        if let Some(average) = r.average_coherence {
            out.average_coherence.push(average);
        }
        if let Some(s) = r.crlb_sigma {
            out.crlb.push(s);
        }
        if let Some(s) = r.closure_phase {
            out.closure.push(s);
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn drive_with_covariance_capture<F>(
    plans: &[MiniStack],
    real_stack: ArrayView3<Cf64>,
    seed_compressed: &[Array2<Cf64>],
    valid_mask: Option<ArrayView2<bool>>,
    fixed_validity: ArrayView2<bool>,
    cfg: &PlacedConfig<'_>,
    engine: &ComputeEngine,
    topology: &SequentialReplayTopology,
    request: &SequentialCovarianceCaptureRequest,
    source_resolver: Option<
        &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    >,
    shp_statistics: Option<&ShpStatistics>,
    emit: &mut F,
) -> Result<Drive, SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), SequentialReplayError>,
{
    let mut carry: Vec<Array2<Cf64>> = seed_compressed.to_vec();
    let mut out = Drive {
        compressed: Vec::new(),
        phases: Vec::new(),
        temp_coh: Vec::new(),
        average_coherence: Vec::new(),
        crlb: Vec::new(),
        closure: Vec::new(),
        ps_sealed: None,
        ps_final: None,
        ps_choice: None,
    };
    let mut source_resolver = source_resolver;
    for &ministack in plans {
        let combined = assemble(&carry, real_stack, ministack);
        let captured = link_and_compress_with_covariance_capture(
            combined.view(),
            ministack,
            valid_mask,
            fixed_validity,
            cfg,
            engine,
            request.branch_tolerance,
            shp_statistics,
        )?;
        let block = match source_resolver.as_mut() {
            Some(resolver) => build_covariance_operator_block(
                topology,
                request,
                ministack,
                combined.view(),
                captured.result.cpx.view(),
                &captured.phase,
                &captured.compression,
                cfg.use_evd,
                Some(&mut **resolver),
            ),
            None => build_covariance_operator_block(
                topology,
                request,
                ministack,
                combined.view(),
                captured.result.cpx.view(),
                &captured.phase,
                &captured.compression,
                cfg.use_evd,
                None,
            ),
        }?;
        emit(block)?;

        let result = captured.result;
        out.phases.push(
            result
                .cpx
                .slice(s![ministack.num_compressed.., .., ..])
                .to_owned(),
        );
        carry.push(result.compressed.clone());
        out.compressed.push(result.compressed);
        out.temp_coh.push(result.temp_coh);
        if let Some(average) = result.average_coherence {
            out.average_coherence.push(average);
        }
        if let Some(sigma) = result.crlb_sigma {
            out.crlb.push(sigma);
        }
        if let Some(closure) = result.closure_phase {
            out.closure.push(closure);
        }
    }
    Ok(out)
}

/// Assemble a [`SequentialOutput`] from the full per-ministack product lists
/// (sealed prefix already chained in by the caller).
#[allow(clippy::too_many_arguments)]
fn build_output(
    phases: &[Array3<Cf64>],
    compressed: Vec<Array2<Cf64>>,
    temp_coh: &[Array2<f64>],
    average_coherence: &[AverageCoherenceAggregate],
    crlb: Vec<Array3<f64>>,
    closure: Vec<Array3<f64>>,
    validity_mask: Array2<bool>,
    ps: Option<PsResult>,
) -> Result<SequentialOutput, &'static str> {
    let views: Vec<ArrayView3<Cf64>> = phases.iter().map(Array3::view).collect();
    let cpx_phase = concatenate(Axis(0), &views).map_err(|_| "phase-history concat failed")?;
    Ok(SequentialOutput {
        cpx_phase,
        compressed_slcs: compressed,
        temporal_coherence: stitch_temp_coh(temp_coh),
        ministack_lengths: phases.iter().map(|phase| phase.dim().0).collect(),
        ministack_temporal_coherence: temp_coh.to_vec(),
        phase_linking_coherence: finish_average_coherence(average_coherence),
        crlb_sigma: concat_bands(crlb)?,
        closure_phase: concat_bands(closure)?,
        validity_mask,
        ps,
    })
}

/// Run the sequential estimator over `slc_stack` `(nslc, rows, cols)`.
///
/// # Errors
/// Returns `Err` if planning fails or a covariance window exceeds the stack.
pub fn run_sequential<'c>(
    slc_stack: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
) -> Result<SequentialOutput, &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    Ok(run_sequential_resumable(slc_stack, cfg, engine)?.0)
}

/// Run the sequential estimator with a native-grid layover/shadow validity
/// mask (`true` = valid). Invalid samples are excluded before covariance; an
/// output stride cell is invalid only when all native pixels in it are invalid.
///
/// # Errors
/// Returns `Err` if the mask grid differs from `slc_stack`, planning fails, or
/// a covariance window exceeds the stack.
pub fn run_sequential_masked<'c>(
    slc_stack: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
) -> Result<SequentialOutput, &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    Ok(run_sequential_resumable_masked(slc_stack, valid_mask, cfg, engine)?.0)
}

/// Run the fixed CPU/f64 Rect path and stream one replay operator block as
/// each ministack completes.
///
/// Legacy sequential entry points do not invoke this path. The callback sees
/// full local replay grids (including tile halo) with a distinct owned output
/// rectangle in each block.
///
/// # Errors
/// Returns a checked scope/identity/topology error, a production replay-capture
/// failure, or a streaming sink failure.
pub fn run_sequential_with_covariance_capture<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    emit: F,
) -> Result<SequentialOutput, SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), &'static str>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_with_covariance_capture_impl(slc_stack, None, cfg, engine, request, None, emit)
}

/// Run unmasked sequential capture with an immutable raw-source factor resolver.
pub fn run_sequential_with_covariance_capture_and_source_factors<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    source_resolver: &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    emit: F,
) -> Result<SequentialOutput, SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), &'static str>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_with_covariance_capture_impl(
        slc_stack,
        None,
        cfg,
        engine,
        request,
        Some(source_resolver),
        emit,
    )
}

/// Run masked sequential phase linking with the same immutable validity mask
/// captured by the replay operator.
///
/// # Errors
/// Returns a checked scope/identity/topology error, a production replay-capture
/// failure, or a streaming sink failure.
pub fn run_sequential_masked_with_covariance_capture<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    emit: F,
) -> Result<SequentialOutput, SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), &'static str>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_with_covariance_capture_impl(
        slc_stack,
        Some(valid_mask),
        cfg,
        engine,
        request,
        None,
        emit,
    )
}

/// Run masked sequential capture with an immutable raw-source factor resolver.
pub fn run_sequential_masked_with_covariance_capture_and_source_factors<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    source_resolver: &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    emit: F,
) -> Result<SequentialOutput, SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), &'static str>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_with_covariance_capture_impl(
        slc_stack,
        Some(valid_mask),
        cfg,
        engine,
        request,
        Some(source_resolver),
        emit,
    )
}

#[allow(clippy::too_many_lines)]
fn run_sequential_with_covariance_capture_impl<F>(
    slc_stack: ArrayView3<Cf64>,
    native_validity: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    source_resolver: Option<
        &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    >,
    mut emit: F,
) -> Result<SequentialOutput, SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), &'static str>,
{
    let (_, rows, cols) = slc_stack.dim();
    let fixed_validity = match native_validity {
        Some(mask) if mask.dim() == (rows, cols) => mask.to_owned(),
        Some(_) => {
            return Err(SequentialReplayError::Invalid(
                "layover/shadow mask grid differs from the SLC stack",
            ))
        }
        None => Array2::from_elem((rows, cols), true),
    };
    let planner = planner_for(slc_stack.dim().0, cfg).map_err(SequentialReplayError::Execution)?;
    let plans = planner
        .plan(cfg.ministack_size)
        .map_err(SequentialReplayError::Execution)?;
    let output_shape = cfg.strides.out_shape((rows, cols));
    let output_area =
        output_shape
            .0
            .checked_mul(output_shape.1)
            .ok_or(SequentialReplayError::Invalid(
                "covariance capture output area overflows usize",
            ))?;
    let backend = match plans
        .iter()
        .any(|plan| engine.resolved(output_area, plan.size()) == ResolvedBackend::Gpu)
    {
        true => ReplayBackend::Gpu,
        false => ReplayBackend::CpuF64,
    };
    let scope = ReplayExecutionScope {
        enabled: true,
        backend,
        estimator_fallback: false,
        phase_bias_correction: false,
        strong_source_identity: true,
        stitched_burst_count: 1,
    };
    let namespace = request.namespace_for((rows, cols), output_shape, cfg.strides)?;
    let support_rows = cfg
        .half_window
        .y
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(SequentialReplayError::Invalid(
            "covariance capture support rows overflow usize",
        ))?;
    let support_cols = cfg
        .half_window
        .x
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(SequentialReplayError::Invalid(
            "covariance capture support columns overflow usize",
        ))?;
    let support_slots =
        support_rows
            .checked_mul(support_cols)
            .ok_or(SequentialReplayError::Invalid(
                "covariance capture support area overflows usize",
            ))?;
    let topology = SequentialReplayTopology::plan_identified(
        slc_stack.dim().0,
        (rows, cols),
        output_shape,
        support_slots,
        fixed_validity.view(),
        cfg,
        scope,
        namespace,
    )?;
    let valid_mask = native_validity
        .map(|mask| nontrivial_mask(mask, (rows, cols)))
        .transpose()
        .map_err(SequentialReplayError::Execution)?
        .flatten();
    let mut adapted_emit = |block| emit(block).map_err(SequentialReplayError::Execution);
    let shp_statistics =
        full_stack_amplitude_sums(cfg, None, slc_stack).map(|sums| sums.statistics());
    let d = drive_with_covariance_capture(
        &plans,
        slc_stack,
        &[],
        valid_mask,
        fixed_validity.view(),
        cfg,
        engine,
        &topology,
        request,
        source_resolver,
        shp_statistics.as_ref(),
        &mut adapted_emit,
    )?;
    build_output(
        &d.phases,
        d.compressed,
        &d.temp_coh,
        &d.average_coherence,
        d.crlb,
        d.closure,
        output_validity(valid_mask, (rows, cols), cfg),
        None,
    )
    .map_err(SequentialReplayError::Execution)
}

/// Plan an unmasked generation-namespaced writer before numeric capture.
///
/// # Errors
/// Returns for invalid scope, revision identity, grids, or generation receipts.
pub fn plan_sequential_covariance_capture<'c>(
    num_real_dates: usize,
    native_shape: (usize, usize),
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
) -> Result<SequentialCovarianceCapturePlan, SequentialReplayError> {
    let cfg: &PlacedConfig = &cfg.into();
    let validity = Array2::from_elem(native_shape, true);
    plan_sequential_covariance_capture_impl(
        num_real_dates,
        validity.view(),
        cfg,
        engine,
        request,
        revision,
        false,
    )
}

/// Plan a masked generation-namespaced writer before numeric capture.
///
/// # Errors
/// Returns for invalid scope, revision identity, grids, mask, or generation receipts.
pub fn plan_sequential_masked_covariance_capture<'c>(
    num_real_dates: usize,
    native_validity: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
) -> Result<SequentialCovarianceCapturePlan, SequentialReplayError> {
    let cfg: &PlacedConfig = &cfg.into();
    plan_sequential_covariance_capture_impl(
        num_real_dates,
        native_validity,
        cfg,
        engine,
        request,
        revision,
        true,
    )
}

/// Plan the identity-checked destination writer for one NRT covariance update.
///
/// Sealed parent generations retain their exact block digests. The prior open
/// tail and new acquisitions remain provisional until the update writes them.
///
/// # Errors
/// Returns before writer creation for identity drift, an empty extension, or
/// invalid complete-plan generation receipts.
pub fn plan_sequential_covariance_update<'c>(
    state: &SequentialCovarianceState,
    new_real_dates: usize,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
) -> Result<SequentialCovarianceCapturePlan, SequentialReplayError> {
    let cfg: &PlacedConfig = &cfg.into();
    if new_real_dates == 0
        || revision.prior_full_source_manifest_digest != Some(state.full_source_manifest_digest)
        || state.normalized_config_digest
            != crate::sequential_covariance::sequential_replay_config_digest(cfg)
        || state.kernel_digest != sequential_replay_kernel_digest()
        || state.source_model_version_digest != request.source_model_version_digest
        || state.source_model_receipt_digest != revision.source_model_receipt_digest
    {
        return Err(SequentialReplayError::Invalid(
            "covariance update plan differs from the prior state",
        ));
    }
    let (_, rows, cols) = state.sequential.open_real_slcs.dim();
    let validity = state
        .sequential
        .native_validity
        .clone()
        .unwrap_or_else(|| Array2::from_elem((rows, cols), true));
    if state.mask_digest
        != sequential_covariance_mask_digest(
            state
                .sequential
                .native_validity
                .as_ref()
                .map(|mask| mask.view()),
            validity.view(),
        )
    {
        return Err(SequentialReplayError::Invalid(
            "covariance update plan mask differs from the prior state",
        ));
    }
    let total_dates = state
        .generation_registry
        .generations
        .iter()
        .filter(|identity| identity.sealed)
        .map(|identity| identity.source_date_indices.len())
        .sum::<usize>()
        .checked_add(state.sequential.open_real_slcs.dim().0)
        .and_then(|count| count.checked_add(new_real_dates))
        .ok_or(SequentialReplayError::Invalid(
            "covariance update date count overflows usize",
        ))?;
    let mut plan = plan_sequential_covariance_capture_impl(
        total_dates,
        validity.view(),
        cfg,
        engine,
        request,
        revision,
        state.sequential.native_validity.is_some(),
    )?;
    for sealed in state
        .generation_registry
        .generations
        .iter()
        .filter(|identity| identity.sealed)
    {
        let planned = plan
            .generation_registry
            .generations
            .get_mut(sealed.generation as usize)
            .ok_or(SequentialReplayError::Invalid(
                "covariance update plan omits a sealed generation",
            ))?;
        let mut expected = planned.clone();
        expected.blocks = sealed.blocks.clone();
        expected.sealed = true;
        if expected != *sealed {
            return Err(SequentialReplayError::Invalid(
                "covariance update plan changes a sealed generation",
            ));
        }
        *planned = sealed.clone();
    }
    Ok(plan)
}

fn plan_sequential_covariance_capture_impl(
    num_real_dates: usize,
    native_validity: ArrayView2<bool>,
    cfg: &SequentialConfig,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    configured_mask: bool,
) -> Result<SequentialCovarianceCapturePlan, SequentialReplayError> {
    if revision.full_source_manifest_digest != request.source_manifest_digest
        || revision
            .source_model_receipt_digest
            .iter()
            .all(|byte| *byte == 0)
    {
        return Err(SequentialReplayError::Invalid(
            "covariance revision identity is invalid",
        ));
    }
    let native_shape = native_validity.dim();
    let plans = planner_for(num_real_dates, cfg)
        .and_then(|planner| planner.plan(cfg.ministack_size))
        .map_err(SequentialReplayError::Execution)?;
    if plans.len() != revision.generation_source_manifest_digests.len() {
        return Err(SequentialReplayError::Invalid(
            "covariance generation receipts differ from the complete plan",
        ));
    }
    let output_shape = cfg.strides.out_shape(native_shape);
    let output_area = checked_output_area(output_shape)?;
    let backend = match plans
        .iter()
        .any(|plan| engine.resolved(output_area, plan.size()) == ResolvedBackend::Gpu)
    {
        true => ReplayBackend::Gpu,
        false => ReplayBackend::CpuF64,
    };
    let topology = SequentialReplayTopology::plan_identified_generations(
        num_real_dates,
        native_shape,
        output_shape,
        support_slot_count(cfg)?,
        native_validity,
        cfg,
        ReplayExecutionScope {
            enabled: true,
            backend,
            estimator_fallback: false,
            phase_bias_correction: false,
            strong_source_identity: true,
            stitched_burst_count: 1,
        },
        request.namespace_for(native_shape, output_shape, cfg.strides)?,
        revision.generation_source_manifest_digests.clone(),
    )?;
    Ok(SequentialCovarianceCapturePlan {
        operator_plan: topology.covariance_operator_plan(&request.burst_id)?,
        generation_registry: provisional_covariance_generation_registry(
            &topology,
            request,
            revision,
            sequential_covariance_mask_digest(
                configured_mask.then_some(native_validity),
                native_validity,
            ),
        )?,
    })
}

/// Run an initial unmasked sequential capture and retain exact NRT covariance state.
///
/// # Errors
/// Returns before emission when the revision, generation receipts, or replay
/// identity do not match the complete ministack plan.
pub fn run_sequential_resumable_with_covariance_capture<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    emit: F,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), SequentialReplayError>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_resumable_with_covariance_capture_impl(
        slc_stack, None, cfg, engine, request, revision, None, emit,
    )
}

/// Run an initial unmasked resumable capture with exact primitive source factors.
#[allow(clippy::too_many_arguments)]
pub fn run_sequential_resumable_with_covariance_capture_and_source_factors<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    source_resolver: &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    emit: F,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), SequentialReplayError>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_resumable_with_covariance_capture_impl(
        slc_stack,
        None,
        cfg,
        engine,
        request,
        revision,
        Some(source_resolver),
        emit,
    )
}

/// Run an initial masked sequential capture and retain exact NRT covariance state.
///
/// # Errors
/// Returns before emission when the mask, revision, generation receipts, or
/// replay identity do not match the complete ministack plan.
pub fn run_sequential_resumable_masked_with_covariance_capture<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    emit: F,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), SequentialReplayError>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_resumable_with_covariance_capture_impl(
        slc_stack,
        Some(valid_mask),
        cfg,
        engine,
        request,
        revision,
        None,
        emit,
    )
}

/// Run an initial masked resumable capture with exact primitive source factors.
#[allow(clippy::too_many_arguments)]
pub fn run_sequential_resumable_masked_with_covariance_capture_and_source_factors<'c, F>(
    slc_stack: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    source_resolver: &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    emit: F,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), SequentialReplayError>,
{
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_resumable_with_covariance_capture_impl(
        slc_stack,
        Some(valid_mask),
        cfg,
        engine,
        request,
        revision,
        Some(source_resolver),
        emit,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_sequential_resumable_with_covariance_capture_impl<F>(
    slc_stack: ArrayView3<Cf64>,
    native_validity: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    source_resolver: Option<
        &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    >,
    mut emit: F,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError>
where
    F: FnMut(CovarianceOperatorBlock) -> Result<(), SequentialReplayError>,
{
    if revision.prior_full_source_manifest_digest.is_some()
        || revision.full_source_manifest_digest != request.source_manifest_digest
        || revision
            .source_model_receipt_digest
            .iter()
            .all(|byte| *byte == 0)
    {
        return Err(SequentialReplayError::Invalid(
            "initial covariance revision identity is invalid",
        ));
    }
    let (_, rows, cols) = slc_stack.dim();
    let fixed_validity = match native_validity {
        Some(mask) if mask.dim() == (rows, cols) => mask.to_owned(),
        Some(_) => {
            return Err(SequentialReplayError::Invalid(
                "layover/shadow mask grid differs from the SLC stack",
            ))
        }
        None => Array2::from_elem((rows, cols), true),
    };
    let planner = planner_for(slc_stack.dim().0, cfg).map_err(SequentialReplayError::Execution)?;
    let plans = planner
        .plan(cfg.ministack_size)
        .map_err(SequentialReplayError::Execution)?;
    if revision.generation_source_manifest_digests.len() != plans.len() {
        return Err(SequentialReplayError::Invalid(
            "covariance generation receipts differ from the complete plan",
        ));
    }
    let output_shape = cfg.strides.out_shape((rows, cols));
    let output_area = checked_output_area(output_shape)?;
    let backend = match plans
        .iter()
        .any(|plan| engine.resolved(output_area, plan.size()) == ResolvedBackend::Gpu)
    {
        true => ReplayBackend::Gpu,
        false => ReplayBackend::CpuF64,
    };
    let scope = ReplayExecutionScope {
        enabled: true,
        backend,
        estimator_fallback: false,
        phase_bias_correction: false,
        strong_source_identity: true,
        stitched_burst_count: 1,
    };
    let namespace = request.namespace_for((rows, cols), output_shape, cfg.strides)?;
    let topology = SequentialReplayTopology::plan_identified_generations(
        slc_stack.dim().0,
        (rows, cols),
        output_shape,
        support_slot_count(cfg)?,
        fixed_validity.view(),
        cfg,
        scope,
        namespace,
        revision.generation_source_manifest_digests.clone(),
    )?;
    let valid_mask = native_validity
        .map(|mask| nontrivial_mask(mask, (rows, cols)))
        .transpose()
        .map_err(SequentialReplayError::Execution)?
        .flatten();
    let mut block_digests = BTreeMap::new();
    let mut capture = |block: CovarianceOperatorBlock| {
        block_digests.insert(block.block_id, covariance_operator_block_sha256(&block));
        emit(block)
    };
    let amplitude_sums = full_stack_amplitude_sums(cfg, None, slc_stack);
    let shp_statistics = amplitude_sums.as_ref().map(AmplitudeSums::statistics);
    let drive = drive_with_covariance_capture(
        &plans,
        slc_stack,
        &[],
        valid_mask,
        fixed_validity.view(),
        cfg,
        engine,
        &topology,
        request,
        source_resolver,
        shp_statistics.as_ref(),
        &mut capture,
    )?;
    let output = build_output(
        &drive.phases,
        drive.compressed.clone(),
        &drive.temp_coh,
        &drive.average_coherence,
        drive.crlb.clone(),
        drive.closure.clone(),
        output_validity(valid_mask, (rows, cols), cfg),
        None,
    )
    .map_err(SequentialReplayError::Execution)?;
    let mask_digest = sequential_covariance_mask_digest(native_validity, fixed_validity.view());
    let generation_registry = build_covariance_generation_registry(
        &topology,
        cfg,
        request,
        revision,
        mask_digest,
        &block_digests,
    )?;
    let operator_plan = topology.covariance_operator_plan(&request.burst_id)?;
    let sequential = seal_state(
        &plans,
        slc_stack,
        cfg.ministack_size,
        native_validity,
        drive,
        amplitude_sums,
        None,
    );
    Ok((
        output,
        SequentialCovarianceState {
            sequential,
            normalized_config_digest: topology.normalized_config_digest(),
            kernel_digest: sequential_replay_kernel_digest(),
            source_model_version_digest: request.source_model_version_digest,
            source_model_receipt_digest: revision.source_model_receipt_digest,
            mask_digest,
            full_source_manifest_digest: revision.full_source_manifest_digest,
            operator_plan,
            generation_registry,
        },
    ))
}

/// Extend unmasked covariance state into an identity-checked destination artifact.
///
/// Parent validation completes under `sealed_block_byte_cap` before any sealed
/// block is copied or the open tail is recaptured.
///
/// # Errors
/// Returns on any revision/config/kernel/model/mask/parent drift, insufficient
/// cap, invalid extension, capture failure, or destination-writer failure.
#[allow(clippy::too_many_arguments)]
pub fn update_sequential_with_covariance_capture<'c>(
    state: &SequentialCovarianceState,
    new_slcs: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    parent: &CovarianceOperatorBlockReader,
    sealed_block_byte_cap: u64,
    destination: &mut CovarianceOperatorWriter,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError> {
    let cfg: &PlacedConfig = &cfg.into();
    update_sequential_with_covariance_capture_impl(
        state,
        new_slcs,
        None,
        cfg,
        engine,
        request,
        revision,
        parent,
        sealed_block_byte_cap,
        None,
        destination,
    )
}

/// Extend unmasked covariance state with exact source factors for the recaptured tail.
#[allow(clippy::too_many_arguments)]
pub fn update_sequential_with_covariance_capture_and_source_factors<'c>(
    state: &SequentialCovarianceState,
    new_slcs: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    parent: &CovarianceOperatorBlockReader,
    sealed_block_byte_cap: u64,
    source_resolver: &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    destination: &mut CovarianceOperatorWriter,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError> {
    let cfg: &PlacedConfig = &cfg.into();
    update_sequential_with_covariance_capture_impl(
        state,
        new_slcs,
        None,
        cfg,
        engine,
        request,
        revision,
        parent,
        sealed_block_byte_cap,
        Some(source_resolver),
        destination,
    )
}

/// Extend masked covariance state with the exact prior native validity.
///
/// # Errors
/// Returns on any revision/config/kernel/model/mask/parent drift, insufficient
/// cap, invalid extension, capture failure, or destination-writer failure.
#[allow(clippy::too_many_arguments)]
pub fn update_sequential_masked_with_covariance_capture<'c>(
    state: &SequentialCovarianceState,
    new_slcs: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    parent: &CovarianceOperatorBlockReader,
    sealed_block_byte_cap: u64,
    destination: &mut CovarianceOperatorWriter,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError> {
    let cfg: &PlacedConfig = &cfg.into();
    update_sequential_with_covariance_capture_impl(
        state,
        new_slcs,
        Some(valid_mask),
        cfg,
        engine,
        request,
        revision,
        parent,
        sealed_block_byte_cap,
        None,
        destination,
    )
}

/// Extend masked covariance state with exact source factors for the recaptured tail.
#[allow(clippy::too_many_arguments)]
pub fn update_sequential_masked_with_covariance_capture_and_source_factors<'c>(
    state: &SequentialCovarianceState,
    new_slcs: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    parent: &CovarianceOperatorBlockReader,
    sealed_block_byte_cap: u64,
    source_resolver: &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    destination: &mut CovarianceOperatorWriter,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError> {
    let cfg: &PlacedConfig = &cfg.into();
    update_sequential_with_covariance_capture_impl(
        state,
        new_slcs,
        Some(valid_mask),
        cfg,
        engine,
        request,
        revision,
        parent,
        sealed_block_byte_cap,
        Some(source_resolver),
        destination,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn update_sequential_with_covariance_capture_impl(
    state: &SequentialCovarianceState,
    new_slcs: ArrayView3<Cf64>,
    native_validity: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    engine: &ComputeEngine,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    parent: &CovarianceOperatorBlockReader,
    sealed_block_byte_cap: u64,
    source_resolver: Option<
        &mut dyn crate::sequential_covariance::SequentialPrimitiveSourceResolver,
    >,
    destination: &mut CovarianceOperatorWriter,
) -> Result<(SequentialOutput, SequentialCovarianceState), SequentialReplayError> {
    let (n_open, rows, cols) = state.sequential.open_real_slcs.dim();
    let (n_new, nrows, ncols) = new_slcs.dim();
    if n_new == 0 || (nrows, ncols) != (rows, cols) {
        return Err(SequentialReplayError::Invalid(
            "covariance update requires new acquisitions on the prior grid",
        ));
    }
    let fixed_validity = match (&state.sequential.native_validity, native_validity) {
        (None, None) => Array2::from_elem((rows, cols), true),
        (Some(expected), Some(actual))
            if actual.dim() == (rows, cols) && expected.view() == actual =>
        {
            expected.clone()
        }
        _ => {
            return Err(SequentialReplayError::Invalid(
                "covariance update native validity differs from the prior state",
            ))
        }
    };
    let mask_digest = sequential_covariance_mask_digest(native_validity, fixed_validity.view());
    if state.normalized_config_digest
        != crate::sequential_covariance::sequential_replay_config_digest(cfg)
        || state.kernel_digest != sequential_replay_kernel_digest()
        || state.source_model_version_digest != request.source_model_version_digest
        || state.source_model_receipt_digest != revision.source_model_receipt_digest
        || state.mask_digest != mask_digest
        || revision.prior_full_source_manifest_digest != Some(state.full_source_manifest_digest)
        || revision.full_source_manifest_digest != request.source_manifest_digest
        || parent.generation_registry() != Some(&state.generation_registry)
    {
        return Err(SequentialReplayError::Invalid(
            "covariance update identity differs from the prior state",
        ));
    }
    let destination_plan =
        plan_sequential_covariance_update(state, n_new, cfg, engine, request, revision)?;
    destination.validate_empty_nrt_destination(
        destination_plan.operator_plan(),
        destination_plan.generation_registry(),
    )?;
    let num_sealed = state.sequential.sealed_compressed.len();
    let tail_plans = planner_for(n_open + n_new, cfg)
        .and_then(|planner| planner.plan_with_offset(cfg.ministack_size, num_sealed))
        .map_err(SequentialReplayError::Execution)?;
    let total_dates = state
        .generation_registry
        .generations
        .iter()
        .filter(|identity| identity.sealed)
        .map(|identity| identity.source_date_indices.len())
        .sum::<usize>()
        .checked_add(n_open + n_new)
        .ok_or(SequentialReplayError::Invalid(
            "covariance update date count overflows usize",
        ))?;
    let full_plans = planner_for(total_dates, cfg)
        .and_then(|planner| planner.plan(cfg.ministack_size))
        .map_err(SequentialReplayError::Execution)?;
    if revision.generation_source_manifest_digests.len() != full_plans.len() {
        return Err(SequentialReplayError::Invalid(
            "covariance generation receipts differ from the extended plan",
        ));
    }
    if state
        .generation_registry
        .generations
        .iter()
        .filter(|identity| identity.sealed)
        .count()
        != num_sealed
    {
        return Err(SequentialReplayError::Invalid(
            "covariance sealed registry differs from sequential state",
        ));
    }
    for identity in state
        .generation_registry
        .generations
        .iter()
        .filter(|identity| identity.sealed)
    {
        if revision
            .generation_source_manifest_digests
            .get(identity.generation as usize)
            != Some(&identity.source_member_manifest_digest)
        {
            return Err(SequentialReplayError::Invalid(
                "covariance extension changes a sealed generation",
            ));
        }
    }

    parent.validate_sealed_blocks(sealed_block_byte_cap)?;
    for identity in state
        .generation_registry
        .generations
        .iter()
        .filter(|identity| identity.sealed)
    {
        for block in &identity.blocks {
            destination.copy_validated_sealed_block(
                parent,
                block.block_id,
                sealed_block_byte_cap,
            )?;
        }
    }

    let tail = Array3::from_shape_fn((n_open + n_new, rows, cols), |(date, row, col)| {
        match date < n_open {
            true => state.sequential.open_real_slcs[(date, row, col)],
            false => new_slcs[(date - n_open, row, col)],
        }
    });
    let output_shape = cfg.strides.out_shape((rows, cols));
    let output_area = checked_output_area(output_shape)?;
    let backend = match tail_plans
        .iter()
        .any(|plan| engine.resolved(output_area, plan.size()) == ResolvedBackend::Gpu)
    {
        true => ReplayBackend::Gpu,
        false => ReplayBackend::CpuF64,
    };
    let scope = ReplayExecutionScope {
        enabled: true,
        backend,
        estimator_fallback: false,
        phase_bias_correction: false,
        strong_source_identity: true,
        stitched_burst_count: 1,
    };
    let namespace = request.namespace_for((rows, cols), output_shape, cfg.strides)?;
    let topology = SequentialReplayTopology::plan_identified_generations(
        total_dates,
        (rows, cols),
        output_shape,
        support_slot_count(cfg)?,
        fixed_validity.view(),
        cfg,
        scope,
        namespace,
        revision.generation_source_manifest_digests.clone(),
    )?;
    let valid_mask = native_validity
        .map(|mask| nontrivial_mask(mask, (rows, cols)))
        .transpose()
        .map_err(SequentialReplayError::Execution)?
        .flatten();
    let mut block_digests = state
        .generation_registry
        .generations
        .iter()
        .filter(|identity| identity.sealed)
        .flat_map(|identity| {
            identity
                .blocks
                .iter()
                .map(|block| (block.block_id, block.block_sha256))
        })
        .collect::<BTreeMap<_, _>>();
    let mut capture = |block: CovarianceOperatorBlock| {
        block_digests.insert(block.block_id, covariance_operator_block_sha256(&block));
        destination
            .write_block(&block)
            .map_err(SequentialReplayError::Io)
    };
    if prior_amplitude_sums_are_missing(&state.sequential, cfg) {
        return Err(SequentialReplayError::Invalid(
            "covariance update state holds no full-stack amplitude statistics",
        ));
    }
    let amplitude_sums =
        full_stack_amplitude_sums(cfg, state.sequential.amplitude_sums.as_ref(), new_slcs);
    let shp_statistics = amplitude_sums.as_ref().map(AmplitudeSums::statistics);
    let drive = drive_with_covariance_capture(
        &tail_plans,
        tail.view(),
        &state.sequential.sealed_compressed,
        valid_mask,
        fixed_validity.view(),
        cfg,
        engine,
        &topology,
        request,
        source_resolver,
        shp_statistics.as_ref(),
        &mut capture,
    )?;
    let phases = chain(&state.sequential.sealed_phases, &drive.phases);
    let temp_coh = chain(&state.sequential.sealed_temp_coh, &drive.temp_coh);
    let average_coherence = chain(
        &state.sequential.sealed_average_coherence,
        &drive.average_coherence,
    );
    let compressed = chain(&state.sequential.sealed_compressed, &drive.compressed);
    let crlb = chain(&state.sequential.sealed_crlb, &drive.crlb);
    let closure = chain(&state.sequential.sealed_closure, &drive.closure);
    let output = build_output(
        &phases,
        compressed,
        &temp_coh,
        &average_coherence,
        crlb,
        closure,
        output_validity(valid_mask, (rows, cols), cfg),
        None,
    )
    .map_err(SequentialReplayError::Execution)?;
    let generation_registry = build_covariance_generation_registry(
        &topology,
        cfg,
        request,
        revision,
        mask_digest,
        &block_digests,
    )?;
    let operator_plan = topology.covariance_operator_plan(&request.burst_id)?;
    let sequential = seal_state(
        &tail_plans,
        tail.view(),
        cfg.ministack_size,
        native_validity,
        drive,
        amplitude_sums,
        None,
    )
    .with_sealed_prefix(&state.sequential);
    let state = SequentialCovarianceState {
        sequential,
        normalized_config_digest: topology.normalized_config_digest(),
        kernel_digest: sequential_replay_kernel_digest(),
        source_model_version_digest: request.source_model_version_digest,
        source_model_receipt_digest: revision.source_model_receipt_digest,
        mask_digest,
        full_source_manifest_digest: revision.full_source_manifest_digest,
        operator_plan,
        generation_registry,
    };
    state.seal_writer_generations(destination)?;
    Ok((output, state))
}

fn checked_output_area(shape: (usize, usize)) -> Result<usize, SequentialReplayError> {
    shape
        .0
        .checked_mul(shape.1)
        .ok_or(SequentialReplayError::Invalid(
            "covariance capture output area overflows usize",
        ))
}

fn support_slot_count(cfg: &SequentialConfig) -> Result<usize, SequentialReplayError> {
    cfg.half_window
        .y
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .and_then(|rows| {
            cfg.half_window
                .x
                .checked_mul(2)
                .and_then(|value| value.checked_add(1))
                .and_then(|cols| rows.checked_mul(cols))
        })
        .ok_or(SequentialReplayError::Invalid(
            "covariance capture support area overflows usize",
        ))
}

fn sequential_covariance_mask_digest(
    configured: Option<ArrayView2<bool>>,
    fixed: ArrayView2<bool>,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"dolphinrust:sequential_covariance_mask:v1");
    digest.update([u8::from(configured.is_some())]);
    digest.update((fixed.dim().0 as u64).to_le_bytes());
    digest.update((fixed.dim().1 as u64).to_le_bytes());
    for value in fixed {
        digest.update([u8::from(*value)]);
    }
    digest.finalize().into()
}

fn provisional_covariance_generation_registry(
    topology: &SequentialReplayTopology,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    mask_digest: [u8; 32],
) -> Result<CovarianceGenerationRegistry, SequentialReplayError> {
    let generations = topology
        .blocks()
        .iter()
        .map(|block| {
            let source_date_indices = (0..block.num_real_dates)
                .map(|offset| {
                    u32::try_from(offset)
                        .ok()
                        .and_then(|value| block.real_date_start.get().checked_add(value))
                        .ok_or(SequentialReplayError::Invalid(
                            "covariance generation date overflows u32",
                        ))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CovarianceGenerationIdentity {
                burst_id: request.burst_id.clone(),
                generation: block.generation,
                source_date_indices,
                source_member_manifest_digest: topology
                    .generation_source_manifest_digest(block.id)?,
                source_model_version_digest: request.source_model_version_digest,
                source_model_receipt_digest: revision.source_model_receipt_digest,
                normalized_config_digest: topology.normalized_config_digest(),
                kernel_digest: sequential_replay_kernel_digest(),
                mask_digest,
                blocks: vec![CovarianceGenerationBlockIdentity {
                    block_id: block.id.get(),
                    block_sha256: [0; 32],
                }],
                sealed: false,
            })
        })
        .collect::<Result<Vec<_>, SequentialReplayError>>()?;
    Ok(CovarianceGenerationRegistry {
        schema_version: COVARIANCE_GENERATION_REGISTRY_SCHEMA_VERSION,
        full_source_manifest_digest: revision.full_source_manifest_digest,
        generations,
    })
}

fn build_covariance_generation_registry(
    topology: &SequentialReplayTopology,
    cfg: &SequentialConfig,
    request: &SequentialCovarianceCaptureRequest,
    revision: &SequentialCovarianceRevision,
    mask_digest: [u8; 32],
    block_digests: &BTreeMap<u64, [u8; 32]>,
) -> Result<CovarianceGenerationRegistry, SequentialReplayError> {
    let generations = topology
        .blocks()
        .iter()
        .map(|block| {
            let source_date_indices = (0..block.num_real_dates)
                .map(|offset| {
                    u32::try_from(offset)
                        .ok()
                        .and_then(|value| block.real_date_start.get().checked_add(value))
                        .ok_or(SequentialReplayError::Invalid(
                            "covariance generation date overflows u32",
                        ))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let block_sha256 = block_digests.get(&block.id.get()).copied().ok_or(
                SequentialReplayError::Invalid("covariance generation block was not captured"),
            )?;
            Ok(CovarianceGenerationIdentity {
                burst_id: request.burst_id.clone(),
                generation: block.generation,
                source_date_indices,
                source_member_manifest_digest: topology
                    .generation_source_manifest_digest(block.id)?,
                source_model_version_digest: request.source_model_version_digest,
                source_model_receipt_digest: revision.source_model_receipt_digest,
                normalized_config_digest: topology.normalized_config_digest(),
                kernel_digest: sequential_replay_kernel_digest(),
                mask_digest,
                blocks: vec![CovarianceGenerationBlockIdentity {
                    block_id: block.id.get(),
                    block_sha256,
                }],
                sealed: block.num_real_dates == cfg.ministack_size,
            })
        })
        .collect::<Result<Vec<_>, SequentialReplayError>>()?;
    Ok(CovarianceGenerationRegistry {
        schema_version: COVARIANCE_GENERATION_REGISTRY_SCHEMA_VERSION,
        full_source_manifest_digest: revision.full_source_manifest_digest,
        generations,
    })
}

/// Run the sequential estimator and also return the [`SequentialState`] needed to
/// fold in later acquisitions incrementally via [`update_sequential`]. The
/// [`SequentialOutput`] is identical to [`run_sequential`]'s.
///
/// # Errors
/// Returns `Err` if planning fails or a covariance window exceeds the stack.
pub fn run_sequential_resumable<'c>(
    slc_stack: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
) -> Result<(SequentialOutput, SequentialState), &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_resumable_impl(slc_stack, None, cfg, None, engine)
}

/// Run the masked sequential estimator and return resumable state.
///
/// # Errors
/// Returns `Err` if the mask grid differs from `slc_stack`, planning fails, or
/// a covariance window exceeds the stack.
pub fn run_sequential_resumable_masked<'c>(
    slc_stack: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
) -> Result<(SequentialOutput, SequentialState), &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_resumable_impl(slc_stack, Some(valid_mask), cfg, None, engine)
}

/// Run the sequential estimator with persistent-scatterer selection and fill
/// (see [`PsSelection`]), optionally masked, and return resumable state.
/// `ps: None` is exactly [`run_sequential_resumable`] /
/// [`run_sequential_resumable_masked`].
///
/// # Errors
/// As [`run_sequential_resumable_masked`].
pub fn run_sequential_resumable_with_ps<'c>(
    slc_stack: ArrayView3<Cf64>,
    valid_mask: Option<ArrayView2<bool>>,
    cfg: impl Into<PlacedConfig<'c>>,
    ps: Option<PsSelection>,
    engine: &ComputeEngine,
) -> Result<(SequentialOutput, SequentialState), &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    run_sequential_resumable_impl(slc_stack, valid_mask, cfg, ps, engine)
}

fn run_sequential_resumable_impl(
    slc_stack: ArrayView3<Cf64>,
    native_validity: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    ps: Option<PsSelection>,
    engine: &ComputeEngine,
) -> Result<(SequentialOutput, SequentialState), &'static str> {
    let valid_mask = match native_validity {
        Some(mask) => nontrivial_mask(mask, (slc_stack.dim().1, slc_stack.dim().2))?,
        None => None,
    };
    let planner = planner_for(slc_stack.dim().0, cfg)?;
    let plans = planner.plan(cfg.ministack_size)?;
    let amplitude_sums = full_stack_amplitude_sums(cfg, None, slc_stack);
    let shp_statistics = amplitude_sums.as_ref().map(AmplitudeSums::statistics);
    let run_ps = ps
        .map(|selection| run_ps(None, &plans, slc_stack, cfg, valid_mask, selection))
        .transpose()?;
    let d = drive(
        &plans,
        slc_stack,
        &[],
        valid_mask,
        cfg,
        engine,
        shp_statistics.as_ref(),
        run_ps.as_ref(),
    )?;
    let output = build_output(
        &d.phases,
        d.compressed.clone(),
        &d.temp_coh,
        &d.average_coherence,
        d.crlb.clone(),
        d.closure.clone(),
        output_validity(valid_mask, (slc_stack.dim().1, slc_stack.dim().2), cfg),
        series_ps(ps, &d, valid_mask),
    )?;
    let state = seal_state(
        &plans,
        slc_stack,
        cfg.ministack_size,
        native_validity,
        d,
        amplitude_sums,
        ps,
    );
    Ok((output, state))
}

/// Run the sequential estimator over a `P`-channel polarimetric stack:
/// `channels[p]` is channel `p`'s `(nslc, rows, cols)` stack, co-pol first.
///
/// Each ministack is phase-linked through its per-pixel optimal scattering
/// mechanism ([`link_polarimetric`]); every channel carries its own compressed
/// SLC, formed with the shared linked phase (compression is linear in the
/// channels, so the carried compressed SLCs project exactly like the real
/// dates). PS are selected and filled from the co-pol channel. Only the
/// rectangular window is supported (validated by the workflow), and the
/// returned `compressed_slcs` are the co-pol channel's.
///
/// # Errors
/// Returns `Err` if the channels differ in shape, planning fails, or a
/// covariance window exceeds the stack.
pub fn run_sequential_polarimetric<'c>(
    channels: &[ArrayView3<Cf64>],
    native_validity: Option<ArrayView2<bool>>,
    cfg: impl Into<PlacedConfig<'c>>,
    polarimetric: PolarimetricParams,
    ps: Option<PsSelection>,
) -> Result<SequentialOutput, &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    let primary = *channels
        .first()
        .ok_or("polarimetric phase linking needs channels")?;
    let (nslc, rows, cols) = primary.dim();
    if channels.iter().any(|c| c.dim() != (nslc, rows, cols)) {
        return Err("polarimetric channels differ in shape");
    }
    let valid_mask = match native_validity {
        Some(mask) => nontrivial_mask(mask, (rows, cols))?,
        None => None,
    };
    let plans = planner_for(nslc, cfg)?.plan(cfg.ministack_size)?;
    let mut carry: Vec<Vec<Array2<Cf64>>> = vec![Vec::new(); channels.len()];
    let mut out = Drive {
        compressed: Vec::new(),
        phases: Vec::new(),
        temp_coh: Vec::new(),
        average_coherence: Vec::new(),
        crlb: Vec::new(),
        closure: Vec::new(),
        ps_sealed: None,
        ps_final: None,
        ps_choice: None,
    };
    let run_ps = ps
        .map(|selection| run_ps(None, &plans, primary, cfg, valid_mask, selection))
        .transpose()?;
    out.ps_final = run_ps.as_ref().map(|ps| ps.total.clone());
    let ms_ps = run_ps.map(|ps| ps.selected);
    for &ms in &plans {
        let combined: Vec<Array3<Cf64>> = channels
            .iter()
            .zip(&carry)
            .map(|(channel, carried)| assemble(carried, *channel, ms))
            .collect();
        let (r, compressed) = link_and_compress_polarimetric(
            &combined,
            ms,
            valid_mask,
            cfg,
            polarimetric,
            ms_ps.as_ref(),
        )?;
        out.phases
            .push(r.cpx.slice(s![ms.num_compressed.., .., ..]).to_owned());
        for (carried, value) in carry.iter_mut().zip(compressed) {
            carried.push(value);
        }
        out.compressed.push(r.compressed);
        out.temp_coh.push(r.temp_coh);
        out.average_coherence.extend(r.average_coherence);
        out.crlb.extend(r.crlb_sigma);
        out.closure.extend(r.closure_phase);
    }
    build_output(
        &out.phases,
        out.compressed.clone(),
        &out.temp_coh,
        &out.average_coherence,
        out.crlb.clone(),
        out.closure.clone(),
        output_validity(valid_mask, (rows, cols), cfg),
        series_ps(ps, &out, valid_mask),
    )
}

/// [`link_and_compress`] for a polarimetric ministack: the combined stack of
/// every channel in, the linked products and each channel's compressed SLC
/// out.
fn link_and_compress_polarimetric(
    combined: &[Array3<Cf64>],
    ms: MiniStack,
    valid_mask: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    polarimetric: PolarimetricParams,
    ps: Option<&MinistackPs>,
) -> Result<(MinistackResult, Vec<Array2<Cf64>>), &'static str> {
    let output_reference_idx = ms.resolved_output_reference_idx()?;
    let compressed_reference_idx = ms.resolved_compressed_reference_idx()?;
    let inputs: Vec<Array3<Cf64>> = combined
        .iter()
        .map(|stack| match valid_mask {
            Some(mask) => mask_stack(stack.view(), mask),
            None => stack.clone(),
        })
        .collect();
    let link_inputs: Vec<Array3<Cf64>> = match ps.filter(|ps| ps.mask_input) {
        Some(ps) => inputs
            .iter()
            .map(|stack| mask_stack(stack.view(), ps.mask.mapv(|is_ps| !is_ps).view()))
            .collect(),
        None => inputs.clone(),
    };
    let views: Vec<ArrayView3<Cf64>> = link_inputs.iter().map(Array3::view).collect();
    let mut fused = link_polarimetric(
        &views,
        cfg.half_window,
        cfg.strides,
        fused_params(ms, cfg, output_reference_idx),
        polarimetric,
    )?
    .estimate;
    if let Some(ps) = ps {
        fill_ps_pixels(
            &mut fused.cpx_phase,
            &mut fused.temporal_coherence,
            inputs[0].view(),
            ps.mask.view(),
            cfg.strides,
            output_reference_idx,
            Some(ps.mean.view()),
        );
    }
    let interior = BorderInterior::of(cfg, (inputs[0].dim().1, inputs[0].dim().2));
    if let Some(interior) = interior.as_ref() {
        interior.blank_phase(&mut fused.cpx_phase);
    }
    let mut compressed: Vec<Array2<Cf64>> = inputs
        .iter()
        .map(|stack| {
            compress(
                stack.view(),
                fused.cpx_phase.view(),
                ms.num_compressed,
                Some(compressed_reference_idx),
            )
        })
        .collect();
    let mut result = MinistackResult {
        cpx: fused.cpx_phase,
        compressed: compressed[0].clone(),
        temp_coh: fused.temporal_coherence,
        average_coherence: fused.average_coherence,
        crlb_sigma: fused
            .crlb_sigma
            .map(|sigma| sigma.slice(s![ms.num_compressed.., .., ..]).to_owned()),
        closure_phase: fused.closure_phase,
    };
    if let Some(mask) = valid_mask {
        let output_validity = looked_validity(Some(mask), mask.dim(), cfg.strides);
        apply_output_validity(&mut result, output_validity.view());
        for value in &mut compressed {
            mask_native_complex(value, mask);
        }
    }
    if let Some(interior) = interior {
        interior.blank_products(&mut result);
        for value in &mut compressed {
            interior.blank_compressed(value);
        }
    }
    Ok((result, compressed))
}

/// Fold newly-arrived real SLCs into an existing sequential series. Only the open
/// trailing ministack and any new ministacks are phase-linked (carrying the
/// sealed compressed SLCs from `state`); the result is the same
/// [`SequentialOutput`] a full rerun of the extended stack would produce, and a
/// fresh [`SequentialState`] for the next update. `cfg` must match the run that
/// produced `state`.
///
/// # Errors
/// Returns `Err` if `new_slcs` is empty, its grid differs from `state`'s, or
/// planning / phase-linking fails.
pub fn update_sequential<'c>(
    state: &SequentialState,
    new_slcs: ArrayView3<Cf64>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
) -> Result<(SequentialOutput, SequentialState), &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    without_ps(update_sequential_impl(
        state, new_slcs, None, cfg, None, engine,
    )?)
}

/// Fold new acquisitions into masked resumable state using the same native
/// layover/shadow validity grid as the state-producing run.
///
/// # Errors
/// Returns `Err` if the mask or acquisition grid differs from the series,
/// `new_slcs` is empty, or planning/phase linking fails.
pub fn update_sequential_masked<'c>(
    state: &SequentialState,
    new_slcs: ArrayView3<Cf64>,
    valid_mask: ArrayView2<bool>,
    cfg: impl Into<PlacedConfig<'c>>,
    engine: &ComputeEngine,
) -> Result<(SequentialOutput, SequentialState), &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    without_ps(update_sequential_impl(
        state,
        new_slcs,
        Some(valid_mask),
        cfg,
        None,
        engine,
    )?)
}

/// An update without PS cannot change a PS selection.
fn without_ps(
    update: SequentialUpdate,
) -> Result<(SequentialOutput, SequentialState), &'static str> {
    match update {
        SequentialUpdate::Updated(result) => Ok(*result),
        SequentialUpdate::PsSetChanged => Err("update_sequential: the series holds PS state"),
    }
}

/// Fold new acquisitions into state from [`run_sequential_resumable_with_ps`].
/// `valid_mask` and `ps` must match the state-producing run. Returns
/// [`SequentialUpdate::PsSetChanged`], without linking anything, when the new
/// dates change the whole-series PS selection.
///
/// # Errors
/// As [`update_sequential_masked`], and when `ps` differs from the series.
pub fn update_sequential_with_ps<'c>(
    state: &SequentialState,
    new_slcs: ArrayView3<Cf64>,
    valid_mask: Option<ArrayView2<bool>>,
    cfg: impl Into<PlacedConfig<'c>>,
    ps: Option<PsSelection>,
    engine: &ComputeEngine,
) -> Result<SequentialUpdate, &'static str> {
    let cfg: &PlacedConfig = &cfg.into();
    update_sequential_impl(state, new_slcs, valid_mask, cfg, ps, engine)
}

fn update_sequential_impl(
    state: &SequentialState,
    new_slcs: ArrayView3<Cf64>,
    native_validity: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    ps: Option<PsSelection>,
    engine: &ComputeEngine,
) -> Result<SequentialUpdate, &'static str> {
    let (n_open, rows, cols) = state.open_real_slcs.dim();
    let (n_new, nrows, ncols) = new_slcs.dim();
    if n_new == 0 {
        return Err("update_sequential: no new acquisitions");
    }
    if (nrows, ncols) != (rows, cols) {
        return Err("update_sequential: new SLC grid differs from the series");
    }
    let valid_mask = match (&state.native_validity, native_validity) {
        (None, None) => None,
        (Some(expected), Some(actual)) => {
            if actual.dim() != (rows, cols) {
                return Err("layover/shadow mask grid differs from the SLC stack");
            }
            if expected.view() != actual {
                return Err("update_sequential: layover/shadow validity differs from the series");
            }
            nontrivial_mask(actual, (rows, cols))?
        }
        _ => return Err("update_sequential: layover/shadow mask mode differs from the series"),
    };
    // Tail = open trailing real SLCs ++ the new acquisitions, owned.
    let tail = Array3::from_shape_fn((n_open + n_new, rows, cols), |(k, r, c)| match k < n_open {
        true => state.open_real_slcs[(k, r, c)],
        false => new_slcs[(k - n_open, r, c)],
    });
    let num_sealed = state.sealed_compressed.len();
    let tail_plans =
        planner_for(tail.dim().0, cfg)?.plan_with_offset(cfg.ministack_size, num_sealed)?;
    if prior_amplitude_sums_are_missing(state, cfg) {
        return Err("update_sequential: the series state holds no full-stack amplitude statistics");
    }
    if state.ps_selection != ps {
        return Err("update_sequential: ps_options differ from the series");
    }
    let amplitude_sums = full_stack_amplitude_sums(cfg, state.amplitude_sums.as_ref(), new_slcs);
    let shp_statistics = amplitude_sums.as_ref().map(AmplitudeSums::statistics);
    let run_ps = ps
        .map(|selection| {
            run_ps(
                state.ps_stats.as_ref(),
                &tail_plans,
                tail.view(),
                cfg,
                valid_mask,
                selection,
            )
        })
        .transpose()?;
    if num_sealed > 0 && run_ps.as_ref().map(|ps| &ps.choice) != state.ps_choice.as_ref() {
        return Ok(SequentialUpdate::PsSetChanged);
    }
    let d = drive(
        &tail_plans,
        tail.view(),
        &state.sealed_compressed,
        valid_mask,
        cfg,
        engine,
        shp_statistics.as_ref(),
        run_ps.as_ref(),
    )?;

    let phases = chain(&state.sealed_phases, &d.phases);
    let temp_coh = chain(&state.sealed_temp_coh, &d.temp_coh);
    let average_coherence = chain(&state.sealed_average_coherence, &d.average_coherence);
    let compressed = chain(&state.sealed_compressed, &d.compressed);
    let crlb = chain(&state.sealed_crlb, &d.crlb);
    let closure = chain(&state.sealed_closure, &d.closure);
    let output = build_output(
        &phases,
        compressed,
        &temp_coh,
        &average_coherence,
        crlb,
        closure,
        output_validity(valid_mask, (rows, cols), cfg),
        series_ps(ps, &d, valid_mask),
    )?;
    let next = seal_state(
        &tail_plans,
        tail.view(),
        cfg.ministack_size,
        native_validity,
        d,
        amplitude_sums,
        ps,
    )
    .with_sealed_prefix(state);
    Ok(SequentialUpdate::Updated(Box::new((output, next))))
}

/// The published PS products: selection over every date the drive has seen.
fn series_ps(
    ps: Option<PsSelection>,
    d: &Drive,
    valid_mask: Option<ArrayView2<bool>>,
) -> Option<PsResult> {
    let selection = ps?;
    let stats = d.ps_final.as_ref()?;
    Some(native_ps(
        stats,
        selection.amp_dispersion_threshold,
        valid_mask,
    ))
}

fn nontrivial_mask<'a>(
    valid_mask: ArrayView2<'a, bool>,
    expected_shape: (usize, usize),
) -> Result<Option<ArrayView2<'a, bool>>, &'static str> {
    if valid_mask.dim() != expected_shape {
        return Err("layover/shadow mask grid differs from the SLC stack");
    }
    Ok((!valid_mask.iter().all(|valid| *valid)).then_some(valid_mask))
}

fn looked_validity(
    valid_mask: Option<ArrayView2<bool>>,
    native_shape: (usize, usize),
    strides: Strides,
) -> Array2<bool> {
    let output_shape = strides.out_shape(native_shape);
    let Some(mask) = valid_mask else {
        return Array2::from_elem(output_shape, true);
    };
    Array2::from_shape_fn(output_shape, |(row, col)| {
        let rows = row * strides.y..(row + 1) * strides.y;
        let cols = col * strides.x..(col + 1) * strides.x;
        mask.slice(s![rows, cols]).iter().any(|valid| *valid)
    })
}

/// The [`MiniStackPlanner`] for a stack of `num_slc` real SLCs under `cfg`.
/// The one place a [`SequentialConfig`] becomes a plan, so the driver, the
/// covariance replay topology and the junction diagnostics cannot disagree
/// about a ministack's reference.
pub(crate) fn planner_for(
    num_slc: usize,
    cfg: &SequentialConfig,
) -> Result<MiniStackPlanner, &'static str> {
    let output_reference_idx = cfg
        .output_reference_idx
        .map(isize::try_from)
        .transpose()
        .map_err(|_| "output reference index exceeds isize")?;
    Ok(MiniStackPlanner {
        num_slc,
        max_num_compressed: cfg.max_num_compressed,
        output_reference_idx,
        compressed_slc_plan: cfg.compressed_slc_plan,
    })
}

/// Partition `drive` products into the sealed (full) ministacks vs the open
/// trailing one, building the resumable state for *this* (sub)sequence. The only
/// possibly-open ministack is the last `plan`; its raw real SLCs are sliced from
/// `real_stack` so a later update can recompute it exactly.
fn seal_state(
    plans: &[MiniStack],
    real_stack: ArrayView3<Cf64>,
    ministack_size: usize,
    native_validity: Option<ArrayView2<bool>>,
    d: Drive,
    amplitude_sums: Option<AmplitudeSums>,
    ps_selection: Option<PsSelection>,
) -> SequentialState {
    let (_, rows, cols) = real_stack.dim();
    let last = plans.last();
    let open = last.is_some_and(|ms| ms.num_real < ministack_size);
    let sealed = plans.len() - usize::from(open);
    let open_real_slcs = match (open, last) {
        (true, Some(ms)) => real_stack
            .slice(s![ms.real_start..ms.real_start + ms.num_real, .., ..])
            .to_owned(),
        _ => Array3::zeros((0, rows, cols)),
    };
    SequentialState {
        native_validity: native_validity.map(|mask| mask.to_owned()),
        sealed_compressed: d.compressed[..sealed].to_vec(),
        sealed_phases: d.phases[..sealed].to_vec(),
        sealed_temp_coh: d.temp_coh[..sealed].to_vec(),
        sealed_average_coherence: take_prefix(&d.average_coherence, sealed),
        sealed_crlb: take_prefix(&d.crlb, sealed),
        sealed_closure: take_prefix(&d.closure, sealed),
        open_real_slcs,
        amplitude_sums,
        ps_selection,
        ps_stats: d.ps_sealed,
        ps_choice: d.ps_choice,
    }
}

impl SequentialState {
    /// Prepend a prior run's sealed products (the part `seal_state` didn't see in
    /// an incremental update) so the state describes the whole series.
    fn with_sealed_prefix(mut self, prev: &SequentialState) -> Self {
        self.sealed_compressed = chain(&prev.sealed_compressed, &self.sealed_compressed);
        self.sealed_phases = chain(&prev.sealed_phases, &self.sealed_phases);
        self.sealed_temp_coh = chain(&prev.sealed_temp_coh, &self.sealed_temp_coh);
        self.sealed_average_coherence = chain(
            &prev.sealed_average_coherence,
            &self.sealed_average_coherence,
        );
        self.sealed_crlb = chain(&prev.sealed_crlb, &self.sealed_crlb);
        self.sealed_closure = chain(&prev.sealed_closure, &self.sealed_closure);
        self
    }
}

/// Quality layers are empty when the layer is disabled; otherwise take the first
/// `n` (the sealed ministacks).
fn take_prefix<T: Clone>(v: &[T], n: usize) -> Vec<T> {
    match v.is_empty() {
        true => Vec::new(),
        false => v[..n].to_vec(),
    }
}

/// Collapse all real-date coherence aggregates to one 2D mean. `None` means the
/// optional metric was disabled, not a fabricated zero-valued layer.
fn finish_average_coherence(layers: &[AverageCoherenceAggregate]) -> Option<Array2<f64>> {
    let first = layers.first()?;
    Some(Array2::from_shape_fn(first.sum.dim(), |(r, c)| {
        let (sum, count) = layers.iter().fold((0.0, 0_u32), |(sum, count), layer| {
            (sum + layer.sum[(r, c)], count + layer.count[(r, c)])
        });
        match count {
            0 => f64::NAN,
            _ => sum / f64::from(count),
        }
    }))
}

/// Concatenate two per-ministack product lists (sealed prefix ++ tail).
fn chain<T: Clone>(a: &[T], b: &[T]) -> Vec<T> {
    a.iter().chain(b).cloned().collect()
}

/// Concatenate per-ministack band-major layers along the date/triplet axis;
/// `None` when the layer was not produced.
fn concat_bands(layers: Vec<Array3<f64>>) -> Result<Option<Array3<f64>>, &'static str> {
    if layers.is_empty() {
        return Ok(None);
    }
    let views: Vec<ArrayView3<f64>> = layers.iter().map(Array3::view).collect();
    concatenate(Axis(0), &views)
        .map(Some)
        .map_err(|_| "quality-layer concat failed")
}

/// Per-ministack temporal-coherence stitch — dolphin's cross-ministack reduction
/// (`numpy.nanmean(A, axis=0)` in `_average_or_rename`): a per-pixel NaN-aware
/// mean of the per-ministack layers. A pixel that is masked/decorrelated (NaN) in
/// some ministacks averages only the finite ones; all-NaN stays NaN. Equals a
/// plain mean when every layer is finite (single-ministack and fully-coherent
/// many-ministack cases), so prior parity holds while a masked many-ministack
/// frame now matches dolphin instead of being diluted toward zero. This is the
/// reduction the per-band CRLB/closure layers are concatenated against, closing
/// their many-ministack caveat.
fn stitch_temp_coh(layers: &[Array2<f64>]) -> Array2<f64> {
    Array2::from_shape_fn(layers[0].dim(), |(r, c)| {
        nanmean(layers.iter().map(|l| l[(r, c)]))
    })
}

/// NaN-aware mean over an iterator: averages only the finite values; `NaN` when
/// none are finite (`numpy.nanmean` of an all-NaN slice).
fn nanmean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values
        .filter(|v| v.is_finite())
        .fold((0.0, 0_usize), |(s, n), v| (s + v, n + 1));
    match count {
        0 => f64::NAN,
        _ => sum / count as f64,
    }
}

/// Stack the carried compressed SLCs ahead of this ministack's real SLCs.
fn assemble(
    compressed: &[Array2<Cf64>],
    slc_stack: ArrayView3<Cf64>,
    ms: MiniStack,
) -> Array3<Cf64> {
    let (_, rows, cols) = slc_stack.dim();
    let carried = &compressed[compressed.len() - ms.num_compressed..];
    Array3::from_shape_fn((ms.size(), rows, cols), |(k, r, c)| {
        match k < ms.num_compressed {
            true => carried[k][(r, c)],
            false => slc_stack[(ms.real_start + (k - ms.num_compressed), r, c)],
        }
    })
}

/// One ministack's phase-linking products.
struct MinistackResult {
    /// Linked phase (unit magnitude), `(nslc, out_rows, out_cols)`.
    cpx: Array3<Cf64>,
    /// Compressed SLC, `(out_rows, out_cols)`.
    compressed: Array2<Cf64>,
    /// Temporal coherence, `(out_rows, out_cols)`.
    temp_coh: Array2<f64>,
    /// Real-date-only finite sum/count of average coherence.
    average_coherence: Option<AverageCoherenceAggregate>,
    /// CRLB σ for this ministack's real dates, `(num_real, out_rows, out_cols)`.
    crlb_sigma: Option<Array3<f64>>,
    /// Closure phase for this ministack, `(num_combined-2, out_rows, out_cols)`.
    closure_phase: Option<Array3<f64>>,
}

struct CapturedMinistackResult {
    result: MinistackResult,
    phase: PhaseReplayGrid,
    compression: CompressionReplayGrid,
}

#[allow(clippy::too_many_arguments)]
fn link_and_compress_with_covariance_capture(
    combined: ArrayView3<Cf64>,
    ms: MiniStack,
    valid_mask: Option<ArrayView2<bool>>,
    fixed_validity: ArrayView2<bool>,
    cfg: &PlacedConfig<'_>,
    engine: &ComputeEngine,
    branch_tolerance: f64,
    shp_statistics: Option<&ShpStatistics>,
) -> Result<CapturedMinistackResult, SequentialReplayError> {
    let output_reference_idx = ms
        .resolved_output_reference_idx()
        .map_err(SequentialReplayError::Execution)?;
    let compressed_reference_idx = ms
        .resolved_compressed_reference_idx()
        .map_err(SequentialReplayError::Execution)?;
    let neighbors = shp_neighbors(
        combined.slice(s![ms.num_compressed.., .., ..]),
        cfg,
        shp_statistics,
    );
    let interior = BorderInterior::of(cfg, (combined.dim().1, combined.dim().2));
    let compute = |input: ArrayView3<Cf64>| {
        let mut replay = engine
            .link_with_source_replay(
                input,
                cfg.half_window,
                cfg.strides,
                neighbors.as_ref().map(Array4::view),
                fused_params(ms, cfg, output_reference_idx),
                fixed_validity,
                branch_tolerance,
            )
            .map_err(SequentialReplayError::Execution)?;
        if let Some(interior) = interior.as_ref() {
            interior.blank_phase(&mut replay.estimate.cpx_phase);
        }
        let mut compression = compress_with_replay(
            input,
            replay.estimate.cpx_phase.view(),
            ms.num_compressed,
            Some(compressed_reference_idx),
            fixed_validity,
            branch_tolerance,
        )
        .map_err(|_| SequentialReplayError::Execution("compression replay capture failed"))?;
        if valid_mask.is_some() {
            let output_validity =
                looked_validity(Some(fixed_validity), fixed_validity.dim(), cfg.strides);
            replay
                .phase
                .apply_output_validity(output_validity.view())
                .map_err(SequentialReplayError::Execution)?;
        }
        let fused = replay.estimate;
        let mut result = MinistackResult {
            cpx: fused.cpx_phase,
            compressed: compression.compressed.clone(),
            temp_coh: fused.temporal_coherence,
            average_coherence: fused.average_coherence,
            crlb_sigma: fused
                .crlb_sigma
                .map(|sigma| sigma.slice(s![ms.num_compressed.., .., ..]).to_owned()),
            closure_phase: fused.closure_phase,
        };
        if let Some(mask) = valid_mask {
            let output_validity = looked_validity(Some(mask), mask.dim(), cfg.strides);
            apply_output_validity(&mut result, output_validity.view());
            mask_native_complex(&mut result.compressed, mask);
        }
        if let Some(interior) = interior.as_ref() {
            replay
                .phase
                .apply_output_validity(interior.out.view())
                .map_err(SequentialReplayError::Execution)?;
            interior.blank_products(&mut result);
            interior.blank_compressed(&mut compression.compressed);
        }
        Ok(CapturedMinistackResult {
            result,
            phase: replay.phase,
            compression,
        })
    };
    match valid_mask {
        Some(mask) => compute(mask_stack(combined, mask).view()),
        None => compute(combined),
    }
}

/// Phase-link a combined ministack and compress it to one SLC, plus its
/// temporal coherence and (optionally) the CRLB / closure-phase quality layers.
fn link_and_compress(
    combined: ArrayView3<Cf64>,
    ms: MiniStack,
    valid_mask: Option<ArrayView2<bool>>,
    cfg: &PlacedConfig<'_>,
    engine: &ComputeEngine,
    shp_statistics: Option<&ShpStatistics>,
    ps: Option<&MinistackPs>,
) -> Result<MinistackResult, &'static str> {
    let output_reference_idx = ms.resolved_output_reference_idx()?;
    let compressed_reference_idx = ms.resolved_compressed_reference_idx()?;
    // SHP neighbors are selected from the real acquisitions only; the carried
    // compressed SLCs are projections, not observations, so their amplitude
    // statistics would not describe the scatterer.
    let neighbors = shp_neighbors(
        combined.slice(s![ms.num_compressed.., .., ..]),
        cfg,
        shp_statistics,
    );
    let interior = BorderInterior::of(cfg, (combined.dim().1, combined.dim().2));
    let compute = |input: ArrayView3<Cf64>| {
        // dolphin's `mask_input_ps`: PS pixels are left out of covariance so
        // their bright, stable amplitude cannot dominate neighbouring estimates.
        let without_ps = ps
            .filter(|ps| ps.mask_input)
            .map(|ps| mask_stack(input, ps.mask.mapv(|is_ps| !is_ps).view()));
        let link_input = match without_ps.as_ref() {
            Some(masked) => masked.view(),
            None => input.view(),
        };
        let mut fused = engine.link(
            link_input,
            cfg.half_window,
            cfg.strides,
            neighbors.as_ref().map(Array4::view),
            fused_params(ms, cfg, output_reference_idx),
        )?;
        if let Some(ps) = ps {
            fill_ps_pixels(
                &mut fused.cpx_phase,
                &mut fused.temporal_coherence,
                input,
                ps.mask.view(),
                cfg.strides,
                output_reference_idx,
                Some(ps.mean.view()),
            );
        }
        if let Some(interior) = interior.as_ref() {
            interior.blank_phase(&mut fused.cpx_phase);
        }
        let compressed = compress(
            input,
            fused.cpx_phase.view(),
            ms.num_compressed,
            Some(compressed_reference_idx),
        );
        Ok::<_, &'static str>((fused, compressed))
    };
    let (fused, compressed) = match valid_mask {
        Some(mask) => compute(mask_stack(combined, mask).view())?,
        None => compute(combined)?,
    };
    let mut result = MinistackResult {
        cpx: fused.cpx_phase,
        compressed,
        temp_coh: fused.temporal_coherence,
        average_coherence: fused.average_coherence,
        // CRLB is produced for the full combined stack; keep only the real
        // dates, matching the phase-history concatenation.
        crlb_sigma: fused
            .crlb_sigma
            .map(|sigma| sigma.slice(s![ms.num_compressed.., .., ..]).to_owned()),
        closure_phase: fused.closure_phase,
    };
    if let Some(mask) = valid_mask {
        let validity = looked_validity(Some(mask), mask.dim(), cfg.strides);
        apply_output_validity(&mut result, validity.view());
        mask_native_complex(&mut result.compressed, mask);
    }
    if let Some(interior) = interior {
        interior.blank_products(&mut result);
    }
    Ok(result)
}

fn mask_stack(stack: ArrayView3<Cf64>, valid_mask: ArrayView2<bool>) -> Array3<Cf64> {
    Array3::from_shape_fn(stack.dim(), |(date, row, col)| {
        match valid_mask[(row, col)] {
            true => stack[(date, row, col)],
            false => Cf64::new(f64::NAN, f64::NAN),
        }
    })
}

fn apply_output_validity(result: &mut MinistackResult, valid_mask: ArrayView2<bool>) {
    let invalid_complex = Cf64::new(f64::NAN, f64::NAN);
    for ((row, col), &valid) in valid_mask.indexed_iter() {
        if valid {
            continue;
        }
        result.cpx.slice_mut(s![.., row, col]).fill(invalid_complex);
        result.temp_coh[(row, col)] = f64::NAN;
        if let Some(average) = result.average_coherence.as_mut() {
            average.sum[(row, col)] = 0.0;
            average.count[(row, col)] = 0;
        }
        if let Some(sigma) = result.crlb_sigma.as_mut() {
            sigma.slice_mut(s![.., row, col]).fill(f64::NAN);
        }
        if let Some(closure) = result.closure_phase.as_mut() {
            closure.slice_mut(s![.., row, col]).fill(f64::NAN);
        }
    }
}

fn mask_native_complex(values: &mut Array2<Cf64>, valid_mask: ArrayView2<bool>) {
    ndarray::Zip::from(values)
        .and(valid_mask)
        .for_each(|value, &valid| {
            if !valid {
                *value = Cf64::new(f64::NAN, f64::NAN);
            }
        });
}

/// Right-tail level of the [`ShpMethod::GlrtShape`] shape test: the value
/// Yao, Frery & Balz use (arXiv:2509.12700, Alg. 1) and the #109 research note
/// measured. `shp_alpha` stays the GLRT's level.
const SHP_SHAPE_ALPHA: f64 = 0.05;

/// SHP neighbor mask for one ministack's real acquisitions, or `None` for the
/// full rectangular window ([`ShpMethod::Rect`], which keeps the unmasked
/// covariance kernel and so stays bit-identical to the pre-SHP output).
///
/// [`ShpMethod::Glrt`] compares the `full_stack` statistics (the same for
/// every ministack, as in dolphin); [`ShpMethod::GlrtMinistack`], or a missing
/// `full_stack`, compares this ministack's own. [`ShpMethod::GlrtShape`]
/// refines the whole-stack GLRT mask with the shape test on this ministack's
/// complex acquisitions at [`SHP_SHAPE_ALPHA`].
fn shp_neighbors(
    real: ArrayView3<Cf64>,
    cfg: &SequentialConfig,
    full_stack: Option<&ShpStatistics>,
) -> Option<Array4<bool>> {
    let amplitude = real.mapv(|z| z.norm());
    match cfg.shp_method {
        ShpMethod::Rect => None,
        ShpMethod::Glrt | ShpMethod::GlrtMinistack => {
            glrt_neighbors(amplitude.view(), cfg, full_stack)
        }
        ShpMethod::GlrtShape => {
            let glrt = glrt_neighbors(amplitude.view(), cfg, full_stack)?;
            Some(refine_neighbors_shape(
                real,
                glrt.view(),
                cfg.half_window,
                cfg.strides,
                SHP_SHAPE_ALPHA,
            ))
        }
        ShpMethod::Ks => Some(estimate_neighbors_ks(
            amplitude.view(),
            cfg.half_window,
            cfg.strides,
            cfg.shp_alpha,
            false,
        )),
    }
}

/// GLRT neighbor mask on the `full_stack` statistics, or on this ministack's
/// own amplitudes when there are none.
fn glrt_neighbors(
    amplitude: ArrayView3<f64>,
    cfg: &SequentialConfig,
    full_stack: Option<&ShpStatistics>,
) -> Option<Array4<bool>> {
    let ministack;
    let statistics = match full_stack {
        Some(statistics) => statistics,
        None => {
            ministack = ShpStatistics {
                mean: amplitude.mean_axis(Axis(0))?,
                variance: amplitude.var_axis(Axis(0), 0.0),
                nslc: amplitude.dim().0,
            };
            &ministack
        }
    };
    Some(estimate_neighbors_glrt(
        statistics.mean.view(),
        statistics.variance.view(),
        cfg.half_window,
        statistics.nslc,
        cfg.strides,
        cfg.shp_alpha,
    ))
}

/// Build the fused-pass parameters. `num_looks` is dolphin's conservative
/// `sqrt(half_y · half_x)`; the CRLB reference is the last compressed date
/// (dolphin's `max(first_real_slc_idx − 1, 0)`), which may differ from the
/// output reference. The count is that date's position because [`assemble`]
/// always puts the carried compressed SLCs first (#176).
fn fused_params(ms: MiniStack, cfg: &SequentialConfig, output_reference_idx: usize) -> FusedParams {
    FusedParams {
        use_evd: cfg.use_evd,
        beta: cfg.beta,
        zero_correlation_threshold: cfg.zero_correlation_threshold,
        reference_idx: output_reference_idx,
        compute_crlb: cfg.compute_crlb,
        crlb_reference_idx: ms.num_compressed.saturating_sub(1),
        num_looks: (cfg.half_window.y as f64 * cfg.half_window.x as f64).sqrt(),
        compute_closure: cfg.compute_closure_phase,
        compute_average_coherence: cfg.compute_average_coherence,
        average_coherence_start_idx: ms.num_compressed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On all-finite layers the stitch is a plain mean (prior parity preserved).
    #[test]
    fn stitch_is_plain_mean_when_finite() {
        let layers = [
            Array2::from_elem((1, 2), 0.8),
            Array2::from_elem((1, 2), 0.6),
        ];
        let out = stitch_temp_coh(&layers);
        assert!((out[(0, 0)] - 0.7).abs() < 1e-12);
    }

    /// A pixel masked (NaN) in one ministack averages only the finite ones —
    /// dolphin's `numpy.nanmean`, not a zero-diluted mean. The old `sum/len`
    /// would have poisoned the pixel to NaN (or, with zeros, halved it).
    #[test]
    fn stitch_skips_nan_per_pixel() {
        let mut a = Array2::from_elem((1, 1), 0.9);
        let b = Array2::from_elem((1, 1), f64::NAN);
        let out = stitch_temp_coh(&[a.clone(), b]);
        assert!((out[(0, 0)] - 0.9).abs() < 1e-12, "finite-only mean");

        // All-NaN stays NaN (nanmean of an all-NaN slice).
        a[(0, 0)] = f64::NAN;
        let allnan = stitch_temp_coh(&[a.clone(), a]);
        assert!(allnan[(0, 0)].is_nan(), "all-NaN pixel stays NaN");
    }

    // ---- Issue #165: full-stack GLRT amplitude statistics ----------------------

    const DATES: usize = 12;

    fn glrt_config(shp_method: ShpMethod) -> SequentialConfig {
        SequentialConfig {
            ministack_size: 4,
            max_num_compressed: 10,
            half_window: HalfWindow { y: 1, x: 1 },
            strides: Strides { y: 1, x: 1 },
            use_evd: true,
            beta: 0.0,
            zero_correlation_threshold: 0.0,
            output_reference_idx: None,
            compressed_slc_plan: CompressedSlcPlan::AlwaysFirst,
            compute_crlb: false,
            compute_closure_phase: false,
            compute_average_coherence: false,
            shp_method,
            shp_alpha: 0.001,
        }
    }

    /// Dim left half (amplitude 1), bright right half (6), and the dim column
    /// next to the boundary bright during the first four dates only. Over all
    /// 12 dates that column tests as bright (GLRT statistic 15.7 against dim,
    /// 3.1 against bright; threshold 10.8); over dates 4.. it is dim. Phases
    /// are a fixed pseudo-random hash.
    fn two_population_stack() -> Array3<Cf64> {
        Array3::from_shape_fn((DATES, 6, 6), |(date, row, col)| {
            let bright = col >= 3 || (col == 2 && date < 4);
            let amplitude =
                if bright { 6.0 } else { 1.0 } * (1.0 + 0.05 * f64::from(date as u32 % 2));
            let hash = (date * 7919 + row * 104_729 + col * 1_299_709) % 6283;
            Cf64::from_polar(amplitude, hash as f64 / 1000.0)
        })
    }

    fn cpu() -> ComputeEngine {
        ComputeEngine::new(dolphin_core::config::ComputeBackend::Cpu)
    }

    /// An update continues the date-by-date sums a full run makes, so both hold
    /// the same sums bit for bit, and the statistics are the stack's mean and
    /// population variance.
    #[test]
    fn amplitude_sums_of_an_update_equal_those_of_a_full_run() {
        let stack = two_population_stack();
        let cfg = glrt_config(ShpMethod::Glrt);
        let (_, state) =
            run_sequential_resumable(stack.slice(s![..6, .., ..]), &cfg, &cpu()).unwrap();
        let (_, next) =
            update_sequential(&state, stack.slice(s![6.., .., ..]), &cfg, &cpu()).unwrap();
        let carried = next.amplitude_sums.expect("full-stack GLRT keeps sums");
        let full = AmplitudeSums::extended(None, stack.view());
        assert_eq!(carried.count, DATES);
        assert_eq!(carried.sum, full.sum);
        assert_eq!(carried.sum_of_squares, full.sum_of_squares);

        let amplitude = stack.mapv(|z| z.norm());
        let statistics = full.statistics();
        let mean = amplitude.mean_axis(Axis(0)).unwrap();
        let variance = amplitude.var_axis(Axis(0), 0.0);
        assert_eq!(statistics.nslc, DATES);
        assert!((&statistics.mean - &mean).iter().all(|d| d.abs() < 1e-12));
        assert!((&statistics.variance - &variance)
            .iter()
            .all(|d| d.abs() < 1e-12));

        let ministack = glrt_config(ShpMethod::GlrtMinistack);
        let (_, state) = run_sequential_resumable(stack.view(), &ministack, &cpu()).unwrap();
        assert!(state.amplitude_sums.is_none());
    }

    /// The ministacks an update links (the reopened one and the new one) get
    /// statistics over every date so far, not over the tail or the ministack.
    #[test]
    fn an_update_links_its_tail_with_statistics_over_every_date_so_far() {
        let stack = two_population_stack();
        let cfg = glrt_config(ShpMethod::Glrt);
        let (_, state) =
            run_sequential_resumable(stack.slice(s![..6, .., ..]), &cfg, &cpu()).unwrap();
        let (output, _) =
            update_sequential(&state, stack.slice(s![6.., .., ..]), &cfg, &cpu()).unwrap();

        let tail = stack.slice(s![4.., .., ..]);
        let plans = planner_for(tail.dim().0, &cfg)
            .unwrap()
            .plan_with_offset(cfg.ministack_size, 1)
            .unwrap();
        let linked_with = |statistics: Option<&ShpStatistics>| {
            let d = drive(
                &plans,
                tail,
                &state.sealed_compressed,
                None,
                &PlacedConfig::from(&cfg),
                &cpu(),
                statistics,
                None,
            )
            .unwrap();
            concatenate(Axis(0), &[d.phases[0].view(), d.phases[1].view()]).unwrap()
        };
        let every_date = AmplitudeSums::extended(None, stack.view()).statistics();
        let tail_only = AmplitudeSums::extended(None, tail).statistics();
        let updated = output.cpx_phase.slice(s![4.., .., ..]);
        assert_eq!(updated, linked_with(Some(&every_date)));
        assert_ne!(updated, linked_with(Some(&tail_only)));
        assert_ne!(updated, linked_with(None));
    }

    /// A state made without full-stack sums cannot be continued with them.
    #[test]
    fn update_refuses_a_state_without_the_prior_amplitude_sums() {
        let stack = two_population_stack();
        let ministack = glrt_config(ShpMethod::GlrtMinistack);
        let (_, state) =
            run_sequential_resumable(stack.slice(s![..6, .., ..]), &ministack, &cpu()).unwrap();
        let full_stack = glrt_config(ShpMethod::Glrt);
        let error = update_sequential(&state, stack.slice(s![6.., .., ..]), &full_stack, &cpu())
            .err()
            .expect("update must fail");
        assert!(error.contains("full-stack amplitude statistics"), "{error}");
    }

    /// #176 (dolphin PR #750, v0.42.9). dolphin took the last compressed SLC's
    /// position to be `count − 1` in a date-sorted file list where a compressed
    /// SLC could sort between real ones. Here `assemble` is the only builder of
    /// a combined ministack and it puts the carried compressed SLCs first, so
    /// the position found by scanning (dolphin's fix) equals the count-derived
    /// index the driver uses: for both plans that carry compressed SLCs, with
    /// and without `max_num_compressed` truncation, and on a resumed plan.
    #[test]
    fn compressed_slcs_always_lead_the_combined_ministack() {
        // Real layer `d` holds `d`; the `k`-th compressed SLC holds `-(k + 1)`.
        let layer = |value: f64| Array2::from_elem((1, 1), Cf64::new(value, 0.0));
        let real = Array3::from_shape_fn((11, 1, 1), |(date, _, _)| Cf64::new(date as f64, 0.0));
        let cases = [
            CompressedSlcPlan::AlwaysFirst,
            CompressedSlcPlan::AlwaysFirstLegacy,
            CompressedSlcPlan::FirstPerMinistack,
        ]
        .into_iter()
        .flat_map(|plan| [2, 10].map(|max| (plan, max)))
        .flat_map(|(plan, max)| [0, 3].map(|sealed| (plan, max, sealed)));
        for (plan, max_num_compressed, sealed) in cases {
            let cfg = SequentialConfig {
                ministack_size: 3,
                max_num_compressed,
                compressed_slc_plan: plan,
                ..glrt_config(ShpMethod::Glrt)
            };
            let plans = planner_for(real.dim().0, &cfg)
                .unwrap()
                .plan_with_offset(cfg.ministack_size, sealed)
                .unwrap();
            let mut carry: Vec<_> = (0..sealed).map(|k| layer(-(k as f64 + 1.0))).collect();
            for ms in plans {
                let combined = assemble(&carry, real.view(), ms);
                let values: Vec<f64> = combined.iter().map(|z| z.re).collect();
                let last_compressed = values.iter().rposition(|&value| value < 0.0);
                let first_real = values.iter().position(|&value| value >= 0.0).unwrap();
                let context = format!("{plan:?}, max {max_num_compressed}, block {}", ms.block_id);
                assert_eq!(
                    last_compressed,
                    ms.num_compressed.checked_sub(1),
                    "{context}"
                );
                assert_eq!(first_real, ms.num_compressed, "{context}");

                let newest = carry.len() as f64;
                let expected_compressed =
                    (0..ms.num_compressed).map(|k| -(newest - (ms.num_compressed - 1 - k) as f64));
                let expected_real = (0..ms.num_real).map(|j| (ms.real_start + j) as f64);
                assert_eq!(
                    values,
                    expected_compressed.chain(expected_real).collect::<Vec<_>>(),
                    "{context}"
                );

                let params = fused_params(ms, &cfg, ms.resolved_output_reference_idx().unwrap());
                assert_eq!(params.crlb_reference_idx, last_compressed.unwrap_or(0));
                assert_eq!(params.average_coherence_start_idx, first_real);
                carry.push(layer(-(newest + 1.0)));
            }
        }
    }
}

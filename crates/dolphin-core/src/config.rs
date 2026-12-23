//! Workflow configuration tree, mirroring dolphin's pydantic
//! `DisplacementWorkflow`.
//!
//! Field names and defaults match dolphin so an existing dolphin displacement
//! YAML deserializes unchanged. Unknown fields are ignored (not denied), so the
//! deeply-nested unwrap solver options dolphin emits we don't model (spurt) pass
//! through harmlessly; `snaphu_options`/`tophu_options` are modeled and round-trip.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::types::{HalfWindow, Strides};

/// Runtime disposition of one modeled public workflow-config field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigFieldDisposition {
    /// The workflow reads the field on every applicable run.
    Consumed {
        /// Behavior contract that proves the production reader.
        contract_id: &'static str,
    },
    /// The workflow reads the field only when its documented gate is enabled.
    Conditional {
        /// Behavior contract that proves the gated production reader.
        contract_id: &'static str,
        /// Config predicate under which the field affects runtime behavior.
        gate: &'static str,
    },
    /// The field is modeled only so dolphin YAML can deserialize and round-trip.
    CompatibilityOnly {
        /// Why a non-default value is unsupported.
        reason: &'static str,
    },
}

/// One full YAML path and its audited runtime disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigFieldDispositionEntry {
    /// Full path in serialized workflow YAML.
    pub path: &'static str,
    /// Audited runtime handling for the field.
    pub disposition: ConfigFieldDisposition,
}

/// Named behavior contract referenced by the config-field disposition registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigBehaviorContract {
    /// Stable contract identifier.
    pub id: &'static str,
    /// Production reader whose behavior the contract exercises.
    pub reader: &'static str,
    /// Test target that checks the behavior.
    pub evidence: &'static str,
}

/// Checked behavior-contract catalog for consumed and conditional config fields.
pub const CONFIG_BEHAVIOR_CONTRACTS: &[ConfigBehaviorContract] = &[
    ConfigBehaviorContract {
        id: "CFG-NATIVE-MASK",
        reader: "dolphin-workflows::displacement::restrict_publication_mask",
        evidence: "dolphin-io::quality_mask::tests::native_quality_mask_respects_sensor_codes_and_all_subpixels",
    },
    ConfigBehaviorContract {
        id: "CFG-INPUT-READ",
        reader: "dolphin-workflows::displacement::{source_layouts, read_burst_tile, acquisition_days, finish_displacement, scale_outputs}",
        evidence: "dolphin-workflows::{displacement_contract, nisar_e2e_contract} and displacement nondefault-date-format mapping contract",
    },
    ConfigBehaviorContract {
        id: "CFG-ACQUISITION-SCREEN",
        reader: "dolphin-workflows::{acquisition_screening::screen_inputs, displacement::validate_acquisition_screen}",
        evidence: "dolphin-workflows::acquisition_screening_contract",
    },
    ConfigBehaviorContract {
        id: "CFG-BOUNDS-CROP",
        reader: "dolphin-workflows::{crop::plan_bounds, displacement::{phase_link_tiled, sequential_config, resolve_burst_geo}}",
        evidence: "dolphin-workflows::displacement_contract::bounded_target_trims_after_analysis_at_both_required_strides",
    },
    ConfigBehaviorContract {
        id: "CFG-PHASE-LINK",
        reader: "dolphin-workflows::displacement::{phase_link_tiled, sequential_config, finish_displacement, apply_phase_bias}",
        evidence: "dolphin-workflows::displacement workflow-to-sequential mapping and phase_bias_correction_runs_end_to_end contracts",
    },
    ConfigBehaviorContract {
        id: "CFG-COVARIANCE-OPERATOR",
        reader: "dolphin-workflows::displacement::{sequential_config, run_displacement_with_output_policy}",
        evidence: "dolphin-workflows global covariance operator opt-in and output-policy contracts",
    },
    ConfigBehaviorContract {
        id: "CFG-SHP-WIRING",
        reader: "dolphin-workflows::{displacement::sequential_config, sequential::{shp_neighbors, link_and_compress}}",
        evidence: "dolphin-workflows::displacement workflow-to-sequential mapping contract and shp_wiring_contract",
    },
    ConfigBehaviorContract {
        id: "CFG-LAYOVER-SHADOW",
        reader: "dolphin-workflows::{burst::resolve_layover_shadow_masks, displacement::phase_link_tiled}",
        evidence: "dolphin-workflows::{layover_shadow_mask_contract, multiburst_contract, nrt_incremental_contract, nrt_displacement_contract} and burst/displacement unit contracts",
    },
    ConfigBehaviorContract {
        id: "CFG-IFG-NETWORK",
        reader: "dolphin-workflows::displacement::network",
        evidence: "dolphin-workflows::displacement::tests::workflow_network_options_map_to_network_builder plus dolphin-timeseries::timeseries_contract::networks_match_oracle",
    },
    ConfigBehaviorContract {
        id: "CFG-PS",
        reader: "dolphin-workflows::{displacement::{sequential_config, write_burst_ps_products}, sequential::{drive, link_and_compress}}",
        evidence: "dolphin-workflows::ps_sequential_contract plus dolphin-ps::amplitude_stats_contract",
    },
    ConfigBehaviorContract {
        id: "CFG-UNWRAP-BACKEND",
        reader: "dolphin-workflows::displacement::{unwrap_network, unwrap_backend, native_config, unwrap_config, tophu_config}",
        evidence: "dolphin-workflows::displacement workflow-to-backend mapping contracts plus unwrap_backend_contract and unwrap_parallel_contract",
    },
    ConfigBehaviorContract {
        id: "CFG-UNWRAP-INTERPOLATION",
        reader: "dolphin-workflows::{displacement::{unwrap_network, interpolation_plan}, unwrap_backend::unwrap_phase_correlated_network}",
        evidence: "dolphin-phaselink::interpolation_contract plus dolphin-workflows::unwrap_backend::tests::{interpolation_off_leaves_network_output_unchanged, interpolation_feeds_unwrapper_and_transfers_ambiguities_to_original_phase}",
    },
    ConfigBehaviorContract {
        id: "CFG-UNWRAP-MASK",
        reader: "dolphin-workflows::displacement::{unwrap_network, analysis_correlation, apply_phase_masks}",
        evidence: "dolphin-workflows::displacement::tests::{aligned_mask_crs_mismatch_fails_explicitly, mask_is_not_read_when_zero_where_masked_is_false, terrain_and_enabled_unwrap_masks_zero_linked_phase_before_interferograms}",
    },
    ConfigBehaviorContract {
        id: "CFG-TIMESERIES",
        reader: "dolphin-workflows::displacement::{finish_displacement, sequential_config, invert_time_series, fit_velocity, apply_loop_closure_qc, validate_config}",
        evidence: "dolphin-workflows::{displacement_contract::l2_uncertainty_products_are_opt_in_and_unit_aligned, multiburst_contract} and displacement reference/correlation/loop-closure unit contracts",
    },
    ConfigBehaviorContract {
        id: "CFG-VELOCITY-MODEL",
        reader: "dolphin-workflows::displacement::{sequential_config, velocity_model, fit_velocity}",
        evidence: "dolphin-workflows::displacement velocity-model contracts",
    },
    ConfigBehaviorContract {
        id: "CFG-TEMPORAL-UNCERTAINTY",
        reader: "dolphin-workflows::temporal_covariance_product::write_temporal_covariance_products",
        evidence: "dolphin-workflows::temporal_covariance_product_contract",
    },
    ConfigBehaviorContract {
        id: "CFG-CORRECTIONS",
        reader: "dolphin-workflows::corrections::apply_corrections",
        evidence: "dolphin-workflows::corrections contracts and geometry_provenance_contract",
    },
    ConfigBehaviorContract {
        id: "CFG-OUTPUT-VALIDITY",
        reader: "dolphin-workflows::displacement::{emit_displacement, write_outputs}",
        evidence: "dolphin-workflows::displacement_contract::{groundpulse_output_policy_preserves_arrays_and_emits_only_coherence, distinct_phase_linking_coherence_raster_is_written_when_enabled}",
    },
    ConfigBehaviorContract {
        id: "CFG-POLARIMETRY",
        reader: "dolphin-workflows::displacement::{read_linking_tile, validate_config} and dolphin-workflows::scattering::write_scattering_products",
        evidence: "dolphin-workflows::displacement::polarimetry_contract plus dolphin-phaselink::polarimetric unit contracts",
    },
    ConfigBehaviorContract {
        id: "CFG-COMPUTE-BACKEND",
        reader: "dolphin-workflows::displacement::{configured_compute_backend, run_displacement_with_output_policy, run_displacement_resumable, update_displacement}",
        evidence: "dolphin-workflows::displacement workflow-backend mapping contract plus dolphin-phaselink::engine_contract and dolphin-workflows::gpu_e2e_contract",
    },
];

macro_rules! consumed {
    ($path:literal, $contract_id:literal) => {
        ConfigFieldDispositionEntry {
            path: $path,
            disposition: ConfigFieldDisposition::Consumed {
                contract_id: $contract_id,
            },
        }
    };
}

macro_rules! conditional {
    ($path:literal, $contract_id:literal, $gate:literal) => {
        ConfigFieldDispositionEntry {
            path: $path,
            disposition: ConfigFieldDisposition::Conditional {
                contract_id: $contract_id,
                gate: $gate,
            },
        }
    };
}

macro_rules! compatibility_only {
    ($path:literal, $reason:literal) => {
        ConfigFieldDispositionEntry {
            path: $path,
            disposition: ConfigFieldDisposition::CompatibilityOnly { reason: $reason },
        }
    };
}

macro_rules! require_compatibility_default {
    ($config:ident, $defaults:ident, $($field:ident).+) => {
        ensure_compatibility_default(
            stringify!($($field).+),
            &$config.$($field).+,
            &$defaults.$($field).+,
        )?
    };
}

/// Audited disposition of every public field in the modeled config tree.
///
/// The companion contract exhaustively destructures every config struct without
/// `..`, checks these full YAML paths for exact coverage and uniqueness, and
/// verifies every behavior-contract ID against [`CONFIG_BEHAVIOR_CONTRACTS`].
pub const CONFIG_FIELD_DISPOSITIONS: &[ConfigFieldDispositionEntry] = &[
    consumed!("input_options", "CFG-INPUT-READ"),
    consumed!("cslc_file_list", "CFG-INPUT-READ"),
    consumed!("output_options", "CFG-BOUNDS-CROP"),
    consumed!("ps_options", "CFG-PS"),
    compatibility_only!(
        "amplitude_dispersion_files",
        "persistent-scatterer update inputs are not implemented"
    ),
    compatibility_only!(
        "amplitude_mean_files",
        "persistent-scatterer update inputs are not implemented"
    ),
    conditional!(
        "layover_shadow_mask_files",
        "CFG-LAYOVER-SHADOW",
        "layover_shadow_mask_files is nonempty"
    ),
    consumed!("phase_linking", "CFG-PHASE-LINK"),
    consumed!("interferogram_network", "CFG-IFG-NETWORK"),
    consumed!("unwrap_options", "CFG-UNWRAP-BACKEND"),
    consumed!("timeseries_options", "CFG-TIMESERIES"),
    conditional!(
        "correction_options",
        "CFG-CORRECTIONS",
        "correction_options.is_enabled() or geometry_files is nonempty"
    ),
    conditional!(
        "mask_file",
        "CFG-UNWRAP-MASK",
        "unwrap_options.zero_where_masked and mask_file is set"
    ),
    consumed!("work_directory", "CFG-OUTPUT-VALIDITY"),
    consumed!("worker_settings", "CFG-PHASE-LINK"),
    compatibility_only!("log_file", "the Rust CLI configures logging independently"),
    consumed!("ps_options.enabled", "CFG-PS"),
    conditional!(
        "ps_options.amp_dispersion_threshold",
        "CFG-PS",
        "ps_options.enabled is true"
    ),
    consumed!("polarimetry", "CFG-POLARIMETRY"),
    consumed!("polarimetry.channels", "CFG-POLARIMETRY"),
    conditional!(
        "polarimetry.method",
        "CFG-POLARIMETRY",
        "polarimetry.channels is nonempty"
    ),
    conditional!(
        "polarimetry.max_lag",
        "CFG-POLARIMETRY",
        "polarimetry.channels is nonempty"
    ),
    conditional!(
        "polarimetry.max_iterations",
        "CFG-POLARIMETRY",
        "polarimetry.channels is nonempty and polarimetry.method is esm"
    ),
    consumed!("polarimetry.write_scattering_products", "CFG-POLARIMETRY"),
    consumed!("phase_linking.ministack_size", "CFG-PHASE-LINK"),
    consumed!("phase_linking.max_num_compressed", "CFG-PHASE-LINK"),
    consumed!("phase_linking.output_reference_idx", "CFG-PHASE-LINK"),
    consumed!("phase_linking.half_window", "CFG-PHASE-LINK"),
    consumed!("phase_linking.use_evd", "CFG-PHASE-LINK"),
    consumed!("phase_linking.beta", "CFG-PHASE-LINK"),
    consumed!("phase_linking.zero_correlation_threshold", "CFG-PHASE-LINK"),
    consumed!("phase_linking.shp_method", "CFG-SHP-WIRING"),
    consumed!("phase_linking.shp_alpha", "CFG-SHP-WIRING"),
    conditional!(
        "phase_linking.mask_input_ps",
        "CFG-PS",
        "ps_options.enabled is true"
    ),
    compatibility_only!(
        "phase_linking.baseline_lag",
        "sequential phase linking does not implement StBAS lag filtering"
    ),
    consumed!("phase_linking.compressed_slc_plan", "CFG-PHASE-LINK"),
    conditional!(
        "phase_linking.empirical_source_factor",
        "CFG-COVARIANCE-OPERATOR",
        "phase_linking.write_covariance_operator is true"
    ),
    conditional!(
        "phase_linking.empirical_source_factor.half_window",
        "CFG-COVARIANCE-OPERATOR",
        "phase_linking.write_covariance_operator is true"
    ),
    conditional!(
        "phase_linking.empirical_source_factor.shrinkage_alpha",
        "CFG-COVARIANCE-OPERATOR",
        "phase_linking.write_covariance_operator is true"
    ),
    conditional!(
        "phase_linking.empirical_source_factor.relative_diagonal_floor",
        "CFG-COVARIANCE-OPERATOR",
        "phase_linking.write_covariance_operator is true"
    ),
    conditional!(
        "phase_linking.write_covariance_operator",
        "CFG-COVARIANCE-OPERATOR",
        "phase_linking.write_covariance_operator is true"
    ),
    conditional!(
        "phase_linking.write_crlb",
        "CFG-PHASE-LINK",
        "phase_linking.write_crlb is true"
    ),
    conditional!(
        "phase_linking.write_closure_phase",
        "CFG-PHASE-LINK",
        "phase_linking.write_closure_phase is true"
    ),
    conditional!(
        "phase_linking.calc_average_coh",
        "CFG-PHASE-LINK",
        "phase_linking.calc_average_coh is true"
    ),
    conditional!(
        "phase_linking.write_phase_similarity",
        "CFG-PHASE-LINK",
        "phase_linking.write_phase_similarity is true"
    ),
    conditional!(
        "phase_linking.phase_similarity_search_radius",
        "CFG-PHASE-LINK",
        "phase_linking.write_phase_similarity is true"
    ),
    conditional!(
        "phase_linking.correct_phase_bias",
        "CFG-PHASE-LINK",
        "phase_linking.correct_phase_bias is true"
    ),
    conditional!(
        "interferogram_network.reference_idx",
        "CFG-IFG-NETWORK",
        "interferogram_network.reference_idx is set"
    ),
    conditional!(
        "interferogram_network.max_bandwidth",
        "CFG-IFG-NETWORK",
        "interferogram_network.max_bandwidth is set"
    ),
    conditional!(
        "interferogram_network.max_temporal_baseline",
        "CFG-IFG-NETWORK",
        "interferogram_network.max_temporal_baseline is set"
    ),
    conditional!(
        "interferogram_network.indexes",
        "CFG-IFG-NETWORK",
        "interferogram_network.indexes is set"
    ),
    compatibility_only!(
        "interferogram_network.compressed_reference_anchor",
        "compressed SLC files are never interferogram-network inputs; list the anchor pair in interferogram_network.indexes"
    ),
    compatibility_only!(
        "timeseries_options.run_inversion",
        "the Rust workflow always runs timeseries inversion"
    ),
    consumed!("timeseries_options.method", "CFG-TIMESERIES"),
    conditional!(
        "timeseries_options.reference_point",
        "CFG-TIMESERIES",
        "timeseries_options.reference_point is set"
    ),
    compatibility_only!(
        "timeseries_options.run_velocity",
        "the Rust workflow always estimates velocity"
    ),
    compatibility_only!(
        "timeseries_options.apply_mask_to_timeseries",
        "the Rust workflow always propagates its validity mask"
    ),
    consumed!("timeseries_options.correlation_threshold", "CFG-TIMESERIES"),
    conditional!(
        "timeseries_options.reference_selection",
        "CFG-TIMESERIES",
        "timeseries_options.reference_point is unset"
    ),
    conditional!(
        "timeseries_options.reference_coherence_floor",
        "CFG-TIMESERIES",
        "timeseries_options.reference_selection is coherent_support and reference_point is unset"
    ),
    compatibility_only!(
        "timeseries_options.block_shape",
        "timeseries inversion is not configured through block scheduling"
    ),
    compatibility_only!(
        "timeseries_options.num_parallel_blocks",
        "timeseries inversion is not configured through block scheduling"
    ),
    conditional!(
        "timeseries_options.use_coherence_weights",
        "CFG-TIMESERIES",
        "timeseries_options.use_coherence_weights is true"
    ),
    conditional!(
        "timeseries_options.write_posterior_uncertainty",
        "CFG-TIMESERIES",
        "timeseries_options.method is l2 and write_posterior_uncertainty is true"
    ),
    conditional!(
        "timeseries_options.write_velocity_uncertainty",
        "CFG-VELOCITY-MODEL",
        "timeseries_options.write_velocity_uncertainty is true"
    ),
    conditional!(
        "timeseries_options.temporal_uncertainty",
        "CFG-TEMPORAL-UNCERTAINTY",
        "timeseries_options.temporal_uncertainty.method is reml_covariance_parameter_adjusted_scalar"
    ),
    compatibility_only!(
        "timeseries_options.correct_velocity_temporal_correlation",
        "the scalar effective-sample-size multiplier is retained only for YAML compatibility; it is not a valid inferential slope correction"
    ),
    conditional!(
        "timeseries_options.velocity_seasonal",
        "CFG-VELOCITY-MODEL",
        "timeseries_options.velocity_seasonal is true"
    ),
    conditional!(
        "timeseries_options.velocity_step_dates",
        "CFG-VELOCITY-MODEL",
        "timeseries_options.velocity_step_dates is nonempty"
    ),
    conditional!(
        "timeseries_options.velocity_relaxation",
        "CFG-VELOCITY-MODEL",
        "timeseries_options.velocity_relaxation is nonempty"
    ),
    conditional!(
        "timeseries_options.estimate_dem_error",
        "CFG-VELOCITY-MODEL",
        "timeseries_options.estimate_dem_error is true"
    ),
    conditional!(
        "timeseries_options.mask_unwrap_loop_errors",
        "CFG-TIMESERIES",
        "timeseries_options.mask_unwrap_loop_errors is true"
    ),
    conditional!(
        "timeseries_options.correct_unwrap_loop_errors",
        "CFG-TIMESERIES",
        "timeseries_options.correct_unwrap_loop_errors is true"
    ),
    conditional!(
        "timeseries_options.write_cycle_step_diagnostics",
        "CFG-TIMESERIES",
        "timeseries_options.write_cycle_step_diagnostics is true"
    ),
    conditional!(
        "unwrap_options.snaphu_options.ntiles",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is native or snaphu"
    ),
    conditional!(
        "unwrap_options.snaphu_options.tile_overlap",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is snaphu"
    ),
    conditional!(
        "unwrap_options.snaphu_options.n_parallel_tiles",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is snaphu"
    ),
    conditional!(
        "unwrap_options.snaphu_options.init_method",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is snaphu; native requires the pinned default"
    ),
    conditional!(
        "unwrap_options.snaphu_options.cost",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is snaphu; native accepts only smooth"
    ),
    compatibility_only!(
        "unwrap_options.snaphu_options.single_tile_reoptimize",
        "the SNAPHU wrapper has no post-tile re-optimization pass"
    ),
    conditional!(
        "unwrap_options.snaphu_options.auto_tile",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is snaphu"
    ),
    conditional!(
        "unwrap_options.tophu_options.ntiles",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is tophu"
    ),
    conditional!(
        "unwrap_options.tophu_options.downsample_factor",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is tophu"
    ),
    conditional!(
        "unwrap_options.tophu_options.init_method",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is tophu"
    ),
    conditional!(
        "unwrap_options.tophu_options.cost",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is tophu"
    ),
    compatibility_only!(
        "unwrap_options.preprocess_options.alpha",
        "pre-unwrap Goldstein filtering is not implemented"
    ),
    conditional!(
        "unwrap_options.preprocess_options.max_radius",
        "CFG-UNWRAP-INTERPOLATION",
        "unwrap_options.run_interpolation is true"
    ),
    conditional!(
        "unwrap_options.preprocess_options.interpolation_cor_threshold",
        "CFG-UNWRAP-INTERPOLATION",
        "unwrap_options.run_interpolation is true"
    ),
    conditional!(
        "unwrap_options.preprocess_options.interpolation_similarity_threshold",
        "CFG-UNWRAP-INTERPOLATION",
        "unwrap_options.run_interpolation is true"
    ),
    compatibility_only!(
        "unwrap_options.preprocess_options.zero_correlation_where_interpolating",
        "dolphin v0.42-only option; the pinned v0.35.0 interpolation keeps the unwrapper's correlation"
    ),
    compatibility_only!(
        "unwrap_options.run_unwrap",
        "the Rust workflow always unwraps its interferogram network"
    ),
    compatibility_only!(
        "unwrap_options.run_goldstein",
        "pre-unwrap Goldstein filtering is not implemented"
    ),
    conditional!(
        "unwrap_options.run_interpolation",
        "CFG-UNWRAP-INTERPOLATION",
        "unwrap_options.run_interpolation is true"
    ),
    consumed!("unwrap_options.unwrap_method", "CFG-UNWRAP-BACKEND"),
    consumed!("unwrap_options.n_parallel_jobs", "CFG-UNWRAP-BACKEND"),
    conditional!(
        "unwrap_options.zero_where_masked",
        "CFG-UNWRAP-MASK",
        "unwrap_options.zero_where_masked is true and mask_file is set"
    ),
    conditional!(
        "unwrap_options.preprocess_options",
        "CFG-UNWRAP-INTERPOLATION",
        "unwrap_options.run_interpolation is true"
    ),
    conditional!(
        "unwrap_options.snaphu_options",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is native or snaphu"
    ),
    conditional!(
        "unwrap_options.tophu_options",
        "CFG-UNWRAP-BACKEND",
        "unwrap_method is tophu"
    ),
    conditional!("input_options.acquisition_metadata", "CFG-INPUT-READ", "verified acquisition metadata is supplied"),
    conditional!("input_options.apply_native_input_masks", "CFG-NATIVE-MASK", "input_options.apply_native_input_masks is true"),
    consumed!("correction_options.acquisition_utc", "CFG-CORRECTIONS"),
    conditional!("correction_options.nisar_geometry_group", "CFG-CORRECTIONS", "NISAR geometry is supplied"),
    conditional!("correction_options.nisar_ellipsoidal_dem_file", "CFG-CORRECTIONS", "NISAR geometry is supplied"),
    consumed!("input_options.input_type", "CFG-INPUT-READ"),
    consumed!("input_options.subdataset", "CFG-INPUT-READ"),
    consumed!("input_options.cslc_date_fmt", "CFG-INPUT-READ"),
    consumed!("input_options.wavelength", "CFG-INPUT-READ"),
    conditional!(
        "input_options.screen_incoherent_acquisitions",
        "CFG-ACQUISITION-SCREEN",
        "input_options.screen_incoherent_acquisitions is true"
    ),
    conditional!(
        "correction_options.ionosphere_files",
        "CFG-CORRECTIONS",
        "correction_options.ionosphere_files is nonempty"
    ),
    conditional!(
        "correction_options.troposphere_files",
        "CFG-CORRECTIONS",
        "correction_options.troposphere_files is nonempty"
    ),
    conditional!("correction_options.troposphere_epochs", "CFG-CORRECTIONS", "timed TROPO inputs are supplied"),
    conditional!(
        "correction_options.geometry_files",
        "CFG-CORRECTIONS",
        "correction_options.geometry_files is nonempty"
    ),
    conditional!(
        "correction_options.dem_file",
        "CFG-CORRECTIONS",
        "troposphere_files is nonempty and dem_file is set"
    ),
    conditional!(
        "correction_options.incidence_angle_deg",
        "CFG-CORRECTIONS",
        "ionosphere_files or troposphere_files is nonempty and geometry_files is empty"
    ),
    conditional!(
        "correction_options.troposphere_variable",
        "CFG-CORRECTIONS",
        "correction_options.troposphere_files is nonempty"
    ),
    conditional!(
        "correction_options.solid_earth_tide",
        "CFG-CORRECTIONS",
        "correction_options.solid_earth_tide is true"
    ),
    conditional!(
        "correction_options.max_outside_static_fraction",
        "CFG-CORRECTIONS",
        "correction_options.geometry_files is nonempty"
    ),
    conditional!(
        "correction_options.plate_motion_model",
        "CFG-CORRECTIONS",
        "correction_options.plate_motion_model is set"
    ),
    conditional!(
        "correction_options.nonlinear_ramp",
        "CFG-CORRECTIONS",
        "correction_options.nonlinear_ramp is true"
    ),
    conditional!(
        "correction_options.split_spectrum_ionosphere",
        "CFG-CORRECTIONS",
        "correction_options.split_spectrum_ionosphere is set"
    ),
    conditional!(
        "correction_options.dem_product",
        "CFG-CORRECTIONS",
        "correction_options.dem_product is set"
    ),
    consumed!("output_options.strides", "CFG-BOUNDS-CROP"),
    conditional!(
        "output_options.epsg",
        "CFG-BOUNDS-CROP",
        "output_options.bounds and output_options.epsg are set"
    ),
    conditional!(
        "output_options.bounds",
        "CFG-BOUNDS-CROP",
        "output_options.bounds is set"
    ),
    conditional!(
        "output_options.bounds_epsg",
        "CFG-BOUNDS-CROP",
        "output_options.bounds is set"
    ),
    conditional!(
        "output_options.min_reference_component_fraction",
        "CFG-BOUNDS-CROP",
        "output_options.bounds and output_options.min_reference_component_fraction are set"
    ),
    compatibility_only!(
        "output_options.add_overviews",
        "the COG writer controls overview generation"
    ),
    compatibility_only!(
        "output_options.overview_levels",
        "the COG writer controls overview generation"
    ),
    compatibility_only!(
        "worker_settings.gpu_enabled",
        "worker_settings.compute_backend supersedes this dolphin field"
    ),
    consumed!("worker_settings.compute_backend", "CFG-COMPUTE-BACKEND"),
    compatibility_only!(
        "worker_settings.threads_per_worker",
        "the Rust workflow does not set a per-worker thread environment"
    ),
    compatibility_only!(
        "worker_settings.n_parallel_bursts",
        "the Rust workflow does not schedule bursts through this field"
    ),
    consumed!("worker_settings.block_shape", "CFG-PHASE-LINK"),
];

fn ensure_compatibility_default<T>(path: &str, actual: &T, default: &T) -> Result<()>
where
    T: PartialEq + std::fmt::Debug,
{
    if actual == default {
        return Ok(());
    }
    Err(CoreError::InvalidConfig(format!(
        "{path} is modeled only for dolphin YAML compatibility and is not supported; expected the default {default:?}, got {actual:?}"
    )))
}

fn ensure_supported_choice(path: &str, actual: &str, allowed: &[&str]) -> Result<()> {
    if allowed.contains(&actual) {
        return Ok(());
    }
    Err(CoreError::InvalidConfig(format!(
        "{path} has unsupported value {actual:?}; expected one of {allowed:?}"
    )))
}

/// SHP-selection statistical test. dolphin `ShpMethod`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ShpMethod {
    /// Generalized likelihood ratio test on amplitude statistics of the whole
    /// stack: the mean and variance of every real acquisition in the run, with
    /// `nslc` the run's date count, the same for every ministack. This is what
    /// dolphin does (one mean/dispersion pair computed before the sequential
    /// pass). An incremental update uses every date the series has seen for the
    /// ministacks it links and leaves sealed ministacks as they were, so an
    /// update is not bit-identical to a full rerun (which would reselect the
    /// sealed ministacks' neighbours).
    #[default]
    Glrt,
    /// The same test on each ministack's own real acquisitions: dolphinRust's
    /// GLRT before issue #165, and not a dolphin value. Fewer samples per test,
    /// so more neighbours are accepted; an incremental update stays
    /// bit-identical to a full rerun.
    GlrtMinistack,
    /// [`ShpMethod::Glrt`], then each neighbour is kept only if its normalised
    /// complex time series in the ministack fits the complex angular central
    /// Gaussian shape of the selected set (Yao, Frery & Balz,
    /// arXiv:2509.12700; issue #109). Rejects neighbours with matching
    /// amplitude statistics but different coherence or phase history. Not a
    /// dolphin value; opt-in.
    GlrtShape,
    /// Kolmogorov-Smirnov two-sample test.
    Ks,
    /// No SHP search; use the full rectangular window.
    Rect,
}

/// Compressed-SLC carry-forward plan. dolphin `CompressedSlcPlan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CompressedSlcPlan {
    /// Every compressed SLC carries the phase of the first date of the first
    /// ministack. Each ministack is phase-linked and compressed against the
    /// newest carried compressed SLC, `max(0, num_compressed - 1)` (dolphin
    /// >= v0.39, PR #588; issue #192).
    #[default]
    AlwaysFirst,
    /// [`Self::AlwaysFirst`] as dolphin < v0.39 ran it, and dolphinRust before
    /// issue #192: every ministack is phase-linked and compressed against the
    /// configured output index, the oldest carried compressed SLC by default.
    /// Not a dolphin plan name. Kept so a series or covariance artifact produced
    /// under the old rule can be reproduced and continued; from the third
    /// ministack on it is the noisier of the two wherever coherence decays
    /// without a floor.
    AlwaysFirstLegacy,
    /// Reference the first date of each ministack.
    FirstPerMinistack,
    /// Reference the last date of each ministack.
    LastPerMinistack,
}

/// Phase-unwrapping backend. dolphin `UnwrapMethod`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UnwrapMethod {
    /// SNAPHU statistical-cost network-flow unwrapper. Selectable fallback; the
    /// default is [`UnwrapMethod::Native`], which matches SNAPHU per-component to
    /// <=0.5% but unwraps in-process with lower subprocess and scratch-I/O
    /// overhead.
    Snaphu,
    /// tophu multi-scale driver over the SNAPHU per-tile solver (coarse init →
    /// overlapping tiled SNAPHU → 2π-reconciled merge). dolphin reserves its
    /// `multiscale_unwrap` for the ICU/PHASS solvers; dolphinRust exposes it as a
    /// first-class method driving SNAPHU, the solver we ship. Configured by
    /// [`TophuOptions`].
    Tophu,
    /// ISCE ICU (residue-cut) unwrapper.
    Icu,
    /// ISCE PHASS unwrapper.
    Phass,
    /// spurt 3D temporal/spatial unwrapper.
    Spurt,
    /// Whirlwind in-process minimum-cost-flow unwrapper (`whirlwind-core`,
    /// linear Carballo costs, SNAPHU-style connected components). Opt-in; matched
    /// SNAPHU to <=0.5% per component on every MMX1 interferogram (#169).
    Whirlwind,
    /// Clean-room in-process native unwrapper (Costantini MCF via network
    /// simplex, no SNAPHU subprocess) — **the default**. Auto-tiling keeps a
    /// 64-pixel core floor, which holds the <=0.5% SNAPHU-parity contract on the
    /// MMX1 live common frame while remaining faster there. Explicit
    /// `unwrap_options.snaphu_options.ntiles` overrides auto-tiling; per-frame
    /// thread count (`n_parallel_jobs`/the rayon pool) is the latency/throughput
    /// dial. Set `unwrap_method: snaphu` to fall back.
    #[default]
    Native,
}

/// Timeseries inversion norm. dolphin `TimeseriesOptions.method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TimeseriesMethod {
    /// L1 (least-absolute-deviations) norm.
    #[default]
    L1,
    /// L2 (least-squares) norm.
    L2,
}

/// Rule for the automatic spatial reference pixel, used when
/// `timeseries_options.reference_point` is unset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceSelectionMethod {
    /// dolphin v0.42 `timeseries.py:select_reference_point`, as dolphin's
    /// displacement workflow calls it: temporal coherence above 0.95 inside the
    /// largest region of the unwrap-component intersection; the pixel nearest the
    /// centre of mass of the largest 8-connected candidate region, else the
    /// temporal-coherence maximum.
    #[default]
    Dolphin,
    /// The original dolphinRust rule: largest 4-connected region with temporal
    /// coherence above `correlation_threshold`, pixel nearest its
    /// coherence-weighted centroid. No high-coherence floor, so on a frame of
    /// middling coherence it can land on decorrelated ground.
    LargestComponentCentroid,
    /// dolphin v0.42's candidate rule: temporal coherence above
    /// `reference_coherence_floor`, valid on every date, inside the largest joint
    /// unwrap component; the largest 8-connected region of those, ranked by
    /// neighbourhood coherence. Falls back to `largest_component_centroid` when
    /// no pixel qualifies, and records that it did.
    CoherentSupport,
}

/// Persistent-scatterer selection. dolphin `PsOptions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PsOptions {
    /// Run persistent-scatterer selection and fill during phase linking. **Off
    /// by default**, unlike dolphin, which always runs it: enabling it changes
    /// the linked phase and temporal coherence of PS cells. Forward divergence.
    /// Not yet available with `phase_linking.write_covariance_operator`.
    pub enabled: bool,
    /// Amplitude dispersion below which a pixel is PS (read when `enabled`).
    pub amp_dispersion_threshold: f64,
}

impl Default for PsOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            amp_dispersion_threshold: 0.25,
        }
    }
}

/// Phase-linking (covariance + EMI/EVD) options. dolphin `PhaseLinkingOptions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhaseLinkingOptions {
    /// Size of the ministack for the sequential estimator.
    pub ministack_size: usize,
    /// Maximum number of compressed images to use in the sequential estimator.
    pub max_num_compressed: usize,
    /// Index of the input SLC to reference for phase-linked interferograms after EVD/EMI.
    /// Unset selects the plan's default: the newest carried compressed SLC under
    /// `always_first`, index 0 under the other plans. Any set value, 0
    /// included, is that index of each combined ministack, as dolphin v0.42.9
    /// passes the option to `MiniStackPlanner` (`wrapped_phase.py:240`,
    /// `stack.py:580-582`).
    pub output_reference_idx: Option<usize>,
    /// Half-window size for multilooking during phase linking.
    pub half_window: HalfWindow,
    /// Use EVD on the coherence instead of the EMI algorithm.
    pub use_evd: bool,
    /// Beta regularization parameter for correlation-matrix inversion; 0 is none.
    pub beta: f64,
    /// Snap coherence-matrix correlation values below this threshold to 0.
    pub zero_correlation_threshold: f64,
    /// Statistical test used to find SHPs during phase linking.
    pub shp_method: ShpMethod,
    /// Significance level (false-alarm probability) for the SHP test.
    pub shp_alpha: f64,
    /// Leave PS pixels out of covariance estimation so their bright amplitude
    /// does not dominate neighbouring estimates. Requires `ps_options.enabled`.
    pub mask_input_ps: bool,
    /// Dolphin YAML compatibility only; non-default values are rejected because
    /// sequential phase linking does not implement StBAS lag filtering.
    pub baseline_lag: Option<i64>,
    /// Plan for which date each ministack's compressed SLC references.
    pub compressed_slc_plan: CompressedSlcPlan,
    /// Frozen empirical proper-complex model used to resolve primitive source factors.
    pub empirical_source_factor: EmpiricalSourceFactorOptions,
    /// Persist the source-keyed sequential covariance replay operator. Off by
    /// default and disconnected from downstream inference.
    pub write_covariance_operator: bool,
    /// Write the Cramer-Rao lower bound raster.
    pub write_crlb: bool,
    /// Write the closure-phase raster.
    pub write_closure_phase: bool,
    /// Calculate average coherence magnitude per SLC date (dolphin
    /// `calc_average_coh`) and emit the distinct phase-linking-coherence raster.
    pub calc_average_coh: bool,
    /// Compute the spatial phase-similarity quality raster (Wang et al. 2022
    /// eq. 5, dolphin `similarity.median_similarity`) from the stitched linked
    /// phase and emit `phase_similarity.tif`. Off by default.
    pub write_phase_similarity: bool,
    /// Neighbourhood radius in pixels for [`Self::write_phase_similarity`],
    /// matching dolphin's `create_similarities` default.
    pub phase_similarity_search_radius: usize,
    /// Apply the phase-bias / non-closure correction (Michaelides et al. 2022) to
    /// the linked-phase series before the interferogram network. **Off by default**
    /// (this leads Python dolphin, which has no such correction; enabling it changes
    /// the output). Forces closure-phase computation when on. Forward divergence.
    pub correct_phase_bias: bool,
}

impl Default for PhaseLinkingOptions {
    fn default() -> Self {
        Self {
            ministack_size: 15,
            max_num_compressed: 10,
            output_reference_idx: None,
            half_window: HalfWindow::default(),
            use_evd: false,
            beta: 0.0,
            zero_correlation_threshold: 0.0,
            shp_method: ShpMethod::default(),
            shp_alpha: 0.001,
            mask_input_ps: false,
            baseline_lag: None,
            compressed_slc_plan: CompressedSlcPlan::default(),
            empirical_source_factor: EmpiricalSourceFactorOptions::default(),
            write_covariance_operator: false,
            write_crlb: true,
            write_closure_phase: false,
            calc_average_coh: false,
            write_phase_similarity: false,
            phase_similarity_search_radius: 7,
            correct_phase_bias: false,
        }
    }
}

/// Frozen source-centered empirical proper-complex factor configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EmpiricalSourceFactorOptions {
    /// Half-window of the canonical native support used for every source.
    pub half_window: HalfWindow,
    /// Shrinkage weight toward the empirical covariance diagonal.
    pub shrinkage_alpha: f64,
    /// Minimum component/pivot scale relative to the mean positive diagonal.
    pub relative_diagonal_floor: f64,
}

impl Default for EmpiricalSourceFactorOptions {
    fn default() -> Self {
        Self {
            half_window: HalfWindow { y: 7, x: 14 },
            shrinkage_alpha: 0.1,
            relative_diagonal_floor: 1e-8,
        }
    }
}

/// Interferogram-network construction. dolphin `InterferogramNetwork`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct InterferogramNetwork {
    /// Single-reference network: index of the reference image.
    pub reference_idx: Option<usize>,
    /// Max `n` to form the nearest-`n` interferograms by index.
    pub max_bandwidth: Option<usize>,
    /// Maximum temporal baseline of interferograms.
    pub max_temporal_baseline: Option<f64>,
    /// Manual-index network: list of (ref_idx, sec_idx) interferograms to form.
    pub indexes: Option<Vec<(usize, usize)>>,
    /// Dolphin YAML compatibility only (dolphin v0.43.0, PR #744); must remain
    /// `false`. dolphin uses it to add one interferogram from a compressed SLC
    /// input's reference epoch when manual `indexes` address only real dates.
    /// The Rust network is built over every acquisition date and never takes
    /// compressed SLC files as inputs, so that edge is one `indexes` entry.
    pub compressed_reference_anchor: bool,
}

/// Timeseries inversion + velocity. dolphin `TimeseriesOptions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TimeseriesOptions {
    /// Dolphin YAML compatibility only; must remain `true` because the Rust
    /// workflow always runs timeseries inversion.
    pub run_inversion: bool,
    /// Norm to use during timeseries inversion.
    pub method: TimeseriesMethod,
    /// Reference point (row, col); auto-selected if not provided.
    pub reference_point: Option<(usize, usize)>,
    /// Dolphin YAML compatibility only; must remain `true` because the Rust
    /// workflow always estimates velocity.
    pub run_velocity: bool,
    /// Dolphin YAML compatibility only; must remain `true` because the Rust
    /// workflow always propagates its validity mask.
    pub apply_mask_to_timeseries: bool,
    /// Pixels with correlation below this value are masked out.
    pub correlation_threshold: f64,
    /// Automatic reference-pixel rule when `reference_point` is unset.
    pub reference_selection: ReferenceSelectionMethod,
    /// Temporal-coherence floor (strict `>`) for `coherent_support` reference
    /// candidates. dolphin hard-codes 0.95; 0.85 is the point where engine/OPERA
    /// agreement saturates on Fresno T137 (r 0.90 at 0.85-0.95 vs 0.94 at >=0.95,
    /// 0.76 at 0.70-0.85) while keeping a candidate pool about five times larger.
    pub reference_coherence_floor: f64,
    /// Dolphin YAML compatibility only; non-default block scheduling is rejected.
    pub block_shape: (usize, usize),
    /// Dolphin YAML compatibility only; non-default block scheduling is rejected.
    pub num_parallel_blocks: usize,
    /// Use stitched CRLB-derived quality weights for the L2 SBAS interferogram
    /// inversion. It does **not** reach the velocity fit (issue #123): the
    /// sequential CRLB cube omits cross-date and compressed-reference covariance,
    /// and a single-reference network is exactly determined, so those weights
    /// carry no empirical scale for a rate.
    pub use_coherence_weights: bool,
    /// Emit the diagonal-IFG L2 covariance approximation and network misclosure
    /// products. Redundant interferograms share acquisitions, so network residual
    /// DOF is algebraic diagnostics rather than independent empirical evidence.
    pub write_posterior_uncertainty: bool,
    /// Emit the independent-residual conditional slope standard error and raw
    /// temporal-fit diagnostics from the final corrected, spatially referenced
    /// displacement series. This is not total or field-calibrated uncertainty.
    /// It gates those output layers only — the velocity point estimate is the
    /// same post-gauge unit-precision fit either way (issue #123).
    pub write_velocity_uncertainty: bool,
    /// Synthetic-validated temporal-covariance inference. Disabled by default
    /// and fail-closed unless every immutable #54/#53 evidence artifact matches.
    pub temporal_uncertainty: TemporalUncertaintyOptions,
    /// Deprecated YAML compatibility field. A scalar effective-sample-size
    /// multiplier is not a valid slope-variance correction for an irregular,
    /// heteroskedastic series, so non-default values are rejected.
    pub correct_velocity_temporal_correlation: bool,
    /// Fit an annual sinusoid (period 365.25 d) jointly with the linear rate, so
    /// a real seasonal cycle (groundwater, thermal) is reported as an amplitude
    /// and phase instead of leaking into the rate. **Forward divergence from
    /// dolphin, opt-in and off by default** — dolphin's `velocity.py` is
    /// linear-only, and with this false the velocity fit is the untouched
    /// degree-1 one. Emits `velocity_seasonal_amplitude.tif` and
    /// `velocity_seasonal_phase_days.tif`.
    pub velocity_seasonal: bool,
    /// Acquisition dates (`YYYY-MM-DD`) at which to fit a Heaviside step jointly
    /// with the linear rate — a co-seismic offset, an instrument change, a known
    /// anthropogenic event. Each date adds one basis column and emits
    /// `velocity_step_NN.tif` in list order. The epoch is an **input**, never
    /// detected from the data: a step whose timing is fitted is a different
    /// (nonlinear) estimator with its own failure modes. Empty by default.
    pub velocity_step_dates: Vec<String>,
    /// Exponential relaxation terms `A·(1 − exp(−(t − t₀)/τ))` fitted jointly with
    /// the linear rate after a supplied onset — post-seismic relaxation, aquifer
    /// recovery. Each entry adds one basis column and emits
    /// `velocity_relaxation_NN.tif` (the asymptotic amplitude `A`) in list order.
    /// Onset and time constant are **inputs**, never fitted: jointly estimating
    /// them is a nonlinear problem out of scope here (issue #102). Empty by default.
    pub velocity_relaxation: Vec<VelocityRelaxation>,
    /// Fit a per-pixel residual DEM error jointly with the velocity (Fattahi &
    /// Amelung 2013): one basis column `B⊥(t) / (R sin θ)`, the frame-centre
    /// perpendicular baseline to acquisition 0 over slant range times the sine of
    /// the look-side incidence, derived from the CSLC orbits. Emits
    /// `dem_error.tif` (metres, relative to the reference point's own height
    /// error, like the displacement it is fitted from; `B⊥` and `R sin θ` are
    /// burst-centre values, so the height scale is up to about ±10% off at the
    /// burst's range edges). Needs OPERA CSLC orbit metadata and
    /// `input_options.wavelength`. dolphinRust-only; off by default.
    pub estimate_dem_error: bool,
    /// Close every triangle in the **unwrapped** interferogram network before the
    /// SBAS solve and blank pixels whose loops miss closure by more than half a
    /// cycle — a 2π unwrap error, which the wrapped closure-phase layer cannot
    /// see (`.arg()` maps a whole cycle to zero). Forward divergence from
    /// dolphin, **off by default**. A no-op on a single-reference network, which
    /// has no loops; needs `interferogram_network.max_bandwidth` or
    /// `max_temporal_baseline`. Emits `loop_closure_bad_count.tif` and
    /// `loop_closure_worst_cycles.tif`. See issue #24.
    pub mask_unwrap_loop_errors: bool,
    /// Before the loop-closure gate, solve each pixel for the integer `2π`
    /// cycles that close every loop with the smallest total change (Yunjun et
    /// al. 2019, MintPy's `unwrap_error_phase_closure`) and add them back, so a
    /// pixel with a repairable unwrap error is corrected instead of masked. A
    /// pixel is corrected only when that minimal correction is unique; ties,
    /// unevaluable loops and non-integer misclosures are left alone, and the
    /// gate then runs on the corrected stack as QC exactly as before. Requires
    /// `mask_unwrap_loop_errors` and a bandwidth or temporal-baseline network.
    /// Forward divergence from dolphin, **off by default**. Emits
    /// `loop_closure_correction_status.tif` and
    /// `loop_closure_corrected_count.tif`. See issue #142.
    pub correct_unwrap_loop_errors: bool,
    /// Write the per-date phase-step diagnostic rasters computed on the inverted
    /// series before corrections and the spatial reference: one
    /// `junction_step_cycles_NN.tif` per ministack boundary (each pixel's step
    /// across the boundary minus its connected component's median, in cycles).
    /// The frame statistics behind them are always recorded in
    /// `geometry_provenance.json` (`ministack_junctions`); this flag gates the
    /// rasters only. **Off by default.**
    pub write_cycle_step_diagnostics: bool,
}

impl Default for TimeseriesOptions {
    fn default() -> Self {
        Self {
            run_inversion: true,
            method: TimeseriesMethod::default(),
            reference_point: None,
            run_velocity: true,
            apply_mask_to_timeseries: true,
            correlation_threshold: 0.2,
            reference_selection: ReferenceSelectionMethod::default(),
            reference_coherence_floor: 0.85,
            block_shape: (256, 256),
            num_parallel_blocks: 4,
            use_coherence_weights: true,
            write_posterior_uncertainty: false,
            write_velocity_uncertainty: false,
            temporal_uncertainty: TemporalUncertaintyOptions::default(),
            correct_velocity_temporal_correlation: false,
            velocity_seasonal: false,
            velocity_step_dates: Vec::new(),
            velocity_relaxation: Vec::new(),
            estimate_dem_error: false,
            mask_unwrap_loop_errors: false,
            correct_unwrap_loop_errors: false,
            write_cycle_step_diagnostics: false,
        }
    }
}

/// One exponential relaxation term of the velocity time-function model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VelocityRelaxation {
    /// Onset date (`YYYY-MM-DD`) of the relaxation, resolved against acquisition 0.
    pub onset_date: String,
    /// Relaxation time constant in days; must be positive and finite.
    pub tau_days: f64,
}

/// Production temporal-uncertainty estimator selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalUncertaintyMethod {
    /// Preserve the legacy velocity products and emit no corrected inference.
    #[default]
    Disabled,
    /// Issue #53 REML covariance-parameter-adjusted scalar estimator.
    RemlCovarianceParameterAdjustedScalar,
}

/// Allocation cap for one persisted temporal factor block, matching the #54 producer cap.
pub const TEMPORAL_FACTOR_BLOCK_READ_CAP_BYTES: u64 = 1024 * 1024 * 1024;
/// Producer payload budget reserved below the read cap for bounded HDF5 metadata.
pub const TEMPORAL_FACTOR_BLOCK_METADATA_RESERVATION_BYTES: u64 = 1024 * 1024;

/// Fail-closed paths and memory bounds for synthetic-validated temporal inference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TemporalUncertaintyOptions {
    /// Selected corrected-inference method.
    pub method: TemporalUncertaintyMethod,
    /// Directory containing the immutable #53 synthetic result, observed
    /// release-resource receipt, release binaries, and promotion manifest.
    pub evidence_directory: Option<PathBuf>,
    /// Directory containing the calibrated and independently reviewed #54 factor and manifest.
    pub factor_directory: Option<PathBuf>,
    /// Maximum target pixels admitted from one persisted factor block.
    pub maximum_targets_per_block: usize,
    /// Allocation cap for factor-block ID enumeration.
    pub block_id_read_cap_bytes: u64,
    /// Allocation cap for each bounded factor-block read.
    pub factor_block_read_cap_bytes: u64,
}

impl Default for TemporalUncertaintyOptions {
    fn default() -> Self {
        Self {
            method: TemporalUncertaintyMethod::Disabled,
            evidence_directory: None,
            factor_directory: None,
            maximum_targets_per_block: 65_536,
            block_id_read_cap_bytes: 4 * 1024 * 1024,
            factor_block_read_cap_bytes: TEMPORAL_FACTOR_BLOCK_READ_CAP_BYTES,
        }
    }
}

/// SNAPHU subprocess options. dolphin `SnaphuOptions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SnaphuOptions {
    /// Number of tiles (row, col) to split inputs into via SNAPHU's internal tiling.
    pub ntiles: (usize, usize),
    /// Tile overlap (in pixels) along the (row, col) directions.
    pub tile_overlap: (usize, usize),
    /// Number of tiles to unwrap in parallel for each interferogram.
    pub n_parallel_tiles: usize,
    /// SNAPHU initialization method (`mcf` or `mst`).
    pub init_method: String,
    /// SNAPHU statistical cost mode (`defo` or `smooth`).
    pub cost: String,
    /// Dolphin YAML compatibility only; must remain `false` because the SNAPHU
    /// wrapper has no post-tile re-optimization pass.
    pub single_tile_reoptimize: bool,
    /// **dolphinRust-only, opt-in.** When set, derive `ntiles`/`n_parallel_tiles`
    /// from the grid size and available cores instead of the explicit values
    /// above. Changes SNAPHU numerics (tile boundaries/reconciliation), so it is
    /// off by default and gated against the oracle; absent in dolphin YAML it
    /// deserializes to `false` and the config round-trips unchanged.
    pub auto_tile: bool,
}

impl Default for SnaphuOptions {
    fn default() -> Self {
        Self {
            ntiles: (1, 1),
            tile_overlap: (0, 0),
            n_parallel_tiles: 1,
            init_method: "mcf".into(),
            cost: "smooth".into(),
            single_tile_reoptimize: false,
            auto_tile: false,
        }
    }
}

/// tophu multi-scale unwrap options. dolphin `TophuOptions` (same field names,
/// so a real dolphin YAML's `tophu_options` block round-trips).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TophuOptions {
    /// Number of tiles (row, col) to split the full-res grid into for the fine pass.
    pub ntiles: (usize, usize),
    /// Extra multilook factor (row, col) for the coarse-pass downsample.
    pub downsample_factor: (usize, usize),
    /// SNAPHU initialization method (`mcf` or `mst`).
    pub init_method: String,
    /// SNAPHU statistical cost mode (`defo` or `smooth`).
    pub cost: String,
}

impl Default for TophuOptions {
    fn default() -> Self {
        Self {
            ntiles: (1, 1),
            downsample_factor: (1, 1),
            init_method: "mcf".into(),
            cost: "smooth".into(),
        }
    }
}

/// Pre-unwrap filtering/interpolation. dolphin `PreprocessOptions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PreprocessOptions {
    /// Dolphin YAML compatibility only; non-default values are rejected because
    /// pre-unwrap Goldstein filtering is not implemented.
    pub alpha: f64,
    /// Pre-unwrap interpolation: maximum search radius (pixels) for neighbours.
    pub max_radius: usize,
    /// Pre-unwrap interpolation: per-interferogram correlation below this is
    /// interpolated. Used only when no phase similarity applies (dolphin v0.35.0:
    /// a nonzero `interpolation_similarity_threshold` *replaces* this test).
    pub interpolation_cor_threshold: f64,
    /// Pre-unwrap interpolation: phase similarity below this is interpolated.
    /// `0` falls back to `interpolation_cor_threshold`.
    pub interpolation_similarity_threshold: f64,
    /// Dolphin v0.42-only; non-default values are rejected because the pinned
    /// v0.35.0 interpolation leaves the unwrapper's correlation unchanged.
    pub zero_correlation_where_interpolating: bool,
}

impl Default for PreprocessOptions {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            max_radius: 51,
            interpolation_cor_threshold: 0.3,
            interpolation_similarity_threshold: 0.3,
            zero_correlation_where_interpolating: false,
        }
    }
}

/// Unwrapping dispatch options. dolphin `UnwrapOptions` (solver-specific nested
/// blocks beyond SNAPHU are left to pass through as ignored fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnwrapOptions {
    /// Dolphin YAML compatibility only; must remain `true` because the Rust
    /// workflow always unwraps the interferogram network.
    pub run_unwrap: bool,
    /// Dolphin YAML compatibility only; must remain `false` because pre-unwrap
    /// Goldstein filtering is not implemented.
    pub run_goldstein: bool,
    /// Interpolate low-quality wrapped phase from coherent neighbours before
    /// unwrapping (dolphin `interpolate`). The interpolated phase feeds the
    /// unwrapper only: its integer-cycle ambiguities are transferred back onto
    /// each pixel's own wrapped phase.
    pub run_interpolation: bool,
    /// Phase-unwrapping backend to dispatch to.
    pub unwrap_method: UnwrapMethod,
    /// Number of interferograms to unwrap in parallel.
    pub n_parallel_jobs: i64,
    /// Set wrapped phase/correlation to 0 where the mask is 0 before unwrapping.
    pub zero_where_masked: bool,
    /// Pre-unwrap interpolation options (Goldstein filtering stays unsupported).
    pub preprocess_options: PreprocessOptions,
    /// SNAPHU subprocess options.
    pub snaphu_options: SnaphuOptions,
    /// tophu multi-scale options (used when `unwrap_method` is `tophu`).
    pub tophu_options: TophuOptions,
}

impl Default for UnwrapOptions {
    fn default() -> Self {
        Self {
            run_unwrap: true,
            run_goldstein: false,
            run_interpolation: false,
            unwrap_method: UnwrapMethod::default(),
            n_parallel_jobs: -1,
            zero_where_masked: false,
            preprocess_options: PreprocessOptions::default(),
            snaphu_options: SnaphuOptions::default(),
            tophu_options: TophuOptions::default(),
        }
    }
}

/// Input-product reader selection. **Forward divergence:** dolphin v0.35.0 has
/// no product-type field on `InputOptions` (it dispatches by workflow entry
/// point), so this field is dolphinRust-only. It defaults to [`Self::L1Cslc`],
/// the in-house CSLC built from raw Sentinel-1 bursts. NISAR production
/// input is [`Self::L1Nisar`], built from raw NISAR L1 RSLC. OPERA CSLC and
/// JPL NISAR GSLC products are accepted only with an explicit
/// `input_type: opera_cslc` / `nisar_gslc` (backtests).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InputType {
    /// dolphinRust's own CSLC from raw Sentinel-1 IW SLC bursts
    /// (`dolphin cslc`, crate `dolphin-l1`), written in the OPERA CSLC-S1
    /// HDF5 layout. The production default: OPERA-produced files are
    /// rejected.
    #[default]
    L1Cslc,
    /// OPERA S1 CSLC: complex-f32 `(r, i)` HDF5 grids. Backtests only.
    OperaCslc,
    /// JPL's NISAR L2 GSLC: complex-`f32` `{r, i}` compound grids in the
    /// NISAR product group layout (camelCase coordinates + `epsg_code`
    /// attribute). Differs from OPERA only in the geocoding-grid metadata.
    /// Backtests only.
    NisarGslc,
    /// dolphinRust's own geocoded NISAR stack from raw NISAR L1 RSLC
    /// (`dolphin nisar`, crate `dolphin-l1`), written in the NISAR GSLC HDF5
    /// layout. The NISAR production input: JPL GSLC files are rejected.
    L1Nisar,
}

impl InputType {
    /// `true` for the Sentinel-1 CSLC HDF5 layout (in-house or OPERA).
    #[must_use]
    pub fn is_s1_cslc(self) -> bool {
        matches!(self, Self::L1Cslc | Self::OperaCslc)
    }

    /// `true` for the NISAR GSLC HDF5 layout (in-house or JPL).
    #[must_use]
    pub fn is_nisar(self) -> bool {
        matches!(self, Self::L1Nisar | Self::NisarGslc)
    }
}

/// Verified acquisition identity independent of staged filenames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcquisitionMetadata {
    /// Local immutable input path.
    pub path: PathBuf,
    /// Verified acquisition time in UTC.
    pub acquisition_utc: chrono::DateTime<chrono::Utc>,
    /// Burst or frame, including orbit, frequency, and polarization identity.
    pub spatial_group: String,
    /// Stable source grid identity within this spatial group.
    pub grid_id: String,
}

/// Input reader and verified acquisition metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InputOptions {
    /// Require native sensor quality masks when publishing displacement.
    pub apply_native_input_masks: bool,
    /// Complete metadata for the input list; empty retains legacy filename parsing.
    pub acquisition_metadata: Vec<AcquisitionMetadata>,
    /// Input-product reader to use (OPERA CSLC vs NISAR GSLC). Forward
    /// divergence from dolphin v0.35.0 (see [`InputType`]).
    pub input_type: InputType,
    /// Subdataset to use from HDF5/NetCDF CSLC files. For NISAR this is the
    /// polarization grid path, e.g. `/science/LSAR/GSLC/grids/frequencyA/HH`.
    pub subdataset: Option<String>,
    /// Format of dates contained in CSLC filenames.
    pub cslc_date_fmt: String,
    /// Radar wavelength (meters); used to convert timeseries radians to meters.
    /// S1 C-band ≈ 0.0555; NISAR L-band ≈ 0.24.
    pub wavelength: Option<f64>,
    /// Drop, before phase linking, every acquisition whose phase is decorrelated
    /// from all of its temporal neighbours (issue #274;
    /// `dolphin_workflows::acquisition_screening`). dolphinRust-only, **off by
    /// default**: a screened date has no displacement band. Omitted from
    /// serialized configs while off.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub screen_incoherent_acquisitions: bool,
}

impl Default for InputOptions {
    fn default() -> Self {
        Self {
            input_type: InputType::default(),
            apply_native_input_masks: false,
            acquisition_metadata: Vec::new(),
            subdataset: None,
            cslc_date_fmt: "%Y%m%d".into(),
            wavelength: None,
            screen_incoherent_acquisitions: false,
        }
    }
}

/// Staged OPERA TROPO input with its verified valid UTC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TroposphereEpoch {
    /// Immutable local product path.
    pub path: PathBuf,
    /// Product valid UTC, not production or download time.
    pub epoch: chrono::DateTime<chrono::Utc>,
}

/// Auxiliary atmospheric-correction options. dolphin `CorrectionOptions`
/// (`ionosphere_files`, `geometry_files`, `dem_file`). Corrections are **opt-in**:
/// with every file list empty (the default) the displacement output is unchanged.
///
/// **Forward divergence:** dolphin derives the tropospheric delay from a DEM via
/// RAiDER and has no `troposphere_files` field; dolphinRust adds `troposphere_files`
/// for direct ingest of the public OPERA L4 tropospheric product (one netCDF per
/// date), with RAiDER as the fallback. `incidence_angle_deg` and
/// `troposphere_variable` are dolphinRust-only knobs for the delay projection and
/// the L4 netCDF variable name. dolphin's keys deserialize unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CorrectionOptions {
    /// Verified UTC in acquisition order; empty retains legacy filename time parsing.
    pub acquisition_utc: Vec<chrono::DateTime<chrono::Utc>>,
    /// NISAR radarGrid LOS cube group; absent uses OPERA STATIC geometry.
    pub nisar_geometry_group: Option<String>,
    /// DEM of ellipsoidal heights in meters for NISAR radarGrid interpolation.
    pub nisar_ellipsoidal_dem_file: Option<PathBuf>,
    /// GNSS-derived IONEX TEC maps for ionospheric correction (one per date).
    /// Source: <https://cddis.nasa.gov/archive/gnss/products/ionex/>. dolphin name.
    pub ionosphere_files: Vec<PathBuf>,
    /// OPERA L4 tropospheric netCDF products (one per date). dolphinRust forward
    /// divergence (dolphin uses `dem_file` + RAiDER instead).
    pub troposphere_files: Vec<PathBuf>,
    /// Strictly ordered OPERA TROPO epochs bracketing all acquisition UTCs.
    /// Mutually exclusive with legacy per-date `troposphere_files`.
    pub troposphere_epochs: Vec<TroposphereEpoch>,
    /// Line-of-sight geometry files resolved even in a geometry-only run and
    /// used by correction computations when enabled. The delay projection uses
    /// `incidence_angle_deg` when no geometry is resolved. dolphin name.
    pub geometry_files: Vec<PathBuf>,
    /// DEM file for tropospheric/topographic corrections (RAiDER path). dolphin name.
    pub dem_file: Option<PathBuf>,
    /// Incidence angle (degrees) used to project zenith delay to line-of-sight when
    /// no geometry file is supplied. dolphinRust-only; default 37° (NISAR nominal).
    pub incidence_angle_deg: f64,
    /// netCDF variable to read from the OPERA L4 product. dolphinRust-only.
    /// `"total"` (the default) sums the real product's `hydrostatic_delay` +
    /// `wet_delay` zenith fields; any other value reads that single variable.
    pub troposphere_variable: String,
    /// Subtract the lunisolar solid-earth tide (issue #21). Unlike the other
    /// corrections this needs **no external data file** — only the acquisition
    /// time from the granule name and per-pixel LOS geometry — so it is gated by
    /// a flag rather than by a file list. dolphinRust-only forward divergence,
    /// **off by default**. Requires `geometry_files`: the tide is a 3-D
    /// displacement vector and projecting it into line of sight needs the full
    /// LOS unit vector, which the scalar `incidence_angle_deg` cannot supply.
    pub solid_earth_tide: bool,
    /// Largest fraction of the frame that may fall outside every supplied
    /// CSLC-S1-STATIC granule before the run is refused; pixels outside are masked
    /// to nodata and counted in the geometry provenance either way. `None` uses
    /// the resolver default (0.10); a value must lie in `[0, 1]`
    /// (`validate_supported_options`). dolphinRust-only.
    pub max_outside_static_fraction: Option<f64>,
    /// Subtract rigid tectonic plate motion (issue #103): a plate name
    /// resolved against dolphinRust's built-in ITRF2020 PMM table, or an
    /// explicit Euler pole. Like `solid_earth_tide` this needs **no external
    /// data file** — only the acquisition time and per-pixel LOS geometry —
    /// and requires `geometry_files` for the same reason (projecting a 3-D
    /// rigid-rotation velocity into line of sight needs the full LOS unit
    /// vector). dolphinRust-only forward divergence, **unset by default**.
    pub plate_motion_model: Option<PlateMotionModel>,
    /// Remove the per-date frame plane of the temporally detrended series after the
    /// atmospheric corrections (eo #582; `dolphin_corrections::ramp`). Per-pixel
    /// linear rates are unchanged by construction; only the non-linear part of a
    /// frame-wide gradient is removed. Fitted on valid pixels with temporal
    /// coherence at least 0.7. dolphinRust-only forward divergence, **off by
    /// default**, and omitted from serialized configs while off so existing
    /// correction digests are unchanged.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub nonlinear_ramp: bool,
    /// Estimate the ionosphere from the NISAR main (`frequencyA`) and side
    /// (`frequencyB`) bands by split-spectrum on the run's own interferogram network,
    /// invert the per-pair screens to per-date screens (Fattahi et al. 2017) and
    /// subtract them before velocity. NISAR inputs only, and exclusive with
    /// `ionosphere_files` (IONEX). dolphinRust-only forward divergence, **unset by
    /// default**, and omitted from serialized configs while unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_spectrum_ionosphere: Option<SplitSpectrumIonosphere>,
    /// The caller's assertion of which DEM product `dem_file` (or
    /// `nisar_ellipsoidal_dem_file`) is — dataset, DSM vs. DTM, vertical
    /// accuracy, validity epoch (issue #131, eo#483 Table 5). None of these are
    /// recoverable from the raster's geotransform or CRS, so dolphinRust records
    /// what it is told, verbatim, in `geometry_provenance.json` and infers
    /// nothing. dolphinRust-only, **unset by default**, and omitted from
    /// serialized configs while unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dem_product: Option<DemProduct>,
}

/// `correction_options.dem_product`: caller-asserted DEM product identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DemProduct {
    /// Dataset name and release, e.g. `Copernicus GLO-30 DEM 2023_1`.
    pub name: String,
    /// Whether heights are of the surface (DSM) or bare earth (DTM).
    #[serde(default)]
    pub surface_model: Option<DemSurfaceModel>,
    /// The product's stated vertical accuracy.
    #[serde(default)]
    pub vertical_accuracy: Option<DemVerticalAccuracy>,
    /// Period the heights represent, free text (an ISO 8601 interval such as
    /// `2010-12/2015-01` is recommended).
    #[serde(default)]
    pub validity_epoch: Option<String>,
}

/// What a DEM's heights describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemSurfaceModel {
    /// Digital surface model: top of canopy and buildings (e.g. Copernicus DEM).
    Dsm,
    /// Digital terrain model: bare earth (e.g. USGS 3DEP).
    Dtm,
}

/// A stated DEM vertical accuracy. The statistic is required with the value:
/// an RMSE and an LE90 of the same errors differ by a factor of about 1.64.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DemVerticalAccuracy {
    /// Accuracy in metres; finite and positive.
    pub value_m: f64,
    /// The statistic `value_m` is.
    pub statistic: DemAccuracyStatistic,
}

/// Vertical-accuracy statistics DEM producers state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemAccuracyStatistic {
    /// Root-mean-square error (e.g. USGS 3DEP).
    Rmse,
    /// 90% linear error (e.g. Copernicus DEM).
    Le90,
    /// 95% linear error (ASPRS/NSSDA accuracy at 95% confidence).
    Le95,
}

impl DemSurfaceModel {
    /// The YAML/JSON name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dsm => "dsm",
            Self::Dtm => "dtm",
        }
    }
}

impl DemAccuracyStatistic {
    /// The YAML/JSON name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rmse => "rmse",
            Self::Le90 => "le90",
            Self::Le95 => "le95",
        }
    }
}

impl DemProduct {
    /// Refuse an assertion that is blank or non-physical.
    fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(CoreError::InvalidConfig(
                "correction_options.dem_product.name must not be blank".into(),
            ));
        }
        if self
            .validity_epoch
            .as_deref()
            .is_some_and(|epoch| epoch.trim().is_empty())
        {
            return Err(CoreError::InvalidConfig(
                "correction_options.dem_product.validity_epoch must not be blank when set".into(),
            ));
        }
        match self.vertical_accuracy {
            Some(accuracy) if !accuracy.value_m.is_finite() || accuracy.value_m <= 0.0 => {
                Err(CoreError::InvalidConfig(format!(
                    "correction_options.dem_product.vertical_accuracy.value_m must be finite \
                     and positive, got {}",
                    accuracy.value_m
                )))
            }
            _ => Ok(()),
        }
    }
}

/// `correction_options.split_spectrum_ionosphere` settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitSpectrumIonosphere {
    /// Half-power cutoff wavelength (m) of the Gaussian low-pass applied to each
    /// pair's split-spectrum estimate within its connected components, and of the
    /// normalized-convolution fill of the gaps between them.
    pub lowpass_wavelength_m: f64,
}

impl Default for CorrectionOptions {
    fn default() -> Self {
        Self {
            acquisition_utc: Vec::new(),
            nisar_geometry_group: None,
            nisar_ellipsoidal_dem_file: None,
            ionosphere_files: Vec::new(),
            troposphere_files: Vec::new(),
            troposphere_epochs: Vec::new(),
            geometry_files: Vec::new(),
            dem_file: None,
            incidence_angle_deg: 37.0,
            troposphere_variable: "total".into(),
            solid_earth_tide: false,
            max_outside_static_fraction: None,
            plate_motion_model: None,
            nonlinear_ramp: false,
            split_spectrum_ionosphere: None,
            dem_product: None,
        }
    }
}

impl CorrectionOptions {
    /// Whether any correction is enabled (any correction file supplied, or one
    /// of the file-free flags set).
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        !self.ionosphere_files.is_empty()
            || !self.troposphere_files.is_empty()
            || !self.troposphere_epochs.is_empty()
            || self.solid_earth_tide
            || self.plate_motion_model.is_some()
    }
}

/// `correction_options.plate_motion_model` selector: either a named plate,
/// resolved against dolphinRust's built-in ITRF2020 PMM table
/// (`dolphin_corrections::plate_motion::ITRF2020_PMM`), or an explicit Euler
/// pole that bypasses the named-plate table entirely (e.g. for a newer ITRF
/// realization's published values, or a locally fit pole). Untagged: a bare
/// YAML string is a plate name, a mapping with the three `omega_*` keys is an
/// explicit pole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PlateMotionModel {
    /// A plate name, e.g. `"NorthAmerica"` — matched case/space-insensitively.
    Plate(String),
    /// An explicit Cartesian Euler pole, milliarcseconds/year.
    EulerPole {
        /// X-axis angular-velocity component, mas/yr.
        omega_x_mas_per_year: f64,
        /// Y-axis angular-velocity component, mas/yr.
        omega_y_mas_per_year: f64,
        /// Z-axis angular-velocity component, mas/yr.
        omega_z_mas_per_year: f64,
    },
}

/// Output grid + raster options. dolphin `OutputOptions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputOptions {
    /// (x, y) strides (decimation factor) to apply while processing input.
    pub strides: Strides,
    /// Optional bounded-run assertion that the source frame has this EPSG.
    /// Output reprojection and missing-source-CRS fallback are not implemented.
    pub epsg: Option<u32>,
    /// Area of interest as [left, bottom, right, top] coordinates.
    pub bounds: Option<(f64, f64, f64, f64)>,
    /// EPSG code for the `bounds` coordinates.
    pub bounds_epsg: Option<u32>,
    /// Dolphin YAML compatibility only; must remain at its default because the
    /// COG writer owns overview generation.
    pub add_overviews: bool,
    /// Dolphin YAML compatibility only; must remain at its default because the
    /// COG writer owns overview generation.
    pub overview_levels: Vec<u32>,
    /// Bounded runs only: the smallest fraction of target pixels that must share
    /// the reference pixel's unwrap component (`unwrap_component.tif`). Below it
    /// the run fails with `BoundsError::DisconnectedTarget` instead of publishing
    /// regions whose offset from the reference is an arbitrary multiple of 2π.
    /// `None` (the default) records the components without enforcing a minimum.
    /// dolphinRust-only.
    pub min_reference_component_fraction: Option<f64>,
}

impl Default for OutputOptions {
    fn default() -> Self {
        Self {
            strides: Strides::default(),
            epsg: None,
            bounds: None,
            bounds_epsg: Some(4326),
            add_overviews: true,
            overview_levels: vec![4, 8, 16, 32, 64],
            min_reference_component_fraction: None,
        }
    }
}

/// Compute backend for phase linking (covariance + EVD/EMI). dolphin exposes a
/// bool `gpu_enabled`; we generalize to a tri-state. **The default is `Cpu`** (the
/// f64 correctness reference). `Gpu` and `Auto` are opt-in: on integrated GPUs the
/// CPU path is faster end-to-end — the GPU's win is on discrete hardware. See the
/// performance note in `bench/GPU.md` before selecting them. With no GPU adapter
/// (or a `no-gpu` build) every mode falls back to the CPU path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ComputeBackend {
    /// Always the CPU (faer, f64) reference path. The default.
    #[default]
    Cpu,
    /// Size-based: GPU at/above the ~128² kernel crossover, CPU below; CPU if no
    /// GPU. Note the crossover is kernel-only — end-to-end on an integrated GPU the
    /// CPU is faster, so prefer explicit `Gpu` only on discrete hardware.
    Auto,
    /// GPU where supported; automatic CPU fallback if no adapter / unsupported.
    Gpu,
}

/// Parallelism / worker settings. dolphin `WorkerSettings`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkerSettings {
    /// Dolphin YAML compatibility only; must remain `false` because
    /// `compute_backend` is the operational backend selector.
    pub gpu_enabled: bool,
    /// Compute backend selection for phase linking (`auto` / `cpu` / `gpu`).
    pub compute_backend: ComputeBackend,
    /// Dolphin YAML compatibility only; non-default values are rejected because
    /// the Rust workflow does not set a per-worker thread environment.
    pub threads_per_worker: usize,
    /// Dolphin YAML compatibility only; non-default values are rejected because
    /// the Rust workflow does not schedule bursts through this field.
    pub n_parallel_bursts: usize,
    /// Size (rows, columns) of data blocks to load at a time.
    pub block_shape: (usize, usize),
}

impl Default for WorkerSettings {
    fn default() -> Self {
        Self {
            gpu_enabled: false,
            compute_backend: ComputeBackend::default(),
            threads_per_worker: 1,
            n_parallel_bursts: 1,
            block_shape: (512, 512),
        }
    }
}

/// Top-level displacement workflow config. dolphin `DisplacementWorkflow`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplacementWorkflow {
    /// Options specifying the input datasets.
    pub input_options: InputOptions,
    /// List of input CSLC files.
    pub cslc_file_list: Vec<PathBuf>,
    /// Output size/format/compression options.
    pub output_options: OutputOptions,
    /// Dolphin YAML compatibility container for unsupported PS update options.
    pub ps_options: PsOptions,
    /// Dolphin YAML compatibility only; nonempty PS-update inputs are rejected.
    pub amplitude_dispersion_files: Vec<PathBuf>,
    /// Dolphin YAML compatibility only; nonempty PS-update inputs are rejected.
    pub amplitude_mean_files: Vec<PathBuf>,
    /// Single-band native-grid GTiff layover/shadow masks, one per active burst. Zero,
    /// non-finite, raster nodata, and GDAL-invalid pixels are invalid; every
    /// finite nonzero pixel is valid. Masks are resolved by OPERA burst ID and
    /// applied before phase linking.
    pub layover_shadow_mask_files: Vec<PathBuf>,
    /// Phase-linking (wrapped-phase estimation) options.
    pub phase_linking: PhaseLinkingOptions,
    /// Interferogram-network construction options.
    pub interferogram_network: InterferogramNetwork,
    /// Unwrapping dispatch options.
    pub unwrap_options: UnwrapOptions,
    /// Timeseries inversion and velocity options.
    pub timeseries_options: TimeseriesOptions,
    /// Auxiliary atmospheric (ionospheric/tropospheric) correction options.
    pub correction_options: CorrectionOptions,
    /// Mask file used to ignore low-correlation/bad data (0 = invalid, 1 = good).
    pub mask_file: Option<PathBuf>,
    /// Sub-directory for writing output files.
    pub work_directory: PathBuf,
    /// CPU/GPU and parallelism settings.
    pub worker_settings: WorkerSettings,
    /// Dolphin YAML compatibility only; the Rust CLI configures logging
    /// independently and rejects a nonempty value.
    pub log_file: Option<PathBuf>,
    /// Polarimetric phase linking and scattering products (not in dolphin).
    pub polarimetry: PolarimetryOptions,
}

/// How the scattering mechanism feeding phase linking is chosen per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolarimetricMethod {
    /// Multibaseline equal-scattering-mechanism coherence optimisation
    /// (Neumann et al. 2008; Navarro-Sanchez et al. 2014).
    #[default]
    Esm,
    /// The single channel with the highest windowed coherence per pixel.
    Best,
}

/// Polarimetric options. Not part of dolphin; defaults leave a run
/// single-channel and unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PolarimetryOptions {
    /// Polarisation channels phase-linked together with the one
    /// `input_options.subdataset` names, as dataset names in the same HDF5
    /// group: `[HV]` for NISAR DHDH (`…/frequencyA/HV`), `[VH]` for
    /// Sentinel-1 IW (`/data/VH`), `[HV, VH, VV]` for NISAR quad-pol. Empty
    /// (default): single-channel phase linking.
    pub channels: Vec<String>,
    /// Scattering-mechanism selection when `channels` is nonempty.
    pub method: PolarimetricMethod,
    /// Largest epoch lag whose pairs enter the coherence objective; unset
    /// uses `phase_linking.ministack_size - 1`.
    pub max_lag: Option<usize>,
    /// Fixed-point iterations of the ESM optimisation.
    pub max_iterations: usize,
    /// Write per-date scattering products (calibrated backscatter per
    /// channel, cross/co ratio, span, H/A/alpha, Pauli and Yamaguchi powers
    /// by acquisition mode) on the displacement grid under
    /// `<work_directory>/scattering/`.
    pub write_scattering_products: bool,
}

impl Default for PolarimetryOptions {
    fn default() -> Self {
        Self {
            channels: Vec::new(),
            method: PolarimetricMethod::Esm,
            max_lag: None,
            max_iterations: 20,
            write_scattering_products: false,
        }
    }
}

impl Default for DisplacementWorkflow {
    fn default() -> Self {
        Self {
            input_options: InputOptions::default(),
            cslc_file_list: Vec::new(),
            output_options: OutputOptions::default(),
            ps_options: PsOptions::default(),
            amplitude_dispersion_files: Vec::new(),
            amplitude_mean_files: Vec::new(),
            layover_shadow_mask_files: Vec::new(),
            phase_linking: PhaseLinkingOptions::default(),
            interferogram_network: InterferogramNetwork::default(),
            unwrap_options: UnwrapOptions::default(),
            timeseries_options: TimeseriesOptions::default(),
            correction_options: CorrectionOptions::default(),
            mask_file: None,
            work_directory: PathBuf::from("."),
            worker_settings: WorkerSettings::default(),
            log_file: None,
            polarimetry: PolarimetryOptions::default(),
        }
    }
}

impl DisplacementWorkflow {
    /// Parse a workflow config from a YAML string.
    pub fn from_yaml(yaml: &str) -> Result<Self> {
        serde_yaml::from_str(yaml).map_err(CoreError::from)
    }

    /// Serialize this workflow config to a YAML string.
    pub fn to_yaml(&self) -> Result<String> {
        serde_yaml::to_string(self).map_err(CoreError::from)
    }

    /// PS options: a real threshold when enabled, and no PS-dependent option or
    /// capture mode while it is off or unsupported.
    fn validate_ps(&self) -> Result<()> {
        let ps = &self.ps_options;
        if !ps.enabled {
            if self.phase_linking.mask_input_ps {
                return Err(CoreError::InvalidConfig(
                    "phase_linking.mask_input_ps requires ps_options.enabled".into(),
                ));
            }
            return Ok(());
        }
        if !(ps.amp_dispersion_threshold.is_finite() && ps.amp_dispersion_threshold > 0.0) {
            return Err(CoreError::InvalidConfig(format!(
                "ps_options.amp_dispersion_threshold must be finite and positive, got {}",
                ps.amp_dispersion_threshold
            )));
        }
        if self.phase_linking.write_covariance_operator {
            return Err(CoreError::InvalidConfig(
                "ps_options.enabled is not yet supported with phase_linking.write_covariance_operator".into(),
            ));
        }
        Ok(())
    }

    /// Reject modeled dolphin options whose non-default behavior is not implemented.
    ///
    /// Parsing and serialization intentionally remain permissive so a dolphin YAML
    /// can round-trip. Workflow entry points call this guard before source or raster
    /// I/O so compatibility-only values cannot be mistaken for operational settings.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidConfig`] naming the first unsupported full YAML
    /// path, invalid backend choice, or config combination.
    #[allow(clippy::too_many_lines)]
    pub fn validate_supported_options(&self) -> Result<()> {
        let defaults = Self::default();
        if !matches!(
            self.unwrap_options.unwrap_method,
            UnwrapMethod::Native
                | UnwrapMethod::Snaphu
                | UnwrapMethod::Tophu
                | UnwrapMethod::Whirlwind
        ) {
            return Err(CoreError::InvalidConfig(format!(
                "unwrap_options.unwrap_method {:?} is modeled for dolphin YAML compatibility but dolphinRust supports only native, snaphu, tophu, and whirlwind",
                self.unwrap_options.unwrap_method
            )));
        }
        match self.unwrap_options.unwrap_method {
            UnwrapMethod::Native => {
                ensure_compatibility_default(
                    "unwrap_options.snaphu_options.init_method",
                    &self.unwrap_options.snaphu_options.init_method,
                    &defaults.unwrap_options.snaphu_options.init_method,
                )?;
                // The native solver implements one coherence-precision cost; a
                // `defo` request would silently run it (#160).
                ensure_supported_choice(
                    "unwrap_options.snaphu_options.cost",
                    &self.unwrap_options.snaphu_options.cost,
                    &["smooth"],
                )?;
            }
            UnwrapMethod::Snaphu => {
                ensure_supported_choice(
                    "unwrap_options.snaphu_options.init_method",
                    &self.unwrap_options.snaphu_options.init_method,
                    &["mcf", "mst"],
                )?;
                ensure_supported_choice(
                    "unwrap_options.snaphu_options.cost",
                    &self.unwrap_options.snaphu_options.cost,
                    &["smooth", "defo"],
                )?;
            }
            UnwrapMethod::Tophu => {
                ensure_supported_choice(
                    "unwrap_options.tophu_options.init_method",
                    &self.unwrap_options.tophu_options.init_method,
                    &["mcf", "mst"],
                )?;
                ensure_supported_choice(
                    "unwrap_options.tophu_options.cost",
                    &self.unwrap_options.tophu_options.cost,
                    &["smooth", "defo"],
                )?;
            }
            UnwrapMethod::Whirlwind => {
                // Whirlwind runs its own linear Carballo cost on the whole grid;
                // SNAPHU's cost, init and tiling would be silently ignored.
                let snaphu = &self.unwrap_options.snaphu_options;
                let snaphu_defaults = &defaults.unwrap_options.snaphu_options;
                ensure_compatibility_default(
                    "unwrap_options.snaphu_options.init_method",
                    &snaphu.init_method,
                    &snaphu_defaults.init_method,
                )?;
                ensure_supported_choice(
                    "unwrap_options.snaphu_options.cost",
                    &snaphu.cost,
                    &["smooth"],
                )?;
                ensure_compatibility_default(
                    "unwrap_options.snaphu_options.ntiles",
                    &snaphu.ntiles,
                    &snaphu_defaults.ntiles,
                )?;
            }
            UnwrapMethod::Icu | UnwrapMethod::Phass | UnwrapMethod::Spurt => {
                unreachable!("unsupported methods returned above")
            }
        }
        if let Some(fraction) = self.output_options.min_reference_component_fraction {
            if self.output_options.bounds.is_none() {
                return Err(CoreError::InvalidConfig(
                    "output_options.min_reference_component_fraction requires output_options.bounds".into(),
                ));
            }
            if !(fraction.is_finite() && 0.0 < fraction && fraction <= 1.0) {
                return Err(CoreError::InvalidConfig(format!(
                    "output_options.min_reference_component_fraction must be in (0, 1], got {fraction}"
                )));
            }
        }
        if self.output_options.epsg.is_some() && self.output_options.bounds.is_none() {
            return Err(CoreError::InvalidConfig(
                "output_options.epsg is supported only as a source-CRS consistency check when output_options.bounds is set; unbounded runs require sourced CSLC georeferencing".into(),
            ));
        }
        if self.output_options.strides.y == 0 || self.output_options.strides.x == 0 {
            return Err(CoreError::InvalidConfig(
                "output_options.strides.y and output_options.strides.x must both be positive"
                    .into(),
            ));
        }
        // The DEM-error sensitivity reads each file's orbit: the S1 CSLC
        // `/metadata/orbit` or the NISAR GSLC `/science/LSAR/GSLC/metadata/orbit`.
        if self.timeseries_options.estimate_dem_error
            && (self.input_options.wavelength.is_none()
                || !(self.input_options.input_type.is_s1_cslc()
                    || self.input_options.input_type.is_nisar()))
        {
            return Err(CoreError::InvalidConfig(
                "timeseries_options.estimate_dem_error requires CSLC inputs that carry orbits (l1_cslc, opera_cslc, l1_nisar or nisar_gslc) and input_options.wavelength".into(),
            ));
        }
        if let Some(split) = &self.correction_options.split_spectrum_ionosphere {
            let lowpass = split.lowpass_wavelength_m;
            if !self.input_options.input_type.is_nisar()
                || !self.correction_options.ionosphere_files.is_empty()
                || !lowpass.is_finite()
                || lowpass <= 0.0
            {
                return Err(CoreError::InvalidConfig(format!(
                    "correction_options.split_spectrum_ionosphere needs NISAR input, no \
                     ionosphere_files (IONEX would subtract the ionosphere twice) and a finite \
                     positive lowpass_wavelength_m (got {lowpass})"
                )));
            }
        }
        if let Some(product) = &self.correction_options.dem_product {
            if self.correction_options.dem_file.is_none()
                && self.correction_options.nisar_ellipsoidal_dem_file.is_none()
            {
                return Err(CoreError::InvalidConfig(
                    "correction_options.dem_product describes the configured DEM; set \
                     correction_options.dem_file or nisar_ellipsoidal_dem_file"
                        .into(),
                ));
            }
            product.validate()?;
        }
        if let Some(fraction) = self.correction_options.max_outside_static_fraction {
            if !(0.0..=1.0).contains(&fraction) {
                return Err(CoreError::InvalidConfig(format!(
                    "correction_options.max_outside_static_fraction must be in [0, 1], got {fraction}"
                )));
            }
        }
        if self.phase_linking.write_covariance_operator {
            let source = &self.phase_linking.empirical_source_factor;
            if source
                .half_window
                .y
                .checked_mul(2)
                .and_then(|value| value.checked_add(1))
                .is_none()
                || source
                    .half_window
                    .x
                    .checked_mul(2)
                    .and_then(|value| value.checked_add(1))
                    .is_none()
            {
                return Err(CoreError::InvalidConfig(
                    "phase_linking.empirical_source_factor.half_window support dimensions overflow usize".into(),
                ));
            }
            if !(source.shrinkage_alpha.is_finite()
                && 0.0 < source.shrinkage_alpha
                && source.shrinkage_alpha <= 1.0)
            {
                return Err(CoreError::InvalidConfig(
                    "phase_linking.empirical_source_factor.shrinkage_alpha must be finite and in (0, 1]".into(),
                ));
            }
            if !(source.relative_diagonal_floor.is_finite()
                && 0.0 < source.relative_diagonal_floor
                && source.relative_diagonal_floor <= 1.0)
            {
                return Err(CoreError::InvalidConfig(
                    "phase_linking.empirical_source_factor.relative_diagonal_floor must be finite and in (0, 1]".into(),
                ));
            }
        }
        let floor = self.timeseries_options.reference_coherence_floor;
        if !(floor.is_finite() && (0.0..1.0).contains(&floor)) {
            return Err(CoreError::InvalidConfig(format!(
                "timeseries_options.reference_coherence_floor must be in [0, 1), got {floor}"
            )));
        }
        if self.timeseries_options.write_posterior_uncertainty
            && self.timeseries_options.method != TimeseriesMethod::L2
        {
            return Err(CoreError::InvalidConfig(
                "timeseries_options.write_posterior_uncertainty requires timeseries_options.method: l2".into(),
            ));
        }
        if self.timeseries_options.temporal_uncertainty.method
            == TemporalUncertaintyMethod::RemlCovarianceParameterAdjustedScalar
        {
            let temporal = &self.timeseries_options.temporal_uncertainty;
            if temporal.evidence_directory.is_none() {
                return Err(CoreError::InvalidConfig(
                    "timeseries_options.temporal_uncertainty.evidence_directory is required for reml_covariance_parameter_adjusted_scalar".into(),
                ));
            }
            if temporal.factor_directory.is_none() {
                return Err(CoreError::InvalidConfig(
                    "timeseries_options.temporal_uncertainty.factor_directory is required for reml_covariance_parameter_adjusted_scalar".into(),
                ));
            }
            if self.timeseries_options.method != TimeseriesMethod::L2 {
                return Err(CoreError::InvalidConfig(
                    "reml_covariance_parameter_adjusted_scalar temporal uncertainty requires timeseries_options.method: l2".into(),
                ));
            }
            if !self.phase_linking.write_covariance_operator {
                return Err(CoreError::InvalidConfig(
                    "reml_covariance_parameter_adjusted_scalar temporal uncertainty requires phase_linking.write_covariance_operator".into(),
                ));
            }
            if self.timeseries_options.velocity_seasonal
                || !self.timeseries_options.velocity_step_dates.is_empty()
                || !self.timeseries_options.velocity_relaxation.is_empty()
            {
                return Err(CoreError::InvalidConfig(
                    "reml_covariance_parameter_adjusted_scalar temporal uncertainty supports only the frozen linear temporal model".into(),
                ));
            }
            if temporal.maximum_targets_per_block == 0
                || temporal.block_id_read_cap_bytes == 0
                || temporal.factor_block_read_cap_bytes == 0
            {
                return Err(CoreError::InvalidConfig(
                    "temporal uncertainty memory and read caps must be positive".into(),
                ));
            }
        }
        require_compatibility_default!(
            self,
            defaults,
            timeseries_options.correct_velocity_temporal_correlation
        );
        require_compatibility_default!(self, defaults, output_options.add_overviews);
        require_compatibility_default!(self, defaults, output_options.overview_levels);
        self.validate_ps()?;
        require_compatibility_default!(self, defaults, amplitude_dispersion_files);
        require_compatibility_default!(self, defaults, amplitude_mean_files);
        require_compatibility_default!(self, defaults, phase_linking.baseline_lag);
        require_compatibility_default!(
            self,
            defaults,
            interferogram_network.compressed_reference_anchor
        );
        require_compatibility_default!(self, defaults, unwrap_options.run_unwrap);
        require_compatibility_default!(self, defaults, unwrap_options.run_goldstein);
        require_compatibility_default!(self, defaults, unwrap_options.preprocess_options.alpha);
        let preprocess = &self.unwrap_options.preprocess_options;
        for (path, threshold) in [
            (
                "unwrap_options.preprocess_options.interpolation_cor_threshold",
                preprocess.interpolation_cor_threshold,
            ),
            (
                "unwrap_options.preprocess_options.interpolation_similarity_threshold",
                preprocess.interpolation_similarity_threshold,
            ),
        ] {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(CoreError::InvalidConfig(format!(
                    "{path} must be in [0, 1], got {threshold}"
                )));
            }
        }
        require_compatibility_default!(
            self,
            defaults,
            unwrap_options
                .preprocess_options
                .zero_correlation_where_interpolating
        );
        require_compatibility_default!(
            self,
            defaults,
            unwrap_options.snaphu_options.single_tile_reoptimize
        );
        require_compatibility_default!(self, defaults, timeseries_options.run_inversion);
        require_compatibility_default!(self, defaults, timeseries_options.run_velocity);
        require_compatibility_default!(self, defaults, timeseries_options.apply_mask_to_timeseries);
        require_compatibility_default!(self, defaults, timeseries_options.block_shape);
        require_compatibility_default!(self, defaults, timeseries_options.num_parallel_blocks);
        require_compatibility_default!(self, defaults, worker_settings.gpu_enabled);
        require_compatibility_default!(self, defaults, worker_settings.threads_per_worker);
        require_compatibility_default!(self, defaults, worker_settings.n_parallel_bursts);
        require_compatibility_default!(self, defaults, log_file);
        Ok(())
    }
}

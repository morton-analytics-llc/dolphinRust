//! Pipeline orchestration — port of `dolphin/workflows/`.
//!
//! The displacement pipeline (`displacement.py`) in execution order:
//! prepare/group inputs → per-burst wrapped_phase (mask → PS → SHP →
//! covariance → phase-link → compress → ifg network) → stitch bursts →
//! unwrap → timeseries inversion → velocity. Owns the YAML config models
//! (`config/`) and the burst-parallel executor.
#![warn(missing_docs)]

pub mod acquisition_screening;
pub mod baseline;
pub mod burst;
pub mod corrections;
pub mod covariance_artifact;
pub mod crop;
pub mod cslc_covariance_source;
pub mod dates;
pub mod displacement;
pub mod fixed_cube;
pub mod ionosphere_screens;
pub mod pairs;
pub mod phase_steps;
pub mod provenance;
pub mod scattering;
pub mod sequential;
pub mod sequential_covariance;
pub mod spatial_covariance_artifact;
pub mod spatial_covariance_validation;
mod spatial_reference_covariance_output;
pub mod temporal_covariance_product;
pub mod tiling;
pub mod unwrap_backend;
pub mod window_datum;

pub use acquisition_screening::{AcquisitionScreen, CoherenceScreen};
pub use baseline::{orbit_pair_baseline, pair_baseline, PairBaseline};
pub use covariance_artifact::{
    admit_covariance_artifact_disk, admit_covariance_artifact_disk_with_identity_index,
    covariance_artifact_disk_bytes, covariance_artifact_disk_bytes_with_identity_index,
    finalize_covariance_artifact, preflight_covariance_artifact_disk,
    preflight_covariance_artifact_disk_with_identity_index, read_covariance_artifact_manifest,
    read_covariance_artifact_manifest_with_byte_cap, CovarianceArtifactDiskAdmission,
    CovarianceArtifactManifest, CovarianceArtifactTransaction, COVARIANCE_OPERATOR_FILENAME,
    COVARIANCE_OPERATOR_MANIFEST_FILENAME,
};
pub use crop::{
    bounded_output_grid, BoundsError, ProcessingBoundsProvenance, UnwrapComponentProvenance,
};
pub use cslc_covariance_source::{
    empirical_factor_config, CslcCovarianceGenerationResolverBundle, CslcCovarianceManifest,
    CslcCovarianceResolverMetrics, CslcCovarianceSourceResolver, CslcCovarianceValidityReader,
    CslcManifestResourceEstimate, CSLC_COVARIANCE_SOURCE_MODEL,
    CSLC_COVARIANCE_SOURCE_MODEL_VERSION, CSLC_COVARIANCE_SOURCE_PROVIDER,
    CSLC_COVARIANCE_SOURCE_PROVIDER_VERSION,
};
pub use displacement::{
    run_displacement, run_displacement_resumable, run_displacement_with_output_policy,
    update_displacement, CoverageError, DisplacementOutput, DisplacementOutputPolicy,
    DisplacementState, VelocityEstimator,
};
pub use fixed_cube::{write_fixed_cube_bundle, FixedCubeReceipt};
pub use pairs::{
    plan_pairs, run_pairs, PairAcquisition, PairFile, PairPlan, PairRecord, PairsConfig,
    PairsIndex, PairsMode, PlannedPair, PAIRS_INDEX_FILENAME,
};
pub use provenance::{
    assemble_geometry_provenance, assemble_geometry_provenance_with_bounds,
    assemble_geometry_provenance_with_coverage, write_geometry_provenance, BurstCoverageProvenance,
    ExcludedBurstProvenance, FieldProvenance, GeometryProvenance, InputCoverageProvenance,
    ReferenceSelectionProvenance, GEOMETRY_PROVENANCE_FILENAME, INPUT_COVERAGE_POLICY_VERSION,
};
pub use sequential::{
    plan_sequential_covariance_capture, plan_sequential_covariance_update,
    plan_sequential_masked_covariance_capture, run_sequential, run_sequential_masked,
    run_sequential_masked_with_covariance_capture,
    run_sequential_masked_with_covariance_capture_and_source_factors, run_sequential_polarimetric,
    run_sequential_resumable, run_sequential_resumable_masked,
    run_sequential_resumable_masked_with_covariance_capture,
    run_sequential_resumable_masked_with_covariance_capture_and_source_factors,
    run_sequential_resumable_with_covariance_capture,
    run_sequential_resumable_with_covariance_capture_and_source_factors,
    run_sequential_resumable_with_ps, run_sequential_with_covariance_capture,
    run_sequential_with_covariance_capture_and_source_factors, update_sequential,
    update_sequential_masked, update_sequential_masked_with_covariance_capture,
    update_sequential_masked_with_covariance_capture_and_source_factors,
    update_sequential_with_covariance_capture,
    update_sequential_with_covariance_capture_and_source_factors, update_sequential_with_ps,
    NodataBorder, PlacedConfig, PsSelection, SequentialConfig, SequentialCovarianceCapturePlan,
    SequentialCovarianceRevision, SequentialCovarianceState, SequentialOutput, SequentialState,
    SequentialUpdate,
};
pub use sequential_covariance::{
    empirical_source_factor_receipt_digest,
    estimate_global_reference_difference_covariance_from_provider_bundle,
    replay_global_reference_difference_covariance_from_provider_bundle,
    sequential_replay_config_digest, sequential_replay_kernel_digest,
    sequential_source_model_identity_digest, CovarianceArtifactReplayMetrics,
    CovarianceArtifactReplayProvider, DependencyConeEstimate, DependencyConeQuery,
    EffectiveLooksReplay, GlobalBlockId, GlobalDateId, GlobalReferenceCovarianceQuery,
    GlobalReferenceCovarianceResourceEstimate, GlobalReferenceDifferenceCovarianceReplay,
    ReferenceDifferenceCovarianceReplay, ReferenceSpecificExecutionMode,
    ReferenceSpecificReplayScope, ReplayBackend, ReplayExecutionScope, ReplayIdNamespace,
    ReplayStatus, ResolvedCompressionReplay, ResolvedPhaseReplay, ResolvedPrimitiveSource,
    SequentialCovarianceCaptureRequest, SequentialPrimitiveSourceResolver, SequentialReplayBlock,
    SequentialReplayBuildIdentity, SequentialReplayError, SequentialReplayTopology,
    SequentialSourceProviderIdentity, SequentialSourceReplayProvider, SequentialTileReplayProvider,
    SourceCorrelationModel, SpatialCovarianceStatus, TemporalCovarianceReplay,
    SEQUENTIAL_SOURCE_DAG_KERNEL_ID, SEQUENTIAL_SOURCE_DAG_METHOD,
};
pub use spatial_covariance_artifact::{
    finalize_spatial_reference_covariance_artifact,
    read_spatial_reference_covariance_artifact_manifest,
    SpatialReferenceCovarianceArtifactManifest, SpatialReferenceCovarianceArtifactTransaction,
    SPATIAL_REFERENCE_COVARIANCE_FILENAME, SPATIAL_REFERENCE_COVARIANCE_MANIFEST_FILENAME,
};
pub use temporal_covariance_product::{
    run_temporal_scalar_candidate_resource_probe, temporal_inference_resource_receipt,
    validate_temporal_covariance_promotion, write_temporal_covariance_products,
    TemporalCovarianceProductReceipt, TemporalCovariancePromotion, TemporalInferenceBinaryIdentity,
    TemporalInferenceHostIdentity, TemporalInferenceResourceMeasurement,
    TemporalInferenceResourceReceipt, TemporalInferenceScalarMeasurement,
    TEMPORAL_BATCH_BINARY_FILENAME, TEMPORAL_CANDIDATE_RESOURCE_RECEIPT_FILENAME,
    TEMPORAL_DIRECT_FACTOR_RECEIPT_FILENAME, TEMPORAL_INFERENCE_BENCH_BINARY_FILENAME,
    TEMPORAL_INFERENCE_PROVENANCE_FILENAME, TEMPORAL_METHOD_SELECTION_FILENAME,
    TEMPORAL_PROMOTION_MANIFEST_FILENAME, TEMPORAL_RESOURCE_RECEIPT_FILENAME,
    TEMPORAL_RESOURCE_RSS_LIMIT_BYTES, TEMPORAL_RESOURCE_TILE_COLUMNS, TEMPORAL_RESOURCE_TILE_ROWS,
    TEMPORAL_RESOURCE_WALL_MULTIPLIER, TEMPORAL_SYNTHETIC_RESULT_FILENAME,
};
pub use unwrap_backend::{
    NativeUnwrapBackend, SnaphuBackend, TophuBackend, UnwrapBackend, WhirlwindBackend,
};
pub use window_datum::{
    estimate_window_datum, DatumAnchor, DatumError, DatumOptions, DatumWindow, OverlapResidual,
    WindowDatum,
};

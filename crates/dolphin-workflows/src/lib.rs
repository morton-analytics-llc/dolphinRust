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
pub mod crop;
pub mod dates;
pub mod displacement;
pub mod fixed_cube;
pub mod ionosphere_screens;
pub mod pairs;
pub mod phase_steps;
pub mod provenance;
pub mod scattering;
pub mod sequential;
pub mod tiling;
pub mod unwrap_backend;
pub mod window_datum;

pub use acquisition_screening::{AcquisitionScreen, CoherenceScreen};
pub use baseline::{orbit_pair_baseline, pair_baseline, PairBaseline};
pub use crop::{
    bounded_output_grid, BoundsError, ProcessingBoundsProvenance, UnwrapComponentProvenance,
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
    run_sequential, run_sequential_masked, run_sequential_polarimetric, run_sequential_resumable,
    run_sequential_resumable_masked, run_sequential_resumable_with_ps, update_sequential,
    update_sequential_masked, update_sequential_with_ps, NodataBorder, PlacedConfig, PsSelection,
    SequentialConfig, SequentialOutput, SequentialState, SequentialUpdate,
};
pub use unwrap_backend::{
    NativeUnwrapBackend, SnaphuBackend, TophuBackend, UnwrapBackend, WhirlwindBackend,
};
pub use window_datum::{
    estimate_window_datum, DatumAnchor, DatumError, DatumOptions, DatumWindow, OverlapResidual,
    WindowDatum,
};

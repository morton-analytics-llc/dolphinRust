//! SBAS network inversion — port of `dolphin/timeseries.py`.
//!
//! Builds the `(n_ifgs, n_dates-1)` incidence matrix and solves `A φ = Δφ`:
//! weighted L2 least squares (via `faer`) and L1/ADMM (dolphin's default LAD).
//! Plus interferogram-network construction and linear velocity estimation.
//! Block-parallel.
#![warn(missing_docs)]

pub mod cycle_steps;
pub mod earthquake_steps;
pub mod integer_ambiguities;
pub mod inversion;
pub mod loop_closure;
pub mod loop_correction;
pub mod network;
pub mod reference;
pub mod temporal_smoothness;
pub mod velocity_model;

pub use cycle_steps::{
    detect_cycle_steps, detect_cycle_steps_with_junctions, neighbourhood_residuals,
    CycleStepDateSummary, CycleStepDetection, DEFAULT_CYCLE_STEP_HALF_WINDOW,
    DEFAULT_CYCLE_STEP_TOLERANCE_CYCLES, JUNCTION_SUPPORT_LOOK_RADII, MIN_CYCLE_STEP_NEIGHBOURS,
};
pub use integer_ambiguities::{
    invert_stack_l1_integer, round_ambiguities, IntegerAmbiguityError, IntegerL1Output,
};
pub use inversion::{
    estimate_velocity, estimate_velocity_with_diagnostics, estimate_velocity_with_precisions,
    estimate_velocity_with_uncertainty, get_incidence_matrix, invert_stack, invert_stack_l1,
    invert_stack_with_uncertainty, solve_pixel_with_covariance, L1Config, L2InversionOutput,
    PixelL2Solution, VelocityCadenceStatus, VelocityDiagnosticsOutput, VelocityOutput,
    VelocityUncertaintyStatus,
};
pub use loop_closure::{
    loop_closure_qc, mask_failed_loops, network_triplets, LoopClosureQc, LoopClosureShapeError,
    Triplet, DEFAULT_CLOSURE_TOLERANCE_CYCLES, MIN_ROOT_PIXELS,
};
pub use loop_correction::{
    check_correction_network, correct_loop_closure_errors, LoopClosureCorrection,
    LoopCorrectionError, PixelCorrection, MAX_CORRECTION_FRACTION_CYCLES,
};
pub use network::{build_network, network_components, NetworkConfig};
pub use reference::{
    reference_to_point, select_coherent_reference_point, select_dolphin_reference_point,
    select_reference_point, CoherentReference, COHERENT_SUPPORT_METHOD_VERSION,
    DOLPHIN_CANDIDATE_THRESHOLD,
};
pub use temporal_smoothness::{invert_stack_smoothed, TemporalSmoothness, TemporalSmoothnessError};
pub use velocity_model::{
    estimate_velocity_with_model, RelaxationTerm, VelocityModel, VelocityModelOutput,
};

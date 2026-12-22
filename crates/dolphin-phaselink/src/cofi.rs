//! COFI-PL — covariance-fitting phase linking (Vu, Breloy, Brigui, Yan, Ginolhac,
//! arXiv:2403.08646). **Not in dolphin**: a research estimator beside EVD/EMI.
//!
//! Phase linking as covariance fitting: find unit-modulus `w` (the torus `Tⁿ`)
//! so that `Ψ̃ ⊙ wwᴴ` best fits the coherence `C`, with `Ψ̃` the plug-in
//! coherence magnitude. Both fits reduce to a torus quadratic `min wᴴMw`:
//! * **LS** (Frobenius): `M = −C ⊙ |C|` (the phase-constrained EVD target);
//! * **KL** (Gaussian divergence): `M = Ψ̃⁻¹ ⊙ C`, `Ψ̃` regularized and thresholded
//!   exactly as EMI's `Γ` (the phase-only MLE that EMI relaxes).
//!
//! Solved by Majorization–Minimization: with `λ = λ_max(M)`, `λI − M ⪰ 0` gives
//! the monotone update `w ← exp(j∠((λI − M)w))`. The LS fit starts from the EVD
//! phase, the KL fit from the EMI phase; neither falls back — a singular `Ψ̃`
//! is an error for KL.

use dolphin_core::Cf64;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::error::Error;
use std::fmt::{Display, Formatter};

use crate::estimator::{
    has_complete_power, invert_spd, process_coherence_matrix, regularized_gamma,
    selfadjoint_eig_values,
};

/// Covariance-fitting criterion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CovarianceFit {
    /// Frobenius-norm fit, `‖C − |C| ⊙ wwᴴ‖²_F`.
    LeastSquares,
    /// Kullback–Leibler (Gaussian) fit with an EMI-style plug-in magnitude.
    KullbackLeibler {
        /// Magnitude regularization weight, `Ψ̃ ← (1−β)|C| + βI`.
        beta: f64,
        /// Magnitudes below this cutoff are fixed to zero.
        zero_correlation_threshold: f64,
    },
}

/// COFI-PL solver settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CofiParams {
    /// Covariance-fitting criterion.
    pub fit: CovarianceFit,
    /// Maximum MM iterations (at least one).
    pub max_iterations: usize,
    /// Stop once no phasor moves farther than this between iterations.
    pub tolerance: f64,
}

/// Per-pixel COFI-PL result.
#[derive(Debug, Clone)]
pub struct CofiEstimate {
    /// Unit-modulus linked phase referenced to `reference_idx`, length `nslc`.
    pub phase: Array1<Cf64>,
    /// Torus objective `wᴴMw` at `phase` (see [`cofi_objective`]).
    pub objective: f64,
    /// MM iterations taken.
    pub iterations: usize,
    /// Whether the step fell below `tolerance` within `max_iterations`.
    pub converged: bool,
}

/// Failure to run COFI-PL on one coherence matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CofiError {
    /// The coherence was not square, or the phase length did not match it.
    MatrixShapeMismatch,
    /// The reference index was outside the stack.
    ReferenceOutOfBounds,
    /// A diagonal power was missing (non-positive or non-finite).
    IncompletePower,
    /// The coherence or phase contained NaN or infinity.
    NonFiniteState,
    /// The KL plug-in magnitude `Ψ̃` could not be inverted.
    SingularCoherenceMagnitude,
    /// `max_iterations` was zero or `tolerance` was negative or non-finite.
    InvalidParameters,
}

impl Display for CofiError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::MatrixShapeMismatch => "COFI-PL matrix shape mismatch",
            Self::ReferenceOutOfBounds => "COFI-PL reference is out of bounds",
            Self::IncompletePower => "COFI-PL coherence has a missing diagonal power",
            Self::NonFiniteState => "COFI-PL state is non-finite",
            Self::SingularCoherenceMagnitude => "COFI-PL KL coherence magnitude is singular",
            Self::InvalidParameters => "COFI-PL solver parameters are invalid",
        };
        f.write_str(message)
    }
}

impl Error for CofiError {}

/// COFI-PL for one pixel, initialized from the EVD (LS) or EMI (KL) phase.
///
/// # Errors
/// Returns an error for invalid shapes, reference, power, parameters, or a
/// singular KL plug-in magnitude.
pub fn process_coherence_matrix_cofi(
    c: ArrayView2<Cf64>,
    params: &CofiParams,
    reference_idx: usize,
) -> Result<CofiEstimate, CofiError> {
    validate(c, params, reference_idx)?;
    let initial = match params.fit {
        CovarianceFit::LeastSquares => process_coherence_matrix(c, true, 0.0, 0.0, 0),
        CovarianceFit::KullbackLeibler {
            beta,
            zero_correlation_threshold,
        } => process_coherence_matrix(c, false, beta, zero_correlation_threshold, 0),
    };
    refine_phase_cofi(c, params, initial.phase.view(), reference_idx)
}

/// COFI-PL MM iterations from a caller-supplied initial phase (projected onto the torus).
///
/// # Errors
/// As [`process_coherence_matrix_cofi`], plus a mismatched or non-finite `initial`.
pub fn refine_phase_cofi(
    c: ArrayView2<Cf64>,
    params: &CofiParams,
    initial: ArrayView1<Cf64>,
    reference_idx: usize,
) -> Result<CofiEstimate, CofiError> {
    validate(c, params, reference_idx)?;
    if initial.len() != c.nrows() {
        return Err(CofiError::MatrixShapeMismatch);
    }
    if initial.iter().any(|z| !z.is_finite()) {
        return Err(CofiError::NonFiniteState);
    }
    let m = torus_matrix(c, params.fit)?;
    let shift = selfadjoint_eig_values(&m)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut phase = initial.mapv(|z| unit_or(z, Cf64::new(1.0, 0.0)));
    for iteration in 1..=params.max_iterations {
        let next = majorized_step(&m, shift, &phase);
        let step = (&next - &phase)
            .iter()
            .map(|z| z.norm())
            .fold(0.0, f64::max);
        phase = next;
        if step <= params.tolerance {
            return Ok(finish(&m, phase, iteration, true, reference_idx));
        }
    }
    Ok(finish(
        &m,
        phase,
        params.max_iterations,
        false,
        reference_idx,
    ))
}

/// Torus objective `wᴴMw` that the fit minimizes (`−wᴴ(C ⊙ |C|)w` for LS,
/// `wᴴ(Ψ̃⁻¹ ⊙ C)w` for KL); `phase` is used as given.
///
/// # Errors
/// Returns an error for a mismatched or non-finite input or a singular KL magnitude.
pub fn cofi_objective(
    c: ArrayView2<Cf64>,
    fit: CovarianceFit,
    phase: ArrayView1<Cf64>,
) -> Result<f64, CofiError> {
    if c.ncols() != c.nrows() || phase.len() != c.nrows() {
        return Err(CofiError::MatrixShapeMismatch);
    }
    if c.iter().chain(phase.iter()).any(|z| !z.is_finite()) {
        return Err(CofiError::NonFiniteState);
    }
    Ok(quadratic(&torus_matrix(c, fit)?, phase))
}

fn validate(
    c: ArrayView2<Cf64>,
    params: &CofiParams,
    reference_idx: usize,
) -> Result<(), CofiError> {
    if c.nrows() == 0 || c.ncols() != c.nrows() {
        return Err(CofiError::MatrixShapeMismatch);
    }
    if reference_idx >= c.nrows() {
        return Err(CofiError::ReferenceOutOfBounds);
    }
    if params.max_iterations == 0 || !(params.tolerance >= 0.0 && params.tolerance.is_finite()) {
        return Err(CofiError::InvalidParameters);
    }
    if !has_complete_power(c) {
        return Err(CofiError::IncompletePower);
    }
    match c.iter().all(|z| z.is_finite()) {
        true => Ok(()),
        false => Err(CofiError::NonFiniteState),
    }
}

/// `M` with the fit equal to `min_{w ∈ Tⁿ} wᴴMw`.
fn torus_matrix(c: ArrayView2<Cf64>, fit: CovarianceFit) -> Result<Array2<Cf64>, CofiError> {
    let (beta, zero_correlation_threshold) = match fit {
        CovarianceFit::LeastSquares => return Ok(c.mapv(|z| -z * z.norm())),
        CovarianceFit::KullbackLeibler {
            beta,
            zero_correlation_threshold,
        } => (beta, zero_correlation_threshold),
    };
    let gamma = regularized_gamma(c, beta, zero_correlation_threshold);
    let inverse = invert_spd(&gamma).ok_or(CofiError::SingularCoherenceMagnitude)?;
    Ok(Array2::from_shape_fn(c.dim(), |(i, j)| {
        c[(i, j)] * inverse[(i, j)]
    }))
}

/// One MM update `w ← exp(j∠((λI − M)w))`; a vanishing component keeps its phase.
fn majorized_step(m: &Array2<Cf64>, shift: f64, phase: &Array1<Cf64>) -> Array1<Cf64> {
    let majorizer = phase.mapv(|z| z * shift) - m.dot(phase);
    Array1::from_shape_fn(phase.len(), |i| unit_or(majorizer[i], phase[i]))
}

fn unit_or(z: Cf64, fallback: Cf64) -> Cf64 {
    let norm = z.norm();
    match norm > 0.0 {
        true => z / norm,
        false => fallback,
    }
}

fn quadratic(m: &Array2<Cf64>, w: ArrayView1<Cf64>) -> f64 {
    w.iter()
        .zip(m.dot(&w).iter())
        .map(|(a, b)| (a.conj() * b).re)
        .sum()
}

fn finish(
    m: &Array2<Cf64>,
    phase: Array1<Cf64>,
    iterations: usize,
    converged: bool,
    reference_idx: usize,
) -> CofiEstimate {
    let shift = phase[reference_idx].conj();
    let phase = phase.mapv(|z| z * shift);
    CofiEstimate {
        objective: quadratic(m, phase.view()),
        phase,
        iterations,
        converged,
    }
}

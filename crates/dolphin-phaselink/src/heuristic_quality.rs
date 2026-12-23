//! Heuristic phase-linking quality coefficients (Heimpel, Hajnsek, Frey,
//! arXiv:2510.24512v2). **Not in dolphin**: a research quality layer beside
//! temporal coherence and CRLB, valid for non-ML estimators where CRLB is not.
//!
//! Phase linking is a weighted rank-one fit of the unit-phasor matrix `Φ`
//! (`T = |T| ⊙ Φ`); an eigendecomposition (ED) estimator takes the extreme
//! eigenvector of `W ⊙ Φ`. Each coefficient lies in `[0, 1]`, 1 for a
//! noise-free consistent `T`, 0 for the behaviour expected under pure noise:
//! * **Goodness of fit** (Eqs. 3.10–3.12): the achieved objective `f` normalized
//!   to `F = (f − f_min) / (f_max − f_min)` with the Table 2 bounds, then
//!   rescaled above the empirical white-noise floor `F_noise(N, W)` (Eq. 3.13,
//!   Table 3 sigmoid fit).
//! * **Ambiguity** (Eq. 3.22): the primary `F⁽¹⁾` against the best solution
//!   orthogonal to it, which for ED is the second eigenvalue `F⁽²⁾`:
//!   `(F⁽¹⁾ − max(F⁽²⁾, F_noise)) / max(μ, F⁽¹⁾ − F_noise)`, `μ = 1/3`.
//! * **Closure phase** (Eqs. 3.14–3.17): mean `cos` of every triplet closure,
//!   equal- or coherence-weighted, from `T` alone (before phase linking).
//!
//! ED weightings covered (Table 1): EW (`W = 1`, angular synchronization) and
//! ML (`W = −|T|⁻¹ ⊙ |T|`, EMI). Not covered: dolphin's EVD weights
//! `|T| ⊙ |T|` have no published noise floor, and the published CW-ED (CAESAR)
//! floor is inconsistent with its own Table 2 bound — Monte Carlo white noise
//! reproduces it only with `f_max = N`, not `λ_max(|T|)` (e.g. N=10, W=50:
//! 0.086 vs the model's 0.085 with `N`, 0.67 with `λ_max(|T|)`), so pairing
//! them would score pure noise near 0.6 and break the `Σ = I ⇒ γ = 0` premise.

use dolphin_core::Cf64;
use faer::Mat;
use ndarray::{Array2, ArrayView2};
use std::error::Error;
use std::fmt::{Display, Formatter};

use crate::estimator::{has_complete_power, invert_spd, regularized_gamma, selfadjoint_eig_values};

/// Ambiguity dampening constant `μ` (Sec. 3.3, the paper's calibrated value).
pub const AMBIGUITY_DAMPENING: f64 = 1.0 / 3.0;

/// Weight matrix of an eigendecomposition phase-linking estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EigenWeighting {
    /// Equal weights: dominant eigenvector of the unit-phasor matrix `Φ`.
    Equal,
    /// Maximum-likelihood weights: least eigenvector of `Γ⁻¹ ⊙ T` (EMI), with
    /// `Γ` regularized and thresholded exactly as the EMI estimator does.
    MaximumLikelihood {
        /// Magnitude regularization weight, `Γ ← (1−β)|T| + βI`.
        beta: f64,
        /// Magnitudes below this cutoff are fixed to zero.
        zero_correlation_threshold: f64,
    },
}

/// Per-pixel goodness-of-fit and ambiguity coefficients of an ED estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeuristicQuality {
    /// Primary normalized objective `F⁽¹⁾` (Eq. 3.10).
    pub normalized_objective: f64,
    /// Normalized objective `F⁽²⁾` of the best orthogonal alternative.
    pub secondary_normalized_objective: f64,
    /// Expected `F` under white noise for this `(N, W)` (Eq. 3.13).
    pub noise_floor: f64,
    /// Goodness-of-fit coefficient `γ_GOF` in `[0, 1]` (Eq. 3.12).
    pub goodness_of_fit: f64,
    /// Ambiguity coefficient `γ_A` in `[0, 1]` (Eq. 3.22).
    pub ambiguity: f64,
}

/// Failure to compute a heuristic quality coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeuristicQualityError {
    /// The coherence matrix was not square.
    MatrixShapeMismatch,
    /// A diagonal power was missing (non-positive or non-finite).
    IncompletePower,
    /// The coherence contained NaN or infinity.
    NonFiniteState,
    /// The ML magnitude `Γ` could not be inverted.
    SingularCoherenceMagnitude,
    /// Closure phase needs at least three acquisitions.
    TooFewAcquisitions,
    /// `(N, W)` lies outside the range the noise-floor model was fitted on.
    OutsideNoiseFloorFit,
}

impl Display for HeuristicQualityError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::MatrixShapeMismatch => "heuristic quality coherence is not square",
            Self::IncompletePower => "heuristic quality coherence has a missing diagonal power",
            Self::NonFiniteState => "heuristic quality coherence is non-finite",
            Self::SingularCoherenceMagnitude => "heuristic quality ML magnitude is singular",
            Self::TooFewAcquisitions => "closure phase needs at least three acquisitions",
            Self::OutsideNoiseFloorFit => "stack size or looks outside the noise-floor fit",
        };
        f.write_str(message)
    }
}

impl Error for HeuristicQualityError {}

/// Table 3 parameters of `σ(α + β_s N^−p + β_w W^−q + β_sw N^−p W^−q)`.
struct NoiseFloorModel {
    alpha: f64,
    beta_stack: f64,
    stack_exponent: f64,
    beta_looks: f64,
    looks_exponent: f64,
    beta_interaction: f64,
}

const EQUAL_NOISE_FLOOR: NoiseFloorModel = NoiseFloorModel {
    alpha: -2.6572,
    beta_stack: 5.9320,
    stack_exponent: 0.32869,
    beta_looks: 4.3057,
    looks_exponent: 0.49705,
    beta_interaction: -5.7196,
};
const MAXIMUM_LIKELIHOOD_NOISE_FLOOR: NoiseFloorModel = NoiseFloorModel {
    alpha: -1.4451,
    beta_stack: 5.9659,
    stack_exponent: 0.44218,
    beta_looks: 8.3068,
    looks_exponent: 0.45487,
    beta_interaction: -10.9316,
};

/// Fitted stack sizes `N` (Sec. 3.1).
const FITTED_STACK_SIZES: std::ops::RangeInclusive<usize> = 4..=100;
/// Fitted sample sizes `W` (Sec. 3.1); ML methods additionally need `W ≥ 3N`.
const FITTED_LOOKS: std::ops::RangeInclusive<usize> = 9..=7000;

impl NoiseFloorModel {
    fn evaluate(&self, nslc: usize, num_looks: usize) -> f64 {
        let stack_term = (nslc as f64).powf(-self.stack_exponent);
        let looks_term = (num_looks as f64).powf(-self.looks_exponent);
        let logit = self.alpha
            + self.beta_stack * stack_term
            + self.beta_looks * looks_term
            + self.beta_interaction * stack_term * looks_term;
        1.0 / (1.0 + (-logit).exp())
    }
}

/// Expected normalized objective `F` of an ED estimator under white noise
/// (`Σ = I`) for `nslc` acquisitions and `num_looks` samples (Eq. 3.13).
///
/// # Errors
/// [`HeuristicQualityError::OutsideNoiseFloorFit`] outside the fitted
/// `4 ≤ N ≤ 100`, `9 ≤ W ≤ 7000` (and `W ≥ 3N` for ML) — no extrapolation.
pub fn noise_floor(
    weighting: EigenWeighting,
    nslc: usize,
    num_looks: usize,
) -> Result<f64, HeuristicQualityError> {
    let in_range = FITTED_STACK_SIZES.contains(&nslc) && FITTED_LOOKS.contains(&num_looks);
    let model = match weighting {
        EigenWeighting::Equal => &EQUAL_NOISE_FLOOR,
        EigenWeighting::MaximumLikelihood { .. } if num_looks < 3 * nslc => {
            return Err(HeuristicQualityError::OutsideNoiseFloorFit)
        }
        EigenWeighting::MaximumLikelihood { .. } => &MAXIMUM_LIKELIHOOD_NOISE_FLOOR,
    };
    match in_range {
        true => Ok(model.evaluate(nslc, num_looks)),
        false => Err(HeuristicQualityError::OutsideNoiseFloorFit),
    }
}

/// Goodness-of-fit and ambiguity coefficients of the ED estimator `weighting`
/// for one pixel's coherence matrix estimated from `num_looks` samples.
///
/// # Errors
/// Returns an error for a non-square, non-finite or power-incomplete matrix,
/// a singular ML magnitude, or `(N, W)` outside the noise-floor fit.
pub fn eigen_quality(
    c: ArrayView2<Cf64>,
    weighting: EigenWeighting,
    num_looks: usize,
) -> Result<HeuristicQuality, HeuristicQualityError> {
    validate(c)?;
    let floor = noise_floor(weighting, c.nrows(), num_looks)?;
    let objective = eigen_objective(c, weighting)?;
    let primary = objective.normalize(objective.primary);
    let secondary = objective.normalize(objective.secondary);
    Ok(HeuristicQuality {
        normalized_objective: primary,
        secondary_normalized_objective: secondary,
        noise_floor: floor,
        goodness_of_fit: ((primary - floor) / (1.0 - floor)).clamp(0.0, 1.0),
        ambiguity: ambiguity(primary, secondary, floor),
    })
}

/// Eq. 3.22, clamped to `[0, 1]` (the numerator never exceeds the denominator).
fn ambiguity(primary: f64, secondary: f64, floor: f64) -> f64 {
    let margin = primary - secondary.max(floor);
    (margin / AMBIGUITY_DAMPENING.max(primary - floor)).clamp(0.0, 1.0)
}

/// Best and second-best ED objective with the Table 2 bounds.
struct EigenObjective {
    primary: f64,
    secondary: f64,
    upper: f64,
    lower: f64,
}

impl EigenObjective {
    /// Eq. 3.10; a degenerate span (e.g. `T = I`) carries no fit information.
    fn normalize(&self, value: f64) -> f64 {
        let span = self.upper - self.lower;
        match span > f64::EPSILON {
            true => (value - self.lower) / span,
            false => 0.0,
        }
    }
}

fn eigen_objective(
    c: ArrayView2<Cf64>,
    weighting: EigenWeighting,
) -> Result<EigenObjective, HeuristicQualityError> {
    let n = c.nrows() as f64;
    let (matrix, upper, lower) = match weighting {
        EigenWeighting::Equal => (c.mapv(unit_phasor), n, 1.0),
        EigenWeighting::MaximumLikelihood {
            beta,
            zero_correlation_threshold,
        } => maximum_likelihood_matrix(c, beta, zero_correlation_threshold)?,
    };
    let (primary, secondary) = largest_two(&matrix);
    Ok(EigenObjective {
        primary,
        secondary,
        upper,
        lower,
    })
}

/// `(−Γ⁻¹ ⊙ T, f_max = −1, f_min = tr(−Γ⁻¹ ⊙ T) / N)`.
fn maximum_likelihood_matrix(
    c: ArrayView2<Cf64>,
    beta: f64,
    zero_correlation_threshold: f64,
) -> Result<(Array2<Cf64>, f64, f64), HeuristicQualityError> {
    let gamma = regularized_gamma(c, beta, zero_correlation_threshold);
    let gamma_inv: Mat<f64> =
        invert_spd(&gamma).ok_or(HeuristicQualityError::SingularCoherenceMagnitude)?;
    let matrix = Array2::from_shape_fn(c.dim(), |(i, j)| -c[(i, j)] * gamma_inv[(i, j)]);
    let lower = matrix.diag().iter().map(|z| z.re).sum::<f64>() / c.nrows() as f64;
    Ok((matrix, -1.0, lower))
}

/// The two largest eigenvalues of a Hermitian matrix (`N ≥ 2`).
fn largest_two(matrix: &Array2<Cf64>) -> (f64, f64) {
    let mut values = selfadjoint_eig_values(matrix);
    values.sort_by(|a, b| b.total_cmp(a));
    (values[0], values[1])
}

/// `Φ_ij = exp(i∠T_ij)`, or 1 where `T_ij = 0` (Eq. 2.8).
fn unit_phasor(z: Cf64) -> Cf64 {
    Cf64::from_polar(1.0, wrapped_phase(z))
}

fn wrapped_phase(z: Cf64) -> f64 {
    match z.norm() > 0.0 {
        true => z.arg(),
        false => 0.0,
    }
}

/// Equal-weighted closure-phase coefficient `γ_CP` (Eqs. 3.14, 3.17): the mean
/// `cos` of every triplet closure `φ_ij + φ_jk − φ_ik`, floored at 0.
///
/// # Errors
/// Returns an error for a non-square, non-finite or power-incomplete matrix,
/// or fewer than three acquisitions.
pub fn closure_phase_coefficient(c: ArrayView2<Cf64>) -> Result<f64, HeuristicQualityError> {
    validate_closure(c)?;
    let (sum, count) = triplets(c.nrows()).fold((0.0, 0.0), |(sum, count), (i, j, k)| {
        let closure =
            wrapped_phase(c[(i, j)]) + wrapped_phase(c[(j, k)]) - wrapped_phase(c[(i, k)]);
        (sum + closure.cos(), count + 1.0)
    });
    Ok((sum / count).max(0.0))
}

/// Coherence-weighted closure-phase coefficient `γ_CPw` (Eqs. 3.16, 3.17):
/// `Σ Re(T_ij T_jk T_ki) / Σ |T_ij T_jk T_ki|`, floored at 0.
///
/// # Errors
/// Returns an error for a non-square, non-finite or power-incomplete matrix,
/// or fewer than three acquisitions.
pub fn weighted_closure_phase_coefficient(
    c: ArrayView2<Cf64>,
) -> Result<f64, HeuristicQualityError> {
    validate_closure(c)?;
    let (real, weight) = triplets(c.nrows()).fold((0.0, 0.0), |(real, weight), (i, j, k)| {
        let product = c[(i, j)] * c[(j, k)] * c[(i, k)].conj();
        (real + product.re, weight + product.norm())
    });
    match weight > 0.0 {
        true => Ok((real / weight).max(0.0)),
        false => Ok(0.0),
    }
}

/// Every index triplet `i < j < k`.
fn triplets(n: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).flat_map(move |j| (j + 1..n).map(move |k| (i, j, k))))
}

fn validate_closure(c: ArrayView2<Cf64>) -> Result<(), HeuristicQualityError> {
    validate(c)?;
    match c.nrows() >= 3 {
        true => Ok(()),
        false => Err(HeuristicQualityError::TooFewAcquisitions),
    }
}

fn validate(c: ArrayView2<Cf64>) -> Result<(), HeuristicQualityError> {
    if c.nrows() != c.ncols() {
        return Err(HeuristicQualityError::MatrixShapeMismatch);
    }
    if !c.iter().all(|z| z.is_finite()) {
        return Err(HeuristicQualityError::NonFiniteState);
    }
    match has_complete_power(c) {
        true => Ok(()),
        false => Err(HeuristicQualityError::IncompletePower),
    }
}

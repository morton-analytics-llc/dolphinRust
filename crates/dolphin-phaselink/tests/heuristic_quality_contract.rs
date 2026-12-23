//! Heuristic phase-linking quality coefficients contract — issue #145.
//!
//! No dolphin oracle exists (dolphin ships temporal coherence and CRLB only), so
//! the contract is analytic plus the paper's own published noise-floor fit
//! (Heimpel, Hajnsek, Frey, arXiv:2510.24512v2):
//!
//! * Consistent coherence `T = Γ ⊙ θθᴴ` (Eq. 3.4): the goodness-of-fit
//!   coefficient is exactly 1 for both covered eigendecomposition weightings
//!   (EW: `Φ = θθᴴ` has `λ_max = N`; ML: `λ_min(Γ⁻¹ ⊙ Γ) = 1` by Fiedler, so
//!   `λ_max(−Γ⁻¹ ⊙ T) = −1`), and both closure-phase coefficients are exactly 1.
//! * EW on a consistent `T`: `Φ` is rank one, `λ₂ = 0`, so `F⁽²⁾ = −1/(N−1)`
//!   lies below the noise floor and the ambiguity coefficient is exactly 1.
//! * Two mutually incoherent but internally consistent blocks with identical
//!   magnitudes: ML `Γ⁻¹ ⊙ Γ` is block diagonal with `λ = 1` twice, so
//!   `F⁽¹⁾ = F⁽²⁾ = 1` — a perfect fit that is completely ambiguous, `γ_A = 0`.
//! * Hand-computed closure triplets (Eqs. 3.14, 3.16, 3.17).
//! * Monte Carlo white noise (`Σ = I`, Eq. 3.11): the mean normalized objective
//!   `F` matches the paper's Table 3 sigmoid noise-floor model.
//!
//! Tolerances: 1e-9 on the noiseless analytic fixtures; 0.02 absolute on the
//! Monte Carlo noise floor (3x the largest published fit RMSE, 6.4e-3, with a
//! Monte Carlo standard error below 2e-3 at 2000 trials).

use std::f64::consts::{PI, TAU};

use dolphin_core::Cf64;
use dolphin_phaselink::{
    closure_phase_coefficient, eigen_quality, noise_floor, weighted_closure_phase_coefficient,
    EigenWeighting, HeuristicQualityError,
};
use ndarray::Array2;

const ML_EXACT: EigenWeighting = EigenWeighting::MaximumLikelihood {
    beta: 0.0,
    zero_correlation_threshold: 0.0,
};
/// The paper's ML regularization (Sec. 4.2, spectral regularization β = 1e-4).
const ML_PAPER: EigenWeighting = EigenWeighting::MaximumLikelihood {
    beta: 1e-4,
    zero_correlation_threshold: 0.0,
};
const ALL_WEIGHTINGS: [EigenWeighting; 2] = [EigenWeighting::Equal, ML_EXACT];

fn phases(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.7 * i as f64 - 0.05 * (i * i) as f64)
        .collect()
}

/// `Γ ⊙ θθᴴ` for a real magnitude function `Γ(i, j)`.
fn consistent(n: usize, magnitude: impl Fn(usize, usize) -> f64) -> Array2<Cf64> {
    let theta = phases(n);
    Array2::from_shape_fn((n, n), |(i, j)| {
        Cf64::from_polar(magnitude(i, j), theta[i] - theta[j])
    })
}

fn ar1(n: usize, rho: f64) -> Array2<Cf64> {
    consistent(n, |i, j| rho.powi(i.abs_diff(j) as i32))
}

fn equicorrelated(n: usize, rho: f64) -> Array2<Cf64> {
    consistent(n, |i, j| if i == j { 1.0 } else { rho })
}

#[test]
fn consistent_coherence_has_unit_goodness_of_fit() {
    let c = ar1(10, 0.8);
    for weighting in ALL_WEIGHTINGS {
        let quality = eigen_quality(c.view(), weighting, 50).unwrap();
        assert!(
            (quality.normalized_objective - 1.0).abs() < 1e-9,
            "{weighting:?}: F = {}",
            quality.normalized_objective
        );
        assert!(
            (quality.goodness_of_fit - 1.0).abs() < 1e-9,
            "{weighting:?}: gamma_GOF = {}",
            quality.goodness_of_fit
        );
    }
}

#[test]
fn consistent_coherence_has_unit_closure_coefficients() {
    let c = ar1(10, 0.8);
    assert!((closure_phase_coefficient(c.view()).unwrap() - 1.0).abs() < 1e-9);
    assert!((weighted_closure_phase_coefficient(c.view()).unwrap() - 1.0).abs() < 1e-9);
}

#[test]
fn distinguished_solution_has_unit_ambiguity_coefficient() {
    let quality = eigen_quality(equicorrelated(10, 0.6).view(), EigenWeighting::Equal, 50).unwrap();
    assert!(quality.secondary_normalized_objective < quality.noise_floor);
    assert!(1.0 - quality.noise_floor >= 1.0 / 3.0);
    assert!(
        (quality.ambiguity - 1.0).abs() < 1e-9,
        "gamma_A = {}",
        quality.ambiguity
    );
}

#[test]
fn rank_one_secondary_objective_is_analytic() {
    // EW: λ₂(θθᴴ) = 0, f_min = 1, f_max = N.
    let n = 10;
    let quality = eigen_quality(ar1(n, 0.8).view(), EigenWeighting::Equal, 50).unwrap();
    let expected = -1.0 / (n - 1) as f64;
    assert!((quality.secondary_normalized_objective - expected).abs() < 1e-9);
}

#[test]
fn perfectly_fit_but_ambiguous_blocks_have_zero_ambiguity_coefficient() {
    let block_magnitude = |i: usize, j: usize| match (i / 3 == j / 3, i == j) {
        (_, true) => 1.0,
        (true, false) => 0.5,
        (false, false) => 0.0,
    };
    let c = consistent(6, block_magnitude);
    let quality = eigen_quality(c.view(), ML_EXACT, 50).unwrap();
    assert!((quality.goodness_of_fit - 1.0).abs() < 1e-9);
    assert!((quality.secondary_normalized_objective - 1.0).abs() < 1e-9);
    assert!(
        quality.ambiguity.abs() < 1e-9,
        "gamma_A = {}",
        quality.ambiguity
    );
}

fn polar_matrix(n: usize, upper: &[((usize, usize), f64, f64)]) -> Array2<Cf64> {
    let mut c = Array2::from_elem((n, n), Cf64::new(0.0, 0.0));
    (0..n).for_each(|i| c[(i, i)] = Cf64::new(1.0, 0.0));
    for &((i, j), magnitude, phase) in upper {
        c[(i, j)] = Cf64::from_polar(magnitude, phase);
        c[(j, i)] = c[(i, j)].conj();
    }
    c
}

#[test]
fn single_triplet_closure_coefficient_is_cosine_of_closure() {
    let c = polar_matrix(
        3,
        &[((0, 1), 0.9, 0.3), ((1, 2), 0.5, 0.4), ((0, 2), 0.7, 0.2)],
    );
    let expected = 0.5_f64.cos();
    assert!((closure_phase_coefficient(c.view()).unwrap() - expected).abs() < 1e-12);
    assert!((weighted_closure_phase_coefficient(c.view()).unwrap() - expected).abs() < 1e-12);
}

#[test]
fn opposed_closure_clamps_to_zero() {
    let c = polar_matrix(
        3,
        &[
            ((0, 1), 0.9, PI / 2.0),
            ((1, 2), 0.5, PI / 2.0),
            ((0, 2), 0.7, 0.0),
        ],
    );
    assert_eq!(closure_phase_coefficient(c.view()).unwrap(), 0.0);
    assert_eq!(weighted_closure_phase_coefficient(c.view()).unwrap(), 0.0);
}

#[test]
fn weighted_closure_discounts_decorrelated_triplets() {
    // Triplets (0,1,2) and (0,1,3) close; (0,2,3) and (1,2,3) close to π through
    // the weak pair (2,3). Equal weights cancel to 0; coherence weights give
    // (2·0.729 − 2·0.162) / (2·0.729 + 2·0.162) = 7/11.
    let strong = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)].map(|pair| (pair, 0.9, 0.0));
    let mut upper = strong.to_vec();
    upper.push(((2, 3), 0.2, PI));
    let c = polar_matrix(4, &upper);
    assert!(closure_phase_coefficient(c.view()).unwrap().abs() < 1e-12);
    let weighted = weighted_closure_phase_coefficient(c.view()).unwrap();
    assert!((weighted - 7.0 / 11.0).abs() < 1e-12, "{weighted}");
}

/// Deterministic xorshift64* + Box–Muller circular Gaussian.
struct Gaussian(u64);

impl Gaussian {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn complex(&mut self) -> Cf64 {
        let radius = (-self.uniform().ln()).sqrt();
        Cf64::from_polar(radius, TAU * self.uniform())
    }
}

/// Sample coherence (Eq. 2.2) of `looks` white circular-Gaussian looks.
fn white_noise_coherence(rng: &mut Gaussian, n: usize, looks: usize) -> Array2<Cf64> {
    let samples: Vec<Vec<Cf64>> = (0..looks)
        .map(|_| (0..n).map(|_| rng.complex()).collect())
        .collect();
    let numerator = Array2::from_shape_fn((n, n), |(i, j)| {
        samples.iter().map(|z| z[i] * z[j].conj()).sum::<Cf64>()
    });
    Array2::from_shape_fn((n, n), |(i, j)| {
        numerator[(i, j)] / (numerator[(i, i)].re * numerator[(j, j)].re).sqrt()
    })
}

fn mean_noise_objective(weighting: EigenWeighting, n: usize, looks: usize) -> f64 {
    const TRIALS: usize = 2000;
    let mut rng = Gaussian(0x9E37_79B9_7F4A_7C15 ^ (n * 7919 + looks) as u64);
    let total: f64 = (0..TRIALS)
        .map(|_| {
            let c = white_noise_coherence(&mut rng, n, looks);
            eigen_quality(c.view(), weighting, looks)
                .unwrap()
                .normalized_objective
        })
        .sum();
    total / TRIALS as f64
}

#[test]
fn white_noise_objective_matches_published_noise_floor() {
    let weightings = [EigenWeighting::Equal, ML_PAPER];
    let cases = weightings
        .into_iter()
        .flat_map(|weighting| [(10, 50), (30, 200)].map(|(n, looks)| (weighting, n, looks)));
    for (weighting, n, looks) in cases {
        let simulated = mean_noise_objective(weighting, n, looks);
        let model = noise_floor(weighting, n, looks).unwrap();
        assert!(
            (simulated - model).abs() < 0.02,
            "{weighting:?} N={n} W={looks}: simulated {simulated:.4} vs model {model:.4}"
        );
    }
}

#[test]
fn noise_floor_rejects_stacks_outside_the_fitted_range() {
    let outside = [(3, 50), (101, 50), (10, 8), (10, 7001)];
    for (n, looks) in outside {
        assert_eq!(
            noise_floor(EigenWeighting::Equal, n, looks),
            Err(HeuristicQualityError::OutsideNoiseFloorFit)
        );
    }
    // ML methods were only fitted for W ≥ 3N.
    assert_eq!(
        noise_floor(ML_PAPER, 20, 59),
        Err(HeuristicQualityError::OutsideNoiseFloorFit)
    );
    assert!(noise_floor(ML_PAPER, 20, 60).is_ok());
}

#[test]
fn invalid_coherence_is_an_error() {
    let rectangular = Array2::from_elem((3, 4), Cf64::new(1.0, 0.0));
    assert_eq!(
        eigen_quality(rectangular.view(), EigenWeighting::Equal, 50).unwrap_err(),
        HeuristicQualityError::MatrixShapeMismatch
    );
    let mut missing_power = ar1(5, 0.8);
    missing_power[(2, 2)] = Cf64::new(0.0, 0.0);
    assert_eq!(
        eigen_quality(missing_power.view(), EigenWeighting::Equal, 50).unwrap_err(),
        HeuristicQualityError::IncompletePower
    );
    let pair = ar1(2, 0.8);
    assert_eq!(
        closure_phase_coefficient(pair.view()),
        Err(HeuristicQualityError::TooFewAcquisitions)
    );
}

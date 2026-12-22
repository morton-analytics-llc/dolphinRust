//! COFI-PL (covariance-fitting phase linking) contract — issue #106.
//!
//! No dolphin oracle exists (dolphin ships EVD/EMI only), so the contract is
//! analytic (Vu, Breloy, Brigui, Yan, Ginolhac, arXiv:2403.08646):
//!
//! * Structured coherence `C = Ψ ⊙ θθᴴ` (real SPD `Ψ`, unit-modulus `θ`):
//!   - KL fit minimizes `wᴴ(Ψ⁻¹ ⊙ C)w` over the torus. With `u = θ̄ ⊙ w` this is
//!     `uᴴ(Ψ⁻¹ ⊙ Ψ)u ≥ n` (Fiedler: `Ψ⁻¹ ⊙ Ψ ⪰ I`, and its row sums are 1), with
//!     equality only at `u = 1` ⇒ the optimum is `w = θ` with objective exactly `n`.
//!   - LS fit maximizes `wᴴ(Ψ ⊙ C)w`; `Ψ ⊙ Ψ` is elementwise non-negative, so the
//!     torus optimum is again `w = θ`, objective `−Σ Ψᵢⱼ²`.
//!     Both are recovered from an uninformative all-zero-phase start.
//! * Sample coherence from simulated circular-Gaussian looks: the MM iterate is a
//!   first-order stationary point of the torus problem
//!   (`Im(w̄ᵢ (Mw)ᵢ) = 0` for every `i`), and MM never increases the objective
//!   over its EVD/EMI initializer.
//!
//! Tolerances: phase 1e-6 rad and objective 1e-9 (noiseless fixtures);
//! stationarity residual 1e-6 (noisy fixtures, MM tolerance 1e-12).

use std::f64::consts::TAU;

use dolphin_core::Cf64;
use dolphin_phaselink::{
    cofi_objective, process_coherence_matrix, process_coherence_matrix_cofi, refine_phase_cofi,
    CofiError, CofiParams, CovarianceFit,
};
use faer::prelude::SolverCore;
use faer::{Mat, Side};
use ndarray::{Array1, Array2};

const N: usize = 8;
const RHO: f64 = 0.7;
const KL: CovarianceFit = CovarianceFit::KullbackLeibler {
    beta: 0.0,
    zero_correlation_threshold: 0.0,
};

fn params(fit: CovarianceFit) -> CofiParams {
    CofiParams {
        fit,
        max_iterations: 10_000,
        tolerance: 1e-12,
    }
}

fn ramp() -> Vec<f64> {
    (0..N)
        .map(|i| 0.5 * i as f64 + 0.3 * (i * i) as f64)
        .collect()
}

fn kms(i: usize, j: usize) -> f64 {
    RHO.powi(i.abs_diff(j) as i32)
}

fn structured_coherence(theta: &[f64]) -> Array2<Cf64> {
    Array2::from_shape_fn((N, N), |(i, j)| {
        Cf64::from_polar(kms(i, j), theta[i] - theta[j])
    })
}

fn wrap(d: f64) -> f64 {
    let w = d.rem_euclid(TAU);
    if w > TAU / 2.0 {
        w - TAU
    } else {
        w
    }
}

fn assert_recovers(phase: &Array1<Cf64>, theta: &[f64], reference_idx: usize) {
    for (i, &th) in theta.iter().enumerate() {
        assert!((phase[i].norm() - 1.0).abs() < 1e-12, "idx {i} not unit");
        let want = th - theta[reference_idx];
        let error = wrap(phase[i].arg() - want).abs();
        assert!(error < 1e-6, "idx {i}: phase error {error} rad");
    }
}

fn zero_start() -> Array1<Cf64> {
    Array1::from_elem(N, Cf64::new(1.0, 0.0))
}

#[test]
fn kl_fit_recovers_structured_phase_with_fiedler_bound() {
    let theta = ramp();
    let c = structured_coherence(&theta);
    let est = refine_phase_cofi(c.view(), &params(KL), zero_start().view(), 2).unwrap();
    assert!(est.converged, "MM did not converge in {}", est.iterations);
    assert_recovers(&est.phase, &theta, 2);
    assert!(
        (est.objective - N as f64).abs() < 1e-9,
        "KL objective {} != n",
        est.objective
    );
}

#[test]
fn ls_fit_recovers_structured_phase() {
    let theta = ramp();
    let c = structured_coherence(&theta);
    let fit = CovarianceFit::LeastSquares;
    let est = refine_phase_cofi(c.view(), &params(fit), zero_start().view(), 0).unwrap();
    assert!(est.converged, "MM did not converge in {}", est.iterations);
    assert_recovers(&est.phase, &theta, 0);
    let want: f64 = -(0..N)
        .flat_map(|i| (0..N).map(move |j| kms(i, j).powi(2)))
        .sum::<f64>();
    assert!(
        (est.objective - want).abs() < 1e-9,
        "{} != {want}",
        est.objective
    );
}

#[test]
fn default_initializer_recovers_structured_phase() {
    let theta = ramp();
    let c = structured_coherence(&theta);
    for fit in [KL, CovarianceFit::LeastSquares] {
        let est = process_coherence_matrix_cofi(c.view(), &params(fit), 0).unwrap();
        assert_recovers(&est.phase, &theta, 0);
    }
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

/// One AR(1)/KMS circular-Gaussian look carrying phase `theta`.
fn ar1_look(rng: &mut Gaussian, theta: &[f64]) -> Vec<Cf64> {
    let innovation = (1.0 - RHO * RHO).sqrt();
    let mut look = vec![rng.complex()];
    (1..N).for_each(|i| look.push(look[i - 1] * RHO + rng.complex() * innovation));
    look.iter()
        .zip(theta)
        .map(|(z, th)| z * Cf64::from_polar(1.0, *th))
        .collect()
}

/// Sample coherence of `looks` AR(1)/KMS looks with phase `theta`.
fn sample_coherence(theta: &[f64], looks: usize, seed: u64) -> Array2<Cf64> {
    let mut rng = Gaussian(seed);
    let samples: Vec<Vec<Cf64>> = (0..looks).map(|_| ar1_look(&mut rng, theta)).collect();
    let numerator = Array2::from_shape_fn((N, N), |(i, j)| {
        samples.iter().map(|z| z[i] * z[j].conj()).sum::<Cf64>()
    });
    Array2::from_shape_fn((N, N), |(i, j)| {
        numerator[(i, j)] / (numerator[(i, i)].re * numerator[(j, j)].re).sqrt()
    })
}

/// `M` such that the fit minimizes `wᴴMw`: `−C ⊙ |C|` (LS) or `|C|⁻¹ ⊙ C` (KL, β=0).
fn torus_matrix(c: &Array2<Cf64>, fit: CovarianceFit) -> Array2<Cf64> {
    match fit {
        CovarianceFit::LeastSquares => c.mapv(|z| -z * z.norm()),
        CovarianceFit::KullbackLeibler { .. } => {
            let gamma = Mat::from_fn(N, N, |i, j| c[(i, j)].norm());
            let inverse = gamma.cholesky(Side::Lower).unwrap().inverse();
            Array2::from_shape_fn((N, N), |(i, j)| c[(i, j)] * inverse[(i, j)])
        }
    }
}

fn quadratic(m: &Array2<Cf64>, w: &Array1<Cf64>) -> f64 {
    w.mapv(|z| z.conj()).dot(&m.dot(w)).re
}

fn unit(phase: &Array1<Cf64>) -> Array1<Cf64> {
    phase.mapv(|z| z / z.norm())
}

fn assert_stationary_descent(c: &Array2<Cf64>, fit: CovarianceFit, use_evd: bool, seed: u64) {
    let m = torus_matrix(c, fit);
    let est = process_coherence_matrix_cofi(c.view(), &params(fit), 0).unwrap();
    assert!(est.converged, "seed {seed}: {} iterations", est.iterations);
    let gradient = m.dot(&est.phase);
    let residual = est
        .phase
        .iter()
        .zip(gradient.iter())
        .map(|(w, g)| (w.conj() * g).im.abs())
        .fold(0.0, f64::max);
    assert!(residual < 1e-6, "seed {seed} {fit:?}: residual {residual}");
    let objective = quadratic(&m, &est.phase);
    let scale = objective.abs().max(1.0);
    assert!((objective - est.objective).abs() < 1e-9 * scale);
    let reported = cofi_objective(c.view(), fit, est.phase.view()).unwrap();
    assert!((reported - objective).abs() < 1e-9 * scale);
    let initial = process_coherence_matrix(c.view(), use_evd, 0.0, 0.0, 0);
    let start = quadratic(&m, &unit(&initial.phase));
    assert!(
        objective <= start + 1e-9 * scale,
        "seed {seed} {fit:?}: MM raised objective {start} -> {objective}"
    );
}

#[test]
fn mm_reaches_a_torus_stationary_point_without_increasing_the_objective() {
    let theta = ramp();
    for seed in 1..=20u64 {
        let c = sample_coherence(&theta, 30, seed);
        assert_stationary_descent(&c, KL, false, seed);
        assert_stationary_descent(&c, CovarianceFit::LeastSquares, true, seed);
    }
}

#[test]
fn rejects_invalid_inputs() {
    let c = structured_coherence(&ramp());
    let p = params(KL);
    assert_eq!(
        process_coherence_matrix_cofi(c.view(), &p, N).unwrap_err(),
        CofiError::ReferenceOutOfBounds
    );
    let short = Array1::from_elem(N - 1, Cf64::new(1.0, 0.0));
    assert_eq!(
        refine_phase_cofi(c.view(), &p, short.view(), 0).unwrap_err(),
        CofiError::MatrixShapeMismatch
    );
    let mut dead = c.clone();
    dead[(3, 3)] = Cf64::new(0.0, 0.0);
    assert_eq!(
        process_coherence_matrix_cofi(dead.view(), &p, 0).unwrap_err(),
        CofiError::IncompletePower
    );
    // Rank-one unit coherence: |C| is all-ones and cannot be inverted for the KL fit.
    let theta = ramp();
    let rank_one =
        Array2::from_shape_fn((N, N), |(i, j)| Cf64::from_polar(1.0, theta[i] - theta[j]));
    assert_eq!(
        process_coherence_matrix_cofi(rank_one.view(), &p, 0).unwrap_err(),
        CofiError::SingularCoherenceMagnitude
    );
    let no_iterations = CofiParams {
        max_iterations: 0,
        ..p
    };
    assert_eq!(
        process_coherence_matrix_cofi(c.view(), &no_iterations, 0).unwrap_err(),
        CofiError::InvalidParameters
    );
}

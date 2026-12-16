//! Shape-consistency SHP refinement contract (issue #109).
//!
//! Analytic: (1) the shape-test threshold `c` must put exactly `α` of the
//! CACG statistic `t = z̃ᴴ Σ⁻¹ z̃` above it, checked against the closed-form tail
//! of a weighted sum of exponentials (`|P(t > c) − α| ≤ 1e-8`); (2) Tyler's
//! shape matrix must be a fixed point of its own equation (residual ≤ 1e-8),
//! independent of per-pixel scale (≤ 1e-9), and consistent for compound-Gaussian
//! samples of a known shape (relative Frobenius error ≤ 0.1 at K = 4000).
//!
//! Synthetic window (the #109 research setup, coherence
//! `(1 − η∞) ζ^|i−j| + η∞`): a coherent center class A (ζ = .95, η∞ = .2)
//! among neighbors half of which are class B (ζ = .6, η∞ = .05) with the same unit mean power, so the same amplitude
//! statistics, and a 3 rad phase ramp. GLRT cannot tell B from A; the refinement
//! must reject B (≤ 15% of GLRT-kept B survive) while keeping A (≥ 90%), never
//! add a neighbor GLRT rejected, and reject 2–10% of a homogeneous window
//! (nominal α = 0.05).

use dolphin_core::{Cf64, HalfWindow, Strides};
use dolphin_shp::{estimate_neighbors_glrt, refine_neighbors_shape, shape_threshold, tyler_shape};
use ndarray::{s, Array2, Array3, Array4, Axis};

const NSLC: usize = 15;
const HALF: HalfWindow = HalfWindow { y: 7, x: 14 };
const SHAPE: (usize, usize) = (15, 29);
/// One output pixel per window: center (7, 14).
const ONE_CENTER: Strides = Strides { y: 15, x: 29 };
const GLRT_ALPHA: f64 = 0.001;
const SHAPE_ALPHA: f64 = 0.05;
const TRIALS: u64 = 40;

// ------------------------------- deterministic noise -------------------------

struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Circular complex Gaussian with unit variance.
    fn complex_gauss(&mut self) -> Cf64 {
        Cf64::new(self.gauss(), self.gauss()) * std::f64::consts::FRAC_1_SQRT_2
    }
}

// ------------------------------- synthetic classes ---------------------------

/// The #106/#109 research coherence model `(1 − η∞) ζ^|i−j| + η∞`.
fn coherence(nslc: usize, zeta: f64, eta_inf: f64) -> Array2<f64> {
    Array2::from_shape_fn((nslc, nslc), |(i, j)| {
        (1.0 - eta_inf) * zeta.powi(i.abs_diff(j) as i32) + eta_inf
    })
}

fn cholesky(m: &Array2<f64>) -> Array2<f64> {
    let n = m.nrows();
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| l[(i, k)] * l[(j, k)]).sum();
            l[(i, j)] = match i == j {
                true => (m[(i, i)] - dot).sqrt(),
                false => (m[(i, j)] - dot) / l[(j, j)],
            };
        }
    }
    l
}

/// One pixel's `nslc` dates drawn with covariance `L Lᵀ` and a phase history.
fn draw(rng: &mut SplitMix, chol: &Array2<f64>, phase: &[f64]) -> Vec<Cf64> {
    let n = chol.nrows();
    let w: Vec<Cf64> = (0..n).map(|_| rng.complex_gauss()).collect();
    (0..n)
        .map(|i| {
            let z: Cf64 = (0..=i).map(|k| w[k] * chol[(i, k)]).sum();
            z * Cf64::from_polar(1.0, phase[i])
        })
        .collect()
}

/// Class-B pixels on a checkerboard; the center (7, 14) is class A.
fn is_class_b(r: usize, c: usize) -> bool {
    (r + c).is_multiple_of(2)
}

/// A `(NSLC, 15, 29)` window. `mixed` puts class B on the checkerboard;
/// otherwise every pixel is class A.
fn window(seed: u64, mixed: bool) -> Array3<Cf64> {
    let mut rng = SplitMix(seed);
    let chol_a = cholesky(&coherence(NSLC, 0.95, 0.2));
    let chol_b = cholesky(&coherence(NSLC, 0.6, 0.05));
    let flat = vec![0.0; NSLC];
    let ramp: Vec<f64> = (0..NSLC)
        .map(|t| 3.0 * t as f64 / (NSLC - 1) as f64)
        .collect();
    let mut slc = Array3::<Cf64>::zeros((NSLC, SHAPE.0, SHAPE.1));
    for r in 0..SHAPE.0 {
        for c in 0..SHAPE.1 {
            let pixel = match mixed && is_class_b(r, c) {
                true => draw(&mut rng, &chol_b, &ramp),
                false => draw(&mut rng, &chol_a, &flat),
            };
            slc.slice_mut(s![.., r, c])
                .assign(&ndarray::Array1::from(pixel));
        }
    }
    slc
}

fn glrt_mask(slc: &Array3<Cf64>) -> Array4<bool> {
    let amplitude = slc.mapv(|z| z.norm());
    let mean = amplitude.mean_axis(Axis(0)).unwrap();
    let var = amplitude.var_axis(Axis(0), 0.0);
    estimate_neighbors_glrt(mean.view(), var.view(), HALF, NSLC, ONE_CENTER, GLRT_ALPHA)
}

/// Kept counts `[A kept by GLRT, A kept by both, B kept by GLRT, B kept by both]`.
fn tally(glrt: &Array4<bool>, refined: &Array4<bool>, counts: &mut [usize; 4]) {
    for r in 0..SHAPE.0 {
        for c in 0..SHAPE.1 {
            let (by_glrt, by_both) = (glrt[(0, 0, r, c)], refined[(0, 0, r, c)]);
            assert!(
                !by_both || by_glrt,
                "refinement added a GLRT-rejected neighbor"
            );
            let base = if is_class_b(r, c) { 2 } else { 0 };
            counts[base] += usize::from(by_glrt);
            counts[base + 1] += usize::from(by_both);
        }
    }
}

fn run_trials(mixed: bool) -> [usize; 4] {
    let mut counts = [0usize; 4];
    for trial in 0..TRIALS {
        let slc = window(20_261_216 + trial, mixed);
        let glrt = glrt_mask(&slc);
        let refined =
            refine_neighbors_shape(slc.view(), glrt.view(), HALF, ONE_CENTER, SHAPE_ALPHA);
        assert_eq!(refined.dim(), glrt.dim());
        tally(&glrt, &refined, &mut counts);
    }
    counts
}

// ------------------------------- threshold (analytic) ------------------------

/// `P(Σ aᵢ Eᵢ > 0)` for iid unit exponentials and distinct `aᵢ`.
fn closed_form_tail(eigenvalues: &[f64], c: f64) -> f64 {
    let a: Vec<f64> = eigenvalues.iter().map(|l| 1.0 - c * l).collect();
    a.iter()
        .enumerate()
        .filter(|(_, ai)| **ai > 0.0)
        .map(|(i, ai)| {
            a.iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, aj)| ai / (ai - aj))
                .product::<f64>()
        })
        .sum()
}

#[test]
fn threshold_matches_closed_form_tail() {
    let eigenvalue_sets: [&[f64]; 3] = [
        &[1.6, 0.4],
        &[2.2, 1.3, 0.8, 0.45, 0.25],
        &[4.0, 2.0, 1.1, 0.9, 0.5, 0.3, 0.12, 0.08],
    ];
    for eigenvalues in eigenvalue_sets {
        for alpha in [0.2, 0.05, 0.01, 0.001] {
            let c = shape_threshold(eigenvalues, alpha).expect("distinct eigenvalues");
            let tail = closed_form_tail(eigenvalues, c);
            assert!(
                (tail - alpha).abs() <= 1e-8,
                "eigenvalues {eigenvalues:?}, alpha {alpha}: P(t > {c}) = {tail}"
            );
        }
    }
}

#[test]
fn threshold_is_undefined_without_shape_information() {
    assert_eq!(shape_threshold(&[1.0, 1.0, 1.0, 1.0], 0.05), None);
}

// ------------------------------- Tyler shape (analytic) ----------------------

fn hermitian_inverse_quadratic(shape: &Array2<Cf64>, z: &[Cf64]) -> f64 {
    // Solve with a dense complex Gauss-Jordan elimination (test-only, small N).
    let n = shape.nrows();
    let mut aug = Array2::<Cf64>::zeros((n, n + 1));
    aug.slice_mut(s![.., ..n]).assign(shape);
    z.iter().enumerate().for_each(|(i, zi)| aug[(i, n)] = *zi);
    for p in 0..n {
        let pivot = aug[(p, p)];
        let row = aug.row(p).mapv(|v| v / pivot);
        aug.row_mut(p).assign(&row);
        for r in (0..n).filter(|r| *r != p) {
            let factor = aug[(r, p)];
            let update = &aug.row(r) - &row.mapv(|v| v * factor);
            aug.row_mut(r).assign(&update);
        }
    }
    z.iter()
        .enumerate()
        .map(|(i, zi)| (zi.conj() * aug[(i, n)]).re)
        .sum()
}

fn unit(z: &[Cf64]) -> Vec<Cf64> {
    let norm = z.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    z.iter().map(|v| v / norm).collect()
}

/// Compound-Gaussian samples of `D A Γ A Dᴴ` (K × N) with log-normal texture,
/// plus the trace-N true shape.
fn compound_gaussian(k: usize, seed: u64) -> (Array2<Cf64>, Array2<Cf64>) {
    let n = 4;
    let gamma = coherence(n, 0.9, 0.3);
    let chol = cholesky(&gamma);
    let amplitude = [1.5, 1.0, 0.8, 0.7];
    let phase = [0.0, 0.7, -1.1, 2.4];
    let mut rng = SplitMix(seed);
    let samples = Array2::from_shape_vec(
        (k, n),
        (0..k)
            .flat_map(|_| {
                let texture = (1.5 * rng.gauss()).exp();
                draw(&mut rng, &chol, &phase)
                    .into_iter()
                    .zip(amplitude)
                    .map(move |(z, a)| z * a * texture)
                    .collect::<Vec<_>>()
            })
            .collect(),
    )
    .unwrap();
    let trace: f64 = amplitude.iter().map(|a| a * a).sum();
    let truth = Array2::from_shape_fn((n, n), |(i, j)| {
        Cf64::from_polar(
            amplitude[i] * amplitude[j] * gamma[(i, j)] * n as f64 / trace,
            phase[i] - phase[j],
        )
    });
    (samples, truth)
}

#[test]
fn tyler_shape_is_a_trace_normalised_fixed_point() {
    let (samples, _) = compound_gaussian(200, 7);
    let (k, n) = samples.dim();
    let shape = tyler_shape(samples.view()).expect("K > N samples in general position");
    let trace: f64 = (0..n).map(|i| shape[(i, i)].re).sum();
    assert!((trace - n as f64).abs() <= 1e-10, "trace {trace}");

    let weighted: Vec<(Vec<Cf64>, f64)> = samples
        .rows()
        .into_iter()
        .map(|row| unit(&row.to_vec()))
        .map(|u| {
            let q = hermitian_inverse_quadratic(&shape, &u);
            (u, q)
        })
        .collect();
    let update = Array2::from_shape_fn((n, n), |(i, j)| {
        weighted
            .iter()
            .map(|(u, q)| u[i] * u[j].conj() / q)
            .sum::<Cf64>()
            * (n as f64 / k as f64)
    });
    let residual = (&update - &shape).mapv(|v| v.norm_sqr()).sum().sqrt();
    assert!(residual <= 1e-8, "fixed-point residual {residual}");
}

#[test]
fn tyler_shape_ignores_per_pixel_scale() {
    let (samples, _) = compound_gaussian(200, 11);
    let mut rng = SplitMix(99);
    let mut rescaled = samples.clone();
    for mut row in rescaled.rows_mut() {
        let factor = Cf64::from_polar(
            (3.0 * rng.gauss()).exp(),
            std::f64::consts::TAU * rng.uniform(),
        );
        row.mapv_inplace(|z| z * factor);
    }
    let shape = tyler_shape(samples.view()).unwrap();
    let shape_rescaled = tyler_shape(rescaled.view()).unwrap();
    let difference = (&shape - &shape_rescaled)
        .mapv(|v| v.norm())
        .fold(0.0_f64, |m, v| m.max(*v));
    assert!(difference <= 1e-9, "max |ΔΣ| {difference}");
}

#[test]
fn tyler_shape_recovers_compound_gaussian_shape() {
    let (samples, truth) = compound_gaussian(4000, 3);
    let shape = tyler_shape(samples.view()).unwrap();
    let error = (&shape - &truth).mapv(|v| v.norm_sqr()).sum().sqrt();
    let scale = truth.mapv(|v| v.norm_sqr()).sum().sqrt();
    assert!(
        error / scale <= 0.1,
        "relative Frobenius error {}",
        error / scale
    );
}

#[test]
fn tyler_shape_needs_more_samples_than_dates() {
    let (samples, _) = compound_gaussian(4, 5);
    assert_eq!(tyler_shape(samples.view()), None);
}

// ------------------------------- synthetic window ----------------------------

#[test]
fn shape_refinement_rejects_amplitude_matched_foreign_class() {
    let [a_glrt, a_both, b_glrt, b_both] = run_trials(true);
    let class_b_pixels = (0..SHAPE.0 * SHAPE.1)
        .filter(|i| is_class_b(i / SHAPE.1, i % SHAPE.1))
        .count();
    let glrt_b_kept = b_glrt as f64 / (TRIALS as usize * class_b_pixels) as f64;
    let a_kept = a_both as f64 / a_glrt as f64;
    let b_kept = b_both as f64 / b_glrt as f64;
    eprintln!("GLRT keeps B {glrt_b_kept:.3}; refinement keeps A {a_kept:.3}, B {b_kept:.3}");
    assert!(
        glrt_b_kept >= 0.8,
        "GLRT should not separate B by amplitude: {glrt_b_kept}"
    );
    assert!(
        a_kept >= 0.9,
        "refinement keeps too few class-A neighbors: {a_kept}"
    );
    assert!(
        b_kept <= 0.15,
        "refinement keeps too many class-B neighbors: {b_kept}"
    );
}

#[test]
fn shape_refinement_null_rejection_is_near_alpha() {
    let [a_glrt, a_both, _, _] = run_trials(false);
    let rejected = 1.0 - a_both as f64 / a_glrt as f64;
    eprintln!("homogeneous window: refinement rejects {rejected:.4} of GLRT neighbors");
    assert!(
        (0.02..=0.10).contains(&rejected),
        "null rejection {rejected}"
    );
}

#[test]
fn shape_refinement_keeps_glrt_mask_where_it_cannot_test() {
    // Too few dates for a shape matrix (2 dates, 1×3 window of 2 neighbors):
    // the GLRT mask passes through unchanged.
    let half = HalfWindow { y: 0, x: 1 };
    let slc = Array3::from_shape_fn((2, 1, 3), |(t, _, c)| Cf64::new(1.0 + t as f64, c as f64));
    let glrt = Array4::from_shape_fn((1, 3, 1, 3), |(_, _, _, c)| c != 1);
    let strides = Strides { y: 1, x: 1 };
    let refined = refine_neighbors_shape(slc.view(), glrt.view(), half, strides, SHAPE_ALPHA);
    assert_eq!(refined, glrt);
}

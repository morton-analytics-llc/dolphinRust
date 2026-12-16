//! Shape-consistency refinement of an SHP mask (issue #109, `glrt_shape`).
//!
//! After Yao, Frery & Balz, arXiv:2509.12700 §II-B/§III-A. Each pixel's
//! `N`-date vector is normalised to the unit sphere, `z̃ = z/‖z‖`, so every
//! complex elliptically symmetric clutter model reduces to the complex angular
//! central Gaussian `CACG(Σ)`, whose trace-`N` shape `Σ` is Tyler's fixed point.
//! A neighbor is shape-consistent with the set when `t = z̃ᴴ Σ̂⁻¹ z̃ ≤ c`, where
//! `c` is the right-tail `α` quantile of `t` under `CACG(Σ̂)`.
//!
//! The paper draws `c` from a per-pixel Monte-Carlo bootstrap. Here it is exact:
//! with `z̃ ∝ Σ^{1/2} w`, `w ~ CN(0, I)`, `t > c ⇔ Σᵢ (1 − c λᵢ)|wᵢ|² > 0`, a
//! weighted sum of unit exponentials whose tail is Imhof's (1961) integral;
//! `c` follows by bisection.
//!
//! Selection is the simplified right-sided test of the #109 research note
//! (`md/research/shp-complex-elliptical-2026-10.md`): start from the input
//! (GLRT) set plus the center, re-estimate `Σ̂`, re-test every input neighbor,
//! and stop after 10 passes or when the set is unchanged. The output is a subset
//! of the input mask; neighbors the test cannot evaluate (non-finite or zero
//! vectors, sets with no more pixels than dates) keep the input decision. The
//! paper's seeding, mask-reversal and connectivity heuristics are not adopted.

use dolphin_core::{Cf64, HalfWindow, Strides};
use faer::prelude::c64;
use faer::{Mat, Side};
use ndarray::{s, Array2, Array4, ArrayView2, ArrayView3, ArrayView4};
use rayon::prelude::*;

use crate::window::{clamped_window, neighbor_grid, stack_slabs};

/// Maximum Tyler fixed-point iterations.
const TYLER_MAX_ITERATIONS: usize = 500;
/// Tyler convergence: Frobenius change per iteration, relative to `N`.
const TYLER_TOLERANCE: f64 = 1e-11;
/// Smallest admissible eigenvalue of a shape matrix, relative to the largest.
const MIN_EIGENVALUE_RATIO: f64 = 1e-12;
/// Shapes whose eigenvalue spread is below this are flat: `t ≡ 1`, no test.
const FLAT_SHAPE_SPREAD: f64 = 1e-9;
/// Maximum select / re-estimate passes (Alg. 1's iteration cap).
const MAX_SELECTION_ITERATIONS: usize = 10;
/// Bisection steps for the threshold (interval shrinks by 2⁻¹⁰⁰).
const BISECTION_STEPS: usize = 100;
/// Imhof integral grid in `s = ln u`: trapezoid step and half-range.
const IMHOF_STEP: f64 = 0.125;
const IMHOF_HALF_RANGE: f64 = 40.0;

/// Refine an SHP neighbor mask to the neighbors whose normalised time series
/// are consistent with the CACG shape of the selected set.
///
/// `slc` is the complex `(nslc, rows, cols)` stack; `neighbors` is the
/// `(out_rows, out_cols, 2*half.y+1, 2*half.x+1)` mask from the same `half` and
/// `strides` (normally [`crate::estimate_neighbors_glrt`]). `alpha` is the
/// right-tail level of the shape test. Returns a subset of `neighbors`.
#[must_use]
pub fn refine_neighbors_shape(
    slc: ArrayView3<Cf64>,
    neighbors: ArrayView4<bool>,
    half: HalfWindow,
    strides: Strides,
    alpha: f64,
) -> Array4<bool> {
    let (out_rows, out_cols, _, _) = neighbors.dim();
    let slabs: Vec<Array2<bool>> = (0..out_rows * out_cols)
        .into_par_iter()
        .map(|idx| {
            let out = (idx / out_cols, idx % out_cols);
            let slab = neighbors.slice(s![out.0, out.1, .., ..]);
            refine_pixel(slc, slab, out, half, strides, alpha)
        })
        .collect();
    stack_slabs(slabs, neighbors.dim())
}

/// Tyler's trace-`N` shape matrix of the rows of `samples` (`K × N`, any
/// per-row scale). `None` when fewer than `N + 1` rows are finite and nonzero,
/// or the iteration does not converge to a well-conditioned matrix.
#[must_use]
pub fn tyler_shape(samples: ArrayView2<Cf64>) -> Option<Array2<Cf64>> {
    let units: Vec<Vec<Cf64>> = samples
        .rows()
        .into_iter()
        .filter_map(|row| unit_vector(row.iter().copied()))
        .collect();
    let refs: Vec<&[Cf64]> = units.iter().map(Vec::as_slice).collect();
    tyler(&refs).map(|(matrix, _)| matrix)
}

/// Right-tail `alpha` quantile `c` of `t = z̃ᴴ Σ⁻¹ z̃` for `z̃ ~ CACG(Σ)`, given
/// the eigenvalues of `Σ`. `None` for a flat shape (`t ≡ 1`), a non-positive
/// eigenvalue, or `alpha` outside `(0, 1)`.
#[must_use]
pub fn shape_threshold(eigenvalues: &[f64], alpha: f64) -> Option<f64> {
    let max = eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let min = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let admissible = min > 0.0 && max / min - 1.0 > FLAT_SHAPE_SPREAD && alpha > 0.0 && alpha < 1.0;
    if !admissible {
        return None;
    }
    // P(t > 1/max) = 1 and P(t > 1/min) = 0; the tail is decreasing in c.
    let (mut low, mut high) = (1.0 / max, 1.0 / min);
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (low + high);
        match tail_probability(eigenvalues, mid) > alpha {
            true => low = mid,
            false => high = mid,
        }
    }
    Some(0.5 * (low + high))
}

/// `P(t > c) = P(Σ aᵢ Eᵢ > 0)`, `aᵢ = 1 − c λᵢ`, `Eᵢ` iid unit exponentials,
/// by Imhof's formula `½ + (1/π) ∫₀^∞ sin θ(u) / (u ρ(u)) du` with
/// `θ = Σ atan(aᵢ u)`, `ρ = Π √(1 + aᵢ² u²)`, integrated by the trapezoid rule
/// in `s = ln u` (the integrand is analytic in a strip, so the error is
/// exponentially small in `1/step`).
fn tail_probability(eigenvalues: &[f64], c: f64) -> f64 {
    let weights: Vec<f64> = eigenvalues.iter().map(|l| 1.0 - c * l).collect();
    let scale = weights.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
    if scale == 0.0 {
        return 0.5;
    }
    let steps = (2.0 * IMHOF_HALF_RANGE / IMHOF_STEP).round() as i64;
    let integral: f64 = (0..=steps)
        .map(|k| (k as f64).mul_add(IMHOF_STEP, -IMHOF_HALF_RANGE).exp() / scale)
        .map(|u| imhof_integrand(&weights, u))
        .sum::<f64>()
        * IMHOF_STEP;
    0.5 + integral / std::f64::consts::PI
}

/// `sin θ(u) / ρ(u)`: Imhof's integrand times `u` (the `ds = du/u` Jacobian).
fn imhof_integrand(weights: &[f64], u: f64) -> f64 {
    let theta: f64 = weights.iter().map(|a| (a * u).atan()).sum();
    let log_rho: f64 = weights.iter().map(|a| (a * u * a * u).ln_1p()).sum::<f64>() / 2.0;
    theta.sin() * (-log_rho).exp()
}

/// Eigendecomposition of a Hermitian shape matrix, for `z̃ᴴ Σ⁻¹ z̃`.
struct Shape {
    eigenvalues: Vec<f64>,
    /// Eigenvectors as columns.
    eigenvectors: Array2<Cf64>,
}

impl Shape {
    /// Decompose `matrix`; `None` when it is not well-conditioned positive definite.
    fn new(matrix: &Array2<Cf64>) -> Option<Self> {
        let n = matrix.nrows();
        let mat = Mat::<c64>::from_fn(n, n, |i, j| c64::new(matrix[(i, j)].re, matrix[(i, j)].im));
        let eig = mat.selfadjoint_eigendecomposition(Side::Lower);
        let values = eig.s().column_vector();
        let eigenvalues: Vec<f64> = (0..n).map(|i| values.read(i).re).collect();
        let vectors = eig.u();
        let eigenvectors = Array2::from_shape_fn((n, n), |(i, k)| {
            let v = vectors.read(i, k);
            Cf64::new(v.re, v.im)
        });
        let max = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        let min = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        (min.is_finite() && min > MIN_EIGENVALUE_RATIO * max).then_some(Self {
            eigenvalues,
            eigenvectors,
        })
    }

    /// `z̃ᴴ Σ⁻¹ z̃ = Σₖ |vₖᴴ z̃|² / λₖ`.
    fn statistic(&self, unit: &[Cf64]) -> f64 {
        self.eigenvalues
            .iter()
            .enumerate()
            .map(|(k, lambda)| {
                let projection: Cf64 = self
                    .eigenvectors
                    .column(k)
                    .iter()
                    .zip(unit)
                    .map(|(v, z)| v.conj() * z)
                    .sum();
                projection.norm_sqr() / lambda
            })
            .sum()
    }
}

/// `z / ‖z‖`, or `None` for a non-finite or zero vector.
fn unit_vector(values: impl Iterator<Item = Cf64>) -> Option<Vec<Cf64>> {
    let z: Vec<Cf64> = values.collect();
    let norm = z.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    (norm.is_finite() && norm > 0.0).then(|| z.iter().map(|v| v / norm).collect())
}

/// Tyler fixed point `Σ ∝ Σₖ z̃ₖ z̃ₖᴴ / (z̃ₖᴴ Σ⁻¹ z̃ₖ)` from the identity, trace `N`.
fn tyler(units: &[&[Cf64]]) -> Option<(Array2<Cf64>, Shape)> {
    let n = units.first()?.len();
    if units.len() <= n {
        return None;
    }
    let mut matrix = Array2::<Cf64>::eye(n);
    let mut shape = Shape::new(&matrix)?;
    for _ in 0..TYLER_MAX_ITERATIONS {
        let next = weighted_scatter(units, &shape);
        let change = (&next - &matrix).mapv(|v| v.norm_sqr()).sum().sqrt();
        matrix = next;
        shape = Shape::new(&matrix)?;
        if change <= TYLER_TOLERANCE * n as f64 {
            return Some((matrix, shape));
        }
    }
    None
}

/// `Σₖ z̃ₖ z̃ₖᴴ / (z̃ₖᴴ Σ⁻¹ z̃ₖ)`, rescaled to trace `N`.
fn weighted_scatter(units: &[&[Cf64]], shape: &Shape) -> Array2<Cf64> {
    let n = shape.eigenvalues.len();
    let inverse_weights: Vec<f64> = units.iter().map(|u| 1.0 / shape.statistic(u)).collect();
    let scatter = Array2::from_shape_fn((n, n), |(i, j)| {
        units
            .iter()
            .zip(&inverse_weights)
            .map(|(u, w)| u[i] * u[j].conj() * *w)
            .sum::<Cf64>()
    });
    let trace: f64 = (0..n).map(|i| scatter[(i, i)].re).sum();
    scatter.mapv(|v| v * (n as f64 / trace))
}

/// Shape-refined slab for one center (output) pixel.
fn refine_pixel(
    slc: ArrayView3<Cf64>,
    input: ArrayView2<bool>,
    out: (usize, usize),
    half: HalfWindow,
    strides: Strides,
    alpha: f64,
) -> Array2<bool> {
    let mut slab = input.to_owned();
    let (_, rows, cols) = slc.dim();
    let center = (
        strides.y / 2 + out.0 * strides.y,
        strides.x / 2 + out.1 * strides.x,
    );
    if center.0 >= rows || center.1 >= cols {
        return slab;
    }
    let pixel = |r: usize, c: usize| unit_vector(slc.slice(s![.., r, c]).iter().copied());
    let Some(center_unit) = pixel(center.0, center.1) else {
        return slab;
    };
    let candidates: Vec<((usize, usize), Vec<Cf64>)> =
        neighbor_grid(clamped_window(center, half, (rows, cols)))
            .filter(|&(_, _, r_off, c_off)| input.get((r_off, c_off)).copied().unwrap_or(false))
            .filter_map(|(r, c, r_off, c_off)| pixel(r, c).map(|unit| ((r_off, c_off), unit)))
            .collect();
    let kept = select_shape_consistent(&center_unit, &candidates, alpha);
    candidates
        .iter()
        .zip(kept)
        .filter(|(_, keep)| !keep)
        .for_each(|((offset, _), _)| slab[*offset] = false);
    slab
}

/// Iterate the right-sided shape test until the kept set is stable.
fn select_shape_consistent(
    center: &[Cf64],
    candidates: &[((usize, usize), Vec<Cf64>)],
    alpha: f64,
) -> Vec<bool> {
    let mut kept = vec![true; candidates.len()];
    for _ in 0..MAX_SELECTION_ITERATIONS {
        let Some(next) = shape_test(center, candidates, &kept, alpha) else {
            break;
        };
        if next == kept {
            break;
        }
        kept = next;
    }
    kept
}

/// One pass: estimate the shape of center + kept candidates and test every
/// candidate against it. `None` when the set's shape cannot be estimated.
fn shape_test(
    center: &[Cf64],
    candidates: &[((usize, usize), Vec<Cf64>)],
    kept: &[bool],
    alpha: f64,
) -> Option<Vec<bool>> {
    let set: Vec<&[Cf64]> = std::iter::once(center)
        .chain(
            candidates
                .iter()
                .zip(kept)
                .filter(|(_, keep)| **keep)
                .map(|((_, unit), _)| unit.as_slice()),
        )
        .collect();
    let (_, shape) = tyler(&set)?;
    let threshold = shape_threshold(&shape.eigenvalues, alpha)?;
    Some(
        candidates
            .iter()
            .map(|(_, unit)| shape.statistic(unit) <= threshold)
            .collect(),
    )
}

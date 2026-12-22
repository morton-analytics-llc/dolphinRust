//! Opt-in temporal-smoothness regularization of the L2 SBAS solve (issue #111),
//! the NSBAS idea (López-Quiroz et al. 2009; LiCSBAS `LiCSBAS13_sb_inv.py`) of
//! bridging interferogram-network gaps with a weak temporal constraint.
//!
//! Solves `min ‖√W(Aφ − Δφ)‖² + γ²‖Dp‖²` per pixel, where `p = [0, φ]` is the
//! full series with the reference date fixed at zero and `D` is the
//! second divided difference on the (possibly uneven) acquisition times:
//!
//! `(Dp)ᵢ = 2/(h₁ + h₂) · ((pᵢ₊₁ − pᵢ)/h₂ − (pᵢ − pᵢ₋₁)/h₁)`, `h₁ = tᵢ − tᵢ₋₁`, `h₂ = tᵢ₊₁ − tᵢ`.
//!
//! `D` annihilates exactly the series linear in time, so a linear deformation is
//! recovered unbiased for every `γ`; the penalty only fixes the offsets between
//! network components the data leave free, and pulls curvature toward zero.
//! `γ` carries the square of the caller's time unit (the penalty is on phase per
//! time²); the data rows keep their precision weights and the penalty rows are
//! unweighted. The gap offsets rest on the penalty alone, so a `γ²·D²` far below
//! the data precision leaves the normal equations near-singular: on 12–36 day
//! spacing in days, `γ = 1e-3` reaches condition ≈ 2e11, and `γ ≥ 1` stays
//! below 3e5. LiCSBAS instead constrains the series toward a fitted line; the
//! second difference imposes no global rate. dolphin has no equivalent: `γ = 0`
//! is exactly [`invert_stack`]. Array API only — not wired into the workflow.

use faer::prelude::SpSolver;
use faer::{Mat, Side};
use ndarray::{Array3, ArrayView2, ArrayView3};
use rayon::prelude::*;

use crate::inversion::invert_stack;
use crate::network::network_components;

/// Input rejected by the smoothed inversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemporalSmoothnessError {
    /// `gamma` is negative or non-finite.
    InvalidGamma,
    /// Acquisition times are non-finite or not strictly increasing.
    NonIncreasingTimes,
    /// The number of acquisition times is not the incidence matrix's column
    /// count plus the reference date.
    DateCountMismatch,
}

impl std::fmt::Display for TemporalSmoothnessError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid temporal-smoothness input: {self:?}")
    }
}

impl std::error::Error for TemporalSmoothnessError {}

/// Second-derivative smoothness weight and the acquisition times it acts on.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalSmoothness {
    gamma: f64,
    date_times: Vec<f64>,
}

impl TemporalSmoothness {
    /// `gamma ≥ 0` weights the penalty; `date_times` holds every acquisition
    /// time, reference date first, strictly increasing, in one time unit.
    ///
    /// # Errors
    /// [`TemporalSmoothnessError::InvalidGamma`] or
    /// [`TemporalSmoothnessError::NonIncreasingTimes`].
    pub fn new(gamma: f64, date_times: Vec<f64>) -> Result<Self, TemporalSmoothnessError> {
        if !gamma.is_finite() || gamma < 0.0 {
            return Err(TemporalSmoothnessError::InvalidGamma);
        }
        let increasing = date_times.iter().all(|time| time.is_finite())
            && date_times.windows(2).all(|pair| pair[1] > pair[0]);
        if !increasing {
            return Err(TemporalSmoothnessError::NonIncreasingTimes);
        }
        Ok(Self { gamma, date_times })
    }

    /// `γ²DᵀD` over the incidence columns (dates after the reference).
    fn penalty_normal(&self) -> Mat<f64> {
        let n = self.date_times.len() - 1;
        let roughness = self.roughness_matrix();
        let gamma_squared = self.gamma * self.gamma;
        Mat::from_fn(n, n, |i, j| {
            gamma_squared
                * (0..roughness.nrows())
                    .map(|row| roughness[(row, i)] * roughness[(row, j)])
                    .sum::<f64>()
        })
    }

    /// `D` over the incidence columns: row `r` spans dates `r, r + 1, r + 2`,
    /// and column `c` is date `c + 1`, so the reference date's coefficient
    /// multiplies the fixed zero and is dropped.
    fn roughness_matrix(&self) -> Mat<f64> {
        let n = self.date_times.len() - 1;
        let interior = self.date_times.len().saturating_sub(2);
        Mat::from_fn(interior, n, |row, col| {
            let t = &self.date_times[row..row + 3];
            let (h1, h2) = (t[1] - t[0], t[2] - t[1]);
            match (col + 1).checked_sub(row) {
                Some(0) => 2.0 / (h1 * (h1 + h2)),
                Some(1) => -2.0 / (h1 * h2),
                Some(2) => 2.0 / (h2 * (h1 + h2)),
                _ => 0.0,
            }
        })
    }
}

/// Weighted L2 SBAS solve with the second-derivative smoothness penalty, which
/// bridges dates the network (or a pixel's masked interferograms) leaves
/// disconnected. `dphi` is `(n_ifgs, rows, cols)`; returns
/// `(n_dates − 1, rows, cols)`, NaN where the system is still singular.
///
/// # Errors
/// [`TemporalSmoothnessError::DateCountMismatch`] when `smoothness` does not
/// carry one time per date.
pub fn invert_stack_smoothed(
    a: ArrayView2<f64>,
    dphi: ArrayView3<f64>,
    weights: Option<ArrayView3<f64>>,
    smoothness: &TemporalSmoothness,
) -> Result<Array3<f64>, TemporalSmoothnessError> {
    let n = a.ncols();
    if smoothness.date_times.len() != n + 1 {
        return Err(TemporalSmoothnessError::DateCountMismatch);
    }
    if smoothness.gamma == 0.0 {
        return Ok(invert_stack(a, dphi, weights));
    }
    let (_, rows, cols) = dphi.dim();
    let penalty = smoothness.penalty_normal();
    let bridged = n >= 2;
    let columns: Vec<Vec<f64>> = (0..rows * cols)
        .into_par_iter()
        .map(|idx| {
            let pixel = (idx / cols, idx % cols);
            solve_smoothed_pixel(a, dphi, weights, &penalty, bridged, pixel)
                .unwrap_or_else(|| vec![f64::NAN; n])
        })
        .collect();
    Ok(Array3::from_shape_fn((n, rows, cols), |(d, r, c)| {
        columns[r * cols + c][d]
    }))
}

/// One pixel of the regularized solve, or `None` when it stays singular.
fn solve_smoothed_pixel(
    a: ArrayView2<f64>,
    dphi: ArrayView3<f64>,
    weights: Option<ArrayView3<f64>>,
    penalty: &Mat<f64>,
    bridged: bool,
    pixel: (usize, usize),
) -> Option<Vec<f64>> {
    let n = a.ncols();
    let observed: Vec<(usize, f64, f64)> = (0..a.nrows())
        .filter_map(|k| {
            let precision = weights.map_or(1.0, |ws| ws[(k, pixel.0, pixel.1)]);
            let value = dphi[(k, pixel.0, pixel.1)];
            (precision.is_finite() && precision > 0.0 && value.is_finite())
                .then_some((k, precision, value))
        })
        .collect();
    if !is_determined(a, &observed, bridged) {
        return None;
    }
    let normal = Mat::from_fn(n, n, |i, j| {
        penalty[(i, j)]
            + observed
                .iter()
                .map(|&(k, w, _)| a[(k, i)] * w * a[(k, j)])
                .sum::<f64>()
    });
    let rhs = Mat::from_fn(n, 1, |i, _| {
        observed
            .iter()
            .map(|&(k, w, value)| a[(k, i)] * w * value)
            .sum::<f64>()
    });
    let solution = normal.cholesky(Side::Lower).ok()?.solve(rhs);
    Some((0..n).map(|i| solution[(i, 0)]).collect())
}

/// The penalised normal matrix is nonsingular when the observed
/// interferograms connect every date, or when a penalty row exists and any
/// interferogram is observed: the penalty's null space is the series `v·t`,
/// and an observed pair of distinct dates forces `v = 0`. Decided on the pair
/// graph, as the factorization can return a tiny pivot for a singular matrix.
fn is_determined(a: ArrayView2<f64>, observed: &[(usize, f64, f64)], bridged: bool) -> bool {
    if observed.is_empty() {
        return false;
    }
    if bridged {
        return true;
    }
    let pairs: Vec<(usize, usize)> = observed
        .iter()
        .filter_map(|&(k, _, _)| row_pair(a, k))
        .collect();
    network_components(a.ncols() + 1, &pairs).len() == 1
}

/// Interferogram `k` as a date pair; column `i` is date `i + 1` and a row with
/// one nonzero entry ties its date to the reference date 0.
fn row_pair(a: ArrayView2<f64>, k: usize) -> Option<(usize, usize)> {
    let mut dates = (0..a.ncols()).filter(|&i| a[(k, i)] != 0.0).map(|i| i + 1);
    match (dates.next(), dates.next()) {
        (Some(only), None) => Some((0, only)),
        (Some(first), Some(second)) => Some((first, second)),
        _ => None,
    }
}

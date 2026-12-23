//! Gaussian-weighted multilooking (port of dolphin v0.42.8 `shp/_gaussian.py`).
//!
//! Not an adaptive test: every output pixel uses the same fixed 2D Gaussian
//! window, so it is returned once as `(win_h, win_w)` rather than broadcast to
//! dolphin's `(out_rows, out_cols, win_h, win_w)`. The covariance consumer is
//! `dolphin_phaselink::covariance::estimate_stack_covariance_weighted`.

use dolphin_core::HalfWindow;
use ndarray::{Array1, Array2, ArrayView2};

/// Fixed Gaussian multilook weights over the `(2·half.y + 1, 2·half.x + 1)` window.
///
/// `exp(-r²/2σ_r² − c²/2σ_c²)` with `σ = half / 2` (so the window spans ~2σ),
/// or `0.5` along an axis whose half-width is zero. The center pixel is zeroed
/// (it is not its own neighbor, as for GLRT) and the weights are normalised to
/// sum to one.
#[must_use]
pub fn gaussian_weights(half: HalfWindow) -> Array2<f64> {
    let rows = axis_profile(half.y);
    let cols = axis_profile(half.x);
    let mut window = Array2::from_shape_fn((rows.len(), cols.len()), |(r, c)| rows[r] * cols[c]);
    window[(half.y, half.x)] = 0.0;
    let total = window.sum();
    window.mapv_inplace(|w| w / total);
    window
}

/// Unnormalised 1D Gaussian over offsets `-half..=half`.
fn axis_profile(half: usize) -> Array1<f64> {
    let sigma = match half {
        0 => 0.5,
        _ => half as f64 / 2.0,
    };
    (0..=2 * half)
        .map(|i| (i as f64 - half as f64) / sigma)
        .map(|z| (-0.5 * z * z).exp())
        .collect()
}

/// Kish's effective number of looks `(Σw)² / Σw²` (Kish 1965, *Survey Sampling*).
///
/// For 0/1 weights this is the neighbor count, so it is the one quality
/// metric for boolean SHP masks and float weights alike (dolphin v0.42.8
/// `shp_counts`, which rounds it to an integer).
///
/// # Errors
/// Returns `Err` if any weight is negative or non-finite, or all are zero.
pub fn effective_number_of_looks(weights: ArrayView2<f64>) -> Result<f64, &'static str> {
    if weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err("multilook weights must be finite and non-negative");
    }
    let sum: f64 = weights.sum();
    if sum == 0.0 {
        return Err("multilook weights are all zero");
    }
    let sum_of_squares: f64 = weights.iter().map(|w| w * w).sum();
    Ok(sum * sum / sum_of_squares)
}

//! Time-varying frame ramp removal (eo #582).
//!
//! A frame-wide gradient that changes from date to date — long-wavelength
//! troposphere and ionosphere the models miss, orbit residuals — does not cancel
//! in a long-baseline differential the way an additive datum does. A blind
//! per-date plane would also remove the gradient of real secular motion (a
//! subsidence bowl's rate), so the plane is fitted to the **temporally detrended**
//! series instead: each fit pixel minus its own least-squares line in time. The
//! plane coefficients are then a linear projection of residuals that have zero
//! mean and zero trend at every pixel, so the subtracted ramp has zero mean and
//! zero trend in time as well: per-pixel linear rates are unchanged, and only the
//! part of the frame gradient that is not linear in time is removed.
//!
//! Measured on Houston T034/T143 against 12 NGL pairs
//! (`eo/md/validation/atmos-correction-houston-2026-11-28.md`).
use ndarray::{Array2, Array3, ArrayView2, Axis};

use crate::error::{CorrectionError, Result};

/// Fewest fit pixels for a plane worth trusting; well below any real frame.
const MIN_FIT_PIXELS: usize = 100;

/// Remove the per-date plane of the temporally detrended series, in place.
///
/// `disp` is `(n_dates - 1, rows, cols)` relative to acquisition 0 (any unit;
/// the result is in the same unit), `days` is length `n_dates`. The plane is fitted
/// on pixels where `fit_mask` is true and every date is finite; it is subtracted
/// from every finite pixel and re-expressed relative to acquisition 0. Returns the
/// per-date plane coefficients `(n_dates, 3)` as `[offset, per column, per row]`.
///
/// # Errors
/// [`CorrectionError::Shape`] on mismatched inputs or fewer than three dates (a
/// line in time leaves no residual), [`CorrectionError::Shape`] if fewer than
/// `MIN_FIT_PIXELS` pixels qualify or they are collinear.
pub fn remove_nonlinear_ramp(
    disp: &mut Array3<f64>,
    days: &[f64],
    fit_mask: ArrayView2<'_, bool>,
) -> Result<Array2<f64>> {
    let (n_bands, rows, cols) = disp.dim();
    let n_dates = n_bands + 1;
    if days.len() != n_dates || fit_mask.dim() != (rows, cols) || n_dates < 3 {
        return Err(CorrectionError::Shape(format!(
            "ramp: displacement {:?}, {} days, mask {:?}",
            disp.dim(),
            days.len(),
            fit_mask.dim()
        )));
    }
    let time = TimeLine::new(days);
    let mut normal = [[0.0_f64; 3]; 3];
    let mut rhs = Array2::<f64>::zeros((n_dates, 3));
    let mut count = 0_usize;
    let mut series = vec![0.0; n_dates];
    for ((row, col), &fit) in fit_mask.indexed_iter() {
        if !fit {
            continue;
        }
        series[0] = 0.0;
        for t in 1..n_dates {
            series[t] = disp[(t - 1, row, col)];
        }
        if series.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let basis = [1.0, col as f64, row as f64];
        for (i, bi) in basis.iter().enumerate() {
            for (j, bj) in basis.iter().enumerate() {
                normal[i][j] += bi * bj;
            }
        }
        let (intercept, slope) = time.fit(&series);
        for (t, value) in series.iter().enumerate() {
            let residual = value - intercept - slope * days[t];
            for (i, bi) in basis.iter().enumerate() {
                rhs[(t, i)] += bi * residual;
            }
        }
        count += 1;
    }
    if count < MIN_FIT_PIXELS {
        return Err(CorrectionError::Shape(format!(
            "ramp: {count} fit pixels, need {MIN_FIT_PIXELS}"
        )));
    }
    let inverse = invert3(normal)
        .ok_or_else(|| CorrectionError::Shape("ramp: fit pixels are collinear".into()))?;
    let coefficients = Array2::from_shape_fn((n_dates, 3), |(t, i)| {
        (0..3).map(|j| inverse[i][j] * rhs[(t, j)]).sum::<f64>()
    });
    let reference = coefficients.row(0).to_owned();
    for (band, mut layer) in disp.axis_iter_mut(Axis(0)).enumerate() {
        let c = &coefficients.row(band + 1) - &reference;
        for ((row, col), value) in layer.indexed_iter_mut() {
            *value -= c[0] + c[1] * col as f64 + c[2] * row as f64;
        }
    }
    Ok(coefficients)
}

/// Least-squares line in time over fixed acquisition days.
struct TimeLine<'a> {
    days: &'a [f64],
    mean: f64,
    spread: f64,
}

impl<'a> TimeLine<'a> {
    fn new(days: &'a [f64]) -> Self {
        let mean = days.iter().sum::<f64>() / days.len() as f64;
        let spread = days.iter().map(|d| (d - mean).powi(2)).sum();
        Self { days, mean, spread }
    }

    fn fit(&self, values: &[f64]) -> (f64, f64) {
        let value_mean = values.iter().sum::<f64>() / values.len() as f64;
        let slope = self
            .days
            .iter()
            .zip(values)
            .map(|(d, v)| (d - self.mean) * (v - value_mean))
            .sum::<f64>()
            / self.spread;
        (value_mean - slope * self.mean, slope)
    }
}

fn invert3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-12 * m[0][0].abs().max(1.0).powi(3) {
        return None;
    }
    let cofactor = |r: usize, c: usize| {
        let (r0, r1) = ((r + 1) % 3, (r + 2) % 3);
        let (c0, c1) = ((c + 1) % 3, (c + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| cofactor(j, i) / det)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAYS: [f64; 6] = [0.0, 12.0, 24.0, 48.0, 60.0, 96.0];

    /// Per-pixel linear motion with a frame-wide rate gradient (a subsidence bowl's
    /// rate, which must survive), plus a constant offset per pixel.
    fn secular(row: usize, col: usize, day: f64) -> f64 {
        (0.3 + 0.02 * col as f64 - 0.01 * row as f64) * day / 365.25 + 0.001 * (row * col) as f64
    }

    /// A ramp that changes from date to date without a trend in time.
    fn ramp(t: usize, row: usize, col: usize) -> f64 {
        let a = [0.0, 0.4, -0.3, 0.1, 0.5, -0.2][t];
        let b = [0.0, -0.02, 0.01, 0.03, -0.01, 0.02][t];
        let c = [0.0, 0.015, -0.02, 0.0, 0.01, -0.005][t];
        a + b * col as f64 + c * row as f64
    }

    fn stack(f: impl Fn(usize, usize, usize) -> f64) -> Array3<f64> {
        Array3::from_shape_fn((DAYS.len() - 1, 20, 30), |(b, r, c)| {
            f(b + 1, r, c) - f(0, r, c)
        })
    }

    #[test]
    fn linear_motion_including_a_rate_gradient_is_untouched() {
        let mut disp = stack(|t, r, c| secular(r, c, DAYS[t]));
        let original = disp.clone();
        let mask = Array2::from_elem((20, 30), true);
        remove_nonlinear_ramp(&mut disp, &DAYS, mask.view()).unwrap();
        assert!(disp
            .iter()
            .zip(&original)
            .all(|(a, b)| (a - b).abs() < 1e-9));
    }

    /// The ramp's own linear-in-time part is indistinguishable from secular motion
    /// and is kept; everything else of it is removed exactly.
    #[test]
    fn time_varying_ramp_is_removed_down_to_its_linear_part() {
        let mut disp = stack(|t, r, c| secular(r, c, DAYS[t]) + ramp(t, r, c));
        let mask = Array2::from_elem((20, 30), true);
        remove_nonlinear_ramp(&mut disp, &DAYS, mask.view()).unwrap();
        let line = TimeLine::new(&DAYS);
        for ((b, r, c), value) in disp.indexed_iter() {
            let series: Vec<f64> = (0..DAYS.len()).map(|t| ramp(t, r, c)).collect();
            let (i, s) = line.fit(&series);
            let kept_ramp = (i + s * DAYS[b + 1]) - (i + s * DAYS[0]);
            let expected = secular(r, c, DAYS[b + 1]) - secular(r, c, DAYS[0]) + kept_ramp;
            assert!(
                (value - expected).abs() < 1e-9,
                "({b},{r},{c}) {value} vs {expected}"
            );
        }
    }

    #[test]
    fn masked_and_non_finite_pixels_stay_out_of_the_fit() {
        let mut clean = stack(|t, r, c| secular(r, c, DAYS[t]) + ramp(t, r, c));
        let mut dirty = clean.clone();
        let mut mask = Array2::from_elem((20, 30), true);
        for c in 0..5 {
            mask[(0, c)] = false;
            dirty[(2, 0, c)] = 1e6;
        }
        dirty[(1, 5, 5)] = f64::NAN;
        let mut clean_mask = mask.clone();
        clean_mask[(5, 5)] = false;
        let a = remove_nonlinear_ramp(&mut clean, &DAYS, clean_mask.view()).unwrap();
        let b = remove_nonlinear_ramp(&mut dirty, &DAYS, mask.view()).unwrap();
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-9));
        assert!(dirty[(1, 5, 5)].is_nan());
    }

    #[test]
    fn too_few_fit_pixels_or_dates_is_refused() {
        let mut disp = stack(ramp);
        let mut mask = Array2::from_elem((20, 30), false);
        mask[(0, 0)] = true;
        assert!(remove_nonlinear_ramp(&mut disp, &DAYS, mask.view()).is_err());
        let mut short = Array3::<f64>::zeros((1, 20, 30));
        let all = Array2::from_elem((20, 30), true);
        assert!(remove_nonlinear_ramp(&mut short, &DAYS[..2], all.view()).is_err());
    }
}

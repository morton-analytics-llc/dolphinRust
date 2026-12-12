//! Residual shift between two amplitude images on one grid, by incoherent
//! amplitude cross-correlation: the NISAR ATBD §5.3–5.5 dense offsets and
//! outlier culling, reduced to one robust shift for an AOI crop.
//!
//! - **Chips.** The grid is cut into [`CHIP`] × [`CHIP`] chips; a chip with a
//!   non-finite pixel in either image is skipped.
//! - **Per chip.** Zero-mean amplitudes; the reference is kept on the chip
//!   inset by 2·[`MAX_SHIFT`] and zero outside, so its FFT correlation
//!   with the whole secondary chip has no wrap-around term for any shift
//!   searched (the template-in-search-window layout of ampcor). The integer
//!   peak within ±[`MAX_SHIFT`] pixels, then the peak refined to
//!   1/[`UPSAMPLE`] pixel by matrix-multiply DFT upsampling of the
//!   cross-power spectrum over ±0.75 pixel around it (Guizar-Sicairos,
//!   Thurman & Fienup 2008, Opt. Lett. 33(2)). A peak on the edge of the
//!   search window is not a maximum and the chip is rejected.
//! - **Robust reduction.** The median of the chip shifts per axis; chips
//!   more than 3σ from it on either axis (σ = 1.4826 · MAD, at least
//!   1/[`UPSAMPLE`]) are rejected and the median of the rest is the shift.
//!   Fewer than [`MIN_CHIPS`] retained chips give no shift.

use std::sync::Arc;

use ndarray::{s, Array2, ArrayView2};
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

use crate::error::{L1Error, Result};

/// Chip side (pixels).
pub const CHIP: usize = 64;
/// Largest integer shift searched (pixels). Geometric NISAR coregistration
/// is good to about a pixel (ATBD §5.3), so a larger peak is not a residual.
pub const MAX_SHIFT: i64 = 4;
/// Upsampling factor of the correlation peak.
pub const UPSAMPLE: usize = 16;
/// Fewest retained chips that give a shift.
pub const MIN_CHIPS: usize = 3;
/// Outlier threshold in robust standard deviations.
const OUTLIER_SIGMA: f64 = 3.0;

/// The shift of `secondary` against `reference`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShiftEstimate {
    /// `[rows, columns]` such that `secondary(p) ≈ reference(p − shift)`;
    /// `None` when fewer than [`MIN_CHIPS`] chips are retained.
    pub shift: Option<[f64; 2]>,
    /// Chips whose shift entered the estimate.
    pub chips_used: usize,
    /// Correlated chips rejected (peak on the search edge, or outlier).
    pub chips_rejected: usize,
    /// Centre pixel `[row, column]` of the middle retained chip.
    pub centre: Option<[usize; 2]>,
}

/// 2-D FFT in place of a square array, rows then columns.
fn fft2(data: &mut Array2<Complex64>, fft: &Arc<dyn Fft<f64>>) {
    for pass in 0..2 {
        let mut rows = if pass == 0 {
            data.as_standard_layout().into_owned()
        } else {
            data.t().as_standard_layout().into_owned()
        };
        if let Some(buffer) = rows.as_slice_mut() {
            fft.process(buffer);
        }
        *data = if pass == 0 {
            rows
        } else {
            rows.t().as_standard_layout().into_owned()
        };
    }
}

/// Signed DFT frequency of bin `j` of `n`.
fn frequency(j: usize, n: usize) -> f64 {
    if j < n / 2 {
        j as f64
    } else {
        j as f64 - n as f64
    }
}

/// Zero-mean complex copy of the part of a chip `inset` pixels in from each
/// edge, zero outside it.
fn centred(chip: ArrayView2<f32>, inset: usize) -> Array2<Complex64> {
    let (rows, cols) = chip.dim();
    let inner = chip.slice(s![inset..rows - inset, inset..cols - inset]);
    let mean = inner.iter().map(|&v| f64::from(v)).sum::<f64>() / inner.len() as f64;
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        let inside = (inset..rows - inset).contains(&i) && (inset..cols - inset).contains(&j);
        let value = if inside {
            f64::from(chip[[i, j]]) - mean
        } else {
            0.0
        };
        Complex64::new(value, 0.0)
    })
}

/// Shift of one chip pair, `None` when the peak is on the search edge.
fn chip_shift(
    reference: ArrayView2<f32>,
    secondary: ArrayView2<f32>,
    forward: &Arc<dyn Fft<f64>>,
    inverse: &Arc<dyn Fft<f64>>,
) -> Option<[f64; 2]> {
    let n = CHIP;
    let mut a = centred(reference, 2 * MAX_SHIFT as usize);
    let mut b = centred(secondary, 0);
    fft2(&mut a, forward);
    fft2(&mut b, forward);
    let cross = Array2::from_shape_fn((n, n), |(i, j)| a[[i, j]].conj() * b[[i, j]]);
    let mut correlation = cross.clone();
    fft2(&mut correlation, inverse);
    let wrap = |k: i64| k.rem_euclid(n as i64) as usize;
    let mut peak = (0_i64, 0_i64, f64::MIN);
    for dr in -MAX_SHIFT..=MAX_SHIFT {
        for dc in -MAX_SHIFT..=MAX_SHIFT {
            let value = correlation[[wrap(dr), wrap(dc)]].re;
            if value > peak.2 {
                peak = (dr, dc, value);
            }
        }
    }
    let (r0, c0, _) = peak;
    if r0.abs() == MAX_SHIFT || c0.abs() == MAX_SHIFT {
        return None;
    }
    // Upsampled correlation on offsets (k − half) / UPSAMPLE around the
    // integer peak: CC(u, v) = Σ R(f_r, f_c) exp(i2π(f_r u + f_c v)/n),
    // separably over columns, then rows.
    let half = 3 * UPSAMPLE / 4;
    let m = 2 * half + 1;
    let offset = |k: usize, base: i64| base as f64 + (k as f64 - half as f64) / UPSAMPLE as f64;
    let kernel = |base: i64| {
        Array2::from_shape_fn((m, n), |(k, j)| {
            let phase = std::f64::consts::TAU * frequency(j, n) * offset(k, base) / n as f64;
            Complex64::from_polar(1.0, phase)
        })
    };
    let (rows_kernel, cols_kernel) = (kernel(r0), kernel(c0));
    let partial = cross.dot(&cols_kernel.t());
    let upsampled = rows_kernel.dot(&partial);
    let (mut best, mut at) = (f64::MIN, (half, half));
    for ((k, l), value) in upsampled.indexed_iter() {
        if value.re > best {
            best = value.re;
            at = (k, l);
        }
    }
    Some([offset(at.0, r0), offset(at.1, c0)])
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// Estimate the shift of `secondary` against `reference` (amplitudes on one
/// grid, non-finite where invalid).
///
/// # Errors
/// Images of different shapes.
pub fn estimate_shift(
    reference: ArrayView2<f32>,
    secondary: ArrayView2<f32>,
) -> Result<ShiftEstimate> {
    if reference.dim() != secondary.dim() {
        return Err(L1Error::Product(format!(
            "reference {:?} and secondary {:?} grids differ",
            reference.dim(),
            secondary.dim()
        )));
    }
    let mut planner = FftPlanner::<f64>::new();
    let (forward, inverse) = (
        planner.plan_fft_forward(CHIP),
        planner.plan_fft_inverse(CHIP),
    );
    let (rows, cols) = reference.dim();
    let mut shifts: Vec<([usize; 2], [f64; 2])> = Vec::new();
    let mut correlated = 0;
    for r in (0..rows.saturating_sub(CHIP - 1)).step_by(CHIP) {
        for c in (0..cols.saturating_sub(CHIP - 1)).step_by(CHIP) {
            let window = s![r..r + CHIP, c..c + CHIP];
            let (a, b) = (reference.slice(window), secondary.slice(window));
            if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
                continue;
            }
            correlated += 1;
            if let Some(shift) = chip_shift(a, b, &forward, &inverse) {
                shifts.push(([r + CHIP / 2, c + CHIP / 2], shift));
            }
        }
    }
    if shifts.len() >= MIN_CHIPS {
        let floor = 1.0 / UPSAMPLE as f64;
        let mut keep = vec![true; shifts.len()];
        for axis in 0..2 {
            let mut values: Vec<f64> = shifts.iter().map(|(_, s)| s[axis]).collect();
            let centre = median(&mut values);
            let mut deviations: Vec<f64> = values.iter().map(|v| (v - centre).abs()).collect();
            let sigma = (1.4826 * median(&mut deviations)).max(floor);
            for (k, (_, s)) in shifts.iter().enumerate() {
                keep[k] &= (s[axis] - centre).abs() <= OUTLIER_SIGMA * sigma;
            }
        }
        let mut k = 0;
        shifts.retain(|_| {
            k += 1;
            keep[k - 1]
        });
    }
    let chips_used = shifts.len();
    let shift = (chips_used >= MIN_CHIPS).then(|| {
        let axis = |a: usize| median(&mut shifts.iter().map(|(_, s)| s[a]).collect::<Vec<_>>());
        [axis(0), axis(1)]
    });
    Ok(ShiftEstimate {
        shift,
        chips_used,
        chips_rejected: correlated - chips_used,
        centre: shifts.get(chips_used / 2).map(|(centre, _)| *centre),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 256;

    /// Spectrum of a synthetic speckle-free texture: xorshift noise with the
    /// spectrum cut at a quarter of Nyquist.
    fn texture(seed: u64) -> Array2<Complex64> {
        let mut state = seed;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let mut field = Array2::from_shape_fn((SIDE, SIDE), |_| Complex64::new(next(), 0.0));
        let mut planner = FftPlanner::<f64>::new();
        fft2(&mut field, &planner.plan_fft_forward(SIDE));
        let cut = SIDE as f64 / 8.0;
        for ((i, j), v) in field.indexed_iter_mut() {
            if frequency(i, SIDE).abs() > cut || frequency(j, SIDE).abs() > cut {
                *v = Complex64::new(0.0, 0.0);
            }
        }
        field
    }

    /// The image of spectrum `spectrum` moved by `shift` pixels:
    /// `image(p) = original(p − shift)`, exact for a band-limited field.
    fn shifted(spectrum: &Array2<Complex64>, shift: [f64; 2]) -> Array2<f32> {
        let mut field = Array2::from_shape_fn((SIDE, SIDE), |(i, j)| {
            let phase = -std::f64::consts::TAU
                * (frequency(i, SIDE) * shift[0] + frequency(j, SIDE) * shift[1])
                / SIDE as f64;
            spectrum[[i, j]] * Complex64::from_polar(1.0, phase)
        });
        let mut planner = FftPlanner::<f64>::new();
        fft2(&mut field, &planner.plan_fft_inverse(SIDE));
        let scale = 1.0 / (SIDE * SIDE) as f64;
        let real = field.mapv(|v| v.re * scale);
        let spread = real.iter().map(|v| v.abs()).fold(0.0, f64::max);
        real.mapv(|v| (1.0 + 0.8 * v / spread) as f32)
    }

    /// A known subpixel shift is recovered to within 1/16 pixel per axis on
    /// all 16 chips of a 256 × 256 grid.
    #[test]
    fn recovers_a_known_subpixel_shift() {
        let spectrum = texture(0x9e37_79b9_7f4a_7c15);
        let reference = shifted(&spectrum, [0.0, 0.0]);
        let truth = [0.37, -0.81];
        let secondary = shifted(&spectrum, truth);
        let estimate = estimate_shift(reference.view(), secondary.view()).unwrap();
        let shift = estimate.shift.unwrap();
        assert!((shift[0] - truth[0]).abs() <= 1.0 / 16.0, "{shift:?}");
        assert!((shift[1] - truth[1]).abs() <= 1.0 / 16.0, "{shift:?}");
        assert_eq!((estimate.chips_used, estimate.chips_rejected), (16, 0));
    }

    /// A chip of unrelated texture is rejected, chips with invalid pixels
    /// are skipped, and the shift is still recovered.
    #[test]
    fn rejects_an_outlier_chip_and_skips_invalid_ones() {
        let spectrum = texture(0x2545_f491_4f6c_dd1d);
        let reference = shifted(&spectrum, [0.0, 0.0]);
        let truth = [-1.6, 0.25];
        let mut secondary = shifted(&spectrum, truth);
        let other = shifted(&texture(7), [2.5, -2.5]);
        let chip = s![64..128, 128..192];
        secondary.slice_mut(chip).assign(&other.slice(chip));
        secondary[[10, 10]] = f32::NAN;
        let estimate = estimate_shift(reference.view(), secondary.view()).unwrap();
        let shift = estimate.shift.unwrap();
        assert!((shift[0] - truth[0]).abs() <= 1.0 / 16.0, "{shift:?}");
        assert!((shift[1] - truth[1]).abs() <= 1.0 / 16.0, "{shift:?}");
        assert_eq!(estimate.chips_used + estimate.chips_rejected, 15);
        assert!(estimate.chips_rejected >= 1);
    }

    /// Fewer than three valid chips give no shift.
    #[test]
    fn too_few_chips_give_no_shift() {
        let spectrum = texture(11);
        let reference = shifted(&spectrum, [0.0, 0.0]);
        let mut secondary = shifted(&spectrum, [0.5, 0.5]);
        secondary.slice_mut(s![64.., ..]).fill(f32::NAN);
        secondary.slice_mut(s![..64, 128..]).fill(f32::NAN);
        let estimate = estimate_shift(reference.view(), secondary.view()).unwrap();
        assert_eq!(estimate.shift, None);
        assert_eq!(estimate.chips_used + estimate.chips_rejected, 2);
    }
}

//! Radar-grid interferogram formation, a port of the NISAR InSAR workflow's
//! resampling and crossmultiplication stages (ISCE3 v0.25.24):
//! `cxx/isce3/image/Resample.cpp:resampleToCoords` and
//! `cxx/isce3/signal/Crossmul.cpp`.

use std::sync::Arc;

use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, Axis, Zip};
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::interp::SincKernel;

/// Resample `slc` onto the reference grid: output pixel `(i, j)` is read at
/// `(i + azimuth_offsets[(i, j)], j + range_offsets[(i, j)])`, the offsets in
/// pixels of `slc`. `doppler_step` gives the Doppler phase advance per line (rad)
/// at a fractional `(row, col)` of `slc`, or `None` outside the Doppler table.
/// Pixels whose 9 x 9 chip leaves `slc`, or with a NaN offset, are zero, as the
/// workflow fills them.
pub fn resample(
    slc: ArrayView2<Complex32>,
    azimuth_offsets: ArrayView2<f64>,
    range_offsets: ArrayView2<f64>,
    doppler_step: impl Fn(f64, f64) -> Option<f64> + Sync,
) -> Array2<Complex32> {
    let kernel = SincKernel::new();
    let mut out = Array2::zeros(azimuth_offsets.dim());
    Zip::indexed(&mut out)
        .and(azimuth_offsets)
        .and(range_offsets)
        .par_for_each(|(row, col), out, &azimuth, &range| {
            let (at_row, at_col) = (row as f64 + azimuth, col as f64 + range);
            if at_row.is_nan() || at_col.is_nan() {
                return;
            }
            if let Some(step) = doppler_step(at_row, at_col) {
                *out = kernel
                    .interpolate(slc, at_row, at_col, step)
                    .unwrap_or_default();
            }
        });
    out
}

/// Crossmultiplication settings, defaulting to the NISAR workflow's
/// (`share/nisar/defaults/insar.yaml`, `crossmul`).
#[derive(Debug, Clone, Copy)]
pub struct CrossmulOptions {
    /// Looks along `(azimuth, range)`.
    pub looks: (usize, usize),
    /// Range oversampling of the SLCs before they are multiplied.
    pub oversample: usize,
}

impl Default for CrossmulOptions {
    fn default() -> Self {
        Self {
            looks: (11, 11),
            oversample: 2,
        }
    }
}

/// Range offsets that flatten the interferogram: the phase of the geometric
/// range difference, `4 pi / wavelength * (offset * spacing + start_difference)`.
pub struct Flattening<'a> {
    /// Geometric range offset of the secondary (pixels), per reference pixel.
    pub range_offsets: ArrayView2<'a, f64>,
    /// Slant-range pixel spacing (m).
    pub range_spacing: f64,
    /// Secondary minus reference starting range (m).
    pub start_difference: f64,
    /// Radar wavelength (m).
    pub wavelength: f64,
}

/// Multilooked interferogram and coherence magnitude.
pub struct Interferogram {
    /// `reference * conj(secondary)`, flattened and averaged.
    pub wrapped: Array2<Complex32>,
    /// Coherence magnitude.
    pub coherence: Array2<f32>,
}

/// Multiply a coregistered pair (`Crossmul::crossmul`). Rows and columns that do
/// not fill a whole look window are dropped, as ISCE3 drops them.
pub fn crossmul(
    reference: ArrayView2<Complex32>,
    secondary: ArrayView2<Complex32>,
    flattening: Option<&Flattening>,
    options: CrossmulOptions,
) -> Interferogram {
    assert_eq!(
        reference.dim(),
        secondary.dim(),
        "coregistered shapes differ"
    );
    let (rows, cols) = reference.dim();
    let (look_rows, look_cols) = options.looks;
    let shape = (rows / look_rows, cols / look_cols);
    let upsampler = Upsampler::new(cols, options.oversample);
    let mut wrapped = Array2::<Complex32>::zeros(shape);
    let mut coherence = Array2::<f32>::zeros(shape);
    wrapped
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(coherence.axis_iter_mut(Axis(0)))
        .enumerate()
        .for_each(|(out_row, (mut wrapped, mut coherence))| {
            let mut sum = vec![Complex32::default(); shape.1];
            let mut power = vec![[0.0_f32; 2]; shape.1];
            for row in out_row * look_rows..(out_row + 1) * look_rows {
                let first = upsampler.line(reference.row(row).iter().copied());
                let second = upsampler.line(secondary.row(row).iter().copied());
                let samples = first
                    .chunks_exact(options.oversample)
                    .zip(second.chunks_exact(options.oversample));
                for (col, (first, second)) in samples.take(shape.1 * look_cols).enumerate() {
                    let mut product: Complex32 =
                        first.iter().zip(second).map(|(a, b)| a * b.conj()).sum();
                    product /= options.oversample as f32;
                    if let Some(flat) = flattening {
                        product *= flat.conjugate_phasor((row, col));
                    }
                    let out = col / look_cols;
                    sum[out] += product;
                    power[out][0] += first.iter().map(Complex32::norm_sqr).sum::<f32>();
                    power[out][1] += second.iter().map(Complex32::norm_sqr).sum::<f32>();
                }
            }
            let looks = (look_rows * look_cols) as f32;
            for (col, (sum, [first, second])) in sum.iter().zip(power).enumerate() {
                let mean = sum / looks;
                let samples = looks * options.oversample as f32;
                wrapped[col] = mean;
                coherence[col] = mean.norm() / ((first / samples) * (second / samples)).sqrt();
            }
        });
    Interferogram { wrapped, coherence }
}

impl Flattening<'_> {
    fn conjugate_phasor(&self, pixel: (usize, usize)) -> Complex32 {
        let offset = self.range_offsets[pixel] + self.start_difference / self.range_spacing;
        let phase = 4.0 * std::f64::consts::PI * self.range_spacing * offset / self.wavelength;
        Complex32::new(phase.cos() as f32, -phase.sin() as f32)
    }
}

/// Range oversampling by zero padding the spectrum of the line, itself padded to
/// a power of two, with the half-sample alignment ISCE3 applies so that the mean
/// of each pixel's oversampled values sits on the pixel (`lookdownShiftImpact`).
struct Upsampler {
    factor: usize,
    size: usize,
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    shift: Vec<Complex32>,
}

impl Upsampler {
    fn new(cols: usize, factor: usize) -> Self {
        let size = cols.next_power_of_two();
        let total = size * factor;
        let mut planner = FftPlanner::new();
        let shift = (1.0 - 1.0 / factor as f64) / 2.0;
        let shift = (0..total)
            .map(|bin| {
                let bin = bin as f64;
                let signed = if bin < (total as f64 / 2.0).ceil() {
                    bin
                } else {
                    bin - total as f64
                };
                // Cycles per input sample.
                let frequency = signed / size as f64;
                let phase = -shift * std::f64::consts::TAU * frequency;
                Complex32::new(phase.cos() as f32, phase.sin() as f32)
            })
            .collect();
        Self {
            factor,
            size,
            forward: planner.plan_fft_forward(size),
            inverse: planner.plan_fft_inverse(total),
            shift,
        }
    }

    fn line(&self, samples: impl Iterator<Item = Complex32>) -> Vec<Complex32> {
        let mut spectrum: Vec<Complex32> = samples.collect();
        if self.factor == 1 {
            return spectrum;
        }
        spectrum.resize(self.size, Complex32::default());
        self.forward.process(&mut spectrum);
        let mut padded = vec![Complex32::default(); self.size * self.factor];
        let (low, high) = spectrum.split_at(self.size.div_ceil(2));
        padded[..low.len()].copy_from_slice(low);
        let start = padded.len() - high.len();
        padded[start..].copy_from_slice(high);
        padded
            .iter_mut()
            .zip(&self.shift)
            .for_each(|(value, shift)| *value *= shift);
        self.inverse.process(&mut padded);
        padded
            .iter_mut()
            .for_each(|value| *value /= self.size as f32);
        padded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Resampling by a whole-pixel shift reads the shifted pixel; outside the
    /// image the output is zero.
    #[test]
    fn whole_pixel_offsets_read_the_shifted_sample() {
        let slc = Array2::from_shape_fn((24, 26), |(r, c)| {
            Complex32::from_polar(1.0 + r as f32, 0.3 * c as f32)
        });
        let shift = |v| Array2::from_elem((24, 26), v);
        let out = resample(slc.view(), shift(2.0).view(), shift(-1.0).view(), |_, _| {
            Some(0.4)
        });
        assert!((out[(10, 12)] - slc[(12, 11)]).norm() < 1e-4);
        assert_eq!(out[(22, 12)], Complex32::default());
    }

    /// A pair that differs only by the flattening phase gives a flat, fully
    /// coherent interferogram.
    #[test]
    fn flattening_removes_the_geometric_phase() {
        let (rows, cols) = (22, 64);
        let offsets = Array2::from_shape_fn((rows, cols), |(r, c)| 1e-3 * (r + 2 * c) as f64);
        let flat = Flattening {
            range_offsets: offsets.view(),
            range_spacing: 2.0,
            start_difference: 0.3,
            wavelength: 0.24,
        };
        let reference = Array2::from_shape_fn((rows, cols), |(r, c)| {
            Complex32::from_polar(1.0, 0.05 * (r + c) as f32)
        });
        let secondary = Array2::from_shape_fn((rows, cols), |pixel| {
            reference[pixel] * flat.conjugate_phasor(pixel)
        });
        let options = CrossmulOptions {
            looks: (11, 8),
            oversample: 1,
        };
        let out = crossmul(reference.view(), secondary.view(), Some(&flat), options);
        assert_eq!(out.wrapped.dim(), (2, 8));
        for (value, coherence) in out.wrapped.iter().zip(&out.coherence) {
            assert!((value - Complex32::new(1.0, 0.0)).norm() < 1e-4);
            assert!((coherence - 1.0).abs() < 1e-4);
        }
    }
}

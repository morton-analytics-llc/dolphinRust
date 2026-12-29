//! ISCE3's 8-tap sinc interpolation of complex SAR samples: a port of
//! `isce3::core::Sinc2dInterpolator` (`cxx/isce3/core/Sinc2dInterpolator.cpp`,
//! v0.25.24) as `geocodeSlc` calls it (`cxx/isce3/geocode/geocodeSlc.cpp`,
//! `interpolate`): a 9 x 9 chip around the integer sample is demodulated by
//! the Doppler at the output pixel, interpolated, and remodulated.
//!
//! The kernel is tabulated at 1/8192 sample (`SINC_SUB`), Hann weighted, and
//! normalised per fraction; the fraction is truncated to the table, not
//! rounded, as in ISCE3.

use ndarray::ArrayView2;
use num_complex::Complex32;

/// Kernel length (taps), ISCE3 `SINC_LEN`.
pub const SINC_TAPS: usize = 8;
/// Taps before the integer sample: the kernel spans `floor(x) − 3 ..= floor(x) + 4`.
pub const SINC_BEFORE: usize = SINC_TAPS / 2 - 1;
/// Half-width of the chip that must lie inside the image, ISCE3 `SINC_HALF`.
pub const CHIP_HALF: usize = 4;
/// Table entries per sample, ISCE3 `SINC_SUB`.
const SUBSAMPLES: usize = 8192;

/// Tabulated windowed-sinc kernel.
pub struct SincKernel {
    table: Vec<[f32; SINC_TAPS]>,
}

impl Default for SincKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl SincKernel {
    /// Build the table (`_sinc_coef` with `beta = 1`, `pedestal = 0`, weighted).
    pub fn new() -> Self {
        let offset = ((SUBSAMPLES * SINC_TAPS) as f64 - 1.0) / 2.0;
        let coefficient = |i: usize| {
            let from_centre = i as f64 - offset;
            let window = 0.5 + 0.5 * (std::f64::consts::PI * from_centre / offset).cos();
            sinc(from_centre.floor() / SUBSAMPLES as f64) * window
        };
        let table = (0..SUBSAMPLES)
            .map(|fraction| {
                // ISCE3 stores the taps last sample first.
                let raw: [f64; SINC_TAPS] = std::array::from_fn(|tap| {
                    coefficient(fraction + SUBSAMPLES * (SINC_TAPS - 1 - tap))
                });
                let sum: f64 = raw.iter().sum();
                raw.map(|v| (v / sum) as f32)
            })
            .collect();
        Self { table }
    }

    fn weights(&self, fraction: f64) -> &[f32; SINC_TAPS] {
        &self.table[((fraction * SUBSAMPLES as f64) as usize).min(SUBSAMPLES - 1)]
    }

    /// Interpolate `data` at fractional `(row, col)`. `doppler_step` is the
    /// Doppler phase advance per line (rad) taken off the chip before
    /// interpolating and restored after. `None` when the chip leaves `data`.
    pub fn interpolate(
        &self,
        data: ArrayView2<Complex32>,
        row: f64,
        col: f64,
        doppler_step: f64,
    ) -> Option<Complex32> {
        let (rows, cols) = data.dim();
        if row < CHIP_HALF as f64 || col < CHIP_HALF as f64 {
            return None;
        }
        let (r_int, c_int) = (row as usize, col as usize);
        if r_int + CHIP_HALF >= rows || c_int + CHIP_HALF >= cols {
            return None;
        }
        let (fr, fc) = (row - r_int as f64, col - c_int as f64);
        let (wr, wc) = (self.weights(fr), self.weights(fc));
        let (r0, c0) = (r_int - SINC_BEFORE, c_int - SINC_BEFORE);
        let mut sum = Complex32::new(0.0, 0.0);
        for (i, w_row) in wr.iter().enumerate() {
            let phase = doppler_step * (i as f64 - SINC_BEFORE as f64);
            let demodulate = Complex32::new(phase.cos() as f32, -phase.sin() as f32);
            let along: Complex32 = (0..SINC_TAPS).map(|j| data[[r0 + i, c0 + j]] * wc[j]).sum();
            sum += along * demodulate * *w_row;
        }
        let restore = doppler_step * fr;
        Some(sum * Complex32::new(restore.cos() as f32, restore.sin() as f32))
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        return 1.0;
    }
    let px = std::f64::consts::PI * x;
    px.sin() / px
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    /// A complex tone at 0.08 / 0.15 cycles/sample is reproduced at off-grid
    /// points to within 2 % amplitude (the 8-tap Hann taper that ISCE3's
    /// `Sinc2dInterpolator` also has costs 1.1 % at 0.15 cycles/sample) and
    /// 0.01 rad phase; integer positions return the sample itself.
    #[test]
    fn reproduces_bandlimited_tone() {
        let tone = |r: f64, c: f64| {
            let phase = 2.0 * std::f64::consts::PI * (0.08 * r + 0.15 * c);
            Complex32::new(phase.cos() as f32, phase.sin() as f32)
        };
        let data = Array2::from_shape_fn((32, 32), |(r, c)| tone(r as f64, c as f64));
        let kernel = SincKernel::new();
        for &(r, c) in &[(10.25, 12.6), (15.5, 15.5), (20.9, 9.1)] {
            let got = kernel.interpolate(data.view(), r, c, 0.0).unwrap();
            let want = tone(r, c);
            assert!((got.norm() - 1.0).abs() < 0.02, "{}", got.norm());
            assert!((got * want.conj()).arg().abs() < 0.01);
        }
        let exact = kernel.interpolate(data.view(), 12.0, 13.0, 0.0).unwrap();
        assert!((exact - data[[12, 13]]).norm() < 1e-5);
        assert!(kernel.interpolate(data.view(), 2.5, 10.0, 0.0).is_none());
        assert!(kernel.interpolate(data.view(), 10.0, 28.5, 0.0).is_none());
    }
}

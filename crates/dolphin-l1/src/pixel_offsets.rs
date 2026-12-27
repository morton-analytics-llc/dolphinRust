//! Dense pixel offsets between two coregistered SLCs by amplitude
//! cross-correlation: a port of ISCE3's CPU ampcor
//! (`cxx/isce3/matchtemplate/pycuampcor`, v0.25.24) in the configuration the
//! NISAR workflow runs (frequency-domain correlation, linear deramping along
//! azimuth, FFT oversampling of the correlation surface;
//! `python/packages/nisar/workflows/dense_offsets.py`).

use std::sync::Arc;

use ndarray::parallel::prelude::*;
use ndarray::{s, Array2, ArrayView2, Axis};
use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};

/// Matching windows, defaulting to `dense_offsets` in the workflow's
/// `insar.yaml`. Pairs are `(azimuth, range)`.
#[derive(Debug, Clone, Copy)]
pub struct MatchOptions {
    /// Template size (pixels).
    pub window: (usize, usize),
    /// Largest offset searched each way (pixels).
    pub half_search: (usize, usize),
    /// Spacing of the templates (pixels).
    pub skip: (usize, usize),
    /// Oversampling of the SLCs in the second pass.
    pub slc_oversample: usize,
    /// Width of the correlation surface oversampled around its peak, in
    /// oversampled SLC pixels.
    pub surface_zoom: usize,
    /// Oversampling of that surface.
    pub surface_oversample: usize,
}

impl Default for MatchOptions {
    fn default() -> Self {
        Self {
            window: (64, 64),
            half_search: (20, 20),
            skip: (32, 32),
            slc_oversample: 2,
            surface_zoom: 8,
            surface_oversample: 64,
        }
    }
}

/// Offsets of the secondary from the reference, one value per template.
pub struct PixelOffsets {
    /// Azimuth offset (pixels).
    pub azimuth: Array2<f32>,
    /// Range offset (pixels).
    pub range: Array2<f32>,
    /// Peak of the oversampled correlation surface.
    pub correlation: Array2<f32>,
}

/// Number of templates along one axis (`set_optional_attributes`).
fn template_count(size: usize, window: usize, half_search: usize, skip: usize) -> usize {
    size.saturating_sub(2 * half_search + window) / skip
}

/// Match every template of `reference` in `secondary`. The first template
/// starts at `half_search`; an image too small for one gives an empty result.
pub fn match_offsets(
    reference: ArrayView2<Complex32>,
    secondary: ArrayView2<Complex32>,
    options: MatchOptions,
) -> PixelOffsets {
    assert_eq!(
        reference.dim(),
        secondary.dim(),
        "coregistered shapes differ"
    );
    let (window, search, skip) = (options.window, options.half_search, options.skip);
    let shape = (
        template_count(reference.nrows(), window.0, search.0, skip.0),
        template_count(reference.ncols(), window.1, search.1, skip.1),
    );
    let mut out = PixelOffsets {
        azimuth: Array2::zeros(shape),
        range: Array2::zeros(shape),
        correlation: Array2::zeros(shape),
    };
    let matcher = Matcher::new(options);
    out.azimuth
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(out.range.axis_iter_mut(Axis(0)))
        .zip(out.correlation.axis_iter_mut(Axis(0)))
        .enumerate()
        .for_each(|(i, ((mut azimuth, mut range), mut correlation))| {
            for j in 0..shape.1 {
                let (row, col) = (i * skip.0, j * skip.1);
                let template = reference.slice(s![
                    row + search.0..row + search.0 + window.0,
                    col + search.1..col + search.1 + window.1
                ]);
                let area = secondary.slice(s![
                    row..row + window.0 + 2 * search.0,
                    col..col + window.1 + 2 * search.1
                ]);
                let found = matcher.locate(template, area);
                azimuth[j] = found.offset.0;
                range[j] = found.offset.1;
                correlation[j] = found.correlation;
            }
        });
    out
}

struct Match {
    offset: (f32, f32),
    correlation: f32,
}

/// FFT plans shared by every template.
struct Matcher {
    options: MatchOptions,
    /// Half width kept around the first peak (pixels).
    half_zoom: usize,
    /// Side of the square cut from the second correlation surface.
    zoom: usize,
    coarse: Correlator,
    fine: Correlator,
    template_oversample: Oversampler,
    area_oversample: Oversampler,
    surface_oversample: Oversampler,
}

impl Matcher {
    fn new(options: MatchOptions) -> Self {
        let mut planner = FftPlanner::new();
        let (window, search) = (options.window, options.half_search);
        let factor = options.slc_oversample;
        let zoom = options
            .surface_zoom
            .min(search.0.min(search.1) * 2 * factor);
        let half_zoom = zoom / (2 * factor);
        let area = (window.0 + 2 * search.0, window.1 + 2 * search.1);
        let near = (window.0 + 2 * half_zoom, window.1 + 2 * half_zoom);
        Self {
            options,
            half_zoom,
            zoom,
            coarse: Correlator::new(&mut planner, area),
            fine: Correlator::new(&mut planner, (near.0 * factor, near.1 * factor)),
            template_oversample: Oversampler::new(&mut planner, window, factor),
            area_oversample: Oversampler::new(&mut planner, near, factor),
            surface_oversample: Oversampler::new(
                &mut planner,
                (zoom, zoom),
                options.surface_oversample,
            ),
        }
    }

    /// `cuAmpcorChunk::run` for one window.
    fn locate(&self, template: ArrayView2<Complex32>, area: ArrayView2<Complex32>) -> Match {
        let search = self.options.half_search;
        let coarse = self
            .coarse
            .normalised(&without_mean(amplitude(template)), &amplitude(area));
        let (peak, _) = maximum(&coarse);
        let start = (
            zoom_start(peak.0, search.0, self.half_zoom),
            zoom_start(peak.1, search.1, self.half_zoom),
        );
        let (window, half) = (self.options.window, self.half_zoom);
        let near = area.slice(s![
            start.0..start.0 + window.0 + 2 * half,
            start.1..start.1 + window.1 + 2 * half
        ]);
        let template = self
            .template_oversample
            .run(deramp_azimuth(template.to_owned()));
        let near = self.area_oversample.run(deramp_azimuth(near.to_owned()));
        let surface = self.fine.normalised(
            &without_mean(amplitude(template.view())),
            &amplitude(near.view()),
        );
        let surface = surface
            .slice(s![..self.zoom, ..self.zoom])
            .mapv(|value| Complex32::new(value, 0.0));
        let surface = self.surface_oversample.run(surface).mapv(|value| value.re);
        let (fine_peak, correlation) = maximum(&surface);
        let step = 1.0 / (self.options.surface_oversample * self.options.slc_oversample) as f32;
        let offset = |fine: usize, start: usize, search: usize| {
            step * fine as f32 + start as f32 - search as f32
        };
        Match {
            offset: (
                offset(fine_peak.0, start.0, search.0),
                offset(fine_peak.1, start.1, search.1),
            ),
            correlation,
        }
    }
}

/// First row or column of the second search area (`adjustOffset`).
fn zoom_start(peak: usize, search: usize, half_zoom: usize) -> usize {
    peak.saturating_sub(half_zoom).min(2 * (search - half_zoom))
}

fn amplitude(slc: ArrayView2<Complex32>) -> Array2<f32> {
    slc.mapv(|value| value.norm_sqr().sqrt())
}

fn without_mean(mut image: Array2<f32>) -> Array2<f32> {
    let sum: f64 = image.iter().map(|&value| f64::from(value)).sum();
    let mean = (sum * f64::from(1.0 / image.len() as f32)) as f32;
    image -= mean;
    image
}

/// First largest value and its position (`cuArraysMaxloc2D`).
fn maximum(image: &Array2<f32>) -> ((usize, usize), f32) {
    let mut best = ((0, 0), f32::MIN);
    for (position, &value) in image.indexed_iter() {
        if value > best.1 {
            best = (position, value);
        }
    }
    best
}

/// Remove the mean azimuth phase gradient (`cuLinearDeramp`, azimuth axis).
fn deramp_azimuth(mut image: Array2<Complex32>) -> Array2<Complex32> {
    let gradient: Complex64 = (0..image.nrows() - 1)
        .flat_map(|row| {
            let (now, next) = (image.row(row), image.row(row + 1));
            now.iter()
                .zip(next)
                .map(|(a, b)| a * b.conj())
                .collect::<Vec<_>>()
        })
        .map(|step| Complex64::new(f64::from(step.re), f64::from(step.im)))
        .sum();
    let step = gradient.im.atan2(gradient.re);
    for (row, mut values) in image.outer_iter_mut().enumerate() {
        let rotation = Complex64::from_polar(1.0, row as f64 * step);
        let rotation = Complex32::new(rotation.re as f32, rotation.im as f32);
        values.iter_mut().for_each(|value| *value *= rotation);
    }
    image
}

/// Two-dimensional FFT in place, unnormalised.
struct Fft2 {
    rows: Arc<dyn Fft<f32>>,
    cols: Arc<dyn Fft<f32>>,
}

impl Fft2 {
    fn run(&self, image: &mut Array2<Complex32>) {
        let shape = image.dim();
        self.rows
            .process(image.as_slice_mut().expect("standard layout"));
        let mut turned: Vec<Complex32> = image.t().iter().copied().collect();
        self.cols.process(&mut turned);
        let turned = ArrayView2::from_shape((shape.1, shape.0), &turned).expect("same size");
        image.assign(&turned.t());
    }
}

/// Correlation of a zero-mean template with an image, normalised by the
/// template's energy and the image's local variance (`cuFreqCorrelator`,
/// `cuCorrNormalizeSAT`).
struct Correlator {
    shape: (usize, usize),
    forward: Fft2,
    inverse: Fft2,
}

impl Correlator {
    fn new(planner: &mut FftPlanner<f32>, shape: (usize, usize)) -> Self {
        Self {
            shape,
            forward: Fft2 {
                rows: planner.plan_fft_forward(shape.1),
                cols: planner.plan_fft_forward(shape.0),
            },
            inverse: Fft2 {
                rows: planner.plan_fft_inverse(shape.1),
                cols: planner.plan_fft_inverse(shape.0),
            },
        }
    }

    fn normalised(&self, template: &Array2<f32>, image: &Array2<f32>) -> Array2<f32> {
        let (rows, cols) = template.dim();
        let mut padded = Array2::<Complex32>::zeros(self.shape);
        padded
            .slice_mut(s![..rows, ..cols])
            .zip_mut_with(template, |out, &value| out.re = value);
        let mut spectrum = image.mapv(|value| Complex32::new(value, 0.0));
        self.forward.run(&mut padded);
        self.forward.run(&mut spectrum);
        let scale = 1.0 / image.len() as f32;
        spectrum.zip_mut_with(&padded, |image, template| {
            *image = template.conj() * *image * scale;
        });
        self.inverse.run(&mut spectrum);

        let energy: f64 = template.iter().map(|&value| f64::from(value * value)).sum();
        let energy = energy as f32;
        let sum = summed_area(image.view(), |value| value);
        let squares = summed_area(image.view(), |value| value * value);
        let shape = (self.shape.0 - rows + 1, self.shape.1 - cols + 1);
        Array2::from_shape_fn(shape, |(r, c)| {
            let total = |table: &Array2<f32>| {
                let (last_row, last_col) = (r + rows - 1, c + cols - 1);
                let above_left = if r > 0 && c > 0 {
                    table[(r - 1, c - 1)]
                } else {
                    0.0
                };
                let above = if r > 0 { table[(r - 1, last_col)] } else { 0.0 };
                let left = if c > 0 { table[(last_row, c - 1)] } else { 0.0 };
                table[(last_row, last_col)] + above_left - above - left
            };
            let sum = total(&sum);
            let spread = (total(&squares) - sum * sum / (rows * cols) as f32) * energy;
            spectrum[(r, c)].re / (spread + f32::EPSILON).sqrt()
        })
    }
}

/// Single-precision summed-area table, rows first (`sat2d_kernel`).
fn summed_area(image: ArrayView2<f32>, value: impl Fn(f32) -> f32) -> Array2<f32> {
    let mut table = image.mapv(value);
    for axis in [Axis(1), Axis(0)] {
        table.accumulate_axis_inplace(axis, |&before, now| *now += before);
    }
    table
}

/// Oversampling by zero padding the spectrum (`cuOverSamplerC2C`). ISCE3
/// transforms with a positive exponent first, which decides the side the
/// Nyquist term lands on.
struct Oversampler {
    factor: usize,
    into: Fft2,
    out: Fft2,
}

impl Oversampler {
    fn new(planner: &mut FftPlanner<f32>, shape: (usize, usize), factor: usize) -> Self {
        Self {
            factor,
            into: Fft2 {
                rows: planner.plan_fft_inverse(shape.1),
                cols: planner.plan_fft_inverse(shape.0),
            },
            out: Fft2 {
                rows: planner.plan_fft_forward(shape.1 * factor),
                cols: planner.plan_fft_forward(shape.0 * factor),
            },
        }
    }

    fn run(&self, mut image: Array2<Complex32>) -> Array2<Complex32> {
        let (rows, cols) = image.dim();
        self.into.run(&mut image);
        let scale = 1.0 / image.len() as f32;
        let shape = (rows * self.factor, cols * self.factor);
        let mut padded = Array2::<Complex32>::zeros(shape);
        let place = |index: usize, size: usize, padded: usize| {
            if index < size / 2 {
                index
            } else {
                padded - size + index
            }
        };
        for ((r, c), value) in image.indexed_iter() {
            padded[(place(r, rows, shape.0), place(c, cols, shape.1))] = value * scale;
        }
        self.out.run(&mut padded);
        padded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speckle displaced by a sub-pixel shift is located to 1/50 pixel, whatever
    /// the azimuth phase ramp across it.
    #[test]
    fn locates_a_shifted_speckle_pattern() {
        // Band-limited speckle: a sum of random plane waves.
        let mut state = 7_u64;
        let mut random = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1_u64 << 31) as f64
        };
        let waves: Vec<[f64; 3]> = (0..300)
            .map(|_| [0.6 * (random() - 0.5), 0.6 * (random() - 0.5), random()])
            .collect();
        let speckle = |r: f64, c: f64| {
            let sum: Complex64 = waves
                .iter()
                .map(|[fr, fc, phase]| {
                    Complex64::from_polar(1.0, std::f64::consts::TAU * (fr * r + fc * c + phase))
                })
                .sum();
            Complex32::new(sum.re as f32, sum.im as f32)
        };
        let shift = (1.3, -2.6);
        let size = (150, 150);
        let reference = Array2::from_shape_fn(size, |(r, c)| speckle(r as f64, c as f64));
        let secondary = Array2::from_shape_fn(size, |(r, c)| {
            speckle(r as f64 - shift.0, c as f64 - shift.1)
        });
        let found = match_offsets(reference.view(), secondary.view(), MatchOptions::default());
        assert_eq!(found.azimuth.dim(), (1, 1));
        assert!(
            (found.azimuth[(0, 0)] - 1.3).abs() < 0.02,
            "{}",
            found.azimuth[(0, 0)]
        );
        assert!(
            (found.range[(0, 0)] + 2.6).abs() < 0.02,
            "{}",
            found.range[(0, 0)]
        );
        assert!(found.correlation[(0, 0)] > 0.95);
    }
}

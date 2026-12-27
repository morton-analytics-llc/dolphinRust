//! A second scatterer stacked in one pixel, separated from the dominant one as
//! CAESAR does (Fornaro et al. 2015, IEEE TGRS 53(7)): the leading eigenvectors
//! of the pixel's covariance over dates are its scatterers, and each one's
//! phase is matched to what a height would give.
//!
//! The dominant scatterer's phase is taken out first. That puts it at height 0
//! and removes the motion and atmosphere the two share. What the second moves by
//! on its own is fitted with its height: a steady rate, and a yearly cycle for
//! the thermal expansion of tall structures (Reale, Fornaro & Pauciullo 2013,
//! IEEE TGRS 51(1)).

use std::f64::consts::PI;

use faer::prelude::c64;
use faer::{Mat, Side};
use ndarray::ArrayView2;
use num_complex::Complex64;

/// Heights searched on either side of the dominant scatterer (m).
const MAX_HEIGHT_M: f64 = 300.0;
/// Rates (m/yr) and yearly amplitudes (m) searched either side of none.
const MAX_RATE: f64 = 0.010;
const MAX_SEASON: f64 = 0.020;
/// Day of the year the yearly cycle peaks: the coldest or the hottest, by sign.
const SEASON_PEAK_DAY: f64 = 20.0;
const DAYS_PER_YEAR: f64 = 365.25;
/// Least share of the dates that must agree with one height: the length of the
/// mean residual phasor.
const MIN_COHERENCE: f64 = 0.6;
/// Chance that pure noise agrees with some height; short stacks need more
/// agreement than [`MIN_COHERENCE`] to stay under it.
const FALSE_ALARM: f64 = 1e-3;
/// Closest separation reported, in vertical resolutions: eigenvectors are
/// orthogonal, and nearer scatterers are not.
const MIN_SEPARATION: f64 = 0.5;

/// A second return in one pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondScatterer {
    /// Height above the dominant return (m).
    pub height: f64,
    /// Power relative to the dominant return.
    pub power_ratio: f64,
}

/// Vertical resolution (m) of images whose phase grows with height as
/// `wavenumbers` (rad/m): `2π` over their span. Infinite without a span.
#[must_use]
pub fn vertical_resolution(wavenumbers: &[f64]) -> f64 {
    2.0 * PI / span(wavenumbers)
}

fn span(values: &[f64]) -> f64 {
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    high - low
}

/// The search for one stack's second scatterers.
#[derive(Debug, Clone)]
pub struct Search {
    resolution: f64,
    axes: [Axis; 3],
    min_coherence: f64,
}

/// One unknown: the phase per unit of it at each date, and where it is searched.
#[derive(Debug, Clone)]
struct Axis {
    phase: Vec<f64>,
    step: f64,
    /// Search cells either side of 0.
    cells: i32,
}

impl Axis {
    /// Cells are half the resolution of the axis, so that the best one is within
    /// a quarter of it.
    fn new(phase: Vec<f64>, limit: f64) -> Self {
        let step = (PI / span(&phase)).min(limit);
        Self {
            phase,
            step,
            cells: (limit / step).ceil() as i32,
        }
    }

    fn values(&self) -> impl Iterator<Item = f64> + '_ {
        (-self.cells..=self.cells).map(|k| f64::from(k) * self.step)
    }
}

impl Search {
    /// For images whose phase grows with height as `wavenumbers` (rad/m), taken
    /// on `days_of_year` and `years` (since any epoch) at `wavelength` (m).
    /// `None` when the stack cannot tell a height from noise.
    #[must_use]
    pub fn new(
        wavenumbers: &[f64],
        years: &[f64],
        days_of_year: &[f64],
        wavelength: f64,
    ) -> Option<Self> {
        let resolution = vertical_resolution(wavenumbers);
        if !(resolution.is_finite() && span(years) > 0.0) {
            return None;
        }
        let per_metre = 4.0 * PI / wavelength;
        let season = days_of_year
            .iter()
            .map(|day| per_metre * (2.0 * PI * (day - SEASON_PEAK_DAY) / DAYS_PER_YEAR).cos())
            .collect();
        let axes = [
            Axis::new(wavenumbers.to_vec(), MAX_HEIGHT_M),
            Axis::new(years.iter().map(|y| per_metre * y).collect(), MAX_RATE),
            Axis::new(season, MAX_SEASON),
        ];
        // A noise phasor mean over N dates passes g with probability exp(-N g²).
        let cells: f64 = axes.iter().map(|a| f64::from(2 * a.cells + 1)).product();
        let chance = ((cells / FALSE_ALARM).ln() / wavenumbers.len() as f64).sqrt();
        let min_coherence = MIN_COHERENCE.max(chance);
        (min_coherence < 1.0).then_some(Self {
            resolution,
            axes,
            min_coherence,
        })
    }

    /// The scatterer stacked with the dominant one in a pixel of `samples`
    /// (dates × looks), or `None` when no height explains a second return.
    ///
    /// # Panics
    /// If `samples` does not have one row per image of the stack.
    #[must_use]
    pub fn second_scatterer(&self, samples: ArrayView2<'_, Complex64>) -> Option<SecondScatterer> {
        assert_eq!(samples.nrows(), self.axes[0].phase.len(), "a row per image");
        let (dominant, second, power_ratio) = leading_pair(samples)?;
        let phasors: Vec<Complex64> = dominant
            .iter()
            .zip(&second)
            .map(|(a, b)| {
                let relative = b * a.conj();
                let size = relative.norm();
                (size > 0.0).then(|| relative / size)
            })
            .collect::<Option<_>>()?;
        let (height, coherence) = self.fit(&phasors);
        (coherence >= self.min_coherence && height.abs() >= MIN_SEPARATION * self.resolution)
            .then_some(SecondScatterer {
                height,
                power_ratio,
            })
    }

    /// Height that brings `phasors` closest to one phase, and how close.
    fn fit(&self, phasors: &[Complex64]) -> (f64, f64) {
        let coherence = |at: [f64; 3]| {
            let sum: Complex64 = phasors
                .iter()
                .enumerate()
                .map(|(t, phasor)| {
                    let phase: f64 = self.axes.iter().zip(at).map(|(a, x)| a.phase[t] * x).sum();
                    phasor * Complex64::from_polar(1.0, -phase)
                })
                .sum();
            sum.norm() / phasors.len() as f64
        };
        let [heights, rates, seasons] = &self.axes;
        let (mut at, mut best) = ([0.0; 3], 0.0);
        for season in seasons.values() {
            for rate in rates.values() {
                for height in heights.values() {
                    let value = coherence([height, rate, season]);
                    if value > best {
                        (at, best) = ([height, rate, season], value);
                    }
                }
            }
        }
        let mut step = [heights.step, rates.step, seasons.step];
        for _ in 0..8 {
            step = step.map(|s| s / 2.0);
            for axis in 0..3 {
                for side in [-1.0, 1.0] {
                    let mut near = at;
                    near[axis] += side * step[axis];
                    let value = coherence(near);
                    if value > best {
                        (at, best) = (near, value);
                    }
                }
            }
        }
        (at[0], best)
    }
}

/// The two leading eigenvectors over dates of the samples' covariance and the
/// ratio of their powers, from the smaller matrix of looks.
fn leading_pair(
    samples: ArrayView2<'_, Complex64>,
) -> Option<(Vec<Complex64>, Vec<Complex64>, f64)> {
    let (dates, looks) = samples.dim();
    if looks < 2
        || samples
            .iter()
            .any(|v| !(v.re.is_finite() && v.im.is_finite()))
    {
        return None;
    }
    let gram = Mat::from_fn(looks, looks, |i, j| {
        let value: Complex64 = (0..dates)
            .map(|t| samples[(t, i)].conj() * samples[(t, j)])
            .sum();
        c64::new(value.re, value.im)
    });
    let eigen = gram.selfadjoint_eigendecomposition(Side::Lower);
    let power = |k: usize| eigen.s().column_vector().read(k).re;
    let mut order: Vec<usize> = (0..looks).collect();
    order.sort_by(|&a, &b| power(b).total_cmp(&power(a)));
    let over_dates = |k: usize| -> Vec<Complex64> {
        (0..dates)
            .map(|t| {
                (0..looks)
                    .map(|i| {
                        let v = eigen.u().read(i, k);
                        samples[(t, i)] * Complex64::new(v.re, v.im)
                    })
                    .sum()
            })
            .collect()
    };
    let (first, second) = (order[0], order[1]);
    (power(second) > 0.0).then(|| {
        (
            over_dates(first),
            over_dates(second),
            power(second) / power(first),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    const WAVELENGTH: f64 = 0.055;
    const LOOKS: usize = 18;

    /// 60 dates, 12 days apart, spread over a 50 m vertical resolution.
    fn stack() -> ([Vec<f64>; 3], Search) {
        let days = (0..60).map(|t| f64::from(t) * 12.0);
        let wavenumbers: Vec<f64> = (0..60)
            .map(|t| (f64::from(t * t) * 0.618_034).fract() * 2.0 * PI / 50.0)
            .collect();
        let years: Vec<f64> = days.clone().map(|d| d / DAYS_PER_YEAR).collect();
        let of_year: Vec<f64> = days.map(|d| d % DAYS_PER_YEAR).collect();
        let search = Search::new(&wavenumbers, &years, &of_year, WAVELENGTH).unwrap();
        ([wavenumbers, years, of_year], search)
    }

    /// Speckled samples of layers `(height, power, yearly amplitude)` that share a
    /// phase history no model knows, over noise.
    fn pixel(
        axes: &[Vec<f64>; 3],
        layers: &[(f64, f64, f64)],
        noise: f64,
        seed: u64,
    ) -> Array2<Complex64> {
        let mut state = seed;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f64 + 0.5) / f64::from(1u32 << 31)
        };
        let mut gaussian = move || {
            let (u, v) = (uniform(), uniform());
            Complex64::from_polar((-u.ln()).sqrt(), 2.0 * PI * v)
        };
        let speckle: Vec<Vec<Complex64>> = layers
            .iter()
            .map(|l| (0..LOOKS).map(|_| gaussian() * l.1.sqrt()).collect())
            .collect();
        Array2::from_shape_fn((axes[0].len(), LOOKS), |(t, look)| {
            let shared = (t * t) as f64;
            let signal: Complex64 = layers
                .iter()
                .zip(&speckle)
                .map(|((height, _, season), s)| {
                    let year = (2.0 * PI * (axes[2][t] - SEASON_PEAK_DAY) / DAYS_PER_YEAR).cos();
                    let phase = axes[0][t] * height + 4.0 * PI / WAVELENGTH * season * year;
                    s[look] * Complex64::from_polar(1.0, phase + shared)
                })
                .sum();
            signal + gaussian() * noise.sqrt()
        })
    }

    #[test]
    fn a_second_scatterer_is_found_at_its_height_while_it_expands() {
        let (axes, search) = stack();
        let mut errors: Vec<f64> = (0..50)
            .filter_map(|seed| {
                let samples = pixel(
                    &axes,
                    &[(5.0, 1.0, 0.0), (125.0, 0.5, 0.008)],
                    0.2,
                    seed + 1,
                );
                search.second_scatterer(samples.view())
            })
            .map(|s| (s.height.abs() - 120.0).abs())
            .collect();
        errors.sort_by(f64::total_cmp);
        assert!(errors.len() >= 45, "{} of 50", errors.len());
        assert!(errors[errors.len() * 9 / 10] < 10.0, "{errors:?}");
    }

    #[test]
    fn one_scatterer_is_not_split() {
        let (axes, search) = stack();
        for noise in [0.2, 1.0, 3.0] {
            let split = (0..100)
                .filter(|&seed| {
                    let samples = pixel(&axes, &[(12.0, 1.0, 0.004)], noise, seed + 1);
                    search.second_scatterer(samples.view()).is_some()
                })
                .count();
            assert!(split <= 1, "{split} of 100 at noise {noise}");
        }
    }

    #[test]
    fn a_stack_too_short_to_tell_height_from_noise_has_no_search() {
        let ([wavenumbers, years, of_year], _) = stack();
        assert!(Search::new(&wavenumbers[..9], &years[..9], &of_year[..9], WAVELENGTH).is_none());
    }
}

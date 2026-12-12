//! Split-spectrum ionosphere estimation from two NISAR range bands.
//!
//! Main/side-band method (Gomba et al. 2016; Fattahi et al. 2017; Liang et al.
//! 2019): NISAR acquires a wide main band (`frequencyA`, e.g. 40 MHz) and a
//! narrow side band (`frequencyB`, 5 MHz) at a different carrier. Each band's
//! unwrapped interferometric phase is modelled as a non-dispersive term
//! (troposphere + deformation + geometry, `∝ f`) plus a dispersive ionospheric
//! term (`∝ 1/f`):
//!
//! ```text
//! φ(f) = a·f + b/f
//! ```
//!
//! Solving the two-band system for the dispersive term at the reference
//! frequency `f₀` gives
//!
//! ```text
//! φ_iono(f₀) = b/f₀ = f_A·f_B / (f₀·(f_A² − f_B²)) · (φ_B·f_A − φ_A·f_B)
//! ```
//!
//! **Reference frequency.** Here `f₀ = f_A`, the main-band carrier: the
//! estimate is the ionospheric phase *in the frequencyA interferogram*, so
//! `φ_A − φ_iono` is the non-dispersive frequencyA phase. With `r = f_B/f_A`
//! the formula reduces to `φ_iono = r·(φ_B − r·φ_A)/(1 − r²)`, which is what is
//! evaluated (it avoids forming `f²` products of ~1e18).
//!
//! **Sign convention.** Linear in the inputs, so `φ_iono` carries the sign of
//! the input phases. Both bands must be formed `ref · conj(sec)` — the pipeline
//! convention pinned by `dolphin-workflows/tests/sign_convention.rs` — and the
//! result is in that same convention, in radians.
//!
//! **Unwrapping errors.** A `k·2π` slip in `φ_B` adds the constant
//! `k · 2π·r/(1 − r²)` ([`side_band_cycle_offset`]) to `φ_iono` over the
//! affected connected component. For NISAR-like carriers (`r ≈ 1.03`) that is
//! ≈ −111 rad per cycle, so the two bands must be unwrapped consistently and the
//! estimate low-pass filtered within each connected component
//! ([`lowpass_ionosphere`]) before use.
//!
//! **Inter-band cycle alignment.** Unwrapping the two bands independently leaves
//! each connected component with its own integer offset between them.
//! [`align_side_band_cycles`] removes it before estimation: per component `c`,
//! `k_c = round(median((φ_B − r·φ_A) / 2π))` over pixels where both bands are
//! finite, and `φ_B ← φ_B − 2π·k_c`. This fixes the side band to the main
//! band's cycles only; the main band's own per-component offset against ground
//! truth remains and must be anchored downstream.
//!
//! **Side-band slips inside a component.** The side band is narrow (5 MHz) and its
//! unwrapping can slip by whole cycles inside one main-band component, which one
//! `k_c` per component cannot remove. [`correct_side_band_cycle_slips`] then works per
//! pixel on `d = (φ_B − r·φ_A) / 2π`: each pixel takes the integer that brings the
//! median of `d` over its window to the component's circular-mean cycle fraction
//! `d₀`, and is then re-wrapped against the window median of the corrected field.
//! It assumes the true dispersive term stays within ±½ cycle of `d₀` across a
//! component (`±π·r/(1 − r²)` rad of ionosphere, ≈ ±36 rad at NISAR carriers).

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use dolphin_filtering::{masked_gaussian_lowpass, weighted_gaussian_lowpass};
use ndarray::{s, Array2, ArrayView2, Zip};
use rayon::prelude::*;
use thiserror::Error;

/// Split-spectrum failures.
#[derive(Debug, Error)]
pub enum SplitSpectrumError {
    /// The side-band (`frequencyB`) phase was not supplied. A main-band-only
    /// estimate is not possible, so the output is refused rather than faked.
    #[error(
        "split-spectrum ionosphere needs the frequencyB (side-band) unwrapped phase; \
         the product has no side band, so the estimate is refused"
    )]
    MissingSideBand,
    /// The two bands are on different grids.
    #[error(
        "main-band phase shape {main:?} != side-band shape {side:?}; resample \
         frequencyA onto the frequencyB grid first"
    )]
    ShapeMismatch {
        /// Main-band `(rows, cols)`.
        main: (usize, usize),
        /// Side-band `(rows, cols)`.
        side: (usize, usize),
    },
    /// The connected-component labels are on a different grid from the phase.
    #[error("component label shape {labels:?} != phase shape {phase:?}")]
    LabelShapeMismatch {
        /// Label `(rows, cols)`.
        labels: (usize, usize),
        /// Phase `(rows, cols)`.
        phase: (usize, usize),
    },
    /// A center frequency is non-finite, non-positive, or the two are equal
    /// (the two-band system is singular).
    #[error(
        "center frequencies must be finite, positive and distinct: \
         main {main_hz} Hz, side {side_hz} Hz"
    )]
    InvalidFrequencies {
        /// Main-band center frequency (Hz).
        main_hz: f64,
        /// Side-band center frequency (Hz).
        side_hz: f64,
    },
    /// The `dolphin-filtering` low-pass rejected its parameters.
    #[error("low-pass filter: {0}")]
    Filter(&'static str),
}

/// One band's unwrapped interferometric phase (radians, `ref · conj(sec)`) and
/// its center frequency.
#[derive(Debug, Clone, Copy)]
pub struct BandPhase<'a> {
    /// Unwrapped phase in radians. NaN marks nodata and propagates.
    pub unwrapped_phase: ArrayView2<'a, f64>,
    /// Band center frequency in Hz (NISAR `centerFrequency`).
    pub center_frequency_hz: f64,
}

/// Ionospheric phase in the main-band interferogram (`f₀ = f_A`), radians,
/// from main (`frequencyA`) and side (`frequencyB`) unwrapped phase.
///
/// # Errors
/// [`SplitSpectrumError::MissingSideBand`] when `side` is `None`;
/// [`SplitSpectrumError::ShapeMismatch`] when the grids differ;
/// [`SplitSpectrumError::InvalidFrequencies`] for unusable center frequencies.
pub fn estimate_ionosphere(
    main: &BandPhase,
    side: Option<&BandPhase>,
) -> Result<Array2<f64>, SplitSpectrumError> {
    let side = side.ok_or(SplitSpectrumError::MissingSideBand)?;
    let (main_dim, side_dim) = (main.unwrapped_phase.dim(), side.unwrapped_phase.dim());
    if main_dim != side_dim {
        return Err(SplitSpectrumError::ShapeMismatch {
            main: main_dim,
            side: side_dim,
        });
    }
    let r = frequency_ratio(main.center_frequency_hz, side.center_frequency_hz)?;
    let scale = r / (1.0 - r * r);
    Ok(Zip::from(&main.unwrapped_phase)
        .and(&side.unwrapped_phase)
        .map_collect(|&phi_a, &phi_b| scale * (phi_b - r * phi_a)))
}

/// Constant added to [`estimate_ionosphere`] by one `+2π` unwrapping slip in
/// the side-band phase: `2π·r/(1 − r²)`, `r = f_B/f_A` (radians per cycle).
///
/// # Errors
/// [`SplitSpectrumError::InvalidFrequencies`] for unusable center frequencies.
pub fn side_band_cycle_offset(main_hz: f64, side_hz: f64) -> Result<f64, SplitSpectrumError> {
    let r = frequency_ratio(main_hz, side_hz)?;
    Ok(TAU * r / (1.0 - r * r))
}

/// Integer side-band cycles removed from one connected component by
/// [`align_side_band_cycles`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentCycles {
    /// Connected-component label.
    pub component: u32,
    /// Cycles removed from the side band in this component: `φ_B ← φ_B − 2π·k`.
    pub k: i64,
    /// Pixels with both bands finite, over which `k` was estimated.
    pub pixel_count: usize,
}

/// Side-band phase on the main band's integer cycles, and the per-component shifts.
#[derive(Debug, Clone)]
pub struct AlignedSideBand {
    /// `φ_B − 2π·k_c` (radians); pixels of a component without any finite
    /// pixel pair are returned unchanged.
    pub unwrapped_phase: Array2<f64>,
    /// One entry per label with at least one finite pixel pair, ascending by label.
    pub components: Vec<ComponentCycles>,
}

/// Align the side-band unwrapped phase to the main band's integer cycles within
/// each connected component: `k_c = round(median((φ_B − r·φ_A) / 2π))`,
/// `r = f_B/f_A`, over the component's pixels where both bands are finite.
///
/// # Errors
/// [`SplitSpectrumError::ShapeMismatch`] / [`SplitSpectrumError::LabelShapeMismatch`]
/// when the grids differ; [`SplitSpectrumError::InvalidFrequencies`] for unusable
/// center frequencies.
pub fn align_side_band_cycles(
    main: &BandPhase,
    side: &BandPhase,
    labels: ArrayView2<u32>,
) -> Result<AlignedSideBand, SplitSpectrumError> {
    let (main_dim, side_dim) = (main.unwrapped_phase.dim(), side.unwrapped_phase.dim());
    if main_dim != side_dim {
        return Err(SplitSpectrumError::ShapeMismatch {
            main: main_dim,
            side: side_dim,
        });
    }
    let r = frequency_ratio(main.center_frequency_hz, side.center_frequency_hz)?;
    if labels.dim() != side_dim {
        return Err(SplitSpectrumError::LabelShapeMismatch {
            labels: labels.dim(),
            phase: side_dim,
        });
    }
    let components: Vec<ComponentCycles> = cycle_residuals_by_component(main, side, labels, r)
        .into_iter()
        .map(|(component, mut cycles)| ComponentCycles {
            component,
            k: median(&mut cycles).round() as i64,
            pixel_count: cycles.len(),
        })
        .collect();
    let shift: BTreeMap<u32, f64> = components
        .iter()
        .map(|entry| (entry.component, TAU * entry.k as f64))
        .collect();
    let unwrapped_phase = Zip::from(&side.unwrapped_phase)
        .and(&labels)
        .map_collect(|&phase, label| phase - shift.get(label).copied().unwrap_or(0.0));
    Ok(AlignedSideBand {
        unwrapped_phase,
        components,
    })
}

/// Side-band phase with in-component cycle slips removed, and the per-label count of
/// pixels that were shifted.
#[derive(Debug, Clone)]
pub struct SlipCorrectedSideBand {
    /// `φ_B − 2π·k(p)` (radians); NaN where either band is NaN.
    pub unwrapped_phase: Array2<f64>,
    /// Label → pixels with `k(p) ≠ 0`, for labels with at least one finite pixel pair.
    pub corrected_pixels: BTreeMap<u32, usize>,
}

/// Remove whole-cycle side-band slips per pixel within each connected component.
///
/// With `d = (φ_B − r·φ_A) / 2π` and `d₀` the circular mean of `d` over the pixel's
/// component (the cycle fraction every slip-free pixel shares, whatever the slipped
/// share), `k₁ = round(median_w(d) − d₀)` and then `k₂ = round(d − k₁ − median_w(d − k₁))`,
/// `φ_B ← φ_B − 2π·(k₁ + k₂)`. `median_w` is the median over the
/// `(2·half_window[0] + 1) × (2·half_window[1] + 1)` window `[rows, cols]`, using finite
/// pixels of the same label only. The first pass assigns regions; the second fixes their
/// corners, where a region fills less than half the window, and leaves noise under ½ cycle
/// unchanged.
///
/// # Errors
/// [`SplitSpectrumError::ShapeMismatch`] / [`SplitSpectrumError::LabelShapeMismatch`]
/// when the grids differ; [`SplitSpectrumError::InvalidFrequencies`] for unusable
/// center frequencies.
pub fn correct_side_band_cycle_slips(
    main: &BandPhase,
    side: &BandPhase,
    labels: ArrayView2<u32>,
    half_window: [usize; 2],
) -> Result<SlipCorrectedSideBand, SplitSpectrumError> {
    let (main_dim, side_dim) = (main.unwrapped_phase.dim(), side.unwrapped_phase.dim());
    if main_dim != side_dim {
        return Err(SplitSpectrumError::ShapeMismatch {
            main: main_dim,
            side: side_dim,
        });
    }
    if labels.dim() != side_dim {
        return Err(SplitSpectrumError::LabelShapeMismatch {
            labels: labels.dim(),
            phase: side_dim,
        });
    }
    let r = frequency_ratio(main.center_frequency_hz, side.center_frequency_hz)?;
    let cycles = Zip::from(&main.unwrapped_phase)
        .and(&side.unwrapped_phase)
        .map_collect(|&phi_a, &phi_b| (phi_b - r * phi_a) / TAU);
    let fraction = circular_mean_fraction(&cycles, labels);
    let first = Zip::from(&local_median(&cycles, labels, half_window))
        .and(&labels)
        .map_collect(|&median, label| match fraction.get(label) {
            Some(&d0) if median.is_finite() => (median - d0).round(),
            _ => 0.0,
        });
    let shifted = &cycles - &first;
    let second = Zip::from(&shifted)
        .and(&local_median(&shifted, labels, half_window))
        .map_collect(|&value, &median| match (value - median).round() {
            k if k.is_finite() => k,
            _ => 0.0,
        });
    let total = first + second;
    let mut corrected_pixels: BTreeMap<u32, usize> =
        fraction.keys().map(|&label| (label, 0)).collect();
    Zip::from(&total)
        .and(&labels)
        .and(&cycles)
        .for_each(|&k, label, value| {
            if k != 0.0 && value.is_finite() {
                *corrected_pixels.entry(*label).or_default() += 1;
            }
        });
    let unwrapped_phase = Zip::from(&side.unwrapped_phase)
        .and(&total)
        .map_collect(|&phase, &k| phase - TAU * k);
    Ok(SlipCorrectedSideBand {
        unwrapped_phase,
        corrected_pixels,
    })
}

/// Per label, the circular mean of `values` (cycles) as a fraction in (−½, ½].
fn circular_mean_fraction(values: &Array2<f64>, labels: ArrayView2<u32>) -> BTreeMap<u32, f64> {
    let mut sums: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    Zip::from(values).and(&labels).for_each(|&value, &label| {
        if value.is_finite() {
            let entry = sums.entry(label).or_default();
            entry.0 += (TAU * value).sin();
            entry.1 += (TAU * value).cos();
        }
    });
    sums.into_iter()
        .map(|(label, (sin, cos))| (label, sin.atan2(cos) / TAU))
        .collect()
}

/// Median of the finite same-label pixels in each `half_window = [rows, cols]` window;
/// NaN where the centre pixel is not finite.
fn local_median(
    values: &Array2<f64>,
    labels: ArrayView2<u32>,
    half_window: [usize; 2],
) -> Array2<f64> {
    let (rows, cols) = values.dim();
    let median_at = |row: usize, col: usize| -> f64 {
        let label = labels[(row, col)];
        let (r0, r1) = (
            row.saturating_sub(half_window[0]),
            (row + half_window[0] + 1).min(rows),
        );
        let (c0, c1) = (
            col.saturating_sub(half_window[1]),
            (col + half_window[1] + 1).min(cols),
        );
        let mut window: Vec<f64> = Zip::from(values.slice(s![r0..r1, c0..c1]))
            .and(labels.slice(s![r0..r1, c0..c1]))
            .fold(Vec::new(), |mut acc, &value, &other| {
                if value.is_finite() && other == label {
                    acc.push(value);
                }
                acc
            });
        median(&mut window)
    };
    let flat: Vec<f64> = (0..rows)
        .into_par_iter()
        .flat_map_iter(|row| {
            (0..cols).map(move |col| match values[(row, col)].is_finite() {
                true => median_at(row, col),
                false => f64::NAN,
            })
        })
        .collect();
    Array2::from_shape_vec((rows, cols), flat)
        .unwrap_or_else(|_| Array2::from_elem((rows, cols), f64::NAN))
}

/// `(φ_B − r·φ_A) / 2π` at every pixel with both bands finite, grouped by label.
fn cycle_residuals_by_component(
    main: &BandPhase,
    side: &BandPhase,
    labels: ArrayView2<u32>,
    r: f64,
) -> BTreeMap<u32, Vec<f64>> {
    let mut residuals: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    Zip::from(&main.unwrapped_phase)
        .and(&side.unwrapped_phase)
        .and(&labels)
        .for_each(|&phi_a, &phi_b, &label| {
            let cycles = (phi_b - r * phi_a) / TAU;
            if cycles.is_finite() {
                residuals.entry(label).or_default().push(cycles);
            }
        });
    residuals
}

/// Median of a non-empty slice (mean of the two middle values for even length).
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    match values.len() % 2 {
        1 => values[half],
        _ => (values[half - 1] + values[half]) / 2.0,
    }
}

/// Minimum normalized weight of [`lowpass_ionosphere`]: a pixel whose Gaussian
/// neighbourhood holds less than a quarter of the kernel mass on finite pixels of its
/// own component is NaN. A straight component edge sits at ½ and a convex corner at ¼,
/// so both are kept; slivers narrower than about `0.6σ` and islands much smaller than
/// the filter scale are dropped, since their estimate rests on a handful of pixels.
pub const LOWPASS_MIN_WEIGHT: f64 = 0.25;

/// Gaussian low-pass of an ionosphere estimate within each connected component, by
/// normalized convolution ([`dolphin_filtering::masked_gaussian_lowpass`], the
/// `wavelength_cutoff_m` half-power point of `filter_long_wavelength`), with
/// `pixel_spacing_m = [y, x]` so `σ_y` and `σ_x` follow the grid's own spacings.
///
/// Each label is filtered over its own finite pixels only, so per-component offsets
/// never bleed across component edges, and non-finite pixels carry no weight (a valid
/// `0.0` is data, not nodata). Pixels below [`LOWPASS_MIN_WEIGHT`], and non-finite
/// pixels, are NaN.
///
/// # Errors
/// [`SplitSpectrumError::LabelShapeMismatch`] when `components` differs in shape;
/// [`SplitSpectrumError::Filter`] for an unusable cutoff or spacing.
pub fn lowpass_ionosphere(
    ionosphere: ArrayView2<f64>,
    components: ArrayView2<u32>,
    wavelength_cutoff_m: f64,
    pixel_spacing_m: [f64; 2],
) -> Result<Array2<f64>, SplitSpectrumError> {
    if components.dim() != ionosphere.dim() {
        return Err(SplitSpectrumError::LabelShapeMismatch {
            labels: components.dim(),
            phase: ionosphere.dim(),
        });
    }
    let mut lowpassed = Array2::from_elem(ionosphere.dim(), f64::NAN);
    for (label, bounds) in component_bounds(ionosphere, components) {
        let window = s![bounds[0]..bounds[1], bounds[2]..bounds[3]];
        let values = ionosphere.slice(window);
        let labels = components.slice(window);
        let valid = Zip::from(&values)
            .and(&labels)
            .map_collect(|value, &other| value.is_finite() && other == label);
        let filtered = masked_gaussian_lowpass(
            values,
            valid.view(),
            wavelength_cutoff_m,
            pixel_spacing_m,
            LOWPASS_MIN_WEIGHT,
        )
        .map_err(SplitSpectrumError::Filter)?;
        Zip::from(lowpassed.slice_mut(window))
            .and(&filtered)
            .and(&valid)
            .for_each(|out, &value, &ok| {
                if ok {
                    *out = value;
                }
            });
    }
    Ok(lowpassed)
}

/// Standard deviation (Gaussian σ, metres) of the ionosphere filter: ISCE3's NISAR
/// default (`share/nisar/defaults/insar.yaml`, `ionosphere_phase_correction`
/// `filter_kernel_sigma` 33 px on the 80 m ionosphere grid), consistent with the
/// 100 px at 30 m of Fattahi and Liang's ISCE2 implementation (σ ≈ 3 km).
pub const IONOSPHERE_FILTER_SIGMA_M: f64 = 2_640.0;
/// Posting (m) the two bands are multilooked to before unwrapping and estimation
/// (ISCE3 computes the ionosphere at the 80 m unwrap posting).
pub const IONOSPHERE_POSTING_M: f64 = 80.0;
/// Coherence each band must exceed for a pixel to enter the estimate (ISCE3
/// `mask_type: coherence`, `coherence_threshold` 0.5 on both bands).
pub const IONOSPHERE_COHERENCE_THRESHOLD: f32 = 0.5;
/// Coherence cap in [`split_spectrum_sigma`].
pub const MAX_SIGMA_COHERENCE: f64 = 0.999;

/// σ (rad) of [`estimate_ionosphere`] at a pixel with band coherences `gamma_a`,
/// `gamma_b` over `looks_a`, `looks_b` looks (NISAR ATBD §5.11.1; Gomba et al. 2016
/// eq. 36): per band `σ_k² = (1 − γ_k²)/(2·N_k·γ_k²)`, and with `r = f_B/f_A`,
/// `σ² = (r²/(1 − r²))²·σ_A² + (r/(1 − r²))²·σ_B²`. NaN for a coherence outside (0, 1].
/// Coherence is capped at [`MAX_SIGMA_COHERENCE`] so a noiseless pixel keeps a finite
/// weight (a numerical floor, not a published value).
#[must_use]
pub fn split_spectrum_sigma(
    gamma_a: f64,
    gamma_b: f64,
    looks_a: f64,
    looks_b: f64,
    main_hz: f64,
    side_hz: f64,
) -> f64 {
    let band = |gamma: f64, looks: f64| match gamma > 0.0 && gamma <= 1.0 {
        true => {
            let gamma = gamma.min(MAX_SIGMA_COHERENCE);
            (1.0 - gamma * gamma) / (2.0 * looks * gamma * gamma)
        }
        false => f64::NAN,
    };
    let r = side_hz / main_hz;
    let d = 1.0 - r * r;
    ((r * r / d).powi(2) * band(gamma_a, looks_a) + (r / d).powi(2) * band(gamma_b, looks_b))
        .sqrt()
}

/// Correct the integer unwrapping errors of both bands in place against filtered
/// dispersive (`dispersive`, the ionospheric phase at `f_A`) and non-dispersive
/// phase (ISCE3 `main_side_band`; Gomba et al. 2016 eqs. 28–29), with `r = f_B/f_A`:
///
/// ```text
/// d = round([(1 − r)·φ̂_nd + (1 − 1/r)·φ̂_i + φ_B − φ_A] / 2π)
/// k = round([φ_A + φ_B − (1 + r)·φ̂_nd − (1 + 1/r)·φ̂_i − 2π·d] / 4π)
/// φ_A ← φ_A − 2π·k,   φ_B ← φ_B − 2π·(k + d)
/// ```
///
/// Pixels where any input is non-finite are left unchanged. Returns the number of
/// pixels changed.
///
/// # Errors
/// Shape mismatch or unusable frequencies.
pub fn correct_band_cycles(
    main: &mut Array2<f64>,
    side: &mut Array2<f64>,
    nondispersive: ArrayView2<f64>,
    dispersive: ArrayView2<f64>,
    main_hz: f64,
    side_hz: f64,
) -> Result<usize, SplitSpectrumError> {
    for other in [side.dim(), nondispersive.dim(), dispersive.dim()] {
        if other != main.dim() {
            return Err(SplitSpectrumError::ShapeMismatch {
                main: main.dim(),
                side: other,
            });
        }
    }
    let r = frequency_ratio(main_hz, side_hz)?;
    let mut changed = 0;
    Zip::from(main)
        .and(side)
        .and(nondispersive)
        .and(dispersive)
        .for_each(|phi_a, phi_b, &nd, &iono| {
            if !(phi_a.is_finite() && phi_b.is_finite() && nd.is_finite() && iono.is_finite()) {
                return;
            }
            let d = (((1.0 - r) * nd + (1.0 - 1.0 / r) * iono + *phi_b - *phi_a) / TAU).round();
            let k = ((*phi_a + *phi_b - (1.0 + r) * nd - (1.0 + 1.0 / r) * iono - TAU * d)
                / (2.0 * TAU))
                .round();
            if k != 0.0 || d != 0.0 {
                *phi_a -= TAU * k;
                *phi_b -= TAU * (k + d);
                changed += 1;
            }
        });
    Ok(changed)
}

/// [`weighted_gaussian_lowpass`] at [`IONOSPHERE_FILTER_SIGMA_M`] within each connected
/// component (offsets between components never bleed across their edges). Returns the
/// filtered field and its σ, NaN outside every component and where the weighted mass
/// is below [`LOWPASS_MIN_WEIGHT`].
///
/// # Errors
/// [`SplitSpectrumError::LabelShapeMismatch`] or [`SplitSpectrumError::Filter`].
pub fn weighted_lowpass_ionosphere(
    values: ArrayView2<f64>,
    sigma: ArrayView2<f64>,
    components: ArrayView2<u32>,
    pixel_spacing_m: [f64; 2],
) -> Result<(Array2<f64>, Array2<f64>), SplitSpectrumError> {
    if components.dim() != values.dim() || sigma.dim() != values.dim() {
        return Err(SplitSpectrumError::LabelShapeMismatch {
            labels: components.dim(),
            phase: values.dim(),
        });
    }
    let mut filtered = Array2::from_elem(values.dim(), f64::NAN);
    let mut spread = Array2::from_elem(values.dim(), f64::NAN);
    for (label, bounds) in component_bounds(values, components) {
        if label == 0 {
            continue;
        }
        let window = s![bounds[0]..bounds[1], bounds[2]..bounds[3]];
        let labels = components.slice(window);
        let own = Zip::from(&labels).map_collect(|&other| other == label);
        let weights = Zip::from(sigma.slice(window))
            .and(&own)
            .map_collect(|&s, &ok| if ok { s } else { f64::NAN });
        let (value, sd) = weighted_gaussian_lowpass(
            values.slice(window),
            weights.view(),
            IONOSPHERE_FILTER_SIGMA_M,
            pixel_spacing_m,
            LOWPASS_MIN_WEIGHT,
        )
        .map_err(SplitSpectrumError::Filter)?;
        Zip::from(filtered.slice_mut(window))
            .and(spread.slice_mut(window))
            .and(&value)
            .and(&sd)
            .and(&own)
            .for_each(|out, out_sd, &v, &e, &ok| {
                if ok {
                    *out = v;
                    *out_sd = e;
                }
            });
    }
    Ok((filtered, spread))
}

/// `[row_start, row_stop, col_start, col_stop]` of each label's finite pixels.
fn component_bounds(
    values: ArrayView2<f64>,
    components: ArrayView2<u32>,
) -> BTreeMap<u32, [usize; 4]> {
    let mut bounds: BTreeMap<u32, [usize; 4]> = BTreeMap::new();
    Zip::indexed(&values)
        .and(&components)
        .for_each(|(row, col), value, &label| {
            if !value.is_finite() {
                return;
            }
            let entry = bounds.entry(label).or_insert([row, row + 1, col, col + 1]);
            *entry = [
                entry[0].min(row),
                entry[1].max(row + 1),
                entry[2].min(col),
                entry[3].max(col + 1),
            ];
        });
    bounds
}

/// `f_B/f_A`, rejecting non-finite, non-positive or equal frequencies.
fn frequency_ratio(main_hz: f64, side_hz: f64) -> Result<f64, SplitSpectrumError> {
    let usable = |f: f64| f.is_finite() && f > 0.0;
    if !usable(main_hz) || !usable(side_hz) || main_hz == side_hz {
        return Err(SplitSpectrumError::InvalidFrequencies { main_hz, side_hz });
    }
    Ok(side_hz / main_hz)
}

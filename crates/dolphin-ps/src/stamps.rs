//! StaMPS-style PS selection (Hooper et al. 2004, 2007; not in dolphin): a
//! relaxed amplitude-dispersion candidate set refined by phase stability
//! against a spatially filtered phase model, then thinned by proximity weeding.
//!
//! Each candidate's single-reference interferometric phase is compared with the
//! `γ`-weighted phasor sum of the other candidates in its window. That sum
//! carries what is spatially correlated (deformation, atmosphere, orbit); the
//! residual of a stable scatterer is then near constant, and
//! `γ = |Σ_t exp(jψ_t)| / (N − 1)` over the `N − 1` interferograms. Weights and
//! `γ` are iterated until their RMS change falls below the tolerance.

use dolphin_core::Cf64;
use ndarray::{s, Array2, ArrayView2, ArrayView3, Axis, Zip};
use rayon::prelude::*;

use crate::{AmplitudeStats, PsError};

/// Below this magnitude the filtered phasor carries no phase.
const MIN_FILTER_MAGNITUDE: f64 = 1e-12;

/// Options for [`select_ps_stamps`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StampsOptions {
    /// Relaxed `D_A` threshold for the candidate set (StaMPS `mt_prep` 0.4).
    pub candidate_dispersion_threshold: f64,
    /// Half-width in pixels of the square window of the spatial phase filter.
    pub filter_half_window: usize,
    /// Minimum temporal coherence `γ` for a candidate to be PS.
    pub coherence_threshold: f64,
    /// Maximum number of `γ` re-estimations.
    pub max_iterations: usize,
    /// RMS change in `γ` below which the iteration has converged
    /// (StaMPS `gamma_change_convergence` 0.005).
    pub convergence_tolerance: f64,
    /// Chebyshev radius in pixels for proximity weeding; 0 disables it.
    pub weed_radius: usize,
    /// Date the interferograms are formed against.
    pub reference_idx: usize,
}

impl StampsOptions {
    /// StaMPS defaults with the caller's `γ` threshold. StaMPS picks it from a
    /// false-alarm rate; for pure noise `E[γ²] = 1/(N − 1)`.
    #[must_use]
    pub fn with_coherence_threshold(coherence_threshold: f64) -> Self {
        Self {
            candidate_dispersion_threshold: 0.4,
            filter_half_window: 16,
            coherence_threshold,
            max_iterations: 10,
            convergence_tolerance: 0.005,
            weed_radius: 1,
            reference_idx: 0,
        }
    }

    fn validate(&self, nslc: usize) -> Result<(), PsError> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let violations = [
            (
                !positive(self.candidate_dispersion_threshold),
                "candidate_dispersion_threshold must be finite and positive",
            ),
            (
                !(0.0..=1.0).contains(&self.coherence_threshold),
                "coherence_threshold must lie in [0, 1]",
            ),
            (
                !positive(self.convergence_tolerance),
                "convergence_tolerance must be finite and positive",
            ),
            (
                self.filter_half_window == 0,
                "filter_half_window must be at least 1",
            ),
            (
                self.max_iterations == 0,
                "max_iterations must be at least 1",
            ),
            (
                self.reference_idx >= nslc || nslc < 2,
                "reference_idx must index a stack of at least two dates",
            ),
        ];
        violations
            .into_iter()
            .find(|(violated, _)| *violated)
            .map_or(Ok(()), |(_, message)| Err(PsError::InvalidOption(message)))
    }
}

/// Output of [`select_ps_stamps`].
#[derive(Debug, Clone, PartialEq)]
pub struct StampsPsResult {
    /// Amplitude dispersion as [`crate::calc_ps`] reports it (nodata = 0).
    pub amp_dispersion: Array2<f32>,
    /// Pixels passing the relaxed `D_A` threshold.
    pub candidates: Array2<bool>,
    /// Converged `γ` per candidate; NaN off the candidate set.
    pub temporal_coherence: Array2<f64>,
    /// PS mask after `γ` selection and weeding: 1 = PS, 0 = non-PS, 255 = nodata.
    pub ps: Array2<u8>,
    /// `γ` estimations run.
    pub iterations: usize,
    /// Whether the RMS change in `γ` fell below the tolerance.
    pub converged: bool,
}

/// StaMPS-style PS selection on `slc_stack` `(nslc, rows, cols)`.
///
/// # Errors
/// [`PsError::InvalidOption`] for out-of-range options;
/// [`PsError::CountOverflow`] when `nslc` exceeds `u32`.
pub fn select_ps_stamps(
    slc_stack: ArrayView3<Cf64>,
    options: &StampsOptions,
) -> Result<StampsPsResult, PsError> {
    options.validate(slc_stack.dim().0)?;
    let amplitude =
        AmplitudeStats::from_stack(slc_stack)?.to_ps(options.candidate_dispersion_threshold);
    let candidates = amplitude.ps.mapv(|flag| flag == 1);
    let (temporal_coherence, iterations, converged) =
        iterate_coherence(slc_stack, candidates.view(), options);
    let passing = Zip::from(&candidates)
        .and(&temporal_coherence)
        .map_collect(|&is_candidate, &gamma| is_candidate && gamma >= options.coherence_threshold);
    let kept = weed_by_proximity(
        passing.view(),
        temporal_coherence.view(),
        options.weed_radius,
    );
    let ps = Zip::from(&amplitude.ps)
        .and(&kept)
        .map_collect(|&flag, &kept| match (flag, kept) {
            (255, _) => 255,
            (_, true) => 1,
            _ => 0,
        });
    Ok(StampsPsResult {
        amp_dispersion: amplitude.amp_dispersion,
        candidates,
        temporal_coherence,
        ps,
        iterations,
        converged,
    })
}

/// Iterate `γ` from unit weights; returns `(γ, iterations, converged)`.
fn iterate_coherence(
    slc_stack: ArrayView3<Cf64>,
    candidates: ArrayView2<bool>,
    options: &StampsOptions,
) -> (Array2<f64>, usize, bool) {
    let mut gamma = candidates.mapv(|is_candidate| match is_candidate {
        true => 1.0,
        false => f64::NAN,
    });
    for iteration in 1..=options.max_iterations {
        let next = estimate_coherence(slc_stack, candidates, gamma.view(), options);
        let change = rms_change(gamma.view(), next.view(), candidates);
        gamma = next;
        if change < options.convergence_tolerance {
            return (gamma, iteration, true);
        }
    }
    (gamma, options.max_iterations, false)
}

/// RMS difference of `γ` over the candidates (0 when there are none).
fn rms_change(
    before: ArrayView2<f64>,
    after: ArrayView2<f64>,
    candidates: ArrayView2<bool>,
) -> f64 {
    let (sum, count) = Zip::from(before).and(after).and(candidates).fold(
        (0.0, 0_usize),
        |(sum, count), &a, &b, &is_candidate| match is_candidate {
            true => (sum + (b - a).powi(2), count + 1),
            false => (sum, count),
        },
    );
    match count {
        0 => 0.0,
        n => (sum / n as f64).sqrt(),
    }
}

/// One `γ` estimate given the current weights `gamma`.
fn estimate_coherence(
    slc_stack: ArrayView3<Cf64>,
    candidates: ArrayView2<bool>,
    gamma: ArrayView2<f64>,
    options: &StampsOptions,
) -> Array2<f64> {
    let nslc = slc_stack.dim().0;
    let reference = slc_stack.index_axis(Axis(0), options.reference_idx);
    let zero = || Array2::<Cf64>::zeros(candidates.dim());
    let residual_sum = (0..nslc)
        .into_par_iter()
        .filter(|&t| t != options.reference_idx)
        .fold(zero, |mut sum, t| {
            let phasors = referenced_phasors(slc_stack.slice(s![t, .., ..]), reference, candidates);
            sum += &residual_phasors(phasors.view(), gamma, options.filter_half_window);
            sum
        })
        .reduce(zero, |a, b| a + b);
    let interferograms = (nslc - 1) as f64;
    Zip::from(&residual_sum)
        .and(candidates)
        .map_collect(|sum, &is_candidate| match is_candidate {
            true => sum.norm() / interferograms,
            false => f64::NAN,
        })
}

/// Unit interferometric phasors `z·conj(z_ref)/|…|` on candidates, 0 elsewhere.
fn referenced_phasors(
    date: ArrayView2<Cf64>,
    reference: ArrayView2<Cf64>,
    candidates: ArrayView2<bool>,
) -> Array2<Cf64> {
    Zip::from(date)
        .and(reference)
        .and(candidates)
        .map_collect(|&z, &z_ref, &is_candidate| match is_candidate {
            true => unit_or_zero(z * z_ref.conj()),
            false => Cf64::new(0.0, 0.0),
        })
}

/// `z/|z|`, or 0 where that has no defined phase.
fn unit_or_zero(z: Cf64) -> Cf64 {
    let magnitude = z.norm();
    match magnitude.is_finite() && magnitude > MIN_FILTER_MAGNITUDE {
        true => z / magnitude,
        false => Cf64::new(0.0, 0.0),
    }
}

/// Residual `u·conj(f)/|f|` of each phasor against the leave-one-out
/// `γ`-weighted window sum `f` of its neighbours.
fn residual_phasors(
    phasors: ArrayView2<Cf64>,
    gamma: ArrayView2<f64>,
    half_window: usize,
) -> Array2<Cf64> {
    let weighted = Zip::from(phasors)
        .and(gamma)
        .map_collect(|&u, &w| match w.is_finite() {
            true => u * w,
            false => Cf64::new(0.0, 0.0),
        });
    let table = summed_area(weighted.view());
    Array2::from_shape_fn(phasors.dim(), |(r, c)| {
        let neighbours = window_sum(&table, (r, c), half_window) - weighted[(r, c)];
        phasors[(r, c)] * unit_or_zero(neighbours).conj()
    })
}

/// Summed-area table with a zero first row and column.
fn summed_area(field: ArrayView2<Cf64>) -> Array2<Cf64> {
    let (rows, cols) = field.dim();
    let mut table = Array2::<Cf64>::zeros((rows + 1, cols + 1));
    table.slice_mut(s![1.., 1..]).assign(&field);
    table.accumulate_axis_inplace(Axis(0), |&previous, current| *current += previous);
    table.accumulate_axis_inplace(Axis(1), |&previous, current| *current += previous);
    table
}

/// Sum of the field over the window of `half_window` around `center`, clipped.
fn window_sum(table: &Array2<Cf64>, center: (usize, usize), half_window: usize) -> Cf64 {
    let (rows, cols) = (table.dim().0 - 1, table.dim().1 - 1);
    let top = center.0.saturating_sub(half_window);
    let left = center.1.saturating_sub(half_window);
    let bottom = (center.0 + half_window + 1).min(rows);
    let right = (center.1 + half_window + 1).min(cols);
    table[(bottom, right)] - table[(top, right)] - table[(bottom, left)] + table[(top, left)]
}

/// Proximity weeding (StaMPS `ps_weed`): visit `selected` pixels from most to
/// least coherent (ties in raster order) and keep each one that has no kept
/// pixel within Chebyshev distance `radius`. `radius = 0` keeps all.
#[must_use]
pub fn weed_by_proximity(
    selected: ArrayView2<bool>,
    coherence: ArrayView2<f64>,
    radius: usize,
) -> Array2<bool> {
    if radius == 0 {
        return selected.to_owned();
    }
    let mut order: Vec<(usize, usize)> = selected
        .indexed_iter()
        .filter(|(_, &is_selected)| is_selected)
        .map(|(rc, _)| rc)
        .collect();
    // Stable sort keeps raster order among equal coherence.
    order.sort_by(|&a, &b| coherence[b].total_cmp(&coherence[a]));
    let mut kept = Array2::from_elem(selected.dim(), false);
    for rc in order {
        let crowded = window(kept.view(), rc, radius).iter().any(|&k| k);
        kept[rc] = !crowded;
    }
    kept
}

/// View of `field` within Chebyshev `radius` of `center`, clipped.
fn window<T>(field: ArrayView2<T>, center: (usize, usize), radius: usize) -> ArrayView2<T> {
    let (rows, cols) = field.dim();
    field.slice_move(s![
        center.0.saturating_sub(radius)..(center.0 + radius + 1).min(rows),
        center.1.saturating_sub(radius)..(center.1 + radius + 1).min(cols)
    ])
}

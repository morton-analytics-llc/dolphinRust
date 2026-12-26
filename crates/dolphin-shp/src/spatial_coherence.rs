//! Spatial phase coherence and adaptive neighborhood sizing (Heimpel, Hajnsek &
//! Frey, arXiv:2611.20125, Eqs. 3–4 and 14–17).
//!
//! SPC compares the unit-phasor time series of two pixels; the neighborhood SPC
//! (NSPC) over the direct neighbors flags agreement below the correlated-noise
//! floor, the phase coherence indicator (PCI) averages SPC over a ring beyond
//! the speckle correlation length, and the PCI shrinks the search window of a
//! coherent center. Research layer (issue #269): not a `ShpMethod`, not wired
//! into the fused/GPU/source-replay engine.

use dolphin_core::{Cf64, HalfWindow};
use ndarray::{s, Array2, ArrayView1, ArrayView2, ArrayView3};
use rayon::prelude::*;

/// Ring size of the PCI: as many pixels as a `5×5` window holds besides its center.
pub const RING_SIZE: usize = 24;

/// Half-width of the `5×5` window over which the ring SPC is averaged into the PCI.
const PCI_HALF: isize = 2;

/// Largest normalized radius searched for the ring before giving up.
const MAX_RING_REACH: usize = 64;

/// The eight direct neighbors of the NSPC's `3×3` neighborhood.
const DIRECT_NEIGHBORS: [(isize, isize); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

/// Per-pixel unit-phasor series; `None` for a pixel without finite, nonzero
/// samples in every acquisition.
type UnitGrid = Array2<Option<Vec<Cf64>>>;

/// Corrected spatial phase coherence `Q = (N·S − 1)/(N − 1)` with
/// `S = |Σ ū_p(n) u_q(n)|²/N²` over the unit phasors `u = x/|x|` (Eqs. 3–4).
///
/// Unclipped: `Q < 0` when the relative phases agree less than independent
/// uniform ones. `None` for series of different lengths, fewer than two
/// acquisitions, or any non-finite or zero sample.
#[must_use]
pub fn corrected_spatial_phase_coherence(p: ArrayView1<Cf64>, q: ArrayView1<Cf64>) -> Option<f64> {
    if p.len() != q.len() {
        return None;
    }
    corrected_from_units(&unit_series(p)?, &unit_series(q)?)
}

/// Pixels with finite, nonzero samples in every acquisition of the
/// `(nslc, rows, cols)` stack (the paper's valid set `𝒱`).
#[must_use]
pub fn valid_pixels(slc: ArrayView3<Cf64>) -> Array2<bool> {
    unit_grid(slc).map(Option::is_some)
}

/// Neighborhood SPC (Eq. 14): the mean `√Q⁺` of each pixel with its valid
/// direct neighbors, `0` for an invalid pixel or one without valid neighbors.
#[must_use]
pub fn neighborhood_spc(slc: ArrayView3<Cf64>) -> Array2<f64> {
    let units = unit_grid(slc);
    per_pixel(units.dim(), |p| {
        mean_root_spc(&units, p, &DIRECT_NEIGHBORS).unwrap_or(0.0)
    })
}

/// The PCI ring (Eq. 15): the [`RING_SIZE`] offsets `(azimuth, range)` nearest
/// to the center in the normalized distance of Eq. 16 whose speckle correlation
/// `|ρ_az(a)·ρ_rg(r)|` is below `rho_min`.
///
/// `rho_azimuth[ℓ]` and `rho_range[ℓ]` are the predicted speckle correlations at
/// lag `ℓ` along each axis (Eq. 11); lags past the end are uncorrelated. The
/// semiaxes are those of the `half` search window. Ties at the cut are taken in
/// point-symmetric pairs, so the ring is symmetric about the center.
///
/// # Errors
/// Returns `Err` for an empty or non-finite correlation profile, or `rho_min`
/// outside `(0, 1]`.
pub fn pci_ring(
    rho_azimuth: &[f64],
    rho_range: &[f64],
    rho_min: f64,
    half: HalfWindow,
) -> Result<Vec<(isize, isize)>, &'static str> {
    validate_correlation(rho_azimuth)?;
    validate_correlation(rho_range)?;
    if !(rho_min > 0.0 && rho_min <= 1.0) {
        return Err("rho_min must lie in (0, 1]");
    }
    let uncorrelated = |(a, r): (isize, isize)| {
        (a, r) != (0, 0)
            && lag_correlation(rho_azimuth, a) * lag_correlation(rho_range, r) < rho_min
    };
    (1..=MAX_RING_REACH)
        .find_map(|reach| ring_within(reach, semiaxes(half), uncorrelated))
        .ok_or("no PCI ring within the search reach")
}

/// Ring SPC `η̃` (Eq. 15): the mean `√Q⁺` of each pixel with its valid,
/// in-image ring pixels; `NaN` for an invalid pixel or one without any.
#[must_use]
pub fn ring_spc(slc: ArrayView3<Cf64>, ring: &[(isize, isize)]) -> Array2<f64> {
    let units = unit_grid(slc);
    per_pixel(units.dim(), |p| {
        mean_root_spc(&units, p, ring).unwrap_or(f64::NAN)
    })
}

/// Phase coherence indicator `η`: the mean of the ring SPC [`ring_spc`] over the
/// `5×5` window around each pixel, skipping pixels without a ring estimate (an
/// invalid pixel enters the PCI of no neighbor); `NaN` if none has one.
#[must_use]
pub fn phase_coherence_indicator(slc: ArrayView3<Cf64>, ring: &[(isize, isize)]) -> Array2<f64> {
    let raw = ring_spc(slc, ring);
    per_pixel(raw.dim(), |p| box_mean(&raw, p))
}

/// Normalized distance of the `n_min`-th nearest pixel of the `half` search
/// window, counting the center as the first: the `τ_min` of Eq. 17.
///
/// # Errors
/// Returns `Err` if `n_min` is zero or exceeds the pixels of the window.
pub fn minimum_window_scale(half: HalfWindow, n_min: usize) -> Result<f64, &'static str> {
    let index = n_min.checked_sub(1).ok_or("n_min must be positive")?;
    let mut distances: Vec<f64> = window_offsets(half)
        .map(|offset| normalized_squared(offset, semiaxes(half)))
        .filter(|&d| d <= 1.0)
        .collect();
    distances.sort_by(f64::total_cmp);
    distances
        .get(index)
        .map(|d| d.sqrt())
        .ok_or("n_min exceeds the pixels of the search window")
}

/// Scale `τ = 1 − η′(1 − τ_min)` of the search window with
/// `η′ = clamp((η − η₀)/(1 − η₀), 0, 1)` (Eq. 17). A `NaN` PCI keeps the full
/// window (`τ = 1`).
///
/// # Errors
/// Returns `Err` for `null_quantile` outside `[0, 1)` or `minimum_scale`
/// outside `[0, 1]`.
pub fn ans_window_scale(
    pci: f64,
    null_quantile: f64,
    minimum_scale: f64,
) -> Result<f64, &'static str> {
    if !(0.0..1.0).contains(&null_quantile) {
        return Err("null_quantile must lie in [0, 1)");
    }
    if !(0.0..=1.0).contains(&minimum_scale) {
        return Err("minimum_scale must lie in [0, 1]");
    }
    if pci.is_nan() {
        return Ok(1.0);
    }
    let relative = ((pci - null_quantile) / (1.0 - null_quantile)).clamp(0.0, 1.0);
    Ok(1.0 - relative * (1.0 - minimum_scale))
}

/// PCI-scaled search window `ℬ′` (Eq. 17): the eligible pixels of the
/// `(2·half.y + 1, 2·half.x + 1)` window inside its inscribed ellipse with
/// normalized distance `≤ scale`, plus at least the `n_min` nearest eligible
/// ones (all pixels tied at that cut are kept).
///
/// # Errors
/// Returns `Err` for an even window dimension or a non-finite or negative scale.
pub fn scaled_window_support(
    eligible: ArrayView2<bool>,
    scale: f64,
    n_min: usize,
) -> Result<Array2<bool>, &'static str> {
    let (rows, cols) = eligible.dim();
    if rows % 2 == 0 || cols % 2 == 0 {
        return Err("search window dimensions must be odd");
    }
    if !(scale.is_finite() && scale >= 0.0) {
        return Err("window scale must be finite and non-negative");
    }
    let half = HalfWindow {
        y: rows / 2,
        x: cols / 2,
    };
    let distance = Array2::from_shape_fn((rows, cols), |(r, c)| {
        let offset = (r as isize - half.y as isize, c as isize - half.x as isize);
        normalized_squared(offset, semiaxes(half))
    });
    let candidate = |rc: (usize, usize)| eligible[rc] && distance[rc] <= 1.0;
    let nearest_cut = nearest_cut(&distance, candidate, n_min);
    let reach = scale.powi(2).max(nearest_cut);
    Ok(Array2::from_shape_fn((rows, cols), |rc| {
        candidate(rc) && distance[rc] <= reach
    }))
}

/// Squared normalized distance of the `n_min`-th nearest candidate (all
/// candidates when there are fewer); `−∞` for `n_min = 0`.
fn nearest_cut(
    distance: &Array2<f64>,
    candidate: impl Fn((usize, usize)) -> bool,
    n_min: usize,
) -> f64 {
    let mut candidates: Vec<f64> = distance
        .indexed_iter()
        .filter(|&(rc, _)| candidate(rc))
        .map(|(_, &d)| d)
        .collect();
    candidates.sort_by(f64::total_cmp);
    let Some(index) = n_min.checked_sub(1) else {
        return f64::NEG_INFINITY;
    };
    candidates
        .get(index.min(candidates.len().saturating_sub(1)))
        .copied()
        .unwrap_or(f64::NEG_INFINITY)
}

/// The ring from the offsets within normalized radius `reach`, or `None` if its
/// cut could lie beyond `reach` (so offsets outside the searched box may tie).
fn ring_within(
    reach: usize,
    semiaxes: (f64, f64),
    uncorrelated: impl Fn((isize, isize)) -> bool,
) -> Option<Vec<(isize, isize)>> {
    let extent = (
        (reach as f64 * semiaxes.0).floor() as isize,
        (reach as f64 * semiaxes.1).floor() as isize,
    );
    let mut candidates: Vec<(f64, (isize, isize))> = (-extent.0..=extent.0)
        .flat_map(|a| (-extent.1..=extent.1).map(move |r| (a, r)))
        .filter(|&offset| uncorrelated(offset))
        .map(|offset| (normalized_squared(offset, semiaxes), offset))
        .collect();
    candidates.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| pair_key(x.1).cmp(&pair_key(y.1)))
    });
    let cut = candidates.get(RING_SIZE - 1)?.0;
    (cut <= (reach * reach) as f64)
        .then(|| candidates.iter().take(RING_SIZE).map(|c| c.1).collect())
}

/// Sort key that places `o` and `−o` next to each other.
fn pair_key(offset: (isize, isize)) -> ((isize, isize), bool) {
    let mirror = (-offset.0, -offset.1);
    (offset.max(mirror), offset < mirror)
}

fn validate_correlation(rho: &[f64]) -> Result<(), &'static str> {
    if rho.is_empty() || rho.iter().any(|v| !v.is_finite()) {
        return Err("speckle correlation profile must be non-empty and finite");
    }
    Ok(())
}

/// `|ρ(ℓ)|` along one axis, zero past the end of the profile.
fn lag_correlation(rho: &[f64], lag: isize) -> f64 {
    rho.get(lag.unsigned_abs()).map_or(0.0, |v| v.abs())
}

/// Semiaxes `(b₁, b₂)` of a search window: half its side lengths (Eq. 16).
fn semiaxes(half: HalfWindow) -> (f64, f64) {
    (half.y as f64 + 0.5, half.x as f64 + 0.5)
}

/// `‖d‖²_b = (d₁/b₁)² + (d₂/b₂)²` (Eq. 16).
fn normalized_squared(offset: (isize, isize), semiaxes: (f64, f64)) -> f64 {
    (offset.0 as f64 / semiaxes.0).powi(2) + (offset.1 as f64 / semiaxes.1).powi(2)
}

fn window_offsets(half: HalfWindow) -> impl Iterator<Item = (isize, isize)> {
    let (rows, cols) = (half.y as isize, half.x as isize);
    (-rows..=rows).flat_map(move |a| (-cols..=cols).map(move |r| (a, r)))
}

fn unit_phasor(z: Cf64) -> Option<Cf64> {
    let magnitude = z.norm();
    (magnitude.is_finite() && magnitude > 0.0).then(|| z / magnitude)
}

fn unit_series(series: ArrayView1<Cf64>) -> Option<Vec<Cf64>> {
    series.iter().map(|&z| unit_phasor(z)).collect()
}

fn unit_grid(slc: ArrayView3<Cf64>) -> UnitGrid {
    let (_, rows, cols) = slc.dim();
    Array2::from_shape_fn((rows, cols), |(r, c)| unit_series(slc.slice(s![.., r, c])))
}

fn corrected_from_units(p: &[Cf64], q: &[Cf64]) -> Option<f64> {
    if p.len() < 2 {
        return None;
    }
    let n = p.len() as f64;
    let sum: Cf64 = p.iter().zip(q).map(|(a, b)| a.conj() * b).sum();
    let spc = sum.norm_sqr() / (n * n);
    Some((n * spc - 1.0) / (n - 1.0))
}

/// Mean `√Q⁺` of pixel `p` with its valid in-image neighbors at `offsets`;
/// `None` if `p` is invalid or no neighbor is.
fn mean_root_spc(units: &UnitGrid, p: (usize, usize), offsets: &[(isize, isize)]) -> Option<f64> {
    let center = units[p].as_deref()?;
    let roots: Vec<f64> = offsets
        .iter()
        .filter_map(|&offset| shifted(p, offset, units.dim()))
        .filter_map(|q| units[q].as_deref())
        .filter_map(|series| corrected_from_units(center, series))
        .map(|q| q.max(0.0).sqrt())
        .collect();
    (!roots.is_empty()).then(|| roots.iter().sum::<f64>() / roots.len() as f64)
}

/// Mean of the finite values in the `5×5` window around `p`; `NaN` if none.
fn box_mean(values: &Array2<f64>, p: (usize, usize)) -> f64 {
    let finite: Vec<f64> = (-PCI_HALF..=PCI_HALF)
        .flat_map(|a| (-PCI_HALF..=PCI_HALF).map(move |r| (a, r)))
        .filter_map(|offset| shifted(p, offset, values.dim()))
        .map(|q| values[q])
        .filter(|v| v.is_finite())
        .collect();
    match finite.len() {
        0 => f64::NAN,
        count => finite.iter().sum::<f64>() / count as f64,
    }
}

fn shifted(
    p: (usize, usize),
    offset: (isize, isize),
    (rows, cols): (usize, usize),
) -> Option<(usize, usize)> {
    let r = p.0.checked_add_signed(offset.0)?;
    let c = p.1.checked_add_signed(offset.1)?;
    (r < rows && c < cols).then_some((r, c))
}

/// Evaluate `f` at every pixel of a `dim` grid in parallel.
fn per_pixel(dim: (usize, usize), f: impl Fn((usize, usize)) -> f64 + Sync) -> Array2<f64> {
    let cols = dim.1;
    let values: Vec<f64> = (0..dim.0 * cols)
        .into_par_iter()
        .map(|index| f((index / cols, index % cols)))
        .collect();
    Array2::from_shape_fn(dim, |(r, c)| values[r * cols + c])
}

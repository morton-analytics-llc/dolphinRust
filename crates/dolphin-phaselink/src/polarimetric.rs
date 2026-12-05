//! Polarimetric coherence optimisation ahead of phase linking.
//!
//! A dual- or quad-pol stack carries `P` channels per epoch, `k_t ∈ ℂ^P`.
//! Phase linking consumes one coherence matrix per pixel, so the channels are
//! combined through one scattering mechanism per pixel, `z_t = w^H k_t`, with
//! `w` chosen to maximise the interferometric coherence of the projected
//! stack. The pixel's `w` is applied to every sample of its window (the
//! coherence matrix is `C_ij = w^H Ω_ij w / √(w^H Ω_ii w · w^H Ω_jj w)`), so
//! samples whose dominant mechanism differs are never mixed inside one
//! window. `C` then goes through the unchanged estimator (EMI/EVD) and quality
//! consumers, so every downstream product keeps its layout.
//!
//! **Method: multibaseline equal-scattering-mechanism (MB-ESM) coherence
//! optimisation** — Neumann, M., Ferro-Famil, L., Reigber, A. (2008),
//! *Multibaseline polarimetric SAR interferometry coherence optimization*,
//! IEEE GRSL 5(1), 93–97; applied to persistent/distributed-scatterer
//! interferometry by Navarro-Sanchez, V. D., Lopez-Sanchez, J. M.,
//! Ferro-Famil, L. (2014), *Polarimetric approaches for persistent scatterers
//! interferometry*, IEEE TGRS 52(3), 1667–1676, where ESM and the per-pixel
//! best channel (BEST) are compared. One `w` serves every epoch (the "equal"
//! mechanism), which is what keeps the projected phases interferometrically
//! consistent across the whole stack.
//!
//! Per pixel, over the phase-linking window: the block covariances
//! `Ω_ij = Σ k_i k_j^H` (P×P) for every epoch pair with lag `|i−j| ≤ max_lag`,
//! and the time-averaged polarimetric covariance `T = mean_i Ω_ii`. Under the
//! MB-ESM stationarity approximation (`w^H Ω_ii w ≈ w^H T w`), in whitened
//! coordinates `u = T^{1/2} w / ‖·‖`, `A_ij = T^{-1/2} Ω_ij T^{-1/2}`, the
//! coherence of pair `(i, j)` is `γ_ij ≈ u^H A_ij u`, and
//! `J(u) = Σ_{i<j} |u^H A_ij u|²` is maximised by the fixed point
//! `u ← principal eigenvector of Σ (γ_ij^* A_ij + γ_ij A_ij^H)` (the
//! stationarity condition of `J` on the unit sphere). The iteration starts
//! from the best single channel, and the result is kept only if its *exact*
//! mean squared coherence `mean |w^H Ω_ij w| ² / (w^H Ω_ii w · w^H Ω_jj w)`
//! beats that channel's — so ESM never does worse than BEST on the window.
//!
//! `w` is scaled to unit norm in channel space, so a pure channel reproduces
//! that channel exactly and the projected amplitude keeps its radiometric
//! meaning (SHP tests and PS amplitude dispersion depend on it). Its global
//! phase is fixed (largest component real-positive); a per-pixel constant
//! phase cancels in every interferogram anyway.

use dolphin_core::{Cf64, HalfWindow, Strides};
use faer::prelude::c64;
use faer::{Mat, Side};
use ndarray::{concatenate, s, Array1, Array2, Array3, ArrayView2, ArrayView3, Axis};
use rayon::prelude::*;

use crate::covariance::{normalize_numerator, sliding_row_numerators};
use crate::fused::{fused_from_coh, pack, FusedEstimate, FusedParams};

/// How the scattering mechanism is chosen per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolarimetricMethod {
    /// Multibaseline equal-scattering-mechanism optimisation (default).
    Esm,
    /// The single channel with the highest mean squared coherence.
    Best,
}

/// Mechanism-selection parameters of [`link_polarimetric`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolarimetricParams {
    /// Mechanism selection.
    pub method: PolarimetricMethod,
    /// Largest epoch lag whose pairs enter the coherence objective.
    pub max_lag: usize,
    /// Fixed-point iterations of the ESM optimisation.
    pub max_iterations: usize,
}

/// Polarimetric phase-linking output over the strided output grid.
pub struct PolarimetricLink {
    /// The same products the single-channel fused pass returns, from the
    /// coherence matrix of the chosen mechanism.
    pub estimate: FusedEstimate,
    /// Unit-norm mechanism `w` per output pixel, `(channels, out_rows, out_cols)`.
    pub mechanism: Array3<Cf64>,
    /// Mean squared coherence of the chosen mechanism over the window pairs.
    pub coherence: Array2<f64>,
    /// The same objective for the best single channel (the BEST baseline).
    pub best_channel_coherence: Array2<f64>,
}

/// Channel-pair block covariances of one pixel window, `blocks[pair]` is
/// `Ω_ij` for `pairs[pair] = (i, j)`, `i ≤ j`, `j − i ≤ max_lag`.
struct WindowBlocks<'a> {
    pairs: &'a [(usize, usize)],
    blocks: Vec<Array2<Cf64>>,
    channels: usize,
}

/// Phase-link a `P`-channel stack through its per-pixel optimal scattering
/// mechanism.
///
/// `channels[p]` is the `(nslc, rows, cols)` stack of channel `p` (co-pol
/// first). Every output pixel's window sums `Ω_ij` come from the same
/// row-separable kernel as the single-channel path, run on the channels
/// stacked along the date axis; the mechanism `w` is chosen on those sums and
/// the pixel's coherence matrix is `C_ij = w^H Ω_ij w / √(w^H Ω_ii w · w^H Ω_jj w)`
/// — one mechanism for every sample in the window, so channels with different
/// interferometric phase centres are never mixed inside a window. `C` then
/// goes through the unchanged estimator and quality consumers.
///
/// # Errors
/// No channels, channels of different shapes, a zero stride, or a window
/// larger than the stack.
pub fn link_polarimetric(
    channels: &[ArrayView3<Cf64>],
    half: HalfWindow,
    strides: Strides,
    fused: FusedParams,
    params: PolarimetricParams,
) -> Result<PolarimetricLink, &'static str> {
    let first = channels
        .first()
        .ok_or("polarimetric linking needs channels")?;
    let (nslc, rows, cols) = first.dim();
    if channels.iter().any(|c| c.dim() != (nslc, rows, cols)) {
        return Err("polarimetric channels differ in shape");
    }
    if strides.y == 0 || strides.x == 0 {
        return Err("covariance stride is zero");
    }
    if 2 * half.y + 1 > rows || 2 * half.x + 1 > cols {
        return Err("covariance window larger than stack");
    }
    let stacked = concatenate(Axis(0), channels).map_err(|_| "polarimetric stack concat failed")?;
    let pairs = lag_pairs(nslc, params.max_lag);
    let (out_rows, out_cols) = strides.out_shape((rows, cols));
    let pixels: Vec<(PixelMechanism, crate::fused::PixelFused)> = (0..out_rows)
        .into_par_iter()
        .flat_map_iter(|orow| {
            sliding_row_numerators(stacked.view(), orow, half, strides)
                .into_iter()
                .map(|numer| link_pixel(numer.view(), channels.len(), &pairs, fused, params))
                .collect::<Vec<_>>()
        })
        .collect();
    Ok(assemble(
        pixels,
        channels.len(),
        (out_rows, out_cols, nslc),
        &fused,
    ))
}

/// Upper-triangle epoch pairs (diagonal included) within `max_lag`.
fn lag_pairs(nslc: usize, max_lag: usize) -> Vec<(usize, usize)> {
    (0..nslc)
        .flat_map(|i| (i..nslc.min(i + max_lag + 1)).map(move |j| (i, j)))
        .collect()
}

/// `Ω_ij[p][q]` from the channel-major stacked numerator (`p·nslc + i`).
fn block(numer: ArrayView2<Cf64>, nslc: usize, p: usize, (i, j): (usize, usize)) -> Array2<Cf64> {
    Array2::from_shape_fn((p, p), |(a, b)| numer[(a * nslc + i, b * nslc + j)])
}

fn link_pixel(
    numer: ArrayView2<Cf64>,
    p: usize,
    pairs: &[(usize, usize)],
    fused: FusedParams,
    params: PolarimetricParams,
) -> (PixelMechanism, crate::fused::PixelFused) {
    let nslc = numer.nrows() / p;
    let window = WindowBlocks {
        pairs,
        blocks: pairs.iter().map(|&ij| block(numer, nslc, p, ij)).collect(),
        channels: p,
    };
    let mechanism = optimise_pixel(&window, params);
    let coherence = mechanism_coherence(numer, nslc, p, &mechanism.w);
    (mechanism, fused_from_coh(coherence, fused))
}

/// Normalized `n×n` coherence of the projection `w` over the whole window
/// (the single-channel path's normalization).
fn mechanism_coherence(
    numer: ArrayView2<Cf64>,
    nslc: usize,
    p: usize,
    w: &Array1<Cf64>,
) -> Array2<Cf64> {
    let projected = Array2::from_shape_fn((nslc, nslc), |(i, j)| {
        quadratic(&block(numer, nslc, p, (i, j)), w)
    });
    normalize_numerator(projected.view())
}

/// One pixel's chosen mechanism and objectives.
struct PixelMechanism {
    w: Array1<Cf64>,
    coherence: f64,
    best_channel_coherence: f64,
}

fn optimise_pixel(window: &WindowBlocks, params: PolarimetricParams) -> PixelMechanism {
    let p = window.channels;
    let (best, best_coherence) = (0..p)
        .map(|c| (c, exact_objective(window, &unit(p, c))))
        .fold((0, f64::NEG_INFINITY), |acc, x| match x.1 > acc.1 {
            true => x,
            false => acc,
        });
    let fallback = PixelMechanism {
        w: unit(p, best),
        coherence: best_coherence,
        best_channel_coherence: best_coherence,
    };
    if params.method == PolarimetricMethod::Best || !best_coherence.is_finite() {
        return fallback;
    }
    let Some(w) = esm_mechanism(window, best, params.max_iterations) else {
        return fallback;
    };
    let coherence = exact_objective(window, &w);
    match coherence > best_coherence {
        true => PixelMechanism {
            w,
            coherence,
            best_channel_coherence: best_coherence,
        },
        false => fallback,
    }
}

fn unit(p: usize, c: usize) -> Array1<Cf64> {
    Array1::from_shape_fn(p, |k| Cf64::new(f64::from(u8::from(k == c)), 0.0))
}

/// `w^H M w`.
fn quadratic(m: &Array2<Cf64>, w: &Array1<Cf64>) -> Cf64 {
    w.iter()
        .zip(m.dot(w).iter())
        .map(|(a, b)| a.conj() * b)
        .sum()
}

/// Exact mean squared coherence of `w` over the off-diagonal pairs.
///
/// A mechanism with no power at some date (that channel is missing there) is
/// not a candidate: its coherence matrix would be incomplete and the pixel
/// lost, so the objective is NaN.
fn exact_objective(window: &WindowBlocks, w: &Array1<Cf64>) -> f64 {
    let complete = window
        .pairs
        .iter()
        .zip(&window.blocks)
        .filter(|(&(i, j), _)| i == j)
        .all(|(_, b)| quadratic(b, w).re > 0.0);
    if !complete {
        return f64::NAN;
    }
    let power: Vec<Option<f64>> = window
        .pairs
        .iter()
        .zip(&window.blocks)
        .map(|(&(i, j), b)| (i == j).then(|| quadratic(b, w).re))
        .collect();
    let diagonal = |epoch: usize| {
        window
            .pairs
            .iter()
            .position(|&(i, j)| i == epoch && j == epoch)
            .and_then(|k| power[k])
    };
    let (sum, count) = window
        .pairs
        .iter()
        .zip(&window.blocks)
        .filter(|(&(i, j), _)| i != j)
        .filter_map(|(&(i, j), b)| {
            let denom = diagonal(i)? * diagonal(j)?;
            (denom > 0.0).then(|| quadratic(b, w).norm_sqr() / denom)
        })
        .fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    match count {
        0 => f64::NAN,
        _ => sum / count as f64,
    }
}

fn to_faer(m: &Array2<Cf64>) -> Mat<c64> {
    Mat::from_fn(m.nrows(), m.ncols(), |r, c| {
        c64::new(m[(r, c)].re, m[(r, c)].im)
    })
}

/// `T^{1/2}` and `T^{-1/2}` of the Hermitian positive-definite `t`; `None`
/// when `t` has no positive power.
fn square_roots(t: &Array2<Cf64>) -> Option<(Array2<Cf64>, Array2<Cf64>)> {
    let eig = to_faer(t).selfadjoint_eigendecomposition(Side::Lower);
    let p = t.nrows();
    let values: Vec<f64> = (0..p).map(|k| eig.s().column_vector().read(k).re).collect();
    let largest = values.iter().copied().fold(0.0, f64::max);
    if !(largest.is_finite() && largest > 0.0) {
        return None;
    }
    let floor = largest * 1e-9;
    let u = eig.u();
    let build = |power: f64| {
        Array2::from_shape_fn((p, p), |(r, c)| {
            (0..p)
                .map(|k| {
                    let scale = values[k].max(floor).powf(power);
                    let a = u.read(r, k);
                    let b = u.read(c, k);
                    Cf64::new(a.re, a.im) * Cf64::new(b.re, -b.im) * scale
                })
                .sum()
        })
    };
    Some((build(0.5), build(-0.5)))
}

/// Principal eigenvector of a Hermitian matrix.
fn principal(m: &Array2<Cf64>) -> Array1<Cf64> {
    let eig = to_faer(m).selfadjoint_eigendecomposition(Side::Lower);
    let last = m.nrows() - 1;
    Array1::from_shape_fn(m.nrows(), |r| {
        let v = eig.u().read(r, last);
        Cf64::new(v.re, v.im)
    })
}

fn normalized(v: Array1<Cf64>) -> Option<Array1<Cf64>> {
    let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    (norm.is_finite() && norm > 0.0).then(|| v.mapv(|z| z / norm))
}

/// MB-ESM fixed point started from channel `start`; returns unit-norm `w`.
fn esm_mechanism(
    window: &WindowBlocks,
    start: usize,
    max_iterations: usize,
) -> Option<Array1<Cf64>> {
    let p = window.channels;
    let diagonal: Vec<&Array2<Cf64>> = window
        .pairs
        .iter()
        .zip(&window.blocks)
        .filter(|(&(i, j), _)| i == j)
        .map(|(_, b)| b)
        .collect();
    let mut t = Array2::<Cf64>::zeros((p, p));
    diagonal.iter().for_each(|b| t += *b);
    t.mapv_inplace(|z| z / diagonal.len().max(1) as f64);
    let (sqrt_t, inv_sqrt_t) = square_roots(&t)?;
    let whitened: Vec<Array2<Cf64>> = window
        .pairs
        .iter()
        .zip(&window.blocks)
        .filter(|(&(i, j), _)| i != j)
        .map(|(_, b)| inv_sqrt_t.dot(b).dot(&inv_sqrt_t))
        .collect();
    let mut u = normalized(sqrt_t.dot(&unit(p, start)))?;
    for _ in 0..max_iterations {
        let next = normalized(principal(&gradient_operator(&whitened, &u, p)))?;
        let overlap: f64 = u
            .iter()
            .zip(&next)
            .map(|(a, b)| a.conj() * b)
            .sum::<Cf64>()
            .norm();
        u = next;
        if overlap > 1.0 - 1e-12 {
            break;
        }
    }
    normalized(inv_sqrt_t.dot(&u)).map(fix_phase)
}

/// `Σ (γ_ij^* A_ij + γ_ij A_ij^H)`, `γ_ij = u^H A_ij u`.
fn gradient_operator(whitened: &[Array2<Cf64>], u: &Array1<Cf64>, p: usize) -> Array2<Cf64> {
    let mut m = Array2::<Cf64>::zeros((p, p));
    for a in whitened {
        let gamma = quadratic(a, u);
        let hermitian = a.t().mapv(|z| z.conj());
        m = m + a.mapv(|z| z * gamma.conj()) + hermitian.mapv(|z| z * gamma);
    }
    m
}

/// Rotate `w` so its largest component is real and positive.
fn fix_phase(w: Array1<Cf64>) -> Array1<Cf64> {
    let largest = w
        .iter()
        .copied()
        .fold(Cf64::new(0.0, 0.0), |a, b| match b.norm() > a.norm() {
            true => b,
            false => a,
        });
    match largest.norm() > 0.0 {
        true => {
            let rotation = largest.conj() / largest.norm();
            w.mapv(|z| z * rotation)
        }
        false => w,
    }
}

fn assemble(
    pixels: Vec<(PixelMechanism, crate::fused::PixelFused)>,
    p: usize,
    shape: (usize, usize, usize),
    fused: &FusedParams,
) -> PolarimetricLink {
    let (out_rows, out_cols, _) = shape;
    let mut mechanism = Array3::<Cf64>::zeros((p, out_rows, out_cols));
    let mut coherence = Array2::<f64>::zeros((out_rows, out_cols));
    let mut best_channel_coherence = Array2::<f64>::zeros((out_rows, out_cols));
    let mut fused_pixels = Vec::with_capacity(pixels.len());
    for (idx, (pixel, fused_pixel)) in pixels.into_iter().enumerate() {
        let (r, c) = (idx / out_cols, idx % out_cols);
        mechanism.slice_mut(s![.., r, c]).assign(&pixel.w);
        coherence[(r, c)] = pixel.coherence;
        best_channel_coherence[(r, c)] = pixel.best_channel_coherence;
        fused_pixels.push(fused_pixel);
    }
    PolarimetricLink {
        estimate: pack(fused_pixels, shape, fused),
        mechanism,
        coherence,
        best_channel_coherence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fused::link_fused;
    use ndarray::Array3;

    /// Deterministic pseudo-random unit-variance complex samples (LCG), so the
    /// contracts need no RNG dependency.
    fn noise(seed: u64, n: usize) -> Vec<Cf64> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let (u1, u2) = (uniform(), uniform());
                Cf64::from_polar((-u1.ln()).sqrt(), 2.0 * std::f64::consts::PI * u2)
            })
            .collect()
    }

    fn fused() -> FusedParams {
        FusedParams {
            use_evd: false,
            beta: 0.0,
            zero_correlation_threshold: 0.0,
            reference_idx: 0,
            compute_crlb: false,
            crlb_reference_idx: 0,
            num_looks: 1.0,
            compute_closure: false,
            compute_average_coherence: true,
            average_coherence_start_idx: 0,
        }
    }

    fn params(method: PolarimetricMethod) -> PolarimetricParams {
        PolarimetricParams {
            method,
            max_lag: 10,
            max_iterations: 30,
        }
    }

    const HALF: HalfWindow = HalfWindow { y: 3, x: 3 };
    const STRIDES: Strides = Strides { y: 1, x: 1 };

    /// Channel 0 = s·e^{jφ_t} + n0, channel 1 = −s·e^{jφ_t} + n1: one stable
    /// scatterer with a deformation phase `φ_t` seen with opposite sign in the
    /// two channels, plus independent noise. The coherent mechanism is
    /// `w ∝ (1, −1)`: it doubles the stable amplitude against the noise, so
    /// ESM must beat the best single channel, recover `w` up to phase, and
    /// link the phase history `φ_t`.
    #[test]
    fn esm_recovers_the_mechanism_and_links_the_shared_phase() {
        let (nslc, rows, cols) = (8, 9, 9);
        let stable = noise(1, rows * cols);
        let n0 = noise(2, nslc * rows * cols);
        let n1 = noise(3, nslc * rows * cols);
        let phi = |t: usize| Cf64::from_polar(1.0, 0.4 * t as f64);
        let ch0 = Array3::from_shape_fn((nslc, rows, cols), |(t, r, c)| {
            stable[r * cols + c] * phi(t) + n0[(t * rows + r) * cols + c]
        });
        let ch1 = Array3::from_shape_fn((nslc, rows, cols), |(t, r, c)| {
            -stable[r * cols + c] * phi(t) + n1[(t * rows + r) * cols + c]
        });
        let out = link_polarimetric(
            &[ch0.view(), ch1.view()],
            HALF,
            STRIDES,
            fused(),
            params(PolarimetricMethod::Esm),
        )
        .unwrap();
        let (r, c) = (4, 4);
        let w = out.mechanism.slice(s![.., r, c]).to_owned();
        let ratio = w[1] / w[0];
        assert!(
            (ratio + Cf64::new(1.0, 0.0)).norm() < 0.35,
            "w ratio {ratio}"
        );
        assert!(out.coherence[(r, c)] > out.best_channel_coherence[(r, c)] + 0.05);
        for t in 1..nslc {
            let error = (out.estimate.cpx_phase[(t, r, c)] * phi(t).conj()).arg();
            assert!(error.abs() < 0.3, "date {t} phase error {error}");
        }
    }

    /// With one channel the polarimetric path is the single-channel path.
    #[test]
    fn single_channel_matches_the_fused_path() {
        let (nslc, rows, cols) = (6, 9, 9);
        let stack =
            Array3::from_shape_vec((nslc, rows, cols), noise(4, nslc * rows * cols)).unwrap();
        let polar = link_polarimetric(
            &[stack.view()],
            HALF,
            STRIDES,
            fused(),
            params(PolarimetricMethod::Esm),
        )
        .unwrap();
        let single = link_fused(stack.view(), HALF, STRIDES, None, fused()).unwrap();
        let diff = (&polar.estimate.cpx_phase - &single.cpx_phase)
            .iter()
            .map(|z| z.norm())
            .fold(0.0, f64::max);
        assert!(diff < 1e-9, "phase diff {diff}");
        let tc = (&polar.estimate.temporal_coherence - &single.temporal_coherence)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(tc < 1e-9);
    }

    /// BEST picks the coherent channel and returns its single-channel result.
    #[test]
    fn best_selects_the_coherent_channel() {
        let (nslc, rows, cols) = (6, 9, 9);
        let stable = noise(5, rows * cols);
        let jitter = noise(6, nslc * rows * cols);
        let coherent = Array3::from_shape_fn((nslc, rows, cols), |(t, r, c)| {
            stable[r * cols + c] * 3.0 + jitter[(t * rows + r) * cols + c] * 0.1
        });
        let incoherent =
            Array3::from_shape_vec((nslc, rows, cols), noise(7, nslc * rows * cols)).unwrap();
        let best = link_polarimetric(
            &[incoherent.view(), coherent.view()],
            HALF,
            STRIDES,
            fused(),
            params(PolarimetricMethod::Best),
        )
        .unwrap();
        let single = link_fused(coherent.view(), HALF, STRIDES, None, fused()).unwrap();
        assert_eq!(best.mechanism[(1, 4, 4)], Cf64::new(1.0, 0.0));
        assert!(
            (best.estimate.temporal_coherence[(4, 4)] - single.temporal_coherence[(4, 4)]).abs()
                < 1e-9
        );
    }
}

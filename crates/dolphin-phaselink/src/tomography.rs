//! Vertical power profiles from a coherence matrix by Capon beamforming, as
//! ESA's BioPAL 0.4 computes them (`biopal/tomo/processing_TOMO.py`,
//! `BiomassForestHeightSKPD`): the matrix is normalised to unit diagonal,
//! `REGULARIZATION` is added to the diagonal, and the power at height `z` is
//! `1 / (aᴴ R⁻¹ a)` with `a = exp(j·kz·z) / N`.

use faer::prelude::{c64, SpSolver};
use faer::{Mat, Side};
use ndarray::ArrayView2;
use num_complex::Complex64;

/// Diagonal loading (`regularization_noise_factor` in BioPAL's configuration).
pub const REGULARIZATION: f64 = 1e-3;

/// Capon power at each of `heights` (m) from the `covariance` of N images
/// whose phase grows with height as `wavenumbers[n]` (rad/m), or `None` when
/// an image has no power or the matrix cannot be inverted.
///
/// # Panics
/// If `covariance` is not N × N for the N `wavenumbers`.
#[must_use]
pub fn capon_profile(
    covariance: ArrayView2<'_, Complex64>,
    wavenumbers: &[f64],
    heights: &[f64],
) -> Option<Vec<f64>> {
    let n = wavenumbers.len();
    assert_eq!(covariance.dim(), (n, n), "one wavenumber per image");
    let scale: Vec<f64> = (0..n).map(|i| covariance[(i, i)].re.sqrt()).collect();
    if !scale.iter().all(|s| s.is_finite() && *s > 0.0) {
        return None;
    }
    let loaded = Mat::from_fn(n, n, |i, j| {
        let loading = if i == j { REGULARIZATION } else { 0.0 };
        let value = covariance[(i, j)] / (scale[i] * scale[j]) + loading;
        c64::new(value.re, value.im)
    });
    let steering = Mat::from_fn(n, heights.len(), |i, k| {
        let phase = wavenumbers[i] * heights[k];
        c64::new(phase.cos() / n as f64, phase.sin() / n as f64)
    });
    let solved = loaded.cholesky(Side::Lower).ok()?.solve(&steering);
    Some(
        (0..heights.len())
            .map(|k| {
                // aᴴ R⁻¹ a is real: R is Hermitian.
                let quadratic: f64 = (0..n)
                    .map(|i| {
                        let (a, b) = (steering[(i, k)], solved[(i, k)]);
                        a.re * b.re + a.im * b.im
                    })
                    .sum();
                1.0 / quadratic.abs()
            })
            .collect(),
    )
}

/// Height of the strongest return in a profile, or `None` when the strongest
/// return is at an end of the searched span and so may lie outside it.
#[must_use]
pub fn peak_height(profile: &[f64], heights: &[f64]) -> Option<f64> {
    let (k, _) = profile
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    if k == 0 || k + 1 >= profile.len().min(heights.len()) {
        return None;
    }
    Some(heights[k])
}

/// Height at which the profile last drops below `fraction` of its peak: the
/// top of a canopy (BioPAL `UpperThresholdForestHeight`).
#[must_use]
pub fn top_height(profile: &[f64], heights: &[f64], fraction: f64) -> Option<f64> {
    let peak = profile.iter().copied().fold(f64::NAN, f64::max);
    let inner = 1..profile.len().min(heights.len()).saturating_sub(1);
    inner
        .rev()
        .find(|&k| profile[k] > fraction * peak && profile[k + 1] <= fraction * peak)
        .map(|k| heights[k])
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    const KZ: [f64; 6] = [0.0, 0.02, 0.05, 0.09, 0.14, 0.2];

    fn heights() -> Vec<f64> {
        (-20..=60).map(f64::from).collect()
    }

    /// Covariance of layers of the given heights (m) and powers over noise.
    fn layered(layers: &[(f64, f64)]) -> Array2<Complex64> {
        Array2::from_shape_fn((KZ.len(), KZ.len()), |(i, j)| {
            let signal: Complex64 = layers
                .iter()
                .map(|(z, power)| Complex64::from_polar(*power, (KZ[i] - KZ[j]) * z))
                .sum();
            signal + if i == j { 0.05 } else { 0.0 }
        })
    }

    #[test]
    fn one_layer_peaks_at_its_height() {
        let profile = capon_profile(layered(&[(17.0, 1.0)]).view(), &KZ, &heights()).unwrap();
        assert_eq!(peak_height(&profile, &heights()), Some(17.0));
    }

    #[test]
    fn two_layers_are_separated_and_the_upper_one_is_the_top() {
        let layers = layered(&[(0.0, 1.0), (30.0, 0.6)]);
        let profile = capon_profile(layers.view(), &KZ, &heights()).unwrap();
        let at = |z: usize| profile[z + 20];
        assert!(at(0) > 3.0 * at(15) && at(30) > 3.0 * at(15));
        let top = top_height(&profile, &heights(), 0.3).unwrap();
        assert!((30.0..36.0).contains(&top), "{top}");
    }

    /// Values from BioPAL 0.4's normalisation and Capon expression.
    #[test]
    fn profile_matches_biopal() {
        let upper = [
            [(2.0, 0.0), (0.9, 0.3), (0.5, 0.4), (0.1, 0.3)],
            [(0.0, 0.0), (1.5, 0.0), (0.8, 0.2), (0.4, 0.3)],
            [(0.0, 0.0), (0.0, 0.0), (1.8, 0.0), (0.9, 0.1)],
            [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.2, 0.0)],
        ];
        let covariance = Array2::from_shape_fn((4, 4), |(i, j)| {
            let (re, im) = upper[i.min(j)][i.max(j)];
            Complex64::new(re, if i <= j { im } else { -im })
        });
        let profile = capon_profile(
            covariance.view(),
            &[0.0, 0.03, 0.07, 0.12],
            &[-10.0, 0.0, 8.0, 25.0],
        )
        .unwrap();
        let expected = [
            8.531_244_522_290_11,
            7.565_009_934_431_054,
            5.715_873_704_070_043,
            3.080_548_881_654_546,
        ];
        for (ours, biopal) in profile.iter().zip(expected) {
            assert!((ours / biopal - 1.0).abs() < 1e-12, "{ours} {biopal}");
        }
    }

    #[test]
    fn an_image_without_power_has_no_profile() {
        let mut covariance = layered(&[(5.0, 1.0)]);
        covariance[(2, 2)] = Complex64::new(0.0, 0.0);
        assert!(capon_profile(covariance.view(), &KZ, &heights()).is_none());
    }
}

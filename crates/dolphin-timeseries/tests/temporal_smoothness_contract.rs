//! Temporal-smoothness (NSBAS-style) gap bridging contract tests (issue #111).
//!
//! All analytic. The penalty is the non-uniform second divided difference of
//! the full series (reference date fixed at zero), so:
//! - a linear-in-time series has zero penalty and fits the data exactly, and is
//!   therefore recovered exactly across a network gap for any `gamma > 0`;
//! - as `gamma → 0` a gapped solve tends to the data-exact series of least
//!   roughness, which has a closed form on a four-date fixture;
//! - `gamma = 0` is the plain weighted L2 solve, gap and all.

use dolphin_timeseries::{
    get_incidence_matrix, invert_stack, invert_stack_smoothed, TemporalSmoothness,
    TemporalSmoothnessError,
};
use ndarray::Array3;

/// Uneven acquisition times (days) so a uniform second difference would not
/// annihilate a linear series; the divided difference must.
const UNEVEN_DAYS: [f64; 7] = [0.0, 12.0, 24.0, 48.0, 60.0, 84.0, 96.0];

/// Two components {0..=3} and {4..=6}: no interferogram crosses the 48→60 gap.
const GAPPED_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6)];

fn linear_stack(pairs: &[(usize, usize)], times: &[f64], rates: &[f64]) -> Array3<f64> {
    Array3::from_shape_fn((pairs.len(), 1, rates.len()), |(k, _, c)| {
        let (early, later) = pairs[k];
        rates[c] * (times[later] - times[early])
    })
}

#[test]
fn plain_l2_cannot_resolve_the_gap() {
    // The gap leaves the offset of dates 4..=6 free; plain L2 does not recover
    // it (it returns NaN or an arbitrary offset from a near-zero pivot).
    let a = get_incidence_matrix(&GAPPED_PAIRS);
    let dphi = linear_stack(&GAPPED_PAIRS, &UNEVEN_DAYS, &[0.02]);
    let phase = invert_stack(a.view(), dphi.view(), None);
    let after_gap_error = (phase[(4, 0, 0)] - 0.02 * UNEVEN_DAYS[5]).abs();
    assert!(
        after_gap_error.is_nan() || after_gap_error >= 1e-3,
        "plain L2 bridged the gap"
    );
}

#[test]
fn linear_signal_is_recovered_exactly_across_the_gap() {
    let a = get_incidence_matrix(&GAPPED_PAIRS);
    let rates = [0.02, -0.035, 0.0, 0.11];
    let dphi = linear_stack(&GAPPED_PAIRS, &UNEVEN_DAYS, &rates);
    for gamma in [1.0, 1e2, 1e4] {
        let smoothness = TemporalSmoothness::new(gamma, UNEVEN_DAYS.to_vec()).unwrap();
        let phase = invert_stack_smoothed(a.view(), dphi.view(), None, &smoothness).unwrap();
        for (c, rate) in rates.iter().enumerate() {
            for date in 1..UNEVEN_DAYS.len() {
                let expected = rate * UNEVEN_DAYS[date];
                let got = phase[(date - 1, 0, c)];
                assert!(
                    (got - expected).abs() < 1e-9,
                    "gamma {gamma}, rate {rate}, date {date}: {got} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn per_pixel_dropout_gap_is_bridged() {
    // Connected bandwidth-1 chain; one pixel loses the 3→4 interferogram.
    let pairs: Vec<(usize, usize)> = (0..UNEVEN_DAYS.len() - 1).map(|i| (i, i + 1)).collect();
    let a = get_incidence_matrix(&pairs);
    let mut dphi = linear_stack(&pairs, &UNEVEN_DAYS, &[0.05, 0.05]);
    dphi[(3, 0, 1)] = f64::NAN;
    let smoothness = TemporalSmoothness::new(1.0, UNEVEN_DAYS.to_vec()).unwrap();
    let phase = invert_stack_smoothed(a.view(), dphi.view(), None, &smoothness).unwrap();
    for date in 1..UNEVEN_DAYS.len() {
        let expected = 0.05 * UNEVEN_DAYS[date];
        assert!((phase[(date - 1, 0, 1)] - expected).abs() < 1e-9);
    }
    assert!(invert_stack(a.view(), dphi.view(), None)[(0, 0, 1)].is_nan());
}

#[test]
fn small_gamma_bridges_to_least_roughness_offset() {
    // Dates t = 0,1,2,3; ifgs (0,1) = d1 and (2,3) = d23 only. Data-exact
    // series: p1 = d1, p2 = c, p3 = c + d23. Roughness
    // (c − 2·d1)² + (d1 + d23 − c)² is least at c = (3·d1 + d23) / 2.
    let pairs = [(0, 1), (2, 3)];
    let (d1, d23) = (0.8, -0.3);
    let a = get_incidence_matrix(&pairs);
    let dphi = Array3::from_shape_vec((2, 1, 1), vec![d1, d23]).unwrap();
    let smoothness = TemporalSmoothness::new(1e-4, vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    let phase = invert_stack_smoothed(a.view(), dphi.view(), None, &smoothness).unwrap();
    let offset = (3.0 * d1 + d23) / 2.0;
    let expected = [d1, offset, offset + d23];
    for (date, value) in expected.iter().enumerate() {
        let got = phase[(date, 0, 0)];
        assert!(
            (got - value).abs() < 1e-6,
            "date {}: {got} vs {value}",
            date + 1
        );
    }
}

#[test]
fn zero_gamma_is_the_plain_weighted_l2_solve() {
    let pairs: Vec<(usize, usize)> = (0..UNEVEN_DAYS.len())
        .flat_map(|i| (i + 1..UNEVEN_DAYS.len().min(i + 3)).map(move |j| (i, j)))
        .collect();
    let a = get_incidence_matrix(&pairs);
    let dphi = Array3::from_shape_fn((pairs.len(), 2, 2), |(k, r, c)| {
        let (i, j) = pairs[k];
        let curve = |t: f64| 1e-4 * t * t - 0.01 * t + (r + c) as f64 * 0.003 * t;
        curve(UNEVEN_DAYS[j]) - curve(UNEVEN_DAYS[i]) + 0.05 * ((k * 7 + r) as f64).sin()
    });
    let weights = Array3::from_shape_fn(dphi.dim(), |(k, r, c)| 0.5 + ((k + r + c) % 3) as f64);
    let smoothness = TemporalSmoothness::new(0.0, UNEVEN_DAYS.to_vec()).unwrap();
    let smoothed =
        invert_stack_smoothed(a.view(), dphi.view(), Some(weights.view()), &smoothness).unwrap();
    let plain = invert_stack(a.view(), dphi.view(), Some(weights.view()));
    for (got, expected) in smoothed.iter().zip(plain.iter()) {
        assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
    }
    let gapped = get_incidence_matrix(&GAPPED_PAIRS);
    let gapped_dphi = linear_stack(&GAPPED_PAIRS, &UNEVEN_DAYS, &[0.02]);
    let unbridged =
        invert_stack_smoothed(gapped.view(), gapped_dphi.view(), None, &smoothness).unwrap();
    let plain_gapped = invert_stack(gapped.view(), gapped_dphi.view(), None);
    assert!(unbridged
        .iter()
        .zip(plain_gapped.iter())
        .all(|(got, expected)| got.to_bits() == expected.to_bits()));
}

#[test]
fn pixel_with_no_valid_interferogram_is_nan() {
    let a = get_incidence_matrix(&GAPPED_PAIRS);
    let dphi = Array3::from_elem((GAPPED_PAIRS.len(), 1, 1), f64::NAN);
    let smoothness = TemporalSmoothness::new(1.0, UNEVEN_DAYS.to_vec()).unwrap();
    let phase = invert_stack_smoothed(a.view(), dphi.view(), None, &smoothness).unwrap();
    assert!(phase.iter().all(|value| value.is_nan()));
}

#[test]
fn invalid_configuration_is_rejected() {
    assert_eq!(
        TemporalSmoothness::new(-1.0, vec![0.0, 1.0, 2.0]).unwrap_err(),
        TemporalSmoothnessError::InvalidGamma
    );
    assert_eq!(
        TemporalSmoothness::new(f64::NAN, vec![0.0, 1.0, 2.0]).unwrap_err(),
        TemporalSmoothnessError::InvalidGamma
    );
    assert_eq!(
        TemporalSmoothness::new(1.0, vec![0.0, 2.0, 2.0]).unwrap_err(),
        TemporalSmoothnessError::NonIncreasingTimes
    );
    let a = get_incidence_matrix(&GAPPED_PAIRS);
    let dphi = linear_stack(&GAPPED_PAIRS, &UNEVEN_DAYS, &[0.02]);
    let short = TemporalSmoothness::new(1.0, UNEVEN_DAYS[..6].to_vec()).unwrap();
    assert_eq!(
        invert_stack_smoothed(a.view(), dphi.view(), None, &short).unwrap_err(),
        TemporalSmoothnessError::DateCountMismatch
    );
}

//! Spatial phase coherence contract (issue #269; Heimpel, Hajnsek & Frey,
//! arXiv:2611.20125).
//!
//! Analytic fixtures, all closed-form:
//! - corrected SPC `Q = (N·|Σ ū_p u_q|²/N² − 1)/(N − 1)` is 1 for a constant
//!   relative phase, `1/3` for the relative phases `[0, π/2, 0, π/2]`, `−1/3`
//!   for `[0, π, 0, π]`, invariant to amplitude, and equal to the mean cosine of
//!   the interferometric phase differences over all pairs (Eq. 5) (1e-12);
//! - NSPC (Eq. 14) over a 3×3 image with one offset center and one invalid
//!   pixel follows from counting neighbors (1e-12);
//! - the PCI ring (Eq. 15) is the 24 nearest offsets beyond `ρ_min` in the
//!   normalized distance of Eq. 16, cut in point-symmetric pairs (exact);
//! - the PCI of a column-parity stack is `(14 + 10/√3)/24` in the interior, and
//!   an invalid ring pixel drops out of the mean (1e-12);
//! - the window scale of Eq. 17 and the `n_min`-nearest support follow from
//!   lattice-point counts (1e-12 / exact).

use std::collections::HashSet;
use std::f64::consts::{FRAC_PI_2, PI};

use dolphin_core::{Cf64, HalfWindow};
use dolphin_shp::{
    ans_window_scale, corrected_spatial_phase_coherence, minimum_window_scale, neighborhood_spc,
    pci_ring, phase_coherence_indicator, ring_spc, scaled_window_support, valid_pixels,
};
use ndarray::{Array1, Array2, Array3};

const TOL: f64 = 1e-12;

fn phasors(phases: &[f64], amplitude: f64) -> Array1<Cf64> {
    phases
        .iter()
        .map(|&phi| Cf64::from_polar(amplitude, phi))
        .collect()
}

/// `(N, rows, cols)` stack with `phase(n, row, col)` and unit amplitude.
fn stack(
    acquisitions: usize,
    rows: usize,
    cols: usize,
    phase: impl Fn(usize, usize, usize) -> f64,
) -> Array3<Cf64> {
    Array3::from_shape_fn((acquisitions, rows, cols), |(n, r, c)| {
        Cf64::from_polar(1.0, phase(n, r, c))
    })
}

fn quarter_pattern(n: usize) -> f64 {
    match n % 2 {
        0 => 0.0,
        _ => FRAC_PI_2,
    }
}

#[test]
fn corrected_spc_matches_closed_form() {
    let base = [0.3, -1.2, 2.0, 0.7];
    let shifted: Vec<f64> = base.iter().map(|b| b + 0.9).collect();
    let p = phasors(&base, 1.0);
    let q = phasors(&shifted, 3.7);
    let q_value = corrected_spatial_phase_coherence(p.view(), q.view()).unwrap();
    assert!((q_value - 1.0).abs() < TOL, "{q_value}");

    let quarter: Vec<f64> = base
        .iter()
        .enumerate()
        .map(|(n, b)| b + quarter_pattern(n))
        .collect();
    let q_value =
        corrected_spatial_phase_coherence(p.view(), phasors(&quarter, 0.2).view()).unwrap();
    assert!((q_value - 1.0 / 3.0).abs() < TOL, "{q_value}");

    let opposed: Vec<f64> = base
        .iter()
        .enumerate()
        .map(|(n, b)| b + PI * (n % 2) as f64)
        .collect();
    let q_value =
        corrected_spatial_phase_coherence(p.view(), phasors(&opposed, 1.0).view()).unwrap();
    assert!((q_value + 1.0 / 3.0).abs() < TOL, "{q_value}");
}

#[test]
fn corrected_spc_is_mean_interferometric_cosine() {
    let phase_p = [0.1, 2.3, -0.8, 1.7, -2.9, 0.4, 3.0];
    let phase_q = [1.4, -0.6, 0.9, 2.2, 0.0, -1.3, 0.5];
    let amplitude_p = [0.5, 2.0, 1.0, 7.0, 0.1, 3.0, 1.5];
    let p: Array1<Cf64> = phase_p
        .iter()
        .zip(&amplitude_p)
        .map(|(&phi, &a)| Cf64::from_polar(a, phi))
        .collect();
    let q = phasors(&phase_q, 2.5);
    let n = phase_p.len();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|s| (s + 1..n).map(move |t| (s, t)))
        .collect();
    let expected = pairs
        .iter()
        .map(|&(s, t)| ((phase_p[s] - phase_p[t]) - (phase_q[s] - phase_q[t])).cos())
        .sum::<f64>()
        / pairs.len() as f64;
    let q_value = corrected_spatial_phase_coherence(p.view(), q.view()).unwrap();
    assert!((q_value - expected).abs() < TOL, "{q_value} vs {expected}");
}

#[test]
fn corrected_spc_rejects_invalid_series() {
    let good = phasors(&[0.0, 1.0, 2.0], 1.0);
    let mut zero = good.clone();
    zero[1] = Cf64::new(0.0, 0.0);
    let mut nan = good.clone();
    nan[2] = Cf64::new(f64::NAN, 0.0);
    let single = phasors(&[0.0], 1.0);
    assert!(corrected_spatial_phase_coherence(good.view(), zero.view()).is_none());
    assert!(corrected_spatial_phase_coherence(nan.view(), good.view()).is_none());
    assert!(corrected_spatial_phase_coherence(single.view(), single.view()).is_none());
    let short = phasors(&[0.0, 1.0], 1.0);
    assert!(corrected_spatial_phase_coherence(good.view(), short.view()).is_none());
}

/// 3×3 image, N = 4: every pixel shares one phase history except the center,
/// which carries the extra relative phases `[0, π/2, 0, π/2]` (`Q = 1/3` with
/// every neighbor), and pixel (2, 2) has a zero sample.
fn offset_center_stack() -> Array3<Cf64> {
    let history = [0.4, -1.1, 2.5, 0.2];
    let mut slc = stack(4, 3, 3, |n, r, c| match (r, c) {
        (1, 1) => history[n] + quarter_pattern(n),
        _ => history[n],
    });
    slc[(2, 2, 2)] = Cf64::new(0.0, 0.0);
    slc
}

#[test]
fn valid_pixels_need_finite_nonzero_samples_in_every_acquisition() {
    let mut slc = offset_center_stack();
    slc[(0, 0, 1)] = Cf64::new(f64::INFINITY, 0.0);
    let valid = valid_pixels(slc.view());
    let expected = Array2::from_shape_fn((3, 3), |rc| rc != (2, 2) && rc != (0, 1));
    assert_eq!(valid, expected);
}

#[test]
fn neighborhood_spc_matches_neighbor_counts() {
    let nspc = neighborhood_spc(offset_center_stack().view());
    let root_third = (1.0_f64 / 3.0).sqrt();
    let expected = [
        ((1, 1), root_third),
        ((0, 0), (2.0 + root_third) / 3.0),
        ((0, 1), (4.0 + root_third) / 5.0),
        ((1, 2), (3.0 + root_third) / 4.0),
        ((2, 1), (3.0 + root_third) / 4.0),
        ((0, 2), (2.0 + root_third) / 3.0),
        ((2, 2), 0.0),
    ];
    expected
        .iter()
        .for_each(|&(rc, e)| assert!((nspc[rc] - e).abs() < TOL, "{rc:?}: {} vs {e}", nspc[rc]));
}

#[test]
fn neighborhood_spc_clips_negative_agreement() {
    let history = [0.0, 0.5, 1.0, 1.5];
    let slc = stack(4, 1, 2, |n, _, c| history[n] + PI * (c * (n % 2)) as f64);
    let nspc = neighborhood_spc(slc.view());
    assert!(nspc.iter().all(|&v| v == 0.0), "{nspc:?}");
}

fn offset_set(ring: &[(isize, isize)]) -> HashSet<(isize, isize)> {
    ring.iter().copied().collect()
}

fn square_offsets(max_squared: isize) -> HashSet<(isize, isize)> {
    (-4..=4_isize)
        .flat_map(|a| (-4..=4_isize).map(move |r| (a, r)))
        .filter(|&(a, r)| {
            a * a + r * r <= max_squared && (a.abs() > 1 || r.abs() > 1 || a.abs() + r.abs() == 2)
        })
        .collect()
}

#[test]
fn pci_ring_takes_the_24_nearest_uncorrelated_offsets() {
    // ρ(a, r) = ρ_az(|a|)·ρ_rg(|r|): the four lag-one axis offsets have
    // ρ = 0.5 ≥ 0.3, the diagonals 0.25 < 0.3, everything farther 0.
    let ring = pci_ring(&[1.0, 0.5], &[1.0, 0.5], 0.3, HalfWindow { y: 5, x: 5 }).unwrap();
    assert_eq!(ring.len(), 24);
    assert_eq!(offset_set(&ring), square_offsets(9));
}

#[test]
fn pci_ring_cuts_ties_in_point_symmetric_pairs() {
    // Core is the whole 3×3 box; squared distances 4 (4), 5 (8), 8 (4), 9 (4)
    // give 20 offsets, so 4 of the 8 at squared distance 10 complete the ring.
    let ring = pci_ring(&[1.0, 0.5], &[1.0, 0.5], 0.2, HalfWindow { y: 4, x: 4 }).unwrap();
    let set = offset_set(&ring);
    assert_eq!(ring.len(), 24);
    assert_eq!(set.len(), 24);
    assert!(set.iter().all(|&(a, r)| set.contains(&(-a, -r))), "{set:?}");
    assert!(set.iter().all(|&(a, r)| a.abs() > 1 || r.abs() > 1));
    let squared: Vec<isize> = ring.iter().map(|&(a, r)| a * a + r * r).collect();
    assert_eq!(squared.iter().filter(|&&d| d <= 9).count(), 20);
    assert_eq!(squared.iter().filter(|&&d| d == 10).count(), 4);
}

#[test]
fn pci_ring_follows_window_aspect() {
    // No speckle correlation beyond lag zero; semiaxes 0.5 × 12.5 make every
    // range offset up to 12 nearer than the first azimuth offset.
    let ring = pci_ring(&[1.0], &[1.0], 0.5, HalfWindow { y: 0, x: 12 }).unwrap();
    let expected: HashSet<(isize, isize)> =
        (1..=12_isize).flat_map(|r| [(0, r), (0, -r)]).collect();
    assert_eq!(offset_set(&ring), expected);
}

#[test]
fn pci_ring_rejects_invalid_correlation() {
    let half = HalfWindow { y: 3, x: 3 };
    assert!(pci_ring(&[], &[1.0], 0.1, half).is_err());
    assert!(pci_ring(&[1.0, f64::NAN], &[1.0], 0.1, half).is_err());
    assert!(pci_ring(&[1.0], &[1.0], 0.0, half).is_err());
    assert!(pci_ring(&[1.0], &[1.0], 1.5, half).is_err());
}

/// Even columns carry one phase history, odd columns add `[0, π/2, 0, π/2]`.
fn column_parity_stack(rows: usize, cols: usize) -> Array3<Cf64> {
    let history = [1.0, -0.3, 2.2, -2.7];
    stack(4, rows, cols, |n, _, c| {
        history[n] + quarter_pattern(n) * (c % 2) as f64
    })
}

#[test]
fn phase_coherence_indicator_matches_ring_parity_count() {
    let ring = pci_ring(&[1.0, 0.5], &[1.0, 0.5], 0.3, HalfWindow { y: 5, x: 5 }).unwrap();
    let slc = column_parity_stack(16, 16);
    // 10 of the 24 ring offsets have an odd range lag.
    let expected = (14.0 + 10.0 * (1.0_f64 / 3.0).sqrt()) / 24.0;
    let raw = ring_spc(slc.view(), &ring);
    let pci = phase_coherence_indicator(slc.view(), &ring);
    (3..13).for_each(|r| {
        (3..13).for_each(|c| assert!((raw[(r, c)] - expected).abs() < TOL, "{}", raw[(r, c)]));
    });
    (5..11).for_each(|r| {
        (5..11).for_each(|c| assert!((pci[(r, c)] - expected).abs() < TOL, "{}", pci[(r, c)]));
    });
}

#[test]
fn phase_coherence_indicator_skips_invalid_pixels() {
    let ring = pci_ring(&[1.0, 0.5], &[1.0, 0.5], 0.3, HalfWindow { y: 5, x: 5 }).unwrap();
    let mut slc = column_parity_stack(16, 16);
    slc[(1, 8, 11)] = Cf64::new(0.0, 0.0);
    let raw = ring_spc(slc.view(), &ring);
    assert!(
        raw[(8, 11)].is_nan(),
        "an invalid pixel has no ring estimate"
    );
    // (8, 8) loses its ring member at lag (0, 3), an odd-lag √(1/3) term.
    let expected = (14.0 + 9.0 * (1.0_f64 / 3.0).sqrt()) / 23.0;
    assert!((raw[(8, 8)] - expected).abs() < TOL, "{}", raw[(8, 8)]);
    let pci = phase_coherence_indicator(slc.view(), &ring);
    let window: Vec<f64> = (6..11)
        .flat_map(|r| (9..14).map(move |c| (r, c)))
        .filter(|&rc| rc != (8, 11))
        .map(|rc| raw[rc])
        .collect();
    let mean = window.iter().sum::<f64>() / window.len() as f64;
    assert!(
        (pci[(8, 11)] - mean).abs() < TOL,
        "{} vs {mean}",
        pci[(8, 11)]
    );
}

#[test]
fn ans_window_scale_is_linear_between_null_quantile_and_one() {
    let (eta0, tau_min) = (0.066, 0.4);
    let scale = |eta| ans_window_scale(eta, eta0, tau_min).unwrap();
    assert!((scale(eta0) - 1.0).abs() < TOL);
    assert!((scale(0.01) - 1.0).abs() < TOL);
    assert!(
        (scale(f64::NAN) - 1.0).abs() < TOL,
        "no PCI keeps the full window"
    );
    assert!((scale(1.0) - tau_min).abs() < TOL);
    assert!((scale(0.5 * (1.0 + eta0)) - 0.5 * (1.0 + tau_min)).abs() < TOL);
    assert!(ans_window_scale(0.5, 1.0, tau_min).is_err());
    assert!(ans_window_scale(0.5, eta0, -0.1).is_err());
    assert!(ans_window_scale(0.5, eta0, 1.5).is_err());
}

#[test]
fn minimum_window_scale_is_distance_of_n_min_th_nearest_pixel() {
    // Semiaxes 5.5: the window holds the 97 offsets with a² + r² ≤ 30.25.
    let half = HalfWindow { y: 5, x: 5 };
    let at = |n| minimum_window_scale(half, n).unwrap();
    assert_eq!(at(1), 0.0);
    assert!((at(2) - 1.0 / 5.5).abs() < TOL);
    assert!((at(5) - 1.0 / 5.5).abs() < TOL);
    assert!((at(81) - 5.0 / 5.5).abs() < TOL);
    assert!((at(97) - 29.0_f64.sqrt() / 5.5).abs() < TOL);
    assert!(minimum_window_scale(half, 98).is_err());
    assert!(minimum_window_scale(half, 0).is_err());
}

#[test]
fn scaled_window_support_keeps_scale_ellipse() {
    let eligible = Array2::from_elem((11, 11), true);
    let support = scaled_window_support(eligible.view(), 3.0 / 5.5, 5).unwrap();
    let expected = Array2::from_shape_fn((11, 11), |(r, c)| {
        let (a, b) = (r as isize - 5, c as isize - 5);
        a * a + b * b <= 9
    });
    assert_eq!(support, expected);
    assert_eq!(support.iter().filter(|&&s| s).count(), 29);
    let full = scaled_window_support(eligible.view(), 1.0, 5).unwrap();
    assert_eq!(
        full.iter().filter(|&&s| s).count(),
        97,
        "τ = 1 is the inscribed ellipse"
    );
}

#[test]
fn scaled_window_support_extends_to_n_min_eligible_pixels() {
    // The 3×3 core around the center is ineligible, so the τ ellipse holds only
    // the center and the support grows to the n_min nearest eligible pixels,
    // with ties at the cut all kept.
    let eligible = Array2::from_shape_fn((11, 11), |(r, c)| {
        (r, c) == (5, 5) || r.abs_diff(5) > 1 || c.abs_diff(5) > 1
    });
    let count = |n_min| {
        scaled_window_support(eligible.view(), 1.0 / 5.5, n_min)
            .unwrap()
            .iter()
            .filter(|&&s| s)
            .count()
    };
    assert_eq!(count(5), 5);
    assert_eq!(count(6), 13);
    let support = scaled_window_support(eligible.view(), 1.0 / 5.5, 5).unwrap();
    assert!([(5, 5), (3, 5), (7, 5), (5, 3), (5, 7)]
        .iter()
        .all(|&rc| support[rc]));
    assert!(scaled_window_support(Array2::from_elem((4, 5), true).view(), 1.0, 5).is_err());
    assert!(scaled_window_support(eligible.view(), f64::NAN, 5).is_err());
}

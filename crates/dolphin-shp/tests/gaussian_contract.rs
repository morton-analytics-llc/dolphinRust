//! Gaussian-weighted multilook contract (issue #177; dolphin v0.42.8 PR #734).
//!
//! Analytic fixtures, all closed-form:
//! - the window is `exp(-r²/2σr²)·exp(-c²/2σc²)` with `σ = half/2` (`0.5` for a
//!   zero half-width), center zeroed, normalised to sum 1 (1e-15);
//! - Kish's effective number of looks `(Σw)²/Σw²` is the neighbor count for
//!   0/1 weights and `1/(4a² + 4b²)` for the `3x3` Gaussian window (1e-12);
//! - weighted coherence `Σw z_i z_j* / √(Σw|z_i|² Σw|z_j|²)` reduces to the
//!   unmasked / boolean-masked direct kernel for 0/1 weights, and to `-4a` for
//!   a `±1` phase pattern under the `3x3` Gaussian window (1e-12).

use dolphin_core::{Cf64, HalfWindow, Strides};
use dolphin_phaselink::covariance::{
    estimate_stack_covariance_direct, estimate_stack_covariance_weighted,
};
use dolphin_shp::{effective_number_of_looks, gaussian_weights};
use ndarray::{s, Array2, Array3, Array4};

const HALF1: HalfWindow = HalfWindow { y: 1, x: 1 };
const S1: Strides = Strides { y: 1, x: 1 };

/// Normalised corner (`a`) and edge (`b`) weights of the `3x3` window, `σ = 0.5`.
fn corner_and_edge() -> (f64, f64) {
    let g = (-2.0_f64).exp();
    let total = 4.0 * g * g + 4.0 * g;
    (g * g / total, g / total)
}

#[test]
fn gaussian_window_matches_closed_form() {
    let (a, b) = corner_and_edge();
    let expected = Array2::from_shape_vec((3, 3), vec![a, b, a, b, 0.0, b, a, b, a]).unwrap();
    let weights = gaussian_weights(HALF1);
    assert_eq!(weights.dim(), (3, 3));
    weights
        .iter()
        .zip(&expected)
        .for_each(|(w, e)| assert!((w - e).abs() < 1e-15, "{w} vs {e}"));
}

#[test]
fn gaussian_window_is_normalised_symmetric_and_excludes_center() {
    let half = HalfWindow { y: 3, x: 5 };
    let weights = gaussian_weights(half);
    assert_eq!(weights.dim(), (7, 11));
    assert!((weights.sum() - 1.0).abs() < 1e-15);
    assert_eq!(weights[(3, 5)], 0.0, "center pixel is not its own neighbor");
    assert!(weights.iter().all(|&w| w > 0.0 || w == weights[(3, 5)]));
    let flipped = weights.slice(s![..;-1, ..;-1]);
    weights
        .iter()
        .zip(flipped.iter())
        .for_each(|(w, f)| assert!((w - f).abs() < 1e-15));
    // σ_col = 5/2: weight ratio between column offsets 0 and 5 on the center row's
    // neighbor row is exp(25 / (2·6.25)) = e².
    let ratio = weights[(2, 5)] / weights[(2, 10)];
    assert!((ratio - 2.0_f64.exp()).abs() < 1e-12, "{ratio}");
}

#[test]
fn gaussian_window_zero_half_width_uses_half_pixel_sigma() {
    // half.y = 0 → σ_row = 0.5 (dolphin's fallback); a 1x3 window [g, 0, g].
    let weights = gaussian_weights(HalfWindow { y: 0, x: 1 });
    assert_eq!(weights.dim(), (1, 3));
    [0.5, 0.0, 0.5]
        .iter()
        .zip(&weights)
        .for_each(|(e, w)| assert!((w - e).abs() < 1e-15));
}

#[test]
fn kish_looks_equal_the_count_for_boolean_weights() {
    let mask = Array2::from_shape_fn((5, 5), |(r, c)| (r + c) % 3 != 0);
    let count = mask.iter().filter(|&&keep| keep).count() as f64;
    let looks = effective_number_of_looks(mask.mapv(f64::from).view()).unwrap();
    assert!((looks - count).abs() < 1e-12, "{looks} vs {count}");
}

#[test]
fn kish_looks_of_the_gaussian_window_match_closed_form() {
    let (a, b) = corner_and_edge();
    let expected = 1.0 / (4.0 * a * a + 4.0 * b * b);
    let looks = effective_number_of_looks(gaussian_weights(HALF1).view()).unwrap();
    assert!((looks - expected).abs() < 1e-12, "{looks} vs {expected}");
    // Scale-invariant, and fewer than the 8 neighbors it spreads over.
    let scaled =
        effective_number_of_looks(gaussian_weights(HALF1).mapv(|w| 7.0 * w).view()).unwrap();
    assert!((scaled - looks).abs() < 1e-12);
    assert!(looks < 8.0);
}

#[test]
fn kish_looks_reject_invalid_weights() {
    assert!(effective_number_of_looks(Array2::<f64>::zeros((3, 3)).view()).is_err());
    let negative = Array2::from_shape_vec((1, 2), vec![1.0, -0.5]).unwrap();
    assert!(effective_number_of_looks(negative.view()).is_err());
    let nan = Array2::from_shape_vec((1, 2), vec![1.0, f64::NAN]).unwrap();
    assert!(effective_number_of_looks(nan.view()).is_err());
}

/// A deterministic `(nslc, rows, cols)` complex stack with distinct samples.
fn stack(nslc: usize, rows: usize, cols: usize) -> Array3<Cf64> {
    Array3::from_shape_fn((nslc, rows, cols), |(k, r, c)| {
        let phase = 0.37 * (k * 7 + r * 3 + c) as f64 + 0.11 * (k * r * c) as f64;
        Cf64::from_polar(1.0 + 0.1 * ((k + r + 2 * c) % 5) as f64, phase)
    })
}

fn assert_close(left: &Array4<Cf64>, right: &Array4<Cf64>) {
    assert_eq!(left.dim(), right.dim());
    left.iter()
        .zip(right)
        .for_each(|(l, r)| assert!((l - r).norm() < 1e-12, "{l} vs {r}"));
}

#[test]
fn unit_weights_reproduce_the_unmasked_direct_kernel() {
    let slcs = stack(4, 6, 7);
    let ones = Array2::from_elem((3, 3), 1.0);
    let weighted = estimate_stack_covariance_weighted(slcs.view(), HALF1, S1, ones.view()).unwrap();
    let direct = estimate_stack_covariance_direct(slcs.view(), HALF1, S1, None).unwrap();
    assert_close(&weighted, &direct);
}

#[test]
fn zero_one_weights_reproduce_the_boolean_masked_kernel() {
    let slcs = stack(4, 6, 7);
    let strides = Strides { y: 2, x: 3 };
    let flags = Array2::from_shape_fn((3, 3), |(r, c)| (r * 3 + c) % 2 == 0);
    let (out_rows, out_cols) = strides.out_shape((6, 7));
    let mask = Array4::from_shape_fn((out_rows, out_cols, 3, 3), |(_, _, r, c)| flags[(r, c)]);
    let weighted = estimate_stack_covariance_weighted(
        slcs.view(),
        HALF1,
        strides,
        flags.mapv(f64::from).view(),
    )
    .unwrap();
    let masked =
        estimate_stack_covariance_direct(slcs.view(), HALF1, strides, Some(mask.view())).unwrap();
    assert_close(&weighted, &masked);
}

#[test]
fn gaussian_weighted_coherence_matches_closed_form() {
    // z₁ ≡ 1; z₂ = +1 on the center row, −1 elsewhere. With the center pixel's
    // weight zero, C₁₂ = Σw·conj(z₂) = 2b − (4a + 2b) = −4a. The unweighted box
    // would give (3 − 6)/9 = −1/3.
    let (a, _) = corner_and_edge();
    let slcs = Array3::from_shape_fn((2, 3, 3), |(k, r, _)| match (k, r) {
        (0, _) | (1, 1) => Cf64::new(1.0, 0.0),
        _ => Cf64::new(-1.0, 0.0),
    });
    let weights = gaussian_weights(HALF1);
    let coherence =
        estimate_stack_covariance_weighted(slcs.view(), HALF1, S1, weights.view()).unwrap();
    let c12 = coherence[(1, 1, 0, 1)];
    assert!((c12 - Cf64::new(-4.0 * a, 0.0)).norm() < 1e-12, "{c12}");
    assert!((coherence[(1, 1, 0, 0)] - Cf64::new(1.0, 0.0)).norm() < 1e-12);
    assert!((coherence[(1, 1, 1, 0)] - c12.conj()).norm() < 1e-12);
}

#[test]
fn weighted_covariance_rejects_invalid_weights() {
    let slcs = stack(2, 5, 5);
    let wrong_shape = Array2::from_elem((3, 5), 1.0);
    assert!(
        estimate_stack_covariance_weighted(slcs.view(), HALF1, S1, wrong_shape.view()).is_err()
    );
    let negative = Array2::from_shape_fn((3, 3), |(r, _)| if r == 0 { -1.0 } else { 1.0 });
    assert!(estimate_stack_covariance_weighted(slcs.view(), HALF1, S1, negative.view()).is_err());
    let zero_stride = Strides { y: 0, x: 1 };
    let ones = Array2::from_elem((3, 3), 1.0);
    assert!(
        estimate_stack_covariance_weighted(slcs.view(), HALF1, zero_stride, ones.view()).is_err()
    );
}

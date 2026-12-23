//! StaMPS-style PS refinement contracts (issue #148; Hooper et al. 2004, 2007).
//!
//! Analytic: on a stack whose deformation/atmosphere phase is common to every
//! pixel, the leave-one-out spatial filter recovers it exactly, so phase-stable
//! candidates reach `γ = 1` (≤ 1e-9) whatever the common phase does, while an
//! amplitude-stable pixel whose residual phase is a full 11-date cycle reaches
//! `γ = 0` (≤ 1e-9). A pixel rejected by dolphin's single-pass `D_A < 0.25` but
//! phase-stable is kept from the relaxed `D_A < 0.4` candidate set. Proximity
//! weeding is greedy best-first suppression: no two kept PS lie within the
//! radius, and every dropped PS has a kept neighbour at least as coherent.

use dolphin_core::Cf64;
use dolphin_ps::{calc_ps, select_ps_stamps, weed_by_proximity, PsError, StampsOptions};
use ndarray::{Array2, Array3};
use std::f64::consts::TAU;

const NSLC: usize = 12;
const SIZE: usize = 9;
const IMPOSTORS: [(usize, usize); 2] = [(2, 2), (6, 6)];
const RELAXED: (usize, usize) = (4, 4);
const CLUTTER: (usize, usize) = (0, 8);
const NODATA: (usize, usize) = (8, 0);
const TOLERANCE: f64 = 1e-9;

/// Deformation + atmosphere phase shared by every pixel, far from small.
fn common_phase(t: usize) -> f64 {
    let t = t as f64;
    2.7 * (1.3 * t).sin() + 0.4 * t * t
}

/// Amplitude alternating `1 ± dispersion`, so `D_A` equals `dispersion` exactly.
fn amplitude(t: usize, dispersion: f64) -> f64 {
    1.0 + dispersion * if t.is_multiple_of(2) { 1.0 } else { -1.0 }
}

/// Residual phase of an impostor: three full cycles over dates 1..=11, so its
/// unit phasors sum to zero over the 11 interferograms against date 0.
fn impostor_phase(t: usize) -> f64 {
    TAU * 3.0 * t as f64 / 11.0
}

fn pixel(t: usize, r: usize, c: usize) -> Cf64 {
    let scatterer = 0.37 * (r * SIZE + c) as f64;
    let phase = common_phase(t) + scatterer;
    match (r, c) {
        rc if IMPOSTORS.contains(&rc) => {
            Cf64::from_polar(amplitude(t, 0.05), phase + impostor_phase(t))
        }
        rc if rc == RELAXED => Cf64::from_polar(amplitude(t, 0.3), phase),
        rc if rc == CLUTTER => Cf64::from_polar(amplitude(t, 0.8), 1.9 * (t * t) as f64),
        rc if rc == NODATA && t == 5 => Cf64::new(f64::NAN, f64::NAN),
        _ => Cf64::from_polar(amplitude(t, 0.05), phase),
    }
}

fn scene() -> Array3<Cf64> {
    Array3::from_shape_fn((NSLC, SIZE, SIZE), |(t, r, c)| pixel(t, r, c))
}

fn options() -> StampsOptions {
    StampsOptions {
        filter_half_window: 2,
        weed_radius: 0,
        ..StampsOptions::with_coherence_threshold(0.5)
    }
}

#[test]
fn defaults_follow_stamps() {
    let options = StampsOptions::with_coherence_threshold(0.5);
    assert_eq!(options.candidate_dispersion_threshold, 0.4);
    assert_eq!(options.convergence_tolerance, 0.005);
    assert_eq!(options.weed_radius, 1);
    assert_eq!(options.reference_idx, 0);
    assert_eq!(options.coherence_threshold, 0.5);
}

#[test]
fn common_phase_is_removed_and_stable_candidates_reach_unit_coherence() {
    let result = select_ps_stamps(scene().view(), &options()).unwrap();
    assert!(result.converged, "iterations {}", result.iterations);
    assert!(result.iterations <= options().max_iterations);
    let stable = result
        .candidates
        .indexed_iter()
        .filter(|(rc, &is_candidate)| is_candidate && !IMPOSTORS.contains(rc))
        .map(|(rc, _)| result.temporal_coherence[rc]);
    let worst = stable.fold(f64::INFINITY, f64::min);
    assert!((1.0 - worst).abs() <= TOLERANCE, "worst stable γ = {worst}");
}

#[test]
fn amplitude_stable_phase_unstable_impostor_is_rejected() {
    let scene = scene();
    let single_pass = calc_ps(scene.mapv(|z| z.norm()).view(), 0.25, NSLC);
    let result = select_ps_stamps(scene.view(), &options()).unwrap();
    for rc in IMPOSTORS {
        assert_eq!(single_pass.ps[rc], 1, "D_A alone admits the impostor");
        assert!(result.candidates[rc]);
        let gamma = result.temporal_coherence[rc];
        assert!(gamma.abs() <= TOLERANCE, "impostor γ = {gamma}");
        assert_eq!(result.ps[rc], 0);
    }
}

#[test]
fn relaxed_candidate_with_stable_phase_is_kept() {
    let scene = scene();
    let single_pass = calc_ps(scene.mapv(|z| z.norm()).view(), 0.25, NSLC);
    let result = select_ps_stamps(scene.view(), &options()).unwrap();
    assert_eq!(single_pass.ps[RELAXED], 0, "D_A = 0.3 fails the 0.25 pass");
    assert!((f64::from(result.amp_dispersion[RELAXED]) - 0.3).abs() < 1e-6);
    assert!(result.candidates[RELAXED]);
    assert_eq!(result.ps[RELAXED], 1);
}

#[test]
fn clutter_and_nodata_are_classified_like_calc_ps() {
    let result = select_ps_stamps(scene().view(), &options()).unwrap();
    assert!(!result.candidates[CLUTTER]);
    assert!(result.temporal_coherence[CLUTTER].is_nan());
    assert_eq!(result.ps[CLUTTER], 0);
    assert!(!result.candidates[NODATA]);
    assert_eq!(result.ps[NODATA], 255);
    let expected_ps = SIZE * SIZE - IMPOSTORS.len() - 2;
    assert_eq!(result.ps.iter().filter(|&&v| v == 1).count(), expected_ps);
}

#[test]
fn weeding_keeps_the_most_coherent_of_adjacent_ps() {
    let selected =
        Array2::from_shape_vec((1, 6), vec![true, true, true, false, true, true]).unwrap();
    let coherence = Array2::from_shape_vec((1, 6), vec![0.9, 0.8, 0.95, 0.1, 0.7, 0.75]).unwrap();
    let kept = weed_by_proximity(selected.view(), coherence.view(), 1);
    let expected =
        Array2::from_shape_vec((1, 6), vec![true, false, true, false, false, true]).unwrap();
    assert_eq!(kept, expected);
}

#[test]
fn weeding_breaks_ties_by_raster_order_and_radius_zero_is_identity() {
    let selected = Array2::from_elem((5, 5), true);
    let coherence = Array2::from_elem((5, 5), 1.0);
    let kept = weed_by_proximity(selected.view(), coherence.view(), 1);
    let expected =
        Array2::from_shape_fn((5, 5), |(r, c)| r.is_multiple_of(2) && c.is_multiple_of(2));
    assert_eq!(kept, expected);
    let unweeded = weed_by_proximity(selected.view(), coherence.view(), 0);
    assert_eq!(unweeded, selected);
}

#[test]
fn weeded_set_is_separated_and_every_drop_has_a_better_kept_neighbour() {
    let selected = Array2::from_shape_fn((12, 12), |(r, c)| (r * 7 + c * 3) % 5 != 0);
    let coherence =
        Array2::from_shape_fn((12, 12), |(r, c)| ((r * 31 + c * 17) % 23) as f64 / 23.0);
    let radius = 2;
    let kept = weed_by_proximity(selected.view(), coherence.view(), radius);
    let within =
        |a: (usize, usize), b: (usize, usize)| a.0.abs_diff(b.0).max(a.1.abs_diff(b.1)) <= radius;
    let kept_list: Vec<_> = kept
        .indexed_iter()
        .filter(|(_, &k)| k)
        .map(|(rc, _)| rc)
        .collect();
    for &a in &kept_list {
        assert!(selected[a]);
        assert!(
            kept_list.iter().all(|&b| a == b || !within(a, b)),
            "{a:?} too close"
        );
    }
    let dropped = selected.indexed_iter().filter(|(rc, &s)| s && !kept[*rc]);
    for (a, _) in dropped {
        let covered = kept_list
            .iter()
            .any(|&b| within(a, b) && coherence[b] >= coherence[a]);
        assert!(covered, "{a:?} dropped without a better kept neighbour");
    }
}

#[test]
fn end_to_end_weeding_thins_adjacent_ps() {
    let stack = Array3::from_shape_fn((NSLC, 5, 5), |(t, r, c)| {
        Cf64::from_polar(amplitude(t, 0.05), common_phase(t) + 0.2 * (r + c) as f64)
    });
    let options = StampsOptions {
        filter_half_window: 2,
        ..StampsOptions::with_coherence_threshold(0.5)
    };
    let unweeded_options = StampsOptions {
        weed_radius: 0,
        ..options
    };
    let unweeded = select_ps_stamps(stack.view(), &unweeded_options).unwrap();
    assert!(unweeded.ps.iter().all(|&v| v == 1), "every pixel passes γ");
    // All γ equal 1 to rounding, so which pixels survive follows rounding;
    // the contract is that the pipeline weeds exactly as `weed_by_proximity`.
    let result = select_ps_stamps(stack.view(), &options).unwrap();
    let selected = unweeded.ps.mapv(|v| v == 1);
    let expected = weed_by_proximity(selected.view(), result.temporal_coherence.view(), 1);
    assert_eq!(result.ps, expected.mapv(u8::from));
    let kept = expected.iter().filter(|&&k| k).count();
    assert!(
        (4..=9).contains(&kept),
        "a maximal 1-separated set in 5x5 has 4..=9 points, got {kept}"
    );
}

#[test]
fn invalid_options_are_refused() {
    let stack = scene();
    let bad = [
        StampsOptions {
            candidate_dispersion_threshold: 0.0,
            ..options()
        },
        StampsOptions {
            coherence_threshold: f64::NAN,
            ..options()
        },
        StampsOptions {
            filter_half_window: 0,
            ..options()
        },
        StampsOptions {
            max_iterations: 0,
            ..options()
        },
        StampsOptions {
            reference_idx: NSLC,
            ..options()
        },
    ];
    for option in bad {
        assert!(matches!(
            select_ps_stamps(stack.view(), &option),
            Err(PsError::InvalidOption(_))
        ));
    }
}

//! #232: persistent-scatterer selection and fill in the sequential pipeline.
//!
//! - a stable pixel (D_A ≈ 0.05) is PS and gets temporal coherence 1; a
//!   speckle-like one (D_A ≈ 0.40) is not;
//! - PS are selected once over the whole series (dolphin
//!   `workflows/wrapped_phase.py:run`). An NRT update whose new dates leave the
//!   selection unchanged equals a full rerun exactly on phase, temporal
//!   coherence, PS, D_A and mean; one whose new dates change it reports
//!   `PsSetChanged`, because every sealed ministack was linked with the old set;
//! - `ps: None` is exactly the plain estimator. Covariance capture takes no
//!   PS options; config validation refuses PS with capture (#233).

use dolphin_core::config::{CompressedSlcPlan, ComputeBackend, ShpMethod};
use dolphin_core::{Cf64, HalfWindow, Strides};
use dolphin_phaselink::ComputeEngine;
use dolphin_workflows::{
    run_sequential, run_sequential_resumable_with_ps, update_sequential_with_ps, PsSelection,
    SequentialConfig, SequentialOutput, SequentialState, SequentialUpdate,
};
use ndarray::{s, Array3};

const STABLE: (usize, usize) = (3, 3);
const BRIGHT_SPECKLE: (usize, usize) = (6, 6);

/// Uniform in [-1, 1) from a fixed integer hash.
fn noise(seed: usize) -> f64 {
    let x = (seed as u64)
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((x >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
}

/// Decorrelating background with two planted scatterers: `STABLE` (amplitude
/// 10 ± 5%·√3, so D_A ≈ 0.05) and `BRIGHT_SPECKLE` (D_A ≈ 0.40), both with
/// their own phase history.
fn stack(nslc: usize) -> Array3<Cf64> {
    Array3::from_shape_fn((nslc, 10, 10), |(t, r, c)| {
        let seed = t * 1009 + r * 101 + c;
        let phase = 3.0 * noise(seed * 7 + 3);
        let (amp, phase) = match (r, c) {
            STABLE => (10.0 * (1.0 + 0.0866 * noise(seed)), 0.4 * t as f64),
            BRIGHT_SPECKLE => (10.0 * (1.0 + 0.69 * noise(seed)), -0.3 * t as f64),
            _ => (1.0 + 0.6 * noise(seed), phase),
        };
        Cf64::from_polar(amp, phase)
    })
}

fn cfg() -> SequentialConfig {
    SequentialConfig {
        ministack_size: 5,
        max_num_compressed: 10,
        half_window: HalfWindow { y: 1, x: 1 },
        strides: Strides { y: 1, x: 1 },
        use_evd: false,
        beta: 0.0,
        zero_correlation_threshold: 0.0,
        output_reference_idx: 0,
        compressed_slc_plan: CompressedSlcPlan::AlwaysFirst,
        compute_crlb: false,
        compute_closure_phase: false,
        compute_average_coherence: false,
        shp_method: ShpMethod::Rect,
        shp_alpha: 0.001,
        nodata_border: None,
    }
}

fn run(
    data: ndarray::ArrayView3<Cf64>,
    ps: Option<PsSelection>,
) -> (SequentialOutput, SequentialState) {
    run_sequential_resumable_with_ps(data, None, &cfg(), ps, &cpu()).unwrap()
}

const PS: PsSelection = PsSelection {
    amp_dispersion_threshold: 0.25,
    mask_input_ps: false,
};

fn cpu() -> ComputeEngine {
    ComputeEngine::new(ComputeBackend::Cpu)
}

#[test]
fn a_stable_pixel_is_ps_with_unit_coherence_and_speckle_is_not() {
    for mask_input_ps in [false, true] {
        let selection = PsSelection {
            mask_input_ps,
            ..PS
        };
        let (out, _) = run(stack(20).view(), Some(selection));
        let ps = out.ps.as_ref().unwrap();
        assert_eq!(ps.ps[STABLE], 1);
        assert_eq!(ps.ps[BRIGHT_SPECKLE], 0);
        assert!((f64::from(ps.amp_dispersion[STABLE]) - 0.05).abs() < 0.02);
        assert!((f64::from(ps.amp_dispersion[BRIGHT_SPECKLE]) - 0.40).abs() < 0.08);
        assert_eq!(out.temporal_coherence[STABLE], 1.0);
        assert!(out.temporal_coherence[BRIGHT_SPECKLE] < 1.0);
        // The PS cell carries its own phase history, referenced to date 0.
        for t in 0..20 {
            let want = Cf64::from_polar(1.0, 0.4 * t as f64);
            assert!((out.cpx_phase[(t, STABLE.0, STABLE.1)] - want).norm() < 1e-9);
        }
    }
}

#[test]
fn nrt_update_equals_a_full_rerun_with_ps() {
    let data = stack(23);
    let (full, _) = run(data.view(), Some(PS));
    // Split inside a ministack so the update reruns an open one.
    let (_, state) = run(data.slice(s![..12, .., ..]), Some(PS));
    let update = update_sequential_with_ps(
        &state,
        data.slice(s![12.., .., ..]),
        None,
        &cfg(),
        Some(PS),
        &cpu(),
    )
    .unwrap();
    let SequentialUpdate::Updated(result) = update else {
        panic!("a stationary stack keeps its PS set");
    };
    let (inc, _) = *result;
    assert_eq!(inc.cpx_phase, full.cpx_phase);
    assert_eq!(inc.temporal_coherence, full.temporal_coherence);
    let (a, b) = (inc.ps.unwrap(), full.ps.unwrap());
    assert_eq!(a.ps, b.ps);
    assert_eq!(a.amp_dispersion, b.amp_dispersion);
    assert_eq!(a.amp_mean, b.amp_mean);
}

/// `STABLE` turns to speckle from date 12 on, so the dates after the split
/// drop it from the whole-series PS set.
#[test]
fn an_update_whose_dates_change_the_ps_set_asks_for_a_rerun() {
    let mut data = stack(23);
    for t in 12..23 {
        let z = data[(t, STABLE.0, STABLE.1)];
        let amp = 10.0 * (1.0 + 0.9 * noise(t * 31 + 5));
        data[(t, STABLE.0, STABLE.1)] = Cf64::from_polar(amp, z.arg());
    }
    let (prefix, state) = run(data.slice(s![..12, .., ..]), Some(PS));
    let (full, _) = run(data.view(), Some(PS));
    assert_eq!(prefix.ps.as_ref().unwrap().ps[STABLE], 1);
    assert_eq!(full.ps.as_ref().unwrap().ps[STABLE], 0);
    // The sealed ministacks were linked with the old set, so reusing them would
    // not equal the full rerun.
    assert_ne!(
        prefix.cpx_phase.slice(s![..10, STABLE.0, STABLE.1]),
        full.cpx_phase.slice(s![..10, STABLE.0, STABLE.1])
    );
    let update = update_sequential_with_ps(
        &state,
        data.slice(s![12.., .., ..]),
        None,
        &cfg(),
        Some(PS),
        &cpu(),
    )
    .unwrap();
    assert!(matches!(update, SequentialUpdate::PsSetChanged));
}

#[test]
fn an_update_refuses_different_ps_options() {
    let data = stack(12);
    let (_, state) = run(data.slice(s![..7, .., ..]), Some(PS));
    let tail = data.slice(s![7.., .., ..]);
    let error = update_sequential_with_ps(&state, tail, None, &cfg(), None, &cpu())
        .err()
        .unwrap();
    assert!(error.contains("ps_options"), "{error}");
}

#[test]
fn ps_off_is_the_plain_estimator_and_ps_changes_ps_cells() {
    let data = stack(20);
    let plain = run_sequential(data.view(), &cfg(), &cpu()).unwrap();
    let (off, _) = run(data.view(), None);
    let (on, _) = run(data.view(), Some(PS));
    assert!(off.ps.is_none());
    assert_eq!(off.cpx_phase, plain.cpx_phase);
    assert_eq!(off.temporal_coherence, plain.temporal_coherence);
    assert_ne!(
        off.temporal_coherence[STABLE],
        on.temporal_coherence[STABLE]
    );
}

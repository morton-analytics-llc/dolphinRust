//! Phase-5 sequential-loop contract test (oracle).
//!
//! The end-to-end per-date linked phase and the carried compressed SLCs from
//! the Rust sequential estimator must match dolphin v0.35.0's primitive-based
//! sequential run (run_phase_linking + compress per ministack, MiniStackPlanner
//! carry-forward). Skips when fixtures are absent.

use std::path::{Path, PathBuf};

use dolphin_core::config::{CompressedSlcPlan, ComputeBackend, ShpMethod};
use dolphin_core::{Cf32, Cf64, HalfWindow, Strides};
use dolphin_phaselink::ComputeEngine;
use dolphin_workflows::{run_sequential, SequentialConfig};
use ndarray::{Array2, Array3};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures")
}

fn to_c64<D: ndarray::Dimension>(a: ndarray::Array<Cf32, D>) -> ndarray::Array<Cf64, D> {
    a.mapv(|z| Cf64::new(z.re as f64, z.im as f64))
}

/// `|⟨a, b⟩|` normalized — global-phase-invariant eigenvector similarity.
fn cos_sim(a: &[Cf64], b: &[Cf64]) -> f64 {
    let inner: Cf64 = a.iter().zip(b).map(|(x, y)| x * y.conj()).sum();
    let na = a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let nb = b.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    inner.norm() / (na * nb)
}

#[test]
fn sequential_phase_history_matches_oracle() {
    let dir = fixtures();
    if !dir.join("sequential_phase.npy").exists() {
        eprintln!("skipping sequential oracle: no fixtures");
        return;
    }
    let stack = to_c64(
        ndarray_npy::read_npy::<_, Array3<Cf32>>(dir.join("sequential_slc_stack.npy")).unwrap(),
    );
    let phase_o =
        to_c64(ndarray_npy::read_npy::<_, Array3<Cf32>>(dir.join("sequential_phase.npy")).unwrap());
    let comp_o = to_c64(
        ndarray_npy::read_npy::<_, Array3<Cf32>>(dir.join("sequential_compressed.npy")).unwrap(),
    );

    let cfg = SequentialConfig {
        ministack_size: 5,
        max_num_compressed: 10,
        half_window: HalfWindow { y: 1, x: 1 },
        strides: Strides { y: 1, x: 1 },
        use_evd: false,
        beta: 0.0,
        zero_correlation_threshold: 0.0,
        output_reference_idx: None,
        compressed_slc_plan: CompressedSlcPlan::AlwaysFirst,
        compute_crlb: false,
        compute_closure_phase: false,
        compute_average_coherence: false,
        // These fixtures come from dolphin's `run_phase_linking` with no
        // `neighbor_arrays`, i.e. the rectangular window, so pin the method
        // rather than inheriting dolphin's GLRT config default.
        shp_method: ShpMethod::Rect,
        shp_alpha: 0.001,
    };
    let engine = ComputeEngine::new(ComputeBackend::Cpu);
    let out = run_sequential(stack.view(), &cfg, &engine).unwrap();

    // Per-date phase: compare each pixel's time series (global-phase invariant).
    let (nslc, rows, cols) = out.cpx_phase.dim();
    assert_eq!((nslc, rows, cols), phase_o.dim(), "phase-history shape");
    let mut min_sim = 1.0_f64;
    for r in 0..rows {
        for c in 0..cols {
            let rust: Vec<Cf64> = (0..nslc).map(|t| out.cpx_phase[(t, r, c)]).collect();
            let orc: Vec<Cf64> = (0..nslc).map(|t| phase_o[(t, r, c)]).collect();
            min_sim = min_sim.min(cos_sim(&rust, &orc));
        }
    }
    assert!(min_sim > 1.0 - 1e-3, "phase-history cos-sim {min_sim}");

    // Compressed SLCs: magnitude + phase must match (amplitude is meaningful).
    assert_eq!(
        out.compressed_slcs.len(),
        comp_o.dim().0,
        "compressed count"
    );
    let max_err = compressed_error(&out.compressed_slcs, &comp_o);
    assert!(max_err < 1e-3, "compressed-SLC error {max_err}");
}

/// The multi-ministack oracle run (`oracle/gen_sequential_multi.py`): four
/// ministacks of a decorrelating stack, so up to three compressed SLCs are
/// carried and the reference rule matters.
fn multi_ministack_run(
    plan: CompressedSlcPlan,
    output_reference_idx: Option<usize>,
) -> dolphin_workflows::SequentialOutput {
    let stack = to_c64(
        ndarray_npy::read_npy::<_, Array3<Cf32>>(fixtures().join("sequential_multi_slc_stack.npy"))
            .expect("committed multi-ministack oracle stack"),
    );
    let cfg = SequentialConfig {
        ministack_size: 5,
        max_num_compressed: 10,
        half_window: HalfWindow { y: 2, x: 2 },
        strides: Strides { y: 1, x: 1 },
        use_evd: false,
        beta: 0.0,
        zero_correlation_threshold: 0.0,
        output_reference_idx,
        compressed_slc_plan: plan,
        compute_crlb: false,
        compute_closure_phase: false,
        compute_average_coherence: false,
        shp_method: ShpMethod::Rect,
        shp_alpha: 0.001,
    };
    run_sequential(stack.view(), &cfg, &ComputeEngine::new(ComputeBackend::Cpu)).unwrap()
}

/// Worst per-pixel phase-history similarity and worst compressed-SLC error of
/// a run against one dolphin release's fixture (`tag` is `v0429`, `v0429_ref0`
/// or `v0350`).
fn multi_ministack_agreement(out: &dolphin_workflows::SequentialOutput, tag: &str) -> (f64, f64) {
    let load = |layer: &str| {
        let file = fixtures().join(format!("sequential_{tag}_{layer}.npy"));
        to_c64(
            ndarray_npy::read_npy::<_, Array3<Cf32>>(&file)
                .unwrap_or_else(|error| panic!("committed oracle fixture {file:?}: {error}")),
        )
    };
    let phase_o = load("phase");
    let (nslc, rows, cols) = out.cpx_phase.dim();
    assert_eq!((nslc, rows, cols), phase_o.dim(), "phase-history shape");
    let mut min_sim = 1.0_f64;
    for r in 0..rows {
        for c in 0..cols {
            let rust: Vec<Cf64> = (0..nslc).map(|t| out.cpx_phase[(t, r, c)]).collect();
            let orc: Vec<Cf64> = (0..nslc).map(|t| phase_o[(t, r, c)]).collect();
            min_sim = min_sim.min(cos_sim(&rust, &orc));
        }
    }
    (
        min_sim,
        compressed_error(&out.compressed_slcs, &load("compressed")),
    )
}

/// Issue #192. The default `always_first` plan reproduces dolphin v0.42.9's
/// sequential run, which references each ministack to the newest carried
/// compressed SLC; `always_first_legacy` reproduces dolphin v0.35.0's, which
/// references the oldest. The two releases' histories differ on this stack, and
/// each plan matches only its own.
#[test]
fn always_first_plans_match_their_dolphin_release_across_four_ministacks() {
    let newest = multi_ministack_run(CompressedSlcPlan::AlwaysFirst, None);
    let oldest = multi_ministack_run(CompressedSlcPlan::AlwaysFirstLegacy, None);
    assert_eq!(newest.compressed_slcs.len(), 4, "four ministacks");

    for (out, tag) in [(&newest, "v0429"), (&oldest, "v0350")] {
        let (min_sim, compressed_err) = multi_ministack_agreement(out, tag);
        assert!(
            min_sim > 1.0 - 1e-3,
            "{tag}: phase-history cos-sim {min_sim}"
        );
        assert!(
            compressed_err < 1e-3,
            "{tag}: compressed-SLC error {compressed_err}"
        );
    }
    for (out, tag) in [(&newest, "v0350"), (&oldest, "v0429")] {
        let (min_sim, compressed_err) = multi_ministack_agreement(out, tag);
        assert!(
            min_sim < 1.0 - 1e-2 && compressed_err > 1e-2,
            "{tag} is the other rule's oracle: cos-sim {min_sim}, compressed error {compressed_err}"
        );
    }

    // The rules are the same function until two compressed SLCs are carried.
    let first_two = ndarray::s![..10, .., ..];
    assert_eq!(
        newest.cpx_phase.slice(first_two),
        oldest.cpx_phase.slice(first_two)
    );
    assert_eq!(newest.compressed_slcs[..2], oldest.compressed_slcs[..2]);
}

/// An explicit `output_reference_idx: 0` under `always_first` is index 0 of
/// each combined ministack, the oldest carried compressed SLC, while
/// compression stays on the newest: dolphin v0.42.9 hands the planner any value
/// that is not `None` (`wrapped_phase.py:240`, `stack.py:580-582`). Reading 0
/// as unset referenced the output to the newest instead, which moved every
/// date from the third ministack on (0.21 rad, then 0.41 rad, on this stack).
#[test]
fn explicit_zero_output_reference_matches_dolphin_v0429_across_four_ministacks() {
    let explicit = multi_ministack_run(CompressedSlcPlan::AlwaysFirst, Some(0));
    let (min_sim, compressed_err) = multi_ministack_agreement(&explicit, "v0429_ref0");
    assert!(min_sim > 1.0 - 1e-3, "phase-history cos-sim {min_sim}");
    assert!(
        compressed_err < 1e-3,
        "compressed-SLC error {compressed_err}"
    );

    let (min_sim, _) = multi_ministack_agreement(&explicit, "v0429");
    assert!(
        min_sim < 1.0 - 1e-2,
        "an explicit 0 must not plan the unset rule: cos-sim {min_sim}"
    );
}

/// Stitched temporal coherence + concatenated CRLB/closure on a >=2-ministack
/// stack must match dolphin v0.42 composed per `sequential.rs` (gen_stitch_v042).
/// Closes the CRLB/closure many-ministack concatenation caveat: the same stack
/// produces all three layers and they hold against the oracle.
#[test]
fn stitching_and_quality_match_oracle_multiministack() {
    let dir = fixtures();
    if !dir.join("stitch_temp_coh_full.npy").exists() {
        eprintln!("skipping stitch oracle: no fixtures");
        return;
    }
    let stack = to_c64(
        ndarray_npy::read_npy::<_, Array3<Cf32>>(dir.join("sequential_slc_stack.npy")).unwrap(),
    );
    let tcoh_o: Array2<f32> = ndarray_npy::read_npy(dir.join("stitch_temp_coh_full.npy")).unwrap();
    let crlb_o: Array3<f32> = ndarray_npy::read_npy(dir.join("stitch_crlb.npy")).unwrap();
    let closure_o: Array3<f32> = ndarray_npy::read_npy(dir.join("stitch_closure.npy")).unwrap();

    let cfg = SequentialConfig {
        ministack_size: 5,
        max_num_compressed: 10,
        half_window: HalfWindow { y: 1, x: 1 },
        strides: Strides { y: 1, x: 1 },
        use_evd: false,
        beta: 0.0,
        zero_correlation_threshold: 0.0,
        output_reference_idx: None,
        compressed_slc_plan: CompressedSlcPlan::AlwaysFirst,
        compute_crlb: true,
        compute_closure_phase: true,
        compute_average_coherence: true,
        shp_method: ShpMethod::Rect,
        shp_alpha: 0.001,
    };
    let engine = ComputeEngine::new(ComputeBackend::Cpu);
    let out = run_sequential(stack.view(), &cfg, &engine).unwrap();

    // Two ministacks must have formed (else this isn't a stitching test).
    assert_eq!(out.compressed_slcs.len(), 2, "expected 2 ministacks");
    let phase_coh = out
        .phase_linking_coherence
        .as_ref()
        .expect("average coherence enabled");
    assert!(phase_coh.iter().all(|v| (0.0..=1.0).contains(v)));
    assert_ne!(
        phase_coh, &out.temporal_coherence,
        "phase-linking coherence must not alias temporal coherence"
    );

    let tcoh_err = nan_aware_maxerr(out.temporal_coherence.view(), tcoh_o.view());
    assert!(
        tcoh_err < 1e-3,
        "stitched temporal coherence err {tcoh_err}"
    );

    let crlb = out.crlb_sigma.expect("crlb enabled");
    assert_eq!(crlb.dim(), crlb_o.dim(), "crlb shape");
    let crlb_err = nan_aware_maxerr3(crlb.view(), crlb_o.view());
    assert!(crlb_err < 1e-3, "concatenated CRLB err {crlb_err}");

    let closure = out.closure_phase.expect("closure enabled");
    assert_eq!(closure.dim(), closure_o.dim(), "closure shape");
    let closure_err = wrapped_maxerr3(closure.view(), closure_o.view());
    assert!(closure_err < 1e-3, "concatenated closure err {closure_err}");
}

/// Max abs error over pixels finite in both fields (mirrors `numpy.nanmean` —
/// NaN pixels are masked on both sides, not compared).
fn nan_aware_maxerr(a: ndarray::ArrayView2<f64>, b: ndarray::ArrayView2<f32>) -> f64 {
    a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (x - *y as f64).abs())
        .fold(0.0, f64::max)
}

fn nan_aware_maxerr3(a: ndarray::ArrayView3<f64>, b: ndarray::ArrayView3<f32>) -> f64 {
    a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (x - *y as f64).abs())
        .fold(0.0, f64::max)
}

/// Phase-aware max error: wrap the difference to `[-π, π]` before taking abs.
fn wrapped_maxerr3(a: ndarray::ArrayView3<f64>, b: ndarray::ArrayView3<f32>) -> f64 {
    let pi = std::f64::consts::PI;
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = (x - *y as f64).rem_euclid(2.0 * pi);
            (if d > pi { d - 2.0 * pi } else { d }).abs()
        })
        .fold(0.0, f64::max)
}

fn compressed_error(rust: &[Array2<Cf64>], oracle: &Array3<Cf64>) -> f64 {
    rust.iter()
        .enumerate()
        .flat_map(|(k, slc)| {
            let layer = oracle.index_axis(ndarray::Axis(0), k);
            slc.iter()
                .zip(layer.into_iter().collect::<Vec<_>>())
                .map(|(a, b)| (a - b).norm())
                .collect::<Vec<_>>()
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn zero_power_phase_does_not_resurrect_across_ministacks() {
    let stack = Array3::from_shape_fn((6, 9, 9), |(t, r, c)| {
        if c < 4 && t < 3 {
            Cf64::new(0.0, 0.0)
        } else {
            Cf64::from_polar(1.0, 0.2 * t as f64 + 0.03 * (r + c) as f64)
        }
    });
    let mut cfg = SequentialConfig {
        ministack_size: 3,
        max_num_compressed: 10,
        half_window: HalfWindow { y: 1, x: 1 },
        strides: Strides { y: 1, x: 1 },
        use_evd: false,
        beta: 0.0,
        zero_correlation_threshold: 0.0,
        output_reference_idx: None,
        compressed_slc_plan: CompressedSlcPlan::AlwaysFirst,
        compute_crlb: false,
        compute_closure_phase: false,
        compute_average_coherence: false,
        shp_method: ShpMethod::Rect,
        shp_alpha: 0.001,
    };
    let engine = ComputeEngine::new(ComputeBackend::Cpu);
    for use_evd in [false, true] {
        cfg.use_evd = use_evd;
        let out = run_sequential(stack.view(), &cfg, &engine).unwrap();
        assert!(out
            .cpx_phase
            .slice(ndarray::s![.., 4, 1])
            .iter()
            .all(|z| !z.is_finite()));
        assert!(!out.temporal_coherence[(4, 1)].is_finite());
        assert!(out
            .cpx_phase
            .slice(ndarray::s![.., 4, 7])
            .iter()
            .all(|z| z.is_finite()));
        assert!(out.temporal_coherence[(4, 7)].is_finite());
    }
}

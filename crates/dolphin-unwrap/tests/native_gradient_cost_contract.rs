//! Native-unwrap contract on steep-but-coherent phase ramps (#149).
//!
//! Analytic fixture: a uniform-coherence field carrying an oblique linear ramp
//! of known slope plus CRLB phase noise `sigma = sqrt((1-gamma^2)/(2 gamma^2 L))`.
//! The noisy unwrapped phase is the truth; the wrapped interferogram is its
//! principal value. Residues come only from noise pushing an edge's true
//! gradient out of `(-pi, pi]`, so where they sit is set by the *slope*: a cost
//! that sees only coherence (uniform here) cannot tell which edge aliased and
//! routes cuts through the coherent ramp.
//!
//! Tolerance: at most `MAX_CYCLE_ERROR` of pixels may differ from the truth by
//! an integer cycle other than the single global offset. SNAPHU (smooth cost,
//! MCF init), run as a black-box oracle on the same fixture class
//! (`gen_unwrap_dense.build_scene` noise model, 256x256, slopes 0-2.5 rad/px,
//! gamma 0.5/L4, 0.7/L1, 0.8/L1), never exceeded 0.0092%; the coherence-only
//! cost reached 0.35% at 2 rad/px (gamma 0.5, L4) and 87% at 2.5 rad/px
//! (gamma 0.7, L1).

use std::collections::HashMap;

use dolphin_core::Cf32;
use dolphin_unwrap::native::{unwrap_native, NativeConfig};
use ndarray::Array2;

const TWO_PI: f64 = std::f64::consts::TAU;
const SIZE: usize = 128;
/// Max fraction of pixels off the global integer-cycle offset from the truth.
const MAX_CYCLE_ERROR: f64 = 0.0005;

/// A wrapped ramp fixture and the noisy unwrapped phase it was wrapped from.
struct Ramp {
    wrapped: Array2<Cf32>,
    corr: Array2<f32>,
    truth: Array2<f64>,
}

/// Uniform-coherence oblique ramp of `slope` rad/px with CRLB noise at
/// coherence `gamma` and `looks` looks, seeded reproducibly.
fn ramp(slope: f64, gamma: f64, looks: f64, seed: u64) -> Ramp {
    let mut normal = gaussian(seed);
    let sigma = ((1.0 - gamma * gamma) / (2.0 * gamma * gamma * looks)).sqrt();
    let truth = Array2::from_shape_fn((SIZE, SIZE), |(i, j)| {
        slope * (0.8 * j as f64 + 0.6 * i as f64) + sigma * normal()
    });
    Ramp {
        wrapped: truth.mapv(|p| Cf32::new(p.cos() as f32, p.sin() as f32)),
        corr: Array2::from_elem((SIZE, SIZE), gamma as f32),
        truth,
    }
}

/// Standard-normal draws (Box-Muller over a xorshift64 stream).
fn gaussian(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    move || (-2.0 * uniform().ln()).sqrt() * (TWO_PI * uniform()).cos()
}

/// Fraction of pixels whose integer-cycle offset from the truth is not the
/// modal (global) offset.
fn cycle_error(unwrapped: &Array2<f32>, truth: &Array2<f64>) -> f64 {
    let cycles: Vec<i64> = unwrapped
        .iter()
        .zip(truth)
        .map(|(&u, &t)| ((u as f64 - t) / TWO_PI).round() as i64)
        .collect();
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for &k in &cycles {
        *counts.entry(k).or_insert(0) += 1;
    }
    let modal = counts.values().copied().max().unwrap_or(0);
    1.0 - modal as f64 / cycles.len() as f64
}

#[test]
fn native_unwraps_steep_coherent_ramps_to_snaphu_level() {
    let cases = [
        (0.0, 0.7, 1.0),
        (1.5, 0.5, 4.0),
        (2.0, 0.5, 4.0),
        (2.0, 0.7, 1.0),
        (2.5, 0.7, 1.0),
        (2.5, 0.8, 1.0),
    ];
    let mut failures = Vec::new();
    for (seed, &(slope, gamma, looks)) in cases.iter().enumerate() {
        let fixture = ramp(slope, gamma, looks, 149 + seed as u64);
        let out = unwrap_native(
            fixture.wrapped.view(),
            fixture.corr.view(),
            &NativeConfig::default(),
        )
        .expect("native unwrap of ramp fixture");
        let error = cycle_error(&out.unwrapped, &fixture.truth);
        eprintln!(
            "[ramp] slope={slope} gamma={gamma} looks={looks} cycle-error={:.4}%",
            error * 100.0
        );
        if error > MAX_CYCLE_ERROR {
            failures.push(format!("slope {slope} gamma {gamma} L{looks}: {error:.5}"));
        }
    }
    assert!(
        failures.is_empty(),
        "cycle error above {MAX_CYCLE_ERROR}: {failures:?}"
    );
}

//! Issue #108 contract: data-driven ministack partitioning as an alternative to
//! a fixed `ministack_size` (Wang et al. 2025, "Adaptive sequential estimator
//! for InSAR time series phase estimation", JAG 139: Otsu-thresholded
//! coherence partitioning plus local subset merging).
//!
//! Oracle: `MiniStackPlanner::plan_segments` fed dolphin's uniform segments
//! reproduces every committed `oracle/fixtures/plan_v*.npy` plan exactly
//! (integer plans, zero tolerance) — the variable-size path is the fixed-size
//! planner when the segments are fixed. Analytic: a block-diagonal coherence
//! matrix partitions into exactly its blocks, a one-date decorrelation merges
//! into the neighbour it is more coherent with, and a featureless matrix splits
//! into balanced segments no longer than `max_size`.

use std::path::{Path, PathBuf};

use dolphin_core::config::CompressedSlcPlan;
use dolphin_stack::{
    adaptive_segments, otsu_threshold, MiniStack, MiniStackPlanner, SegmentLimits,
};
use ndarray::Array2;

fn planner(num_slc: usize, max_num_compressed: usize, plan: CompressedSlcPlan) -> MiniStackPlanner {
    MiniStackPlanner {
        num_slc,
        max_num_compressed,
        output_reference_idx: None,
        compressed_slc_plan: plan,
    }
}

/// dolphin's fixed partition: full `size` batches then the partial trailing one.
fn uniform_segments(num_slc: usize, size: usize) -> Vec<usize> {
    (0..num_slc)
        .step_by(size)
        .map(|start| size.min(num_slc - start))
        .collect()
}

/// Mirrors `planner_contract.rs` `combos()` / `oracle/gen_stack.py` COMBOS.
type Combo = (
    &'static str,
    (usize, usize, usize),
    &'static str,
    Option<isize>,
    CompressedSlcPlan,
);

fn combos() -> Vec<Combo> {
    let new = CompressedSlcPlan::AlwaysFirst;
    let legacy = CompressedSlcPlan::AlwaysFirstLegacy;
    let last = CompressedSlcPlan::LastPerMinistack;
    vec![
        ("v0429", (10, 5, 10), "always_first", None, new),
        ("v0429", (12, 5, 2), "always_first", None, new),
        ("v0429", (7, 3, 10), "always_first", None, new),
        ("v0429", (60, 15, 5), "always_first", None, new),
        ("v0429", (20, 5, 3), "always_first", None, new),
        ("v0429", (20, 5, 10), "always_first", Some(2), new),
        ("v0429", (4, 4, 10), "last_per_ministack", None, last),
        ("v0429", (4, 4, 10), "last_per_ministack", Some(2), last),
        ("v0350", (10, 5, 10), "always_first", Some(0), legacy),
        ("v0350", (12, 5, 2), "always_first", Some(0), legacy),
        ("v0350", (7, 3, 10), "always_first", Some(0), legacy),
        ("v0350", (60, 15, 5), "always_first", Some(0), legacy),
        ("v0350", (20, 5, 10), "always_first", Some(2), legacy),
        (
            "v0350",
            (10, 4, 10),
            "first_per_ministack",
            Some(0),
            CompressedSlcPlan::FirstPerMinistack,
        ),
    ]
}

fn row(m: &MiniStack) -> [i64; 4] {
    [
        m.num_compressed as i64,
        m.num_real as i64,
        m.output_reference_idx as i64,
        m.compressed_reference_idx as i64,
    ]
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures")
}

// ------------------------------- oracle ---------------------------------------

#[test]
fn uniform_segments_reproduce_the_dolphin_plan_oracle() {
    for (tag, (n, size, maxc), name, reference, plan) in combos() {
        let reference_name = reference.map_or("none".to_string(), |index| index.to_string());
        let file = format!("plan_{tag}_{n}_{size}_{maxc}_{name}_ref{reference_name}.npy");
        let oracle: Array2<i64> = ndarray_npy::read_npy(fixtures().join(&file))
            .unwrap_or_else(|error| panic!("planner oracle fixture {file}: {error}"));
        let mut planner = planner(n, maxc, plan);
        planner.output_reference_idx = reference;
        let stacks = planner
            .plan_segments(&uniform_segments(n, size))
            .unwrap_or_else(|error| panic!("{file}: {error}"));
        assert_eq!(stacks, planner.plan(size).unwrap(), "plan() for {file}");
        assert_eq!(stacks.len(), oracle.nrows(), "ministack count for {file}");
        for (i, m) in stacks.iter().enumerate() {
            let want = [
                oracle[(i, 0)],
                oracle[(i, 1)],
                oracle[(i, 2)],
                oracle[(i, 3)],
            ];
            assert_eq!(row(m), want, "ministack {i} of {file}");
        }
    }
}

#[test]
fn variable_segments_carry_forward_like_the_fixed_plan() {
    let stacks = planner(12, 2, CompressedSlcPlan::AlwaysFirst)
        .plan_segments(&[4, 5, 3])
        .unwrap();
    let starts: Vec<usize> = stacks.iter().map(|m| m.real_start).collect();
    let reals: Vec<usize> = stacks.iter().map(|m| m.num_real).collect();
    let compressed: Vec<usize> = stacks.iter().map(|m| m.num_compressed).collect();
    let ids: Vec<usize> = stacks.iter().map(|m| m.block_id).collect();
    assert_eq!(starts, vec![0, 4, 9]);
    assert_eq!(reals, vec![4, 5, 3]);
    assert_eq!(compressed, vec![0, 1, 2]);
    assert_eq!(ids, vec![0, 1, 2]);
}

#[test]
fn segments_that_do_not_tile_the_stack_are_refused() {
    let p = planner(10, 10, CompressedSlcPlan::AlwaysFirst);
    assert!(p.plan_segments(&[4, 5]).is_err(), "sum short of num_slc");
    assert!(p.plan_segments(&[4, 7]).is_err(), "sum past num_slc");
    assert!(p.plan_segments(&[5, 0, 5]).is_err(), "empty segment");
    assert!(p.plan_segments(&[]).is_err(), "no segments");
    let last = planner(10, 10, CompressedSlcPlan::LastPerMinistack);
    assert!(
        last.plan_segments(&[5, 5]).is_err(),
        "#164 across ministacks"
    );
    assert_eq!(last.plan_segments(&[10]).unwrap().len(), 1);
}

// ------------------------------- analytic -------------------------------------

/// Coherence matrix from a per-pair rule, unit diagonal.
fn coherence(num_dates: usize, pair: impl Fn(usize, usize) -> f64) -> Array2<f64> {
    Array2::from_shape_fn((num_dates, num_dates), |(i, j)| {
        if i == j {
            1.0
        } else {
            pair(i.min(j), i.max(j))
        }
    })
}

/// Block id of each date for contiguous blocks of the given sizes.
fn block_of(sizes: &[usize]) -> Vec<usize> {
    sizes
        .iter()
        .enumerate()
        .flat_map(|(block, &size)| std::iter::repeat_n(block, size))
        .collect()
}

const LIMITS: SegmentLimits = SegmentLimits {
    min_size: 2,
    max_size: 15,
};

#[test]
fn otsu_threshold_separates_two_classes() {
    // Two-valued data: every split but the one between the classes leaves a
    // mixed class, so the between-class variance peaks there; the threshold is
    // the low class's upper edge.
    let values = [0.9, 0.2, 0.9, 0.25, 0.9, 0.85, 0.2];
    let threshold = otsu_threshold(&values).unwrap();
    assert!((threshold - 0.25).abs() < 1e-12, "threshold {threshold}");
    assert_eq!(otsu_threshold(&[0.6, 0.6, 0.6]), None, "one class");
    assert_eq!(otsu_threshold(&[]), None, "no data");
}

#[test]
fn block_diagonal_coherence_partitions_into_its_blocks() {
    let sizes = [4, 5, 3];
    let block = block_of(&sizes);
    let matrix = coherence(12, |i, j| if block[i] == block[j] { 0.9 } else { 0.1 });
    assert_eq!(
        adaptive_segments(matrix.view(), LIMITS).unwrap(),
        sizes.to_vec()
    );
}

#[test]
fn decaying_coherence_with_two_gaps_partitions_at_the_gaps() {
    // Temporal decorrelation within blocks (0.95^lag), plus two decorrelation
    // events (e.g. snow) that drop every pair spanning them to 0.05.
    let block = block_of(&[6, 7, 5]);
    let matrix = coherence(18, |i, j| match block[i] == block[j] {
        true => 0.95_f64.powi((j - i) as i32),
        false => 0.05,
    });
    assert_eq!(
        adaptive_segments(matrix.view(), LIMITS).unwrap(),
        vec![6, 7, 5]
    );
}

#[test]
fn a_single_decorrelated_date_merges_into_its_more_coherent_neighbour() {
    // Date 4 is decorrelated from everything, more so from the past (0.10)
    // than the future (0.20): the singleton merges forward.
    let matrix = coherence(10, |i, j| match (i, j) {
        (_, 4) => 0.10,
        (4, _) => 0.20,
        _ => 0.9,
    });
    assert_eq!(
        adaptive_segments(matrix.view(), LIMITS).unwrap(),
        vec![4, 6]
    );
}

#[test]
fn featureless_coherence_splits_into_balanced_segments_within_max_size() {
    let matrix = coherence(20, |_, _| 0.6);
    assert_eq!(
        adaptive_segments(matrix.view(), LIMITS).unwrap(),
        vec![10, 10]
    );
    let short = coherence(9, |_, _| 0.6);
    assert_eq!(adaptive_segments(short.view(), LIMITS).unwrap(), vec![9]);
}

#[test]
fn adaptive_segments_feed_the_planner() {
    let block = block_of(&[4, 5, 3]);
    let matrix = coherence(12, |i, j| if block[i] == block[j] { 0.9 } else { 0.1 });
    let segments = adaptive_segments(matrix.view(), LIMITS).unwrap();
    let stacks = planner(12, 10, CompressedSlcPlan::AlwaysFirst)
        .plan_segments(&segments)
        .unwrap();
    let reals: Vec<usize> = stacks.iter().map(|m| m.num_real).collect();
    assert_eq!(reals, vec![4, 5, 3]);
}

#[test]
fn invalid_inputs_are_refused() {
    let square = coherence(6, |_, _| 0.5);
    let tight = SegmentLimits {
        min_size: 3,
        max_size: 5,
    };
    assert!(
        adaptive_segments(square.view(), tight).is_err(),
        "max < 2·min"
    );
    let degenerate = SegmentLimits {
        min_size: 1,
        max_size: 15,
    };
    assert!(
        adaptive_segments(square.view(), degenerate).is_err(),
        "min < 2"
    );
    let rectangle = Array2::<f64>::from_elem((4, 5), 0.5);
    assert!(adaptive_segments(rectangle.view(), LIMITS).is_err());
    let mut nan = coherence(6, |_, _| 0.5);
    nan[(1, 2)] = f64::NAN;
    assert!(adaptive_segments(nan.view(), LIMITS).is_err());
    let empty = Array2::<f64>::zeros((0, 0));
    assert!(adaptive_segments(empty.view(), LIMITS).is_err());
}

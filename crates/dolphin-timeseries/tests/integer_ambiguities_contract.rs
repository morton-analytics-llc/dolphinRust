//! Contract for the opt-in integer LAD inversion (issue #178), port of dolphin
//! v0.42.8 `invert_stack_l1_integer` / `_round_ambiguities` (PR #743).
//!
//! Oracles are analytic. Shared-threshold rounding is checked against a direct
//! enumeration of every distinct threshold `floor(x + t)`, `t ∈ [0, 1)`, and the
//! integer LAD optimum against an exhaustive integer search on small graphs. That
//! search is exact: the LP is totally unimodular and `A` has full column rank, so
//! an optimum sits on a spanning tree of zero-residual edges, and every date offset
//! is bounded by `max path length × max |b|`. Every objective here is a sum of
//! small integers, exact in f64, so objectives are compared exactly.

use dolphin_timeseries::{
    get_incidence_matrix, invert_stack_l1, invert_stack_l1_integer, round_ambiguities,
    IntegerAmbiguityError, L1Config,
};
use ndarray::{Array1, Array2, Array3, ArrayView2};

fn graph(n: usize, depth: usize) -> Array2<f64> {
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (i + 1..n.min(i + depth + 1)).map(move |j| (i, j)))
        .collect();
    get_incidence_matrix(&pairs)
}

/// SplitMix64: a deterministic generator without a `rand` dependency.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn integer(&mut self, low: i64, high: i64) -> f64 {
        (low + (self.next() % (high - low + 1) as u64) as i64) as f64
    }
}

fn lad_objective(a: ArrayView2<f64>, b: &[f64], x: &[f64]) -> f64 {
    let ax = a.dot(&Array1::from(x.to_vec()));
    ax.iter()
        .zip(b)
        .map(|(model, obs)| (model - obs).abs())
        .sum()
}

/// Every distinct shared-threshold rounding of `x` (one per fractional interval).
fn shared_threshold_candidates(x: &[f64]) -> Vec<Vec<f64>> {
    let mut points: Vec<f64> = x.iter().map(|v| 1.0 - (v - v.floor())).collect();
    points.extend([0.0, 1.0]);
    points.retain(|p| *p <= 1.0);
    points.sort_by(f64::total_cmp);
    points.dedup();
    points
        .windows(2)
        .map(|w| (w[0] + w[1]) / 2.0)
        .map(|shift| x.iter().map(|v| (v + shift).floor()).collect())
        .collect()
}

/// Exhaustive integer LAD over `[-bound, bound]^n`.
fn brute_force_integer_lad(a: ArrayView2<f64>, b: &[f64], bound: i64) -> f64 {
    let n = a.ncols();
    let width = (2 * bound + 1) as usize;
    (0..width.pow(n as u32))
        .map(|code| {
            let x: Vec<f64> = (0..n)
                .map(|j| ((code / width.pow(j as u32)) % width) as f64 - bound as f64)
                .collect();
            lad_objective(a, b, &x)
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn rounding_never_increases_the_objective_and_is_the_best_shared_threshold() {
    let mut rng = SplitMix(145);
    for (n, depth) in [(3, 2), (10, 1), (22, 3), (40, 2)] {
        let a = graph(n, depth);
        for _ in 0..12 {
            let b: Vec<f64> = (0..a.nrows()).map(|_| rng.integer(-20, 20)).collect();
            let x: Vec<f64> = (0..n - 1).map(|_| rng.uniform(-10.0, 10.0)).collect();
            let (rounded, objective) = round_ambiguities(a.view(), &b, &x).unwrap();
            assert!(rounded.iter().all(|v| v.fract() == 0.0));
            assert_eq!(objective, lad_objective(a.view(), &b, &rounded));
            let continuous = lad_objective(a.view(), &b, &x);
            assert!(
                objective <= continuous + 1e-9,
                "rounding raised LAD {continuous} -> {objective}"
            );
            let best = shared_threshold_candidates(&x)
                .iter()
                .map(|candidate| lad_objective(a.view(), &b, candidate))
                .fold(f64::INFINITY, f64::min);
            assert_eq!(objective, best, "n={n} depth={depth}");
        }
    }
}

#[test]
fn ties_negative_values_and_integers_pick_a_shared_threshold_candidate() {
    let a = graph(3, 2);
    let b = [0.0, 1.0, 0.0];
    for x in [
        [0.25, 0.75],
        [-2.25, -1.25],
        [0.5, 0.5],
        [0.0, 1.0],
        [-1.0, -2.0],
    ] {
        let candidates = shared_threshold_candidates(&x);
        let best = candidates
            .iter()
            .map(|candidate| lad_objective(a.view(), &b, candidate))
            .fold(f64::INFINITY, f64::min);
        let (rounded, objective) = round_ambiguities(a.view(), &b, &x).unwrap();
        assert!(candidates.contains(&rounded), "{x:?} -> {rounded:?}");
        assert_eq!(objective, best);
    }
}

#[test]
fn fractional_point_on_the_optimal_face_rounds_to_an_integer_optimum() {
    // x = [0.25, 0.75] is a continuous LAD optimum (objective 1) for b = [0, 1, 0].
    let a = graph(3, 2);
    let b = [0.0, 1.0, 0.0];
    let x = [0.25, 0.75];
    assert_eq!(lad_objective(a.view(), &b, &x), 1.0);
    let (rounded, objective) = round_ambiguities(a.view(), &b, &x).unwrap();
    assert!(rounded.iter().all(|v| v.fract() == 0.0));
    assert_eq!(objective, 1.0);
}

#[test]
fn clean_phase_anchor_recovers_planted_integer_offsets_exactly() {
    let mut rng = SplitMix(251);
    let a = graph(22, 3);
    let truth = Array3::from_shape_fn((21, 3, 4), |_| rng.integer(-10, 10));
    let mut cycles = Array3::zeros((a.nrows(), 3, 4));
    for ((row, col), _) in truth.index_axis(ndarray::Axis(0), 0).indexed_iter() {
        let column = a.dot(&truth.slice(ndarray::s![.., row, col]));
        cycles.slice_mut(ndarray::s![.., row, col]).assign(&column);
    }
    let output = invert_stack_l1_integer(a.view(), cycles.view(), L1Config::default()).unwrap();
    assert_eq!(output.offsets, truth);
    assert!(output.residuals.iter().all(|r| *r == 0.0));
}

#[test]
fn stack_reaches_the_exact_integer_optimum_and_never_worsens_the_relaxed_solve() {
    // 5 dates, complete graph: 4 unknowns, spanning-tree paths <= 4 edges, |b| <= 2,
    // so every vertex optimum lies in [-8, 8]^4 and the search below is exact.
    let mut rng = SplitMix(20_260_912);
    let a = graph(5, 4);
    let (rows, cols) = (3, 4);
    let truth = Array3::from_shape_fn((4, rows, cols), |_| rng.integer(-1, 1));
    let mut cycles = Array3::zeros((a.nrows(), rows, cols));
    for (row, col) in ndarray::indices((rows, cols)) {
        let clean = a.dot(&truth.slice(ndarray::s![.., row, col]));
        // 30% of edges carry a planted ±1-cycle unwrap error.
        let errors: Vec<f64> = (0..a.nrows())
            .map(|_| (rng.uniform(0.0, 1.0) < 0.3) as u8 as f64 * rng.integer(-1, 1))
            .collect();
        let observed =
            Array1::from_shape_fn(a.nrows(), |k| (clean[k] + errors[k]).clamp(-2.0, 2.0));
        cycles
            .slice_mut(ndarray::s![.., row, col])
            .assign(&observed);
    }
    let config = L1Config {
        max_iter: 200,
        ..L1Config::default()
    };
    let relaxed = invert_stack_l1(a.view(), cycles.view(), config);
    let output = invert_stack_l1_integer(a.view(), cycles.view(), config).unwrap();
    for (row, col) in ndarray::indices((rows, cols)) {
        let b = cycles.slice(ndarray::s![.., row, col]).to_vec();
        let offsets = output.offsets.slice(ndarray::s![.., row, col]).to_vec();
        let continuous = relaxed.slice(ndarray::s![.., row, col]).to_vec();
        let residual = output.residuals[(row, col)];
        assert!(offsets.iter().all(|v| v.fract() == 0.0));
        assert_eq!(residual, lad_objective(a.view(), &b, &offsets));
        assert!(residual <= lad_objective(a.view(), &b, &continuous) + 1e-9);
        assert_eq!(residual, brute_force_integer_lad(a.view(), &b, 8));
    }
}

#[test]
fn arbitrary_orientation_and_reference_column() {
    // Rows of a reduced incidence matrix may have either orientation and the
    // removed reference need not be the first date.
    let reduced = graph(5, 4);
    let first_date = -reduced.sum_axis(ndarray::Axis(1));
    let mut full = ndarray::concatenate![
        ndarray::Axis(1),
        first_date.insert_axis(ndarray::Axis(1)),
        reduced
    ];
    full.remove_index(ndarray::Axis(1), 2);
    let mut flipped = full;
    flipped.row_mut(1).mapv_inplace(|v| -v);
    flipped.row_mut(4).mapv_inplace(|v| -v);
    let b = [3.0, -1.0, 0.0, 2.0, 1.0, -2.0, 0.0, 1.0, 2.0, -1.0];
    let x = [0.4, -0.7, 1.2, 2.9];
    let (_, objective) = round_ambiguities(flipped.view(), &b, &x).unwrap();
    let best = shared_threshold_candidates(&x)
        .iter()
        .map(|candidate| lad_objective(flipped.view(), &b, candidate))
        .fold(f64::INFINITY, f64::min);
    assert_eq!(objective, best);
    let stack = Array3::from_shape_vec((10, 1, 1), b.to_vec()).unwrap();
    let config = L1Config {
        max_iter: 200,
        ..L1Config::default()
    };
    let output = invert_stack_l1_integer(flipped.view(), stack.view(), config).unwrap();
    assert_eq!(
        output.residuals[(0, 0)],
        brute_force_integer_lad(flipped.view(), &b, 12)
    );
}

#[test]
fn dropped_edge_is_not_a_zero_observation() {
    let a = graph(3, 2).select(ndarray::Axis(0), &[0, 2]); // pairs 01 and 12 only
    let b = Array3::from_shape_vec((2, 1, 1), vec![10.0, 10.0]).unwrap();
    let output = invert_stack_l1_integer(a.view(), b.view(), L1Config::default()).unwrap();
    assert_eq!(output.offsets.as_slice().unwrap(), &[10.0, 20.0]);
    assert_eq!(output.residuals[(0, 0)], 0.0);
}

#[test]
fn invalid_inputs_are_rejected() {
    use IntegerAmbiguityError as E;
    let one = |v: f64| Array3::from_elem((1, 1, 1), v);
    let cases: Vec<(Array2<f64>, Array3<f64>, usize, E)> = vec![
        (
            Array2::from_shape_vec((1, 2), vec![1.0, 1.0]).unwrap(),
            one(1.0),
            20,
            E::NotOrientedEdge,
        ),
        (
            Array2::from_elem((1, 1), 2.0),
            one(1.0),
            20,
            E::NotIncidence,
        ),
        (
            Array2::from_shape_vec((1, 2), vec![-1.0, 1.0]).unwrap(),
            one(1.0),
            20,
            E::Disconnected,
        ),
        (
            Array2::from_elem((1, 1), 1.0),
            one(f64::NAN),
            20,
            E::NotInteger,
        ),
        (Array2::from_elem((1, 1), 1.0), one(0.1), 20, E::NotInteger),
        (
            Array2::from_elem((1, 1), 1.0),
            Array3::zeros((2, 1, 1)),
            20,
            E::ShapeMismatch,
        ),
        (
            Array2::from_elem((1, 1), 1.0),
            one(1.0),
            0,
            E::ZeroIterations,
        ),
        (
            Array2::zeros((0, 1)),
            Array3::zeros((0, 1, 1)),
            20,
            E::Empty,
        ),
    ];
    for (a, b, max_iter, expected) in cases {
        let config = L1Config {
            max_iter,
            ..L1Config::default()
        };
        let error = invert_stack_l1_integer(a.view(), b.view(), config).err();
        assert_eq!(error, Some(expected), "{a:?}");
    }
}

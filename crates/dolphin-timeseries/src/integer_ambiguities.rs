//! Opt-in integer LAD inversion with shared-threshold rounding (issue #178),
//! port of dolphin v0.42.8 `invert_stack_l1_integer` / `_round_ambiguities`
//! (PR #743, `docs/integer-ambiguities.md`).
//!
//! Inputs are **integer cycle** edge observations, not unwrapped radians. The
//! continuous L1/ADMM solve runs first; its date solution `x` is then rounded as
//! `floor(x + t)` with one threshold `t ∈ [0, 1)` shared by every date and by the
//! fixed zero reference. Each edge difference takes at most two adjacent integers
//! whose mean over `t` is its continuous value, and absolute error is linear
//! between adjacent integers, so the mean rounded LAD objective equals the
//! continuous one: the best threshold never increases it, and an exact
//! continuous optimum rounds to an integer optimum. Independent nearest-integer
//! rounding has no such guarantee. The fixed ADMM budget certifies neither
//! convergence nor optimality. Not wired into the displacement workflow.

use ndarray::{Array2, Array3, ArrayView2, ArrayView3};
use rayon::prelude::*;

use crate::inversion::{invert_stack_l1, L1Config};

/// Input rejected by the integer LAD inversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerAmbiguityError {
    /// The incidence matrix has no edges or no dates.
    Empty,
    /// Observation or solution lengths disagree with the incidence matrix.
    ShapeMismatch,
    /// The incidence matrix holds an entry other than -1, 0 or 1.
    NotIncidence,
    /// A row, with the reference column restored, is not one oriented edge.
    NotOrientedEdge,
    /// Some date is not connected to the removed reference date.
    Disconnected,
    /// An observation is missing, non-finite, or not a whole number of cycles.
    NotInteger,
    /// A continuous solution value is non-finite.
    NonFinite,
    /// The ADMM iteration budget is zero.
    ZeroIterations,
}

impl std::fmt::Display for IntegerAmbiguityError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid integer LAD input: {self:?}")
    }
}

impl std::error::Error for IntegerAmbiguityError {}

/// Integer date offsets and their LAD residuals.
pub struct IntegerL1Output {
    /// Whole-cycle date offsets `(n_dates − 1, rows, cols)`, stored as f64.
    /// Date phases are `θ + 2π·offsets` for per-date wrapped anchors `θ`.
    pub offsets: Array3<f64>,
    /// Sum of absolute edge residuals in cycles after rounding `(rows, cols)`.
    pub residuals: Array2<f64>,
}

/// An oriented edge as `(positive date, negative date)`; index `n_dates − 1` is
/// the removed reference date.
type Edge = (usize, usize);

/// Estimate integer date offsets from integer edge observations: continuous
/// L1/ADMM, then shared-threshold rounding per pixel.
///
/// `incidence` is a reduced oriented incidence matrix `(n_edges, n_dates − 1)` of
/// a connected graph (any row orientation, any removed reference date).
/// `ambiguities` is `(n_edges, rows, cols)` whole cycles, e.g.
/// `round((u − A θ) / 2π)`. One unweighted graph is shared by every pixel:
/// remove missing edges from both arrays rather than filling them with zero.
///
/// # Errors
/// Any [`IntegerAmbiguityError`] on a malformed graph, mismatched shapes,
/// non-integer observations, or a zero iteration budget.
pub fn invert_stack_l1_integer(
    incidence: ArrayView2<f64>,
    ambiguities: ArrayView3<f64>,
    config: L1Config,
) -> Result<IntegerL1Output, IntegerAmbiguityError> {
    let (n_edges, rows, cols) = ambiguities.dim();
    if incidence.is_empty() {
        return Err(IntegerAmbiguityError::Empty);
    }
    if n_edges != incidence.nrows() {
        return Err(IntegerAmbiguityError::ShapeMismatch);
    }
    if config.max_iter == 0 {
        return Err(IntegerAmbiguityError::ZeroIterations);
    }
    let edges = oriented_edges(incidence)?;
    check_connected(&edges, incidence.ncols())?;
    check_integer(ambiguities.iter())?;

    let relaxed = invert_stack_l1(incidence, ambiguities, config);
    let pixels: Vec<(Vec<f64>, f64)> = (0..rows * cols)
        .into_par_iter()
        .map(|idx| {
            let (row, col) = (idx / cols, idx % cols);
            let observations = ambiguities.slice(ndarray::s![.., row, col]).to_vec();
            let continuous = relaxed.slice(ndarray::s![.., row, col]).to_vec();
            round_on_edges(&edges, &observations, &continuous)
        })
        .collect();
    let offsets = Array3::from_shape_fn((incidence.ncols(), rows, cols), |(d, r, c)| {
        pixels[r * cols + c].0[d]
    });
    let residuals = Array2::from_shape_fn((rows, cols), |(r, c)| pixels[r * cols + c].1);
    Ok(IntegerL1Output { offsets, residuals })
}

/// Round a continuous date solution with the best shared threshold; returns the
/// integer offsets and their LAD objective in cycles. Connectivity is not
/// required here, only a well-formed incidence matrix and integer observations.
///
/// # Errors
/// [`IntegerAmbiguityError`] on a malformed incidence matrix, mismatched
/// lengths, non-integer observations, or a non-finite solution.
pub fn round_ambiguities(
    incidence: ArrayView2<f64>,
    observations: &[f64],
    relaxed: &[f64],
) -> Result<(Vec<f64>, f64), IntegerAmbiguityError> {
    if incidence.is_empty() {
        return Err(IntegerAmbiguityError::Empty);
    }
    if observations.len() != incidence.nrows() || relaxed.len() != incidence.ncols() {
        return Err(IntegerAmbiguityError::ShapeMismatch);
    }
    if !relaxed.iter().all(|value| value.is_finite()) {
        return Err(IntegerAmbiguityError::NonFinite);
    }
    let edges = oriented_edges(incidence)?;
    check_integer(observations.iter())?;
    Ok(round_on_edges(&edges, observations, relaxed))
}

/// Extract each row's `(positive, negative)` endpoints, restoring the reference
/// column as `−Σ row`.
fn oriented_edges(incidence: ArrayView2<f64>) -> Result<Vec<Edge>, IntegerAmbiguityError> {
    if incidence.iter().any(|&v| v != -1.0 && v != 0.0 && v != 1.0) {
        return Err(IntegerAmbiguityError::NotIncidence);
    }
    incidence
        .rows()
        .into_iter()
        .map(|row| {
            let full: Vec<f64> = row.iter().copied().chain([-row.sum()]).collect();
            Ok((sole_node(&full, 1.0)?, sole_node(&full, -1.0)?))
        })
        .collect()
}

/// The single node of `full` holding `sign`.
fn sole_node(full: &[f64], sign: f64) -> Result<usize, IntegerAmbiguityError> {
    let mut nodes = full
        .iter()
        .enumerate()
        .filter(|&(_, &value)| value == sign)
        .map(|(node, _)| node);
    match (nodes.next(), nodes.next()) {
        (Some(node), None) => Ok(node),
        _ => Err(IntegerAmbiguityError::NotOrientedEdge),
    }
}

fn root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

/// Union-find check that every date reaches the reference node `n_dates`.
fn check_connected(edges: &[Edge], n_dates: usize) -> Result<(), IntegerAmbiguityError> {
    let mut parent: Vec<usize> = (0..=n_dates).collect();
    for &(positive, negative) in edges {
        let (a, b) = (root(&mut parent, positive), root(&mut parent, negative));
        parent[a] = b;
    }
    let reference = root(&mut parent, n_dates);
    match (0..n_dates).all(|node| root(&mut parent, node) == reference) {
        true => Ok(()),
        false => Err(IntegerAmbiguityError::Disconnected),
    }
}

fn check_integer<'a>(
    mut observations: impl Iterator<Item = &'a f64>,
) -> Result<(), IntegerAmbiguityError> {
    match observations.all(|v| v.is_finite() && v.fract() == 0.0) {
        true => Ok(()),
        false => Err(IntegerAmbiguityError::NotInteger),
    }
}

/// Shared-threshold rounding (dolphin `_round_ambiguities`). Raising `t` moves
/// nodes up from `floor(x)` in decreasing order of fractional part; each edge's
/// residual changes by one cycle when its first endpoint moves and is restored
/// when its second does. Accumulating those changes at sorted node events scores
/// every threshold in O(M + N log N). Integer nodes, including the reference,
/// never move for `t ∈ [0, 1)`; nodes with equal fractions move together.
fn round_on_edges(edges: &[Edge], observations: &[f64], relaxed: &[f64]) -> (Vec<f64>, f64) {
    let n = relaxed.len();
    let base: Vec<f64> = relaxed.iter().map(|v| v.floor()).collect();
    let fractions: Vec<f64> = relaxed.iter().zip(&base).map(|(v, b)| v - b).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| fractions[j].total_cmp(&fractions[i]));
    let mut ranks = vec![0; n];
    order
        .iter()
        .enumerate()
        .for_each(|(rank, &node)| ranks[node] = rank);
    let event = |node: usize| match node < n && fractions[node] > 0.0 {
        true => ranks[node],
        false => n,
    };
    let level = |node: usize| base.get(node).copied().unwrap_or(0.0);

    let mut objective = 0.0;
    let mut changes = vec![0.0; n + 1];
    for (&(positive, negative), observation) in edges.iter().zip(observations) {
        let residual = level(positive) - level(negative) - observation;
        objective += residual.abs();
        let (positive_event, negative_event) = (event(positive), event(negative));
        let step = if positive_event < negative_event {
            1.0
        } else {
            -1.0
        };
        let delta = (residual + step).abs() - residual.abs();
        changes[positive_event.min(negative_event)] += delta;
        changes[positive_event.max(negative_event)] -= delta;
    }

    // Candidate `moved` = how many leading nodes of `order` round up.
    let mut best = (0, objective);
    let mut cost = objective;
    for (index, &node) in order.iter().enumerate() {
        cost += changes[index];
        let ends_group = order
            .get(index + 1)
            .is_none_or(|&next| fractions[next] != fractions[node]);
        if fractions[node] > 0.0 && ends_group && cost < best.1 {
            best = (index + 1, cost);
        }
    }
    let rounded = (0..n)
        .map(|node| base[node] + f64::from(u8::from(ranks[node] < best.0)))
        .collect();
    (rounded, best.1)
}

//! Statistical edge costs for the MCF (Chen & Zebker 2001 lineage).
//!
//! The cost of a `+1` / `-1` cycle correction on a primal edge is the first-unit
//! marginal of the smooth-solution cost: the edge's wrapped gradient `a` is
//! modelled as Gaussian about the local expected slope `alpha`, so adding a
//! cycle raises the misfit by `((a - alpha + 2pi)^2 - (a - alpha)^2) / (2 sigma^2)`,
//! linear in `pi + (a - alpha)`. The weight `1/sigma^2` is the Cramer-Rao phase
//! precision `gamma^2/(1-gamma^2)` (at fixed looks), and `alpha` is the 7x7 box
//! mean of the wrapped gradient (SNAPHU's `KPARDPSI`/`KPERPDPSI` window). Both
//! terms matter (#149): a coherent edge on a flat slope is expensive to cut
//! either way, but on a steep slope the edge whose wrapped gradient aliased
//! (`a` near `alpha - 2pi`) is cheap to correct by `+1` — a coherence-only cost
//! cannot tell that edge from its neighbours. Derived from the published model;
//! no SNAPHU cost tables are read.

use ndarray::{Array2, ArrayView2, Zip};

use super::CostMode;

const PI: f64 = std::f64::consts::PI;
/// Floor so every edge keeps a strictly positive integer cost (degenerate
/// zero-cost cuts would let the MCF wander freely through decorrelated ground).
const MIN_WEIGHT: f64 = 1.0;
/// Coherence ceiling — caps the `1/(1-gamma^2)` blow-up near `gamma = 1`.
const GAMMA_MAX: f64 = 0.99;
/// Integer scale: costs are integerized for the integer min-cost-flow.
const SCALE: f64 = 1.0e4;
/// Half-width of the square window averaging the wrapped gradient into the
/// expected slope (7x7, SNAPHU's default).
const SLOPE_HALF_WINDOW: usize = 3;

/// Integer costs of a `+1` (`plus`) and `-1` (`minus`) cycle correction on
/// every edge of one gradient grid.
pub struct DirectedCosts {
    pub plus: Array2<i64>,
    pub minus: Array2<i64>,
}

/// Per-edge directed costs `(x, y)` aligned with the `ax`/`ay` gradient grids.
/// Every `CostMode` gets the same cost; config validation accepts only
/// `smooth` for the native backend (#160).
/// `x[i,j]` weights the horizontal edge between pixels `(i,j)`-`(i,j+1)`;
/// `y[i,j]` the vertical edge between `(i,j)`-`(i+1,j)`.
pub fn edge_costs(
    ax: &Array2<f64>,
    ay: &Array2<f64>,
    corr: ArrayView2<f32>,
    _mode: CostMode,
) -> (DirectedCosts, DirectedCosts) {
    let (rows, cols) = corr.dim();
    let precision_x = Array2::from_shape_fn((rows, cols - 1), |(i, j)| {
        precision(corr[(i, j)], corr[(i, j + 1)])
    });
    let precision_y = Array2::from_shape_fn((rows - 1, cols), |(i, j)| {
        precision(corr[(i, j)], corr[(i + 1, j)])
    });
    (directed(ax, &precision_x), directed(ay, &precision_y))
}

/// Directed costs of one gradient grid from its wrapped gradients and the
/// per-edge phase precision.
fn directed(gradient: &Array2<f64>, precision: &Array2<f64>) -> DirectedCosts {
    let deviation = gradient - &box_mean(gradient, SLOPE_HALF_WINDOW);
    let plus = Zip::from(&deviation)
        .and(precision)
        .map_collect(|&d, &p| cycle_cost(d, p));
    let minus = Zip::from(&deviation)
        .and(precision)
        .map_collect(|&d, &p| cycle_cost(-d, p));
    DirectedCosts { plus, minus }
}

/// CRLB phase precision `gamma^2/(1-gamma^2)` of the edge bounded by
/// coherences `a`, `b`.
fn precision(a: f32, b: f32) -> f64 {
    let g = (0.5 * (a as f64 + b as f64)).clamp(0.0, GAMMA_MAX);
    g * g / (1.0 - g * g)
}

/// Integerized marginal cost of a `+1` cycle on an edge whose wrapped gradient
/// sits `deviation` rad above the expected slope: `precision * (pi + deviation) / pi`,
/// floored at `MIN_WEIGHT`. With zero deviation it is the edge's precision.
fn cycle_cost(deviation: f64, precision: f64) -> i64 {
    let budget = (PI + deviation).max(0.0) / PI;
    (precision * budget * SCALE).max(MIN_WEIGHT).round() as i64
}

/// Mean over the `(2h+1)^2` window around each cell, clamped at the edges.
fn box_mean(field: &Array2<f64>, half: usize) -> Array2<f64> {
    let (rows, cols) = field.dim();
    let window =
        |center: usize, len: usize| center.saturating_sub(half)..(center + half + 1).min(len);
    let along_cols = Array2::from_shape_fn((rows, cols), |(i, j)| {
        let span = window(j, cols);
        let n = span.len() as f64;
        span.map(|c| field[(i, c)]).sum::<f64>() / n
    });
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        let span = window(i, rows);
        let n = span.len() as f64;
        span.map(|r| along_cols[(r, j)]).sum::<f64>() / n
    })
}

#[cfg(test)]
mod tests {
    use super::super::simplex::MinCostFlow;
    use super::{box_mean, cycle_cost, precision, PI};
    use ndarray::{array, Array2};

    /// Integerized edge cost at zero deviation from the expected slope.
    fn flat(a: f32, b: f32) -> i64 {
        cycle_cost(0.0, precision(a, b))
    }

    #[test]
    fn integer_floor_preserves_scaled_phase_precision() {
        assert_eq!(flat(0.2, 0.2), 417);
        assert_eq!(flat(0.6, 0.6), 5625);
        assert!(flat(0.6, 0.6) < flat(0.9, 0.9));
        assert_eq!(flat(0.0, 0.0), 1);
        assert_eq!(flat(-0.2, -0.2), 1);
        assert_eq!(flat(1.0, 1.0), flat(0.99, 0.99));
    }

    #[test]
    fn aliased_edge_is_cheap_to_correct_toward_the_slope() {
        let p = precision(0.8, 0.8);
        // Expected slope 2.5 rad, wrapped gradient aliased to 2.5 - 2pi.
        let aliased = (2.5 - 2.0 * PI) - 2.5;
        assert_eq!(cycle_cost(aliased, p), 1, "+1 restores the slope");
        assert!(cycle_cost(-aliased, p) > cycle_cost(0.0, p));
        // Opposite corrections share a fixed budget of two cycles' worth.
        let pair = cycle_cost(0.7, p) + cycle_cost(-0.7, p);
        assert!((pair - 2 * cycle_cost(0.0, p)).abs() <= 1);
    }

    #[test]
    fn box_mean_averages_a_clamped_window() {
        let field = array![[0.0, 3.0, 6.0], [3.0, 6.0, 9.0]];
        let mean = box_mean(&field, 1);
        assert_eq!(mean[(0, 0)], 3.0);
        assert_eq!(mean[(1, 1)], 4.5);
        let flat = Array2::from_elem((5, 4), 1.25);
        assert_eq!(box_mean(&flat, 3), flat);
    }

    #[test]
    fn residue_pair_uses_longer_less_coherent_route() {
        let mut flow = MinCostFlow::new(3);
        flow.set_supply(0, 1);
        flow.set_supply(2, -1);
        flow.add_arc(0, 2, flat(0.6, 0.6), 1);
        flow.add_arc(0, 1, flat(0.2, 0.2), 1);
        flow.add_arc(1, 2, flat(0.2, 0.2), 1);
        assert_eq!(flow.solve().expect("balanced residue pair"), vec![0, 1, 1]);
    }
}

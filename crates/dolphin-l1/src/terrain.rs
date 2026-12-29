//! Terrain geometry on a projected grid: slope, aspect, local incidence and the
//! downslope line-of-sight coefficient `C = ê·d̂`.
//!
//! Conventions:
//! - heights are metres on a north-up projected grid, gradients are `dz/dEast`,
//!   `dz/dNorth` (dimensionless);
//! - `ê` is the ground→sensor unit vector `(east, north, up)`, the STATIC sign;
//! - aspect is the compass direction the slope faces (its downslope horizontal
//!   direction), degrees clockwise from north;
//! - `d̂` is the unit steepest-descent vector including its vertical part, so
//!   `C` is the fraction of a downslope movement the line of sight sees
//!   (negative: downslope motion moves away from the sensor).

use ndarray::Array2;

/// Ground step over which heights are differenced for slope (m): the GLO-30
/// posting, so slope describes the DEM's own resolution on any output grid.
pub const SLOPE_BASELINE_M: f64 = 30.0;

/// Terrain geometry of one cell. Every field is NaN where the inputs are not
/// finite; aspect and `C` are NaN on exactly flat cells (no downslope direction).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainSample {
    /// Slope (deg).
    pub slope_deg: f64,
    /// Direction the slope faces (deg clockwise from north, `[0, 360)`).
    pub aspect_deg: f64,
    /// Angle between the surface normal and the line of sight (deg).
    pub local_incidence_deg: f64,
    /// `ê·d̂`: line-of-sight sensitivity to downslope motion.
    pub downslope_coefficient: f64,
}

impl TerrainSample {
    const NAN: Self = Self {
        slope_deg: f64::NAN,
        aspect_deg: f64::NAN,
        local_incidence_deg: f64::NAN,
        downslope_coefficient: f64::NAN,
    };
}

/// Terrain geometry from a height gradient `(dz/dEast, dz/dNorth)` and a
/// ground→sensor unit vector `(east, north, up)`.
pub fn terrain_sample(gradient: [f64; 2], los: [f64; 3]) -> TerrainSample {
    let [gx, gy] = gradient;
    if !(gx.is_finite() && gy.is_finite() && los.iter().all(|v| v.is_finite())) {
        return TerrainSample::NAN;
    }
    let tan_slope = gx.hypot(gy);
    let slope = tan_slope.atan();
    let normal_scale = (1.0 + tan_slope * tan_slope).sqrt();
    let cos_local = ((-gx * los[0] - gy * los[1] + los[2]) / normal_scale).clamp(-1.0, 1.0);
    let (aspect_deg, downslope_coefficient) = if tan_slope > 0.0 {
        let (he, hn) = (-gx / tan_slope, -gy / tan_slope);
        let (sin_b, cos_b) = slope.sin_cos();
        let c = los[0] * he * cos_b + los[1] * hn * cos_b - los[2] * sin_b;
        (he.atan2(hn).to_degrees().rem_euclid(360.0), c)
    } else {
        (f64::NAN, f64::NAN)
    };
    TerrainSample {
        slope_deg: slope.to_degrees(),
        aspect_deg,
        local_incidence_deg: cos_local.acos().to_degrees(),
        downslope_coefficient,
    }
}

/// Height gradients `(dz/dEast, dz/dNorth)` of `heights` on a north-up grid with
/// column spacing `dx` (> 0) and signed row spacing `dy` (< 0 north-up).
/// Heights are differenced across about [`SLOPE_BASELINE_M`] (at least one cell
/// either side); at the grid edge the difference is one-sided. A NaN height
/// makes the gradients that use it NaN.
pub fn height_gradients(heights: &Array2<f64>, dx: f64, dy: f64) -> (Array2<f64>, Array2<f64>) {
    let (rows, cols) = heights.dim();
    let half = |spacing: f64| ((0.5 * SLOPE_BASELINE_M / spacing.abs()).round() as usize).max(1);
    let (kx, ky) = (half(dx), half(dy));
    let mut gx = Array2::from_elem((rows, cols), f64::NAN);
    let mut gy = Array2::from_elem((rows, cols), f64::NAN);
    for r in 0..rows {
        for c in 0..cols {
            let (c0, c1) = (c.saturating_sub(kx), (c + kx).min(cols - 1));
            if c1 > c0 {
                gx[(r, c)] = (heights[(r, c1)] - heights[(r, c0)]) / ((c1 - c0) as f64 * dx);
            }
            let (r0, r1) = (r.saturating_sub(ky), (r + ky).min(rows - 1));
            if r1 > r0 {
                gy[(r, c)] = (heights[(r1, c)] - heights[(r0, c)]) / ((r1 - r0) as f64 * dy);
            }
        }
    }
    (gx, gy)
}

/// Terrain layers on a grid from heights and per-cell ground→sensor vectors.
pub struct TerrainLayers {
    /// Slope (deg).
    pub slope: Array2<f32>,
    /// Aspect (deg clockwise from north).
    pub aspect: Array2<f32>,
    /// Local incidence (deg).
    pub local_incidence: Array2<f32>,
    /// `ê·d̂`.
    pub downslope_coefficient: Array2<f32>,
}

/// [`terrain_sample`] for every cell of a grid.
pub fn terrain_layers(
    heights: &Array2<f64>,
    dx: f64,
    dy: f64,
    los: [&Array2<f64>; 3],
) -> TerrainLayers {
    let (gx, gy) = height_gradients(heights, dx, dy);
    let shape = heights.dim();
    let mut out = TerrainLayers {
        slope: Array2::from_elem(shape, f32::NAN),
        aspect: Array2::from_elem(shape, f32::NAN),
        local_incidence: Array2::from_elem(shape, f32::NAN),
        downslope_coefficient: Array2::from_elem(shape, f32::NAN),
    };
    for ((r, c), g) in gx.indexed_iter() {
        let s = terrain_sample(
            [*g, gy[(r, c)]],
            [los[0][(r, c)], los[1][(r, c)], los[2][(r, c)]],
        );
        out.slope[(r, c)] = s.slope_deg as f32;
        out.aspect[(r, c)] = s.aspect_deg as f32;
        out.local_incidence[(r, c)] = s.local_incidence_deg as f32;
        out.downslope_coefficient[(r, c)] = s.downslope_coefficient as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASC: [f64; 3] = [-0.578, -0.107, 0.809];
    const DESC: [f64; 3] = [0.578, -0.107, 0.809];

    fn facing(slope_deg: f64, aspect_deg: f64) -> [f64; 2] {
        let t = slope_deg.to_radians().tan();
        let a = aspect_deg.to_radians();
        // Downslope horizontal direction (sin a, cos a): the gradient points the other way.
        [-t * a.sin(), -t * a.cos()]
    }

    /// The review's worked values (validation-2026-12-08 M1, M2, M5).
    #[test]
    fn downslope_coefficient_matches_the_closed_form() {
        let c =
            |slope, aspect, los| terrain_sample(facing(slope, aspect), los).downslope_coefficient;
        assert!((c(14.0, 0.0, ASC) + 0.300).abs() < 1e-3);
        assert!((c(14.0, 0.0, DESC) + 0.300).abs() < 1e-3);
        assert!((c(14.0, 90.0, ASC) + 0.756).abs() < 1e-3);
        assert!((c(14.0, 90.0, DESC) - 0.365).abs() < 1e-3);
        assert!((c(14.0, 270.0, ASC) - 0.365).abs() < 1e-3);
        assert!((c(14.0, 180.0, ASC) + 0.092).abs() < 1e-3);
    }

    #[test]
    fn slope_aspect_and_local_incidence() {
        let s = terrain_sample(facing(14.0, 85.0), ASC);
        assert!((s.slope_deg - 14.0).abs() < 1e-9);
        assert!((s.aspect_deg - 85.0).abs() < 1e-9);
        // Flat ground: local incidence is the ellipsoid incidence, no aspect or C.
        let flat = terrain_sample([0.0, 0.0], ASC);
        assert!((flat.local_incidence_deg - ASC[2].acos().to_degrees()).abs() < 1e-9);
        assert!(flat.aspect_deg.is_nan() && flat.downslope_coefficient.is_nan());
        // A slope facing the sensor (east-down for ascending, looking west) lowers it.
        let toward = terrain_sample(facing(20.0, 270.0), ASC);
        assert!((toward.local_incidence_deg - (flat.local_incidence_deg - 20.0)).abs() < 1.0);
    }

    #[test]
    fn gradients_recover_a_plane() {
        // z = 0.1 x - 0.2 y on a 5 m × 10 m north-up grid.
        let (dx, dy) = (5.0, -10.0);
        let heights = Array2::from_shape_fn((20, 30), |(r, c)| {
            0.1 * (c as f64 * dx) - 0.2 * (r as f64 * dy)
        });
        let (gx, gy) = height_gradients(&heights, dx, dy);
        for v in gx.iter() {
            assert!((v - 0.1).abs() < 1e-9);
        }
        for v in gy.iter() {
            assert!((v + 0.2).abs() < 1e-9);
        }
    }
}

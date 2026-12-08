//! Terrain geometry on a projected grid: slope, aspect, local incidence and the
//! downslope line-of-sight coefficient `C = ê·d̂`, plus the area-projection
//! layover/shadow mask and area normalization factor (Small 2011, TGRS 49(8);
//! Shiroma et al. 2022, TGRS 60).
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

/// Layover/shadow mask values (OPERA encoding, shared with the profile mask).
pub mod mask {
    /// Visible.
    pub const CLEAR: u8 = 0;
    /// Shadow bit.
    pub const SHADOW: u8 = 1;
    /// Layover bit.
    pub const LAYOVER: u8 = 2;
    /// Outside the radar grid's valid window.
    pub const NODATA: u8 = 127;
}

/// Where one ground cell lands in the radar grid.
#[derive(Debug, Clone, Copy)]
pub struct RadarFootprint {
    /// Fractional radar line.
    pub line: f64,
    /// Fractional radar sample.
    pub sample: f64,
    /// Off-nadir look angle from the platform to the cell (rad).
    pub look_angle: f64,
}

/// Radar-grid spacings the area accumulation bins with.
#[derive(Debug, Clone, Copy)]
pub struct RadarSpacing {
    /// Slant-range spacing (m).
    pub range_m: f64,
    /// Azimuth spacing on the ground (m).
    pub azimuth_ground_m: f64,
    /// Ground posting the bins should cover (m), e.g. 30.
    pub bin_ground_m: f64,
}

/// Output of [`area_projection`].
pub struct AreaProjection {
    /// 0 clear, 1 shadow, 2 layover, 3 both, 127 outside.
    pub mask: Array2<u8>,
    /// `A_γ / A_β`: the DEM-integrated area projected normal to the line of
    /// sight per slant-plane reference area, so γ⁰ = β⁰ / factor. Flat ground
    /// gives `cot θ`.
    pub area_factor: Array2<f32>,
}

/// Jacobian determinant of (row, col) -> (line, sample) per cell, by central
/// differences, and the sign most cells share. A cell of the other sign folds in range.
fn fold_determinants(footprint: &Array2<Option<RadarFootprint>>) -> (Array2<f64>, f64) {
    let (rows, cols) = footprint.dim();
    let at = |r: usize, c: usize| footprint[(r, c)];
    let jacobian = |r: usize, c: usize| -> Option<f64> {
        let (r0, r1) = (r.saturating_sub(1), (r + 1).min(rows - 1));
        let (c0, c1) = (c.saturating_sub(1), (c + 1).min(cols - 1));
        let (a, b, p, q) = (at(r, c0)?, at(r, c1)?, at(r0, c)?, at(r1, c)?);
        let (dl_dc, ds_dc) = (b.line - a.line, b.sample - a.sample);
        let (dl_dr, ds_dr) = (q.line - p.line, q.sample - p.sample);
        Some(ds_dc * dl_dr - ds_dr * dl_dc)
    };
    let mut det = Array2::from_elem((rows, cols), f64::NAN);
    let mut signs = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            if let Some(j) = jacobian(r, c) {
                det[(r, c)] = j;
                signs.push(j.signum());
            }
        }
    }
    let scene_sign = if signs.iter().sum::<f64>() >= 0.0 {
        1.0
    } else {
        -1.0
    };
    (det, scene_sign)
}

/// Passive shadow: per radar line, ordered by range, a look angle below the largest
/// of any cell more than half a sample nearer.
fn passive_shadow(footprint: &Array2<Option<RadarFootprint>>) -> Array2<bool> {
    let (rows, cols) = footprint.dim();
    let mut order: Vec<usize> = (0..rows * cols)
        .filter(|&k| footprint[(k / cols, k % cols)].is_some())
        .collect();
    let key = |k: usize| {
        footprint[(k / cols, k % cols)].map_or((0, 0.0), |f| (f.line.round() as i64, f.sample))
    };
    order.sort_by(|&a, &b| {
        let (ka, kb) = (key(a), key(b));
        ka.0.cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
    });
    let mut passive = Array2::from_elem((rows, cols), false);
    let mut current_line = i64::MIN;
    let (mut max_look, mut max_sample) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for k in order {
        let Some(f) = footprint[(k / cols, k % cols)] else {
            continue;
        };
        let line = f.line.round() as i64;
        if line != current_line {
            current_line = line;
            (max_look, max_sample) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        if f.look_angle < max_look && f.sample > max_sample + 0.5 {
            passive[(k / cols, k % cols)] = true;
        }
        if f.look_angle > max_look {
            (max_look, max_sample) = (f.look_angle, f.sample);
        }
    }
    passive
}

/// Area-projection layover/shadow mask and area normalization factor.
///
/// Every ground cell (DEM facet on the grid, spacing `dx`, `dy`) is projected
/// into the radar grid (`footprint`, `None` outside the valid window):
/// - its area projected normal to the line of sight, `A_γ = |dx·dy|·(n̂·ê)·√(1+|∇z|²)`,
///   is splatted bilinearly into radar bins of about `bin_ground_m` on the
///   ground; the factor is the bin total over the bin's slant-plane area `A_β`;
/// - a cell whose ground→radar Jacobian has the opposite sign to the scene's
///   folds in range: it and every cell sharing a radar bin with a folded cell
///   are **layover**;
/// - a cell facing away from the sensor (`n̂·ê ≤ 0`, active) or whose look
///   angle is below that of a nearer cell on the same radar line (passive) is
///   **shadow**.
pub fn area_projection(
    footprint: &Array2<Option<RadarFootprint>>,
    gradients: (&Array2<f64>, &Array2<f64>),
    los: [&Array2<f64>; 3],
    dx: f64,
    dy: f64,
    spacing: RadarSpacing,
) -> AreaProjection {
    let (rows, cols) = footprint.dim();
    let (gx, gy) = gradients;
    let mut mask = Array2::from_elem((rows, cols), mask::NODATA);
    let mut area_factor = Array2::from_elem((rows, cols), f32::NAN);
    // Scene incidence from the median up component, for the bin size in range.
    let mut ups: Vec<f64> = los[2].iter().copied().filter(|u| u.is_finite()).collect();
    if ups.is_empty() {
        return AreaProjection { mask, area_factor };
    }
    ups.sort_by(f64::total_cmp);
    let sin_theta = (1.0 - ups[ups.len() / 2].powi(2)).max(1e-6).sqrt();
    let bin_samples = (spacing.bin_ground_m * sin_theta / spacing.range_m)
        .round()
        .max(1.0);
    let bin_lines = (spacing.bin_ground_m / spacing.azimuth_ground_m)
        .round()
        .max(1.0);
    let a_beta = spacing.range_m * bin_samples * spacing.azimuth_ground_m * bin_lines;
    let at = |r: usize, c: usize| footprint[(r, c)];

    let (det, scene_sign) = fold_determinants(footprint);

    // Bins in radar space.
    let bin_of = |f: RadarFootprint| (f.line / bin_lines - 0.5, f.sample / bin_samples - 0.5);
    let (mut l_max, mut s_max) = (0isize, 0isize);
    for f in footprint.iter().flatten() {
        let (bl, bs) = bin_of(*f);
        l_max = l_max.max(bl.floor() as isize + 2);
        s_max = s_max.max(bs.floor() as isize + 2);
    }
    let (nl, ns) = ((l_max.max(1)) as usize, (s_max.max(1)) as usize);
    let mut bin_area = Array2::<f64>::zeros((nl, ns));
    let mut folded_bin = Array2::from_elem((nl, ns), false);
    let corners = |bl: f64, bs: f64| {
        let (l0, s0) = (bl.floor(), bs.floor());
        let (wl, ws) = (bl - l0, bs - s0);
        [
            (l0, s0, (1.0 - wl) * (1.0 - ws)),
            (l0 + 1.0, s0, wl * (1.0 - ws)),
            (l0, s0 + 1.0, (1.0 - wl) * ws),
            (l0 + 1.0, s0 + 1.0, wl * ws),
        ]
    };
    let index = |l: f64, s: f64| -> Option<(usize, usize)> {
        (l >= 0.0 && s >= 0.0 && (l as usize) < nl && (s as usize) < ns)
            .then_some((l as usize, s as usize))
    };
    let cell_area = (dx * dy).abs();
    let projected = |r: usize, c: usize| -> f64 {
        -gx[(r, c)] * los[0][(r, c)] - gy[(r, c)] * los[1][(r, c)] + los[2][(r, c)]
    };
    for r in 0..rows {
        for c in 0..cols {
            let Some(f) = at(r, c) else { continue };
            let (bl, bs) = bin_of(f);
            let a_gamma = cell_area * projected(r, c);
            if a_gamma.is_finite() && a_gamma > 0.0 {
                for (l, s, w) in corners(bl, bs) {
                    if let Some(i) = index(l, s) {
                        bin_area[i] += w * a_gamma;
                    }
                }
            }
            if det[(r, c)] * scene_sign < 0.0 {
                if let Some(i) = index(bl.round(), bs.round()) {
                    folded_bin[i] = true;
                }
            }
        }
    }

    let passive = passive_shadow(footprint);

    for r in 0..rows {
        for c in 0..cols {
            let Some(f) = at(r, c) else { continue };
            let (bl, bs) = bin_of(f);
            let mut value = mask::CLEAR;
            let mut factor = 0.0;
            for (l, s, w) in corners(bl, bs) {
                if let Some(i) = index(l, s) {
                    factor += w * bin_area[i];
                }
            }
            if let Some(i) = index(bl.round(), bs.round()) {
                if folded_bin[i] {
                    value |= mask::LAYOVER;
                }
            }
            if det[(r, c)] * scene_sign < 0.0 {
                value |= mask::LAYOVER;
            }
            let facing = projected(r, c);
            if facing.is_nan() || facing <= 0.0 || passive[(r, c)] {
                value |= mask::SHADOW;
            }
            mask[(r, c)] = value;
            area_factor[(r, c)] = (factor / a_beta) as f32;
        }
    }
    AreaProjection { mask, area_factor }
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

    /// Flat ground: no mask, and the factor is cot θ. A ridge steeper than the
    /// look angle facing the sensor folds (layover); its back slope steeper than
    /// the grazing angle is shadow.
    #[test]
    fn area_projection_flags_layover_and_shadow_on_a_ridge() {
        // A 1-D cross-track scene: right-looking from the west (sensor at -x),
        // θ = 40°, range spacing 2 m, azimuth spacing 10 m, ground cells 5 m.
        let theta = 40_f64.to_radians();
        let (rows, cols, dx, dy) = (30usize, 400usize, 5.0, -10.0);
        let height = |c: usize| -> f64 {
            let x = c as f64 * dx;
            // Foreslope 60° facing the sensor (steeper than θ: layover), back slope 70°
            // facing away (steeper than the 50° grazing angle: shadow).
            if (1000.0..1030.0).contains(&x) {
                (x - 1000.0) * 60_f64.to_radians().tan()
            } else if (1030.0..1060.0).contains(&x) {
                30.0 * 60_f64.to_radians().tan() - (x - 1030.0) * 70_f64.to_radians().tan()
            } else {
                0.0
            }
            .max(0.0)
        };
        let heights = Array2::from_shape_fn((rows, cols), |(_, c)| height(c));
        let (gx, gy) = height_gradients(&heights, dx, dy);
        // Sensor far to the west at elevation angle 90° - θ: ê = (-sin θ, 0, cos θ).
        let e = Array2::from_elem((rows, cols), -theta.sin());
        let n = Array2::zeros((rows, cols));
        let u = Array2::from_elem((rows, cols), theta.cos());
        // Plane-wave geometry: slant range = x sin θ - z cos θ; look angle grows
        // with x cos θ + z sin θ (distance across the beam).
        let footprint = Array2::from_shape_fn((rows, cols), |(r, c)| {
            let (x, z) = (c as f64 * dx, heights[(r, c)]);
            Some(RadarFootprint {
                line: r as f64,
                sample: (x * theta.sin() - z * theta.cos()) / 2.0,
                look_angle: (x * theta.cos() + z * theta.sin()) * 1e-6,
            })
        });
        let out = area_projection(
            &footprint,
            (&gx, &gy),
            [&e, &n, &u],
            dx,
            dy,
            RadarSpacing {
                range_m: 2.0,
                azimuth_ground_m: 10.0,
                bin_ground_m: 30.0,
            },
        );
        let row = 15;
        // Flat ground far from the ridge.
        assert_eq!(out.mask[(row, 20)], mask::CLEAR);
        let cot = theta.cos() / theta.sin();
        let f = f64::from(out.area_factor[(row, 20)]);
        assert!(
            (f - cot).abs() / cot < 0.1,
            "flat factor {f} vs cot θ {cot}"
        );
        // The 60° foreslope facing the sensor (west) is steeper than θ = 40°: layover.
        assert_ne!(out.mask[(row, 203)] & mask::LAYOVER, 0);
        // The 70° back slope is steeper than the grazing angle 50°: shadow.
        assert_ne!(out.mask[(row, 208)] & mask::SHADOW, 0);
        // Ground just behind the ridge foot is passively shadowed.
        assert_ne!(out.mask[(row, 213)] & mask::SHADOW, 0);
        assert_eq!(out.mask[(row, 380)], mask::CLEAR);
    }
}

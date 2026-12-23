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

use std::collections::HashMap;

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

/// The terrain along one integer radar line (a zero-Doppler profile), ordered by
/// range: sample positions and the running maximum look angle up to each.
#[derive(Default)]
struct LineProfile {
    samples: Vec<f64>,
    horizon: Vec<f64>,
}

impl LineProfile {
    /// Largest look angle of the profile strictly nearer than `sample`.
    fn horizon_before(&self, sample: f64) -> f64 {
        match self.samples.partition_point(|&s| s < sample) {
            0 => f64::NEG_INFINITY,
            n => self.horizon[n - 1],
        }
    }
}

/// Points where the ground edge `a`-`b` crosses an integer radar line,
/// interpolated linearly along the edge.
fn line_crossings(a: RadarFootprint, b: RadarFootprint) -> impl Iterator<Item = RadarFootprint> {
    let (low, high) = (a.line.min(b.line), a.line.max(b.line));
    let span = b.line - a.line;
    // A constant-line edge adds nothing: its cells on an integer line are added directly.
    let crosses = span != 0.0 && span.is_finite();
    (low.ceil() as i64..=high.floor() as i64)
        .filter(move |_| crosses)
        .map(move |line| {
            let t = (line as f64 - a.line) / span;
            RadarFootprint {
                line: line as f64,
                sample: a.sample + t * (b.sample - a.sample),
                look_angle: a.look_angle + t * (b.look_angle - a.look_angle),
            }
        })
}

/// Zero-Doppler profiles at every integer radar line the footprint covers,
/// traced through the ground grid: cells lying on a line, plus the crossings of
/// each row and column edge with it.
fn line_profiles(footprint: &Array2<Option<RadarFootprint>>) -> HashMap<i64, LineProfile> {
    let (rows, cols) = footprint.dim();
    let mut points: Vec<RadarFootprint> = footprint
        .iter()
        .flatten()
        .filter(|f| f.line.fract() == 0.0)
        .copied()
        .collect();
    for ((r, c), f) in footprint.indexed_iter() {
        let Some(a) = *f else { continue };
        let neighbours = [
            (r + 1 < rows).then(|| (r + 1, c)),
            (c + 1 < cols).then(|| (r, c + 1)),
        ];
        for b in neighbours
            .into_iter()
            .flatten()
            .filter_map(|at| footprint[at])
        {
            points.extend(line_crossings(a, b));
        }
    }
    points.sort_by(|a, b| {
        a.line
            .total_cmp(&b.line)
            .then(a.sample.total_cmp(&b.sample))
    });
    let mut profiles: HashMap<i64, LineProfile> = HashMap::new();
    for p in points {
        let profile = profiles.entry(p.line as i64).or_default();
        let running = profile
            .horizon
            .last()
            .map_or(p.look_angle, |m| m.max(p.look_angle));
        profile.samples.push(p.sample);
        profile.horizon.push(running);
    }
    profiles
}

/// Passive shadow: a look angle below the largest of any terrain more than half
/// a sample nearer on the same zero-Doppler profile. A cell between radar lines
/// takes the two bracketing profiles' horizons, interpolated linearly in azimuth;
/// with one of them missing (scene edge) it takes the other.
fn passive_shadow(footprint: &Array2<Option<RadarFootprint>>) -> Array2<bool> {
    let profiles = line_profiles(footprint);
    let horizon =
        |line: i64, sample: f64| profiles.get(&line).map(|p| p.horizon_before(sample - 0.5));
    footprint.mapv(|f| {
        let Some(f) = f else { return false };
        let lower = f.line.floor();
        let weight = f.line - lower;
        let bracket = (
            horizon(lower as i64, f.sample),
            horizon(lower as i64 + 1, f.sample),
        );
        let blocking = match bracket {
            (Some(near), _) if weight == 0.0 => near,
            (Some(near), Some(far)) => (1.0 - weight) * near + weight * far,
            (Some(one), None) | (None, Some(one)) => one,
            (None, None) => f64::NEG_INFINITY,
        };
        f.look_angle < blocking
    })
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
///   angle is below that of nearer terrain on the same zero-Doppler profile
///   (passive) is **shadow**.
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

    /// Plane-wave scene on a north-up grid whose track is rotated by a
    /// Sentinel-1-like heading, so ground cells land on fractional radar lines.
    /// Height is a cross-track ridge (30° foreslope over 120 m, 70° back slope)
    /// plus an along-track undulation (15 m amplitude, 280 m wavelength). The
    /// undulation is constant along every zero-Doppler profile, so it casts no
    /// shadow: the only true shadow is the ridge's, analytically
    /// `x_top < x < x_top + H tan θ` across track.
    struct RotatedRidge {
        footprint: Array2<Option<RadarFootprint>>,
        gradients: (Array2<f64>, Array2<f64>),
        los: [Array2<f64>; 3],
        /// Cross-track x (positive away from the sensor) and along-track y (m).
        ground: Array2<(f64, f64)>,
    }

    const RIDGE_FOOT_M: f64 = 1000.0;
    const RIDGE_TOP_M: f64 = 1120.0;
    const RIDGE_THETA_DEG: f64 = 40.0;
    const RIDGE_CELL_M: f64 = 5.0;
    const RIDGE_HEADING_DEG: f64 = 12.0;
    const RIDGE_SHAPE: (usize, usize) = (240, 400);
    const RIDGE_AZIMUTH_M: f64 = 14.0;

    /// Grid (east, north) of a cross-track, along-track point.
    fn ridge_grid_position(x: f64, y: f64) -> (f64, f64) {
        let heading = RIDGE_HEADING_DEG.to_radians();
        (
            x * heading.cos() + y * heading.sin(),
            -x * heading.sin() + y * heading.cos(),
        )
    }

    /// Whether the DEM holds the zero-Doppler profiles bracketing `(x, y)`
    /// from `x_near` out to `x`: where a profile leaves the grid, the terrain
    /// that would shadow a cell is missing and the truth is undefined.
    fn ridge_profiles_on_grid(x_near: f64, x: f64, y: f64) -> bool {
        let (rows, cols) = RIDGE_SHAPE;
        let inside = |(east, north): (f64, f64)| {
            (0.0..=(cols - 1) as f64 * RIDGE_CELL_M).contains(&east)
                && (-((rows - 1) as f64) * RIDGE_CELL_M..=0.0).contains(&north)
        };
        [y - RIDGE_AZIMUTH_M, y + RIDGE_AZIMUTH_M]
            .into_iter()
            .flat_map(|y| [(x_near, y), (x, y)])
            .all(|(x, y)| inside(ridge_grid_position(x, y)))
    }

    fn ridge_height() -> f64 {
        (RIDGE_TOP_M - RIDGE_FOOT_M) * 30_f64.to_radians().tan()
    }

    fn ridge_profile(x: f64) -> f64 {
        let rise = (x - RIDGE_FOOT_M) * 30_f64.to_radians().tan();
        let fall = ridge_height() - (x - RIDGE_TOP_M) * 70_f64.to_radians().tan();
        match x {
            x if x < RIDGE_FOOT_M => 0.0,
            x if x < RIDGE_TOP_M => rise,
            _ => fall.max(0.0),
        }
    }

    fn rotated_ridge() -> RotatedRidge {
        let theta = RIDGE_THETA_DEG.to_radians();
        let heading = RIDGE_HEADING_DEG.to_radians();
        let ((rows, cols), dx, dy) = (RIDGE_SHAPE, RIDGE_CELL_M, -RIDGE_CELL_M);
        let (range_m, azimuth_m) = (2.3, RIDGE_AZIMUTH_M);
        let ground = |r: usize, c: usize| {
            let (east, north) = (c as f64 * dx, r as f64 * dy);
            (
                east * heading.cos() - north * heading.sin(),
                east * heading.sin() + north * heading.cos(),
            )
        };
        let undulation = |y: f64| 15.0 * (std::f64::consts::TAU * y / 280.0).sin();
        let heights = Array2::from_shape_fn((rows, cols), |(r, c)| {
            let (x, y) = ground(r, c);
            ridge_profile(x) + undulation(y)
        });
        let gradients = height_gradients(&heights, dx, dy);
        let footprint = Array2::from_shape_fn((rows, cols), |(r, c)| {
            let ((x, y), z) = (ground(r, c), heights[(r, c)]);
            Some(RadarFootprint {
                line: (y + 1500.0) / azimuth_m,
                sample: (x * theta.sin() - z * theta.cos()) / range_m,
                look_angle: (x * theta.cos() + z * theta.sin()) * 1e-6,
            })
        });
        let los = [
            Array2::from_elem((rows, cols), -theta.sin() * heading.cos()),
            Array2::from_elem((rows, cols), theta.sin() * heading.sin()),
            Array2::from_elem((rows, cols), theta.cos()),
        ];
        RotatedRidge {
            footprint,
            gradients,
            los,
            ground: Array2::from_shape_fn((rows, cols), |(r, c)| ground(r, c)),
        }
    }

    /// Issue #292: the passive-shadow test must compare cells along true
    /// zero-Doppler profiles. Grouping by rounded radar line mixes azimuths
    /// half a line apart, so the undulation reads as scattered false shadow.
    /// Contract: outside one-cell bands at the analytic shadow edges (and the
    /// slope half-baseline around the ridge top, where the smoothed gradient
    /// blurs the active test), and over cells whose bracketing profiles the DEM
    /// holds back to the ridge, the shadow bit equals the analytic shadow
    /// exactly: no false positives, no misses.
    #[test]
    fn passive_shadow_follows_true_azimuth_profiles() {
        let scene = rotated_ridge();
        let theta = RIDGE_THETA_DEG.to_radians();
        let shadow_end = RIDGE_TOP_M + ridge_height() * theta.tan();
        let out = area_projection(
            &scene.footprint,
            (&scene.gradients.0, &scene.gradients.1),
            [&scene.los[0], &scene.los[1], &scene.los[2]],
            RIDGE_CELL_M,
            -RIDGE_CELL_M,
            RadarSpacing {
                range_m: 2.3,
                azimuth_ground_m: 14.0,
                bin_ground_m: 30.0,
            },
        );
        let near_edge = |x: f64| {
            (x - RIDGE_TOP_M).abs() < 0.5 * SLOPE_BASELINE_M
                || (x - shadow_end).abs() < RIDGE_CELL_M
        };
        let x_near = |x: f64| x.min(RIDGE_TOP_M) - SLOPE_BASELINE_M;
        let (mut false_positives, mut misses) = (0usize, 0usize);
        let (mut scored, mut shadowed) = (0usize, 0usize);
        for (at, &(x, y)) in scene.ground.indexed_iter() {
            if near_edge(x) || !ridge_profiles_on_grid(x_near(x), x, y) {
                continue;
            }
            let truth = x > RIDGE_TOP_M && x < shadow_end;
            scored += 1;
            shadowed += usize::from(truth);
            let flagged = out.mask[at] & mask::SHADOW != 0;
            false_positives += usize::from(flagged && !truth);
            misses += usize::from(truth && !flagged);
        }
        assert!(
            scored > 80_000 && shadowed > 1_000,
            "{scored} scored, {shadowed} shadowed"
        );
        assert_eq!(
            (false_positives, misses),
            (0, 0),
            "false positives / misses over {scored} cells"
        );
    }
}

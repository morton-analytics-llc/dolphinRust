//! The Sentinel-1 timing corrections on COMPASS's coarse radar grid.
//!
//! Port of COMPASS `utils/lut.py` (`cumulative_correction_luts`): every
//! correction is evaluated on a radar grid of [`RANGE_STEP`] ×
//! [`AZIMUTH_STEP`], on the ground points ISCE3's `topo` finds there, and
//! `geocodeSlc` reads it bilinearly. A target outside the grid is not
//! corrected: the grid ends before the burst does, and ISCE3 applies a table
//! only where it `contains` the target.

use dolphin_corrections::ionosphere::IonexMaps;
use dolphin_corrections::solid_earth_tide::{tide_bodies, tide_displacement_enu_at};
use ndarray::Array2;
use rayon::prelude::*;

use crate::dem::Dem;
use crate::error::{L1Error, Result};
use crate::geometry::{dot, enu_basis, geo2rdr, norm, sub, topo_row, GroundPoint, LookSide};
use crate::orbit::Orbit;
use crate::rslc::Lut2d;
use crate::safe::S1Burst;
use crate::tops::TimingCorrections;

/// Slant-range spacing of the grid (m; COMPASS `lut_spacing` in OPERA's run
/// configuration).
pub const RANGE_STEP: f64 = 120.0;
/// Azimuth spacing of the grid (s).
pub const AZIMUTH_STEP: f64 = 0.028;
/// Slant-range spacing the solid earth tide is evaluated at (m).
const TIDE_RANGE_STEP: f64 = 5_000.0;

/// The corrections of one burst, one table per effect and the two sums.
pub struct CorrectionGrid {
    /// Added to the zero-Doppler azimuth time (s): −(bistatic + FM mismatch).
    pub azimuth: Lut2d,
    /// Added to the geometric slant range (m).
    pub range: Lut2d,
    /// Bistatic azimuth delay (s).
    pub bistatic_delay: Array2<f64>,
    /// Azimuth FM-rate mismatch (s).
    pub fm_rate_mismatch: Array2<f64>,
    /// Doppler-induced slant-range shift (m).
    pub doppler_range_shift: Array2<f64>,
    /// Slant-range solid earth tide (m).
    pub tide: Array2<f64>,
    /// Slant-range ionospheric delay (m); zero without a map.
    pub ionosphere: Array2<f64>,
    /// Static slant-range tropospheric delay (m).
    pub troposphere: Array2<f64>,
}

/// Azimuth times and slant ranges of the grid (s1-reader `_steps_to_vecs`).
pub(crate) fn axes(burst: &S1Burst, orbit: &Orbit, azimuth_step: f64) -> (Vec<f64>, Vec<f64>) {
    let start = orbit.seconds(burst.sensing_start);
    let rows = (burst.lines as f64 * burst.azimuth_time_interval / azimuth_step) as usize;
    let cols = (burst.samples as f64 * burst.range_pixel_spacing() / RANGE_STEP) as usize;
    let near = burst.starting_range();
    (
        (0..rows).map(|i| start + i as f64 * azimuth_step).collect(),
        (0..cols).map(|j| near + j as f64 * RANGE_STEP).collect(),
    )
}

impl CorrectionGrid {
    /// Evaluate every correction of `burst` on its `orbit` and `dem`.
    pub fn new(
        burst: &S1Burst,
        orbit: &Orbit,
        dem: &Dem,
        corrections: &TimingCorrections,
        ionosphere: Option<&IonexMaps>,
    ) -> Result<Self> {
        let (times, ranges) = axes(burst, orbit, AZIMUTH_STEP);
        let shape = (times.len(), ranges.len());
        let reference = dem.mean_height();
        let ground: Vec<GroundPoint> = times
            .par_iter()
            .map(|&t| {
                topo_row(
                    &orbit.state(t)?,
                    LookSide::Right,
                    &ranges,
                    |lon, lat| dem.height(lon, lat).unwrap_or(reference),
                    reference,
                )
            })
            .collect::<Result<Vec<_>>>()?
            .concat();
        let ground = Array2::from_shape_vec(shape, ground).map_err(crate::error::product)?;

        let mut grid = Self {
            azimuth: table(&times, &ranges),
            range: table(&times, &ranges),
            bistatic_delay: Array2::zeros(shape),
            fm_rate_mismatch: Array2::zeros(shape),
            doppler_range_shift: Array2::zeros(shape),
            tide: tide(burst, orbit, &ground)?,
            ionosphere: Array2::zeros(shape),
            troposphere: Array2::zeros(shape),
        };
        for (i, &t) in times.iter().enumerate() {
            let platform = orbit.state(t)?;
            for (j, &range) in ranges.iter().enumerate() {
                let point = &ground[[i, j]];
                let at = [i, j];
                let look = sub(platform.position, point.ecef);
                let up = enu_basis(point.lat, point.lon)[2];
                let incidence = (dot(look, up).abs() / norm(look)).acos();
                grid.bistatic_delay[at] = corrections.bistatic_delay(range);
                grid.fm_rate_mismatch[at] =
                    corrections.fm_rate_mismatch(t, j as f64 * RANGE_STEP, point.ecef, &platform);
                grid.doppler_range_shift[at] = corrections.doppler_range_shift(t, range);
                grid.troposphere[at] = corrections.static_troposphere(point.height, incidence);
                if let Some(maps) = ionosphere {
                    grid.ionosphere[at] = crate::gim::slant_delay(
                        maps,
                        burst.sensing_mid(),
                        point.lat.to_degrees(),
                        point.lon.to_degrees(),
                        incidence,
                        burst.radar_frequency,
                    )
                    .ok_or_else(|| {
                        L1Error::Product("the ionosphere map does not cover the burst".into())
                    })?;
                }
                grid.azimuth.values[at] = -(grid.bistatic_delay[at] + grid.fm_rate_mismatch[at]);
                grid.range.values[at] = grid.doppler_range_shift[at]
                    + grid.tide[at]
                    + grid.ionosphere[at]
                    + grid.troposphere[at];
            }
        }
        Ok(grid)
    }

    /// The azimuth time and slant range the target at (`t`, `range`) is
    /// sampled at. The range table is read at the corrected time, as
    /// `geocodeSlc` does.
    pub fn apply(&self, t: f64, range: f64) -> (f64, f64) {
        let shift = |table: &Lut2d, t: f64| {
            if table.contains(t, range) {
                table.eval(t, range)
            } else {
                0.0
            }
        };
        let t = t + shift(&self.azimuth, t);
        (t, range + shift(&self.range, t))
    }
}

pub(crate) fn table(times: &[f64], ranges: &[f64]) -> Lut2d {
    Lut2d {
        times: times.to_vec(),
        ranges: ranges.to_vec(),
        values: Array2::zeros((times.len(), ranges.len())),
    }
}

/// Slant-range change the solid earth tide makes, evaluated every 5 km of
/// slant range (and as many grid rows) and resized to the grid (COMPASS
/// `solid_earth_tides`, `enu2rgaz`).
fn tide(burst: &S1Burst, orbit: &Orbit, ground: &Array2<GroundPoint>) -> Result<Array2<f64>> {
    let bodies = tide_bodies(burst.sensing_start.naive_utc());
    let every = (TIDE_RANGE_STEP / RANGE_STEP).round() as usize;
    let mid = orbit.seconds(burst.sensing_mid());
    let sparse = ground.slice(ndarray::s![..;every, ..;every]);
    let mut values = Array2::zeros(sparse.dim());
    for (value, point) in values.iter_mut().zip(sparse.iter()) {
        let enu = tide_displacement_enu_at(
            &bodies,
            point.lon.to_degrees(),
            point.lat.to_degrees(),
            point.height,
        );
        let basis = enu_basis(point.lat, point.lon);
        let displaced = std::array::from_fn(|k| {
            point.ecef[k] + (0..3).map(|axis| enu[axis] * basis[axis][k]).sum::<f64>()
        });
        *value = geo2rdr(displaced, orbit, mid)?.slant_range
            - geo2rdr(point.ecef, orbit, mid)?.slant_range;
    }
    Ok(resize(&values, ground.dim()))
}

/// Bilinear resize with pixel-centre alignment and edge values held
/// (scikit-image `resize` with `order=1, mode="edge"` when enlarging).
fn resize(values: &Array2<f64>, (rows, cols): (usize, usize)) -> Array2<f64> {
    let position = |i: usize, from: usize, to: usize| {
        let x = ((i as f64 + 0.5) * from as f64 / to as f64 - 0.5).clamp(0.0, (from - 1) as f64);
        let low = (x as usize).min(from.saturating_sub(2));
        (low, (low + 1).min(from - 1), x - low as f64)
    };
    let (from_rows, from_cols) = values.dim();
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        let (r0, r1, wr) = position(i, from_rows, rows);
        let (c0, c1, wc) = position(j, from_cols, cols);
        (1.0 - wr) * ((1.0 - wc) * values[[r0, c0]] + wc * values[[r0, c1]])
            + wr * ((1.0 - wc) * values[[r1, c0]] + wc * values[[r1, c1]])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Values from `skimage.transform.resize(a, (4, 6), order=1, mode="edge",
    /// anti_aliasing=True, preserve_range=True)`.
    #[test]
    fn resize_matches_scikit_image() {
        let resized = resize(&array![[0.0, 3.0, 6.0], [4.0, 7.0, 10.0]], (4, 6));
        let first = [0.0, 0.75, 2.25, 3.75, 5.25, 6.0];
        for (i, offset) in [0.0, 1.0, 3.0, 4.0].into_iter().enumerate() {
            for (j, value) in first.into_iter().enumerate() {
                assert!((resized[[i, j]] - value - offset).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_target_outside_the_grid_is_not_corrected() {
        let shape = (2, 2);
        let filled = |value: f64| Lut2d {
            times: vec![0.0, 1.0],
            ranges: vec![100.0, 200.0],
            values: Array2::from_elem(shape, value),
        };
        let zero = || Array2::zeros(shape);
        let grid = CorrectionGrid {
            azimuth: filled(-0.25),
            range: filled(3.0),
            bistatic_delay: zero(),
            fm_rate_mismatch: zero(),
            doppler_range_shift: zero(),
            tide: zero(),
            ionosphere: zero(),
            troposphere: zero(),
        };
        assert_eq!(grid.apply(0.5, 150.0), (0.25, 153.0));
        assert_eq!(grid.apply(1.1, 150.0), (1.1, 150.0));
        // Corrected out of the grid: the range table no longer applies.
        assert_eq!(grid.apply(0.1, 150.0), (-0.15, 150.0));
    }
}

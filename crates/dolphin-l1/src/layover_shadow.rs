//! Layover and shadow on a radar grid: a port of ISCE3 v0.25.24
//! `Topo::setLayoverShadow` (`cxx/isce3/geometry/Topo.cpp`), the mask in the
//! OPERA RTC-S1 and NISAR GCOV products.
//!
//! Each line's ground points are resampled evenly across track at twice the
//! range sampling. Going outward, a point seen under a smaller elevation angle
//! than one before it is in shadow; a point out of order between cross-track
//! distance and slant range is laid over.

use ndarray::{Array2, ArrayViewMut1, Axis};
use rayon::prelude::*;

use crate::covariance::RadarGrid;
use crate::dem::Dem;
use crate::error::{L1Error, Result};
use crate::geometry::{cross, dot, llh_to_ecef, norm, sub, topo_row, LookSide};
use crate::orbit::Orbit;

/// Shadow bit of the mask.
pub const SHADOW: u8 = 1;
/// Layover bit of the mask.
pub const LAYOVER: u8 = 2;

/// [`SHADOW`] and [`LAYOVER`] bits of every sample of `radar`.
///
/// # Errors
/// An orbit that does not cover the grid, or ranges that miss the ground.
pub fn layover_shadow(radar: &RadarGrid, orbit: &Orbit, dem: &Dem) -> Result<Array2<u8>> {
    let mut mask = Array2::zeros((radar.lines, radar.samples));
    if radar.samples < 2 {
        return Ok(mask);
    }
    let ranges: Vec<f64> = (0..radar.samples)
        .map(|j| radar.starting_range + j as f64 * radar.range_spacing)
        .collect();
    let mean = dem.mean_height();
    let height = |lon: f64, lat: f64| dem.height(lon, lat).unwrap_or(mean);
    mask.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(line, row)| {
            let platform = orbit.state(radar.start + line as f64 * radar.line_interval)?;
            let ground = topo_row(&platform, radar.look, &ranges, height, mean)?;
            let nadir = platform.position.map(|v| -v);
            let axis = cross(nadir, platform.velocity);
            let side = match radar.look {
                LookSide::Right => 1.0,
                LookSide::Left => -1.0,
            } / norm(axis);
            let mut points: Vec<[f64; 3]> = ground
                .iter()
                .map(|p| {
                    let across = side * dot(sub(p.ecef, platform.position), axis);
                    [across, p.lon.to_degrees(), p.lat.to_degrees()]
                })
                .collect();
            points.sort_by(|a, b| a[0].total_cmp(&b[0]));
            let see = |lon: f64, lat: f64| {
                let target = llh_to_ecef(lat.to_radians(), lon.to_radians(), height(lon, lat));
                let look = sub(platform.position, target);
                let range = norm(look);
                let cosine = dot(platform.position, look) / (norm(platform.position) * range);
                (range, cosine.acos())
            };
            mask_line(&points, see, radar, row);
            Ok::<_, L1Error>(())
        })?;
    Ok(mask)
}

/// Mark one line from its ground points `(cross-track distance, lon, lat)`,
/// sorted by distance. `see` gives the slant range and elevation angle of a
/// surface point.
fn mask_line(
    points: &[[f64; 3]],
    see: impl Fn(f64, f64) -> (f64, f64),
    radar: &RadarGrid,
    mut mask: ArrayViewMut1<u8>,
) {
    let count = 2 * points.len();
    let first = points[0][0];
    let step = (points[points.len() - 1][0] - first) / (count - 1) as f64;
    let mut next = 1;
    let mut steepest = f64::NEG_INFINITY;
    // (slant range, cross-track distance, flags)
    let mut samples: Vec<(f64, f64, u8)> = (0..count)
        .map(|i| {
            let across = first + i as f64 * step;
            while next + 1 < points.len() && points[next][0] <= across {
                next += 1;
            }
            let ([near, lon0, lat0], [far, lon1, lat1]) = (points[next - 1], points[next]);
            let (a, b) = (
                (far - across) / (far - near),
                (across - near) / (far - near),
            );
            let (range, elevation) = see(lon0 * a + lon1 * b, lat0 * a + lat1 * b);
            let hidden = steepest >= elevation;
            if !hidden {
                steepest = elevation;
            }
            (range, across, if hidden { SHADOW } else { 0 })
        })
        .collect();
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut farthest = samples[0].1;
    for sample in &mut samples[1..] {
        if sample.1 <= farthest {
            sample.2 |= LAYOVER;
        } else {
            farthest = sample.1;
        }
    }
    let mut nearest = samples[count - 1].1;
    for sample in samples[..count - 1].iter_mut().rev() {
        if sample.1 >= nearest {
            sample.2 |= LAYOVER;
        } else {
            nearest = sample.1;
        }
    }
    for (range, _, flags) in samples.into_iter().filter(|s| s.2 != 0) {
        let at = ((range - radar.starting_range) / radar.range_spacing).round();
        if at >= 0.0 && at < mask.len() as f64 {
            mask[at as usize] |= flags;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    /// A flat-Earth line seen from `ALTITUDE` with terrain `height(across)`,
    /// where "longitude" is the cross-track distance.
    fn masked(height: impl Fn(f64) -> f64) -> Array1<u8> {
        const ALTITUDE: f64 = 700e3;
        let see = |across: f64, _: f64| {
            let down = ALTITUDE - height(across);
            (across.hypot(down), across.atan2(down))
        };
        let points: Vec<[f64; 3]> = (0..400).map(|i| [500e3 + 25.0 * f64::from(i); 3]).collect();
        let near = see(points[0][0], 0.0).0;
        let radar = RadarGrid {
            start: 0.0,
            line_interval: 1.0,
            starting_range: near - 1000.0,
            range_spacing: 15.0,
            lines: 1,
            samples: 800,
            look: LookSide::Right,
        };
        let mut mask = Array1::zeros(radar.samples);
        mask_line(&points, see, &radar, mask.view_mut());
        mask
    }

    #[test]
    fn a_steep_ridge_lays_over_and_casts_shadow() {
        assert!(masked(|_| 0.0).iter().all(|&m| m == 0));
        let ridge = |a: f64| (1500.0 - 2.5 * (a - 505e3).abs()).max(0.0);
        let mask = masked(ridge);
        let first = |bit: u8| mask.iter().position(|m| m & bit != 0);
        assert!(
            first(LAYOVER) < first(SHADOW),
            "{:?} {:?}",
            first(LAYOVER),
            first(SHADOW)
        );
        assert!(first(LAYOVER).is_some());
    }
}

//! Terrain-corrected polarimetric backscatter of one acquisition from raw
//! Level-1 data, as OPERA RTC-S1 v1.0.5 (`src/rtc/rtc_s1_single_job.py`) and
//! NISAR GCOV (ISCE3 v0.25.24, `nisar/workflows/gcov.py`) make it with their
//! default settings: gamma nought by area projection, every channel and
//! cross term on one grid.

use ndarray::{Array2, ArrayView2};
use num_complex::Complex32;
use rayon::prelude::*;

use crate::correction_grid::{axes, table};
use crate::covariance::{
    area_factors, geocode_covariance, radar_window, Covariance, RadarGrid, Scene,
};
use crate::dem::Dem;
use crate::error::{L1Error, Result};
use crate::geometry::{dot, enu_basis, norm, sub, topo_row, LookSide};
use crate::grid::GeoGrid;
use crate::nisar_tec::TecCorrections;
use crate::orbit::Orbit;
use crate::rslc::{Lut2d, Rslc, RslcBand};
use crate::safe::S1Burst;
use crate::tops::TimingCorrections;

/// Ground cells per output cell and axis in the area factor (`dem_upsampling`).
const DEM_UPSAMPLING: usize = 2;
/// Smallest area factor used for Sentinel-1 (`rtc_min_value_db: -30`).
const S1_MIN_FACTOR: f32 = 1e-3;
/// Spacing of the Sentinel-1 timing corrections (m; `correction_lut_*_spacing_in_meters`).
const S1_CORRECTION_STEP: f64 = 120.0;
/// Earth radius that turns the azimuth spacing into time (RTC `compute_correction_lut`).
const EARTH_RADIUS: f64 = 6_371_000.0;

/// Gamma-nought covariance of the polarisations of one Sentinel-1 burst, or
/// `None` when `grid` misses it.
///
/// Noise is removed from each sample's power and its phase kept, so the
/// diagonal is RTC-S1's backscatter. Samples outside the burst's valid window
/// are left out. Shadow is not: RTC-S1 hands ISCE3 both the valid samples and
/// the shadow mask, and ISCE3 then applies only the first. Its extent is a
/// layer of its own ([`crate::layover_shadow`]).
///
/// # Errors
/// Missing calibration, or unreadable samples.
pub fn sentinel1_backscatter(
    channels: &[S1Burst],
    orbit: &Orbit,
    dem: &Dem,
    grid: &GeoGrid,
) -> Result<Option<Covariance>> {
    let Some(burst) = channels.first() else {
        return Err(L1Error::Product("no polarisation to geocode".into()));
    };
    let shifts = S1Shifts::new(burst, orbit, dem)?;
    let scene = Scene {
        orbit,
        dem,
        shift: &|time, range| shifts.at(time, range),
    };
    let radar = RadarGrid {
        start: orbit.seconds(burst.sensing_start),
        line_interval: burst.azimuth_time_interval,
        starting_range: burst.starting_range(),
        range_spacing: burst.range_pixel_spacing(),
        lines: burst.lines,
        samples: burst.samples,
        look: LookSide::Right,
    };
    let Some(window) = radar_window(&scene, &radar, grid)? else {
        return Ok(None);
    };
    let [line0, sample0, lines, samples] = window;
    let images = channels
        .iter()
        .map(|channel| calibrated_window(channel, window))
        .collect::<Result<Vec<_>>>()?;
    let radar = radar.window(line0, sample0, lines, samples);
    let factors = area_factors(&scene, radar, grid, DEM_UPSAMPLING)?;
    let valid = |line: usize, sample: usize| {
        (burst.first_valid_line..burst.last_valid_line).contains(&(line + line0))
            && (burst.first_valid_sample..=burst.last_valid_sample).contains(&(sample + sample0))
            && factors.gamma[(line, sample)] >= S1_MIN_FACTOR
    };
    let views: Vec<ArrayView2<Complex32>> = images.iter().map(Array2::view).collect();
    geocode_covariance(&scene, radar, grid, &views, &factors, &valid).map(Some)
}

/// Samples of `burst` in beta nought with the thermal noise power removed (RTC
/// `apply_slc_corrections` with a complex output).
fn calibrated_window(
    burst: &S1Burst,
    [line0, sample0, lines, samples]: [usize; 4],
) -> Result<Array2<Complex32>> {
    let (Some(beta), Some(radiometry)) = (burst.beta_nought, &burst.radiometry) else {
        return Err(L1Error::Product(format!(
            "{} has no calibration annotation",
            burst.polarization
        )));
    };
    let mut image = burst.read_window(line0, sample0, lines, samples)?;
    ndarray::Zip::indexed(&mut image).par_for_each(|(i, j), value| {
        let power = f64::from(value.norm_sqr());
        let noise = radiometry.noise_power((line0 + i) as f64, (sample0 + j) as f64);
        let kept = (power - noise).max(0.0);
        let scale = if power > 0.0 {
            (kept / power).sqrt() / beta
        } else {
            0.0
        };
        *value *= scale as f32;
    });
    Ok(image)
}

/// RTC-S1's timing corrections: bistatic delay in azimuth, static
/// troposphere in range (`compute_correction_lut`).
struct S1Shifts {
    azimuth: Lut2d,
    range: Lut2d,
}

impl S1Shifts {
    fn new(burst: &S1Burst, orbit: &Orbit, dem: &Dem) -> Result<Self> {
        let corrections = TimingCorrections::new(burst, orbit)?;
        let middle = orbit.positions.len() / 2;
        let step = S1_CORRECTION_STEP * norm(orbit.positions[middle])
            / (norm(orbit.velocities[middle]) * EARTH_RADIUS);
        let (times, ranges) = axes(burst, orbit, step);
        let mean = dem.mean_height();
        let (mut azimuth, mut range) = (table(&times, &ranges), table(&times, &ranges));
        let rows = times
            .par_iter()
            .map(|&time| {
                let platform = orbit.state(time)?;
                let height = |lon, lat| dem.height(lon, lat).unwrap_or(mean);
                let ground = topo_row(&platform, LookSide::Right, &ranges, height, mean)?;
                Ok(ground
                    .iter()
                    .map(|point| {
                        let look = sub(platform.position, point.ecef);
                        let up = enu_basis(point.lat, point.lon)[2];
                        let incidence = (dot(look, up).abs() / norm(look)).acos();
                        corrections.static_troposphere(point.height, incidence)
                    })
                    .collect::<Vec<f64>>())
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, row) in rows.iter().enumerate() {
            for (j, &delay) in row.iter().enumerate() {
                azimuth.values[(i, j)] = -corrections.bistatic_delay(ranges[j]);
                range.values[(i, j)] = delay;
            }
        }
        Ok(Self { azimuth, range })
    }

    fn at(&self, time: f64, range: f64) -> (f64, f64) {
        shift(&self.azimuth, &self.range, time, range)
    }
}

/// Azimuth and range corrections at a radar position, the range table read at
/// the corrected time; zero outside the tables.
fn shift(azimuth: &Lut2d, slant: &Lut2d, time: f64, range: f64) -> (f64, f64) {
    let read = |lut: &Lut2d, time: f64| {
        if lut.contains(time, range) {
            lut.eval(time, range)
        } else {
            0.0
        }
    };
    let dt = read(azimuth, time);
    (dt, read(slant, time + dt))
}

/// Gamma-nought covariance of `polarizations` of one NISAR band, or `None`
/// when `grid` misses it. RSLC samples are already in beta nought.
///
/// # Errors
/// Unreadable samples, or an orbit that does not cover the scene.
pub fn nisar_backscatter(
    rslc: &Rslc,
    band: &RslcBand,
    polarizations: &[String],
    dem: &Dem,
    grid: &GeoGrid,
    tec: Option<&TecCorrections>,
) -> Result<Option<Covariance>> {
    let scene = Scene {
        orbit: &rslc.orbit,
        dem,
        shift: &|time, range| {
            tec.map_or((0.0, 0.0), |tec| {
                shift(&tec.azimuth, &tec.range, time, range)
            })
        },
    };
    let radar = RadarGrid {
        start: rslc.first_line_time,
        line_interval: rslc.line_spacing,
        starting_range: band.starting_range,
        range_spacing: band.range_spacing,
        lines: rslc.lines,
        samples: band.samples,
        look: rslc.look_side,
    };
    let Some([line0, sample0, lines, samples]) = radar_window(&scene, &radar, grid)? else {
        return Ok(None);
    };
    let images = polarizations
        .iter()
        .map(|pol| rslc.read_window(band.frequency, pol, (line0, sample0), (lines, samples)))
        .collect::<Result<Vec<_>>>()?;
    let radar = radar.window(line0, sample0, lines, samples);
    let factors = area_factors(&scene, radar, grid, DEM_UPSAMPLING)?;
    let views: Vec<ArrayView2<Complex32>> = images.iter().map(Array2::view).collect();
    geocode_covariance(&scene, radar, grid, &views, &factors, &|_, _| true).map(Some)
}

//! Solid-earth-tide displacement and its line-of-sight range effect.
//!
//! The lunar and solar tidal potential deforms the solid Earth by up to ~30 cm
//! radially. It is ground motion rather than a propagation delay, but it enters
//! a repeat-pass measurement the same way, so it is modelled here as an
//! equivalent **range delay**. The workflow negates it to positive-toward LOS
//! displacement before [`apply::subtract_delay`](crate::apply).
//!
//! # Model
//!
//! Dennis Milbert's `solid.for`, the program `pysolid` wraps and OPERA's
//! CSLC-S1 and DISP-S1 take their tides from. It follows IERS Conventions
//! (2003) §7.1.2 (`dehanttideinel.f`): degree 2 and 3 with latitude-dependent
//! Love numbers, the out-of-phase and `l⁽¹⁾` terms, and the frequency-dependent
//! diurnal and long-period corrections of tables 7.5a and 7.5b. The permanent
//! tide is not restored. Pole tide and ocean loading are not part of it.
//!
//! Sun and Moon come from Montenbruck & Gill, *Satellite Orbits* (2000),
//! §3.3.2, rotated to Earth-fixed axes by the Greenwich hour angle.

use chrono::{NaiveDate, NaiveDateTime, Timelike};
use ndarray::Array2;
use rayon::prelude::*;

use crate::geometry::LosGeometry;

/// GRS80 first eccentricity squared and semi-major axis (m).
const GRS80_E2: f64 = 6.694_380_022_903_416e-3;
const GRS80_A_M: f64 = 6_378_137.0;
/// Equatorial radius of the tidal expansion (m).
const EARTH_RADIUS_M: f64 = 6_378_136.55;
/// Mass of the Sun and Moon over the Earth's.
const SUN_MASS_RATIO: f64 = 332_945.943_062;
const MOON_MASS_RATIO: f64 = 0.012_300_034;
/// `TT − TAI` (s).
const TT_MINUS_TAI_S: f64 = 32.184;
/// Obliquity of the J2000 ecliptic (deg).
const OBLIQUITY_DEG: f64 = 23.439_291_11;
/// Precession of the equinox since J2000 (deg per Julian century).
const PRECESSION_DEG: f64 = 1.3972;

/// IERS 2003 table 7.5a, diurnal band: multipliers of s, h, p, N′ and p_s, then
/// radial in/out-of-phase and transverse in/out-of-phase amplitudes (mm).
#[rustfmt::skip]
const DIURNAL: [[f64; 9]; 31] = [
    [-3.0, 0.0, 2.0, 0.0, 0.0, -0.01, -0.01, 0.0, 0.0],
    [-3.0, 2.0, 0.0, 0.0, 0.0, -0.01, -0.01, 0.0, 0.0],
    [-2.0, 0.0, 1.0, -1.0, 0.0, -0.02, -0.01, 0.0, 0.0],
    [-2.0, 0.0, 1.0, 0.0, 0.0, -0.08, 0.0, 0.01, 0.01],
    [-2.0, 2.0, -1.0, 0.0, 0.0, -0.02, -0.01, 0.0, 0.0],
    [-1.0, 0.0, 0.0, -1.0, 0.0, -0.1, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0, 0.0, -0.51, 0.0, -0.02, 0.03],
    [-1.0, 2.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0],
    [0.0, -2.0, 1.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0, 0.0, 0.02, 0.01, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0, 0.0, 0.01, 0.0, 0.0, 0.0],
    [0.0, 2.0, -1.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0],
    [1.0, -3.0, 0.0, 0.0, 1.0, -0.06, 0.0, 0.0, 0.0],
    [1.0, -2.0, 0.0, 1.0, 0.0, 0.01, 0.0, 0.0, 0.0],
    [1.0, -2.0, 0.0, 0.0, 0.0, -1.23, -0.07, 0.06, 0.01],
    [1.0, -1.0, 0.0, 0.0, -1.0, 0.02, 0.0, 0.0, 0.0],
    [1.0, -1.0, 0.0, 0.0, 1.0, 0.04, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, -1.0, 0.0, -0.22, 0.01, 0.01, 0.0],
    [1.0, 0.0, 0.0, 0.0, 0.0, 12.0, -0.78, -0.67, -0.03],
    [1.0, 0.0, 0.0, 1.0, 0.0, 1.73, -0.12, -0.1, 0.0],
    [1.0, 0.0, 0.0, 2.0, 0.0, -0.04, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0, -1.0, -0.5, -0.01, 0.03, 0.0],
    [1.0, 1.0, 0.0, 0.0, 1.0, 0.01, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 1.0, -1.0, -0.01, 0.0, 0.0, 0.0],
    [1.0, 2.0, -2.0, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0],
    [1.0, 2.0, 0.0, 0.0, 0.0, -0.11, 0.01, 0.01, 0.0],
    [2.0, -2.0, 1.0, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0],
    [2.0, 0.0, -1.0, 0.0, 0.0, -0.02, 0.02, 0.0, 0.01],
    [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01],
    [3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.01, 0.0, 0.0],
];

/// IERS 2003 table 7.5b, long-period band: multipliers of s, h, p, N′ and p_s,
/// then radial and transverse in-phase, radial and transverse out-of-phase
/// amplitudes (mm).
#[rustfmt::skip]
const LONG_PERIOD: [[f64; 9]; 5] = [
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.47, 0.23, 0.16, 0.07],
    [0.0, 2.0, 0.0, 0.0, 0.0, -0.2, -0.12, -0.11, -0.05],
    [1.0, 0.0, -1.0, 0.0, 0.0, -0.11, -0.08, -0.09, -0.04],
    [2.0, 0.0, 0.0, 0.0, 0.0, -0.13, -0.11, -0.15, -0.07],
    [2.0, 0.0, 0.0, 1.0, 0.0, -0.05, -0.05, -0.06, -0.03],
];

type Vec3 = [f64; 3];

/// A perturbing body: Earth-fixed unit vector and tidal scale factors.
#[derive(Debug, Clone, Copy)]
struct Body {
    direction: Vec3,
    /// `(M/M_⊕) R_E⁴/R³` (m), and the same times `R_E/R` for degree 3.
    degree_2: f64,
    degree_3: f64,
}

impl Body {
    fn new(position: Vec3, mass_ratio: f64) -> Self {
        let distance = dot(position, position).sqrt();
        let degree_2 = mass_ratio * EARTH_RADIUS_M * (EARTH_RADIUS_M / distance).powi(3);
        Self {
            direction: position.map(|v| v / distance),
            degree_2,
            degree_3: degree_2 * (EARTH_RADIUS_M / distance),
        }
    }
}

/// Everything the tide takes from the instant: the Sun and Moon and the
/// astronomical arguments. A whole frame shares one.
#[derive(Debug, Clone, Copy)]
pub struct TideBodies {
    bodies: [Body; 2],
    /// Lunar time τ and the arguments s, h, p, N′, p_s (deg).
    tau: f64,
    arguments: [f64; 5],
}

/// The Sun and Moon at `utc`, taken to the whole second as `pysolid` does.
#[must_use]
pub fn tide_bodies(utc: NaiveDateTime) -> TideBodies {
    let day = (utc.date() - modified_julian_epoch()).num_days() as f64;
    let seconds = f64::from(utc.time().num_seconds_from_midnight());
    let seconds_tt = seconds + tai_minus_utc(day) + TT_MINUS_TAI_S;
    let mjd_tt = day + seconds_tt / 86_400.0;
    let hour_angle = greenwich_hour_angle(day, seconds / 86_400.0);
    let t = (mjd_tt - 51_544.5) / 36_525.0;
    // The tidal arguments count centuries from midnight, 1 January 2000.
    let (tau, arguments) = tidal_arguments((mjd_tt - 51_544.0) / 36_525.0, mjd_tt.fract() * 24.0);
    TideBodies {
        bodies: [
            Body::new(to_earth_fixed(sun_position(t), hour_angle), SUN_MASS_RATIO),
            Body::new(
                to_earth_fixed(moon_position(t), hour_angle),
                MOON_MASS_RATIO,
            ),
        ],
        tau,
        arguments,
    }
}

/// Solid-earth-tide displacement of one station, in local east/north/up meters.
///
/// `utc` is the acquisition time, `lon_deg`/`lat_deg` the station's geodetic
/// position and `height_m` its ellipsoidal height.
#[must_use]
pub fn tide_displacement_enu(
    utc: NaiveDateTime,
    lon_deg: f64,
    lat_deg: f64,
    height_m: f64,
) -> Vec3 {
    tide_displacement_enu_at(&tide_bodies(utc), lon_deg, lat_deg, height_m)
}

/// [`tide_displacement_enu`] against pre-computed [`tide_bodies`]
/// (`solid.for`, `detide`).
#[must_use]
pub fn tide_displacement_enu_at(
    tide: &TideBodies,
    lon_deg: f64,
    lat_deg: f64,
    height_m: f64,
) -> Vec3 {
    let station = Station::new(geodetic_to_ecef(lon_deg, lat_deg, height_m));
    let mut total = station.frequency_dependent(tide);
    for body in &tide.bodies {
        for term in [
            station.in_phase(body),
            station.out_of_phase_diurnal(body),
            station.out_of_phase_semidiurnal(body),
            station.latitude_dependent(body),
        ] {
            total = add(total, term);
        }
    }
    ecef_to_enu(total, lon_deg, lat_deg)
}

/// A station's geocentric direction.
struct Station {
    direction: Vec3,
    sin_lat: f64,
    cos_lat: f64,
    sin_lon: f64,
    cos_lon: f64,
}

impl Station {
    fn new(position: Vec3) -> Self {
        let direction = position.map(|v| v / dot(position, position).sqrt());
        let cos_lat = direction[0].hypot(direction[1]);
        Self {
            direction,
            sin_lat: direction[2],
            cos_lat,
            sin_lon: direction[1] / cos_lat,
            cos_lon: direction[0] / cos_lat,
        }
    }

    /// Earth-fixed vector of a radial, east and north displacement.
    fn displacement(&self, radial: f64, east: f64, north: f64) -> Vec3 {
        [
            radial * self.cos_lon * self.cos_lat
                - east * self.sin_lon
                - north * self.sin_lat * self.cos_lon,
            radial * self.sin_lon * self.cos_lat + east * self.cos_lon
                - north * self.sin_lat * self.sin_lon,
            radial * self.sin_lat + north * self.cos_lat,
        ]
    }

    /// Body direction along the station's meridian and across it:
    /// `(x cos λ + y sin λ, x sin λ − y cos λ)`.
    fn meridian(&self, body: &Body) -> (f64, f64) {
        let [x, y, _] = body.direction;
        (
            x * self.cos_lon + y * self.sin_lon,
            x * self.sin_lon - y * self.cos_lon,
        )
    }

    /// The same with doubled angles, for the semidiurnal band:
    /// `((x² − y²) cos 2λ + 2xy sin 2λ, (x² − y²) sin 2λ − 2xy cos 2λ)`.
    fn doubled(&self, body: &Body) -> (f64, f64) {
        let [x, y, _] = body.direction;
        let cos_2 = self.cos_lon.powi(2) - self.sin_lon.powi(2);
        let sin_2 = 2.0 * self.cos_lon * self.sin_lon;
        let (difference, product) = (x * x - y * y, 2.0 * x * y);
        (
            difference * cos_2 + product * sin_2,
            difference * sin_2 - product * cos_2,
        )
    }

    /// Degree 2 and 3 with latitude-dependent `h₂`, `l₂`.
    fn in_phase(&self, body: &Body) -> Vec3 {
        const H3: f64 = 0.292;
        const L3: f64 = 0.015;
        let latitude = 1.0 - 1.5 * self.cos_lat * self.cos_lat;
        let h2 = 0.6078 - 0.0006 * latitude;
        let l2 = 0.0847 + 0.0002 * latitude;
        let c = dot(self.direction, body.direction);
        let radial_2 = 3.0 * (h2 / 2.0 - l2) * c * c - h2 / 2.0;
        let radial_3 = 2.5 * (H3 - 3.0 * L3) * c.powi(3) + 1.5 * (L3 - H3) * c;
        let toward_2 = 3.0 * l2 * c;
        let toward_3 = 1.5 * L3 * (5.0 * c * c - 1.0);
        std::array::from_fn(|i| {
            body.degree_2 * (toward_2 * body.direction[i] + radial_2 * self.direction[i])
                + body.degree_3 * (toward_3 * body.direction[i] + radial_3 * self.direction[i])
        })
    }

    /// Mantle inelasticity, diurnal band (`st1idiu`).
    fn out_of_phase_diurnal(&self, body: &Body) -> Vec3 {
        const DH: f64 = -0.0025;
        const DL: f64 = -0.0007;
        let (along, across) = self.meridian(body);
        let scale = -3.0 * body.degree_2 * body.direction[2];
        self.displacement(
            scale * DH * self.sin_lat * self.cos_lat * across,
            scale * DL * self.sin_lat * along,
            scale * DL * (self.cos_lat.powi(2) - self.sin_lat.powi(2)) * across,
        )
    }

    /// Mantle inelasticity, semidiurnal band (`st1isem`).
    fn out_of_phase_semidiurnal(&self, body: &Body) -> Vec3 {
        const DH: f64 = -0.0022;
        const DL: f64 = -0.0007;
        let (along, across) = self.doubled(body);
        self.displacement(
            -0.75 * DH * self.cos_lat.powi(2) * body.degree_2 * across,
            -1.5 * DL * self.cos_lat * body.degree_2 * along,
            1.5 * DL * self.sin_lat * self.cos_lat * body.degree_2 * across,
        )
    }

    /// The `l⁽¹⁾` latitude dependence, both bands (`st1l1`).
    fn latitude_dependent(&self, body: &Body) -> Vec3 {
        const DIURNAL_L1: f64 = 0.0012;
        const SEMIDIURNAL_L1: f64 = 0.0024;
        let (sin, cos) = (self.sin_lat, self.cos_lat);
        let (along, across) = self.meridian(body);
        let diurnal = 3.0 * DIURNAL_L1 * body.degree_2 * body.direction[2];
        let (along_2, across_2) = self.doubled(body);
        let semidiurnal = -1.5 * SEMIDIURNAL_L1 * body.degree_2;
        self.displacement(
            0.0,
            diurnal * sin * (cos * cos - sin * sin) * across
                + semidiurnal * sin * sin * cos * across_2,
            -diurnal * sin * sin * along + semidiurnal * sin * cos * along_2,
        )
    }

    /// Frequency dependence of the Love numbers (`step2diu`, `step2lon`).
    fn frequency_dependent(&self, tide: &TideBodies) -> Vec3 {
        let (sin, cos) = (self.sin_lat, self.cos_lat);
        let longitude = self.direction[1].atan2(self.direction[0]);
        let phase =
            |row: &[f64; 9]| -> f64 { (0..5).map(|k| row[k] * tide.arguments[k]).sum::<f64>() };
        let (mut radial, mut east, mut north) = (0.0, 0.0, 0.0);
        for row in &DIURNAL {
            let (s, c) = ((tide.tau + phase(row)).to_radians() + longitude).sin_cos();
            radial += 2.0 * sin * cos * (row[5] * s + row[6] * c);
            north += (cos * cos - sin * sin) * (row[7] * s + row[8] * c);
            east += sin * (row[7] * c - row[8] * s);
        }
        for row in &LONG_PERIOD {
            let (s, c) = phase(row).to_radians().sin_cos();
            radial += (3.0 * sin * sin - 1.0) / 2.0 * (row[5] * c + row[7] * s);
            north += 2.0 * cos * sin * (row[6] * c + row[8] * s);
        }
        self.displacement(radial / 1e3, east / 1e3, north / 1e3)
    }
}

/// Equivalent **range delay** (meters) of the solid earth tide on the frame grid:
/// the increase in apparent sensor→ground range, i.e. `−(Δr · l̂)` for the
/// ground→sensor LOS unit vector `l̂`. Ground moving toward the sensor shortens
/// the range, so an uplift under a near-vertical look yields a negative delay —
/// the workflow must negate this range effect to apparent positive-toward LOS
/// displacement before calling [`apply::subtract_delay`](crate::apply).
///
/// `lonlat` supplies each pixel's geodetic (lon, lat) in degrees; `los` supplies
/// its ground→sensor unit vector. Ellipsoidal height is taken as zero: the tidal
/// model takes only the station's direction, as pysolid does.
#[must_use]
pub fn tide_range_delay_grid(
    utc: NaiveDateTime,
    lonlat: &LonLatGrid,
    los: &LosGeometry,
) -> Array2<f64> {
    // The ephemeris depends only on time, so it is computed once for the frame
    // rather than per pixel — it dominates the per-pixel cost otherwise.
    let bodies = tide_bodies(utc);
    let (rows, cols) = los.up.dim();
    let values: Vec<f64> = (0..rows * cols)
        .into_par_iter()
        .map(|index| {
            let (row, col) = (index / cols, index % cols);
            let (lon, lat) = lonlat.at(row, col);
            let enu = tide_displacement_enu_at(&bodies, lon, lat, 0.0);
            let toward_sensor = enu[0] * los.east[(row, col)]
                + enu[1] * los.north[(row, col)]
                + enu[2] * los.up[(row, col)];
            -toward_sensor
        })
        .collect();
    Array2::from_shape_vec((rows, cols), values).expect("tide grid shape")
}

/// Per-pixel geodetic (lon, lat) in degrees, bilinearly interpolated from the four
/// frame corners.
///
/// The tide varies by ~5 mm across a 100 km frame, so a single frame-centre sample
/// (what the coarse IONEX path uses) would discard a real gradient. A full
/// per-pixel CRS transform is not needed either: within one projected zone the
/// lon/lat ↔ x/y map departs from bilinear by tens of meters over 100 km, and
/// tens of meters of position error is worth ~0.003 mm of tide.
#[derive(Debug, Clone)]
pub struct LonLatGrid {
    /// (lon, lat) at the corners, in row-major order: top-left, top-right,
    /// bottom-left, bottom-right.
    corners: [[f64; 2]; 4],
    rows: usize,
    cols: usize,
}

impl LonLatGrid {
    /// Build from the four corner (lon, lat) pairs, row-major: top-left,
    /// top-right, bottom-left, bottom-right.
    #[must_use]
    pub fn from_corners(corners: [[f64; 2]; 4], rows: usize, cols: usize) -> Self {
        Self {
            corners,
            rows,
            cols,
        }
    }

    /// Interpolated (lon, lat) at a pixel.
    #[must_use]
    pub fn at(&self, row: usize, col: usize) -> (f64, f64) {
        let fy = interpolation_fraction(row, self.rows);
        let fx = interpolation_fraction(col, self.cols);
        let blend = |k: usize| {
            let top = self.corners[0][k] + fx * (self.corners[1][k] - self.corners[0][k]);
            let bottom = self.corners[2][k] + fx * (self.corners[3][k] - self.corners[2][k]);
            top + fy * (bottom - top)
        };
        (blend(0), blend(1))
    }
}

/// Position along an axis in `[0, 1]`; a single-pixel axis sits at the start.
fn interpolation_fraction(index: usize, extent: usize) -> f64 {
    match extent > 1 {
        true => index as f64 / (extent - 1) as f64,
        false => 0.0,
    }
}

/// Day zero of the modified Julian date.
fn modified_julian_epoch() -> NaiveDate {
    NaiveDate::from_ymd_opt(1858, 11, 17).expect("a calendar date")
}

/// Leap seconds on modified Julian day `day`, over the years of the missions
/// this crate corrects.
fn tai_minus_utc(day: f64) -> f64 {
    match day {
        d if d >= 57_754.0 => 37.0,
        d if d >= 57_204.0 => 36.0,
        d if d >= 56_109.0 => 35.0,
        d if d >= 54_832.0 => 34.0,
        _ => 33.0,
    }
}

/// Lunar time τ at `hour` (TT) and the arguments s, h, p, N′, p_s (deg), `t`
/// Julian centuries after 2000.
fn tidal_arguments(t: f64, hour: f64) -> (f64, [f64; 5]) {
    let polynomial = |c: [f64; 5]| c.iter().rev().fold(0.0, |sum, &c| sum * t + c);
    let s = polynomial([
        218.316_645_63,
        481_267.881_94,
        -0.001_466_388_9,
        1.851_39e-6,
        0.0,
    ]);
    let tau = hour * 15.0
        + polynomial([280.460_618_4, 36_000.770_053_6, 0.000_387_93, -2.58e-8, 0.0])
        - s;
    let precession = polynomial([0.0, 1.396_971_278, 0.000_308_889, 2.1e-8, 7e-9]);
    let h = polynomial([
        280.466_45,
        36_000.769_748_9,
        0.000_303_222_22,
        2e-8,
        -6.54e-9,
    ]);
    let p = polynomial([
        83.353_243_12,
        4_069.013_635_25,
        -0.010_321_722_22,
        -1.249_91e-5,
        5.263e-8,
    ]);
    let node = polynomial([
        234.955_444_99,
        1_934.136_261_97,
        -0.002_075_611_11,
        -2.139_44e-6,
        1.65e-8,
    ]);
    let perihelion = polynomial([
        282.937_340_98,
        1.719_457_666_67,
        0.000_456_888_89,
        -1.778e-8,
        -3.34e-9,
    ]);
    (
        tau % 360.0,
        [s + precession, h, p, node, perihelion].map(|angle| angle % 360.0),
    )
}

/// Geocentric equatorial position of the Moon (m), `t` Julian centuries (TT)
/// after J2000 (Montenbruck & Gill eq. 3.47-3.51).
fn moon_position(t: f64) -> Vec3 {
    let l0 = 218.316_17 + 481_267.880_88 * t - PRECESSION_DEG * t;
    let l = 134.962_92 + 477_198.867_53 * t;
    let lp = 357.525_43 + 35_999.049_44 * t;
    let f = 93.272_83 + 483_202.018_73 * t;
    let d = 297.850_27 + 445_267.111_35 * t;
    // Sums of `amplitude · sin(angle)`, amplitudes in arc seconds.
    let series = |terms: &[(f64, f64)]| -> f64 {
        terms
            .iter()
            .map(|(a, x)| a / 3600.0 * x.to_radians().sin())
            .sum()
    };
    let longitude = l0
        + series(&[
            (22_640.0, l),
            (769.0, 2.0 * l),
            (-4586.0, l - 2.0 * d),
            (2370.0, 2.0 * d),
            (-668.0, lp),
            (-412.0, 2.0 * f),
            (-212.0, 2.0 * l - 2.0 * d),
            (-206.0, l + lp - 2.0 * d),
            (192.0, l + 2.0 * d),
            (-165.0, lp - 2.0 * d),
            (148.0, l - lp),
            (-125.0, d),
            (-110.0, l + lp),
            (-55.0, 2.0 * f - 2.0 * d),
        ]);
    let q = series(&[(412.0, 2.0 * f), (541.0, lp)]);
    let latitude = series(&[
        (18_520.0, f + longitude - l0 + q),
        (-526.0, f - 2.0 * d),
        (44.0, l + f - 2.0 * d),
        (-31.0, -l + f - 2.0 * d),
        (-25.0, -2.0 * l + f),
        (-23.0, lp + f - 2.0 * d),
        (21.0, -l + f),
        (11.0, -lp + f - 2.0 * d),
    ]);
    let distance_km = 385_000.0
        + [
            (-20_905.0, l),
            (-3699.0, 2.0 * d - l),
            (-2956.0, 2.0 * d),
            (-570.0, 2.0 * l),
            (246.0, 2.0 * l - 2.0 * d),
            (-205.0, lp - 2.0 * d),
            (-171.0, l + 2.0 * d),
            (-152.0, l + lp - 2.0 * d),
        ]
        .iter()
        .map(|(a, x): &(f64, f64)| a * x.to_radians().cos())
        .sum::<f64>();
    ecliptic_to_equatorial(longitude + PRECESSION_DEG * t, latitude, distance_km * 1e3)
}

/// Geocentric equatorial position of the Sun (m), `t` Julian centuries (TT)
/// after J2000 (Montenbruck & Gill eq. 3.43-3.46).
fn sun_position(t: f64) -> Vec3 {
    let anomaly_deg = 357.5256 + 35_999.049 * t;
    let m = anomaly_deg.to_radians();
    let distance = (149.619 - 2.499 * m.cos() - 0.021 * (2.0 * m).cos()) * 1e9;
    let longitude = 282.94
        + anomaly_deg
        + (6892.0 * m.sin() + 72.0 * (2.0 * m).sin()) / 3600.0
        + PRECESSION_DEG * t;
    ecliptic_to_equatorial(longitude, 0.0, distance)
}

fn ecliptic_to_equatorial(longitude_deg: f64, latitude_deg: f64, distance: f64) -> Vec3 {
    let (sin_lon, cos_lon) = longitude_deg.to_radians().sin_cos();
    let (sin_lat, cos_lat) = latitude_deg.to_radians().sin_cos();
    let (sin_e, cos_e) = OBLIQUITY_DEG.to_radians().sin_cos();
    let (y, z) = (distance * sin_lon * cos_lat, distance * sin_lat);
    [
        distance * cos_lon * cos_lat,
        cos_e * y - sin_e * z,
        cos_e * z + sin_e * y,
    ]
}

/// Greenwich hour angle (rad) `fraction` of a day into modified Julian day
/// `day` (UTC).
fn greenwich_hour_angle(day: f64, fraction: f64) -> f64 {
    let days = (day - 51_544.0) + (fraction - 0.5);
    (280.460_618_375_04 + 360.985_647_366_286_2 * days)
        .rem_euclid(360.0)
        .to_radians()
}

/// Rotate equatorial axes to Earth-fixed by the Greenwich hour `angle`.
fn to_earth_fixed([x, y, z]: Vec3, angle: f64) -> Vec3 {
    let (sin, cos) = angle.sin_cos();
    [cos * x + sin * y, cos * y - sin * x, z]
}

/// Geodetic (lon, lat, ellipsoidal height) → GRS80 ECEF meters.
fn geodetic_to_ecef(lon_deg: f64, lat_deg: f64, height_m: f64) -> Vec3 {
    let (lon, lat) = (lon_deg.to_radians(), lat_deg.to_radians());
    let prime_vertical = GRS80_A_M / (1.0 - GRS80_E2 * lat.sin() * lat.sin()).sqrt();
    [
        (prime_vertical + height_m) * lat.cos() * lon.cos(),
        (prime_vertical + height_m) * lat.cos() * lon.sin(),
        (prime_vertical * (1.0 - GRS80_E2) + height_m) * lat.sin(),
    ]
}

/// ECEF vector → local east/north/up at a geodetic (lon, lat).
fn ecef_to_enu(vector: Vec3, lon_deg: f64, lat_deg: f64) -> Vec3 {
    let (lon, lat) = (lon_deg.to_radians(), lat_deg.to_radians());
    [
        dot(vector, [-lon.sin(), lon.cos(), 0.0]),
        dot(
            vector,
            [-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos()],
        ),
        dot(
            vector,
            [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()],
        ),
    ]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utc(y: i32, m: u32, d: u32, hh: u32, mm: u32, ss: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(y, m, d)
            .unwrap()
            .and_hms_opt(hh, mm, ss)
            .unwrap()
    }

    /// East, north and up from pysolid 0.3.4 (`pysolid.solid.solid_grid`),
    /// before and after the 2017 leap second.
    #[test]
    fn matches_pysolid() {
        let reference = [
            (
                utc(2025, 5, 24, 1, 28, 19),
                -114.2,
                46.9,
                [0.015789791, -0.017899091, -0.130848555],
            ),
            (
                utc(2025, 6, 5, 1, 28, 18),
                -114.2,
                46.9,
                [0.007125498, -0.029711132, -0.036949394],
            ),
            (
                utc(2016, 3, 20, 14, 5, 0),
                139.7,
                35.7,
                [-0.017163556, -0.048624393, 0.160203234],
            ),
            (
                utc(2023, 1, 4, 0, 40, 53),
                -99.0684,
                19.4317,
                [0.043144746, 0.013702646, -0.032413295],
            ),
            (
                utc(2019, 12, 21, 6, 0, 0),
                18.4,
                -33.9,
                [0.030769033, 0.039161817, 0.134601791],
            ),
            (
                utc(2026, 2, 11, 17, 45, 30),
                -0.1,
                64.1,
                [0.032112086, -0.028582242, 0.016849654],
            ),
        ];
        for (time, lon, lat, expected) in reference {
            let enu = tide_displacement_enu(time, lon, lat, 0.0);
            for (ours, theirs) in enu.into_iter().zip(expected) {
                assert!(
                    (ours - theirs).abs() < 1e-7,
                    "{time} ({lon}, {lat}): {enu:?} against {expected:?}"
                );
            }
        }
    }

    /// The tide is dominantly **semidiurnal** — the signature of a degree-2 bulge
    /// on a rotating Earth. Over 25 h the vertical displacement at a low-latitude
    /// station turns over twice, which no amount of amplitude checking would show.
    #[test]
    fn vertical_tide_is_semidiurnal() {
        let start = utc(2023, 1, 4, 0, 0, 0);
        let vertical: Vec<f64> = (0..=100)
            .map(|step| {
                let time = start + chrono::Duration::minutes(step * 15);
                tide_displacement_enu(time, -99.0684, 19.4317, 0.0)[2]
            })
            .collect();
        let maxima = vertical
            .windows(3)
            .filter(|w| w[1] > w[0] && w[1] > w[2])
            .count();
        assert_eq!(maxima, 2, "expected 2 high tides in 25 h, found {maxima}");
    }

    /// End to end at a real station and time: the total displacement is within
    /// the physically possible envelope, and vertical dominates.
    #[test]
    fn total_displacement_is_within_the_physical_envelope() {
        // MMX1, Mexico City, at the T005 descending overpass time.
        let enu = tide_displacement_enu(utc(2023, 1, 4, 0, 40, 53), -99.0684, 19.4317, 2240.0);
        let vertical = enu[2].abs();
        let horizontal = enu[0].hypot(enu[1]);
        assert!(
            vertical < 0.40,
            "vertical tide {vertical} m exceeds the physical envelope"
        );
        assert!(
            horizontal < 0.10,
            "horizontal tide {horizontal} m exceeds the physical envelope"
        );
        assert!(
            vertical > 0.02,
            "vertical tide {vertical} m is implausibly small — is the ephemeris wired up?"
        );
    }

    /// Sign convention: ground moving toward the sensor shortens the range, so the
    /// equivalent delay is negative. Checked against a synthetic straight-up LOS.
    #[test]
    fn uplift_gives_a_negative_equivalent_delay() {
        let los = LosGeometry {
            east: Array2::zeros((1, 1)),
            north: Array2::zeros((1, 1)),
            up: Array2::ones((1, 1)),
        };
        let lonlat = LonLatGrid::from_corners([[0.0, 0.0]; 4], 1, 1);
        // Moon overhead at the equator/prime meridian raises the ground there;
        // pick the time from the model itself rather than asserting a date.
        let delay = tide_range_delay_grid(utc(2023, 1, 4, 0, 40, 53), &lonlat, &los)[(0, 0)];
        let enu = tide_displacement_enu(utc(2023, 1, 4, 0, 40, 53), 0.0, 0.0, 0.0);
        assert!(
            (delay + enu[2]).abs() < 1e-12,
            "delay {delay} must be exactly −up {}",
            enu[2]
        );
    }

    /// The gradient across a frame is the reason this is computed per pixel rather
    /// than sampled once at the centre like IONEX: over ~100 km it is millimetres,
    /// which is the InSAR signal scale.
    #[test]
    fn tide_varies_measurably_across_a_frame() {
        let time = utc(2023, 1, 4, 0, 40, 53);
        let near = tide_displacement_enu(time, -99.5, 19.0, 0.0)[2];
        let far = tide_displacement_enu(time, -98.5, 20.0, 0.0)[2];
        let gradient_mm = (far - near).abs() * 1000.0;
        assert!(
            gradient_mm > 0.5,
            "gradient across ~140 km is {gradient_mm} mm — a single centre sample \
             would be defensible after all"
        );
    }

    /// Bilinear lon/lat interpolation reproduces the corners exactly and the
    /// midpoint as their mean.
    #[test]
    fn lonlat_grid_interpolates_the_corners() {
        let grid = LonLatGrid::from_corners(
            [[-100.0, 20.0], [-99.0, 20.0], [-100.0, 19.0], [-99.0, 19.0]],
            3,
            3,
        );
        assert_eq!(grid.at(0, 0), (-100.0, 20.0));
        assert_eq!(grid.at(2, 2), (-99.0, 19.0));
        let (lon, lat) = grid.at(1, 1);
        assert!((lon + 99.5).abs() < 1e-12 && (lat - 19.5).abs() < 1e-12);
    }
}

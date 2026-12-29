//! Static layers on the burst grid, from our own geometry: ground-to-satellite
//! LOS east/north and the layover/shadow mask, in the OPERA CSLC-S1-STATIC
//! layout (`/data/los_east`, `/data/los_north`, `/data/layover_shadow_mask`,
//! `x_coordinates`, `y_coordinates`, `projection`) that the workflow's LOS,
//! correction and quality-mask readers take.
//!
//! - **LOS:** per pixel, the unit vector from the DEM target to the platform
//!   at the target's own zero-Doppler time.
//! - **Layover/shadow:** ISCE3's mask on the radar grid
//!   ([`crate::layover_shadow`]), each output pixel taking the sample nearest
//!   to it, as COMPASS geocodes it. Values follow OPERA: 0 clear, 1 shadow,
//!   2 layover, 3 both, 127 outside the burst's valid window.
//! - **Terrain** ([`crate::terrain`]): ellipsoidal height, slope, aspect, local
//!   incidence and the downslope LOS coefficient `C = ê·d̂` from the same DEM and LOS.
//! - **Thermal noise** (Sentinel-1, when the burst carries its noise annotation): the
//!   noise floor as β⁰ (dB) at each pixel's radar position.

use ndarray::Array2;
use rayon::prelude::*;

use crate::covariance::RadarGrid;
use crate::cslc_h5::{put_str, time_string};
use crate::dem::Dem;
use crate::error::Result;
use crate::geometry::{geo2rdr, line_of_sight_enu, llh_to_ecef, LookSide};
use crate::grid::{GeoGrid, Projection};
use crate::layover_shadow::layover_shadow;
use crate::orbit::{Orbit, Vec3};
use crate::radiometry::Radiometry;
use crate::safe::S1Burst;

/// Grid rows converted to lon/lat per chunk.
const ROW_CHUNK: usize = 128;
/// Mask value outside the valid burst window.
pub const MASK_NODATA: u8 = 127;
/// Slant range the layover/shadow lines run past the output grid on either
/// side (m), for terrain off the grid that hides or folds onto it.
const MASK_MARGIN_M: f64 = 10_000.0;

/// The radar grid the static layers are traced over: a Sentinel-1 burst or
/// the part of a NISAR RSLC under the output grid.
#[derive(Debug, Clone, Copy)]
pub struct RadarGeometry {
    /// Zero-Doppler time of line 0.
    pub sensing_start: chrono::DateTime<chrono::Utc>,
    /// Line spacing (s).
    pub azimuth_time_interval: f64,
    /// Slant range of sample 0 (m).
    pub starting_range: f64,
    /// Slant-range spacing (m).
    pub range_pixel_spacing: f64,
    /// Lines.
    pub lines: usize,
    /// Samples.
    pub samples: usize,
    /// Look side.
    pub look: LookSide,
    /// Whether this is all the radar imaged, a Sentinel-1 burst. COMPASS traces
    /// exactly that and leaves out [`EDGE_SAMPLES`] along its edges. A part of a
    /// longer swath is traced with the relief beside it.
    pub whole: bool,
}

/// Samples ISCE3's biquintic geocoding needs around a point (`interp_margin`,
/// `GeocodeCov.cpp`).
const EDGE_SAMPLES: usize = 5;

impl RadarGeometry {
    /// The radar grid of a Sentinel-1 burst (right looking).
    pub fn from_s1(burst: &S1Burst) -> Self {
        Self {
            sensing_start: burst.sensing_start,
            azimuth_time_interval: burst.azimuth_time_interval,
            starting_range: burst.starting_range(),
            range_pixel_spacing: burst.range_pixel_spacing(),
            lines: burst.lines,
            samples: burst.samples,
            look: LookSide::Right,
            whole: true,
        }
    }

    fn sensing_mid(&self) -> chrono::DateTime<chrono::Utc> {
        self.sensing_start
            + crate::orbit::duration_from_seconds(
                0.5 * self.lines as f64 * self.azimuth_time_interval,
            )
    }
}

/// The static layers of one burst on a grid.
pub struct StaticLayers {
    /// The grid.
    pub grid: GeoGrid,
    /// Ground-to-satellite LOS, east component (NaN outside the burst).
    pub los_east: Array2<f32>,
    /// Ground-to-satellite LOS, north component (NaN outside the burst).
    pub los_north: Array2<f32>,
    /// 0 clear, 1 shadow, 2 layover, 3 both, 127 outside the burst.
    pub layover_shadow_mask: Array2<u8>,
    /// DEM height above the WGS84 ellipsoid (m; NaN outside the burst).
    pub height: Array2<f32>,
    /// Slope (deg).
    pub slope: Array2<f32>,
    /// Direction the slope faces (deg clockwise from north).
    pub aspect: Array2<f32>,
    /// Angle between the surface normal and the LOS (deg).
    pub local_incidence: Array2<f32>,
    /// `ê·d̂`: LOS sensitivity to downslope motion.
    pub downslope_coefficient: Array2<f32>,
    /// Thermal noise floor as β⁰ (dB), when the burst carries its noise annotation.
    pub thermal_noise_beta0_db: Option<Array2<f32>>,
}

/// One grid pixel inside the burst.
struct PixelGeometry {
    los: Vec3,
    height: f64,
    /// Fractional line and sample.
    at: [f64; 2],
}

/// Compute the static layers of the radar grid `burst` (on `orbit`, over
/// `dem`) on `grid`. `radiometry` (Sentinel-1) adds the thermal-noise layer.
pub fn static_layers(
    burst: &RadarGeometry,
    orbit: &Orbit,
    dem: &Dem,
    grid: &GeoGrid,
    radiometry: Option<&Radiometry>,
) -> Result<StaticLayers> {
    let projection = Projection::new(grid.epsg)?;
    let t_mid = orbit.seconds(burst.sensing_mid());
    let t0 = orbit.seconds(burst.sensing_start);
    let (r0, dr) = (burst.starting_range, burst.range_pixel_spacing);
    let shape = (grid.rows, grid.cols);
    let nan = || Array2::from_elem(shape, f64::NAN);
    let (mut los_east, mut los_north, mut los_up, mut height) = (nan(), nan(), nan(), nan());
    let mut footprint: Array2<Option<[f64; 2]>> = Array2::from_elem(shape, None);
    for chunk0 in (0..grid.rows).step_by(ROW_CHUNK) {
        let chunk_rows = ROW_CHUNK.min(grid.rows - chunk0);
        let mut lon: Vec<f64> = Vec::with_capacity(chunk_rows * grid.cols);
        let mut lat: Vec<f64> = Vec::with_capacity(chunk_rows * grid.cols);
        for r in chunk0..chunk0 + chunk_rows {
            lon.extend(grid.x_coordinates());
            lat.extend(std::iter::repeat_n(grid.y0 + r as f64 * grid.dy, grid.cols));
        }
        projection.to_lonlat(&mut lon, &mut lat)?;
        let chunk: Vec<Option<PixelGeometry>> = (0..chunk_rows * grid.cols)
            .into_par_iter()
            .map(|k| pixel(burst, orbit, dem, (lon[k], lat[k]), (t_mid, t0, r0, dr)))
            .collect();
        for (k, p) in chunk.into_iter().enumerate() {
            let Some(p) = p else { continue };
            let at = (chunk0 + k / grid.cols, k % grid.cols);
            los_east[at] = p.los[0];
            los_north[at] = p.los[1];
            los_up[at] = p.los[2];
            height[at] = p.height;
            footprint[at] = Some(p.at);
        }
    }
    let terrain =
        crate::terrain::terrain_layers(&height, grid.dx, grid.dy, [&los_east, &los_north, &los_up]);
    let thermal_noise_beta0_db = radiometry.map(|radiometry| {
        footprint.mapv(|f| {
            f.map_or(f32::NAN, |[line, sample]| {
                (10.0 * radiometry.noise_beta_nought(line, sample).log10()) as f32
            })
        })
    });
    let f32_of = |a: &Array2<f64>| a.mapv(|v| v as f32);
    Ok(StaticLayers {
        grid: *grid,
        los_east: f32_of(&los_east),
        los_north: f32_of(&los_north),
        layover_shadow_mask: grid_mask(burst, orbit, dem, &footprint)?,
        height: f32_of(&height),
        slope: terrain.slope,
        aspect: terrain.aspect,
        local_incidence: terrain.local_incidence,
        downslope_coefficient: terrain.downslope_coefficient,
        thermal_noise_beta0_db,
    })
}

/// The layover/shadow mask at the sample nearest to each pixel's `footprint`,
/// computed over the lines and ranges the footprints reach.
fn grid_mask(
    burst: &RadarGeometry,
    orbit: &Orbit,
    dem: &Dem,
    footprint: &Array2<Option<[f64; 2]>>,
) -> Result<Array2<u8>> {
    let (mut low, mut high) = ([usize::MAX; 2], [0; 2]);
    for at in footprint.iter().flatten() {
        for k in 0..2 {
            low[k] = low[k].min(at[k].round() as usize);
            high[k] = high[k].max(at[k].round() as usize);
        }
    }
    if low[0] > high[0] {
        return Ok(Array2::from_elem(footprint.dim(), MASK_NODATA));
    }
    let radar = RadarGrid {
        start: orbit.seconds(burst.sensing_start),
        line_interval: burst.azimuth_time_interval,
        starting_range: burst.starting_range,
        range_spacing: burst.range_pixel_spacing,
        lines: burst.lines,
        samples: burst.samples,
        look: burst.look,
    };
    let (sample0, samples) = if burst.whole {
        (0, burst.samples)
    } else {
        let margin = (MASK_MARGIN_M / burst.range_pixel_spacing) as usize;
        let first = low[1].saturating_sub(margin);
        (first, high[1] + margin + 1 - first)
    };
    let radar = radar.window(low[0], sample0, high[0] - low[0] + 1, samples);
    let mask = layover_shadow(&radar, orbit, dem)?;
    Ok(footprint.mapv(|at| {
        at.map_or(MASK_NODATA, |[line, sample]| {
            mask[(
                line.round() as usize - low[0],
                sample.round() as usize - sample0,
            )]
        })
    }))
}

/// The geometry of one pixel, `None` outside the radar grid.
fn pixel(
    burst: &RadarGeometry,
    orbit: &Orbit,
    dem: &Dem,
    (lon, lat): (f64, f64),
    (t_mid, t0, r0, dr): (f64, f64, f64, f64),
) -> Option<PixelGeometry> {
    let height = dem.height(lon, lat).ok().filter(|h| h.is_finite())?;
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    let target = llh_to_ecef(la, lo, height);
    let radar = geo2rdr(target, orbit, t_mid).ok()?;
    let line = (radar.azimuth_time - t0) / burst.azimuth_time_interval;
    let sample = (radar.slant_range - r0) / dr;
    let edge = if burst.whole { EDGE_SAMPLES } else { 0 };
    let within =
        |at: f64, count: usize| at >= edge as f64 && at + edge as f64 <= count as f64 - 1.0;
    let inside = within(line, burst.lines) && within(sample, burst.samples);
    if !inside {
        return None;
    }
    let platform = radar.platform.position;
    let los = line_of_sight_enu(target, la, lo, platform);
    Some(PixelGeometry {
        los,
        height,
        at: [line, sample],
    })
}

/// The acquisition a STATIC file was derived from: written to `/identification` so
/// readers can check pass, look side and timing against the CSLC stack (the same
/// fields the CSLC writer records).
#[derive(Debug, Clone, Copy)]
pub struct StaticIdentity<'a> {
    /// Burst id (S1) or frame label (NISAR).
    pub burst_id: &'a str,
    /// `Ascending` / `Descending`.
    pub pass_direction: &'a str,
    /// Radar look side.
    pub look: LookSide,
    /// Zero-Doppler time of the first line.
    pub zero_doppler_start: chrono::DateTime<chrono::Utc>,
    /// Zero-Doppler time of the last line.
    pub zero_doppler_end: chrono::DateTime<chrono::Utc>,
}

/// Write the static layers in the OPERA CSLC-S1-STATIC layout.
///
/// # Errors
/// HDF5 write failures.
pub fn write_static(
    path: &std::path::Path,
    layers: &StaticLayers,
    identity: &StaticIdentity<'_>,
) -> Result<()> {
    let file = hdf5::File::create(path)?;
    let data = file.create_group("data")?;
    let (rows, cols) = layers.los_east.dim();
    for (name, layer) in [
        ("los_east", &layers.los_east),
        ("los_north", &layers.los_north),
    ] {
        data.new_dataset::<f32>()
            .shape((rows, cols))
            .chunk((rows.min(128), cols.min(128)))
            .deflate(4)
            .create(name)?
            .write(layer)?;
    }
    let terrain = [
        ("height", Some(&layers.height)),
        ("slope", Some(&layers.slope)),
        ("aspect", Some(&layers.aspect)),
        ("local_incidence", Some(&layers.local_incidence)),
        ("downslope_coefficient", Some(&layers.downslope_coefficient)),
        (
            "thermal_noise_beta0_db",
            layers.thermal_noise_beta0_db.as_ref(),
        ),
    ];
    for (name, layer) in terrain {
        if let Some(layer) = layer {
            data.new_dataset::<f32>()
                .shape((rows, cols))
                .chunk((rows.min(128), cols.min(128)))
                .deflate(4)
                .create(name)?
                .write(layer)?;
        }
    }
    data.new_dataset::<u8>()
        .shape((rows, cols))
        .chunk((rows.min(128), cols.min(128)))
        .deflate(4)
        .create("layover_shadow_mask")?
        .write(&layers.layover_shadow_mask)?;
    data.new_dataset_builder()
        .with_data(&ndarray::Array1::from(layers.grid.x_coordinates()))
        .create("x_coordinates")?;
    data.new_dataset_builder()
        .with_data(&ndarray::Array1::from(layers.grid.y_coordinates()))
        .create("y_coordinates")?;
    data.new_dataset::<i32>()
        .create("projection")?
        .write_scalar(&i32::try_from(layers.grid.epsg).map_err(crate::error::product)?)?;
    crate::cf_grid::describe_grid(&data, layers.grid.epsg, "x_coordinates", "y_coordinates")?;
    let ident = file.create_group("identification")?;
    let id = hdf5::types::FixedAscii::<64>::from_ascii(identity.burst_id.as_bytes())
        .map_err(crate::error::product)?;
    ident
        .new_dataset::<hdf5::types::FixedAscii<64>>()
        .create("burst_id")?
        .write_scalar(&id)?;
    put_str(&ident, "orbit_pass_direction", identity.pass_direction)?;
    put_str(
        &ident,
        "look_direction",
        match identity.look {
            LookSide::Right => "Right",
            LookSide::Left => "Left",
        },
    )?;
    put_str(
        &ident,
        "zero_doppler_start_time",
        &time_string(identity.zero_doppler_start),
    )?;
    put_str(
        &ident,
        "zero_doppler_end_time",
        &time_string(identity.zero_doppler_end),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// STATIC files carry the identification fields provenance readers need (#252).
    #[test]
    fn static_files_record_pass_look_and_timing() {
        let grid = GeoGrid {
            epsg: 32613,
            x0: 2.5,
            y0: -5.0,
            dx: 5.0,
            dy: -10.0,
            cols: 3,
            rows: 2,
        };
        let layers = StaticLayers {
            grid,
            los_east: Array2::from_elem((2, 3), 0.6),
            los_north: Array2::from_elem((2, 3), -0.1),
            layover_shadow_mask: Array2::zeros((2, 3)),
            height: Array2::from_elem((2, 3), 900.0),
            slope: Array2::from_elem((2, 3), 14.0),
            aspect: Array2::from_elem((2, 3), 85.0),
            local_incidence: Array2::from_elem((2, 3), 22.0),
            downslope_coefficient: Array2::from_elem((2, 3), -0.76),
            thermal_noise_beta0_db: None,
        };
        let dir = std::env::temp_dir().join(format!("static-id-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("STATIC-S1_T078-165677-IW1_20260705.h5");
        let start: chrono::DateTime<chrono::Utc> = "2026-07-05T00:55:57.337719Z".parse().unwrap();
        write_static(
            &path,
            &layers,
            &StaticIdentity {
                burst_id: "t078_165677_iw1",
                pass_direction: "Ascending",
                look: LookSide::Right,
                zero_doppler_start: start,
                zero_doppler_end: start + chrono::Duration::seconds(3),
            },
        )
        .unwrap();
        let file = hdf5::File::open(&path).unwrap();
        for (name, expected) in [
            ("orbit_pass_direction", "Ascending"),
            ("look_direction", "Right"),
        ] {
            let value = file
                .dataset(&format!("identification/{name}"))
                .unwrap()
                .read_scalar::<hdf5::types::FixedAscii<64>>()
                .unwrap();
            assert_eq!(value.as_str(), expected);
        }
        assert!(file
            .dataset("identification/zero_doppler_start_time")
            .is_ok());
        assert!(file.dataset("identification/zero_doppler_end_time").is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

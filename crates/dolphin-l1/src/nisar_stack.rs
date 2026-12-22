//! NISAR stack: raw L1 RSLC in, geocoded NISAR-layout HDF5 out.
//!
//! For every date of one track and its frames in the window: open the RSLC on ASF
//! (windowed range reads, [`crate::rslc`]), fetch the day's NISAR TEC
//! ancillary, geocode each requested band and polarisation onto the fixed
//! output grid ([`crate::nisar_geocode`]) and write the GSLC-layout file the
//! NISAR phase-linking path reads ([`crate::nisar_h5`]). The DEM is read once
//! per stack; the static layers (LOS, layover/shadow, and the ellipsoidal
//! DEM on the frequency-A grid that the NISAR LOS reader needs) are written
//! once, from the first date.
//!
//! **Grid.** JPL's NISAR GSLC grids sit on a lattice whose pixel edges are
//! multiples of 40 m in the frame's projection (track 5 frame 20: x from
//! 452160, y from 4228560, EPSG 32611), with the x posting set by the range
//! bandwidth (40 MHz: 5 m, 20 MHz: 10 m, 5 MHz: 40 m) and 5 m in y. The
//! requested bounds are snapped outward to that lattice, so the in-house
//! pixels coincide with JPL's and every date of a stack shares one grid.
//! Every date is geocoded independently onto it; the orbit and the timing
//! corrections coregister the dates.
//!
//! **Adjacent frames.** Frames of one track are integer-synchronised in line
//! timing and range sampling (RSLC spec §3.7.1), so each frame of a pass is
//! geocoded onto the same grid and the results are joined without blending:
//! a pixel takes the first frame, by sensing start, with a finite value. The
//! pass orbit (for the LOS cube and static layers) is the lead frame's,
//! extended by the others' state vectors after checking they agree with it.
//! `l1SlcGranules` lists the contributing granules in that order.
//!
//! **Imaging modes.** Granules of one pass in different imaging modes
//! (e.g. `2005_QPDH_A` beside JPL's whole-frame mixed-mode `2005_DHDH_M`)
//! differ in line spacing or band and do not mosaic. The date is formed from
//! the mode whose granules alone image every 40 m lattice cell the date's
//! granules image, the first in sensing order on a tie; when no mode does,
//! the date fails. `l1SlcImagingMode` records the mode used.
//!
//! **Residual coregistration.** With a reference date's file in the request,
//! each other date's geometric frequency-A amplitude is correlated with the
//! reference's ([`crate::offsets`]), the shift becomes one azimuth-time and
//! slant-range offset, and every band is geocoded once from the RSLC with it
//! (`processingInformation/coregistration` records it).

use std::path::{Path, PathBuf};

use chrono::{DateTime, Duration, Utc};

use crate::dem::{Dem, LonLatBounds};
use crate::error::{L1Error, Result};
use ndarray::Array2;
use num_complex::Complex32;

use crate::cslc_h5::time_string;
use crate::geometry::{norm, sub};
use crate::grid::{GeoGrid, Projection};
use crate::nisar_geocode::{
    geocode_band, imaged_cells, los_cube, sampling_jacobian, GeocodedBand, RadarOffset, MASK_FILL,
};
use crate::nisar_h5::{read_reference_amplitude, write_nisar, Coregistration, NisarProvenance};
use crate::nisar_tec::{tec_corrections, TecCorrections};
use crate::offsets::estimate_shift;
use crate::orbit::{duration_from_seconds, seconds_since, Orbit, Vec3};
use crate::rslc::{
    rslc_mode, side_band_polarizations, AsfClient, Attitude, GranuleRecord, NisarFrame, Rslc,
};
use crate::stack::StackOutput;
use crate::static_layers::{static_layers, write_static, RadarGeometry, StaticIdentity};

/// Pixel-edge lattice of the NISAR GSLC grids (m).
pub const LATTICE: f64 = 40.0;
/// y posting of every NISAR GSLC band (m).
pub const Y_POSTING: f64 = 5.0;
/// DEM margin around the output grid (deg).
const DEM_MARGIN_DEG: f64 = 0.05;
/// TEC coverage required either side of the frame (s).
const TEC_MARGIN_S: i64 = 60;

/// What to process.
#[derive(Debug, Clone)]
pub struct NisarStackRequest {
    /// Frames of one track, one or several adjacent ones. Per date, every
    /// frame acquired on that pass whose frequency A images the grid is
    /// geocoded onto it and the results are mosaicked, earliest sensing
    /// start first. Files carry the first frame's label.
    pub frames: Vec<NisarFrame>,
    /// First acquisition time (inclusive).
    pub start: DateTime<Utc>,
    /// Last acquisition time (exclusive).
    pub end: DateTime<Utc>,
    /// Output CRS (the frame's UTM zone, as JPL's GSLC uses).
    pub epsg: u32,
    /// Output bounds `[xmin, ymin, xmax, ymax]` in `epsg`, snapped outward
    /// to [`LATTICE`].
    pub bounds: [f64; 4],
    /// Bands, e.g. `['A', 'B']`.
    pub frequencies: Vec<char>,
    /// Polarisations of the first band, e.g. `["HH"]`, first one first (it
    /// drives coregistration). Every other band is geocoded in those of them
    /// that all its frames carry, which must include the first.
    pub polarizations: Vec<String>,
    /// Ancillary cache (TEC files).
    pub cache_dir: PathBuf,
    /// Where the HDF5 files go.
    pub output_dir: PathBuf,
    /// Apply the NISAR TEC ionospheric timing corrections.
    pub ionosphere: bool,
    /// The stack's reference date: its CSLC-NISAR file, already written on
    /// this request's grid. Every other date's residual shift against its
    /// frequency-A amplitude is estimated and folded into that date's
    /// sampling. `None`, or the reference date itself, leaves the geometry
    /// as is.
    pub reference: Option<PathBuf>,
}

/// x posting (m) of a band with `range_bandwidth` Hz, as JPL's GSLC posts it.
///
/// # Errors
/// A bandwidth whose GSLC posting has not been checked against a JPL
/// product.
pub fn x_posting(range_bandwidth: f64) -> Result<f64> {
    match (range_bandwidth / 1e6).round() as i64 {
        40 => Ok(5.0),
        20 => Ok(10.0),
        5 => Ok(40.0),
        mhz => Err(L1Error::Product(format!(
            "no checked GSLC posting for a {mhz} MHz band"
        ))),
    }
}

/// The output grid of a band: `bounds` snapped outward to the lattice.
///
/// # Errors
/// Empty bounds or an unsupported bandwidth.
pub fn band_grid(epsg: u32, bounds: [f64; 4], range_bandwidth: f64) -> Result<GeoGrid> {
    lattice_grid(epsg, bounds, x_posting(range_bandwidth)?, Y_POSTING)
}

/// `bounds` snapped outward to the lattice, posted `dx` × `dy` (m).
fn lattice_grid(epsg: u32, bounds: [f64; 4], dx: f64, dy: f64) -> Result<GeoGrid> {
    let [xmin, ymin, xmax, ymax] = bounds;
    let (x0, x1) = (
        (xmin / LATTICE).floor() * LATTICE,
        (xmax / LATTICE).ceil() * LATTICE,
    );
    let (y0, y1) = (
        (ymin / LATTICE).floor() * LATTICE,
        (ymax / LATTICE).ceil() * LATTICE,
    );
    if x1 <= x0 || y1 <= y0 {
        return Err(L1Error::Product(format!("empty bounds {bounds:?}")));
    }
    Ok(GeoGrid {
        epsg,
        x0: x0 + dx / 2.0,
        y0: y1 - dy / 2.0,
        dx,
        dy: -dy,
        cols: ((x1 - x0) / dx).round() as usize,
        rows: ((y1 - y0) / dy).round() as usize,
    })
}

fn output_stem(label: &str, sensing_start: DateTime<Utc>) -> String {
    format!(
        "CSLC-NISAR_{label}_{}",
        sensing_start.format("%Y%m%dT%H%M%SZ")
    )
}

/// The label that names the stack's files: the first requested frame's.
fn stack_label(request: &NisarStackRequest) -> Result<String> {
    let first = request
        .frames
        .first()
        .ok_or_else(|| L1Error::Product("no frames requested".into()))?;
    if let Some(other) = request
        .frames
        .iter()
        .find(|f| (f.track, f.direction) != (first.track, first.direction))
    {
        return Err(L1Error::Product(format!(
            "frames {} and {} are not on one track",
            first.label(),
            other.label()
        )));
    }
    Ok(first.label())
}

/// The output for the acquisition starting at `start` when one is already
/// written.
fn existing(output_dir: &Path, label: &str, start: DateTime<Utc>) -> Result<Option<PathBuf>> {
    let prefix = format!("CSLC-NISAR_{label}_{}", start.format("%Y%m%dT"));
    Ok(std::fs::read_dir(output_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".h5"))
        }))
}

fn stack_dem(grid: &GeoGrid) -> Result<Dem> {
    let corners = [
        (0, 0),
        (0, grid.cols),
        (grid.rows, 0),
        (grid.rows, grid.cols),
    ];
    let mut x: Vec<f64> = corners
        .iter()
        .map(|&(_, c)| grid.x0 + c as f64 * grid.dx)
        .collect();
    let mut y: Vec<f64> = corners
        .iter()
        .map(|&(r, _)| grid.y0 + r as f64 * grid.dy)
        .collect();
    Projection::new(grid.epsg)?.to_lonlat(&mut x, &mut y)?;
    Dem::glo30(LonLatBounds::around(x.into_iter().zip(y), DEM_MARGIN_DEG)?)
}

/// The ellipsoidal heights of `dem` on `grid` as a GeoTIFF: the DEM the
/// NISAR LOS-cube reader (`nisar_ellipsoidal_dem_file`) requires on the
/// output grid.
fn write_grid_dem(path: &Path, dem: &Dem, grid: &GeoGrid) -> Result<()> {
    let projection = Projection::new(grid.epsg)?;
    let mut heights = Vec::with_capacity(grid.rows * grid.cols);
    for r in 0..grid.rows {
        let mut lon = grid.x_coordinates();
        let mut lat = vec![grid.y0 + r as f64 * grid.dy; grid.cols];
        projection.to_lonlat(&mut lon, &mut lat)?;
        heights.extend(
            lon.iter()
                .zip(&lat)
                .map(|(&lo, &la)| dem.height(lo, la).map_or(f32::NAN, |h| h as f32)),
        );
    }
    let driver = gdal::DriverManager::get_driver_by_name("GTiff")?;
    let mut dataset = driver.create_with_band_type::<f32, _>(path, grid.cols, grid.rows, 1)?;
    dataset.set_geo_transform(&[
        grid.x0 - grid.dx / 2.0,
        grid.dx,
        0.0,
        grid.y0 - grid.dy / 2.0,
        0.0,
        grid.dy,
    ])?;
    dataset.set_spatial_ref(&gdal::spatial_ref::SpatialRef::from_epsg(grid.epsg)?)?;
    let mut buffer = gdal::raster::Buffer::new((grid.cols, grid.rows), heights);
    dataset
        .rasterband(1)?
        .write((0, 0), (grid.cols, grid.rows), &mut buffer)?;
    Ok(())
}

/// The radar grid under a geocoded band's RSLC `window`, for the static
/// layers.
fn window_geometry(rslc: &Rslc, window: [usize; 4], frequency: char) -> Result<RadarGeometry> {
    let band = rslc.band(frequency)?;
    let [row0, col0, rows, cols] = window;
    Ok(RadarGeometry {
        sensing_start: rslc.datetime(rslc.line_time(row0 as f64)),
        azimuth_time_interval: rslc.line_spacing,
        starting_range: band.starting_range + col0 as f64 * band.range_spacing,
        range_pixel_spacing: band.range_spacing,
        lines: rows,
        samples: cols,
        valid_lines: (0, rows - 1),
        valid_samples: (0, cols - 1),
        look: rslc.look_side,
    })
}

/// The radar grid spanning every frame's window, on the lead frame's line
/// and sample spacing. One frame gives its own window geometry.
fn pass_geometry(pass: &Pass, windows: &[[usize; 4]], frequency: char) -> Result<RadarGeometry> {
    let mut geometry = window_geometry(&pass.rslcs[0], windows[0], frequency)?;
    let stop = |g: &RadarGeometry| {
        g.sensing_start + duration_from_seconds((g.lines - 1) as f64 * g.azimuth_time_interval)
    };
    let far = |g: &RadarGeometry| g.starting_range + (g.samples - 1) as f64 * g.range_pixel_spacing;
    for (rslc, &window) in pass.rslcs.iter().zip(windows).skip(1) {
        let other = window_geometry(rslc, window, frequency)?;
        let start = geometry.sensing_start.min(other.sensing_start);
        let end = stop(&geometry).max(stop(&other));
        let near = geometry.starting_range.min(other.starting_range);
        let far = far(&geometry).max(far(&other));
        geometry.sensing_start = start;
        geometry.starting_range = near;
        geometry.lines =
            (seconds_since(start, end) / geometry.azimuth_time_interval).round() as usize + 1;
        geometry.samples = ((far - near) / geometry.range_pixel_spacing).round() as usize + 1;
        geometry.valid_lines = (0, geometry.lines - 1);
        geometry.valid_samples = (0, geometry.samples - 1);
    }
    Ok(geometry)
}

/// Write the stack's static layers once: `STATIC-NISAR_<label>.h5`
/// (CSLC-S1-STATIC layout: LOS east/north and layover/shadow on the
/// frequency-A grid) and `DEM-NISAR_<label>.tif`, traced over every frame
/// of the pass on the pass orbit.
fn write_static_once(
    request: &NisarStackRequest,
    label: &str,
    pass: &Pass,
    dem: &Dem,
    first: (char, &GeoGrid, &[[usize; 4]]),
) -> Result<()> {
    let path = request.output_dir.join(format!("STATIC-NISAR_{label}.h5"));
    if path.is_file() {
        return Ok(());
    }
    let (frequency, grid, windows) = first;
    let geometry = pass_geometry(pass, windows, frequency)?;
    let layers = static_layers(&geometry, &pass.orbit, dem, grid, None)?;
    write_grid_dem(
        &request.output_dir.join(format!("DEM-NISAR_{label}.tif")),
        dem,
        grid,
    )?;
    let lead = &pass.rslcs[0];
    write_static(
        &path,
        &layers,
        &StaticIdentity {
            burst_id: label,
            pass_direction: &lead.pass_direction,
            look: lead.look_side,
            zero_doppler_start: lead.sensing_start(),
            zero_doppler_end: pass.sensing_stop(),
        },
    )?;
    tracing::info!(file = %path.display(), "wrote static layers");
    Ok(())
}

/// Acquisitions further apart than this belong to different passes.
const PASS_GAP_MINUTES: i64 = 10;
/// Largest position difference (m) between two frames' orbits at one time
/// for them to count as one orbit solution. Frames of one pass embed the
/// same orbit product; a MOE against a POE differs by far less.
const ORBIT_AGREEMENT_M: f64 = 10.0;

/// Group `records` (sorted by start) into passes: runs of acquisitions less
/// than [`PASS_GAP_MINUTES`] apart, adjacent frames of one track.
fn passes(records: Vec<(NisarFrame, GranuleRecord)>) -> Vec<Vec<(NisarFrame, GranuleRecord)>> {
    let mut passes: Vec<Vec<(NisarFrame, GranuleRecord)>> = Vec::new();
    for entry in records {
        match passes.last_mut() {
            Some(pass)
                if pass.last().is_some_and(|(_, last)| {
                    entry.1.start - last.start < Duration::minutes(PASS_GAP_MINUTES)
                }) =>
            {
                pass.push(entry);
            }
            _ => passes.push(vec![entry]),
        }
    }
    passes
}

/// The frames of one pass that image the grid, in sensing-start order, with
/// the pass orbit and attitude.
struct Pass {
    frames: Vec<NisarFrame>,
    rslcs: Vec<Rslc>,
    orbit: Orbit,
    attitude: Attitude,
}

impl Pass {
    /// The lead (earliest) frame's orbit and attitude, extended by the other
    /// frames' samples beyond their span. Every other orbit state vector
    /// inside the lead span must agree with the lead orbit within
    /// [`ORBIT_AGREEMENT_M`]: the check that the frames share one orbit.
    fn new(frames: Vec<NisarFrame>, rslcs: Vec<Rslc>) -> Result<Self> {
        let lead = rslcs
            .first()
            .ok_or_else(|| L1Error::Product("a pass needs a frame".into()))?;
        let mut orbit = lead.orbit.clone();
        let mut attitude = lead.attitude.clone();
        for rslc in &rslcs[1..] {
            let shift = seconds_since(orbit.reference_epoch, rslc.orbit.reference_epoch);
            for (&t, p) in rslc.orbit.times.iter().zip(&rslc.orbit.positions) {
                let Ok(state) = lead.orbit.state(t + shift) else {
                    continue;
                };
                let gap = norm(sub(state.position, *p));
                if gap > ORBIT_AGREEMENT_M {
                    return Err(L1Error::Product(format!(
                        "orbits of {} and {} differ by {gap:.1} m",
                        lead.granule_id, rslc.granule_id
                    )));
                }
            }
            let states: Vec<(Vec3, Vec3)> = rslc
                .orbit
                .positions
                .iter()
                .copied()
                .zip(rslc.orbit.velocities.iter().copied())
                .collect();
            let mut lead_states: Vec<(Vec3, Vec3)> = orbit
                .positions
                .iter()
                .copied()
                .zip(orbit.velocities.iter().copied())
                .collect();
            extend_series(
                (&mut orbit.times, &mut lead_states),
                shift,
                (&rslc.orbit.times, &states),
            );
            (orbit.positions, orbit.velocities) = lead_states.into_iter().unzip();
            extend_series(
                (&mut attitude.times, &mut attitude.quaternions),
                seconds_since(lead.epoch, rslc.epoch),
                (&rslc.attitude.times, &rslc.attitude.quaternions),
            );
        }
        let step = |times: &[f64]| times.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
        let native = rslcs
            .iter()
            .map(|r| step(&r.orbit.times))
            .fold(0.0, f64::max);
        let joined = step(&orbit.times);
        if joined > 2.0 * native {
            return Err(L1Error::Product(format!(
                "the frames' orbits leave a {joined:.1} s gap; frames {} are not adjacent",
                frames
                    .iter()
                    .map(|f| f.label())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        Ok(Self {
            frames,
            rslcs,
            orbit,
            attitude,
        })
    }

    /// Zero-Doppler time of the pass's last line.
    fn sensing_stop(&self) -> DateTime<Utc> {
        self.rslcs
            .iter()
            .map(Rslc::sensing_stop)
            .max()
            .unwrap_or_else(|| self.rslcs[0].sensing_stop())
    }

    /// Mid-pass time on the pass orbit's time axis (the lead frame's mid
    /// time for one frame).
    fn mid_time(&self) -> f64 {
        let lead = &self.rslcs[0];
        let last_line = (seconds_since(lead.datetime(lead.first_line_time), self.sensing_stop())
            / lead.line_spacing)
            .round();
        lead.line_time(0.5 * (last_line + 1.0))
    }
}

/// Insert `other`'s samples (times shifted by `shift` onto `series`' axis)
/// that lie before or after the span of `series`, keeping it ordered.
fn extend_series<T: Copy>(series: (&mut Vec<f64>, &mut Vec<T>), shift: f64, other: (&[f64], &[T])) {
    let (times, values) = series;
    let (Some(&first), Some(&last)) = (times.first(), times.last()) else {
        return;
    };
    let shifted = other
        .0
        .iter()
        .map(|t| t + shift)
        .zip(other.1.iter().copied());
    let (before, after): (Vec<_>, Vec<_>) = shifted
        .filter(|(t, _)| *t < first || *t > last)
        .partition(|(t, _)| *t < first);
    let (mut t, mut v): (Vec<f64>, Vec<T>) = before.into_iter().unzip();
    t.append(times);
    v.append(values);
    for (ta, va) in after {
        t.push(ta);
        v.push(va);
    }
    *times = t;
    *values = v;
}

/// Fill the pixels of `mosaic` holding no value with `next`'s: a pixel
/// keeps the first frame that has a finite value in every polarisation.
fn fill(mosaic: &mut GeocodedBand, next: &GeocodedBand) {
    let (rows, cols) = mosaic.mask.dim();
    for r in 0..rows {
        for c in 0..cols {
            let has = |layers: &[Array2<Complex32>]| layers.iter().all(|l| l[[r, c]].is_finite());
            if has(&mosaic.layers) {
                continue;
            }
            if has(&next.layers) {
                for (to, from) in mosaic.layers.iter_mut().zip(&next.layers) {
                    to[[r, c]] = from[[r, c]];
                }
                mosaic.mask[[r, c]] = next.mask[[r, c]];
            } else if mosaic.mask[[r, c]] == MASK_FILL {
                mosaic.mask[[r, c]] = next.mask[[r, c]];
            }
        }
    }
}

/// The first mode, in order of appearance, whose granules alone image every
/// cell that any granule images: the mode a date mixing modes, which do not
/// mosaic, is formed from. `None` when each mode misses cells another images.
fn covering_mode<K: PartialEq>(granules: &[(K, Vec<bool>)]) -> Option<&K> {
    let imaged_by = |mode: Option<&K>, cell: usize| {
        granules
            .iter()
            .filter(|(key, _)| mode.is_none_or(|m| key == m))
            .any(|(_, cells)| cells.get(cell).copied().unwrap_or(false))
    };
    let cell_count = granules.iter().map(|(_, cells)| cells.len()).max()?;
    granules.iter().map(|(key, _)| key).find(|&mode| {
        (0..cell_count).all(|cell| !imaged_by(None, cell) || imaged_by(Some(mode), cell))
    })
}

/// What two frames must share to mosaic: the line spacing and every
/// requested band's centre frequency and bandwidth.
fn mosaic_key(rslc: &Rslc, frequencies: &[char]) -> Result<Vec<f64>> {
    let mut key = vec![rslc.line_spacing];
    for &frequency in frequencies {
        let band = rslc.band(frequency)?;
        key.extend([band.center_frequency, band.range_bandwidth]);
    }
    Ok(key)
}

/// The frames of all `rslcs` (with their `frames`) whose frequency A images
/// the grid, as a [`Pass`]. When those frames mix imaging modes, which do
/// not mosaic, the pass is formed from the mode whose frames image every
/// cell the date images ([`covering_mode`]) and the others are dropped.
fn imaging_pass(
    request: &NisarStackRequest,
    entries: Vec<(NisarFrame, Rslc)>,
    dem: &Dem,
) -> Result<Pass> {
    // Whether frequency A images the grid at all, decided on the 40 m
    // lattice before the TEC download and any pixel read (#982).
    let coarse = lattice_grid(request.epsg, request.bounds, LATTICE, LATTICE)?;
    let granules: Vec<String> = entries.iter().map(|(_, r)| r.granule_id.clone()).collect();
    let mut imaging = Vec::with_capacity(entries.len());
    let mut footprints = Vec::with_capacity(entries.len());
    for (frame, rslc) in entries {
        let cells = imaged_cells(&rslc, rslc.band('A')?, dem, &coarse)?;
        if !cells.contains(&true) {
            tracing::info!(granule = %rslc.granule_id, "frame does not image the grid");
            continue;
        }
        footprints.push((mosaic_key(&rslc, &request.frequencies)?, cells));
        imaging.push((frame, rslc));
    }
    if imaging.is_empty() {
        return Err(L1Error::NotImaged(format!(
            "{} frequencyA has no valid sample under the requested grid",
            granules.join(", ")
        )));
    }
    let Some(mode) = covering_mode(&footprints) else {
        let differing = footprints
            .iter()
            .position(|(key, _)| *key != footprints[0].0)
            .unwrap_or(0);
        return Err(L1Error::Product(format!(
            "{} and {} differ in line spacing or band centre/bandwidth; they do not mosaic",
            imaging[0].1.granule_id, imaging[differing].1.granule_id
        )));
    };
    let (kept, dropped): (Vec<_>, Vec<_>) = imaging
        .into_iter()
        .zip(&footprints)
        .partition(|(_, (key, _))| key == mode);
    let (frames, rslcs): (Vec<NisarFrame>, Vec<Rslc>) =
        kept.into_iter().map(|(entry, _)| entry).unzip();
    if !dropped.is_empty() {
        tracing::info!(
            mode = rslc_mode(&rslcs[0].granule_id),
            dropped = ?dropped.iter().map(|((_, r), _)| r.granule_id.as_str()).collect::<Vec<_>>(),
            "date mixes imaging modes; formed from the mode that covers the grid"
        );
    }
    Pass::new(frames, rslcs)
}

/// Geocode `polarizations` of `frequency` of every frame of `pass` onto
/// `grid`, sampled at `offset`, and mosaic them ([`fill`]). Also returns
/// each frame's RSLC window.
fn geocode_pass(
    pass: &Pass,
    frequency: char,
    polarizations: &[String],
    dem: &Dem,
    grid: &GeoGrid,
    tec_file: Option<&Path>,
    offset: RadarOffset,
) -> Result<(GeocodedBand, Vec<[usize; 4]>)> {
    let mut mosaic: Option<GeocodedBand> = None;
    let mut windows = Vec::with_capacity(pass.rslcs.len());
    for rslc in &pass.rslcs {
        let band = rslc.band(frequency)?;
        let tec: Option<TecCorrections> = tec_file
            .map(|p| tec_corrections(p, rslc, band))
            .transpose()?;
        let geocoded = geocode_band(rslc, band, polarizations, dem, grid, tec.as_ref(), offset)?;
        windows.push(geocoded.radar_window);
        match mosaic.as_mut() {
            None => mosaic = Some(geocoded),
            Some(mosaic) => fill(mosaic, &geocoded),
        }
    }
    let mosaic = mosaic.ok_or_else(|| L1Error::Product("a pass needs a frame".into()))?;
    Ok((mosaic, windows))
}

/// Geocoded bands, each with its frequency and polarisations.
type Bands = Vec<(char, Vec<String>, GeocodedBand)>;

/// Every requested band of `pass`, mosaicked on its grid, and the frames'
/// RSLC windows of the first band.
fn geocode_bands(
    request: &NisarStackRequest,
    pass: &Pass,
    dem: &Dem,
    tec_file: Option<&Path>,
    offset: RadarOffset,
) -> Result<(Bands, Vec<[usize; 4]>)> {
    let mut bands: Bands = Vec::with_capacity(request.frequencies.len());
    let mut windows = Vec::new();
    for &frequency in &request.frequencies {
        let grid = band_grid(
            request.epsg,
            request.bounds,
            pass.rslcs[0].band(frequency)?.range_bandwidth,
        )?;
        let polarizations = if bands.is_empty() {
            request.polarizations.clone()
        } else {
            let carried = pass
                .rslcs
                .iter()
                .map(|rslc| Ok(rslc.band(frequency)?.polarizations.as_slice()))
                .collect::<Result<Vec<_>>>()?;
            side_band_polarizations(&request.polarizations, &carried).ok_or_else(|| {
                L1Error::Product(format!(
                    "frequency {frequency} of {} lacks {:?}",
                    pass.rslcs[0].granule_id,
                    request.polarizations.first()
                ))
            })?
        };
        let (mosaic, frame_windows) = geocode_pass(
            pass,
            frequency,
            &polarizations,
            dem,
            &grid,
            tec_file,
            offset,
        )?;
        if bands.is_empty() {
            windows = frame_windows;
        }
        bands.push((frequency, polarizations, mosaic));
    }
    Ok((bands, windows))
}

/// Residual coregistration of `pass` against the `reference` file: the
/// geometric frequency-A mosaic of the first polarisation is correlated
/// with the reference's amplitude ([`estimate_shift`]) and the grid shift is
/// taken to an azimuth-time and slant-range offset through the lead frame's
/// sampling Jacobian at the middle retained chip. A grid shift `s` (this
/// date's content sits `s` pixels from the reference's) is undone by
/// sampling pixel `p` where the geometry puts `p + s`, i.e. by adding
/// `J · s`. `None` when `reference` is this date's own file.
///
/// # Errors
/// Read failures, or a reference on another grid.
fn coregister(
    request: &NisarStackRequest,
    pass: &Pass,
    dem: &Dem,
    tec_file: Option<&Path>,
    reference: &Path,
) -> Result<Option<Coregistration>> {
    let lead = &pass.rslcs[0];
    let polarization = request
        .polarizations
        .first()
        .ok_or_else(|| L1Error::Product("no polarisations requested".into()))?;
    let reference = read_reference_amplitude(reference, polarization)?;
    if reference.zero_doppler_start == time_string(lead.sensing_start()) {
        return Ok(None);
    }
    let band = lead.band('A')?;
    let grid = band_grid(request.epsg, request.bounds, band.range_bandwidth)?;
    let same_axis = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(u, v)| (u - v).abs() < 1e-6)
    };
    if !same_axis(&reference.x, &grid.x_coordinates())
        || !same_axis(&reference.y, &grid.y_coordinates())
    {
        return Err(L1Error::Product(format!(
            "reference {} is not on this request's frequencyA grid",
            reference.granule_id
        )));
    }
    let (geometric, _) = geocode_pass(
        pass,
        'A',
        std::slice::from_ref(polarization),
        dem,
        &grid,
        tec_file,
        RadarOffset::default(),
    )?;
    let amplitude = geometric.layers[0].mapv(Complex32::norm);
    let estimate = estimate_shift(reference.amplitude.view(), amplitude.view())?;
    let offset = match (estimate.shift, estimate.centre) {
        (Some([rows, cols]), Some([row, col])) => {
            let tec = tec_file
                .map(|p| tec_corrections(p, lead, band))
                .transpose()?;
            let [[t_row, t_col], [r_row, r_col]] =
                sampling_jacobian(lead, band, dem, &grid, tec.as_ref(), (row, col))?.ok_or_else(
                    || L1Error::Geometry(format!("no sampling geometry at pixel {row}, {col}")),
                )?;
            RadarOffset {
                azimuth_time: t_row * rows + t_col * cols,
                slant_range: r_row * rows + r_col * cols,
            }
        }
        _ => RadarOffset::default(),
    };
    tracing::info!(
        reference = %reference.granule_id,
        shift = ?estimate.shift,
        used = estimate.chips_used,
        rejected = estimate.chips_rejected,
        ?offset,
        "residual coregistration"
    );
    Ok(Some(Coregistration {
        reference_granule: reference.granule_id,
        estimate,
        offset,
        spacing: [lead.line_spacing, band.range_spacing],
    }))
}

/// Process one date: the acquisitions of one pass (`entries`, sorted by
/// sensing start). Returns the written file.
fn process_date(
    client: &AsfClient,
    request: &NisarStackRequest,
    label: &str,
    entries: &[(NisarFrame, GranuleRecord)],
    dem: &mut Option<Dem>,
) -> Result<StackOutput> {
    let opened = entries
        .iter()
        .map(|(frame, record)| Ok((*frame, Rslc::open_remote(client, record)?)))
        .collect::<Result<Vec<_>>>()?;
    let &first_frequency = request
        .frequencies
        .first()
        .ok_or_else(|| L1Error::Product("no frequencies requested".into()))?;
    let (_, earliest) = opened
        .first()
        .ok_or_else(|| L1Error::Product("a date needs an acquisition".into()))?;
    if dem.is_none() {
        let grid = band_grid(
            request.epsg,
            request.bounds,
            earliest.band(first_frequency)?.range_bandwidth,
        )?;
        *dem = Some(stack_dem(&grid)?);
    }
    let Some(dem) = dem.as_ref() else {
        unreachable!("DEM initialised above")
    };
    let pass = imaging_pass(request, opened, dem)?;
    let lead = &pass.rslcs[0];
    let tec_file = request
        .ionosphere
        .then(|| {
            let margin = Duration::seconds(TEC_MARGIN_S);
            let tec =
                client.search_tec(lead.sensing_start() - margin, pass.sensing_stop() + margin)?;
            client.download(&tec, &request.cache_dir.join("tec"))
        })
        .transpose()?;
    let coregistration = request
        .reference
        .as_deref()
        .map(|reference| coregister(request, &pass, dem, tec_file.as_deref(), reference))
        .transpose()?
        .flatten();
    let offset = coregistration
        .as_ref()
        .map_or_else(RadarOffset::default, |c| c.offset);
    let (bands, windows) = geocode_bands(request, &pass, dem, tec_file.as_deref(), offset)?;
    let (first_frequency, _, first) = bands
        .first()
        .ok_or_else(|| L1Error::Product("no frequencies requested".into()))?;
    write_static_once(
        request,
        label,
        &pass,
        dem,
        (*first_frequency, &first.grid, &windows),
    )?;
    let cube = los_cube(&pass.orbit, pass.mid_time(), &first.grid)?;
    let stem = output_stem(label, lead.sensing_start());
    let path = request.output_dir.join(format!("{stem}.h5"));
    let tec_name = tec_file
        .as_deref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned());
    let granules: Vec<String> = pass.rslcs.iter().map(|r| r.granule_id.clone()).collect();
    // Written under a temporary name and renamed, so an interrupted write
    // never leaves a file that a later run would take as current.
    let part = path.with_extension("h5.part");
    write_nisar(
        &part,
        lead,
        &bands,
        &cube,
        &NisarProvenance {
            frames: &pass.frames,
            granule_id: &stem,
            granules: &granules,
            imaging_mode: rslc_mode(&lead.granule_id),
            tec_file: tec_name.as_deref(),
            zero_doppler_end: pass.sensing_stop(),
            orbit: &pass.orbit,
            attitude: &pass.attitude,
            coregistration: coregistration.as_ref(),
        },
    )?;
    std::fs::rename(&part, &path)?;
    tracing::info!(file = %path.display(), rslc = ?granules, "wrote NISAR CSLC");
    Ok(StackOutput {
        sensing_start: lead.sensing_start(),
        path,
        written: true,
        gim_product: None,
    })
}

/// Process every date of `request`'s frames, oldest first: per date, every
/// requested frame acquired on that pass that images the grid, mosaicked.
/// Dates already written are left as they are.
///
/// # Errors
/// Catalogue, network, geometry or write failures; [`L1Error::NotImaged`]
/// for a date where no frame's frequency A has a valid sample under the
/// grid.
pub fn process_nisar_stack(
    client: &AsfClient,
    request: &NisarStackRequest,
) -> Result<Vec<StackOutput>> {
    run_stack(client, request, false)
}

/// [`process_nisar_stack`] coregistered to its own reference: when
/// `request.reference` is `None`, the earliest date of the window is
/// geocoded from geometry alone (or its file reused when already written)
/// and every later date takes that file as its reference.
///
/// # Errors
/// As [`process_nisar_stack`].
pub fn process_coregistered_stack(
    client: &AsfClient,
    request: &NisarStackRequest,
) -> Result<Vec<StackOutput>> {
    run_stack(client, request, true)
}

/// The stack loop; with `own_reference` the first output becomes the
/// reference of the rest when the request names none.
fn run_stack(
    client: &AsfClient,
    request: &NisarStackRequest,
    own_reference: bool,
) -> Result<Vec<StackOutput>> {
    let mut request = request.clone();
    let request = &mut request;
    let label = stack_label(request)?;
    let mut records = Vec::new();
    for &frame in &request.frames {
        records.extend(
            client
                .search_rslc(
                    frame,
                    request.start,
                    request.end,
                    &request.frequencies,
                    &request.polarizations,
                )?
                .into_iter()
                .map(|r| (frame, r)),
        );
    }
    if records.is_empty() {
        return Err(L1Error::NotFound(format!(
            "no NISAR RSLC for {} in the window",
            request
                .frames
                .iter()
                .map(|f| f.label())
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    records.sort_by_key(|(_, r)| r.start);
    std::fs::create_dir_all(&request.output_dir)?;
    let mut dem: Option<Dem> = None;
    let passes = passes(records);
    let mut outputs = Vec::with_capacity(passes.len());
    for pass in &passes {
        let start = pass[0].1.start;
        let output = match existing(&request.output_dir, &label, start)? {
            Some(path) => StackOutput {
                sensing_start: start,
                path,
                written: false,
                gim_product: None,
            },
            None => process_date(client, request, &label, pass, &mut dem)?,
        };
        if own_reference && request.reference.is_none() {
            tracing::info!(reference = %output.path.display(), "stack reference date");
            request.reference = Some(output.path.clone());
        }
        outputs.push(output);
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// JPL's track-5 frame-20 GSLC: frequencyA x starts 452162.5 (5 m),
    /// frequencyB 452180 (40 m), y 4228557.5 (5 m), edges on 40 m.
    #[test]
    fn band_grids_match_the_gslc_lattice() {
        let bounds = [452_170.0, 4_228_500.0, 452_400.0, 4_228_555.0];
        let a = band_grid(32611, bounds, 40e6).unwrap();
        assert_eq!(
            (a.x0, a.y0, a.dx, a.dy),
            (452_162.5, 4_228_557.5, 5.0, -5.0)
        );
        assert_eq!((a.cols, a.rows), (48, 16));
        let b = band_grid(32611, bounds, 5e6).unwrap();
        assert_eq!((b.x0, b.dx, b.cols), (452_180.0, 40.0, 6));
        assert!(band_grid(32611, bounds, 77e6).is_err());
    }

    /// A circular orbit (radius 7100 km, 7.5 km/s) sampled every 10 s over
    /// `[t0, t1]`, displaced by `offset` m in x.
    fn circular_orbit(t0: f64, t1: f64, offset: f64) -> Orbit {
        let (radius, omega) = (7.1e6, 7_500.0 / 7.1e6);
        let times: Vec<f64> = (0..)
            .map(|k| t0 + 10.0 * f64::from(k))
            .take_while(|&t| t <= t1)
            .collect();
        Orbit {
            reference_epoch: DateTime::from_timestamp(1_790_000_000, 0).unwrap(),
            positions: times
                .iter()
                .map(|&t| {
                    let a = omega * t;
                    [radius * a.cos() + offset, radius * a.sin(), 0.0]
                })
                .collect(),
            velocities: times
                .iter()
                .map(|&t| {
                    let a = omega * t;
                    [-radius * omega * a.sin(), radius * omega * a.cos(), 0.0]
                })
                .collect(),
            times,
            orbit_type: "MOE".into(),
        }
    }

    fn frame(n: u32) -> NisarFrame {
        NisarFrame {
            track: 5,
            direction: 'A',
            frame: n,
        }
    }

    /// One frame reproduces the single-frame path exactly: its own orbit,
    /// attitude, mid time and window geometry.
    #[test]
    fn one_frame_pass_is_the_frame_itself() {
        let rslc = Rslc::metadata_only("F20", 100.0, 30_000, circular_orbit(0.0, 140.0, 0.0));
        let (orbit, attitude) = (rslc.orbit.clone(), rslc.attitude.clone());
        let mid = rslc.line_time(0.5 * rslc.lines as f64);
        let window = [120, 30, 4000, 500];
        let own = window_geometry(&rslc, window, 'A').unwrap();
        let pass = Pass::new(vec![frame(20)], vec![rslc]).unwrap();
        assert_eq!(pass.orbit.times, orbit.times);
        assert_eq!(pass.orbit.positions, orbit.positions);
        assert_eq!(pass.attitude.times, attitude.times);
        assert_eq!(pass.mid_time().to_bits(), mid.to_bits());
        let joined = pass_geometry(&pass, &[window], 'A').unwrap();
        assert_eq!(
            (
                joined.sensing_start,
                joined.starting_range,
                joined.lines,
                joined.samples
            ),
            (
                own.sensing_start,
                own.starting_range,
                own.lines,
                own.samples
            )
        );
    }

    /// Two adjacent frames on one orbit: the pass orbit spans both and the
    /// radar grid runs from the first window's start to the second's end.
    /// A frame on a different orbit is refused.
    #[test]
    fn adjacent_frames_join_on_one_orbit() {
        let lead = Rslc::metadata_only("F20", 100.0, 30_000, circular_orbit(0.0, 140.0, 0.0));
        let next = Rslc::metadata_only("F21", 119.0, 30_000, circular_orbit(60.0, 200.0, 0.0));
        let pass = Pass::new(vec![frame(20), frame(21)], vec![lead, next]).unwrap();
        assert_eq!(pass.orbit.times.first(), Some(&0.0));
        assert_eq!(pass.orbit.times.last(), Some(&200.0));
        assert!(pass.orbit.times.windows(2).all(|w| w[1] > w[0]));
        assert_eq!(pass.attitude.times.len(), pass.orbit.times.len());
        let windows = [[28_000, 10, 2000, 400], [0, 0, 1500, 420]];
        let geometry = pass_geometry(&pass, &windows, 'A').unwrap();
        // Lead window: lines from 100 + 28000/1520 s; next ends at 119 + 1499/1520 s.
        assert_eq!(
            geometry.sensing_start,
            pass.rslcs[0].datetime(pass.rslcs[0].line_time(28_000.0))
        );
        assert_eq!(geometry.lines, 19 * 1520 + 1499 - 28_000 + 1);
        assert_eq!(geometry.starting_range, 900_000.0);
        assert_eq!(geometry.samples, 420);

        let lead = Rslc::metadata_only("F20", 100.0, 30_000, circular_orbit(0.0, 140.0, 0.0));
        let other = Rslc::metadata_only("F21", 119.0, 30_000, circular_orbit(60.0, 200.0, 50.0));
        assert!(Pass::new(vec![frame(20), frame(21)], vec![lead, other]).is_err());
    }

    /// Acquisitions minutes apart form one pass; the next pass is days on.
    #[test]
    fn records_group_into_passes() {
        let at = |s: i64| GranuleRecord {
            name: s.to_string(),
            url: String::new(),
            start: DateTime::from_timestamp(1_790_000_000 + s, 0).unwrap(),
            end: DateTime::from_timestamp(1_790_000_000 + s + 30, 0).unwrap(),
        };
        let grouped = passes(vec![
            (frame(20), at(0)),
            (frame(21), at(35)),
            (frame(20), at(12 * 86_400)),
        ]);
        let sizes: Vec<usize> = grouped.iter().map(Vec::len).collect();
        assert_eq!(sizes, [2, 1]);
    }

    /// A pixel keeps the first frame's finite value; the second frame fills
    /// only pixels the first left empty.
    /// Cells of a 1×8 lattice from a string: `#` imaged, `.` not.
    fn cells(footprint: &str) -> Vec<bool> {
        footprint.chars().map(|c| c == '#').collect()
    }

    /// The covering-mode rule on analytic footprints: a mode is taken when
    /// its granules hold every cell the date images; ties go to the mode
    /// first in sensing order; a split coverage has no covering mode.
    #[test]
    fn a_date_is_formed_from_the_mode_that_covers_the_imaged_cells() {
        // T148 frame 025, 2026-12-09: the single-mode granules image none of
        // the site, the mixed-mode granule part of it.
        let duluth = [
            ("2005_QPDH_A", cells("........")),
            ("2005_DHDH_M", cells("..####..")),
            ("4005_DHDH_A", cells("........")),
        ];
        assert_eq!(covering_mode(&duluth), Some(&"2005_DHDH_M"));
        // The earlier mode images a subset of the later one's cells.
        let nested = [
            ("2005_QPDH_A", cells("..##....")),
            ("2005_DHDH_M", cells(".######.")),
        ];
        assert_eq!(covering_mode(&nested), Some(&"2005_DHDH_M"));
        // Both modes image the same cells: the first in sensing order.
        let equal = [
            ("2005_QPDH_A", cells("..####..")),
            ("2005_DHDH_M", cells("..####..")),
        ];
        assert_eq!(covering_mode(&equal), Some(&"2005_QPDH_A"));
        // Two frames of one mode cover together what the other mode images.
        let frames = [
            ("4005_DHDH_A", cells("####....")),
            ("2005_QPDH_A", cells("..####..")),
            ("4005_DHDH_A", cells("....####")),
        ];
        assert_eq!(covering_mode(&frames), Some(&"4005_DHDH_A"));
        // Each mode images cells the other does not: neither covers.
        let split = [
            ("2005_QPDH_A", cells("####....")),
            ("4005_DHDH_A", cells("...#####")),
        ];
        assert_eq!(covering_mode(&split), None);
        let one = [("2005_QPDH_A", cells("..##...."))];
        assert_eq!(covering_mode(&one), Some(&"2005_QPDH_A"));
    }

    #[test]
    fn mosaic_fills_only_empty_pixels() {
        let grid = band_grid(32611, [0.0, 0.0, 40.0, 40.0], 5e6).unwrap();
        let nan = Complex32::new(f32::NAN, f32::NAN);
        let band = |values: [Complex32; 8], mask: [u8; 8]| GeocodedBand {
            grid,
            layers: vec![Array2::from_shape_vec((8, 1), values.to_vec()).unwrap()],
            mask: Array2::from_shape_vec((8, 1), mask.to_vec()).unwrap(),
            radar_window: [0, 0, 1, 1],
        };
        let one = Complex32::new(1.0, 0.0);
        let two = Complex32::new(2.0, 0.0);
        let mut mosaic = band(
            [one, nan, nan, one, nan, nan, nan, nan],
            [1, 255, 0, 1, 255, 255, 255, 255],
        );
        let next = band(
            [two, two, two, nan, nan, two, nan, nan],
            [2, 2, 2, 0, 0, 2, 255, 255],
        );
        fill(&mut mosaic, &next);
        let values: Vec<f32> = mosaic.layers[0].iter().map(|v| v.re).collect();
        assert_eq!(&values[..4], &[1.0, 2.0, 2.0, 1.0]);
        assert!(values[4].is_nan());
        assert_eq!(values[5], 2.0);
        assert_eq!(
            mosaic.mask.as_slice().unwrap(),
            &[1, 2, 2, 1, 0, 2, 255, 255]
        );
    }
}

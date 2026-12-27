//! Geocode one NISAR RSLC band onto a projected grid, as JPL's GSLC does
//! (ISCE3 0.25 `geocodeSlc`), from the raw RSLC.
//!
//! Per output pixel: grid (x, y) → lon/lat → DEM height → ECEF → zero-Doppler
//! `geo2rdr` on the RSLC orbit → timing corrections → fractional line/sample
//! → 8 × 8 sinc on the native-Doppler-demodulated chip → remodulate →
//! flatten by `exp(+j4πR/λ)` with R the geometric (uncorrected) range.
//!
//! - **Doppler.** NISAR RSLCs are focused on a zero-Doppler grid, but the
//!   azimuth spectrum sits at the native Doppler centroid (937–968 Hz on the
//!   track-5 frame, at a 1520 Hz line rate). The chip rows are demodulated by
//!   `exp(−j2π f_dc (i − i₀) Δt)` around the integer line, interpolated, and
//!   the fractional part `exp(+j2π f_dc ν Δt)` is restored, with `f_dc` the
//!   product's Doppler LUT at the pixel (ISCE3 `interpolate`). Without it a
//!   950 Hz spectrum would sit near the 8-tap kernel's band edge.
//! - **No TOPS, bistatic or troposphere terms.** The RSLC is stripmap; the
//!   focusing already removed the bistatic delay and applied the dry
//!   troposphere (`dry_troposphere_model: tsx` in its run configuration),
//!   which JPL's GSLC records as `dryTroposphericGeolocationCorrectionApplied`.
//! - **Timing corrections**, as in the GSLC: the ionosphere from the NISAR
//!   TEC ancillary ([`crate::nisar_tec`]) in azimuth and range, and the
//!   line-of-sight solid-earth tide (IERS 2010 degree 2) in range.
//! - **Mask** (the GSLC `mask` convention): the 1-based sub-swath of the
//!   interpolation centre when it and the four chip corners (±4 samples) are
//!   valid, 0 when not, 255 where nothing was geocoded. Pixels with mask 0 or
//!   255 are NaN, so the phase-linking path treats them as invalid.

use chrono::{DateTime, Utc};
use dolphin_corrections::solid_earth_tide::{tide_bodies, tide_displacement_enu_at, TideBodies};
use ndarray::{Array2, Array3};
use num_complex::Complex32;
use rayon::prelude::*;

use crate::dem::Dem;
use crate::error::{L1Error, Result};
use crate::geometry::{dot, enu_basis, geo2rdr, llh_to_ecef, norm, sub};
use crate::grid::{GeoGrid, Projection};
use crate::interp::{SincKernel, CHIP_HALF, SINC_TAPS};
use crate::nisar_tec::TecCorrections;
use crate::orbit::Orbit;
use crate::rslc::{Rslc, RslcBand};

/// Mask value where nothing was geocoded.
pub const MASK_FILL: u8 = 255;
/// Lines and samples a [`images_grid`] footprint is grown by on each side:
/// what the check leaves out of the geometry, i.e. the ionospheric and tide
/// timing terms (about 1 m of slant range and 0.15 line, [`crate::nisar_tec`])
/// and relief inside a coarse cell, which its corners do not see.
const FOOTPRINT_PAD: i64 = 16;
/// Output pixels per tile side. Each tile is located, windowed in the RSLC
/// and sampled on its own, so memory follows the tile, not the grid (#247).
const TILE: usize = 1024;

/// Rows and columns the sinc kernel must keep from the edge of a layer
/// (`interp_margin` of ISCE3's `geocodeInterp`).
const SINC_MARGIN: f64 = 5.0;

/// Where each output pixel falls in the layers of a multilooked radar grid, for
/// geocoding interferogram layers as the NISAR workflow does (`geocode_insar.py`,
/// ISCE3 `Geocode::geocodeInterp`). NaN outside the grid.
pub struct LayerPositions {
    rows: Array2<f64>,
    cols: Array2<f64>,
}

impl LayerPositions {
    /// Positions of `grid` in the layers of `band` after `looks`
    /// (azimuth, range), with the timing corrections of [`geocode_band`].
    ///
    /// # Errors
    /// Projection failures.
    pub fn new(
        rslc: &Rslc,
        band: &RslcBand,
        looks: (usize, usize),
        dem: &Dem,
        grid: &GeoGrid,
        tec: Option<&TecCorrections>,
    ) -> Result<Self> {
        let locator = Locator::new(rslc, band, dem, tec, RadarOffset::default());
        let projection = Projection::new(grid.epsg)?;
        let x = grid.x_coordinates();
        let shape = (grid.rows, grid.cols);
        let mut out = Self {
            rows: Array2::from_elem(shape, f64::NAN),
            cols: Array2::from_elem(shape, f64::NAN),
        };
        // The first looked sample sits at the centre of its looks.
        let looked = |at: f64, looks: usize, size: usize| {
            let at = (at - 0.5 * (looks - 1) as f64) / looks as f64;
            (0.0..=(size / looks - 1) as f64)
                .contains(&at)
                .then_some(at)
        };
        for row in 0..grid.rows {
            let line = row..row + 1;
            let located = locate_tile(&locator, &projection, grid, &x, (line, 0..grid.cols))?;
            for (col, at) in located.iter().enumerate() {
                let Some(at) = at else { continue };
                let (Some(r), Some(c)) = (
                    looked(at.line, looks.0, rslc.lines),
                    looked(at.sample, looks.1, band.samples),
                ) else {
                    continue;
                };
                out.rows[(row, col)] = r;
                out.cols[(row, col)] = c;
            }
        }
        Ok(out)
    }

    fn sample<T: Copy + Send + Sync>(
        &self,
        fill: T,
        value: impl Fn(f64, f64) -> Option<T> + Sync + Send,
    ) -> Array2<T> {
        let mut out = Array2::from_elem(self.rows.dim(), fill);
        ndarray::Zip::from(&mut out)
            .and(&self.rows)
            .and(&self.cols)
            .par_for_each(|out, &row, &col| {
                if !row.is_nan() {
                    *out = value(row, col).unwrap_or(fill);
                }
            });
        out
    }

    /// Bilinear, for coherence, unwrapped phase and offsets.
    pub fn bilinear(&self, layer: &Array2<f32>) -> Array2<f32> {
        self.sample(f32::NAN, |row, col| {
            let (r0, c0) = (row.floor() as usize, col.floor() as usize);
            let (r1, c1) = (row.ceil() as usize, col.ceil() as usize);
            // A corner with no weight is not read, so it cannot spread its NaN.
            let across = |r: usize| {
                let w = (col - c0 as f64) as f32;
                if c0 == c1 {
                    layer[(r, c0)]
                } else {
                    layer[(r, c0)] * (1.0 - w) + layer[(r, c1)] * w
                }
            };
            let w = (row - r0 as f64) as f32;
            Some(if r0 == r1 {
                across(r0)
            } else {
                across(r0) * (1.0 - w) + across(r1) * w
            })
        })
    }

    /// Nearest neighbour, for component labels and masks.
    pub fn nearest<T: Copy + Send + Sync>(&self, layer: &Array2<T>, fill: T) -> Array2<T> {
        self.sample(fill, |row, col| {
            Some(layer[(row.round() as usize, col.round() as usize)])
        })
    }

    /// Sinc, for the wrapped interferogram.
    pub fn sinc(&self, layer: &Array2<Complex32>) -> Array2<Complex32> {
        let kernel = SincKernel::new();
        let (rows, cols) = layer.dim();
        let within =
            |at: f64, size: usize| (SINC_MARGIN..=size as f64 - 1.0 - SINC_MARGIN).contains(&at);
        self.sample(Complex32::new(f32::NAN, f32::NAN), |row, col| {
            (within(row, rows) && within(col, cols))
                .then(|| kernel.interpolate(layer.view(), row, col, 0.0))
                .flatten()
        })
    }
}

/// One band geocoded onto a grid.
pub struct GeocodedBand {
    /// The grid.
    pub grid: GeoGrid,
    /// One layer per requested polarisation.
    pub layers: Vec<Array2<Complex32>>,
    /// GSLC-convention mask.
    pub mask: Array2<u8>,
    /// RSLC window read, `[row0, col0, rows, cols]`.
    pub radar_window: [usize; 4],
}

/// A residual offset added to every pixel's sampling position, from
/// data-driven coregistration ([`crate::offsets`]); zero for geometry alone.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RadarOffset {
    /// Azimuth time (s).
    pub azimuth_time: f64,
    /// Slant range (m).
    pub slant_range: f64,
}

/// Where one output pixel samples the RSLC.
#[derive(Clone, Copy)]
struct Located {
    /// Fractional line and sample of the corrected position.
    line: f64,
    sample: f64,
    /// Geometric (uncorrected) slant range, for the flattening.
    geometric_range: f64,
}

/// Inputs shared by every pixel.
struct Locator<'a> {
    rslc: &'a Rslc,
    band: &'a RslcBand,
    dem: &'a Dem,
    tec: Option<&'a TecCorrections>,
    tide: TideBodies,
    t_mid: f64,
    offset: RadarOffset,
}

impl<'a> Locator<'a> {
    fn new(
        rslc: &'a Rslc,
        band: &'a RslcBand,
        dem: &'a Dem,
        tec: Option<&'a TecCorrections>,
        offset: RadarOffset,
    ) -> Self {
        let mid: DateTime<Utc> = rslc.datetime(rslc.line_time(0.5 * rslc.lines as f64));
        Self {
            rslc,
            band,
            dem,
            tec,
            tide: tide_bodies(mid.naive_utc()),
            t_mid: rslc.orbit.seconds(mid),
            offset,
        }
    }

    /// Whether a position lies in the swath.
    fn inside(&self, at: &Located) -> bool {
        (0.0..=(self.rslc.lines - 1) as f64).contains(&at.line)
            && (0.0..=(self.band.samples - 1) as f64).contains(&at.sample)
    }

    /// Where the pixel falls, inside the swath or not.
    fn locate(&self, lon: f64, lat: f64) -> Option<Located> {
        let height = self.dem.height(lon, lat).ok().filter(|h| h.is_finite())?;
        let (la, lo) = (lat.to_radians(), lon.to_radians());
        let target = llh_to_ecef(la, lo, height);
        let radar = geo2rdr(target, &self.rslc.orbit, self.t_mid).ok()?;
        let look = sub(radar.platform.position, target);
        let tide_enu = tide_displacement_enu_at(&self.tide, lon, lat, height);
        let basis = enu_basis(la, lo);
        let tide_ecef: [f64; 3] =
            std::array::from_fn(|k| (0..3).map(|a| tide_enu[a] * basis[a][k]).sum());
        let tide_range = -dot(tide_ecef, look) / norm(look);
        let range = radar.slant_range;
        let (azimuth_shift, range_shift) = match self.tec {
            Some(tec) => {
                let shift = tec.azimuth.eval(radar.azimuth_time, range);
                let t = radar.azimuth_time + shift;
                (shift, tec.range.eval(t, range))
            }
            None => (0.0, 0.0),
        };
        let time = radar.azimuth_time + azimuth_shift + self.offset.azimuth_time;
        Some(Located {
            line: (time - self.rslc.first_line_time) / self.rslc.line_spacing,
            sample: (range + range_shift + tide_range + self.offset.slant_range
                - self.band.starting_range)
                / self.band.range_spacing,
            geometric_range: range,
        })
    }

    /// GSLC mask value of a located pixel.
    fn mask(&self, at: &Located) -> u8 {
        let (line, sample) = (at.line.floor() as i64, at.sample.floor() as i64);
        let centre = self.band.subswath(line, sample);
        let half = CHIP_HALF as i64;
        let corners_valid = [-half, half].iter().all(|&dl| {
            [-half, half]
                .iter()
                .all(|&ds| self.band.subswath(line + dl, sample + ds) != 0)
        });
        if corners_valid {
            centre
        } else {
            0
        }
    }
}

/// Fractional line and sample extent `[l0, l1, s0, s1]` of located pixels,
/// grown from `extent` (start from [`EMPTY_EXTENT`]).
fn grow_extent(mut extent: [f64; 4], located: &[Option<Located>]) -> [f64; 4] {
    for at in located.iter().flatten() {
        extent[0] = extent[0].min(at.line);
        extent[1] = extent[1].max(at.line);
        extent[2] = extent[2].min(at.sample);
        extent[3] = extent[3].max(at.sample);
    }
    extent
}

/// The extent of no pixels.
const EMPTY_EXTENT: [f64; 4] = [f64::MAX, f64::MIN, f64::MAX, f64::MIN];

/// The RSLC window `(row0, col0, rows, cols)` that every chip of pixels
/// within `extent` falls in, clipped to the swath.
fn radar_window(extent: [f64; 4], rslc: &Rslc, band: &RslcBand) -> Option<[usize; 4]> {
    let [l0, l1, s0, s1] = extent;
    let pad = SINC_TAPS as f64;
    let clip = |a: f64, b: f64, n: usize| -> Option<(usize, usize)> {
        let lo = (a.floor() - pad).max(0.0);
        let hi = (b.floor() + pad).min(n as f64 - 1.0);
        (hi > lo).then_some((lo as usize, (hi - lo) as usize + 1))
    };
    let (row0, rows) = clip(l0, l1, rslc.lines)?;
    let (col0, cols) = clip(s0, s1, band.samples)?;
    Some([row0, col0, rows, cols])
}

fn wrap(phase: f64) -> f32 {
    (phase
        - std::f64::consts::TAU * ((phase + std::f64::consts::PI) / std::f64::consts::TAU).floor())
        as f32
}

/// Locate the pixels of `grid` in `rows` × `cols`, row-major, in the swath or not.
fn locate_tile(
    locator: &Locator,
    projection: &Projection,
    grid: &GeoGrid,
    x: &[f64],
    (rows, cols): (std::ops::Range<usize>, std::ops::Range<usize>),
) -> Result<Vec<Option<Located>>> {
    let n = rows.len() * cols.len();
    let mut lon = Vec::with_capacity(n);
    let mut lat = Vec::with_capacity(n);
    for r in rows {
        lon.extend_from_slice(&x[cols.clone()]);
        lat.extend(std::iter::repeat_n(
            grid.y0 + r as f64 * grid.dy,
            cols.len(),
        ));
    }
    projection.to_lonlat(&mut lon, &mut lat)?;
    Ok(lon
        .par_iter()
        .zip(lat.par_iter())
        .map(|(&lo, &la)| locator.locate(lo, la))
        .collect())
}

/// Geocode `polarizations` of `band` onto `grid`. `tec` is the date's
/// ionospheric correction (`None` leaves it out of the sampling); `offset`
/// is added to every sampling position (zero leaves the geometry as is).
///
/// The grid is processed in [`TILE`] × [`TILE`] tiles: each tile's pixels
/// are located, its own RSLC window (the tile's chips plus the sinc pad) is
/// read, and its pixels are sampled from it. A pixel's value does not
/// depend on the window it is read from, so the result is the one a single
/// window under the whole grid gives.
///
/// # Errors
/// Projection, DEM or RSLC read failures, or a grid that misses the swath.
pub fn geocode_band(
    rslc: &Rslc,
    band: &RslcBand,
    polarizations: &[String],
    dem: &Dem,
    grid: &GeoGrid,
    tec: Option<&TecCorrections>,
    offset: RadarOffset,
) -> Result<GeocodedBand> {
    let locator = Locator::new(rslc, band, dem, tec, offset);
    let projection = Projection::new(grid.epsg)?;
    let x = grid.x_coordinates();
    let kernel = SincKernel::new();
    let k = 4.0 * std::f64::consts::PI / band.wavelength();
    let nan = Complex32::new(f32::NAN, f32::NAN);
    let shape = (grid.rows, grid.cols);
    let mut mask = Array2::from_elem(shape, MASK_FILL);
    let mut layers = vec![Array2::from_elem(shape, nan); polarizations.len()];
    let mut extent = EMPTY_EXTENT;
    for r0 in (0..grid.rows).step_by(TILE) {
        for c0 in (0..grid.cols).step_by(TILE) {
            let (rows, cols) = (
                r0..(r0 + TILE).min(grid.rows),
                c0..(c0 + TILE).min(grid.cols),
            );
            let tile = ndarray::s![rows.clone(), cols.clone()];
            let tile_shape = (rows.len(), cols.len());
            let located: Vec<_> = locate_tile(&locator, &projection, grid, &x, (rows, cols))?
                .into_iter()
                .map(|at| at.filter(|at| locator.inside(at)))
                .collect();
            let tile_extent = grow_extent(EMPTY_EXTENT, &located);
            extent = grow_extent(extent, &located);
            let Some([row0, col0, win_rows, win_cols]) = radar_window(tile_extent, rslc, band)
            else {
                continue;
            };
            let tile_mask: Vec<u8> = located
                .par_iter()
                .map(|at| at.as_ref().map_or(MASK_FILL, |a| locator.mask(a)))
                .collect();
            for (pol, layer) in polarizations.iter().zip(&mut layers) {
                let data =
                    rslc.read_window(band.frequency, pol, (row0, col0), (win_rows, win_cols))?;
                let values: Vec<Complex32> = located
                    .par_iter()
                    .zip(tile_mask.par_iter())
                    .map(|(at, &m)| {
                        let at = at.as_ref().filter(|_| m != 0 && m != MASK_FILL)?;
                        let time = rslc.line_time(at.line);
                        let range = band.starting_range + at.sample * band.range_spacing;
                        if !band.doppler.contains(time, range) {
                            return None;
                        }
                        let step = std::f64::consts::TAU
                            * band.doppler.eval(time, range)
                            * rslc.line_spacing;
                        let value = kernel.interpolate(
                            data.view(),
                            at.line - row0 as f64,
                            at.sample - col0 as f64,
                            step,
                        )?;
                        Some(value * Complex32::from_polar(1.0, wrap(k * at.geometric_range)))
                    })
                    .map(|v| v.unwrap_or(nan))
                    .collect();
                layer.slice_mut(tile).assign(
                    &Array2::from_shape_vec(tile_shape, values).map_err(crate::error::product)?,
                );
            }
            mask.slice_mut(tile).assign(
                &Array2::from_shape_vec(tile_shape, tile_mask).map_err(crate::error::product)?,
            );
        }
    }
    let radar_window = radar_window(extent, rslc, band).ok_or_else(|| {
        L1Error::NotFound(format!(
            "grid does not overlap frequency{} of {}",
            band.frequency, rslc.granule_id
        ))
    })?;
    Ok(GeocodedBand {
        grid: *grid,
        radar_window,
        layers,
        mask,
    })
}

/// Whether `band` of `rslc` images any pixel of `grid`, from metadata and
/// DEM geometry alone: no pixel data is read.
///
/// Each grid pixel is taken as a cell; its four corners are located (orbit
/// and DEM, no timing corrections) and the cell counts as imaged when a
/// valid sample (`validSamplesSubSwath*`) lies in the radar box of the
/// corners grown by [`FOOTPRINT_PAD`]. The test errs one way only: a cell
/// that would geocode to a valid pixel always passes, while a passing cell
/// may still geocode to none. Its cost follows the cell count, so callers
/// pass a coarse grid over the output extent (the NISAR stack uses the 40 m
/// lattice, the frequency-B posting: 1/64 of the 5 m frequency-A cells).
///
/// # Errors
/// Projection failures.
pub fn images_grid(rslc: &Rslc, band: &RslcBand, dem: &Dem, grid: &GeoGrid) -> Result<bool> {
    Ok(imaged_cells(rslc, band, dem, grid)?.contains(&true))
}

/// The per-cell test of [`images_grid`], row-major over `grid`: whether
/// each cell counts as imaged by `band` of `rslc`.
///
/// # Errors
/// Projection failures.
pub fn imaged_cells(rslc: &Rslc, band: &RslcBand, dem: &Dem, grid: &GeoGrid) -> Result<Vec<bool>> {
    let locator = Locator::new(rslc, band, dem, None, RadarOffset::default());
    let (node_rows, node_cols) = (grid.rows + 1, grid.cols + 1);
    let mut lon = Vec::with_capacity(node_rows * node_cols);
    let mut lat = Vec::with_capacity(node_rows * node_cols);
    for r in 0..node_rows {
        for c in 0..node_cols {
            lon.push(grid.x0 + (c as f64 - 0.5) * grid.dx);
            lat.push(grid.y0 + (r as f64 - 0.5) * grid.dy);
        }
    }
    Projection::new(grid.epsg)?.to_lonlat(&mut lon, &mut lat)?;
    let corners: Vec<Option<(f64, f64)>> = lon
        .par_iter()
        .zip(lat.par_iter())
        .map(|(&lo, &la)| locator.locate(lo, la).map(|at| (at.line, at.sample)))
        .collect();
    Ok((0..grid.rows * grid.cols)
        .into_par_iter()
        .map(|k| cell_imaged(band, &corners, node_cols, (k / grid.cols, k % grid.cols)))
        .collect())
}

/// Whether the grid cell `(r, c)` counts as imaged: a valid sample of
/// `band` lies in the radar box of its located corners (`corners`, row-major
/// over the `node_cols`-wide node lattice) grown by [`FOOTPRINT_PAD`].
fn cell_imaged(
    band: &RslcBand,
    corners: &[Option<(f64, f64)>],
    node_cols: usize,
    (r, c): (usize, usize),
) -> bool {
    let nodes = [
        r * node_cols + c,
        r * node_cols + c + 1,
        (r + 1) * node_cols + c,
        (r + 1) * node_cols + c + 1,
    ];
    let extent =
        nodes
            .iter()
            .filter_map(|&node| corners[node])
            .fold(EMPTY_EXTENT, |e, (line, sample)| {
                [
                    e[0].min(line),
                    e[1].max(line),
                    e[2].min(sample),
                    e[3].max(sample),
                ]
            });
    extent[0] <= extent[1]
        && band.any_valid(
            (
                (extent[0].floor() as i64).saturating_sub(FOOTPRINT_PAD),
                (extent[1].ceil() as i64).saturating_add(FOOTPRINT_PAD),
            ),
            (
                (extent[2].floor() as i64).saturating_sub(FOOTPRINT_PAD),
                (extent[3].ceil() as i64).saturating_add(FOOTPRINT_PAD),
            ),
        )
}

/// The sampling Jacobian at pixel `(row, col)` of `grid`: azimuth time (s)
/// and slant range (m) per grid row (`[0]`) and per grid column (`[1]`),
/// `[[∂t/∂row, ∂t/∂col], [∂R/∂row, ∂R/∂col]]`, by one-pixel finite
/// differences of the sampling position. `None` where the geometry does not
/// solve.
///
/// # Errors
/// Projection failures.
pub fn sampling_jacobian(
    rslc: &Rslc,
    band: &RslcBand,
    dem: &Dem,
    grid: &GeoGrid,
    tec: Option<&TecCorrections>,
    (row, col): (usize, usize),
) -> Result<Option<[[f64; 2]; 2]>> {
    let locator = Locator::new(rslc, band, dem, tec, RadarOffset::default());
    let (r, c) = (row as f64, col as f64);
    let mut x: Vec<f64> = [c, c, c + 1.0].map(|c| grid.x0 + c * grid.dx).to_vec();
    let mut y: Vec<f64> = [r, r + 1.0, r].map(|r| grid.y0 + r * grid.dy).to_vec();
    Projection::new(grid.epsg)?.to_lonlat(&mut x, &mut y)?;
    let located: Option<Vec<Located>> = x
        .iter()
        .zip(&y)
        .map(|(&lo, &la)| locator.locate(lo, la))
        .collect();
    Ok(located.map(|at| {
        let time = |k: usize| (at[k].line - at[0].line) * rslc.line_spacing;
        let range = |k: usize| (at[k].sample - at[0].sample) * band.range_spacing;
        [[time(1), time(2)], [range(1), range(2)]]
    }))
}

/// Cube node spacing (m).
pub const CUBE_POSTING: f64 = 500.0;
/// Cube heights (m above the ellipsoid), as in the RSLC geolocation grid.
pub const CUBE_HEIGHTS: std::ops::RangeInclusive<i32> = -500..=9000;
const CUBE_HEIGHT_STEP: usize = 500;

/// Ground-to-sensor LOS (east, north) on [`CUBE_POSTING`] nodes covering
/// `grid` (one node beyond each edge) at [`CUBE_HEIGHTS`], the layout of the
/// GSLC `radarGrid` cube the NISAR LOS readers interpolate with the DEM.
/// `t_mid` (s on `orbit`'s axis) seeds the zero-Doppler solve.
///
/// # Errors
/// Projection failures, or a node the orbit does not reach.
pub fn los_cube(orbit: &Orbit, t_mid: f64, grid: &GeoGrid) -> Result<crate::nisar_h5::LosCube> {
    let x_edges = [
        grid.x0 - grid.dx / 2.0,
        grid.x0 + (grid.cols as f64 - 0.5) * grid.dx,
    ];
    let y_edges = [
        grid.y0 - grid.dy / 2.0,
        grid.y0 + (grid.rows as f64 - 0.5) * grid.dy,
    ];
    let nodes = |lo: f64, hi: f64| -> Vec<f64> {
        let (a, b) = (
            (lo / CUBE_POSTING).floor() - 1.0,
            (hi / CUBE_POSTING).ceil() + 1.0,
        );
        (a as i64..=b as i64)
            .map(|k| k as f64 * CUBE_POSTING)
            .collect()
    };
    let x = nodes(x_edges[0].min(x_edges[1]), x_edges[0].max(x_edges[1]));
    let mut y = nodes(y_edges[0].min(y_edges[1]), y_edges[0].max(y_edges[1]));
    y.reverse();
    let heights: Vec<f64> = CUBE_HEIGHTS
        .step_by(CUBE_HEIGHT_STEP)
        .map(f64::from)
        .collect();
    let mut lon: Vec<f64> = y.iter().flat_map(|_| x.iter().copied()).collect();
    let mut lat: Vec<f64> = y
        .iter()
        .flat_map(|&v| std::iter::repeat_n(v, x.len()))
        .collect();
    Projection::new(grid.epsg)?.to_lonlat(&mut lon, &mut lat)?;
    let shape = (heights.len(), y.len(), x.len());
    let los: Vec<(f32, f32)> = heights
        .iter()
        .flat_map(|&h| lon.iter().zip(&lat).map(move |(&lo, &la)| (h, lo, la)))
        .collect::<Vec<_>>()
        .par_iter()
        .map(|&(h, lo, la)| {
            let (la, lo) = (la.to_radians(), lo.to_radians());
            let target = llh_to_ecef(la, lo, h);
            let radar = geo2rdr(target, orbit, t_mid)?;
            let enu = crate::geometry::line_of_sight_enu(target, la, lo, radar.platform.position);
            Ok((enu[0] as f32, enu[1] as f32))
        })
        .collect::<Result<_>>()?;
    let pick = |k: usize| {
        Array3::from_shape_vec(
            shape,
            los.iter().map(|p| if k == 0 { p.0 } else { p.1 }).collect(),
        )
        .map_err(crate::error::product)
    };
    Ok(crate::nisar_h5::LosCube {
        epsg: grid.epsg,
        east: pick(0)?,
        north: pick(1)?,
        x,
        y,
        heights,
    })
}

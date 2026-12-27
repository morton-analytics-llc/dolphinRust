//! Terrain-corrected, geocoded polarimetric covariance: a port of ISCE3
//! v0.25.24's area-projection radiometric terrain correction
//! (`cxx/isce3/geometry/RTC.cpp`, `computeRtcAreaProj`) and area-projection
//! geocoder (`cxx/isce3/geocode/GeocodeCov.cpp`, `geocodeAreaProj`), which
//! make the NISAR GCOV and OPERA RTC-S1 products.
//!
//! Both work on ground cells projected into the radar grid. The correction
//! splits each cell of a finer ground grid into four facets, spreads each
//! facet's gamma-nought and beta-nought areas over the radar samples it
//! covers, and takes the ratio of the two sums. The geocoder averages the
//! covariance of the samples under each output cell, weighted by overlap,
//! with every sample divided by that ratio.
//!
//! Radar positions here count from the outer edge of the first sample, as in
//! ISCE3, so sample `i` spans `i .. i + 1`.

use ndarray::{Array2, ArrayView2};
use num_complex::{Complex32, Complex64};
use rayon::prelude::*;

use crate::dem::Dem;
use crate::error::{L1Error, Result};
use crate::geometry::{cross, dot, geo2rdr, llh_to_ecef, norm, sub, LookSide};
use crate::grid::{GeoGrid, Projection};
use crate::orbit::{Orbit, Vec3};

/// ISCE3 `AREA_PROJECTION_RADAR_GRID_MARGIN`.
const RADAR_GRID_MARGIN: i64 = 100;
/// Weight of the opposite sign that marks a cell as folded over itself.
const SELF_INTERSECTION: f64 = 1e-5;
/// ISCE3's step into a segment when finding the row it starts in.
const SEGMENT_STEP: f64 = 1e-6;
/// Output rows worked on at a time.
const ROW_CHUNK: usize = 64;

/// A regular zero-Doppler radar grid.
#[derive(Debug, Clone, Copy)]
pub struct RadarGrid {
    /// Time of line 0 (s since the orbit epoch).
    pub start: f64,
    /// Line spacing (s).
    pub line_interval: f64,
    /// Slant range of sample 0 (m).
    pub starting_range: f64,
    /// Sample spacing (m).
    pub range_spacing: f64,
    /// Lines.
    pub lines: usize,
    /// Samples.
    pub samples: usize,
    /// Look side.
    pub look: LookSide,
}

impl RadarGrid {
    /// The sub-grid from `(line0, sample0)`.
    pub fn window(&self, line0: usize, sample0: usize, lines: usize, samples: usize) -> Self {
        Self {
            start: self.start + line0 as f64 * self.line_interval,
            starting_range: self.starting_range + sample0 as f64 * self.range_spacing,
            lines,
            samples,
            ..*self
        }
    }

    /// Integration direction that gives positive areas (ISCE3
    /// `plane_orientation`).
    fn orientation(&self) -> f64 {
        match self.look {
            LookSide::Right => 1.0,
            LookSide::Left => -1.0,
        }
    }
}

/// Where the scene is imaged: orbit, terrain and timing corrections.
pub struct Scene<'a> {
    /// Platform orbit.
    pub orbit: &'a Orbit,
    /// Terrain heights.
    pub dem: &'a Dem,
    /// Corrections `(azimuth time s, slant range m)` added at a radar
    /// position `(time, range)`.
    pub shift: &'a (dyn Fn(f64, f64) -> (f64, f64) + Sync),
}

/// A ground point and where it is imaged.
#[derive(Clone, Copy)]
struct Vertex {
    time: f64,
    y: f64,
    x: f64,
    ecef: Vec3,
}

/// Locates the points of a projected ground grid in a radar grid.
struct Locator<'a> {
    scene: &'a Scene<'a>,
    radar: RadarGrid,
    projection: Projection,
}

impl<'a> Locator<'a> {
    fn new(scene: &'a Scene<'a>, radar: RadarGrid, grid: &GeoGrid) -> Result<Self> {
        Ok(Self {
            scene,
            radar,
            projection: Projection::new(grid.epsg)?,
        })
    }

    /// The points at every `x` of row `y`; `None` where the terrain or the
    /// orbit does not reach.
    fn row(&self, x: &[f64], y: f64) -> Result<Vec<Option<Vertex>>> {
        let (mut lon, mut lat) = (x.to_vec(), vec![y; x.len()]);
        self.projection.to_lonlat(&mut lon, &mut lat)?;
        let (scene, radar_grid) = (self.scene, self.radar);
        let mid = radar_grid.start + 0.5 * radar_grid.lines as f64 * radar_grid.line_interval;
        Ok(lon
            .par_iter()
            .zip(&lat)
            .with_min_len(256)
            .map(|(&lon, &lat)| {
                let height = scene.dem.height(lon, lat).ok()?;
                if !height.is_finite() {
                    return None;
                }
                let ecef = llh_to_ecef(lat.to_radians(), lon.to_radians(), height);
                let radar = geo2rdr(ecef, scene.orbit, mid).ok()?;
                let (dt, dr) = (scene.shift)(radar.azimuth_time, radar.slant_range);
                let (time, range) = (radar.azimuth_time + dt, radar.slant_range + dr);
                Some(Vertex {
                    time,
                    y: (time - radar_grid.start) / radar_grid.line_interval + 0.5,
                    x: (range - radar_grid.starting_range) / radar_grid.range_spacing + 0.5,
                    ecef,
                })
            })
            .collect())
    }
}

/// Coordinates `n + 1` cell edges (or `n` centres) along one grid axis.
struct Axis {
    edge: f64,
    step: f64,
    cells: usize,
}

impl Axis {
    fn new(centre: f64, step: f64, cells: usize, upsampling: usize) -> Self {
        Self {
            edge: centre - 0.5 * step,
            step: step / upsampling as f64,
            cells: cells * upsampling,
        }
    }

    fn edges(&self) -> Vec<f64> {
        (0..=self.cells).map(|i| self.edge(i)).collect()
    }

    fn centres(&self) -> Vec<f64> {
        (0..self.cells).map(|i| self.centre(i)).collect()
    }

    fn edge(&self, i: usize) -> f64 {
        self.edge + i as f64 * self.step
    }

    fn centre(&self, i: usize) -> f64 {
        self.edge + (i as f64 + 0.5) * self.step
    }
}

/// Overlap weights of a polygon with the radar samples around it.
struct Weights {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
    total: f64,
}

impl Weights {
    fn new((rows, cols): (usize, usize)) -> Self {
        Self {
            rows,
            cols,
            values: vec![0.0; rows * cols],
            total: 0.0,
        }
    }

    fn clear(&mut self) {
        self.values.fill(0.0);
        self.total = 0.0;
    }

    fn add(&mut self, row: usize, col: usize, area: f64) {
        self.values[row * self.cols + col] += area;
        self.total += area;
    }

    /// Add the signed area under the segment `a`-`b` (`(y, x)` points), ISCE3
    /// `areaProjIntegrateSegment`.
    fn segment(&mut self, (y1, x1): (f64, f64), (y2, x2): (f64, f64), orientation: f64) {
        let (last_row, last_col) = (self.rows as f64 - 1.0, self.cols as f64 - 1.0);
        if x2 == x1
            || (x1 < 0.0 && x2 < 0.0)
            || (x1 >= last_col && x2 >= last_col)
            || (y1 < 0.0 && y2 < 0.0)
            || (y1 >= last_row && y2 >= last_row)
            || [y1, y2, x1, x2].iter().any(|v| v.is_nan())
        {
            return;
        }
        let slope = (y2 - y1) / (x2 - x1);
        let offset = y1 - slope * x1;
        let (start, end, sign) = if x2 > x1 {
            (x1, x2, orientation)
        } else {
            (x2, x1, -orientation)
        };
        let mut x = start.max(0.0);
        while x < end {
            let y = slope * x + offset;
            let col = x.floor();
            let row = (slope * (x + SEGMENT_STEP) + offset).floor();
            if row < 0.0 {
                x = -offset / slope;
                continue;
            }
            if row > last_row {
                x = (last_row - offset) / slope;
                continue;
            }
            let next = if slope == 0.0 {
                col + 1.0
            } else if slope > 0.0 {
                ((row + 1.0 - offset) / slope).min(col + 1.0)
            } else {
                ((row - offset) / slope).min(col + 1.0)
            }
            .min(end);
            if x == next || col > last_col {
                break;
            }
            let mean = (slope * next + offset + y - 2.0 * row) / 2.0;
            let (row, col, width) = (row as usize, col as usize, sign * (next - x));
            self.add(row, col, width * mean);
            for above in 0..row {
                self.add(above, col, width);
            }
            x = next;
        }
    }

    fn polygon(&mut self, points: &[(f64, f64)], orientation: f64) {
        for (i, &a) in points.iter().enumerate() {
            self.segment(a, points[(i + 1) % points.len()], orientation);
        }
    }
}

/// The radar samples around a cell: ISCE3's window, one sample wider than
/// the cell on each side.
struct Window {
    y0: i64,
    x0: i64,
    shape: (usize, usize),
}

impl Window {
    /// `None` when the cell lies outside the radar grid and its margin.
    fn around(corners: &[Vertex; 4], radar: &RadarGrid) -> Option<Self> {
        let axis = |of: fn(&Vertex) -> f64, count: usize| {
            let values = corners.map(|v| of(&v));
            let low = values.iter().copied().fold(f64::INFINITY, f64::min).floor() as i64 - 1;
            let high = values
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .ceil() as i64
                + 1;
            let last = count as i64 - 1;
            (low >= -RADAR_GRID_MARGIN
                && low <= last + 1
                && high <= last + 1 + RADAR_GRID_MARGIN
                && high >= -1)
                .then_some((low, (high - low + 1) as usize))
        };
        let (y0, rows) = axis(|v| v.y, radar.lines)?;
        let (x0, cols) = axis(|v| v.x, radar.samples)?;
        Some(Self {
            y0,
            x0,
            shape: (rows, cols),
        })
    }

    fn local(&self, v: &Vertex) -> (f64, f64) {
        (v.y - self.y0 as f64, v.x - self.x0 as f64)
    }

    /// Radar `(line, sample)` of weight `i`.
    fn sample(&self, i: usize) -> (i64, i64) {
        (
            self.y0 + (i / self.shape.1) as i64,
            self.x0 + (i % self.shape.1) as i64,
        )
    }
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    a.map(|v| v * s)
}

fn unit(a: Vec3) -> Vec3 {
    scale(a, 1.0 / norm(a))
}

/// Facet areas; ISCE3 leaves the last lit facet's values in place when a
/// facet faces away from the radar.
#[derive(Clone, Copy, Default)]
struct FacetArea {
    gamma: f64,
    sigma: f64,
    beta: f64,
}

impl FacetArea {
    /// ISCE3 `computeFacet` with beta nought from the projection angle.
    fn update(&mut self, centre: Vec3, left: Vec3, right: Vec3, look: Vec3, image_normal: Vec3) {
        let normal = unit(cross(sub(right, centre), sub(left, centre)));
        let cos_incidence = dot(normal, look);
        if cos_incidence <= 0.0 {
            self.gamma = 0.0;
            return;
        }
        let (p1, p2, p3) = (
            norm(sub(centre, left)),
            norm(sub(right, left)),
            norm(sub(centre, right)),
        );
        let h = 0.5 * (p1 + p2 + p3);
        self.sigma = (h * (h - p1) * (h - p2) * (h - p3)).sqrt();
        self.beta = self.sigma * dot(normal, image_normal);
        self.gamma = cos_incidence * self.sigma;
    }
}

/// Area normalization factors on the radar grid: gamma nought = beta nought
/// divided by `gamma`. NaN where no ground cell lands.
pub struct AreaFactors {
    /// Gamma-nought area over beta-nought area.
    pub gamma: Array2<f32>,
    /// Sigma-nought area over beta-nought area.
    pub sigma: Array2<f32>,
}

/// ISCE3 `computeRtcAreaProj` for beta-nought input: the area factors of
/// `radar` from the terrain under `grid`, whose cells are divided
/// `upsampling` times each way.
///
/// # Errors
/// An unknown projection.
pub fn area_factors(
    scene: &Scene,
    radar: RadarGrid,
    grid: &GeoGrid,
    upsampling: usize,
) -> Result<AreaFactors> {
    let locator = Locator::new(scene, radar, grid)?;
    let (rows, cols) = (
        Axis::new(grid.y0, grid.dy, grid.rows, upsampling),
        Axis::new(grid.x0, grid.dx, grid.cols, upsampling),
    );
    let (edges, centres) = (cols.edges(), cols.centres());
    let shape = (radar.lines, radar.samples);
    let mut sums = [(); 3].map(|()| Array2::<f32>::zeros(shape));
    let mut top = locator.row(&edges, rows.edge(0))?;
    for first in (0..rows.cells).step_by(ROW_CHUNK) {
        let chunk = first..(first + ROW_CHUNK).min(rows.cells);
        let mut lines = vec![top];
        let mut middles = Vec::with_capacity(chunk.len());
        for i in chunk.clone() {
            lines.push(locator.row(&edges, rows.edge(i + 1))?);
            middles.push(locator.row(&centres, rows.centre(i))?);
        }
        let parts: Vec<Vec<((usize, usize), FacetArea)>> = (0..chunk.len())
            .into_par_iter()
            .map(|i| facet_areas(scene.orbit, &radar, &lines[i], &lines[i + 1], &middles[i]))
            .collect();
        for (at, area) in parts.into_iter().flatten() {
            sums[0][at] += area.gamma as f32;
            sums[1][at] += area.sigma as f32;
            sums[2][at] += area.beta as f32;
        }
        top = lines.pop().unwrap_or_default();
    }
    let [mut gamma, mut sigma, beta] = sums;
    for area in [&mut gamma, &mut sigma] {
        area.zip_mut_with(&beta, |a, &b| *a = if b == 0.0 { f32::NAN } else { *a / b });
    }
    Ok(AreaFactors { gamma, sigma })
}

/// Area each cell of one ground row adds to the radar samples (ISCE3
/// `_RunBlock`).
fn facet_areas(
    orbit: &Orbit,
    radar: &RadarGrid,
    top: &[Option<Vertex>],
    bottom: &[Option<Vertex>],
    middle: &[Option<Vertex>],
) -> Vec<((usize, usize), FacetArea)> {
    let orientation = radar.orientation();
    let mut out = Vec::new();
    let mut area = FacetArea::default();
    for (j, centre) in middle.iter().enumerate() {
        let (Some(v00), Some(v01), Some(v10), Some(v11), Some(centre)) =
            (top[j], top[j + 1], bottom[j], bottom[j + 1], *centre)
        else {
            continue;
        };
        let Some(window) = Window::around(&[v00, v01, v10, v11], radar) else {
            continue;
        };
        let Ok(platform) = orbit.state(centre.time) else {
            continue;
        };
        let look = unit(sub(platform.position, centre.ecef));
        let image_normal = scale(unit(cross(platform.velocity, look)), orientation);
        let c = window.local(&centre);
        let mut weights = Weights::new(window.shape);
        for (left, right) in [(v00, v01), (v01, v11), (v11, v10), (v10, v00)] {
            weights.clear();
            weights.polygon(&[c, window.local(&left), window.local(&right)], orientation);
            area.update(centre.ecef, left.ecef, right.ecef, look, image_normal);
            for (i, &w) in weights.values.iter().enumerate() {
                let (y, x) = window.sample(i);
                if w == 0.0
                    || y < 0
                    || x < 0
                    || y >= radar.lines as i64
                    || x >= radar.samples as i64
                {
                    continue;
                }
                let w = w / weights.total;
                out.push((
                    (y as usize, x as usize),
                    FacetArea {
                        gamma: w * area.gamma,
                        sigma: w * area.sigma,
                        beta: w * area.beta,
                    },
                ));
            }
        }
    }
    out
}

/// A geocoded covariance matrix.
pub struct Covariance {
    /// Diagonal terms `⟨|S|²⟩`, one per channel; NaN outside the swath.
    pub power: Vec<Array2<f32>>,
    /// Terms `⟨S_i S_j*⟩` for `i < j`, in the order `01, 02, .., 12, ..`.
    pub cross: Vec<Array2<Complex32>>,
    /// Radar samples averaged.
    pub looks: Array2<f32>,
    /// Gamma-nought to sigma-nought factor.
    pub gamma_to_sigma: Array2<f32>,
}

impl Covariance {
    /// Fill the cells no radar sample reached with `next`'s, on the same grid.
    pub fn fill(&mut self, next: &Self) {
        let empty = self.looks.mapv(f32::is_nan);
        fill_where(&empty, &mut self.looks, &next.looks);
        fill_where(&empty, &mut self.gamma_to_sigma, &next.gamma_to_sigma);
        for (to, from) in self.power.iter_mut().zip(&next.power) {
            fill_where(&empty, to, from);
        }
        for (to, from) in self.cross.iter_mut().zip(&next.cross) {
            fill_where(&empty, to, from);
        }
    }
}

fn fill_where<T: Copy>(empty: &Array2<bool>, to: &mut Array2<T>, from: &Array2<T>) {
    ndarray::Zip::from(to)
        .and(from)
        .and(empty)
        .for_each(|to, &from, &empty| {
            if empty {
                *to = from;
            }
        });
}

/// One averaged output cell.
struct Cell {
    power: Vec<f32>,
    cross: Vec<Complex32>,
    looks: f32,
    gamma_to_sigma: f32,
}

/// ISCE3 `geocodeAreaProj`: average the covariance of `channels` (beta
/// nought amplitudes on `radar`) over each cell of `grid`, divided by the
/// terrain `factors`. `usable` says which radar samples count.
///
/// # Errors
/// No channel, or a channel or factor whose shape is not the radar grid's.
pub fn geocode_covariance(
    scene: &Scene,
    radar: RadarGrid,
    grid: &GeoGrid,
    channels: &[ArrayView2<Complex32>],
    factors: &AreaFactors,
    usable: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Result<Covariance> {
    let shape = (radar.lines, radar.samples);
    if channels.is_empty()
        || channels.iter().any(|c| c.dim() != shape)
        || factors.gamma.dim() != shape
        || factors.sigma.dim() != shape
    {
        return Err(L1Error::Product(
            "covariance inputs are not on the radar grid".into(),
        ));
    }
    let locator = Locator::new(scene, radar, grid)?;
    let (rows, cols) = (
        Axis::new(grid.y0, grid.dy, grid.rows, 1),
        Axis::new(grid.x0, grid.dx, grid.cols, 1),
    );
    let edges = cols.edges();
    let nan = f32::NAN;
    let out_shape = (grid.rows, grid.cols);
    let pairs = channels.len() * (channels.len() - 1) / 2;
    let mut out = Covariance {
        power: vec![Array2::from_elem(out_shape, nan); channels.len()],
        cross: vec![Array2::from_elem(out_shape, Complex32::new(nan, nan)); pairs],
        looks: Array2::from_elem(out_shape, nan),
        gamma_to_sigma: Array2::from_elem(out_shape, nan),
    };
    let average = |corners: &[Vertex; 4]| average_cell(corners, &radar, channels, factors, usable);
    let mut top = locator.row(&edges, rows.edge(0))?;
    for i in 0..rows.cells {
        let bottom = locator.row(&edges, rows.edge(i + 1))?;
        let cells: Vec<Option<Cell>> = (0..cols.cells)
            .into_par_iter()
            .with_min_len(64)
            .map(|j| average(&[top[j]?, top[j + 1]?, bottom[j + 1]?, bottom[j]?]))
            .collect();
        for (j, cell) in cells.into_iter().enumerate() {
            let Some(cell) = cell else { continue };
            for (layer, value) in out.power.iter_mut().zip(cell.power) {
                layer[(i, j)] = value;
            }
            for (layer, value) in out.cross.iter_mut().zip(cell.cross) {
                layer[(i, j)] = value;
            }
            out.looks[(i, j)] = cell.looks;
            out.gamma_to_sigma[(i, j)] = cell.gamma_to_sigma;
        }
        top = bottom;
    }
    Ok(out)
}

/// Overlap of a ground cell with each radar sample. A cell folded over
/// itself is split into two triangles whose overlaps add.
fn cell_weights(corners: [(f64, f64); 4], shape: (usize, usize), orientation: f64) -> Weights {
    let mut weights = Weights::new(shape);
    weights.polygon(&corners, orientation);
    let total = weights.total;
    let folded = |w: &f64| w * total < 0.0 && w.abs() > SELF_INTERSECTION;
    if !weights.values.iter().any(folded) {
        return weights;
    }
    let [a, b, c, d] = corners;
    let (mut first, mut second) = (Weights::new(shape), Weights::new(shape));
    first.polygon(&[a, b, c], orientation);
    second.polygon(&[a, c, d], orientation);
    weights.values = first
        .values
        .iter()
        .zip(&second.values)
        .map(|(p, q)| (p.abs() + q.abs()).min(1.0))
        .collect();
    weights.total = weights.values.iter().sum();
    weights
}

/// The mean covariance under the cell with corners `v00, v01, v11, v10`.
fn average_cell(
    corners: &[Vertex; 4],
    radar: &RadarGrid,
    channels: &[ArrayView2<Complex32>],
    factors: &AreaFactors,
    usable: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Option<Cell> {
    let window = Window::around(corners, radar)?;
    let weights = cell_weights(
        corners.map(|v| window.local(&v)),
        window.shape,
        radar.orientation(),
    );
    let n = channels.len();
    let mut power = vec![0.0_f64; n];
    let mut cross_terms = vec![Complex64::new(0.0, 0.0); n * (n - 1) / 2];
    let (mut looks, mut gamma_area, mut sigma_area) = (0.0, 0.0, 0.0);
    for (i, w) in weights.values.iter().enumerate() {
        let (y, x) = window.sample(i);
        // ISCE3 leaves the last line and sample out.
        if *w == 0.0
            || y < 0
            || x < 0
            || y >= radar.lines as i64 - 1
            || x >= radar.samples as i64 - 1
        {
            continue;
        }
        let at = (y as usize, x as usize);
        let factor = f64::from(factors.gamma[at]);
        if factor.is_nan() || !usable(at.0, at.1) {
            continue;
        }
        let w = w.abs();
        looks += w;
        gamma_area += factor * w;
        sigma_area += f64::from(factors.sigma[at]) * w;
        let w = w / factor;
        let mut pair = 0;
        for (a, channel) in channels.iter().enumerate() {
            let value = channel[at];
            power[a] += f64::from(value.norm_sqr()) * w;
            for other in &channels[a + 1..] {
                let product = value * other[at].conj();
                cross_terms[pair] +=
                    Complex64::new(f64::from(product.re), f64::from(product.im)) * w;
                pair += 1;
            }
        }
    }
    (looks > 0.0).then(|| Cell {
        power: power.iter().map(|v| (v / looks) as f32).collect(),
        cross: cross_terms
            .iter()
            .map(|v| Complex32::new((v.re / looks) as f32, (v.im / looks) as f32))
            .collect(),
        looks: looks as f32,
        gamma_to_sigma: (gamma_area / sigma_area) as f32,
    })
}

/// The samples of `radar` that `grid` needs, with ISCE3's 50-sample margin:
/// `(line0, sample0, lines, samples)`, or `None` when the grid is not imaged.
///
/// # Errors
/// An unknown projection.
pub fn radar_window(
    scene: &Scene,
    radar: &RadarGrid,
    grid: &GeoGrid,
) -> Result<Option<[usize; 4]>> {
    const MARGIN: f64 = 50.0;
    let locator = Locator::new(scene, *radar, grid)?;
    let (rows, cols) = (
        Axis::new(grid.y0, grid.dy, grid.rows, 1),
        Axis::new(grid.x0, grid.dx, grid.cols, 1),
    );
    let edges = cols.edges();
    let mut extent = [f64::MAX, f64::MIN, f64::MAX, f64::MIN];
    for i in 0..=rows.cells {
        let border = i == 0 || i == rows.cells;
        let x = if border {
            &edges[..]
        } else {
            &[edges[0], edges[cols.cells]][..]
        };
        for v in locator.row(x, rows.edge(i))?.into_iter().flatten() {
            extent[0] = extent[0].min(v.y);
            extent[1] = extent[1].max(v.y);
            extent[2] = extent[2].min(v.x);
            extent[3] = extent[3].max(v.x);
        }
    }
    let clip = |low: f64, high: f64, count: usize| {
        let last = count as f64 - 1.0;
        let first = (low.floor() - MARGIN).max(0.0);
        let end = (high.ceil() + MARGIN).min(last);
        (end > first).then_some((first as usize, (end - first) as usize + 1))
    };
    Ok(clip(extent[0], extent[1], radar.lines)
        .zip(clip(extent[2], extent[3], radar.samples))
        .map(|((y0, lines), (x0, samples))| [y0, x0, lines, samples]))
}

/// ISCE3 `symmetrizeCrossPolChannels`: the mean of HV and VH, equal for a
/// reciprocal target.
pub fn symmetrize(hv: &mut Array2<Complex32>, vh: &Array2<Complex32>) {
    hv.zip_mut_with(vh, |a, &b| *a = (*a + b) * 0.5);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quadrilateral's weights are its overlap with each sample, whichever
    /// way the radar looks.
    #[test]
    fn weights_are_sample_overlaps() {
        let clockwise = [(1.0, 1.25), (1.0, 2.75), (2.5, 2.75), (2.5, 1.25)];
        let w = cell_weights(clockwise, (5, 5), 1.0);
        let at = |r: usize, c: usize| w.values[r * 5 + c].abs();
        for (r, c, area) in [(1, 1, 0.75), (1, 2, 0.75), (2, 1, 0.375), (2, 2, 0.375)] {
            assert!((at(r, c) - area).abs() < 1e-9, "({r}, {c}): {}", at(r, c));
        }
        assert!((w.total.abs() - 2.25).abs() < 1e-9);
        let left = cell_weights(clockwise, (5, 5), -1.0);
        assert!((w.total + left.total).abs() < 1e-12);
    }

    /// A folded cell keeps both halves instead of cancelling them.
    #[test]
    fn folded_cell_adds_both_triangles() {
        // Uneven, as ISCE3 finds a fold by weights against the total's sign.
        let bow_tie = [(1.0, 1.0), (1.0, 3.0), (3.0, 1.0), (3.0, 4.0)];
        let w = cell_weights(bow_tie, (6, 6), 1.0);
        assert!(w.values.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(w.total > 1.9, "{}", w.total);
    }
}

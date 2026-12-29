//! Geocode one Sentinel-1 burst onto a projected grid (COMPASS-equivalent).
//!
//! Every date is geocoded independently onto the same fixed burst grid, so the
//! geocoding *is* the coregistration: precise orbits and the DEM put each
//! date's samples on the same ground pixel (as COMPASS does for OPERA
//! CSLC-S1). One interpolation per date instead of resample-then-geocode.
//!
//! Per output pixel: grid (x, y) → lon/lat → DEM height → ECEF target →
//! zero-Doppler `geo2rdr` → timing corrections → fractional burst line/sample
//! → 8×8 sinc on the deramped, Doppler-demodulated chip → reramp → flatten: multiply by
//! `exp(+j4πR/λ)` with R the geometric (uncorrected) slant range, which
//! removes the SLC's `exp(−j4πR/λ)` propagation phase. That is ISCE3
//! `geocodeSlc` with `flatten = true`, `flattenWithCorrectedSRng = false`, as
//! COMPASS calls it for OPERA CSLC-S1.
//! Pixels sampled outside the burst's valid window are NaN.
//!
//! The corrections, solid earth tide and ionospheric delay included, move the
//! sample only: flattening uses the geometric range, so their phase stays in
//! the CSLC for the displacement workflow to remove, as in OPERA CSLC-S1.

use dolphin_corrections::ionosphere::IonexMaps;
use ndarray::{Array2, ArrayView2, Axis};
use num_complex::Complex32;
use rayon::prelude::*;

use crate::correction_grid::CorrectionGrid;
use crate::dem::Dem;
use crate::error::Result;
use crate::geometry::{geo2rdr, llh_to_ecef};
use crate::grid::{GeoGrid, Projection};
use crate::interp::SincKernel;
use crate::orbit::Orbit;
use crate::safe::S1Burst;
use crate::tops::{TimingCorrections, TopsCarrier};

/// Grid rows transformed to lon/lat per chunk.
const ROW_CHUNK: usize = 128;

/// A geocoded burst on a [`GeoGrid`].
#[derive(Debug, Clone)]
pub struct GeocodedBurst {
    /// The grid.
    pub grid: GeoGrid,
    /// Complex samples, NaN outside the burst's valid window.
    pub data: Array2<Complex32>,
    /// Reramp (azimuth carrier) and flattening phases (rad, wrapped), when
    /// requested: OPERA's `azimuth_carrier_phase` / `flattening_phase`.
    pub phases: Option<(Array2<f32>, Array2<f32>)>,
}

/// One geocoded pixel.
#[derive(Clone, Copy)]
struct Pixel {
    value: Complex32,
    carrier: f32,
    flatten: f32,
}

fn wrap(phase: f64) -> f32 {
    (phase
        - std::f64::consts::TAU * ((phase + std::f64::consts::PI) / std::f64::consts::TAU).floor())
        as f32
}

/// A burst with the TOPS carrier removed (ISCE3 `carrierPhaseDeramp`). The
/// whole burst is held: samples outside the valid window are zeros that a
/// kernel at its edge reads, as in COMPASS.
pub struct DerampedBurst {
    /// Deramped samples, lines × samples.
    pub samples: Array2<Complex32>,
}

impl DerampedBurst {
    /// Read `burst` and multiply by `exp(−jφ)`.
    pub fn read(burst: &S1Burst, carrier: &TopsCarrier) -> Result<Self> {
        let mut samples = burst.read_all()?;
        let spacing = burst.range_pixel_spacing();
        samples
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(r, mut line)| {
                for (c, value) in line.iter_mut().enumerate() {
                    let range = carrier.starting_range() + c as f64 * spacing;
                    let phase = carrier.compass_phase(r as f64, range);
                    *value *= Complex32::from_polar(1.0, wrap(-phase));
                }
            });
        Ok(Self { samples })
    }

    fn view(&self) -> ArrayView2<'_, Complex32> {
        self.samples.view()
    }
}

/// Inputs shared by every pixel of one burst.
struct PixelContext<'a> {
    burst: &'a S1Burst,
    orbit: &'a Orbit,
    dem: &'a Dem,
    corrections: &'a TimingCorrections,
    deramped: &'a DerampedBurst,
    kernel: &'a SincKernel,
    t_mid: f64,
    grid: &'a CorrectionGrid,
}

impl PixelContext<'_> {
    /// Sample at `(lon, lat)` degrees, or `None` outside the burst or where
    /// the DEM has no valid height.
    fn sample(&self, lon: f64, lat: f64) -> Option<Pixel> {
        let height = self.dem.height(lon, lat).ok().filter(|h| h.is_finite())?;
        let (la, lo) = (lat.to_radians(), lon.to_radians());
        let target = llh_to_ecef(la, lo, height);
        let radar = geo2rdr(target, self.orbit, self.t_mid).ok()?;
        let (t, range) = self.grid.apply(radar.azimuth_time, radar.slant_range);
        let line = self.corrections.line(t);
        let carrier = self.corrections.carrier();
        let sample = (range - carrier.starting_range()) / self.burst.range_pixel_spacing();
        if !self.burst.images(line, sample) {
            return None;
        }
        let doppler_step =
            std::f64::consts::TAU * carrier.centroid(range) * self.burst.azimuth_time_interval;
        let value = self
            .kernel
            .interpolate(self.deramped.view(), line, sample, doppler_step)?;
        let carrier_phase = carrier.compass_phase(line, range);
        let flatten = 4.0 * std::f64::consts::PI * radar.slant_range / self.burst.wavelength();
        let (carrier_w, flatten_w) = (wrap(carrier_phase), wrap(flatten));
        Some(Pixel {
            value: value
                * Complex32::from_polar(1.0, carrier_w)
                * Complex32::from_polar(1.0, flatten_w),
            carrier: carrier_w,
            flatten: flatten_w,
        })
    }
}

/// Geocode `burst` (its `orbit` and the stack `dem`) onto `grid`.
/// `keep_phases` also
/// returns the carrier and flattening phase layers. `ionosphere` is the
/// date's GIM; `None` leaves the ionospheric delay out of the sampling.
pub fn geocode_burst(
    burst: &S1Burst,
    orbit: &Orbit,
    dem: &Dem,
    grid: &GeoGrid,
    keep_phases: bool,
    ionosphere: Option<&IonexMaps>,
) -> Result<GeocodedBurst> {
    let corrections = TimingCorrections::new(burst, orbit)?;
    let correction_grid = CorrectionGrid::new(burst, orbit, dem, &corrections, ionosphere)?;
    let deramped = DerampedBurst::read(burst, corrections.carrier())?;
    let kernel = SincKernel::new();
    let context = PixelContext {
        burst,
        orbit,
        dem,
        corrections: &corrections,
        deramped: &deramped,
        kernel: &kernel,
        t_mid: orbit.seconds(burst.sensing_mid()),
        grid: &correction_grid,
    };
    let projection = Projection::new(grid.epsg)?;
    let nan = Complex32::new(f32::NAN, f32::NAN);
    let mut data = Array2::from_elem((grid.rows, grid.cols), nan);
    let phase_shape = if keep_phases {
        (grid.rows, grid.cols)
    } else {
        (0, 0)
    };
    let mut carrier = Array2::from_elem(phase_shape, f32::NAN);
    let mut flatten = Array2::from_elem(phase_shape, f32::NAN);
    let x = grid.x_coordinates();
    for chunk0 in (0..grid.rows).step_by(ROW_CHUNK) {
        let chunk_rows = ROW_CHUNK.min(grid.rows - chunk0);
        let (lon, lat) = chunk_lonlat(&projection, grid, &x, chunk0, chunk_rows)?;
        let pixels: Vec<Vec<Option<Pixel>>> = (0..chunk_rows)
            .into_par_iter()
            .map(|r| {
                let offset = r * grid.cols;
                (0..grid.cols)
                    .map(|c| context.sample(lon[offset + c], lat[offset + c]))
                    .collect()
            })
            .collect();
        for (r, row) in pixels.into_iter().enumerate() {
            for (c, pixel) in row.into_iter().enumerate() {
                let Some(p) = pixel else { continue };
                let at = (chunk0 + r, c);
                data[at] = p.value;
                if keep_phases {
                    carrier[at] = p.carrier;
                    flatten[at] = p.flatten;
                }
            }
        }
    }
    Ok(GeocodedBurst {
        grid: *grid,
        data,
        phases: keep_phases.then_some((carrier, flatten)),
    })
}

fn chunk_lonlat(
    projection: &Projection,
    grid: &GeoGrid,
    x: &[f64],
    row0: usize,
    rows: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut lon = Vec::with_capacity(rows * grid.cols);
    let mut lat = Vec::with_capacity(rows * grid.cols);
    for r in row0..row0 + rows {
        lon.extend_from_slice(x);
        lat.extend(std::iter::repeat_n(grid.y0 + r as f64 * grid.dy, grid.cols));
    }
    projection.to_lonlat(&mut lon, &mut lat)?;
    Ok((lon, lat))
}

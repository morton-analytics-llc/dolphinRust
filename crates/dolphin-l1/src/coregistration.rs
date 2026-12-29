//! Coregistration of a NISAR RSLC to a reference acquisition: a port of the
//! InSAR workflow's `rdr2geo`, `geo2rdr`, `coarse_resample`, `dense_offsets`,
//! `rubbersheet` and `fine_resample` steps
//! (`python/packages/nisar/workflows/insar.py`, ISCE3 v0.25.24).

use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, Axis};
use num_complex::Complex32;

use crate::dem::Dem;
use crate::error::Result;
use crate::geometry::{geo2rdr, topo_row};
use crate::interferogram::resample;
use crate::pixel_offsets::{match_offsets, MatchOptions, PixelOffsets};
use crate::rslc::{Rslc, RslcBand};
use crate::rubbersheet::{clean, to_slc_grid};

/// Where each reference pixel lies in the secondary, as offsets in secondary
/// pixels; NaN where it falls outside.
pub struct Offsets {
    /// Azimuth offset (lines).
    pub azimuth: Array2<f64>,
    /// Range offset (samples).
    pub range: Array2<f64>,
}

/// A coregistered pair of one frequency band.
pub struct Coregistration {
    /// Offsets from orbits and DEM alone; the range offset flattens the
    /// interferogram.
    pub geometric: Offsets,
    /// Residual offsets matched between the coarsely coregistered images.
    pub matched: PixelOffsets,
    /// Geometric plus cleaned residual offsets.
    pub refined: Offsets,
}

/// Geometric offsets (`isce3::geometry::Topo`, `isce3::geometry::Geo2rdr`).
pub fn geometric_offsets(
    reference: &Rslc,
    secondary: &Rslc,
    frequency: char,
    dem: &Dem,
) -> Result<Offsets> {
    let band = reference.band(frequency)?;
    let target = secondary.band(frequency)?;
    let ranges: Vec<f64> = (0..band.samples)
        .map(|j| band.starting_range + j as f64 * band.range_spacing)
        .collect();
    let mean = dem.mean_height();
    let last_time = secondary.line_time((secondary.lines - 1) as f64);
    let middle = 0.5 * (secondary.first_line_time + last_time);
    let shape = (reference.lines, band.samples);
    let mut azimuth = Array2::from_elem(shape, f64::NAN);
    let mut range = Array2::from_elem(shape, f64::NAN);
    azimuth
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(range.axis_iter_mut(Axis(0)))
        .enumerate()
        .try_for_each(|(line, (mut azimuth, mut range))| -> Result<()> {
            let ground = topo_row(
                &reference.orbit.state(reference.line_time(line as f64))?,
                reference.look_side,
                &ranges,
                |lon, lat| dem.height(lon, lat).unwrap_or(mean),
                mean,
            )?;
            for (sample, ground) in ground.iter().enumerate() {
                let Ok(found) = geo2rdr(ground.ecef, &secondary.orbit, middle) else {
                    continue;
                };
                let at_line =
                    (found.azimuth_time - secondary.first_line_time) / secondary.line_spacing;
                let at_sample = (found.slant_range - target.starting_range) / target.range_spacing;
                let inside = (0.0..=(secondary.lines - 1) as f64).contains(&at_line)
                    && (0.0..=(target.samples - 1) as f64).contains(&at_sample);
                if inside {
                    azimuth[sample] = at_line - line as f64;
                    range[sample] = at_sample - sample as f64;
                }
            }
            Ok(())
        })?;
    Ok(Offsets { azimuth, range })
}

/// Resample a secondary image of `frequency` onto the reference grid.
pub fn resample_secondary(
    secondary: &Rslc,
    frequency: char,
    image: ArrayView2<Complex32>,
    offsets: &Offsets,
) -> Result<Array2<Complex32>> {
    let band = secondary.band(frequency)?;
    let step = |line: f64, sample: f64| {
        let time = secondary.line_time(line);
        let range = band.starting_range + sample * band.range_spacing;
        band.doppler.contains(time, range).then(|| {
            band.doppler.eval(time, range) * std::f64::consts::TAU * secondary.line_spacing
        })
    };
    Ok(resample(
        image,
        offsets.azimuth.view(),
        offsets.range.view(),
        step,
    ))
}

/// Coregister `secondary` to `reference` on one co-polarised channel, whose
/// offsets serve every channel of the band (`process_single_co_pol_offset`).
pub fn coregister(
    (reference, reference_image): (&Rslc, ArrayView2<Complex32>),
    (secondary, secondary_image): (&Rslc, ArrayView2<Complex32>),
    frequency: char,
    dem: &Dem,
) -> Result<Coregistration> {
    let geometric = geometric_offsets(reference, secondary, frequency, dem)?;
    let coarse = resample_secondary(secondary, frequency, secondary_image, &geometric)?;
    let options = MatchOptions::default();
    let matched = match_offsets(reference_image, coarse.view(), options);

    // Reference line and sample at the centre of each template.
    let centres = |count: usize, half_search: usize, window: usize, skip: usize| {
        (0..count)
            .map(|i| half_search + window / 2 + i * skip)
            .collect::<Vec<_>>()
    };
    let (count_rows, count_cols) = matched.azimuth.dim();
    let (search, window, skip) = (options.half_search, options.window, options.skip);
    let rows = centres(count_rows, search.0, window.0, skip.0);
    let cols = centres(count_cols, search.1, window.1, skip.1);
    let (first, second) = (reference.band(frequency)?, secondary.band(frequency)?);
    let valid = Array2::from_shape_fn((count_rows, count_cols), |(i, j)| {
        in_both_swaths(first, second, &geometric, (rows[i], cols[j]))
    });
    let residual = clean(
        matched.azimuth.view(),
        matched.range.view(),
        Some(valid.view()),
    );
    let position = |values: &[usize]| values.iter().map(|&v| v as f64).collect::<Vec<_>>();
    let (rows, cols) = (position(&rows), position(&cols));
    let [azimuth, range] =
        residual.map(|r| to_slc_grid(r.view(), &rows, &cols, geometric.azimuth.dim()));
    let refined = Offsets {
        azimuth: &geometric.azimuth + &azimuth,
        range: &geometric.range + &range,
    };
    Ok(Coregistration {
        geometric,
        matched,
        refined,
    })
}

/// Whether a reference pixel and the secondary pixel it maps to both lie in a
/// valid sub-swath (`generate_insar_mask`).
fn in_both_swaths(
    reference: &RslcBand,
    secondary: &RslcBand,
    offsets: &Offsets,
    (line, sample): (usize, usize),
) -> bool {
    let azimuth = offsets.azimuth[(line, sample)];
    let range = offsets.range[(line, sample)];
    !azimuth.is_nan()
        && reference.subswath(line as i64, sample as i64) > 0
        && secondary.subswath(
            (line as f64 + azimuth).round_ties_even() as i64,
            (sample as f64 + range).round_ties_even() as i64,
        ) > 0
}

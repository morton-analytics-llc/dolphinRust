//! Scatterers stacked in one output pixel, separated in height
//! ([`dolphin_phaselink::tomography`]).
//!
//! Runs after the displacement products and leaves them as they are. Each
//! output pixel is judged on the full-resolution samples inside it, from the first
//! burst that images it: a wider window mixes in brighter neighbours. Heights are
//! relative to the pixel's dominant scatterer, whose own height over the DEM is
//! `dem_error.tif`.
//!
//! Files: `second_scatterer_height.tif` (m) and `second_scatterer_power.tif`
//! (relative to the dominant one), NaN where no second one is found, as in
//! every pixel of a stack too short to tell a height from noise.

use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::Datelike;
use dolphin_core::config::DisplacementWorkflow;
use dolphin_core::{BlockIndices, Cf32, Cf64};
use dolphin_io::{
    read_cslc_shape, read_cslc_window, read_geotransform, read_nisar_geotransform,
    write_raster_with_metadata,
};
use dolphin_phaselink::tomography::{vertical_resolution, Search};
use ndarray::{s, Array2, Array3, ArrayView3, Axis};

use crate::baseline::dem_error_sensitivity;
use crate::burst::workflow_groups;
use crate::dates::{decimal_days, parse_date};
use crate::scattering::OutputGrid;

const DAYS_PER_YEAR: f64 = 365.25;
/// Output rows whose samples are held at once.
const BLOCK_ROWS: usize = 16;

/// Height over the dominant scatterer (m) and relative power of each output
/// pixel's second scatterer, where `linked` admits the pixel.
///
/// # Errors
/// Unreadable stacks or orbits, or raster write failures.
pub fn write_second_scatterers(
    cfg: &DisplacementWorkflow,
    grid: OutputGrid,
    linked: &Array2<bool>,
) -> Result<()> {
    let input = &cfg.input_options;
    let dataset = input
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required for tomography")?;
    let wavelength = input
        .wavelength
        .context("input_options.wavelength is required for tomography")?;
    let mut height = Array2::from_elem(grid.shape, f32::NAN);
    let mut power = Array2::from_elem(grid.shape, f32::NAN);
    let mut imaged = Array2::from_elem(grid.shape, false);
    let mut resolution = f64::INFINITY;
    for indices in workflow_groups(cfg)?.values() {
        let files: Vec<PathBuf> = indices
            .iter()
            .map(|&i| cfg.cslc_file_list[i].clone())
            .collect();
        // Phase of a scatterer above the DEM, as `dem_error.tif` is fitted.
        let wavenumbers: Vec<f64> = dem_error_sensitivity(&files, input.input_type.is_nisar())
            .map_err(anyhow::Error::msg)?
            .into_iter()
            .map(|per_metre| -4.0 * std::f64::consts::PI / wavelength * per_metre)
            .collect();
        resolution = resolution.min(vertical_resolution(&wavenumbers));
        let format = &input.cslc_date_fmt;
        let years: Vec<f64> = decimal_days(&files, format)?
            .into_iter()
            .map(|day| day / DAYS_PER_YEAR)
            .collect();
        let days_of_year = files
            .iter()
            .map(|file| Ok(f64::from(parse_date(file, format)?.ordinal())))
            .collect::<Result<Vec<_>>>()?;
        let Some(search) = Search::new(&wavenumbers, &years, &days_of_year, wavelength) else {
            tracing::info!(dates = files.len(), "too few dates to separate scatterers");
            continue;
        };
        let stack = Stack::open(cfg, files, dataset, grid)?;
        for row0 in (0..grid.shape.0).step_by(BLOCK_ROWS) {
            let rows = row0..(row0 + BLOCK_ROWS).min(grid.shape.0);
            let Some((first, samples)) = stack.read(rows.clone())? else {
                continue;
            };
            let block = s![rows, ..];
            ndarray::Zip::indexed(height.slice_mut(block))
                .and(power.slice_mut(block))
                .and(imaged.slice_mut(block))
                .and(linked.slice(block))
                .par_for_each(|(r, c), height, power, imaged, &linked| {
                    if *imaged || !linked {
                        return;
                    }
                    let Some(looks) = stack.looks(samples.view(), first, row0 + r, c) else {
                        return;
                    };
                    *imaged = true;
                    if let Some(found) = search.second_scatterer(looks.view()) {
                        *height = found.height as f32;
                        *power = found.power_ratio as f32;
                    }
                });
        }
    }
    let resolution = format!("{resolution:.1}");
    for (name, layer, unit) in [
        ("second_scatterer_height.tif", &height, "m"),
        ("second_scatterer_power.tif", &power, "1"),
    ] {
        write_raster_with_metadata(
            &cfg.work_directory.join(name),
            layer.view(),
            grid.geotransform,
            grid.epsg,
            Some(f64::NAN),
            &[
                ("UNITTYPE", unit),
                ("VERTICAL_RESOLUTION_M", &resolution),
                ("HEIGHT_REFERENCE", "dominant scatterer of the pixel"),
            ],
        )?;
    }
    Ok(())
}

/// One burst's full-resolution stack and where the output grid falls in it.
struct Stack<'a> {
    files: Vec<PathBuf>,
    dataset: &'a str,
    shape: (usize, usize),
    /// Full-resolution row and column of the output grid's corner.
    corner: [i64; 2],
    strides: [usize; 2],
}

impl<'a> Stack<'a> {
    fn open(
        cfg: &DisplacementWorkflow,
        files: Vec<PathBuf>,
        dataset: &'a str,
        grid: OutputGrid,
    ) -> Result<Self> {
        let first = files.first().context("a burst without files")?;
        let geo = match cfg.input_options.input_type.is_nisar() {
            true => read_nisar_geotransform(first, dataset)?,
            false => read_geotransform(first, dataset)?,
        };
        let (own, out) = (geo.geotransform, grid.geotransform);
        let shape = read_cslc_shape(first, dataset)?;
        let strides = cfg.output_options.strides;
        Ok(Self {
            shape,
            files,
            dataset,
            corner: [
                ((out[3] - own[3]) / own[5]).round() as i64,
                ((out[0] - own[0]) / own[1]).round() as i64,
            ],
            strides: [strides.y, strides.x],
        })
    }

    /// Full-resolution indices inside output index `k` of `axis`; empty unless all
    /// of them are among the burst's `size`.
    fn window(&self, axis: usize, k: usize, size: usize) -> std::ops::Range<usize> {
        let stride = self.strides[axis] as i64;
        let first = self.corner[axis] + k as i64 * stride;
        if first < 0 || first + stride > size as i64 {
            return 0..0;
        }
        first as usize..(first + stride) as usize
    }

    /// The samples under output `rows` and the full-resolution row they start
    /// at, dates first; `None` off the burst.
    fn read(&self, rows: std::ops::Range<usize>) -> Result<Option<(usize, Array3<Cf32>)>> {
        let windows: Vec<_> = rows
            .map(|r| self.window(0, r, self.shape.0))
            .filter(|w| !w.is_empty())
            .collect();
        let (Some(first), Some(last)) = (windows.first(), windows.last()) else {
            return Ok(None);
        };
        let block = BlockIndices {
            row_start: first.start,
            row_stop: last.end,
            col_start: 0,
            col_stop: self.shape.1,
        };
        let layers = self
            .files
            .iter()
            .map(|path| Ok(read_cslc_window(path, self.dataset, block)?))
            .collect::<Result<Vec<_>>>()?;
        let views: Vec<_> = layers.iter().map(Array2::view).collect();
        Ok(Some((first.start, ndarray::stack(Axis(0), &views)?)))
    }

    /// The samples of output pixel `(r, c)` as dates × looks, `None` off the burst
    /// or where a date has no sample.
    fn looks(
        &self,
        samples: ArrayView3<'_, Cf32>,
        first_row: usize,
        r: usize,
        c: usize,
    ) -> Option<Array2<Cf64>> {
        let rows = self.window(0, r, self.shape.0);
        let cols = self.window(1, c, self.shape.1);
        if rows.is_empty() || cols.is_empty() {
            return None;
        }
        let rows = rows.start - first_row..rows.end - first_row;
        let width = cols.len();
        let cell = samples.slice(s![.., rows, cols]);
        let looks = Array2::from_shape_fn((cell.dim().0, cell.dim().1 * width), |(t, k)| {
            let sample = cell[(t, k / width, k % width)];
            Cf64::new(f64::from(sample.re), f64::from(sample.im))
        });
        let seen = |v: &Cf64| v.re.is_finite() && v.im.is_finite() && v.norm_sqr() > 0.0;
        looks.iter().all(seen).then_some(looks)
    }
}

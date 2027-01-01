//! NISAR split-spectrum ionosphere (`correction_options.split_spectrum_ionosphere`), as
//! DISP-NI v0.4.0 estimates it (`disp_nisar/ionosphere/gslc.py`, `method: main_side`).
//!
//! 1. Run the displacement workflow a second time, with the same settings, on the side
//!    band (`frequencyB`).
//! 2. For every date, resample the side band's displacement onto the main band's grid
//!    (bilinear) and reference it to the main band's reference pixel.
//! 3. Solve the pair of band phases for their dispersive (ionosphere) part.
//! 4. Fill the pixels without both bands from the nearest one that has them and smooth
//!    with a Gaussian of 5 pixels, or of `split_spectrum_smoothing_m`.
//!
//! The split multiplies the difference of the two bands by about twelve, and the 5 MHz side
//! band's noise with it. Five pixels leave most of that in each date; the ionosphere itself
//! varies over kilometres, so a wider kernel takes out the noise and keeps the signal.
//!
//! DISP-NI then blanks the filled pixels in its layer. The reference pixel, exactly zero
//! by construction, is one of them; here they keep the smoothed fill, so the correction
//! can be subtracted and referenced everywhere the displacement is valid.

use anyhow::{ensure, Context, Result};
use dolphin_core::config::DisplacementWorkflow;
use dolphin_corrections::ionosphere::SPEED_OF_LIGHT;
use dolphin_io::GeoInfo;
use gdal::raster::Buffer;
use gdal::spatial_ref::SpatialRef;
use gdal::{Dataset, DriverManager};
use ndarray::{s, Array2, Array3, ArrayView2, ArrayView3, Axis};

use crate::displacement::{run_displacement_with_output_policy, DisplacementOutputPolicy};
use crate::pairs::{require_side_band, side_band_subdataset};

/// Least share of the smoothing filter that has to fall on measured pixels.
const MIN_SMOOTHING_WEIGHT: f64 = 1e-6;

/// Side-band work directory under the run's own, removed after the stage.
const SIDE_BAND_DIRECTORY: &str = "frequencyB";
/// PS amplitude-dispersion threshold of the side band. DISP-NI lowers the main band's for a
/// first stack (`disp_nisar/main.py`) and leaves this one at its configured value.
const SIDE_BAND_PS_THRESHOLD: f64 = 0.2;
/// Standard deviation of the final Gaussian, in output pixels (`smooth_sigma=5.0`).
const SMOOTH_SIGMA_PX: f64 = 5.0;
/// `scipy.ndimage.gaussian_filter`'s default kernel half width, in standard deviations.
const TRUNCATE: f64 = 4.0;
/// The same for the filter in metres: ISCE3's NISAR kernel of 100 pixels for a sigma of 33
/// (`share/nisar/defaults/insar.yaml`, `dispersive_filter`).
const ISCE3_TRUNCATE: f64 = 50.0 / 33.0;
/// Half widths of the windows searched when the side band is invalid at the reference.
const REFERENCE_WINDOWS: [usize; 4] = [3, 25, 100, 400];

/// The per-date ionospheric delay, apparent LOS metres `(n_dates, rows, cols)`, zero on
/// date 0. `displacement` is the main band's inverted series in radians of phase before any
/// correction, on the grid `geo` and relative to `reference`; `support` is where it is measured.
///
/// # Errors
/// A product without `frequencyB`, a side band with no valid pixel near the reference,
/// or any failure of the side band's own run.
pub(crate) fn split_spectrum_delay(
    cfg: &DisplacementWorkflow,
    displacement: ArrayView3<'_, f64>,
    support: ArrayView2<'_, bool>,
    reference: Option<(usize, usize)>,
    geo: GeoInfo,
) -> Result<Array3<f64>> {
    let main_wavelength = cfg
        .input_options
        .wavelength
        .context("split-spectrum ionosphere needs the run wavelength")?;
    let side_cfg = side_band_config(cfg)?;
    let side =
        run_displacement_with_output_policy(&side_cfg, DisplacementOutputPolicy::GroundPulse)
            .context("split-spectrum ionosphere: frequencyB displacement")?;
    std::fs::remove_dir_all(&side_cfg.work_directory)
        .with_context(|| format!("removing {}", side_cfg.work_directory.display()))?;
    let (bands, rows, cols) = displacement.dim();
    ensure!(
        side.displacement.dim().0 == bands,
        "split-spectrum ionosphere: {bands} frequencyA dates but {} on frequencyB",
        side.displacement.dim().0
    );
    let side_geo = GeoInfo {
        epsg: side.epsg.unwrap_or(0),
        geotransform: side.geotransform,
    };
    let mut side_displacement = side.displacement;
    for mut date in side_displacement.outer_iter_mut() {
        ndarray::Zip::from(&mut date)
            .and(&side.validity_mask)
            .for_each(|value, &valid| {
                if !valid {
                    *value = f64::NAN;
                }
            });
    }
    let frequencies = Frequencies {
        main: SPEED_OF_LIGHT / main_wavelength,
        side: side_band_frequency(&side_cfg)?,
    };
    let mut dispersive = Vec::with_capacity(bands);
    for (band, side_metres) in side_displacement.axis_iter(Axis(0)).enumerate() {
        let main_metres = displacement
            .index_axis(Axis(0), band)
            .mapv(|phase| (phase * phase_to_metres(main_wavelength)) as f32);
        // Neither band's series is masked yet: what it holds outside its support is not phase.
        let main_metres = ndarray::Zip::from(&main_metres)
            .and(&support)
            .map_collect(|&metres, &valid| if valid { metres } else { f32::NAN });
        let side_metres = resample(side_metres, side_geo, geo, (rows, cols))?;
        dispersive.push(
            date_dispersion(main_metres.view(), side_metres, frequencies, reference)
                .with_context(|| format!("split-spectrum ionosphere of date {}", band + 1))?,
        );
    }
    let sigma_px = smoothing_px(cfg.correction_options.split_spectrum_smoothing_m, geo);
    let mut delay = Array3::zeros((bands + 1, rows, cols));
    for (band, (phase, valid)) in dispersive.into_iter().enumerate() {
        let screen = match cfg.correction_options.split_spectrum_smoothing_m {
            None => smooth(&nearest_fill(&phase, &valid), sigma_px, TRUNCATE),
            Some(_) => smooth_measured(&phase, &valid, sigma_px),
        };
        delay
            .index_axis_mut(Axis(0), band + 1)
            .assign(&screen.mapv(|phase| phase * phase_to_metres(main_wavelength)));
    }
    Ok(delay)
}

/// The smoothing Gaussian's standard deviation in rows and columns of the output grid.
fn smoothing_px(metres: Option<f64>, geo: GeoInfo) -> (f64, f64) {
    metres.map_or((SMOOTH_SIGMA_PX, SMOOTH_SIGMA_PX), |sigma| {
        (
            sigma / geo.geotransform[5].abs(),
            sigma / geo.geotransform[1].abs(),
        )
    })
}

/// Band centre frequencies in Hz.
#[derive(Debug, Clone, Copy)]
struct Frequencies {
    main: f64,
    side: f64,
}

/// LOS metres per radian of interferometric phase.
fn phase_to_metres(wavelength: f64) -> f64 {
    -wavelength / (4.0 * std::f64::consts::PI)
}

/// The run's configuration on `frequencyB`: same area and settings, its own grid,
/// wavelength and automatic reference, and nothing corrected. Masks on the main band's
/// grid do not apply to it.
fn side_band_config(cfg: &DisplacementWorkflow) -> Result<DisplacementWorkflow> {
    let main = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("split-spectrum ionosphere needs input_options.subdataset")?;
    let subdataset = side_band_subdataset(main)?;
    for path in &cfg.cslc_file_list {
        require_side_band(path, &path.display().to_string(), &subdataset)?;
    }
    let mut side = cfg.clone();
    side.input_options.subdataset = Some(subdataset);
    side.input_options.wavelength = None;
    side.ps_options.amp_dispersion_threshold = SIDE_BAND_PS_THRESHOLD;
    side.work_directory = cfg.work_directory.join(SIDE_BAND_DIRECTORY);
    side.layover_shadow_mask_files = Vec::new();
    side.mask_file = None;
    side.correction_options = Default::default();
    side.polarimetry = Default::default();
    side.timeseries_options.reference_point = None;
    side.timeseries_options.estimate_dem_error = false;
    side.timeseries_options.separate_scatterers = false;
    side.timeseries_options.write_velocity_uncertainty = false;
    side.output_options.min_reference_component_fraction = None;
    Ok(side)
}

fn side_band_frequency(side: &DisplacementWorkflow) -> Result<f64> {
    let path = side
        .cslc_file_list
        .first()
        .context("cslc_file_list is empty")?;
    let subdataset = side.input_options.subdataset.as_deref().unwrap_or_default();
    Ok(dolphin_io::nisar::read_nisar_band_metadata(path, subdataset)?.center_frequency_hz)
}

/// One date's dispersive phase in the main band, radians, and the pixels both bands have
/// (`estimate_pair_ionosphere`). Zero and non-finite displacements are nodata.
fn date_dispersion(
    main: ArrayView2<'_, f32>,
    mut side: Array2<f32>,
    frequencies: Frequencies,
    reference: Option<(usize, usize)>,
) -> Result<(Array2<f64>, Array2<bool>)> {
    if let Some(point) = reference {
        let offset = reference_offset(side.view(), point)
            .context("no valid frequencyB pixel near the reference point to reference it to")?;
        side.mapv_inplace(|value| value - offset);
    }
    let valid = ndarray::Zip::from(main)
        .and(&side)
        .map_collect(|&a, &b| a.is_finite() && b.is_finite() && a != 0.0 && b != 0.0);
    ensure!(
        valid.iter().any(|&v| v),
        "no pixel is valid in both frequencyA and frequencyB"
    );
    let ionosphere = ndarray::Zip::from(main)
        .and(&side)
        .map_collect(|&a, &b| dispersive_phase(a, b, frequencies));
    Ok((ionosphere, valid))
}

/// The side band's displacement at the reference pixel, or the median of the valid
/// pixels in the smallest window around it that has any.
fn reference_offset(side: ArrayView2<'_, f32>, (row, col): (usize, usize)) -> Option<f32> {
    if side[(row, col)].is_finite() {
        return Some(side[(row, col)]);
    }
    let (rows, cols) = side.dim();
    REFERENCE_WINDOWS.iter().find_map(|&half| {
        let window = side.slice(s![
            row.saturating_sub(half)..rows.min(row + half + 1),
            col.saturating_sub(half)..cols.min(col + half + 1)
        ]);
        let mut values: Vec<f32> = window
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v != 0.0)
            .collect();
        values.sort_by(f32::total_cmp);
        let middle = values.len() / 2;
        match values.len() {
            0 => None,
            n if n % 2 == 1 => Some(values[middle]),
            _ => Some((values[middle - 1] + values[middle]) / 2.0),
        }
    })
}

/// Dispersive phase of the main band from both bands' displacements in metres: the
/// second row of the inverse of `[[1, 1], [f_B/f_A, f_A/f_B]]` applied to their phases
/// (`estimate_iono_main_side`).
fn dispersive_phase(main: f32, side: f32, f: Frequencies) -> f64 {
    let phase_main = f64::from(main) / phase_to_metres(SPEED_OF_LIGHT / f.main);
    let phase_side = f64::from(side) / phase_to_metres(SPEED_OF_LIGHT / f.side);
    let ratio = f.side / f.main;
    (phase_side - ratio * phase_main) / (1.0 / ratio - ratio)
}

/// Every invalid pixel takes the value of the nearest valid one (`_nn_fill`).
fn nearest_fill(values: &Array2<f64>, valid: &Array2<bool>) -> Array2<f64> {
    let nearest = dolphin_unwrap::nearest_pixels(&valid.mapv(u32::from), 1);
    nearest.mapv(|pixel| values[pixel])
}

/// The Gaussian mean of the measured pixels alone, as ISCE3 normalises its dispersive filter
/// (`ionosphere_filter.py`, `filter_data_with_sig`), with every pixel's weight equal. Over kilometres, filling from the nearest
/// pixel would give the few along the edge of the image the weight of all the ground outside it.
/// Beyond the filter's reach of any measured pixel it is the nearest one's mean.
fn smooth_measured(values: &Array2<f64>, valid: &Array2<bool>, sigma: (f64, f64)) -> Array2<f64> {
    let weight = smooth(
        &valid.mapv(|v| f64::from(u8::from(v))),
        sigma,
        ISCE3_TRUNCATE,
    );
    let sum = smooth(
        &ndarray::Zip::from(values)
            .and(valid)
            .map_collect(|&value, &ok| if ok { value } else { 0.0 }),
        sigma,
        ISCE3_TRUNCATE,
    );
    let mean = sum / &weight.mapv(|w| w.max(f64::MIN_POSITIVE));
    nearest_fill(&mean, &weight.mapv(|w| w > MIN_SMOOTHING_WEIGHT))
}

/// `scipy.ndimage.gaussian_filter` with its default reflected edges; `sigma` in rows and
/// columns.
fn smooth(values: &Array2<f64>, sigma: (f64, f64), truncate: f64) -> Array2<f64> {
    let along = |values: &Array2<f64>, axis: Axis, sigma: f64| {
        let radius = (truncate * sigma + 0.5) as isize;
        let mut kernel: Vec<f64> = (-radius..=radius)
            .map(|offset| (-0.5 * (offset as f64 / sigma).powi(2)).exp())
            .collect();
        let total: f64 = kernel.iter().sum();
        kernel.iter_mut().for_each(|weight| *weight /= total);
        let mut out = values.clone();
        for mut lane in out.lanes_mut(axis) {
            let input = lane.to_vec();
            let n = input.len() as isize;
            for (at, value) in lane.iter_mut().enumerate() {
                *value = kernel
                    .iter()
                    .zip(-radius..=radius)
                    .map(|(weight, offset)| {
                        let k = (at as isize + offset).rem_euclid(2 * n);
                        weight * input[k.min(2 * n - 1 - k) as usize]
                    })
                    .sum();
            }
        }
        out
    };
    along(&along(values, Axis(0), sigma.0), Axis(1), sigma.1)
}

/// Bilinear warp of one side-band date onto the main band's grid (`resample_to_match`),
/// nodata (zero or non-finite) as NaN on both sides.
fn resample(
    side: ArrayView2<'_, f64>,
    source: GeoInfo,
    target: GeoInfo,
    shape: (usize, usize),
) -> Result<Array2<f32>> {
    let values = side.mapv(|v| match v == 0.0 {
        true => f32::NAN,
        false => v as f32,
    });
    let from = memory_raster(values, source)?;
    let to = memory_raster(Array2::from_elem(shape, f32::NAN), target)?;
    gdal::raster::reproject(&from, &to)?;
    let (_, values) = to
        .rasterband(1)?
        .read_band_as::<f32>()?
        .into_shape_and_vec();
    Ok(Array2::from_shape_vec(shape, values)?)
}

fn memory_raster(values: Array2<f32>, geo: GeoInfo) -> Result<Dataset> {
    let (rows, cols) = values.dim();
    let mut dataset = DriverManager::get_driver_by_name("MEM")?
        .create_with_band_type::<f32, _>("", cols, rows, 1)?;
    dataset.set_geo_transform(&geo.geotransform)?;
    dataset.set_spatial_ref(&SpatialRef::from_epsg(geo.epsg)?)?;
    let mut band = dataset.rasterband(1)?;
    band.set_no_data_value(Some(f64::NAN))?;
    let mut buffer = Buffer::new((cols, rows), values.into_iter().collect::<Vec<f32>>());
    band.write((0, 0), (cols, rows), &mut buffer)?;
    Ok(dataset)
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: Frequencies = Frequencies {
        main: 1.239e9,
        side: 1.2935e9,
    };

    /// Motion moves both bands' displacement alike and comes out as no ionosphere; a
    /// 1/f² delay comes out as itself.
    #[test]
    fn bands_separate_motion_from_ionosphere() {
        assert!(dispersive_phase(0.02, 0.02, F).abs() < 1e-5);
        let ionosphere = 0.03_f32;
        let side = ionosphere * (F.main / F.side).powi(2) as f32;
        let phase = dispersive_phase(ionosphere, side, F);
        let metres = phase * phase_to_metres(SPEED_OF_LIGHT / F.main);
        assert!((metres - 0.03).abs() < 1e-6, "{metres}");
    }

    /// A wide filter on ground the swath half covers follows the measured half, not the row of
    /// pixels at its edge.
    #[test]
    fn wide_smoothing_is_not_led_by_the_edge_of_the_image() {
        let valid = Array2::from_shape_fn((40, 60), |(_, col)| col >= 30);
        let values = Array2::from_shape_fn((40, 60), |(_, col)| if col == 30 { 50.0 } else { 1.0 });
        let wide = smooth_measured(&values, &valid, (20.0, 20.0));
        let measured = wide.slice(s![.., 30..]);
        assert!(measured.iter().all(|v| (1.0..6.0).contains(v)), "{wide:?}");
        let filled = smooth(&nearest_fill(&values, &valid), (20.0, 20.0), TRUNCATE);
        assert!(filled[(20, 30)] > 20.0, "{}", filled[(20, 30)]);
    }

    /// DISP-NI's `estimate_pair_ionosphere` on two dates, one of them with no side band
    /// at the reference pixel, on every pixel it does not blank.
    #[test]
    fn matches_disp_ni() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/nisar_ionosphere.json")).unwrap();
        let array = |values: &serde_json::Value, shape: &str| {
            let shape: (usize, usize) = serde_json::from_value(fixture[shape].clone()).unwrap();
            let values: Vec<Option<f64>> = serde_json::from_value(values.clone()).unwrap();
            let values = values.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect();
            Array2::from_shape_vec(shape, values).unwrap()
        };
        let grid = |name: &str| GeoInfo {
            epsg: serde_json::from_value(fixture["epsg"].clone()).unwrap(),
            geotransform: serde_json::from_value(fixture[name].clone()).unwrap(),
        };
        let main = array(&fixture["main"], "main_shape").mapv(|v| v as f32);
        let reference = serde_json::from_value(fixture["reference"].clone()).unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let side = resample(
                array(&case["side"], "side_shape").view(),
                grid("side_geotransform"),
                grid("main_geotransform"),
                main.dim(),
            )
            .unwrap();
            let (phase, valid) = date_dispersion(main.view(), side, F, Some(reference)).unwrap();
            let screen = smooth(
                &nearest_fill(&phase, &valid),
                (SMOOTH_SIGMA_PX, SMOOTH_SIGMA_PX),
                TRUNCATE,
            );
            let expected = array(&case["ionosphere"], "main_shape");
            assert!(expected.iter().filter(|v| v.is_finite()).count() > 1000);
            for (at, &value) in expected.indexed_iter().filter(|(_, v)| v.is_finite()) {
                assert!(
                    (screen[at] - value).abs() < 1e-4,
                    "{at:?}: {} against {value}",
                    screen[at]
                );
            }
        }
    }
}

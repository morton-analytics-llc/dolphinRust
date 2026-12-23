//! Split-spectrum ionosphere for a NISAR displacement run
//! (`correction_options.split_spectrum_ionosphere`).
//!
//! The NISAR ATBD's baseline for interferometric ionosphere at L-band is split-spectrum
//! between the main band (`frequencyA`) and the 5 MHz side band (`frequencyB`), and the
//! published time-series form inverts the per-pair screens to per-date screens
//! (Fattahi, Simons & Agram 2017). This stage does that on the run's own interferogram
//! network:
//!
//! 1. For every pair `(i, j)` of the run's network, form and unwrap both bands from the
//!    input SLCs and estimate the low-passed ionospheric phase in the frequencyA
//!    interferogram, `ref · conj(sec)` ([`crate::pairs::pair_ionosphere`], the
//!    `dolphin pairs` interferogram path), on the frequencyB grid over the run's output
//!    window padded by the low-pass cutoff.
//! 2. Fill each pair's gaps (outside every frequencyA connected component, or with too
//!    little low-pass support) by normalized convolution at the same cutoff
//!    ([`dolphin_filtering::masked_gaussian_fill`]), then with the pair's median where
//!    no estimated pixel is in reach. A pair with no estimated pixel at all is left out
//!    of the inversion.
//! 3. Invert the pair screens to per-date screens with the run's incidence matrix
//!    ([`dolphin_timeseries::get_incidence_matrix`], date 0 the datum), so the series is
//!    in the same phase convention as the inverted displacement.
//! 4. Resample each date onto the output grid (bilinear) and convert to apparent LOS
//!    metres, `−λ/4π · φ`, the unit [`dolphin_corrections::subtract_delay`] takes.
//!
//! When the retained pairs no longer connect every date, no date can be solved: the run is
//! left uncorrected and [`split_spectrum_delay`] returns `None`, so its output says the
//! ionosphere was not applied. Unsolved pixels are logged and counted in
//! [`SUMMARY_FILENAME`]. The displacement is kept, not blanked.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Utc};
use dolphin_core::config::{DisplacementWorkflow, SplitSpectrumIonosphere};
use dolphin_core::Strides;
use dolphin_corrections::troposphere::resample_bilinear;
use dolphin_filtering::masked_gaussian_fill;
use dolphin_io::GeoInfo;
use dolphin_timeseries::{get_incidence_matrix, invert_stack};
use ndarray::{s, Array2, Array3, Zip};
use serde::Serialize;

use crate::pairs::{
    band_looks, dual_band_grid, pair_ionosphere, planned, require_side_band, side_band_subdataset,
    Envelope, PairAcquisition, PairPlan, PairsConfig, PairsMode,
};

/// Per-run summary written under `work_directory`.
pub const SUMMARY_FILENAME: &str = "ionosphere_split_spectrum.json";

/// Scratch directory (SNAPHU runs) under `work_directory`, removed after the stage.
const SCRATCH_DIRECTORY: &str = ".split_spectrum_ionosphere";

/// Smallest normalized Gaussian weight at which a gap pixel takes the fill.
const FILL_MIN_WEIGHT: f64 = 1e-3;

/// Speed of light in vacuum (m/s).
const SPEED_OF_LIGHT_M_S: f64 = 299_792_458.0;

/// Relative tolerance between the run wavelength and `c / centerFrequency(A)`.
const WAVELENGTH_TOLERANCE: f64 = 1e-6;

/// One pair in the summary.
#[derive(Debug, Serialize)]
struct PairSummary {
    reference: usize,
    secondary: usize,
    /// Fraction of the frequencyB window with an estimated (not filled) value.
    estimated_fraction: f64,
    /// Fraction filled by normalized convolution.
    convolution_filled_fraction: f64,
    /// Fraction filled with the pair median.
    median_filled_fraction: f64,
    /// Standard deviation of the estimated pixels (radians).
    std_rad: Option<f64>,
    /// Whether the pair entered the inversion.
    used: bool,
}

/// One date in the summary, on the output grid, relative to date 0.
#[derive(Debug, Serialize)]
struct DateSummary {
    index: usize,
    /// Mean of the screen (mm, apparent LOS toward the sensor).
    mean_mm: f64,
    /// Spatial standard deviation of the screen (mm).
    std_mm: f64,
    /// Peak-to-peak range of the screen (mm).
    range_mm: f64,
    /// Output pixels whose screen could not be solved (no correction applied there).
    unsolved_pixels: usize,
}

#[derive(Debug, Serialize)]
struct Summary {
    method: &'static str,
    center_frequency_a_hz: f64,
    lowpass_wavelength_m: f64,
    filter_sigma_m: f64,
    pairs: Vec<PairSummary>,
    dates: Vec<DateSummary>,
    /// Median over the output grid of the rate σ the screens add (mm/yr).
    velocity_sigma_mm_yr_median: Option<f64>,
}

/// The per-date delay and the one-sigma it adds to the linear rate.
pub(crate) struct SplitSpectrumDelay {
    /// Apparent LOS metres `(n_dates, rows, cols)`, zero on date 0.
    pub(crate) delay: Array3<f64>,
    /// One-sigma (rad/yr in the run's phase units) the screens' estimation error adds
    /// to an OLS rate over the post-gauge dates; NaN where unsolved.
    pub(crate) velocity_sigma_rad_yr: Array2<f64>,
}

/// The per-date split-spectrum ionospheric delay on the output grid, apparent LOS
/// metres `(n_dates, rows, cols)`, zero on date 0, and the rate σ its estimation error
/// adds: each pair's σ (from [`crate::pairs`]) is propagated through the least-squares
/// pair-to-date operator and the OLS rate over the post-gauge dates. `None` when the pairs
/// with an estimate do not connect every date.
///
/// `date_files` and `acquisition_utc` are the run's acquisitions in date order,
/// `pairs` its interferogram network, `geo`/`shape` its output grid and
/// `wavelength_m` its (frequencyA) wavelength.
///
/// # Errors
/// A product without `frequencyB`, grids that differ between acquisitions, an output
/// grid in another projection, a wavelength that is not the product's frequencyA
/// carrier, or an I/O, unwrapping or filtering failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_spectrum_delay(
    cfg: &DisplacementWorkflow,
    options: &SplitSpectrumIonosphere,
    date_files: &[PathBuf],
    acquisition_utc: &[DateTime<Utc>],
    pairs: &[(usize, usize)],
    geo: GeoInfo,
    shape: (usize, usize),
    wavelength_m: f64,
) -> Result<Option<SplitSpectrumDelay>> {
    ensure!(
        date_files.len() == acquisition_utc.len(),
        "split-spectrum ionosphere: {} files but {} acquisition times",
        date_files.len(),
        acquisition_utc.len()
    );
    let mut pairs_cfg = pairs_config(cfg, date_files, acquisition_utc)?;
    let side_subdataset = side_band_subdataset(&pairs_cfg.subdataset)?;
    require_side_band(&pairs_cfg, &side_subdataset)?;
    pairs_cfg.strides = band_looks(&pairs_cfg, &side_subdataset)?;
    let envelope = padded_envelope(geo, shape, options.lowpass_wavelength_m);
    let grid = dual_band_grid(&pairs_cfg, side_subdataset, Some(envelope))?;
    ensure!(
        grid.geo.epsg == geo.epsg,
        "split-spectrum ionosphere: frequencyB grid EPSG {} differs from the output EPSG {}",
        grid.geo.epsg,
        geo.epsg
    );
    let center_frequency_hz = grid.main_band.center_frequency_hz;
    let product_wavelength = SPEED_OF_LIGHT_M_S / center_frequency_hz;
    ensure!(
        ((wavelength_m - product_wavelength) / product_wavelength).abs() < WAVELENGTH_TOLERANCE,
        "split-spectrum ionosphere: run wavelength {wavelength_m} m is not the frequencyA \
         carrier c/{center_frequency_hz} Hz = {product_wavelength} m"
    );
    std::fs::create_dir_all(&pairs_cfg.work_directory)
        .with_context(|| format!("creating {}", pairs_cfg.work_directory.display()))?;
    let mut summaries = Vec::with_capacity(pairs.len());
    let mut screens = Vec::with_capacity(pairs.len());
    let mut sigmas = Vec::with_capacity(pairs.len());
    for &(reference, secondary) in pairs {
        let pair = planned(&pairs_cfg.acquisitions, reference, secondary);
        let estimate = pair_ionosphere(&pairs_cfg, &grid, &pair)
            .with_context(|| format!("split-spectrum pair ({reference}, {secondary})"))?;
        let (filled, summary) = fill_pair(
            &estimate.ionosphere,
            [
                grid.geo.geotransform[5].abs(),
                grid.geo.geotransform[1].abs(),
            ],
            options.lowpass_wavelength_m,
            (reference, secondary),
        )?;
        tracing::info!(
            stage = "split_spectrum_ionosphere",
            reference,
            secondary,
            estimated_fraction = summary.estimated_fraction,
            std_rad = summary.std_rad,
            "pair ionosphere"
        );
        // A filled pixel is as uncertain as the pair's own spatial spread.
        let spread = summary.std_rad.unwrap_or(f64::NAN);
        let sigma = Zip::from(&estimate.ionosphere_sigma)
            .and(&estimate.ionosphere)
            .map_collect(|&sd, &value| match value.is_finite() && sd.is_finite() {
                true => sd,
                false => spread,
            });
        summaries.push(summary);
        screens.push(filled);
        sigmas.push(sigma);
    }
    std::fs::remove_dir_all(&pairs_cfg.work_directory)
        .with_context(|| format!("removing {}", pairs_cfg.work_directory.display()))?;
    let per_date = invert_screens(pairs, &screens, date_files.len())?;
    let (delay, dates) = to_output_delay(&per_date, grid.geo, geo, shape, wavelength_m);
    let rate_sigma = rate_sigma(pairs, &sigmas, acquisition_utc)?;
    let velocity_sigma_rad_yr = resample_bilinear(
        rate_sigma.view(),
        grid.geo.geotransform,
        geo.geotransform,
        shape,
    );
    let mm_per_rad = wavelength_m / (4.0 * std::f64::consts::PI) * 1000.0;
    let mut finite_sigma: Vec<f64> = velocity_sigma_rad_yr
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v * mm_per_rad)
        .collect();
    write_summary(
        &cfg.work_directory,
        &Summary {
            method: "split_spectrum_main_side_band",
            center_frequency_a_hz: center_frequency_hz,
            lowpass_wavelength_m: options.lowpass_wavelength_m,
            filter_sigma_m: dolphin_corrections::IONOSPHERE_FILTER_SIGMA_M,
            pairs: summaries,
            dates,
            velocity_sigma_mm_yr_median: median(&mut finite_sigma),
        },
    )?;
    Ok(is_solved(&per_date).then_some(SplitSpectrumDelay {
        delay,
        velocity_sigma_rad_yr,
    }))
}

/// Per pixel, the σ (rad/yr) the pair screens' errors (`sigmas`, independent across
/// pairs) add to an OLS rate with intercept over the post-gauge dates:
/// `σ² = Σ_p b_p²·σ_p²`, `b = Pᵀ·a`, with `P` the least-squares pair-to-date operator of
/// [`invert_screens`] (date 0 the gauge) and `a` the OLS slope weights in years.
fn rate_sigma(
    pairs: &[(usize, usize)],
    sigmas: &[Array2<f64>],
    acquisition_utc: &[DateTime<Utc>],
) -> Result<Array2<f64>> {
    let incidence = get_incidence_matrix(pairs);
    let n = pairs.len();
    // A pair with no estimate is NaN in every screen, so the screen solve leaves it out;
    // its row is NaN here so the operator leaves it out too.
    let used: Vec<bool> = sigmas
        .iter()
        .map(|s| s.iter().any(|v| v.is_finite()))
        .collect();
    let mut identity = Array3::<f64>::zeros((n, 1, n));
    for k in 0..n {
        for p in 0..n {
            identity[(k, 0, p)] = match (used[k], k == p) {
                (false, _) => f64::NAN,
                (true, true) => 1.0,
                (true, false) => 0.0,
            };
        }
    }
    // Columns of P, through the same estimator the screens are solved with.
    let operator = invert_stack(incidence.view(), identity.view(), None);
    let years: Vec<f64> = acquisition_utc[1..]
        .iter()
        .map(|t| (*t - acquisition_utc[0]).num_seconds() as f64 / (365.25 * 86_400.0))
        .collect();
    ensure!(
        years.len() == operator.dim().0 && years.len() >= 2,
        "rate σ needs at least two post-gauge dates"
    );
    let mean = years.iter().sum::<f64>() / years.len() as f64;
    let spread: f64 = years.iter().map(|t| (t - mean).powi(2)).sum();
    let slope: Vec<f64> = years.iter().map(|t| (t - mean) / spread).collect();
    let b: Vec<f64> = (0..n)
        .map(|p| {
            slope
                .iter()
                .enumerate()
                .map(|(d, a)| a * operator[(d, 0, p)])
                .sum()
        })
        .collect();
    let shape = sigmas.first().context("no interferogram pairs")?.dim();
    Ok(Array2::from_shape_fn(shape, |at| {
        b.iter()
            .zip(sigmas)
            .zip(&used)
            .filter(|(_, &used)| used)
            .map(|((b, sigma), _)| (b * sigma[at]).powi(2))
            .sum::<f64>()
            .sqrt()
    }))
}

/// A `dolphin pairs` interferogram config over the run's acquisitions.
fn pairs_config(
    cfg: &DisplacementWorkflow,
    date_files: &[PathBuf],
    acquisition_utc: &[DateTime<Utc>],
) -> Result<PairsConfig> {
    let subdataset = cfg
        .input_options
        .subdataset
        .clone()
        .context("split-spectrum ionosphere needs input_options.subdataset (frequencyA)")?;
    let acquisitions = date_files
        .iter()
        .zip(acquisition_utc)
        .map(|(path, &utc)| PairAcquisition {
            path: path.clone(),
            acquisition_id: file_stem(path),
            acquisition_utc: utc,
        })
        .collect();
    Ok(PairsConfig {
        mode: PairsMode::Interferogram,
        input_type: cfg.input_options.input_type,
        subdataset,
        work_directory: cfg.work_directory.join(SCRATCH_DIRECTORY),
        acquisitions,
        pair_plan: PairPlan {
            pair_class_days: Vec::new(),
            tolerance_days: 0.0,
            pairs: None,
        },
        half_window: cfg.phase_linking.half_window,
        strides: Strides { y: 1, x: 1 },
        bounds: None,
        nisar_geometry_group: None,
        nisar_ellipsoidal_dem_file: None,
    })
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default()
        .to_owned()
}

/// The output grid's extent, padded on every side by `pad_m` so the low-pass near the
/// output edges has support (clipped to the product grid by the caller).
fn padded_envelope(geo: GeoInfo, (rows, cols): (usize, usize), pad_m: f64) -> Envelope {
    let gt = geo.geotransform;
    let (x0, x1) = (gt[0], gt[0] + cols as f64 * gt[1]);
    let (y0, y1) = (gt[3], gt[3] + rows as f64 * gt[5]);
    Envelope::Projected([
        x0.min(x1) - pad_m,
        y0.min(y1) - pad_m,
        x0.max(x1) + pad_m,
        y0.max(y1) + pad_m,
    ])
}

/// Fill one pair's gaps: normalized convolution at the low-pass cutoff, then the pair
/// median. All NaN when no pixel was estimated (the pair then stays out of the solve).
fn fill_pair(
    estimate: &Array2<f64>,
    pixel_spacing_m: [f64; 2],
    lowpass_wavelength_m: f64,
    (reference, secondary): (usize, usize),
) -> Result<(Array2<f64>, PairSummary)> {
    let total = estimate.len().max(1) as f64;
    let valid = estimate.mapv(f64::is_finite);
    let mut finite: Vec<f64> = estimate.iter().copied().filter(|v| v.is_finite()).collect();
    let estimated = finite.len();
    let Some(median) = median(&mut finite) else {
        let summary = PairSummary {
            reference,
            secondary,
            estimated_fraction: 0.0,
            convolution_filled_fraction: 0.0,
            median_filled_fraction: 0.0,
            std_rad: None,
            used: false,
        };
        return Ok((estimate.clone(), summary));
    };
    let convolved = masked_gaussian_fill(
        estimate.view(),
        valid.view(),
        lowpass_wavelength_m,
        pixel_spacing_m,
        FILL_MIN_WEIGHT,
    )
    .map_err(anyhow::Error::msg)
    .context("filling the split-spectrum ionosphere gaps")?;
    let convolution_filled = convolved.iter().filter(|v| v.is_finite()).count() - estimated;
    let filled = convolved.mapv(|value| if value.is_finite() { value } else { median });
    let summary = PairSummary {
        reference,
        secondary,
        estimated_fraction: estimated as f64 / total,
        convolution_filled_fraction: convolution_filled as f64 / total,
        median_filled_fraction: (estimate.len() - estimated - convolution_filled) as f64 / total,
        std_rad: Some(std_dev(&finite)),
        used: true,
    };
    Ok((filled, summary))
}

/// Per-date screens `(n_dates, rows, cols)` from the pair screens, date 0 zero; NaN
/// where a date cannot be solved.
fn invert_screens(
    pairs: &[(usize, usize)],
    screens: &[Array2<f64>],
    n_dates: usize,
) -> Result<Array3<f64>> {
    let (rows, cols) = screens.first().context("no interferogram pairs")?.dim();
    let mut dphi = Array3::<f64>::zeros((pairs.len(), rows, cols));
    for (mut band, screen) in dphi.outer_iter_mut().zip(screens) {
        band.assign(screen);
    }
    let incidence = get_incidence_matrix(pairs);
    ensure!(
        incidence.ncols() + 1 == n_dates,
        "the interferogram network covers {} of {n_dates} dates",
        incidence.ncols() + 1
    );
    let solved = invert_stack(incidence.view(), dphi.view(), None);
    let mut per_date = Array3::<f64>::zeros((n_dates, rows, cols));
    per_date.slice_mut(s![1.., .., ..]).assign(&solved);
    Ok(per_date)
}

/// Whether every date has a solved pixel. Each used pair is filled over the whole grid, so
/// the dates are solved everywhere or, when the used pairs leave one unconnected, nowhere.
fn is_solved(per_date: &Array3<f64>) -> bool {
    per_date
        .outer_iter()
        .all(|screen| screen.iter().any(|v| v.is_finite()))
}

/// Resample each date onto the output grid and convert phase (rad) to apparent LOS
/// metres; unsolved pixels carry no correction.
fn to_output_delay(
    per_date: &Array3<f64>,
    source: GeoInfo,
    target: GeoInfo,
    shape: (usize, usize),
    wavelength_m: f64,
) -> (Array3<f64>, Vec<DateSummary>) {
    let metres_per_radian = -wavelength_m / (4.0 * std::f64::consts::PI);
    let mut delay = Array3::<f64>::zeros((per_date.dim().0, shape.0, shape.1));
    let mut dates = Vec::with_capacity(per_date.dim().0);
    for (index, (screen, mut out)) in per_date
        .outer_iter()
        .zip(delay.outer_iter_mut())
        .enumerate()
    {
        let resampled = resample_bilinear(screen, source.geotransform, target.geotransform, shape);
        let unsolved_pixels = resampled.iter().filter(|v| !v.is_finite()).count();
        Zip::from(&mut out).and(&resampled).for_each(|out, &phase| {
            *out = if phase.is_finite() {
                phase * metres_per_radian
            } else {
                0.0
            };
        });
        dates.push(date_summary(index, out.view(), unsolved_pixels));
    }
    if dates.iter().any(|date| date.unsolved_pixels > 0) {
        tracing::warn!(
            stage = "split_spectrum_ionosphere",
            unsolved = ?dates.iter().map(|d| d.unsolved_pixels).collect::<Vec<_>>(),
            "per-date screen unsolved at some pixels; no ionospheric correction there"
        );
    }
    (delay, dates)
}

fn date_summary(
    index: usize,
    screen: ndarray::ArrayView2<f64>,
    unsolved_pixels: usize,
) -> DateSummary {
    let mm: Vec<f64> = screen.iter().map(|metres| metres * 1000.0).collect();
    let mean = mm.iter().sum::<f64>() / mm.len().max(1) as f64;
    let (low, high) = mm
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    DateSummary {
        index,
        mean_mm: mean,
        std_mm: std_dev(&mm),
        range_mm: high - low,
        unsolved_pixels,
    }
}

fn write_summary(work_directory: &Path, summary: &Summary) -> Result<()> {
    let path = work_directory.join(SUMMARY_FILENAME);
    std::fs::write(&path, serde_json::to_string_pretty(summary)?)
        .with_context(|| format!("writing {}", path.display()))
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    Some(match values.len() % 2 {
        1 => values[half],
        _ => (values[half - 1] + values[half]) / 2.0,
    })
}

fn std_dev(values: &[f64]) -> f64 {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Axis;

    /// A chain network inverts to the running sum of the pair screens, and a redundant
    /// network to their least-squares fit: the sign and datum the run's own
    /// displacement inversion uses.
    #[test]
    fn pair_screens_invert_to_date_screens() {
        let truth = [0.0, 1.5, -0.5, 2.0];
        let pairs = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)];
        let screens: Vec<Array2<f64>> = pairs
            .iter()
            .map(|&(i, j)| Array2::from_elem((2, 3), truth[j] - truth[i]))
            .collect();
        let per_date = invert_screens(&pairs, &screens, 4).unwrap();
        for (date, &expected) in truth.iter().enumerate() {
            for value in per_date.index_axis(Axis(0), date) {
                assert!((value - expected).abs() < 1e-12, "date {date}: {value}");
            }
        }
    }

    /// The rate σ uses only the pairs the screen solve used: with (0,2) unestimated the
    /// dates are the chain sums, and the OLS slope over dates at 0.5 and 1 yr is
    /// 2·(φ12 − 0) so σ_v = 2·σ12, independent of σ01.
    #[test]
    fn rate_sigma_leaves_out_unestimated_pairs() {
        let pairs = [(0, 1), (1, 2), (0, 2)];
        let sigmas = [
            Array2::from_elem((1, 2), 0.3),
            Array2::from_elem((1, 2), 0.1),
            Array2::from_elem((1, 2), f64::NAN),
        ];
        let t0 = DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
            .unwrap()
            .to_utc();
        let year = chrono::Duration::seconds((365.25 * 86_400.0) as i64);
        let utc = [t0, t0 + year / 2, t0 + year];
        let sigma = rate_sigma(&pairs, &sigmas, &utc).unwrap();
        for value in &sigma {
            assert!((value - 0.2).abs() < 1e-9, "{value}");
        }
    }

    /// A pair with no estimated pixel stays out of the solve; the bandwidth-2 network
    /// still reaches every date.
    #[test]
    fn a_dropped_pair_is_bridged_by_the_network() {
        let truth = [0.0, 1.0, 3.0];
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let mut screens: Vec<Array2<f64>> = pairs
            .iter()
            .map(|&(i, j)| Array2::from_elem((1, 1), truth[j] - truth[i]))
            .collect();
        screens[1].fill(f64::NAN);
        let per_date = invert_screens(&pairs, &screens, 3).unwrap();
        assert!((per_date[(2, 0, 0)] - 3.0).abs() < 1e-12);
    }

    /// With every pair of one date unestimated no date is solved, and the correction must
    /// not be reported as applied.
    #[test]
    fn a_date_no_pair_reaches_leaves_the_run_unsolved() {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let mut screens = vec![Array2::from_elem((1, 1), 1.0); 3];
        assert!(is_solved(&invert_screens(&pairs, &screens, 3).unwrap()));
        screens[0].fill(f64::NAN);
        screens[2].fill(f64::NAN);
        assert!(!is_solved(&invert_screens(&pairs, &screens, 3).unwrap()));
    }

    /// Gaps take the normalized-convolution fill near data and the pair median beyond
    /// it; estimated pixels keep their values.
    #[test]
    fn gaps_are_filled_and_estimates_kept() {
        let mut estimate = Array2::from_elem((40, 40), 2.0);
        estimate.slice_mut(s![10..14, 10..14]).fill(f64::NAN);
        estimate[(0, 0)] = 2.5;
        let (filled, summary) = fill_pair(&estimate, [10.0, 10.0], 100.0, (0, 1)).unwrap();
        assert!(filled.iter().all(|v| v.is_finite()));
        assert_eq!(filled[(0, 0)], 2.5);
        assert!((filled[(12, 12)] - 2.0).abs() < 0.05);
        assert!(summary.used && summary.convolution_filled_fraction > 0.0);
    }

    /// Phase converts to apparent LOS metres as `subtract_delay` expects: subtracting
    /// the delay removes exactly the phase.
    #[test]
    fn delay_subtracts_the_phase() {
        let wavelength = 0.2384;
        let per_date = Array3::from_shape_vec((2, 1, 1), vec![0.0, 1.25]).unwrap();
        let geo = GeoInfo {
            epsg: 32611,
            geotransform: [0.0, 10.0, 0.0, 10.0, 0.0, -10.0],
        };
        let (delay, _) = to_output_delay(&per_date, geo, geo, (1, 1), wavelength);
        let mut displacement = Array3::from_elem((1, 1, 1), 1.25);
        dolphin_corrections::subtract_delay(&mut displacement, delay.view(), wavelength).unwrap();
        assert!(displacement[(0, 0, 0)].abs() < 1e-12);
    }
}

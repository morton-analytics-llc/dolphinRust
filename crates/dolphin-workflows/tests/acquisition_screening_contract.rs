//! Contract for the incoherent-acquisition screen (issue #274).
//!
//! Analytic fixture: every acquisition is `√ρ_t·g + √(1−ρ_t)·n_t`, a shared
//! circular-Gaussian scatterer field `g` plus independent noise `n_t`, so the
//! true coherence between `t` and `u` is `√(ρ_t·ρ_u)`. A decorrelated
//! acquisition is pure independent noise: its true coherence with every
//! neighbour is 0, so its coherence excess (quantile at zero shift minus the
//! same quantile at a decorrelating shift) is 0 up to estimation noise
//! (tolerance 0.05), and it alone is screened. A stack that is uniformly low in
//! coherence screens nothing: the rule is relative to the stack.

use std::path::{Path, PathBuf};

use dolphin_core::config::DisplacementWorkflow;
use dolphin_core::types::{HalfWindow, Strides};
use dolphin_core::{Cf32, Cf64};
use dolphin_unwrap::snaphu_available;
use dolphin_workflows::{run_displacement, CoherenceScreen};
use ndarray::{Array2, Array3};

const ROWS: usize = 64;
const COLS: usize = 192;
const WINDOW: (usize, usize) = (7, 13);
const SENTINEL1_WAVELENGTH_M: f64 = 0.055_465_76;

/// Deterministic splitmix64 stream of unit circular complex Gaussians.
struct Gaussian(u64);

impl Gaussian {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn sample(&mut self) -> Cf64 {
        let radius = (-(1.0 - self.uniform()).ln()).sqrt();
        Cf64::from_polar(radius, std::f64::consts::TAU * self.uniform())
    }

    fn field(&mut self, shape: (usize, usize)) -> Array2<Cf64> {
        Array2::from_shape_simple_fn(shape, || self.sample())
    }
}

/// `(acquisitions, ROWS, COLS)` stack with per-acquisition signal fraction
/// `rho[t]`; `rho[t] == 0` is a fully decorrelated acquisition.
fn stack(rho: &[f64], seed: u64, shape: (usize, usize)) -> Array3<Cf64> {
    let mut rng = Gaussian(seed);
    let shared = rng.field(shape);
    let mut out = Array3::zeros((rho.len(), shape.0, shape.1));
    for (t, &fraction) in rho.iter().enumerate() {
        let noise = rng.field(shape);
        let layer =
            &shared * Cf64::from(fraction.sqrt()) + &noise * Cf64::from((1.0 - fraction).sqrt());
        out.index_axis_mut(ndarray::Axis(0), t).assign(&layer);
    }
    out
}

/// Healthy signal fractions, varying from 0.35 to 0.75 through the stack.
fn healthy(n: usize) -> Vec<f64> {
    (0..n).map(|t| [0.35, 0.55, 0.75][t % 3]).collect()
}

fn screen(rho: &[f64], seed: u64) -> dolphin_workflows::AcquisitionScreen {
    let mut screen = CoherenceScreen::new(rho.len(), WINDOW);
    screen.add_block(stack(rho, seed, (ROWS, COLS)).view());
    screen.finish()
}

#[test]
fn decorrelated_acquisition_is_the_only_one_screened() {
    let mut rho = healthy(12);
    rho[7] = 0.0;
    let result = screen(&rho, 11);
    eprintln!(
        "excess {:?} median {}",
        result.coherence_excess, result.median_excess
    );
    assert_eq!(result.screened, vec![7]);
    assert!(
        result.coherence_excess[7].abs() <= 0.05,
        "a fully decorrelated acquisition has zero coherence excess, got {}",
        result.coherence_excess[7]
    );
}

#[test]
fn decorrelated_first_and_last_acquisitions_are_screened() {
    let mut rho = healthy(12);
    rho[0] = 0.0;
    rho[11] = 0.0;
    let result = screen(&rho, 12);
    assert_eq!(result.screened, vec![0, 11]);
}

#[test]
fn healthy_stack_screens_nothing() {
    let result = screen(&healthy(12), 13);
    assert!(result.screened.is_empty(), "{result:?}");
    assert!(
        result.coherence_excess.iter().all(|e| *e > 0.2),
        "{result:?}"
    );
}

#[test]
fn uniformly_low_coherence_stack_screens_nothing() {
    let result = screen(&[0.2; 12], 14);
    assert!(result.screened.is_empty(), "{result:?}");
}

#[test]
fn samples_pool_across_blocks_and_skip_invalid_pixels() {
    let mut rho = healthy(10);
    rho[4] = 0.0;
    let mut first = stack(&rho, 15, (ROWS, COLS));
    // NaN nodata over most of the first block: those windows are not samples.
    first
        .slice_mut(ndarray::s![.., ..ROWS - 20, ..])
        .fill(Cf64::new(f64::NAN, f64::NAN));
    let mut screen = CoherenceScreen::new(rho.len(), WINDOW);
    screen.add_block(first.view());
    screen.add_block(stack(&rho, 16, (ROWS, COLS)).view());
    let result = screen.finish();
    assert_eq!(result.screened, vec![4]);
    assert!(result.coherence_excess.iter().all(|e| e.is_finite()));
}

/// OPERA-layout CSLCs on a 12-day cadence carrying `stack`.
fn write_cslcs(dir: &Path, stack: &Array3<Cf64>) -> Vec<PathBuf> {
    let base = chrono::NaiveDate::from_ymd_opt(2026, 1, 7).unwrap();
    let (n, rows, cols) = stack.dim();
    (0..n)
        .map(|t| {
            let stamp = (base + chrono::Duration::days(t as i64 * 12)).format("%Y%m%d");
            let path = dir.join(format!("cslc_{stamp}.h5"));
            let grid = stack
                .index_axis(ndarray::Axis(0), t)
                .mapv(|z| Cf32::new(z.re as f32, z.im as f32));
            let file = hdf5::File::create(&path).unwrap();
            let group = file.create_group("data").unwrap();
            group
                .new_dataset_builder()
                .with_data(&grid)
                .create("VV")
                .unwrap();
            let x: Vec<f64> = (0..cols).map(|c| 500_015.0 + c as f64 * 30.0).collect();
            let y: Vec<f64> = (0..rows).map(|r| 4_200_015.0 - r as f64 * 30.0).collect();
            group
                .new_dataset_builder()
                .with_data(&x)
                .create("x_coordinates")
                .unwrap();
            group
                .new_dataset_builder()
                .with_data(&y)
                .create("y_coordinates")
                .unwrap();
            group
                .new_dataset::<i64>()
                .create("projection")
                .unwrap()
                .write_scalar(&32611_i64)
                .unwrap();
            path
        })
        .collect()
}

fn workflow(label: &str, bad: Option<usize>) -> DisplacementWorkflow {
    let dir = std::env::temp_dir().join(format!("dolphin_acquisition_screen_{label}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rho = healthy(8);
    if let Some(t) = bad {
        rho[t] = 0.0;
    }
    let mut cfg = DisplacementWorkflow {
        cslc_file_list: write_cslcs(&dir, &stack(&rho, 21, (48, 160))),
        work_directory: dir,
        ..Default::default()
    };
    cfg.input_options.subdataset = Some("/data/VV".to_string());
    cfg.input_options.wavelength = Some(SENTINEL1_WAVELENGTH_M);
    cfg.phase_linking.half_window = HalfWindow { y: 3, x: 6 };
    cfg.output_options.strides = Strides { y: 1, x: 1 };
    cfg.interferogram_network.max_bandwidth = Some(2);
    cfg
}

#[test]
fn screened_acquisition_is_dropped_from_the_displacement_run() {
    if !snaphu_available() {
        eprintln!("skipping: snaphu not on PATH");
        return;
    }
    let mut cfg = workflow("on", Some(5));
    cfg.input_options.screen_incoherent_acquisitions = true;
    let out = run_displacement(&cfg).unwrap();
    assert_eq!(
        out.screened_acquisitions,
        vec![cfg.cslc_file_list[5].clone()]
    );
    assert_eq!(out.acquisition_days.len(), 7);
    assert_eq!(out.displacement.dim().0, 6);
    assert!(
        out.acquisition_days
            .iter()
            .all(|&day| (day - 60.0).abs() > 1e-9),
        "day 60 (acquisition 5) must be absent: {:?}",
        out.acquisition_days
    );
}

/// ECEF of a point on the WGS84 ellipsoid.
fn ecef(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let (a, e2) = (6_378_137.0, 6.694_379_990_14e-3);
    let (lon, lat) = (lon_deg.to_radians(), lat_deg.to_radians());
    let n = a / (1.0 - e2 * lat.sin().powi(2)).sqrt();
    [
        n * lat.cos() * lon.cos(),
        n * lat.cos() * lon.sin(),
        n * (1.0 - e2) * lat.sin(),
    ]
}

/// The `/identification`, burst-centre and `/metadata/orbit` datasets the
/// DEM-error sensitivity reads: a side-looking satellite 700 km up and 400 km
/// east of the burst centre, moving north, displaced along the local vertical
/// by a date-dependent baseline of up to 150 m.
fn write_orbit_metadata(path: &Path, date: chrono::NaiveDate, index: usize) {
    use hdf5::types::FixedAscii;
    let file = hdf5::File::open_rw(path).unwrap();
    let text = |group: &hdf5::Group, name: &str, value: &str| {
        group
            .new_dataset::<FixedAscii<64>>()
            .create(name)
            .unwrap()
            .write_scalar(&FixedAscii::<64>::from_ascii(value).unwrap())
            .unwrap();
    };
    let day = date.format("%Y-%m-%d");
    let ident = file.create_group("identification").unwrap();
    for (name, value) in [
        ("orbit_pass_direction", "Ascending".to_owned()),
        ("look_direction", "Right".to_owned()),
        ("burst_id", "t020_041086_iw2".to_owned()),
        ("zero_doppler_start_time", format!("{day} 01:28:14.000000")),
        ("zero_doppler_end_time", format!("{day} 01:28:17.000000")),
    ] {
        text(&ident, name, &value);
    }
    let (lon, lat) = (-117.0_f64, 38.0_f64);
    let burst = file
        .create_group("metadata/processing_information/input_burst_metadata")
        .unwrap();
    burst
        .new_dataset_builder()
        .with_data(&[lon, lat])
        .create("center")
        .unwrap();
    for (name, value) in [
        ("range_pixel_spacing", 2.33),
        ("azimuth_time_interval", 2e-3),
    ] {
        burst
            .new_dataset::<f64>()
            .create(name)
            .unwrap()
            .write_scalar(&value)
            .unwrap();
    }
    let (lo, la) = (lon.to_radians(), lat.to_radians());
    let up = [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()];
    let east = [-lo.sin(), lo.cos(), 0.0];
    let north = [-la.sin() * lo.cos(), -la.sin() * lo.sin(), la.cos()];
    let baseline = 150.0 * (2.3 * index as f64).sin();
    let target = ecef(lon, lat);
    let times: Vec<f64> = (0..11).map(|k| 10.0 * f64::from(k)).collect();
    let orbit = file.create_group("metadata/orbit").unwrap();
    text(&orbit, "reference_epoch", &format!("{day} 01:27:25.500000"));
    orbit
        .new_dataset_builder()
        .with_data(&times)
        .create("time")
        .unwrap();
    for (axis, i) in [("x", 0), ("y", 1), ("z", 2)] {
        let velocity = 7_500.0 * north[i];
        let position: Vec<f64> = times
            .iter()
            .map(|t| {
                target[i] + (700e3 + baseline) * up[i] + 400e3 * east[i] + velocity * (t - 50.0)
            })
            .collect();
        orbit
            .new_dataset_builder()
            .with_data(&position)
            .create(format!("position_{axis}").as_str())
            .unwrap();
        orbit
            .new_dataset_builder()
            .with_data(&vec![velocity; times.len()])
            .create(format!("velocity_{axis}").as_str())
            .unwrap();
    }
}

/// #307: with the screen dropping an acquisition and the DEM-error term on,
/// the per-acquisition sensitivity and the velocity fit run over the same
/// (screened, post-gauge) dates, so the run completes with a DEM-error layer
/// and its sigma instead of panicking on a length mismatch.
#[test]
fn screened_run_estimates_dem_error_over_the_kept_dates() {
    if !snaphu_available() {
        eprintln!("skipping: snaphu not on PATH");
        return;
    }
    let mut cfg = workflow("dem_error", Some(5));
    let base = chrono::NaiveDate::from_ymd_opt(2026, 1, 7).unwrap();
    for (index, path) in cfg.cslc_file_list.iter().enumerate() {
        write_orbit_metadata(
            path,
            base + chrono::Duration::days(index as i64 * 12),
            index,
        );
    }
    cfg.input_options.screen_incoherent_acquisitions = true;
    cfg.timeseries_options.estimate_dem_error = true;
    cfg.timeseries_options.write_velocity_uncertainty = true;
    let out = run_displacement(&cfg).unwrap();
    assert_eq!(out.screened_acquisitions.len(), 1);
    assert_eq!(out.displacement.dim().0, 6);
    let dem_error = out.dem_error_m.expect("DEM error estimated");
    let sigma = out.dem_error_sigma_m.expect("DEM-error sigma written");
    assert_eq!(dem_error.dim(), out.velocity_mm_yr.dim());
    assert!(dem_error.iter().any(|value| value.is_finite()));
    assert!(sigma.iter().any(|value| value.is_finite()));
}

#[test]
fn screen_off_keeps_every_acquisition() {
    if !snaphu_available() {
        eprintln!("skipping: snaphu not on PATH");
        return;
    }
    let cfg = workflow("off", Some(5));
    let out = run_displacement(&cfg).unwrap();
    assert!(out.screened_acquisitions.is_empty());
    assert_eq!(out.displacement.dim().0, 7);
}

#[test]
fn screen_on_a_healthy_stack_keeps_every_acquisition() {
    if !snaphu_available() {
        eprintln!("skipping: snaphu not on PATH");
        return;
    }
    let mut cfg = workflow("healthy", None);
    cfg.input_options.screen_incoherent_acquisitions = true;
    let out = run_displacement(&cfg).unwrap();
    assert!(out.screened_acquisitions.is_empty());
    assert_eq!(out.displacement.dim().0, 7);
}

#[test]
fn screen_refuses_explicit_date_indices() {
    let mut cfg = workflow("indexes", None);
    cfg.input_options.screen_incoherent_acquisitions = true;
    cfg.interferogram_network.max_bandwidth = None;
    cfg.interferogram_network.indexes = Some((0..7).map(|i| (i, i + 1)).collect());
    let error = run_displacement(&cfg).err().expect("must refuse");
    assert!(
        error.to_string().contains("screen_incoherent_acquisitions"),
        "{error:#}"
    );
}

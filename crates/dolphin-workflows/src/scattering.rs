//! Per-date polarimetric scattering products on the displacement grid.
//!
//! Every acquisition's polarisation channels are calibrated, multilooked onto
//! the displacement output grid (each output pixel averages the input samples
//! whose centres fall inside it; input and output share the CRS, and the
//! output grid is the input grid decimated by the output strides), and reduced
//! to scattering products according to the acquisition's mode, read from the
//! channels the file carries:
//!
//! * **every mode** — calibrated backscatter per channel: `β⁰` (linear power)
//!   and, when the run has LOS geometry, ellipsoid-incidence `σ⁰ = β⁰ sin θ`
//!   and `γ⁰ = β⁰ tan θ`. Sentinel-1 inputs use the burst's `betaNought`
//!   calibration constant (`/metadata/calibration_information/<POL>/beta_naught`,
//!   written by the raw front end); NISAR RSLC/GSLC samples are already
//!   β⁰-calibrated (NISAR L1/L2 product specification). Not terrain-flattened.
//! * **dual-pol (C2: HH+HV or VV+VH)** — cross/co power ratio, span, and the
//!   dual-pol entropy/alpha from the eigendecomposition of C2 (Cloude 2007,
//!   *The dual polarization entropy/alpha decomposition*, POLinSAR). With one
//!   transmit polarisation these are **relative change indicators** (compare a
//!   pixel with itself over time), not the quad-pol scattering classes.
//! * **quad-pol (T3: HH, HV, VH, VV)** — Pauli powers (`|HH+VV|²/2`,
//!   `|HH−VV|²/2`, `2|HV|²`), span, Cloude–Pottier entropy/anisotropy/alpha
//!   (Cloude & Pottier 1997, IEEE TGRS 35(1)), and the Yamaguchi four-component
//!   powers (Yamaguchi et al. 2005, IEEE TGRS 43(8); coherency-matrix form of
//!   Yamaguchi et al. 2011, IEEE TGRS 49(6), without orientation compensation)
//!   with the volume model chosen by `10 log₁₀(⟨|VV|²⟩/⟨|HH|²⟩)` (±2 dB).
//!
//! Files: `<work_directory>/scattering/<YYYYMMDD>_<product>.tif` (float32,
//! NaN nodata) and `scattering.json`, the index of dates, modes and files.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use dolphin_core::config::{DisplacementWorkflow, InputType};
use dolphin_core::{BlockIndices, Cf32, Cf64};
use dolphin_corrections::geometry::LosGeometry;
use dolphin_io::{
    read_cslc_shape, read_cslc_window, read_geotransform, read_nisar_geotransform,
    read_nisar_window, write_raster_with_metadata,
};
use faer::prelude::c64;
use faer::{Mat, Side};
use ndarray::{Array2, Array3};
use serde::Serialize;

use crate::dates::parse_date;
use crate::displacement::channel_subdataset;

const POLARIZATIONS: [&str; 4] = ["HH", "HV", "VH", "VV"];

/// Polarimetric acquisition mode of one file, from the channels it carries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AcquisitionMode {
    /// One channel.
    Single,
    /// One transmit polarisation, co- and cross-pol receive (C2).
    Dual,
    /// HH, HV, VH, VV (T3).
    Quad,
}

/// One date's products.
#[derive(Debug, Clone, Serialize)]
pub struct ScatteringDate {
    /// `YYYYMMDD`.
    pub date: String,
    /// Mode of the date's acquisition.
    pub mode: AcquisitionMode,
    /// Channels, co-pol first (quad: HH, HV, VH, VV).
    pub channels: Vec<String>,
    /// `beta0` (calibrated) or `uncalibrated_power` (no calibration constant).
    pub radiometry: String,
    /// Written rasters, file name → product.
    pub files: BTreeMap<String, String>,
}

/// The `scattering.json` index.
#[derive(Debug, Clone, Serialize)]
pub struct ScatteringProducts {
    /// Products per date, oldest first.
    pub dates: Vec<ScatteringDate>,
    /// Output CRS.
    pub epsg: Option<u32>,
    /// Output geotransform (the displacement grid).
    pub geotransform: [f64; 6],
    /// `true` when σ⁰/γ⁰ were written (LOS geometry available).
    pub incidence_normalized: bool,
}

/// The displacement grid the products are written on.
#[derive(Debug, Clone, Copy)]
pub struct OutputGrid {
    /// Output CRS.
    pub epsg: Option<u32>,
    /// GDAL geotransform.
    pub geotransform: [f64; 6],
    /// `(rows, cols)`.
    pub shape: (usize, usize),
}

/// Per-pixel sums of the channel covariance `k k^H` and sample counts.
struct Accumulator {
    sums: Array3<Cf64>,
    counts: Array2<f64>,
    channels: usize,
}

impl Accumulator {
    fn new(channels: usize, shape: (usize, usize)) -> Self {
        Self {
            sums: Array3::zeros((channels * channels, shape.0, shape.1)),
            counts: Array2::zeros(shape),
            channels,
        }
    }

    /// Mean covariance at `(r, c)`, `None` without samples.
    fn covariance(&self, r: usize, c: usize) -> Option<Array2<Cf64>> {
        let n = self.counts[(r, c)];
        (n > 0.0).then(|| {
            Array2::from_shape_fn((self.channels, self.channels), |(p, q)| {
                self.sums[(p * self.channels + q, r, c)] / n
            })
        })
    }
}

/// Write the scattering products of every acquisition in `cfg` on `grid`.
///
/// # Errors
/// Input/output CRS mismatch, unreadable channels, or raster write failures.
pub fn write_scattering_products(
    cfg: &DisplacementWorkflow,
    grid: OutputGrid,
    los: Option<&LosGeometry>,
) -> Result<ScatteringProducts> {
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required for scattering products")?;
    let dir = cfg.work_directory.join("scattering");
    std::fs::create_dir_all(&dir)?;
    let los = los.filter(|g| g.up.dim() == grid.shape);
    let mut by_date: BTreeMap<String, Vec<&PathBuf>> = BTreeMap::new();
    for path in &cfg.cslc_file_list {
        by_date
            .entry(acquisition_date(cfg, path)?)
            .or_default()
            .push(path);
    }
    let mut dates = Vec::with_capacity(by_date.len());
    for (date, files) in by_date {
        dates.push(
            write_date(cfg, subdataset, &date, &files, grid, los, &dir)
                .with_context(|| format!("scattering products for {date}"))?,
        );
    }
    let products = ScatteringProducts {
        dates,
        epsg: grid.epsg,
        geotransform: grid.geotransform,
        incidence_normalized: los.is_some(),
    };
    std::fs::write(
        dir.join("scattering.json"),
        serde_json::to_vec_pretty(&products)?,
    )?;
    Ok(products)
}

fn acquisition_date(cfg: &DisplacementWorkflow, path: &Path) -> Result<String> {
    let metadata = cfg
        .input_options
        .acquisition_metadata
        .iter()
        .find(|m| m.path == path);
    Ok(match metadata {
        Some(m) => m.acquisition_utc.format("%Y%m%d").to_string(),
        None => parse_date(path, &cfg.input_options.cslc_date_fmt)?
            .format("%Y%m%d")
            .to_string(),
    })
}

/// The channels `path` carries in `subdataset`'s group and the mode they make.
fn channels_and_mode(path: &Path, subdataset: &str) -> Result<(Vec<String>, AcquisitionMode)> {
    let (group, primary) = subdataset
        .rsplit_once('/')
        .context("subdataset has no group")?;
    let file = hdf5::File::open(path)?;
    let names = file.group(group)?.member_names()?;
    let has = |pol: &str| names.iter().any(|n| n == pol);
    if POLARIZATIONS.iter().all(|p| has(p)) {
        let quad = POLARIZATIONS.iter().map(|p| (*p).to_string()).collect();
        return Ok((quad, AcquisitionMode::Quad));
    }
    let cross = match primary {
        "HH" => "HV",
        "VV" => "VH",
        _ => "",
    };
    match has(cross) {
        true => Ok((
            vec![primary.to_string(), cross.to_string()],
            AcquisitionMode::Dual,
        )),
        false => Ok((vec![primary.to_string()], AcquisitionMode::Single)),
    }
}

/// `1/β` per channel and the radiometry label.
fn calibration(
    input_type: InputType,
    path: &Path,
    channels: &[String],
) -> Result<(Vec<f64>, &'static str)> {
    if matches!(input_type, InputType::NisarGslc | InputType::L1Nisar) {
        return Ok((vec![1.0; channels.len()], "beta0"));
    }
    let file = hdf5::File::open(path)?;
    let betas: Option<Vec<f64>> = channels
        .iter()
        .map(|pol| {
            file.dataset(&format!(
                "metadata/calibration_information/{pol}/beta_naught"
            ))
            .ok()
            .and_then(|d| d.read_scalar::<f64>().ok())
        })
        .collect();
    Ok(match betas {
        Some(b) => (b.iter().map(|beta| 1.0 / beta).collect(), "beta0"),
        None => (vec![1.0; channels.len()], "uncalibrated_power"),
    })
}

/// Input window covering the output grid, and per-input row/column the
/// output row/column its centre falls in.
struct Footprint {
    block: BlockIndices,
    out_rows: Vec<Option<usize>>,
    out_cols: Vec<Option<usize>>,
}

fn footprint(input_gt: [f64; 6], input_shape: (usize, usize), grid: OutputGrid) -> Footprint {
    let out = grid.geotransform;
    let index = |coord: f64, origin: f64, step: f64, n: usize| {
        let k = ((coord - origin) / step).floor();
        (k >= 0.0 && (k as usize) < n).then_some(k as usize)
    };
    let rows: Vec<Option<usize>> = (0..input_shape.0)
        .map(|r| {
            let y = input_gt[3] + (r as f64 + 0.5) * input_gt[5];
            index(y, out[3], out[5], grid.shape.0)
        })
        .collect();
    let cols: Vec<Option<usize>> = (0..input_shape.1)
        .map(|c| {
            let x = input_gt[0] + (c as f64 + 0.5) * input_gt[1];
            index(x, out[0], out[1], grid.shape.1)
        })
        .collect();
    let span = |v: &[Option<usize>]| {
        let first = v.iter().position(Option::is_some).unwrap_or(0);
        let last = v.iter().rposition(Option::is_some).map_or(0, |k| k + 1);
        (first, last.max(first))
    };
    let (r0, r1) = span(&rows);
    let (c0, c1) = span(&cols);
    Footprint {
        block: BlockIndices {
            row_start: r0,
            row_stop: r1,
            col_start: c0,
            col_stop: c1,
        },
        out_rows: rows[r0..r1].to_vec(),
        out_cols: cols[c0..c1].to_vec(),
    }
}

fn read_window(
    input_type: InputType,
    path: &Path,
    dataset: &str,
    block: BlockIndices,
) -> Result<Array2<Cf32>> {
    Ok(match input_type {
        InputType::OperaCslc | InputType::L1Cslc => read_cslc_window(path, dataset, block)?,
        InputType::NisarGslc | InputType::L1Nisar => read_nisar_window(path, dataset, block)?,
    })
}

fn accumulate_file(
    cfg: &DisplacementWorkflow,
    path: &Path,
    subdataset: &str,
    channels: &[String],
    grid: OutputGrid,
    acc: &mut Accumulator,
) -> Result<&'static str> {
    let input_type = cfg.input_options.input_type;
    let geo = match input_type {
        InputType::OperaCslc | InputType::L1Cslc => read_geotransform(path, subdataset)?,
        InputType::NisarGslc | InputType::L1Nisar => read_nisar_geotransform(path, subdataset)?,
    };
    if let Some(epsg) = grid.epsg {
        anyhow::ensure!(
            geo.epsg == epsg,
            "input EPSG {} differs from the displacement grid EPSG {epsg}",
            geo.epsg
        );
    }
    let shape = read_cslc_shape(path, subdataset)?;
    let fp = footprint(geo.geotransform, shape, grid);
    if fp.block.height() == 0 || fp.block.width() == 0 {
        return Ok("beta0");
    }
    let (scale, radiometry) = calibration(input_type, path, channels)?;
    let layers: Vec<Array2<Cf32>> = channels
        .iter()
        .map(|pol| {
            read_window(
                input_type,
                path,
                &channel_subdataset(subdataset, pol)?,
                fp.block,
            )
        })
        .collect::<Result<_>>()?;
    let p = channels.len();
    for (r, out_r) in fp.out_rows.iter().enumerate() {
        let Some(out_r) = *out_r else { continue };
        for (c, out_c) in fp.out_cols.iter().enumerate() {
            let Some(out_c) = *out_c else { continue };
            let k: Vec<Cf64> = (0..p)
                .map(|ch| {
                    Cf64::new(
                        f64::from(layers[ch][(r, c)].re),
                        f64::from(layers[ch][(r, c)].im),
                    ) * scale[ch]
                })
                .collect();
            if k.iter().any(|z| !z.is_finite() || z.norm_sqr() == 0.0) {
                continue;
            }
            for (pq, kk) in (0..p * p).map(|pq| (pq, k[pq / p] * k[pq % p].conj())) {
                acc.sums[(pq, out_r, out_c)] += kk;
            }
            acc.counts[(out_r, out_c)] += 1.0;
        }
    }
    Ok(radiometry)
}

#[allow(clippy::too_many_arguments)]
fn write_date(
    cfg: &DisplacementWorkflow,
    subdataset: &str,
    date: &str,
    files: &[&PathBuf],
    grid: OutputGrid,
    los: Option<&LosGeometry>,
    dir: &Path,
) -> Result<ScatteringDate> {
    let (channels, mode) = channels_and_mode(files[0], subdataset)?;
    let mut acc = Accumulator::new(channels.len(), grid.shape);
    let mut radiometry = "beta0";
    for path in files {
        let label = accumulate_file(cfg, path, subdataset, &channels, grid, &mut acc)?;
        if label != "beta0" {
            radiometry = label;
        }
    }
    let layers = products(&acc, &mode, &channels, los);
    let mut written = BTreeMap::new();
    for (product, layer) in layers {
        let name = format!("{date}_{product}.tif");
        let tags = [
            ("PRODUCT", product.as_str()),
            ("RADIOMETRY", radiometry),
            ("POLARIMETRIC_MODE", mode_name(&mode)),
            (
                "INTERPRETATION",
                match mode {
                    AcquisitionMode::Dual => "c2_relative_change_indicator",
                    _ => "absolute",
                },
            ),
        ];
        write_raster_with_metadata(
            &dir.join(&name),
            layer.mapv(|v| v as f32).view(),
            grid.geotransform,
            grid.epsg,
            Some(f64::NAN),
            &tags,
        )?;
        written.insert(name, product);
    }
    Ok(ScatteringDate {
        date: date.to_string(),
        mode,
        channels,
        radiometry: radiometry.to_string(),
        files: written,
    })
}

fn mode_name(mode: &AcquisitionMode) -> &'static str {
    match mode {
        AcquisitionMode::Single => "single",
        AcquisitionMode::Dual => "dual_c2",
        AcquisitionMode::Quad => "quad_t3",
    }
}

/// Every product layer of one date: `(name, values)`.
fn products(
    acc: &Accumulator,
    mode: &AcquisitionMode,
    channels: &[String],
    los: Option<&LosGeometry>,
) -> Vec<(String, Array2<f64>)> {
    let (rows, cols) = acc.counts.dim();
    let names = product_names(mode, channels, los.is_some());
    let mut layers: Vec<Array2<f64>> = vec![Array2::from_elem((rows, cols), f64::NAN); names.len()];
    for r in 0..rows {
        for c in 0..cols {
            let Some(cov) = acc.covariance(r, c) else {
                continue;
            };
            let incidence = los.map(|g| (g.east[(r, c)].hypot(g.north[(r, c)]), g.up[(r, c)]));
            let values = pixel_products(&cov, mode, incidence);
            for (layer, value) in layers.iter_mut().zip(values) {
                layer[(r, c)] = value;
            }
        }
    }
    names.into_iter().zip(layers).collect()
}

fn product_names(mode: &AcquisitionMode, channels: &[String], incidence: bool) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for pol in channels {
        names.push(format!("{pol}_beta0"));
        if incidence {
            names.push(format!("{pol}_sigma0"));
            names.push(format!("{pol}_gamma0"));
        }
    }
    let extra: &[&str] = match mode {
        AcquisitionMode::Single => &[],
        AcquisitionMode::Dual => &["cross_co_ratio", "span", "entropy", "alpha"],
        AcquisitionMode::Quad => &[
            "cross_co_ratio",
            "span",
            "pauli_surface",
            "pauli_double_bounce",
            "pauli_volume",
            "entropy",
            "anisotropy",
            "alpha",
            "yamaguchi_surface",
            "yamaguchi_double_bounce",
            "yamaguchi_volume",
            "yamaguchi_helix",
        ],
    };
    names.extend(extra.iter().map(|s| (*s).to_string()));
    names
}

/// Values in [`product_names`] order. `incidence` is `(sin θ, cos θ)`.
fn pixel_products(
    cov: &Array2<Cf64>,
    mode: &AcquisitionMode,
    incidence: Option<(f64, f64)>,
) -> Vec<f64> {
    let p = cov.nrows();
    let mut values = Vec::new();
    for k in 0..p {
        let beta0 = cov[(k, k)].re;
        values.push(beta0);
        if let Some((sin, cos)) = incidence {
            values.push(beta0 * sin);
            values.push(beta0 * sin / cos);
        }
    }
    match mode {
        AcquisitionMode::Single => {}
        AcquisitionMode::Dual => values.extend(dual_products(cov)),
        AcquisitionMode::Quad => values.extend(quad_products(cov)),
    }
    values
}

/// Cross/co ratio, span, entropy (log base 2) and mean alpha (deg) of C2.
fn dual_products(c2: &Array2<Cf64>) -> [f64; 4] {
    let (co, cross) = (c2[(0, 0)].re, c2[(1, 1)].re);
    let (entropy, _, alpha) = eigen_decomposition(c2);
    [cross / co, co + cross, entropy, alpha]
}

/// Lexicographic `[HH, HV, VH, VV]` covariance → Pauli coherency T3, with
/// `k = [HH+VV, HH−VV, HV+VH] / √2`.
fn coherency(c4: &Array2<Cf64>) -> Array2<Cf64> {
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let a = Array2::from_shape_vec(
        (3, 4),
        [
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, -1.0],
            [0.0, 1.0, 1.0, 0.0],
        ]
        .concat()
        .into_iter()
        .map(|v| Cf64::new(v * r, 0.0))
        .collect(),
    )
    .unwrap_or_else(|_| Array2::zeros((3, 4)));
    let ah = a.t().mapv(|z| z.conj());
    a.dot(c4).dot(&ah)
}

/// Cross/co ratio, span, Pauli powers, H, A, alpha, Yamaguchi Ps, Pd, Pv, Pc.
fn quad_products(c4: &Array2<Cf64>) -> [f64; 12] {
    let t = coherency(c4);
    let (t11, t22, t33) = (t[(0, 0)].re, t[(1, 1)].re, t[(2, 2)].re);
    let span = t11 + t22 + t33;
    let cross = 0.5 * (c4[(1, 1)].re + c4[(2, 2)].re);
    let (entropy, anisotropy, alpha) = eigen_decomposition(&t);
    let [ps, pd, pv, pc] = yamaguchi(&t, c4[(0, 0)].re, c4[(3, 3)].re);
    [
        cross / c4[(0, 0)].re,
        span,
        t11,
        t22,
        t33,
        entropy,
        anisotropy,
        alpha,
        ps,
        pd,
        pv,
        pc,
    ]
}

/// Yamaguchi four-component powers `[Ps, Pd, Pv, Pc]` from T3.
///
/// Helix `Pc = 2|Im T23|`; volume `Pv` from `T33` with the uniform model
/// (`Pv = 4 T33 − 2 Pc`) or, when `10 log₁₀(⟨|VV|²⟩/⟨|HH|²⟩)` is beyond ±2 dB,
/// the dipole-distribution model (`Pv = 15/4 T33 − 15/8 Pc`); surface and
/// double bounce from the remainder, branch chosen by the sign of
/// `C0 = T11 − T22 − T33 + Pc`. Negative powers are clipped and the total
/// power is kept.
fn yamaguchi(t: &Array2<Cf64>, hh: f64, vv: f64) -> [f64; 4] {
    let (t11, t22, t33) = (t[(0, 0)].re, t[(1, 1)].re, t[(2, 2)].re);
    let span = t11 + t22 + t33;
    let pc = 2.0 * t[(1, 2)].im.abs();
    let ratio_db = 10.0 * (vv / hh).log10();
    let (pv, v11, v22, v12) = match ratio_db.abs() > 2.0 {
        false => (4.0 * t33 - 2.0 * pc, 0.5, 0.25, 0.0),
        true => (
            3.75 * t33 - 1.875 * pc,
            0.5,
            7.0 / 30.0,
            ratio_db.signum() * -5.0 / 30.0,
        ),
    };
    if pv <= 0.0 {
        return three_component(t, pc);
    }
    if pv + pc > span {
        return [0.0, 0.0, span - pc, pc];
    }
    let s = t11 - pv * v11;
    let d = t22 - pv * v22 - pc / 2.0;
    let cross = t[(0, 1)] - Cf64::new(pv * v12, 0.0);
    let c0 = t11 - t22 - t33 + pc;
    let (ps, pd) = split_surface_double(s, d, cross.norm_sqr(), c0 > 0.0);
    clip_powers(ps, pd, pv, pc, span)
}

/// Surface/double-bounce powers from the remainders `s`, `d` and their
/// correlation power; the dominant mechanism takes the correlated part.
fn split_surface_double(s: f64, d: f64, cross: f64, surface_dominant: bool) -> (f64, f64) {
    match (surface_dominant, s > 0.0, d > 0.0) {
        (true, true, _) => (s + cross / s, d - cross / s),
        (false, _, true) => (s - cross / d, d + cross / d),
        _ => (s, d),
    }
}

/// The decomposition without a volume term (`Pv ≤ 0`).
fn three_component(t: &Array2<Cf64>, pc: f64) -> [f64; 4] {
    let span = t[(0, 0)].re + t[(1, 1)].re + t[(2, 2)].re;
    let (s, d) = (t[(0, 0)].re, t[(1, 1)].re - pc / 2.0);
    let (ps, pd) = split_surface_double(s, d, t[(0, 1)].norm_sqr(), s >= d);
    clip_powers(ps, pd, 0.0, pc, span)
}

fn clip_powers(ps: f64, pd: f64, pv: f64, pc: f64, span: f64) -> [f64; 4] {
    match (ps < 0.0, pd < 0.0) {
        (true, true) => [0.0, 0.0, span - pc, pc],
        (true, false) => [0.0, span - pv - pc, pv, pc],
        (false, true) => [span - pv - pc, 0.0, pv, pc],
        (false, false) => [ps, pd, pv, pc],
    }
}

/// Entropy (log base n), anisotropy (`(λ2−λ3)/(λ2+λ3)`, 0 for n = 2) and
/// mean alpha (deg, `acos |e₁|` weighted by the pseudo-probabilities) of a
/// Hermitian C2/T3.
fn eigen_decomposition(m: &Array2<Cf64>) -> (f64, f64, f64) {
    let n = m.nrows();
    let faer_m = Mat::from_fn(n, n, |r, c| c64::new(m[(r, c)].re, m[(r, c)].im));
    let eig = faer_m.selfadjoint_eigendecomposition(Side::Lower);
    // Ascending eigenvalues; clip tiny negative round-off.
    let values: Vec<f64> = (0..n)
        .map(|k| eig.s().column_vector().read(k).re.max(0.0))
        .collect();
    let total: f64 = values.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let log_base = (n as f64).ln();
    let (mut entropy, mut alpha) = (0.0, 0.0);
    for (k, value) in values.iter().enumerate() {
        let prob = value / total;
        if prob > 0.0 {
            entropy -= prob * prob.ln() / log_base;
        }
        let first = eig.u().read(0, k);
        alpha += prob * first.re.hypot(first.im).min(1.0).acos().to_degrees();
    }
    let anisotropy = match n {
        3 => {
            let (l2, l3) = (values[1], values[0]);
            match l2 + l3 > 0.0 {
                true => (l2 - l3) / (l2 + l3),
                false => 0.0,
            }
        }
        _ => 0.0,
    };
    (entropy, anisotropy, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn c(re: f64) -> Cf64 {
        Cf64::new(re, 0.0)
    }

    /// A pure trihedral (HH = VV, no cross-pol) is all surface: Pauli power in
    /// T11 only, entropy 0, alpha 0°, Yamaguchi Ps = span.
    #[test]
    fn trihedral_is_pure_surface() {
        let mut c4 = Array2::<Cf64>::zeros((4, 4));
        for (i, j) in [(0, 0), (0, 3), (3, 0), (3, 3)] {
            c4[(i, j)] = c(1.0);
        }
        let q = quad_products(&c4);
        assert!((q[1] - 2.0).abs() < 1e-12, "span {}", q[1]);
        assert!((q[2] - 2.0).abs() < 1e-12 && q[3].abs() < 1e-12 && q[4].abs() < 1e-12);
        assert!(q[5].abs() < 1e-9 && q[7].abs() < 1e-6);
        assert!((q[8] - 2.0).abs() < 1e-9 && q[9].abs() < 1e-9 && q[10].abs() < 1e-9);
    }

    /// A dihedral (HH = −VV) is all double bounce, alpha 90°.
    #[test]
    fn dihedral_is_pure_double_bounce() {
        let mut c4 = Array2::<Cf64>::zeros((4, 4));
        c4[(0, 0)] = c(1.0);
        c4[(3, 3)] = c(1.0);
        c4[(0, 3)] = c(-1.0);
        c4[(3, 0)] = c(-1.0);
        let q = quad_products(&c4);
        assert!((q[3] - 2.0).abs() < 1e-12);
        assert!((q[7] - 90.0).abs() < 1e-6);
        assert!((q[9] - 2.0).abs() < 1e-9 && q[8].abs() < 1e-9);
    }

    /// The uniform random-dipole cloud (T3 = span·diag(2,1,1)/4) is fully
    /// depolarized volume: high entropy, Yamaguchi Pv = span.
    #[test]
    fn random_volume_is_volume() {
        // C4 of a uniform random dipole cloud: |HH|² = |VV|² = 3/8,
        // |HV|² = 1/8, HH·VV* = 1/8.
        let mut c4 = Array2::<Cf64>::zeros((4, 4));
        c4[(0, 0)] = c(3.0 / 8.0);
        c4[(3, 3)] = c(3.0 / 8.0);
        c4[(0, 3)] = c(1.0 / 8.0);
        c4[(3, 0)] = c(1.0 / 8.0);
        for (i, j) in [(1, 1), (2, 2), (1, 2), (2, 1)] {
            c4[(i, j)] = c(1.0 / 8.0);
        }
        let t = coherency(&c4);
        let span = t[(0, 0)].re + t[(1, 1)].re + t[(2, 2)].re;
        let [ps, pd, pv, pc] = yamaguchi(&t, c4[(0, 0)].re, c4[(3, 3)].re);
        assert!((pv - span).abs() < 1e-9, "Pv {pv} span {span}");
        assert!(ps.abs() < 1e-9 && pd.abs() < 1e-9 && pc.abs() < 1e-12);
        let (entropy, _, _) = eigen_decomposition(&t);
        assert!(entropy > 0.9);
    }

    /// Dual-pol: uncorrelated equal-power channels have entropy 1 and the
    /// cross/co ratio of their powers.
    #[test]
    fn dual_entropy_and_ratio() {
        let c2 = array![[c(2.0), c(0.0)], [c(0.0), c(2.0)]];
        let [ratio, span, entropy, _] = dual_products(&c2);
        assert!((ratio - 1.0).abs() < 1e-12 && (span - 4.0).abs() < 1e-12);
        assert!((entropy - 1.0).abs() < 1e-12);
        let c2 = array![[c(4.0), c(0.0)], [c(0.0), c(0.0)]];
        let [ratio, _, entropy, alpha] = dual_products(&c2);
        assert!(ratio.abs() < 1e-12 && entropy.abs() < 1e-12 && alpha.abs() < 1e-6);
    }

    /// Footprint: each input centre lands in the output pixel that contains
    /// it; inputs outside the output grid are dropped.
    #[test]
    fn footprint_maps_centres_into_output_pixels() {
        let input = [100.0, 5.0, 0.0, 200.0, 0.0, -10.0];
        let grid = OutputGrid {
            epsg: Some(32611),
            geotransform: [105.0, 30.0, 0.0, 190.0, 0.0, -30.0],
            shape: (2, 2),
        };
        let fp = footprint(input, (10, 20), grid);
        assert_eq!(fp.block.row_start, 1);
        assert_eq!(fp.block.col_start, 1);
        assert_eq!(fp.out_cols[0], Some(0));
        assert_eq!(fp.out_cols[6], Some(1));
        assert_eq!(fp.out_rows[0], Some(0));
        assert_eq!(fp.out_rows[3], Some(1));
        assert_eq!(fp.block.col_stop - fp.block.col_start, 12);
        assert_eq!(fp.block.row_stop - fp.block.row_start, 6);
    }
}

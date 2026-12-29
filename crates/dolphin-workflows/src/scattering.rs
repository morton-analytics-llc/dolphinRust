//! Per-date polarimetric scattering products on the displacement grid.
//!
//! The front end puts each date's terrain-corrected covariance, as OPERA RTC-S1
//! and NISAR GCOV make it, beside its SLCs ([`BACKSCATTER_GROUP`]). Every output
//! pixel takes the covariance cell its centre falls in, from the first file that
//! images it, and is reduced to scattering products according to the
//! acquisition's mode:
//!
//! * **every mode** — `γ⁰` per channel (linear power, terrain-flattened) and
//!   `σ⁰` through the product's gamma-to-sigma factor.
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
use dolphin_core::config::DisplacementWorkflow;
use dolphin_core::{Cf32, Cf64, BACKSCATTER_GROUP};
use dolphin_io::write_raster_with_metadata;
use faer::prelude::c64;
use faer::{Mat, Side};
use hdf5::types::FixedAscii;
use ndarray::{Array2, Array3};
use serde::Serialize;

use crate::dates::parse_date;

const POLARIZATIONS: [&str; 4] = ["HH", "HV", "VH", "VV"];
const RADIOMETRY: &str = "gamma0";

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
    /// Radiometry of the covariance the products come from: `gamma0`.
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

/// One date's covariance on the output grid, NaN where nothing images it.
struct DateCovariance {
    channels: Vec<String>,
    /// `⟨S_p S_q*⟩` at `p · channels + q`.
    terms: Array3<Cf64>,
    gamma_to_sigma: Array2<f64>,
}

impl DateCovariance {
    fn new(channels: Vec<String>, shape: (usize, usize)) -> Self {
        let n = channels.len();
        let nan = Cf64::new(f64::NAN, f64::NAN);
        Self {
            channels,
            terms: Array3::from_elem((n * n, shape.0, shape.1), nan),
            gamma_to_sigma: Array2::from_elem(shape, f64::NAN),
        }
    }

    /// The covariance matrix at `(r, c)`, `None` where nothing images it.
    fn at(&self, r: usize, c: usize) -> Option<Array2<Cf64>> {
        let n = self.channels.len();
        self.gamma_to_sigma[(r, c)]
            .is_finite()
            .then(|| Array2::from_shape_fn((n, n), |(p, q)| self.terms[(p * n + q, r, c)]))
    }

    /// Take from the covariance cells of `group` the pixels still empty.
    fn fill(&mut self, group: &hdf5::Group, grid: OutputGrid) -> Result<()> {
        if let Some(epsg) = grid.epsg {
            let source = group.dataset("projection")?.read_scalar::<i64>()?;
            anyhow::ensure!(
                source == i64::from(epsg),
                "backscatter EPSG {source} differs from the displacement grid EPSG {epsg}"
            );
        }
        let gt = grid.geotransform;
        let rows = cells(group, "yCoordinates", (gt[3], gt[5]), grid.shape.0)?;
        let cols = cells(group, "xCoordinates", (gt[0], gt[1]), grid.shape.1)?;
        let factor = group.dataset("rtcGammaToSigmaFactor")?.read_2d::<f32>()?;
        let mut taken = Vec::new();
        for (r, i) in rows.iter().enumerate() {
            for (c, j) in cols.iter().enumerate() {
                let (Some(i), Some(j)) = (*i, *j) else {
                    continue;
                };
                if self.gamma_to_sigma[(r, c)].is_nan() && factor[(i, j)].is_finite() {
                    self.gamma_to_sigma[(r, c)] = f64::from(factor[(i, j)]);
                    taken.push(((r, c), (i, j)));
                }
            }
        }
        let n = self.channels.len();
        for p in 0..n {
            for q in p..n {
                let term = covariance_term(group, &self.channels[p], &self.channels[q])?;
                for &((r, c), cell) in &taken {
                    let value = term[cell];
                    let value = Cf64::new(f64::from(value.re), f64::from(value.im));
                    self.terms[(q * n + p, r, c)] = value.conj();
                    self.terms[(p * n + q, r, c)] = value;
                }
            }
        }
        Ok(())
    }
}

/// The index along `axis` of `group` holding each of `n` output pixel centres.
fn cells(
    group: &hdf5::Group,
    axis: &str,
    (origin, step): (f64, f64),
    n: usize,
) -> Result<Vec<Option<usize>>> {
    let centres = group.dataset(axis)?.read_raw::<f64>()?;
    let [first, second, ..] = centres[..] else {
        anyhow::bail!("{axis} has fewer than two cells");
    };
    Ok((0..n)
        .map(|k| {
            let at = origin + (k as f64 + 0.5) * step;
            let cell = ((at - first) / (second - first)).round();
            (cell >= 0.0 && (cell as usize) < centres.len()).then_some(cell as usize)
        })
        .collect())
}

/// `⟨S_a S_b*⟩` of `group`, which stores one of each conjugate pair.
fn covariance_term(group: &hdf5::Group, a: &str, b: &str) -> Result<Array2<Cf32>> {
    if a == b {
        let power = group.dataset(&format!("{a}{a}"))?.read_2d::<f32>()?;
        return Ok(power.mapv(|v| Cf32::new(v, 0.0)));
    }
    let name = format!("{a}{b}");
    if group.link_exists(&name) {
        return Ok(group.dataset(&name)?.read_2d::<Cf32>()?);
    }
    let conjugate = group.dataset(&format!("{b}{a}"))?.read_2d::<Cf32>()?;
    Ok(conjugate.mapv(|z| z.conj()))
}

/// Write the scattering products of every acquisition in `cfg` on `grid`.
///
/// # Errors
/// A file without its covariance or on another CRS, or raster write failures.
pub fn write_scattering_products(
    cfg: &DisplacementWorkflow,
    grid: OutputGrid,
) -> Result<ScatteringProducts> {
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required for scattering products")?;
    let primary = subdataset
        .rsplit('/')
        .next()
        .context("input_options.subdataset names no polarisation")?;
    let dir = cfg.work_directory.join("scattering");
    std::fs::create_dir_all(&dir)?;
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
            write_date(primary, &date, &files, grid, &dir)
                .with_context(|| format!("scattering products for {date}"))?,
        );
    }
    let products = ScatteringProducts {
        dates,
        epsg: grid.epsg,
        geotransform: grid.geotransform,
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

/// The channels of `group`'s covariance that go into the products, co-pol
/// `primary` first, and the mode they make.
fn channels_and_mode(group: &hdf5::Group, primary: &str) -> Result<(Vec<String>, AcquisitionMode)> {
    let names = group
        .dataset("listOfPolarizations")?
        .read_raw::<FixedAscii<256>>()?;
    let has = |pol: &str| names.iter().any(|n| n.as_str() == pol);
    if POLARIZATIONS.iter().all(|p| has(p)) {
        let quad = POLARIZATIONS.iter().map(|p| (*p).to_string()).collect();
        return Ok((quad, AcquisitionMode::Quad));
    }
    let cross = match primary {
        "HH" => "HV",
        "VV" => "VH",
        _ => "",
    };
    Ok(match has(cross) {
        true => (
            vec![primary.to_string(), cross.to_string()],
            AcquisitionMode::Dual,
        ),
        false => (vec![primary.to_string()], AcquisitionMode::Single),
    })
}

fn write_date(
    primary: &str,
    date: &str,
    files: &[&PathBuf],
    grid: OutputGrid,
    dir: &Path,
) -> Result<ScatteringDate> {
    let mut date_covariance: Option<(DateCovariance, AcquisitionMode)> = None;
    for path in files {
        let group = hdf5::File::open(path)?
            .group(BACKSCATTER_GROUP)
            .with_context(|| format!("{} has no terrain-corrected covariance", path.display()))?;
        if date_covariance.is_none() {
            let (channels, mode) = channels_and_mode(&group, primary)?;
            date_covariance = Some((DateCovariance::new(channels, grid.shape), mode));
        }
        if let Some((covariance, _)) = date_covariance.as_mut() {
            covariance.fill(&group, grid)?;
        }
    }
    let (covariance, mode) = date_covariance.context("no file on this date")?;
    let mut written = BTreeMap::new();
    for (product, layer) in products(&covariance, &mode) {
        let name = format!("{date}_{product}.tif");
        let tags = [
            ("PRODUCT", product.as_str()),
            ("RADIOMETRY", RADIOMETRY),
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
        channels: covariance.channels,
        radiometry: RADIOMETRY.to_string(),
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
fn products(covariance: &DateCovariance, mode: &AcquisitionMode) -> Vec<(String, Array2<f64>)> {
    let shape = covariance.gamma_to_sigma.dim();
    let names = product_names(mode, &covariance.channels);
    let mut layers: Vec<Array2<f64>> = vec![Array2::from_elem(shape, f64::NAN); names.len()];
    for (at, &factor) in covariance.gamma_to_sigma.indexed_iter() {
        let Some(matrix) = covariance.at(at.0, at.1) else {
            continue;
        };
        for (layer, value) in layers.iter_mut().zip(pixel_products(&matrix, mode, factor)) {
            layer[at] = value;
        }
    }
    names.into_iter().zip(layers).collect()
}

fn product_names(mode: &AcquisitionMode, channels: &[String]) -> Vec<String> {
    let mut names: Vec<String> = channels
        .iter()
        .flat_map(|pol| [format!("{pol}_gamma0"), format!("{pol}_sigma0")])
        .collect();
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

/// Values in [`product_names`] order.
fn pixel_products(cov: &Array2<Cf64>, mode: &AcquisitionMode, gamma_to_sigma: f64) -> Vec<f64> {
    let mut values: Vec<f64> = (0..cov.nrows())
        .flat_map(|k| [cov[(k, k)].re, cov[(k, k)].re * gamma_to_sigma])
        .collect();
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

    /// Pixels take the cell holding their centre, from the first file that
    /// images them, and keep the stored phase of the cross term.
    #[test]
    fn date_covariance_fills_from_the_first_file_that_images_a_pixel() {
        let dir = std::env::temp_dir().join(format!("dolphin_scattering_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, x0: f64, vv: f32| {
            let file = hdf5::File::create(dir.join(name)).unwrap();
            let group = file.create_group(BACKSCATTER_GROUP).unwrap();
            let put = |name: &str, values: Vec<f32>| {
                let values = Array2::from_shape_vec((2, 2), values).unwrap();
                let builder = group.new_dataset_builder().with_data(&values);
                builder.create(name).unwrap();
            };
            put("VVVV", vec![vv; 4]);
            put("VHVH", vec![0.1; 4]);
            put("rtcGammaToSigmaFactor", vec![0.8, 0.8, f32::NAN, 0.8]);
            let cross = Array2::from_elem((2, 2), Cf32::new(0.0, 0.05));
            let builder = group.new_dataset_builder().with_data(&cross);
            builder.create("VHVV").unwrap();
            for (name, values) in [
                ("xCoordinates", [x0, x0 + 30.0]),
                ("yCoordinates", [185.0, 155.0]),
            ] {
                let builder = group.new_dataset_builder().with_data(&values);
                builder.create(name).unwrap();
            }
            group
                .new_dataset::<i64>()
                .create("projection")
                .unwrap()
                .write_scalar(&32611_i64)
                .unwrap();
            group
        };
        let grid = OutputGrid {
            epsg: Some(32611),
            geotransform: [100.0, 30.0, 0.0, 200.0, 0.0, -30.0],
            shape: (2, 4),
        };
        let mut date = DateCovariance::new(vec!["VV".into(), "VH".into()], grid.shape);
        date.fill(&write("a.h5", 115.0, 1.0), grid).unwrap();
        date.fill(&write("b.h5", 145.0, 2.0), grid).unwrap();
        let vv = |r, c| date.at(r, c).map(|m| m[(0, 0)].re);
        assert_eq!(
            [vv(0, 0), vv(0, 1), vv(0, 2)],
            [Some(1.0), Some(1.0), Some(2.0)]
        );
        assert_eq!([vv(1, 0), vv(1, 1), vv(0, 3)], [None, Some(1.0), None]);
        let cross = date.at(0, 0).unwrap();
        assert!((cross[(0, 1)].im + 0.05).abs() < 1e-7 && (cross[(1, 0)].im - 0.05).abs() < 1e-7);
        let values = pixel_products(&cross, &AcquisitionMode::Dual, 0.8);
        assert!((values[1] - 0.8).abs() < 1e-6);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

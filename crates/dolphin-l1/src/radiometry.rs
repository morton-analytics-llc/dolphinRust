//! Sentinel-1 calibration and thermal-noise annotation of a burst (the
//! `annotation/calibration/calibration-*.xml` and `noise-*.xml` the CDSE burst
//! zip carries; ESA S1-RS-MDA-52-7441 §6.6 and MPC-0392).
//!
//! - **Calibration:** per vector (azimuth time, line, pixel list) the `sigmaNought`,
//!   `betaNought` and `gamma` LUTs, with σ⁰ = |DN|² / A_σ² and likewise for β⁰ and γ.
//! - **Noise:** the range LUT per vector (azimuth time, pixel list; `noiseRangeLut`,
//!   or `noiseLut` before IPF 2.9) and, from IPF 2.9, the azimuth LUT per block of
//!   lines and samples. Noise power in DN² is the range value times the azimuth value.
//!
//! Vectors are placed on the burst's own lines by their azimuth time, so the
//! annotation's line numbering (slice or burst) does not matter. Values between
//! vectors and pixels are linear in time and pixel; outside they are held.

use std::path::Path;

use chrono::{DateTime, Utc};

use crate::error::{product, L1Error, Result};
use crate::orbit::parse_utc;

/// One LUT row at an azimuth line.
#[derive(Debug, Clone, PartialEq)]
struct Vector {
    line: f64,
    pixels: Vec<f64>,
    values: Vec<f64>,
}

impl Vector {
    fn at(&self, sample: f64) -> f64 {
        interpolate(&self.pixels, &self.values, sample)
    }
}

/// A 2-D LUT: vectors at lines, each over pixels.
#[derive(Debug, Clone, PartialEq, Default)]
struct Lut {
    vectors: Vec<Vector>,
}

impl Lut {
    fn at(&self, line: f64, sample: f64) -> f64 {
        let lines: Vec<f64> = self.vectors.iter().map(|v| v.line).collect();
        let values: Vec<f64> = self.vectors.iter().map(|v| v.at(sample)).collect();
        interpolate(&lines, &values, line)
    }
}

/// Piecewise-linear interpolation on increasing `xs`, held outside.
fn interpolate(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    match xs.len() {
        0 => f64::NAN,
        1 => ys[0],
        n => {
            let k = xs.partition_point(|&v| v <= x).clamp(1, n - 1);
            let (x0, x1, y0, y1) = (xs[k - 1], xs[k], ys[k - 1], ys[k]);
            if x <= x0 {
                return y0;
            }
            if x >= x1 {
                return y1;
            }
            y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        }
    }
}

/// The azimuth-noise vector: its LUT along lines, counted from the burst start.
#[derive(Debug, Clone, PartialEq)]
struct AzimuthBlock {
    lines: Vec<f64>,
    values: Vec<f64>,
}

/// Calibration and noise of one burst polarisation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Radiometry {
    sigma: Lut,
    beta: Lut,
    gamma: Lut,
    noise_range: Lut,
    noise_azimuth: Vec<AzimuthBlock>,
}

/// Which calibration LUT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationKind {
    /// σ⁰ (ellipsoid ground area).
    Sigma,
    /// β⁰ (slant-plane area).
    Beta,
    /// γ (ellipsoid area projected normal to the look direction).
    Gamma,
}

impl Radiometry {
    /// Read the burst's calibration and noise XML for `polarization` from the SAFE's
    /// `annotation/calibration` directory; `None` when the directory is absent.
    pub fn open(
        calibration_dir: &Path,
        polarization: &str,
        sensing_start: DateTime<Utc>,
        azimuth_time_interval: f64,
    ) -> Result<Option<Self>> {
        if !calibration_dir.is_dir() {
            return Ok(None);
        }
        let tag = format!("-{}-", polarization.to_ascii_lowercase());
        let find = |prefix: &str| -> Result<String> {
            let path = std::fs::read_dir(calibration_dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .find(|p| {
                    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                        n.starts_with(prefix) && n.contains(&tag) && n.ends_with(".xml")
                    })
                })
                .ok_or_else(|| {
                    L1Error::NotFound(format!(
                        "{polarization} {prefix} annotation in {}",
                        calibration_dir.display()
                    ))
                })?;
            Ok(std::fs::read_to_string(path)?)
        };
        Self::parse(
            &find("calibration-")?,
            &find("noise-")?,
            sensing_start,
            azimuth_time_interval,
        )
        .map(Some)
    }

    /// Parse calibration and noise XML text; vector lines are placed on the burst by
    /// azimuth time relative to `sensing_start`.
    pub fn parse(
        calibration: &str,
        noise: &str,
        sensing_start: DateTime<Utc>,
        azimuth_time_interval: f64,
    ) -> Result<Self> {
        let line_of = |time: &str| -> Result<f64> {
            let t = parse_utc(time)?;
            Ok((t - sensing_start)
                .num_microseconds()
                .map_or(f64::NAN, |us| us as f64 * 1e-6)
                / azimuth_time_interval)
        };
        let cal_doc = roxmltree::Document::parse(calibration)?;
        let mut sigma = Lut::default();
        let mut beta = Lut::default();
        let mut gamma = Lut::default();
        for v in cal_doc
            .descendants()
            .filter(|n| n.has_tag_name("calibrationVector"))
        {
            let line = line_of(child_text(v, "azimuthTime")?)?;
            let pixels = numbers(child_text(v, "pixel")?)?;
            for (lut, name) in [
                (&mut sigma, "sigmaNought"),
                (&mut beta, "betaNought"),
                (&mut gamma, "gamma"),
            ] {
                lut.vectors.push(Vector {
                    line,
                    pixels: pixels.clone(),
                    values: numbers(child_text(v, name)?)?,
                });
            }
        }
        let noise_doc = roxmltree::Document::parse(noise)?;
        let mut noise_range = Lut::default();
        // Line numbers of a burst extracted from its swath start at the burst
        // in the range vectors but may still start at the swath in the azimuth
        // vector. Both vectors begin with the swath, which ties them together.
        let mut swath_start = f64::INFINITY;
        for v in noise_doc
            .descendants()
            .filter(|n| n.has_tag_name("noiseRangeVector") || n.has_tag_name("noiseVector"))
        {
            swath_start = swath_start.min(numbers(child_text(v, "line")?)?[0]);
            let lut = child_text(v, "noiseRangeLut").or_else(|_| child_text(v, "noiseLut"))?;
            noise_range.vectors.push(Vector {
                line: line_of(child_text(v, "azimuthTime")?)?,
                pixels: numbers(child_text(v, "pixel")?)?,
                values: numbers(lut)?,
            });
        }
        let noise_azimuth = noise_doc
            .descendants()
            .filter(|n| n.has_tag_name("noiseAzimuthVector"))
            .map(|v| -> Result<AzimuthBlock> {
                let mut lines = numbers(child_text(v, "line")?)?;
                let shift = swath_start - lines[0];
                lines.iter_mut().for_each(|line| *line += shift);
                Ok(AzimuthBlock {
                    lines,
                    values: numbers(child_text(v, "noiseAzimuthLut")?)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for lut in [&sigma, &beta, &gamma, &noise_range] {
            if lut.vectors.is_empty() {
                return Err(L1Error::Product(
                    "calibration or noise annotation has no vectors".into(),
                ));
            }
        }
        for lut in [&mut sigma, &mut beta, &mut gamma, &mut noise_range] {
            lut.vectors.sort_by(|a, b| a.line.total_cmp(&b.line));
        }
        Ok(Self {
            sigma,
            beta,
            gamma,
            noise_range,
            noise_azimuth,
        })
    }

    /// Calibration LUT value `A` at a burst line and sample (σ⁰ = |DN|² / A²).
    pub fn calibration(&self, kind: CalibrationKind, line: f64, sample: f64) -> f64 {
        match kind {
            CalibrationKind::Sigma => &self.sigma,
            CalibrationKind::Beta => &self.beta,
            CalibrationKind::Gamma => &self.gamma,
        }
        .at(line, sample)
    }

    /// Thermal-noise power (DN²) at a burst line and sample (s1-reader
    /// `BurstNoise.compute_thermal_noise_lut`): the range vector nearest the
    /// burst start, times the azimuth vector, whose lines count from the
    /// burst start.
    pub fn noise_power(&self, line: f64, sample: f64) -> f64 {
        let range = self
            .noise_range
            .vectors
            .iter()
            .min_by(|a, b| a.line.abs().total_cmp(&b.line.abs()))
            .map_or(f64::NAN, |v| linear(&v.pixels, &v.values, sample));
        let azimuth = self
            .noise_azimuth
            .first()
            .map_or(1.0, |b| linear(&b.lines, &b.values, line));
        range * azimuth
    }

    /// Thermal noise expressed as β⁰ (linear) at a burst line and sample.
    pub fn noise_beta_nought(&self, line: f64, sample: f64) -> f64 {
        let a = self.calibration(CalibrationKind::Beta, line, sample);
        self.noise_power(line, sample) / (a * a)
    }
}

/// Piecewise-linear `y(x)` through `(xs, ys)`, extended past both ends (SciPy
/// `InterpolatedUnivariateSpline` with `k=1`).
fn linear(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.len() < 2 {
        return ys.first().copied().unwrap_or(f64::NAN);
    }
    let i = xs.partition_point(|&v| v <= x).clamp(1, xs.len() - 1);
    ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
}

fn child_text<'a>(node: roxmltree::Node<'a, 'a>, tag: &str) -> Result<&'a str> {
    node.children()
        .find(|n| n.has_tag_name(tag))
        .and_then(|n| n.text())
        .ok_or_else(|| L1Error::Product(format!("annotation vector has no {tag}")))
}

fn numbers(text: &str) -> Result<Vec<f64>> {
    text.split_whitespace()
        .map(|v| v.parse::<f64>().map_err(product))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAL: &str = "<calibration><calibrationVectorList>\
        <calibrationVector><azimuthTime>2026-08-01T13:00:00.000000</azimuthTime><line>0</line>\
        <pixel>0 100</pixel><sigmaNought>300 320</sigmaNought><betaNought>237 237</betaNought>\
        <gamma>290 300</gamma><dn>237 237</dn></calibrationVector>\
        <calibrationVector><azimuthTime>2026-08-01T13:00:01.000000</azimuthTime><line>500</line>\
        <pixel>0 100</pixel><sigmaNought>310 330</sigmaNought><betaNought>237 237</betaNought>\
        <gamma>292 302</gamma><dn>237 237</dn></calibrationVector>\
        </calibrationVectorList></calibration>";
    const NOISE: &str = "<noise><noiseRangeVectorList>\
        <noiseRangeVector><azimuthTime>2026-08-01T13:00:00.000000</azimuthTime><line>0</line>\
        <pixel>0 100</pixel><noiseRangeLut>1000 2000</noiseRangeLut></noiseRangeVector>\
        </noiseRangeVectorList><noiseAzimuthVectorList>\
        <noiseAzimuthVector><swath>IW2</swath><firstAzimuthLine>0</firstAzimuthLine>\
        <firstRangeSample>0</firstRangeSample><lastAzimuthLine>1500</lastAzimuthLine>\
        <lastRangeSample>100</lastRangeSample><line>0 1500</line>\
        <noiseAzimuthLut>0.9 1.1</noiseAzimuthLut></noiseAzimuthVector>\
        </noiseAzimuthVectorList></noise>";

    fn radiometry() -> Radiometry {
        let start = parse_utc("2026-08-01T13:00:00.000000").unwrap();
        Radiometry::parse(CAL, NOISE, start, 0.002).unwrap()
    }

    #[test]
    fn calibration_is_interpolated_in_time_and_pixel() {
        let r = radiometry();
        // Vectors 1 s apart = 500 lines at 2 ms.
        assert!((r.calibration(CalibrationKind::Sigma, 250.0, 50.0) - 315.0).abs() < 1e-9);
        assert!((r.calibration(CalibrationKind::Beta, 900.0, 10.0) - 237.0).abs() < 1e-9);
        assert!((r.calibration(CalibrationKind::Gamma, 0.0, 0.0) - 290.0).abs() < 1e-9);
    }

    #[test]
    fn noise_is_range_times_azimuth_and_converts_to_beta_nought() {
        let r = radiometry();
        assert!((r.noise_power(750.0, 50.0) - 1500.0).abs() < 1e-9);
        assert!((r.noise_power(0.0, 50.0) - 1350.0).abs() < 1e-9);
        let beta = r.noise_beta_nought(750.0, 50.0);
        assert!((beta - 1500.0 / (237.0 * 237.0)).abs() < 1e-12);
    }

    /// A burst that starts 700 lines into its swath reads the azimuth vector
    /// there, whether or not its line numbers were moved with the burst.
    #[test]
    fn azimuth_noise_follows_an_extracted_burst() {
        let start = parse_utc("2026-08-01T13:00:00.000000").unwrap();
        let moved = NOISE.replace("<line>0</line>", "<line>-700</line>");
        let both = moved.replace("<line>0 1500</line>", "<line>-700 800</line>");
        for noise in [moved, both] {
            let r = Radiometry::parse(CAL, &noise, start, 0.002).unwrap();
            assert!((r.noise_power(50.0, 50.0) - 1500.0).abs() < 1e-9);
        }
    }
}

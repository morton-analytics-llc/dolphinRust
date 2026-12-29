//! Unwrapping of a NISAR interferogram as the InSAR workflow does it
//! (`python/packages/nisar/workflows/unwrap.py`, ISCE3 v0.25.24): SNAPHU with
//! the effective looks of the multilooked grid, then bridging.

use std::path::Path;

use dolphin_unwrap::{bridge, unwrap, BridgeConfig, UnwrapConfig, UnwrapResult};
use ndarray::Array2;

use crate::coregistration::Offsets;
use crate::error::{product, Result};
use crate::geometry::{norm, rdr2geo};
use crate::interferogram::Interferogram;
use crate::rslc::Rslc;

const SPEED_OF_LIGHT: f64 = 299_792_458.0;
/// Smallest connected component as a fraction of the interferogram
/// (`phase_unwrap.snaphu.min_conncomp_frac`).
const MIN_COMPONENT: f64 = 0.01;

/// Statistically independent looks in a pixel averaged over `looks`
/// (azimuth, range) pixels (`get_effective_looks`).
///
/// # Errors
/// An unknown frequency, or an orbit that does not cover the scene.
pub fn effective_looks(rslc: &Rslc, frequency: char, looks: (usize, usize)) -> Result<f64> {
    let band = rslc.band(frequency)?;
    let middle = rslc.line_time(0.5 * (rslc.lines - 1) as f64);
    let speed = norm(rslc.orbit.state(middle)?.velocity);
    let range_resolution = SPEED_OF_LIGHT / (2.0 * band.range_bandwidth);
    let azimuth_resolution = speed / band.azimuth_bandwidth;

    // Along-track spacing on the ground at the middle of the looked grid.
    let centre = |size: usize, looks: usize| {
        0.5 * (looks - 1) as f64 + 0.5 * ((size / looks) * looks - looks) as f64
    };
    let time = rslc.line_time(centre(rslc.lines, looks.0));
    let range = band.starting_range + centre(band.samples, looks.1) * band.range_spacing;
    let platform = rslc.orbit.state(time)?;
    let target = rdr2geo(time, range, &rslc.orbit, rslc.look_side, |_, _| Ok(0.0))?;
    let azimuth_spacing =
        norm(platform.velocity) * rslc.line_spacing * looks.0 as f64 * norm(target.ecef)
            / norm(platform.position);
    let range_spacing = band.range_spacing * looks.1 as f64;
    Ok(range_spacing * azimuth_spacing / (range_resolution * azimuth_resolution))
}

/// Unwrap `interferogram`, formed from `rslc` with `looks`, using `snaphu` and
/// scratch files in `scratch`.
///
/// # Errors
/// [`effective_looks`] failures, or a failed SNAPHU run.
pub fn unwrap_interferogram(
    rslc: &Rslc,
    frequency: char,
    interferogram: &Interferogram,
    looks: (usize, usize),
    snaphu: &str,
    scratch: &Path,
) -> Result<UnwrapResult> {
    let config = UnwrapConfig {
        snaphu_path: snaphu.into(),
        ncorrlooks: Some(effective_looks(rslc, frequency, looks)?),
        min_conncomp_frac: Some(MIN_COMPONENT),
        ..UnwrapConfig::default()
    };
    let mut result = unwrap(
        interferogram.wrapped.view(),
        interferogram.coherence.view(),
        &config,
        scratch,
    )
    .map_err(product)?;
    bridge(&mut result.unwrapped, BridgeConfig::default());
    Ok(result)
}

/// Quality masks of a pair on its multilooked grid.
pub struct PairMasks {
    /// Ten times the reference sub-swath plus the secondary one in bits 0-7
    /// (0 outside the swath), then the anomaly flags of the secondary in bits
    /// 8-15 and of the reference in bits 16-23.
    pub subswaths: Array2<u32>,
    /// Valid polarisations, one bit each: secondary in the low byte,
    /// reference in the high one.
    pub polarizations: Array2<u16>,
}

/// Masks of the interferogram grid (`generate_insar_mask`,
/// `nisar/products/insar/utils.py`), read at the sample nearest the centre of
/// each pixel and, through the `geometric` offsets, at the nearest secondary one.
///
/// # Errors
/// An unknown frequency or an unreadable exception mask.
pub fn pair_masks(
    reference: &Rslc,
    secondary: &Rslc,
    frequency: char,
    geometric: &Offsets,
    looks: (usize, usize),
) -> Result<PairMasks> {
    let (first, second) = (reference.band(frequency)?, secondary.band(frequency)?);
    let (flags_a, by_pol_a) = reference.exception_mask(frequency)?;
    let (flags_b, by_pol_b) = secondary.exception_mask(frequency)?;
    let centre = |i: usize, looks: usize| {
        ((i * looks) as f64 + 0.5 * (looks - 1) as f64).round_ties_even() as usize
    };
    let shape = (reference.lines / looks.0, first.samples / looks.1);
    let mut masks = PairMasks {
        subswaths: Array2::zeros(shape),
        polarizations: Array2::zeros(shape),
    };
    ndarray::Zip::indexed(&mut masks.subswaths)
        .and(&mut masks.polarizations)
        .par_for_each(|(i, j), mask, valid| {
            let (line, sample) = (centre(i, looks.0), centre(j, looks.1));
            let to_second = |index: usize, offset: f64| (index as f64 + offset).round_ties_even();
            let line_b = to_second(line, geometric.azimuth[(line, sample)]) as i64;
            let sample_b = to_second(sample, geometric.range[(line, sample)]) as i64;
            let swath_a = first.subswath(line as i64, sample as i64);
            let inside = (0..secondary.lines as i64).contains(&line_b)
                && (0..second.samples as i64).contains(&sample_b);
            let (swath_b, flag_b) = if inside {
                let at = (line_b as usize, sample_b as usize);
                (second.subswath(line_b, sample_b), flags_b[at])
            } else {
                (0, 0)
            };
            let flag_a = flags_a[(line, sample)];
            *mask = u32::from(10 * swath_a + swath_b)
                | u32::from(flag_a & 0xff) << 16
                | u32::from(flag_b & 0xff) << 8;
            // Products without polarisation bits count every sub-swath sample.
            let high = |by_pol: bool, flag: u16, swath: u8| match (by_pol, swath) {
                (true, _) => flag & 0xff00,
                (false, 0) => 0,
                (false, _) => 0xff00,
            };
            *valid = high(by_pol_a, flag_a, swath_a) | high(by_pol_b, flag_b, swath_b) >> 8;
        });
    Ok(masks)
}

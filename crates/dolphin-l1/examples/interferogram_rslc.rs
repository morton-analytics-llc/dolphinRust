//! Coregister and interfere two local RSLC files, for
//! `validation/nasa/nisar_insar.py` to compare with ISCE3's InSAR workflow.
//!
//! `interferogram_rslc <reference.h5> <secondary.h5> <dem.tif> <frequency> <pol> <out dir> <grid.json>`
//!
//! `grid.json` gives the unwrapped and wrapped layers' output grids as
//! `[[epsg, x0, y0, dx, dy, cols, rows], ...]`.

use std::path::Path;
use std::time::Instant;

use dolphin_l1::coregistration::{coregister, resample_secondary};
use dolphin_l1::dem::Dem;
use dolphin_l1::grid::GeoGrid;
use dolphin_l1::interferogram::{crossmul, CrossmulOptions, Flattening};
use dolphin_l1::nisar_geocode::LayerPositions;
use dolphin_l1::pair::{pair_masks, unwrap_interferogram};
use dolphin_l1::rslc::Rslc;
use ndarray::Array2;

fn write<T: Copy, const N: usize>(
    dir: &Path,
    name: &str,
    data: &Array2<T>,
    bytes: impl Fn(T) -> [u8; N],
) -> std::io::Result<()> {
    let raw: Vec<u8> = data.iter().flat_map(|&v| bytes(v)).collect();
    std::fs::write(dir.join(name), raw)
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [reference, secondary, dem, frequency, pol, out, grids] = args.as_slice() else {
        return Err("expected 7 arguments".into());
    };
    let frequency = frequency.chars().next().ok_or("no frequency")?;
    let reference = Rslc::open(Path::new(reference))?;
    let secondary = Rslc::open(Path::new(secondary))?;
    let dem = Dem::open(Path::new(dem))?;
    let read = |rslc: &Rslc| {
        let samples = rslc.band(frequency)?.samples;
        rslc.read_window(frequency, pol, (0, 0), (rslc.lines, samples))
    };
    let (first, second) = (read(&reference)?, read(&secondary)?);
    let started = Instant::now();
    let pair = coregister(
        (&reference, first.view()),
        (&secondary, second.view()),
        frequency,
        &dem,
    )?;
    println!("coregistration {:.1} s", started.elapsed().as_secs_f64());
    let started = Instant::now();
    let moved = resample_secondary(&secondary, frequency, second.view(), &pair.refined)?;
    let (a, b) = (reference.band(frequency)?, secondary.band(frequency)?);
    let flattening = Flattening {
        range_offsets: pair.geometric.range.view(),
        range_spacing: a.range_spacing,
        start_difference: b.starting_range - a.starting_range,
        wavelength: a.wavelength(),
    };
    let options = CrossmulOptions::default();
    let ifg = crossmul(first.view(), moved.view(), Some(&flattening), options);
    println!("interferogram {:.1} s", started.elapsed().as_secs_f64());

    let dir = Path::new(out);
    std::fs::create_dir_all(dir)?;
    write(
        dir,
        "geometric_azimuth.f64",
        &pair.geometric.azimuth,
        f64::to_le_bytes,
    )?;
    write(
        dir,
        "geometric_range.f64",
        &pair.geometric.range,
        f64::to_le_bytes,
    )?;
    write(
        dir,
        "matched_azimuth.f32",
        &pair.matched.azimuth,
        f32::to_le_bytes,
    )?;
    write(
        dir,
        "matched_range.f32",
        &pair.matched.range,
        f32::to_le_bytes,
    )?;
    write(
        dir,
        "correlation.f32",
        &pair.matched.correlation,
        f32::to_le_bytes,
    )?;
    write(
        dir,
        "refined_azimuth.f64",
        &pair.refined.azimuth,
        f64::to_le_bytes,
    )?;
    write(
        dir,
        "refined_range.f64",
        &pair.refined.range,
        f64::to_le_bytes,
    )?;
    let complex = |v: num_complex::Complex32| {
        let mut raw = [0; 8];
        raw[..4].copy_from_slice(&v.re.to_le_bytes());
        raw[4..].copy_from_slice(&v.im.to_le_bytes());
        raw
    };
    write(dir, "secondary.c64", &moved, complex)?;
    write(dir, "wrapped.c64", &ifg.wrapped, complex)?;
    write(dir, "coherence.f32", &ifg.coherence, f32::to_le_bytes)?;

    let started = Instant::now();
    let unwrapped =
        unwrap_interferogram(&reference, frequency, &ifg, options.looks, "snaphu", dir)?;
    println!("unwrapping {:.1} s", started.elapsed().as_secs_f64());
    write(dir, "unwrapped.f32", &unwrapped.unwrapped, f32::to_le_bytes)?;
    write(dir, "conncomp.u32", &unwrapped.conncomp, u32::to_le_bytes)?;

    let masks = pair_masks(
        &reference,
        &secondary,
        frequency,
        &pair.geometric,
        options.looks,
    )?;
    write(dir, "mask.u32", &masks.subswaths, u32::to_le_bytes)?;
    write(
        dir,
        "polarizations.u16",
        &masks.polarizations,
        u16::to_le_bytes,
    )?;

    let grids: Vec<[f64; 7]> = serde_json::from_slice(&std::fs::read(grids)?)?;
    let started = Instant::now();
    let positions = |[epsg, x0, y0, dx, dy, cols, rows]: [f64; 7]| {
        let grid = GeoGrid {
            epsg: epsg as u32,
            x0,
            y0,
            dx,
            dy,
            cols: cols as usize,
            rows: rows as usize,
        };
        LayerPositions::new(&reference, a, options.looks, &dem, &grid, None)
    };
    let (coarse, fine) = (positions(grids[0])?, positions(grids[1])?);
    write(
        dir,
        "geo_unwrapped.f32",
        &coarse.bilinear(&unwrapped.unwrapped),
        f32::to_le_bytes,
    )?;
    write(
        dir,
        "geo_coherence.f32",
        &coarse.bilinear(&ifg.coherence),
        f32::to_le_bytes,
    )?;
    write(
        dir,
        "geo_conncomp.u32",
        &coarse.nearest(&unwrapped.conncomp, 65535),
        u32::to_le_bytes,
    )?;
    write(
        dir,
        "geo_mask.u32",
        &coarse.nearest(&masks.subswaths, 255),
        u32::to_le_bytes,
    )?;
    write(dir, "geo_wrapped.c64", &fine.sinc(&ifg.wrapped), complex)?;
    println!("geocoding {:.1} s", started.elapsed().as_secs_f64());
    Ok(())
}

//! Per-date scattering products of CSLC or GSLC files without a displacement run.
//!
//! The grid is the first file's own grid decimated by the strides, as a displacement
//! run's output grid is; each output pixel averages the input samples whose centres
//! fall inside it ([`dolphin_workflows::scattering`]). No LOS geometry, so σ⁰/γ⁰ are
//! not written. The products are the input of a reference-implementation comparison,
//! for example against SNAP's `Polarimetric-Decomposition` on the same multilooked
//! coherency matrix.
//!
//! ```text
//! cargo run --release -p dolphin-workflows --example scattering_products -- \
//!     <out_dir> <subdataset> <stride_y> <stride_x> <file>...
//! ```
//!
//! `subdataset` names the co-pol channel, e.g. `/science/LSAR/GSLC/grids/frequencyA/HH`
//! (NISAR GSLC) or `/data/VV` (S1 CSLC). Writes `<out_dir>/scattering/*.tif` and
//! `scattering.json`.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use dolphin_core::config::{DisplacementWorkflow, InputType};
use dolphin_io::{read_cslc_shape, read_geotransform, read_nisar_geotransform};
use dolphin_workflows::scattering::{write_scattering_products, OutputGrid};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 5 {
        bail!("usage: scattering_products <out_dir> <subdataset> <stride_y> <stride_x> <file>...");
    }
    let out_dir = PathBuf::from(&args[0]);
    let subdataset = args[1].clone();
    let stride_y: usize = args[2].parse().context("stride_y")?;
    let stride_x: usize = args[3].parse().context("stride_x")?;
    let files: Vec<PathBuf> = args[4..].iter().map(PathBuf::from).collect();

    let nisar = subdataset.starts_with("/science/LSAR");
    let first = &files[0];
    let geo = if nisar {
        read_nisar_geotransform(first, &subdataset)?
    } else {
        read_geotransform(first, &subdataset)?
    };
    let (rows, cols) = read_cslc_shape(first, &subdataset)?;
    let gt = geo.geotransform;
    let grid = OutputGrid {
        epsg: Some(geo.epsg),
        geotransform: [
            gt[0],
            gt[1] * stride_x as f64,
            0.0,
            gt[3],
            0.0,
            gt[5] * stride_y as f64,
        ],
        shape: (rows / stride_y, cols / stride_x),
    };

    let mut cfg = DisplacementWorkflow {
        work_directory: out_dir,
        cslc_file_list: files,
        ..DisplacementWorkflow::default()
    };
    cfg.input_options.subdataset = Some(subdataset);
    cfg.input_options.input_type = if nisar {
        InputType::L1Nisar
    } else {
        InputType::L1Cslc
    };
    let products = write_scattering_products(&cfg, grid, None)?;
    println!("{}", serde_json::to_string_pretty(&products)?);
    Ok(())
}

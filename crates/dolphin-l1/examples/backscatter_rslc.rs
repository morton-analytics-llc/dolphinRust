//! Terrain-corrected covariance of one local RSLC file, for
//! `validation/nasa/nisar_gcov.py` to compare with ISCE3's GCOV workflow.
//!
//! `backscatter_rslc <rslc.h5> <dem.tif> <grid.json> <out dir> <frequency> <pol>...`
//! where `grid.json` holds `[epsg, x0, y0, dx, dy, cols, rows]` of pixel centres.

use std::path::Path;

use dolphin_l1::backscatter::nisar_backscatter;
use dolphin_l1::dem::Dem;
use dolphin_l1::grid::GeoGrid;
use dolphin_l1::rslc::Rslc;
use ndarray::Array2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [rslc, dem, grid, out, frequency, pols @ ..] = args.as_slice() else {
        return Err("expected at least 6 arguments".into());
    };
    let rslc = Rslc::open(Path::new(rslc))?;
    let band = rslc.band(frequency.chars().next().ok_or("no frequency")?)?;
    let [epsg, x0, y0, dx, dy, cols, rows]: [f64; 7] =
        serde_json::from_slice(&std::fs::read(grid)?)?;
    let grid = GeoGrid {
        epsg: epsg as u32,
        x0,
        y0,
        dx,
        dy,
        cols: cols as usize,
        rows: rows as usize,
    };
    let dem = Dem::open(Path::new(dem))?;
    let started = std::time::Instant::now();
    let result = nisar_backscatter(&rslc, band, pols, &dem, &grid, None)?.ok_or("not imaged")?;
    println!("backscatter {:.1} s", started.elapsed().as_secs_f64());
    let dir = Path::new(out);
    std::fs::create_dir_all(dir)?;
    let write = |name: &str, raw: Vec<u8>| std::fs::write(dir.join(name), raw);
    let real = |layer: &Array2<f32>| layer.iter().flat_map(|v| v.to_le_bytes()).collect();
    let channels = result.power.len();
    for (pol, layer) in pols.iter().zip(&result.power) {
        write(&format!("{pol}{pol}.f32"), real(layer))?;
    }
    let pairs = (0..channels).flat_map(|i| (i + 1..channels).map(move |j| (i, j)));
    for ((i, j), layer) in pairs.zip(&result.cross) {
        let raw = layer
            .iter()
            .flat_map(|z| [z.re, z.im])
            .flat_map(f32::to_le_bytes)
            .collect();
        write(&format!("{}{}.c64", pols[i], pols[j]), raw)?;
    }
    write("looks.f32", real(&result.looks))?;
    write("gamma_to_sigma.f32", real(&result.gamma_to_sigma))?;
    Ok(())
}

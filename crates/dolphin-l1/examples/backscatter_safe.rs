//! Terrain-corrected backscatter of one local Sentinel-1 burst, for
//! `validation/nasa/s1_rtc.py` to compare with OPERA RTC-S1.
//!
//! `backscatter_safe <burst.SAFE> <orbit.EOF> <dem.tif> <grid.json> <out dir> <pol>...`
//! where `grid.json` holds `[epsg, x0, y0, dx, dy, cols, rows]` of pixel centres.

use std::path::Path;

use dolphin_l1::backscatter::sentinel1_backscatter;
use dolphin_l1::dem::Dem;
use dolphin_l1::grid::GeoGrid;
use dolphin_l1::orbit::Orbit;
use dolphin_l1::safe::S1Burst;
use ndarray::Array2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [safe, eof, dem, grid, out, pols @ ..] = args.as_slice() else {
        return Err("expected at least 6 arguments".into());
    };
    let channels = pols
        .iter()
        .map(|pol| S1Burst::open(Path::new(safe), pol, None))
        .collect::<Result<Vec<_>, _>>()?;
    let burst = channels.first().ok_or("no polarisation")?;
    let orbit = Orbit::from_eof(
        Path::new(eof),
        burst.sensing_start,
        burst.sensing_start,
        burst.sensing_stop(),
        chrono::Duration::seconds(60),
    )?;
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
    let result = sentinel1_backscatter(&channels, &orbit, &dem, &grid)?.ok_or("grid not imaged")?;
    println!("backscatter {:.1} s", started.elapsed().as_secs_f64());
    let dir = Path::new(out);
    std::fs::create_dir_all(dir)?;
    let write = |name: &str, layer: &Array2<f32>| {
        let raw: Vec<u8> = layer.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(name), raw)
    };
    for (i, layer) in result.power.iter().enumerate() {
        write(&format!("power{i}.f32"), layer)?;
    }
    write("looks.f32", &result.looks)?;
    Ok(())
}

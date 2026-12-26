//! Write the Sentinel-1 timing corrections of one local burst as a six-band
//! raster in the order COMPASS writes them: Doppler range shift, bistatic
//! delay, FM-rate mismatch, tide, ionosphere, static troposphere.
//! `validation/nasa/s1_cslc.py corrections` compares it with COMPASS's.
//!
//! `corrections_safe <burst.SAFE> <pol> <orbit.EOF> <dem.tif> <gim.INX> <out.tif>`

use std::path::Path;

use dolphin_l1::correction_grid::CorrectionGrid;
use dolphin_l1::dem::Dem;
use dolphin_l1::gim::read_gim;
use dolphin_l1::orbit::Orbit;
use dolphin_l1::safe::S1Burst;
use dolphin_l1::tops::TimingCorrections;
use gdal::raster::Buffer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [safe, pol, eof, dem, gim, out] = args.as_slice() else {
        return Err("expected 6 arguments".into());
    };
    let burst = S1Burst::open(Path::new(safe), pol, None)?;
    let orbit = Orbit::from_eof(
        Path::new(eof),
        burst.sensing_start,
        burst.sensing_start,
        burst.sensing_stop(),
        chrono::Duration::seconds(60),
    )?;
    let corrections = TimingCorrections::new(&burst, &orbit)?;
    let maps = read_gim(Path::new(gim))?;
    let dem = Dem::open(Path::new(dem))?;
    let grid = CorrectionGrid::new(&burst, &orbit, &dem, &corrections, Some(&maps))?;
    let layers = [
        &grid.doppler_range_shift,
        &grid.bistatic_delay,
        &grid.fm_rate_mismatch,
        &grid.tide,
        &grid.ionosphere,
        &grid.troposphere,
    ];
    let (rows, cols) = grid.tide.dim();
    let driver = gdal::DriverManager::get_driver_by_name("GTiff")?;
    let raster = driver.create_with_band_type::<f64, _>(out, cols, rows, layers.len())?;
    for (band, layer) in layers.into_iter().enumerate() {
        let mut buffer = Buffer::new((cols, rows), layer.iter().copied().collect());
        raster
            .rasterband(band + 1)?
            .write((0, 0), (cols, rows), &mut buffer)?;
    }
    Ok(())
}

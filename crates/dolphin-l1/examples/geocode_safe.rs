//! Geocode one local Sentinel-1 burst to a CSLC HDF5 file, from the same
//! files a COMPASS run configuration names. `validation/nasa/s1_cslc.py`
//! compares the result with COMPASS's.
//!
//! `geocode_safe <burst.SAFE> <pol> <orbit.EOF> <dem.tif> <gim.INX> <burst.sqlite3> <burst id> <out.h5>`

use std::path::Path;

use dolphin_l1::cslc_h5::{write_cslc, CslcProvenance};
use dolphin_l1::dem::Dem;
use dolphin_l1::geocode::geocode_burst;
use dolphin_l1::gim::read_gim;
use dolphin_l1::grid::GeoGrid;
use dolphin_l1::orbit::Orbit;
use dolphin_l1::safe::S1Burst;
use dolphin_l1::BurstId;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [safe, pol, eof, dem, gim, db, id, out] = args.as_slice() else {
        return Err("expected 8 arguments".into());
    };
    let burst = S1Burst::open(Path::new(safe), pol, None)?;
    let orbit = Orbit::from_eof(
        Path::new(eof),
        burst.sensing_start,
        burst.sensing_start,
        burst.sensing_stop(),
        chrono::Duration::seconds(60),
    )?;
    let burst_id = BurstId::parse(id)?;
    let grid = GeoGrid::from_burst_db(Path::new(db), &burst_id)?;
    let dem = Dem::open(Path::new(dem))?;
    let gim_maps = read_gim(Path::new(gim))?;
    let geocoded = geocode_burst(&burst, &orbit, &dem, &grid, true, Some(&gim_maps))?;
    let provenance = CslcProvenance {
        burst_id: &burst_id.opera(),
        track: burst_id.relative_orbit,
        l1_slc: safe,
        orbit_file: eof,
        gim_file: Some(gim),
        center_lonlat: [0.0, 0.0],
    };
    write_cslc(Path::new(out), &geocoded, &burst, &orbit, &provenance)?;
    Ok(())
}

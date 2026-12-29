//! Static layers of one local Sentinel-1 burst, for `validation/nasa/s1_cslc.py static`
//! to compare with COMPASS's.
//!
//! `static_safe <burst.SAFE> <orbit.EOF> <dem.tif> <burst.sqlite3> <burst id> <out.h5>`

use std::path::Path;

use dolphin_l1::dem::Dem;
use dolphin_l1::geometry::LookSide;
use dolphin_l1::grid::GeoGrid;
use dolphin_l1::orbit::Orbit;
use dolphin_l1::safe::S1Burst;
use dolphin_l1::static_layers::{static_layers, write_static, RadarGeometry, StaticIdentity};
use dolphin_l1::BurstId;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [safe, eof, dem, db, id, out] = args.as_slice() else {
        return Err("expected 6 arguments".into());
    };
    let burst = S1Burst::open(Path::new(safe), "VV", None)?;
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
    let geometry = RadarGeometry::from_s1(&burst);
    let layers = static_layers(&geometry, &orbit, &dem, &grid, None)?;
    let identity = StaticIdentity {
        burst_id: &burst_id.opera(),
        pass_direction: &burst.pass_direction,
        look: LookSide::Right,
        zero_doppler_start: burst.sensing_start,
        zero_doppler_end: burst.sensing_stop(),
    };
    write_static(Path::new(out), &layers, &identity)?;
    Ok(())
}

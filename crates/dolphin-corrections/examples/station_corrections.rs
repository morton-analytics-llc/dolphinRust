//! Solid-earth-tide and ionosphere corrections at single points, through the same
//! functions the workflow uses on the frame grid, so a validation scorer can apply the
//! engine's correction at GNSS stations without running the engine.
//!
//! stdin, whitespace separated, one record per line:
//!   `S name lon lat east north up`   a station: geodetic lon/lat (deg), ground→sensor LOS unit vector
//!   `C lon lat`                      the frame centroid (the IONEX path samples VTEC there)
//!   `F hz`                           carrier frequency
//!   `T utc ionex|-`                  an acquisition, RFC 3339 UTC, and its IONEX file or `-`
//! stdout, one line per (acquisition, station):
//!   `utc name tide_m iono_centre_m iono_station_m`
//! Each value is apparent displacement toward the sensor in meters, the sign
//! `subtract_delay` takes: `tide_m` is ENU·LOS (the workflow's negated range delay),
//! `iono_centre_m` is the workflow's layer (frame-centroid VTEC, the station's own
//! incidence), `iono_station_m` samples VTEC at the station instead. `nan` when an
//! acquisition has no IONEX file.
//!
//!     cargo run --release -p dolphin-corrections --example station_corrections < in.txt
use std::io::{self, BufRead, Write};

use chrono::{DateTime, Utc};
use dolphin_corrections::ionosphere::{read_ionex, vtec_to_range_delay};
use dolphin_corrections::solid_earth_tide::{tide_bodies, tide_displacement_enu_at};

struct Station {
    name: String,
    lon: f64,
    lat: f64,
    los: [f64; 3],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut stations = Vec::new();
    let mut centre = None;
    let mut freq = None;
    let mut epochs: Vec<(DateTime<Utc>, Option<String>)> = Vec::new();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let f: Vec<&str> = line.split_whitespace().collect();
        match f.as_slice() {
            ["S", name, lon, lat, e, n, u] => stations.push(Station {
                name: (*name).to_string(),
                lon: lon.parse()?,
                lat: lat.parse()?,
                los: [e.parse()?, n.parse()?, u.parse()?],
            }),
            ["C", lon, lat] => centre = Some((lon.parse::<f64>()?, lat.parse::<f64>()?)),
            ["F", hz] => freq = Some(hz.parse::<f64>()?),
            ["T", utc, ionex] => epochs.push((
                DateTime::parse_from_rfc3339(utc)?.with_timezone(&Utc),
                (*ionex != "-").then(|| (*ionex).to_string()),
            )),
            [] => {}
            _ => return Err(format!("unrecognised record: {line}").into()),
        }
    }
    let (clon, clat) = centre.ok_or("no C record")?;
    let freq = freq.ok_or("no F record")?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (utc, ionex) in &epochs {
        let bodies = tide_bodies(utc.naive_utc());
        let maps = match ionex {
            Some(path) => Some(read_ionex(&std::fs::read_to_string(path)?)?),
            None => None,
        };
        let vtec_centre = maps
            .as_ref()
            .map(|m| m.value(*utc, clat, clon))
            .transpose()?;
        for s in &stations {
            // Height zero, as `tide_range_delay_grid` does on the frame grid.
            let enu = tide_displacement_enu_at(&bodies, s.lon, s.lat, 0.0);
            let tide = enu[0] * s.los[0] + enu[1] * s.los[1] + enu[2] * s.los[2];
            let inc = s.los[2].acos().to_degrees();
            let iono_centre = vtec_centre.map_or(f64::NAN, |v| vtec_to_range_delay(v, inc, freq));
            let iono_station = match &maps {
                Some(m) => vtec_to_range_delay(m.value(*utc, s.lat, s.lon)?, inc, freq),
                None => f64::NAN,
            };
            writeln!(
                out,
                "{} {} {tide:.9} {iono_centre:.9} {iono_station:.9}",
                utc.to_rfc3339(),
                s.name
            )?;
        }
    }
    Ok(())
}

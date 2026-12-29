//! Level-1 front end: raw Sentinel-1 IW SLC bursts and NISAR L1 RSLC in,
//! geocoded CSLC out: Sentinel-1 on the OPERA burst grid, NISAR on JPL's GSLC
//! lattice, each in the layout the phase-linking path reads.
//!
//! Production reads raw Level-1 data only. OPERA CSLC/DISP and NISAR GSLC
//! products are the backtest references (`validation/issue230_raw_front_end.py`,
//! `validation/issue230_nisar_front_end.py`), never an input.
#![warn(missing_docs)]

pub mod backscatter;
pub mod backscatter_h5;
pub mod cdse;
mod cf_grid;
pub mod coregistration;
pub mod correction_grid;
pub mod covariance;
pub mod cslc_h5;
pub mod dem;
pub mod earthdata;
pub mod error;
pub mod geocode;
pub mod geometry;
pub mod gim;
pub mod grid;
pub mod interferogram;
pub mod interp;
pub mod layover_shadow;
pub mod nisar_geocode;
pub mod nisar_h5;
pub mod nisar_stack;
pub mod nisar_tec;
pub mod orbit;
pub mod pair;
pub mod pixel_offsets;
pub mod radiometry;
pub mod rslc;
pub mod rubbersheet;
pub mod safe;
pub mod stack;
pub mod static_layers;
pub mod terrain;
pub mod tops;

pub use cdse::{BurstId, BurstQuery, BurstRecord, CdseClient, OrbitRecord, Swath};
pub use error::{L1Error, Result};

/// Load `KEY=VALUE` lines from an env file into the process environment.
///
/// Keys already set in the environment win. Blank lines and `#` comments are
/// skipped; one layer of matching single or double quotes is stripped. Values
/// are never logged.
pub fn load_env_file(path: &std::path::Path) -> Result<()> {
    let text = std::fs::read_to_string(path)?;
    for line in text.lines().map(str::trim) {
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((key, value)) = line.split_once('=').filter(|_| !line.starts_with('#')) else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() || std::env::var_os(key).is_some() {
            continue;
        }
        // Called from the single-threaded start of a CLI or test, before any
        // worker threads read the environment.
        std::env::set_var(key, unquote(value.trim()));
    }
    Ok(())
}

fn unquote(value: &str) -> &str {
    ['"', '\'']
        .iter()
        .find_map(|q| value.strip_prefix(*q).and_then(|v| v.strip_suffix(*q)))
        .unwrap_or(value)
}

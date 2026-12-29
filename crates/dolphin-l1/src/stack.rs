//! Sentinel-1 burst stack: raw CDSE bursts in, geocoded CSLC HDF5 out.
//!
//! For every date of one burst id: download the burst, its POEORB and the
//! day's JPL GIM, geocode the burst onto the fixed burst grid
//! ([`crate::geocode`]), and write the OPERA-layout HDF5 the phase-linking
//! path reads. The DEM is read once per stack, and the static layers (LOS,
//! layover/shadow) are written once from the first date. Every date is
//! geocoded independently onto the same grid, as COMPASS does for OPERA
//! CSLC-S1; precise orbits and the timing corrections coregister the dates
//! (measured against OPERA for one burst: offsets below 1/16 pixel, per-date
//! correlation ≥ 0.99999), so no enhanced-spectral-diversity step is applied.
//!
//! **Live operation.** CDSE publishes a new IW SLC 2–21 h after acquisition
//! (`validation/results/issue230_raw_front_end/latency.json`), and a burst is
//! downloadable as soon as its parent is. The host polls by calling
//! [`process_stack`] with `start` at its last processed acquisition: dates
//! whose output exists with a precise orbit are skipped before any download,
//! new dates are processed, and a date written with a restituted orbit
//! (RESORB, the only orbit for the first ~3 weeks) is reprocessed once its
//! POEORB exists.

use std::path::{Path, PathBuf};

use chrono::{DateTime, Duration, Utc};
use dolphin_core::{Strides, BACKSCATTER_GROUP};
use dolphin_corrections::ionosphere::IonexMaps;

use crate::backscatter::sentinel1_backscatter;
use crate::backscatter_h5::write_backscatter;
use crate::cdse::{BurstId, BurstQuery, BurstRecord, CdseClient};
use crate::cslc_h5::{write_cslc, write_cslc_polarization, CslcProvenance};
use crate::dem::{Dem, LonLatBounds};
use crate::error::{L1Error, Result};
use crate::geocode::{geocode_burst, GeocodedBurst};
use crate::gim::{read_gim, GimClient, GimProduct};
use crate::grid::GeoGrid;
use crate::orbit::Orbit;
use crate::safe::S1Burst;
use crate::static_layers::{static_layers, write_static, RadarGeometry, StaticIdentity};

/// Orbit state vectors kept either side of the burst.
const ORBIT_MARGIN_SECONDS: i64 = 60;
/// DEM margin around the burst footprint (deg).
const DEM_MARGIN_DEG: f64 = 0.1;

/// What to process.
#[derive(Debug, Clone)]
pub struct StackRequest {
    /// Burst to process.
    pub burst_id: BurstId,
    /// Polarisation, e.g. `VV`.
    pub polarization: String,
    /// Further polarisations of the same bursts written into each date's
    /// file beside `polarization` (`/data/<POL>`), e.g. `["VH"]` for the
    /// full IW dual-pol pair; empty for single-pol.
    pub additional_polarizations: Vec<String>,
    /// First acquisition time (inclusive).
    pub start: DateTime<Utc>,
    /// Last acquisition time (exclusive).
    pub end: DateTime<Utc>,
    /// Output grid: the OPERA burst grid or a window of it.
    pub grid: GeoGrid,
    /// Raw-data cache (bursts, orbits, annotations, GIMs).
    pub cache_dir: PathBuf,
    /// Where the CSLC HDF5 files go.
    pub output_dir: PathBuf,
    /// Keep downloaded bursts in `cache_dir` after use.
    pub keep_raw: bool,
    /// Also write `azimuth_carrier_phase` and `flattening_phase` layers.
    pub phase_layers: bool,
    /// Add the JPL GIM ionospheric delay to the sampling range (needs the
    /// Earthdata token).
    pub ionosphere: bool,
    /// Also write the date's terrain-corrected covariance
    /// ([`crate::backscatter`]), on the output grid decimated by these looks.
    pub backscatter_looks: Option<Strides>,
}

/// One date of the stack.
#[derive(Debug, Clone)]
pub struct StackOutput {
    /// Zero-Doppler time of the burst's first line (catalogue time for a
    /// date that was already current and skipped).
    pub sensing_start: DateTime<Utc>,
    /// The CSLC HDF5 file.
    pub path: PathBuf,
    /// `false` when the file was already current and left as it was.
    pub written: bool,
    /// The JPL GIM (final or rapid) of the date's ionospheric delay; `None`
    /// when no delay was applied.
    pub gim_product: Option<GimProduct>,
}

/// One date's burst, orbit and provenance.
struct Acquisition {
    record: BurstRecord,
    safe: PathBuf,
    burst: S1Burst,
    orbit: Orbit,
    orbit_file: String,
    ionosphere: Option<IonexMaps>,
    gim_file: Option<String>,
    gim_product: Option<GimProduct>,
}

impl Acquisition {
    fn load(
        client: &mut CdseClient,
        gim: Option<&GimClient>,
        record: BurstRecord,
        cache: &Path,
    ) -> Result<Self> {
        let safe = client.download_burst(&record, &cache.join("bursts"))?;
        let iw2 = match record.swath_identifier.as_str() {
            "IW2" => None,
            _ => Some(client.download_iw2_annotation(&record, &cache.join("annotations"))?),
        };
        let burst = S1Burst::open(&safe, &record.polarisation_channels, iw2.as_deref())?;
        let margin = Duration::seconds(ORBIT_MARGIN_SECONDS);
        let orbit_record = client.search_orbit(
            record.mission(),
            burst.sensing_start - margin,
            burst.sensing_stop() + margin,
        )?;
        let eof = client.download_orbit(&orbit_record, &cache.join("orbits"))?;
        let orbit = Orbit::from_eof(
            &eof,
            burst.sensing_start,
            burst.sensing_start,
            burst.sensing_stop(),
            margin,
        )?;
        let gim_file = gim
            .map(|g| g.fetch(burst.sensing_mid().date_naive(), &cache.join("ionex")))
            .transpose()?;
        Ok(Self {
            ionosphere: gim_file.as_ref().map(|g| read_gim(&g.path)).transpose()?,
            gim_product: gim_file.as_ref().map(|g| g.product),
            gim_file: gim_file
                .and_then(|g| g.path.file_name().map(|n| n.to_string_lossy().into_owned())),
            record,
            safe,
            burst,
            orbit,
            orbit_file: orbit_record.name,
        })
    }

    fn geocode(&self, dem: &Dem, request: &StackRequest) -> Result<GeocodedBurst> {
        geocode_burst(
            &self.burst,
            &self.orbit,
            dem,
            &request.grid,
            request.phase_layers,
            self.ionosphere.as_ref(),
        )
    }
}

/// Process every date of `request`'s burst. Returns one entry per date,
/// oldest first. Dates are fetched one at a time, so scratch holds one
/// date's raw burst at once (removed after use unless `keep_raw`).
pub fn process_stack(client: &mut CdseClient, request: &StackRequest) -> Result<Vec<StackOutput>> {
    let query = BurstQuery {
        burst_id: request.burst_id,
        polarization: request.polarization.clone(),
        start: request.start,
        end: request.end,
    };
    let records = client.search_bursts(&query)?;
    if records.is_empty() {
        return Err(L1Error::NotFound(format!(
            "no {} bursts in the window",
            request.burst_id.opera()
        )));
    }
    std::fs::create_dir_all(&request.output_dir)?;
    let gim = request.ionosphere.then(GimClient::from_env).transpose()?;
    let mut dem: Option<Dem> = None;
    let mut outputs = Vec::with_capacity(records.len());
    for record in records {
        if let Some(path) = current_output(client, request, &record)? {
            outputs.push(StackOutput {
                sensing_start: record.azimuth_time,
                gim_product: recorded_gim_product(&path)?,
                path,
                written: false,
            });
            continue;
        }
        let acquisition = Acquisition::load(client, gim.as_ref(), record, &request.cache_dir)?;
        if dem.is_none() {
            let d = stack_dem(&acquisition)?;
            write_static_once(&acquisition, &d, request)?;
            dem = Some(d);
        }
        let Some(dem) = dem.as_ref() else {
            unreachable!("DEM initialised above")
        };
        let path = request
            .output_dir
            .join(output_name(request, &acquisition.burst));
        let geocoded = acquisition.geocode(dem, request)?;
        write_date(&path, &geocoded, &acquisition, request)?;
        let mut channels = vec![acquisition.burst.clone()];
        let mut raw = Vec::new();
        for polarization in &request.additional_polarizations {
            let (burst, safe) =
                write_polarization(client, request, &acquisition, polarization, dem, &path)?;
            channels.push(burst);
            raw.push(safe);
        }
        write_covariance(request, &channels, &acquisition.orbit, dem, &path)?;
        tracing::info!(file = %path.display(), orbit = %acquisition.orbit.orbit_type, "wrote CSLC");
        outputs.push(StackOutput {
            sensing_start: acquisition.burst.sensing_start,
            path,
            written: true,
            gim_product: acquisition.gim_product,
        });
        if !request.keep_raw {
            raw.push(acquisition.safe);
            for safe in &raw {
                remove_burst(safe)?;
            }
        }
    }
    Ok(outputs)
}

/// The existing output for `record`'s date when it is current: written with
/// a precise orbit, or with a restituted one while no POEORB covers it yet.
fn current_output(
    client: &CdseClient,
    request: &StackRequest,
    record: &BurstRecord,
) -> Result<Option<PathBuf>> {
    let day = record.azimuth_time.format("%Y%m%d").to_string();
    let prefix = format!("{}_{day}T", name_prefix(request.burst_id));
    let found = std::fs::read_dir(&request.output_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix))
        });
    let Some(path) = found else {
        return Ok(None);
    };
    let file = hdf5::File::open(&path)?;
    let complete = request
        .additional_polarizations
        .iter()
        .all(|pol| file.dataset(&format!("data/{pol}")).is_ok());
    if !complete || (request.backscatter_looks.is_some() && !file.link_exists(BACKSCATTER_GROUP)) {
        return Ok(None);
    }
    let orbit_type = file
        .dataset("metadata/orbit/orbit_type")?
        .read_scalar::<hdf5::types::FixedAscii<64>>()?;
    if orbit_type.as_str() == "POEORB" {
        return Ok(Some(path));
    }
    let margin = Duration::seconds(ORBIT_MARGIN_SECONDS);
    let best = client.search_orbit(
        record.mission(),
        record.azimuth_time - margin,
        record.azimuth_time + margin + Duration::seconds(4),
    )?;
    Ok((!best.is_precise()).then_some(path))
}

/// The GIM product named by an existing output's `tec_file`; `None` when the
/// file was written without the ionospheric delay.
fn recorded_gim_product(path: &Path) -> Result<Option<GimProduct>> {
    let file = hdf5::File::open(path)?;
    let Ok(tec_file) = file.dataset("metadata/processing_information/inputs/tec_file") else {
        return Ok(None);
    };
    let name = tec_file.read_scalar::<hdf5::types::FixedAscii<64>>()?;
    Ok(GimProduct::from_file_name(name.as_str()))
}

/// Geocode `polarization` of `acquisition`'s burst (same date, orbit, DEM
/// and ionosphere) and add it to the date's file at `path`. Returns the burst
/// and its raw folder.
fn write_polarization(
    client: &mut CdseClient,
    request: &StackRequest,
    acquisition: &Acquisition,
    polarization: &str,
    dem: &Dem,
    path: &Path,
) -> Result<(S1Burst, PathBuf)> {
    let time = acquisition.record.azimuth_time;
    let query = BurstQuery {
        burst_id: request.burst_id,
        polarization: polarization.to_string(),
        start: time - Duration::seconds(2),
        end: time + Duration::seconds(2),
    };
    let record = client
        .search_bursts(&query)?
        .into_iter()
        .next()
        .ok_or_else(|| {
            L1Error::NotFound(format!(
                "{polarization} burst of {} at {time}",
                request.burst_id.opera()
            ))
        })?;
    let cache = &request.cache_dir;
    let safe = client.download_burst(&record, &cache.join("bursts"))?;
    let iw2 = match record.swath_identifier.as_str() {
        "IW2" => None,
        _ => Some(client.download_iw2_annotation(&record, &cache.join("annotations"))?),
    };
    let burst = S1Burst::open(&safe, polarization, iw2.as_deref())?;
    let geocoded = geocode_burst(
        &burst,
        &acquisition.orbit,
        dem,
        &request.grid,
        false,
        acquisition.ionosphere.as_ref(),
    )?;
    write_cslc_polarization(path, &geocoded, &burst)?;
    tracing::info!(file = %path.display(), polarization, "added polarisation");
    Ok((burst, safe))
}

/// Add the terrain-corrected covariance of the date's `channels` to its file.
fn write_covariance(
    request: &StackRequest,
    channels: &[S1Burst],
    orbit: &Orbit,
    dem: &Dem,
    path: &Path,
) -> Result<()> {
    let Some(looks) = request.backscatter_looks else {
        return Ok(());
    };
    let grid = request.grid.decimated(looks);
    let covariance = sentinel1_backscatter(channels, orbit, dem, &grid)?
        .ok_or_else(|| L1Error::NotImaged(format!("{} on its grid", request.burst_id.opera())))?;
    let polarizations: Vec<String> = channels.iter().map(|c| c.polarization.clone()).collect();
    write_backscatter(path, &covariance, &polarizations, &grid)
}

/// Remove a downloaded burst's folder.
fn remove_burst(safe: &Path) -> Result<()> {
    if let Some(folder) = safe.parent().filter(|d| d.is_dir()) {
        std::fs::remove_dir_all(folder)?;
    }
    Ok(())
}

fn stack_dem(first: &Acquisition) -> Result<Dem> {
    let points: Vec<(f64, f64)> = first
        .burst
        .geolocation_grid()?
        .iter()
        .map(|p| (p.longitude, p.latitude))
        .collect();
    Dem::glo30(LonLatBounds::around(points, DEM_MARGIN_DEG)?)
}

fn name_prefix(id: BurstId) -> String {
    format!(
        "CSLC-S1_T{:03}-{:06}-{}",
        id.relative_orbit,
        id.burst,
        id.swath.as_str()
    )
}

/// Write the stack's static layers (LOS, layover/shadow) from its first
/// date, unless a static file for this burst is already there.
fn write_static_once(
    reference: &Acquisition,
    dem: &Dem,
    request: &StackRequest,
) -> Result<PathBuf> {
    let id = request.burst_id;
    let prefix = format!(
        "STATIC-S1_T{:03}-{:06}-{}_",
        id.relative_orbit,
        id.burst,
        id.swath.as_str()
    );
    let existing = std::fs::read_dir(&request.output_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix))
        });
    if let Some(found) = existing {
        return Ok(found);
    }
    let path = request.output_dir.join(format!(
        "{prefix}{}.h5",
        reference.burst.sensing_start.format("%Y%m%d")
    ));
    let layers = static_layers(
        &RadarGeometry::from_s1(&reference.burst),
        &reference.orbit,
        dem,
        &request.grid,
        reference.burst.radiometry.as_ref(),
    )?;
    let burst_id = id.opera();
    write_static(
        &path,
        &layers,
        &StaticIdentity {
            burst_id: &burst_id,
            pass_direction: &reference.burst.pass_direction,
            look: crate::geometry::LookSide::Right,
            zero_doppler_start: reference.burst.sensing_start,
            zero_doppler_end: reference.burst.sensing_stop(),
        },
    )?;
    tracing::info!(file = %path.display(), "wrote static layers");
    Ok(path)
}

fn output_name(request: &StackRequest, burst: &S1Burst) -> String {
    format!(
        "{}_{}_{}.h5",
        name_prefix(request.burst_id),
        burst.sensing_start.format("%Y%m%dT%H%M%SZ"),
        request.polarization
    )
}

fn write_date(
    path: &Path,
    geocoded: &GeocodedBurst,
    acquisition: &Acquisition,
    request: &StackRequest,
) -> Result<()> {
    let ties = acquisition.burst.geolocation_grid()?;
    let n = ties.len() as f64;
    let center = [
        ties.iter().map(|p| p.longitude).sum::<f64>() / n,
        ties.iter().map(|p| p.latitude).sum::<f64>() / n,
    ];
    let burst_id = request.burst_id.opera();
    write_cslc(
        path,
        geocoded,
        &acquisition.burst,
        &acquisition.orbit,
        &CslcProvenance {
            burst_id: &burst_id,
            track: request.burst_id.relative_orbit,
            l1_slc: &acquisition.record.parent_product_name,
            orbit_file: &acquisition.orbit_file,
            gim_file: acquisition.gim_file.as_deref(),
            center_lonlat: center,
        },
    )
}

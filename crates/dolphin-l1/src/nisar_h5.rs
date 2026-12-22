//! Write a geocoded NISAR date in the NISAR GSLC HDF5 layout.
//!
//! The phase-linking path reads NISAR grids at
//! `/science/LSAR/GSLC/grids/frequencyX/<POL>` with `xCoordinates`,
//! `yCoordinates`, `projection` (`epsg_code` attribute), `centerFrequency`,
//! `rangeBandwidth` and `mask` beside them, and the LOS cube under
//! `/science/LSAR/GSLC/metadata/radarGrid` (`losUnitVectorX/Y` on
//! `heightAboveEllipsoid` × y × x). Those are written with JPL's names, so
//! an in-house file drops into the existing NISAR readers (`input_type:
//! l1_nisar`). `identification/processingCenter` names this front end, which
//! is how the workflow tells it from a JPL GSLC.

use std::path::Path;

use chrono::{DateTime, Utc};
use hdf5::types::FixedAscii;
use ndarray::{Array2, Array3};

use crate::cf_grid::describe_grid;
use crate::cslc_h5::{put_f64, put_str, put_vec, time_string, DEM_SOURCE};
use crate::error::{product, Result};
use crate::nisar_geocode::{GeocodedBand, RadarOffset};
use crate::offsets::ShiftEstimate;
use crate::orbit::Orbit;
use crate::rslc::{Attitude, NisarFrame, Rslc};

/// `identification/processingCenter` of in-house files.
pub const PROCESSING_CENTER: &str = "Morton Analytics dolphinRust";

/// Ground-to-sensor LOS on a coarse grid at several heights.
pub struct LosCube {
    /// EPSG of the cube grid.
    pub epsg: u32,
    /// Node x coordinates (increasing).
    pub x: Vec<f64>,
    /// Node y coordinates (decreasing).
    pub y: Vec<f64>,
    /// Ellipsoidal heights (increasing).
    pub heights: Vec<f64>,
    /// East component `[height, y, x]`.
    pub east: Array3<f32>,
    /// North component `[height, y, x]`.
    pub north: Array3<f32>,
}

/// What went into one file.
pub struct NisarProvenance<'a> {
    /// Frames that contributed, in mosaic order (the first is the lead).
    pub frames: &'a [NisarFrame],
    /// Output granule id (file stem).
    pub granule_id: &'a str,
    /// RSLC granules that contributed, in mosaic order.
    pub granules: &'a [String],
    /// Imaging mode of the granules (`2005_DHDH_M`), when their names
    /// carry one.
    pub imaging_mode: Option<&'a str>,
    /// TEC ancillary used, when the ionosphere was applied.
    pub tec_file: Option<&'a str>,
    /// Zero-Doppler time of the last line of the last frame.
    pub zero_doppler_end: DateTime<Utc>,
    /// Orbit of the pass, on the lead RSLC's epoch.
    pub orbit: &'a Orbit,
    /// Attitude of the pass, on the lead RSLC's epoch.
    pub attitude: &'a Attitude,
    /// Residual coregistration against the stack's reference date, when
    /// one was estimated.
    pub coregistration: Option<&'a Coregistration>,
}

/// Residual coregistration of a date against the reference date.
#[derive(Debug, Clone)]
pub struct Coregistration {
    /// The reference file's `granuleId`.
    pub reference_granule: String,
    /// The estimate on the frequency-A grid ([`crate::offsets`]).
    pub estimate: ShiftEstimate,
    /// Offset folded into the sampling of every band (zero when the
    /// estimate gave no shift).
    pub offset: RadarOffset,
    /// Frequency-A line spacing (s) and slant-range spacing (m), to express
    /// the offset in frequency-A lines and samples.
    pub spacing: [f64; 2],
}

/// Frequency-A amplitude of a written CSLC-NISAR file.
pub struct ReferenceAmplitude {
    /// `identification/granuleId`.
    pub granule_id: String,
    /// `identification/zeroDopplerStartTime`.
    pub zero_doppler_start: String,
    /// `xCoordinates` of the frequency-A grid.
    pub x: Vec<f64>,
    /// `yCoordinates` of the frequency-A grid.
    pub y: Vec<f64>,
    /// `|z|` of the polarisation read, NaN where invalid.
    pub amplitude: Array2<f32>,
}

/// Read `polarization` of frequency A of a CSLC-NISAR file as amplitude.
///
/// # Errors
/// HDF5 failures or a file without that layer.
pub fn read_reference_amplitude(path: &Path, polarization: &str) -> Result<ReferenceAmplitude> {
    let file = hdf5::File::open(path)?;
    let text = |name: &str| -> Result<String> {
        Ok(file
            .dataset(&format!("/science/LSAR/identification/{name}"))?
            .read_scalar::<FixedAscii<64>>()?
            .as_str()
            .to_string())
    };
    let grid = file.group("/science/LSAR/GSLC/grids/frequencyA")?;
    let layer = grid
        .dataset(polarization)?
        .read_2d::<num_complex::Complex32>()?;
    Ok(ReferenceAmplitude {
        granule_id: text("granuleId")?,
        zero_doppler_start: text("zeroDopplerStartTime")?,
        x: grid.dataset("xCoordinates")?.read_raw::<f64>()?,
        y: grid.dataset("yCoordinates")?.read_raw::<f64>()?,
        amplitude: layer.mapv(num_complex::Complex32::norm),
    })
}

fn put_projection(group: &hdf5::Group, epsg: u32) -> Result<()> {
    let dataset = group.new_dataset::<i64>().create("projection")?;
    dataset.write_scalar(&i64::from(epsg))?;
    dataset
        .new_attr::<i64>()
        .create("epsg_code")?
        .write_scalar(&i64::from(epsg))?;
    Ok(())
}

fn put_strings(group: &hdf5::Group, name: &str, values: &[String]) -> Result<()> {
    let fixed = values
        .iter()
        .map(|v| FixedAscii::<256>::from_ascii(v.as_bytes()).map_err(product))
        .collect::<Result<Vec<_>>>()?;
    group
        .new_dataset_builder()
        .with_data(&ndarray::Array1::from(fixed))
        .create(name)?;
    Ok(())
}

fn put_with_units(group: &hdf5::Group, name: &str, values: &[f64], units: &str) -> Result<()> {
    put_vec(group, name, values)?;
    let text = FixedAscii::<64>::from_ascii(units.as_bytes()).map_err(product)?;
    group
        .dataset(name)?
        .new_attr::<FixedAscii<64>>()
        .create("units")?
        .write_scalar(&text)?;
    Ok(())
}

fn rows(values: &[[f64; 3]]) -> Result<Array2<f64>> {
    Array2::from_shape_vec(
        (values.len(), 3),
        values.iter().flat_map(|v| v.iter().copied()).collect(),
    )
    .map_err(product)
}

fn write_band(
    root: &hdf5::Group,
    geocoded: &GeocodedBand,
    rslc: &Rslc,
    frequency: char,
    polarizations: &[String],
) -> Result<()> {
    let band = rslc.band(frequency)?;
    let group = root.create_group(&format!("frequency{frequency}"))?;
    let (rows_n, cols_n) = geocoded.mask.dim();
    let chunk = (rows_n.min(512), cols_n.min(512));
    for (pol, layer) in polarizations.iter().zip(&geocoded.layers) {
        group
            .new_dataset::<num_complex::Complex32>()
            .shape((rows_n, cols_n))
            .chunk(chunk)
            .deflate(4)
            .create(pol.as_str())?
            .write(layer)?;
    }
    group
        .new_dataset::<u8>()
        .shape((rows_n, cols_n))
        .chunk(chunk)
        .deflate(4)
        .create("mask")?
        .write(&geocoded.mask)?;
    put_vec(&group, "xCoordinates", &geocoded.grid.x_coordinates())?;
    put_vec(&group, "yCoordinates", &geocoded.grid.y_coordinates())?;
    put_f64(&group, "xCoordinateSpacing", geocoded.grid.dx)?;
    put_f64(&group, "yCoordinateSpacing", geocoded.grid.dy)?;
    put_projection(&group, geocoded.grid.epsg)?;
    describe_grid(&group, geocoded.grid.epsg, "xCoordinates", "yCoordinates")?;
    put_f64(&group, "centerFrequency", band.center_frequency)?;
    put_f64(&group, "rangeBandwidth", band.range_bandwidth)?;
    put_f64(&group, "slantRangeSpacing", band.range_spacing)?;
    put_f64(&group, "zeroDopplerTimeSpacing", rslc.line_spacing)?;
    put_strings(&group, "listOfPolarizations", polarizations)
}

fn write_identification(
    lsar: &hdf5::Group,
    rslc: &Rslc,
    provenance: &NisarProvenance,
    frequencies: &[String],
) -> Result<()> {
    let lead = provenance
        .frames
        .first()
        .ok_or_else(|| product("no contributing frame"))?;
    let ident = lsar.create_group("identification")?;
    put_str(&ident, "granuleId", provenance.granule_id)?;
    put_str(&ident, "productType", "GSLC")?;
    put_str(&ident, "processingCenter", PROCESSING_CENTER)?;
    put_str(&ident, "missionId", "NISAR")?;
    put_str(&ident, "isGeocoded", "True")?;
    put_str(&ident, "lookDirection", &format!("{:?}", rslc.look_side))?;
    put_str(&ident, "orbitPassDirection", &rslc.pass_direction)?;
    put_str(
        &ident,
        "zeroDopplerStartTime",
        &time_string(rslc.sensing_start()),
    )?;
    put_str(
        &ident,
        "zeroDopplerEndTime",
        &time_string(provenance.zero_doppler_end),
    )?;
    for (name, value) in [
        ("absoluteOrbitNumber", rslc.absolute_orbit),
        ("trackNumber", lead.track),
        ("frameNumber", lead.frame),
    ] {
        ident
            .new_dataset::<u32>()
            .create(name)?
            .write_scalar(&value)?;
    }
    put_strings(&ident, "listOfFrequencies", frequencies)
}

fn write_orbit_attitude(
    metadata: &hdf5::Group,
    rslc: &Rslc,
    provenance: &NisarProvenance,
) -> Result<()> {
    let (pass_orbit, pass_attitude) = (provenance.orbit, provenance.attitude);
    let units = format!("seconds since {}", rslc.epoch.format("%Y-%m-%dT%H:%M:%S"));
    let orbit = metadata.create_group("orbit")?;
    put_with_units(&orbit, "time", &pass_orbit.times, &units)?;
    orbit
        .new_dataset_builder()
        .with_data(&rows(&pass_orbit.positions)?)
        .create("position")?;
    orbit
        .new_dataset_builder()
        .with_data(&rows(&pass_orbit.velocities)?)
        .create("velocity")?;
    put_str(&orbit, "orbitType", &pass_orbit.orbit_type)?;
    let attitude = metadata.create_group("attitude")?;
    put_with_units(&attitude, "time", &pass_attitude.times, &units)?;
    let quaternions = Array2::from_shape_vec(
        (pass_attitude.quaternions.len(), 4),
        pass_attitude
            .quaternions
            .iter()
            .flat_map(|q| q.iter().copied())
            .collect(),
    )
    .map_err(product)?;
    attitude
        .new_dataset_builder()
        .with_data(&quaternions)
        .create("quaternions")?;
    Ok(())
}

fn write_cube(metadata: &hdf5::Group, cube: &LosCube) -> Result<()> {
    let group = metadata.create_group("radarGrid")?;
    for (name, layer) in [
        ("losUnitVectorX", &cube.east),
        ("losUnitVectorY", &cube.north),
    ] {
        group.new_dataset_builder().with_data(layer).create(name)?;
    }
    put_vec(&group, "xCoordinates", &cube.x)?;
    put_vec(&group, "yCoordinates", &cube.y)?;
    put_vec(&group, "heightAboveEllipsoid", &cube.heights)?;
    put_projection(&group, cube.epsg)
}

fn write_processing(metadata: &hdf5::Group, provenance: &NisarProvenance) -> Result<()> {
    let processing = metadata.create_group("processingInformation")?;
    let inputs = processing.create_group("inputs")?;
    put_strings(&inputs, "l1SlcGranules", provenance.granules)?;
    if let Some(mode) = provenance.imaging_mode {
        put_str(&inputs, "l1SlcImagingMode", mode)?;
    }
    put_str(&inputs, "demSource", DEM_SOURCE)?;
    if let Some(tec) = provenance.tec_file {
        put_strings(&inputs, "tecFiles", &[tec.to_string()])?;
    }
    let parameters = processing.create_group("parameters")?;
    let flag = |b: bool| if b { "True" } else { "False" };
    let ionosphere = provenance.tec_file.is_some();
    if let Some(coregistration) = provenance.coregistration {
        write_coregistration(&processing, coregistration)?;
    }
    for (name, applied) in [
        ("rangeIonosphericGeolocationCorrectionApplied", ionosphere),
        ("azimuthIonosphericGeolocationCorrectionApplied", ionosphere),
        ("solidEarthTidesGeolocationCorrectionApplied", true),
        ("dryTroposphericGeolocationCorrectionApplied", true),
        ("wetTroposphericGeolocationCorrectionApplied", false),
        ("ellipsoidalFlatteningApplied", true),
        ("topographicFlatteningApplied", true),
    ] {
        put_str(&parameters, name, flag(applied))?;
    }
    Ok(())
}

/// `processingInformation/coregistration`: the reference, the chip counts,
/// the estimated frequency-A grid shift (rows, columns; absent when too few
/// chips) and the radar offset folded into the sampling.
fn write_coregistration(processing: &hdf5::Group, record: &Coregistration) -> Result<()> {
    let group = processing.create_group("coregistration")?;
    put_str(&group, "referenceGranule", &record.reference_granule)?;
    for (name, count) in [
        ("chipsUsed", record.estimate.chips_used),
        ("chipsRejected", record.estimate.chips_rejected),
    ] {
        group
            .new_dataset::<u64>()
            .create(name)?
            .write_scalar(&(count as u64))?;
    }
    if let Some([rows, cols]) = record.estimate.shift {
        put_f64(&group, "gridShiftRows", rows)?;
        put_f64(&group, "gridShiftColumns", cols)?;
    }
    let [line_spacing, range_spacing] = record.spacing;
    put_f64(&group, "azimuthTimeOffset", record.offset.azimuth_time)?;
    put_f64(&group, "slantRangeOffset", record.offset.slant_range)?;
    put_f64(
        &group,
        "lineOffsetFrequencyA",
        record.offset.azimuth_time / line_spacing,
    )?;
    put_f64(
        &group,
        "sampleOffsetFrequencyA",
        record.offset.slant_range / range_spacing,
    )?;
    put_str(
        &group,
        "applied",
        if record.estimate.shift.is_some() {
            "True"
        } else {
            "False"
        },
    )
}

/// Write one date: `bands` pairs each geocoded band with its frequency and
/// polarisations;
/// `rslc` is the lead frame, whose band parameters every frame shares.
///
/// # Errors
/// HDF5 failures.
pub fn write_nisar(
    path: &Path,
    rslc: &Rslc,
    bands: &[(char, Vec<String>, GeocodedBand)],
    cube: &LosCube,
    provenance: &NisarProvenance,
) -> Result<()> {
    let file = hdf5::File::create(path)?;
    let frequencies: Vec<String> = bands.iter().map(|(f, _, _)| f.to_string()).collect();
    let lsar = file.create_group("science")?.create_group("LSAR")?;
    write_identification(&lsar, rslc, provenance, &frequencies)?;
    let product = lsar.create_group("GSLC")?;
    let grids = product.create_group("grids")?;
    for (frequency, polarizations, geocoded) in bands {
        write_band(&grids, geocoded, rslc, *frequency, polarizations)?;
    }
    let metadata = product.create_group("metadata")?;
    write_orbit_attitude(&metadata, rslc, provenance)?;
    write_cube(&metadata, cube)?;
    write_processing(&metadata, provenance)
}

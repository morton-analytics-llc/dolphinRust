//! Terrain-corrected covariance beside the SLCs of a date's file, in the
//! layout of a NISAR GCOV grid group (`HHHH`, `HHHV`, .., `numberOfLooks`,
//! `rtcGammaToSigmaFactor`, `listOfPolarizations`).

use std::path::Path;

use dolphin_core::BACKSCATTER_GROUP;
use ndarray::Array2;

use crate::cf_grid::describe_grid;
use crate::covariance::Covariance;
use crate::cslc_h5::put_vec;
use crate::error::Result;
use crate::grid::GeoGrid;
use crate::nisar_h5::{put_projection, put_strings};

/// Whether the file at `path` already has its covariance.
///
/// # Errors
/// An unreadable file.
pub fn has_backscatter(path: &Path) -> Result<bool> {
    Ok(hdf5::File::open(path)?.link_exists(BACKSCATTER_GROUP))
}

/// Add `covariance` of `polarizations` on `grid` to the file at `path`.
///
/// # Errors
/// HDF5 failures, or a file that already has it.
pub fn write_backscatter(
    path: &Path,
    covariance: &Covariance,
    polarizations: &[String],
    grid: &GeoGrid,
) -> Result<()> {
    let group = hdf5::File::open_rw(path)?.create_group(BACKSCATTER_GROUP)?;
    for (pol, layer) in polarizations.iter().zip(&covariance.power) {
        put_layer(&group, &format!("{pol}{pol}"), layer)?;
    }
    let pairs = polarizations.iter().enumerate().flat_map(|(i, a)| {
        polarizations[i + 1..]
            .iter()
            .map(move |b| format!("{a}{b}"))
    });
    for (name, layer) in pairs.zip(&covariance.cross) {
        put_layer(&group, &name, layer)?;
    }
    put_layer(&group, "numberOfLooks", &covariance.looks)?;
    put_layer(&group, "rtcGammaToSigmaFactor", &covariance.gamma_to_sigma)?;
    put_vec(&group, "xCoordinates", &grid.x_coordinates())?;
    put_vec(&group, "yCoordinates", &grid.y_coordinates())?;
    put_projection(&group, grid.epsg)?;
    put_strings(&group, "listOfPolarizations", polarizations)?;
    describe_grid(&group, grid.epsg, "xCoordinates", "yCoordinates")
}

fn put_layer<T: hdf5::H5Type>(group: &hdf5::Group, name: &str, layer: &Array2<T>) -> Result<()> {
    let (rows, cols) = layer.dim();
    group
        .new_dataset::<T>()
        .shape((rows, cols))
        .chunk((rows.min(512), cols.min(512)))
        .deflate(4)
        .create(name)?
        .write(layer)?;
    Ok(())
}

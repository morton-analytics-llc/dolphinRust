//! CF-1.8 grid mapping and HDF5 dimension scales for a geocoded grid group.
//!
//! OPERA CSLC-S1 and NISAR GSLC products describe their grid the same way: the
//! `projection` dataset is a CF grid-mapping variable (`grid_mapping_name`,
//! `spatial_ref`/`crs_wkt` WKT, `epsg_code`), every raster names it in its
//! `grid_mapping` attribute, and the x/y coordinate vectors are HDF5 dimension
//! scales attached to the raster axes. GDAL's netCDF driver, xarray and MintPy
//! read the CRS and geotransform from exactly these, so without them a file
//! opens with no CRS. Metadata only: pixel values are unchanged.
//!
//! The dimension-scale attributes (`CLASS`, `NAME`, `DIMENSION_LIST`,
//! `REFERENCE_LIST`) follow the HDF5 high-level `H5DS` layout and are written
//! with the core library's object references, so no `hdf5_hl` link is needed.

use gdal::spatial_ref::SpatialRef;
use hdf5::types::{VarLenArray, VarLenAscii};
use hdf5::{ObjectReference, ObjectReference1};

use crate::error::{product, Result};

/// One `REFERENCE_LIST` entry: a dataset this scale is attached to, and the
/// axis. Member names and types are the ones `H5DS` reads.
#[derive(hdf5::H5Type, Clone, Copy)]
#[repr(C)]
struct DimensionReference {
    dataset: ObjectReference1,
    dimension: u32,
}

/// Describe the grid of `group`: `projection` (an existing scalar dataset
/// holding `epsg`) becomes the grid-mapping variable, `x_name`/`y_name`
/// become dimension scales, and every 2-D dataset shaped `(len(y), len(x))`
/// gets `grid_mapping` and the scales on its axes. Safe to call again after a
/// raster is added: attachments are rewritten from the group's current
/// contents.
///
/// # Errors
/// HDF5 failures, or an `epsg` GDAL cannot resolve.
pub(crate) fn describe_grid(
    group: &hdf5::Group,
    epsg: u32,
    x_name: &str,
    y_name: &str,
) -> Result<()> {
    let srs = SpatialRef::from_epsg(epsg)?;
    write_grid_mapping(&group.dataset("projection")?, &srs, epsg)?;
    let x = group.dataset(x_name)?;
    let y = group.dataset(y_name)?;
    let (x_axis, y_axis) = match srs.is_geographic() {
        true => (("longitude", "degrees_east"), ("latitude", "degrees_north")),
        false => (
            ("projection_x_coordinate", "m"),
            ("projection_y_coordinate", "m"),
        ),
    };
    write_coordinate(&x, x_name, x_axis, "x coordinate of the pixel centre")?;
    write_coordinate(&y, y_name, y_axis, "y coordinate of the pixel centre")?;
    let shape = vec![y.size(), x.size()];
    let mut rasters = Vec::new();
    for name in group.member_names()? {
        let Ok(dataset) = group.dataset(&name) else {
            continue;
        };
        if dataset.shape() == shape {
            put_text(&dataset, "grid_mapping", "projection")?;
            put_dimension_list(group, &dataset, y_name, x_name)?;
            rasters.push(name);
        }
    }
    put_reference_list(group, &y, &rasters, 0)?;
    put_reference_list(group, &x, &rasters, 1)
}

fn write_grid_mapping(projection: &hdf5::Dataset, srs: &SpatialRef, epsg: u32) -> Result<()> {
    let wkt = srs.to_wkt()?;
    let mapping = match srs.is_geographic() {
        true => "latitude_longitude".to_owned(),
        false => srs
            .get_attr_value("PROJECTION", 0)?
            .ok_or_else(|| product(format!("EPSG:{epsg} has no projection method")))?
            .to_ascii_lowercase(),
    };
    replace_attr(projection, "epsg_code")?;
    projection
        .new_attr::<i64>()
        .create("epsg_code")?
        .write_scalar(&i64::from(epsg))?;
    put_text(projection, "grid_mapping_name", &mapping)?;
    put_text(projection, "spatial_ref", &wkt)?;
    put_text(projection, "crs_wkt", &wkt)
}

fn write_coordinate(
    dataset: &hdf5::Dataset,
    name: &str,
    (standard_name, units): (&str, &str),
    long_name: &str,
) -> Result<()> {
    put_text(dataset, "standard_name", standard_name)?;
    put_text(dataset, "units", units)?;
    put_text(dataset, "long_name", long_name)?;
    put_fixed(dataset, "CLASS", "DIMENSION_SCALE")?;
    put_fixed(dataset, "NAME", name)
}

fn put_dimension_list(
    group: &hdf5::Group,
    dataset: &hdf5::Dataset,
    y_name: &str,
    x_name: &str,
) -> Result<()> {
    let axes = [y_name, x_name]
        .iter()
        .map(|name| {
            Ok(VarLenArray::from_slice(&[ObjectReference1::create(
                group, name,
            )?]))
        })
        .collect::<Result<Vec<_>>>()?;
    replace_attr(dataset, "DIMENSION_LIST")?;
    dataset
        .new_attr::<VarLenArray<ObjectReference1>>()
        .shape(axes.len())
        .create("DIMENSION_LIST")?
        .write(&axes)?;
    Ok(())
}

fn put_reference_list(
    group: &hdf5::Group,
    scale: &hdf5::Dataset,
    rasters: &[String],
    dimension: u32,
) -> Result<()> {
    let entries = rasters
        .iter()
        .map(|name| {
            Ok(DimensionReference {
                dataset: ObjectReference1::create(group, name)?,
                dimension,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    replace_attr(scale, "REFERENCE_LIST")?;
    scale
        .new_attr::<DimensionReference>()
        .shape(entries.len())
        .create("REFERENCE_LIST")?
        .write(&entries)?;
    Ok(())
}

/// Variable-length ASCII attribute (read as a string by netCDF, GDAL, h5py).
fn put_text(location: &hdf5::Location, name: &str, value: &str) -> Result<()> {
    let text = VarLenAscii::from_ascii(value).map_err(product)?;
    replace_attr(location, name)?;
    location
        .new_attr::<VarLenAscii>()
        .create(name)?
        .write_scalar(&text)?;
    Ok(())
}

/// Exact-length, NUL-terminated ASCII scalar attribute, the string type
/// `H5DS` writes `CLASS` and `NAME` with; netCDF does not recognise a
/// dimension scale whose `CLASS` is NUL-padded, and the high-level crate only
/// writes NUL-padded fixed strings. Runs under the crate's library lock.
fn put_fixed(location: &hdf5::Location, name: &str, value: &str) -> Result<()> {
    use hdf5_sys::{h5a, h5p::H5P_DEFAULT, h5s, h5t};
    let attribute = std::ffi::CString::new(name).map_err(product)?;
    let bytes = std::ffi::CString::new(value).map_err(product)?;
    let bytes = bytes.as_bytes_with_nul();
    replace_attr(location, name)?;
    // A failed create returns a negative id, which every later call rejects,
    // so checking each status catches it.
    let failed = hdf5::sync::sync(|| unsafe {
        let string = h5t::H5Tcopy(*h5t::H5T_C_S1);
        let space = h5s::H5Screate(h5s::H5S_class_t::H5S_SCALAR);
        let typed = [
            h5t::H5Tset_size(string, bytes.len()),
            h5t::H5Tset_strpad(string, h5t::H5T_str_t::H5T_STR_NULLTERM),
        ];
        let attr = h5a::H5Acreate2(
            location.id(),
            attribute.as_ptr(),
            string,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
        );
        let written = [
            h5a::H5Awrite(attr, string, bytes.as_ptr().cast()),
            h5a::H5Aclose(attr),
        ];
        let closed = [h5s::H5Sclose(space), h5t::H5Tclose(string)];
        typed
            .into_iter()
            .chain(written)
            .chain(closed)
            .any(|status| status < 0)
    });
    match failed {
        true => Err(product(format!(
            "writing attribute {name}={value:?} failed"
        ))),
        false => Ok(()),
    }
}

fn replace_attr(location: &hdf5::Location, name: &str) -> Result<()> {
    if location
        .attr_names()?
        .iter()
        .any(|existing| existing == name)
    {
        location.delete_attr(name)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdal::Dataset;
    use ndarray::{Array1, Array2};

    /// The CSLC `/data` layout as `write_cslc` leaves it before `describe_grid`.
    fn write_layer(data: &hdf5::Group, name: &str, rows: usize, cols: usize) {
        data.new_dataset_builder()
            .with_data(&Array2::from_elem(
                (rows, cols),
                num_complex::Complex32::new(1.0, 0.5),
            ))
            .create(name)
            .unwrap();
    }

    /// A real-valued layer on the grid, as the static layers write.
    fn write_real_layer(data: &hdf5::Group, name: &str, rows: usize, cols: usize) {
        data.new_dataset_builder()
            .with_data(&Array2::from_elem((rows, cols), 0.25_f32))
            .create(name)
            .unwrap();
    }

    /// Whether this GDAL's netCDF driver lists a complex64 HDF5 dataset as a
    /// variable at all. netCDF-C reads HDF5 complex compounds from 4.9.3 on;
    /// older builds (Ubuntu 24.04 ships 4.9.2) hide them, whatever metadata
    /// the file carries. GDAL's HDF5 driver does not georeference them either.
    fn netcdf_lists_complex_layers(dir: &std::path::Path) -> bool {
        let probe = dir.join("complex_probe.h5");
        {
            let file = hdf5::File::create(&probe).unwrap();
            write_layer(&file.create_group("data").unwrap(), "VV", 2, 2);
        }
        Dataset::open(format!("NETCDF:\"{}\":/data/VV", probe.display())).is_ok()
    }

    fn opened_with_gdal(path: &std::path::Path, layer: &str) -> (u32, [f64; 6]) {
        let dataset =
            Dataset::open(format!("NETCDF:\"{}\":/data/{layer}", path.display())).unwrap();
        let epsg = dataset.spatial_ref().unwrap().auth_code().unwrap();
        (
            u32::try_from(epsg).unwrap(),
            dataset.geo_transform().unwrap(),
        )
    }

    /// #296: after `describe_grid`, GDAL's netCDF driver reads EPSG:32611 and
    /// the pixel-corner geotransform from a real-valued layer on the grid and,
    /// where netCDF-C reads complex compounds, from the first polarisation and
    /// one added afterwards; the grid-mapping and coordinate attributes are
    /// the CF ones OPERA writes.
    #[test]
    fn gdal_reads_the_crs_and_geotransform_of_a_described_grid() {
        let dir = std::env::temp_dir().join(format!("dolphin-cf-grid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cslc.h5");
        let (rows, cols, dx) = (6, 8, 30.0);
        let (x0, y0) = (700_000.0, 5_200_000.0);
        {
            let file = hdf5::File::create(&path).unwrap();
            let data = file.create_group("data").unwrap();
            write_layer(&data, "VV", rows, cols);
            let x = Array1::from_shape_fn(cols, |j| x0 + dx / 2.0 + dx * j as f64);
            let y = Array1::from_shape_fn(rows, |i| y0 - dx / 2.0 - dx * i as f64);
            data.new_dataset_builder()
                .with_data(&x)
                .create("x_coordinates")
                .unwrap();
            data.new_dataset_builder()
                .with_data(&y)
                .create("y_coordinates")
                .unwrap();
            data.new_dataset::<i32>()
                .create("projection")
                .unwrap()
                .write_scalar(&32611)
                .unwrap();
            write_real_layer(&data, "los_east", rows, cols);
            describe_grid(&data, 32611, "x_coordinates", "y_coordinates").unwrap();
            write_layer(&data, "VH", rows, cols);
            describe_grid(&data, 32611, "x_coordinates", "y_coordinates").unwrap();

            let projection = data.dataset("projection").unwrap();
            let text = |location: &hdf5::Location, name: &str| {
                location
                    .attr(name)
                    .unwrap()
                    .read_scalar::<VarLenAscii>()
                    .unwrap()
                    .to_string()
            };
            assert_eq!(
                text(&projection, "grid_mapping_name"),
                "transverse_mercator"
            );
            assert!(text(&projection, "crs_wkt").contains("UTM zone 11N"));
            assert_eq!(
                text(&projection, "spatial_ref"),
                text(&projection, "crs_wkt")
            );
            let epsg_code: i64 = projection.attr("epsg_code").unwrap().read_scalar().unwrap();
            assert_eq!(epsg_code, 32611);
            let x = data.dataset("x_coordinates").unwrap();
            assert_eq!(text(&x, "standard_name"), "projection_x_coordinate");
            assert_eq!(text(&x, "units"), "m");
            for layer in ["VV", "VH", "los_east"] {
                assert_eq!(
                    text(&data.dataset(layer).unwrap(), "grid_mapping"),
                    "projection",
                    "{layer}"
                );
            }
        }
        let mut layers = vec!["los_east"];
        if netcdf_lists_complex_layers(&dir) {
            layers.extend(["VV", "VH"]);
        } else {
            eprintln!("netCDF-C before 4.9.3: complex layers checked by attribute only");
        }
        for layer in layers {
            let (epsg, transform) = opened_with_gdal(&path, layer);
            assert_eq!(epsg, 32611, "{layer}");
            assert_eq!(transform, [x0, dx, 0.0, y0, 0.0, -dx], "{layer}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

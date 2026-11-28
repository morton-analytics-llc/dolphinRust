//! Apply [`remove_nonlinear_ramp`] to a GroundPulse validation export (per-date
//! `displacement_NNN.tif` relative to acquisition 0, plus `temporal_coherence.tif`)
//! and write the corrected per-date rasters, so a scorer can judge the engine's own
//! ramp removal against GNSS without rerunning the stack.
//!
//! The fit mask is the workflow's: finite on every date and temporal coherence at
//! least 0.7.
//!
//!     cargo run --release -p dolphin-corrections --example ramp_export -- \
//!         <export_dir> <out_dir> <day,day,...>
use std::path::PathBuf;

use dolphin_corrections::ramp::remove_nonlinear_ramp;
use dolphin_io::{read_raster, write_raster};
use ndarray::{Array3, Axis};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, export, out, days] = args.as_slice() else {
        return Err("usage: ramp_export <export_dir> <out_dir> <day,day,...>".into());
    };
    let (export, out) = (PathBuf::from(export), PathBuf::from(out));
    let days: Vec<f64> = days.split(',').map(str::parse).collect::<Result<_, _>>()?;
    let coherence = read_raster::<f64>(&export.join("temporal_coherence.tif"))?;
    let bands = (1..days.len())
        .map(|k| read_raster::<f64>(&export.join(format!("displacement_{k:03}.tif"))))
        .collect::<Result<Vec<_>, _>>()?;
    let (rows, cols) = bands[0].data.dim();
    let mut disp = Array3::<f64>::zeros((bands.len(), rows, cols));
    for (k, band) in bands.iter().enumerate() {
        disp.index_axis_mut(Axis(0), k).assign(&band.data);
    }
    let finite = disp.map_axis(Axis(0), |series| series.iter().all(|v| v.is_finite()));
    let fit = ndarray::Zip::from(&finite)
        .and(&coherence.data)
        .map_collect(|&ok, &c| ok && c >= 0.7);
    let coefficients = remove_nonlinear_ramp(&mut disp, &days, fit.view())?;
    std::fs::create_dir_all(&out)?;
    for (k, layer) in disp.axis_iter(Axis(0)).enumerate() {
        let layer = layer.mapv(|v| v as f32);
        write_raster(
            &out.join(format!("displacement_{:03}.tif", k + 1)),
            layer.view(),
            bands[k].geotransform,
            bands[k].epsg,
            None,
        )?;
    }
    println!(
        "fit_pixels {} dates {} max_abs_gradient_per_px {:.3e}",
        fit.iter().filter(|v| **v).count(),
        days.len(),
        coefficients
            .rows()
            .into_iter()
            .map(|c| c[1].abs().max(c[2].abs()))
            .fold(0.0, f64::max)
    );
    Ok(())
}

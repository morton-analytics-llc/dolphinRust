"""The NISAR InSAR chain: ISCE3's `nisar.workflows.insar` and dolphin-l1 on the
same pair of RSLC files (`nisar_window.py`) and DEM.

    nisar_insar.py dem       --work DIR
    nisar_insar.py reference --work DIR [--steps STEP ...]
    nisar_insar.py grids     --work DIR
    nisar_insar.py compare   --work DIR --ours DIR

DIR holds reference.h5 and secondary.h5. Every setting is the workflow's default;
only the products, the output posting and the thread count are chosen here.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
BUCKET = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com"
STEPS = ["bandpass_insar", "rdr2geo", "geo2rdr", "prepare_insar_hdf5", "coarse_resample",
         "dense_offsets", "offsets_product", "rubbersheet", "fine_resample", "crossmul",
         "filter_interferogram", "unwrap", "ionosphere", "geocode", "troposphere",
         "solid_earth_tides", "baseline"]


def dem(args):
    """Copernicus GLO-30 around the scene, moved from EGM2008 to the ellipsoid."""
    import h5py
    from osgeo import ogr, osr

    work = Path(args.work)
    with h5py.File(work / "reference.h5") as f:
        outline = f["science/LSAR/identification/boundingPolygon"][()].decode()
    west, east, south, north = ogr.CreateGeometryFromWkt(outline).GetEnvelope()
    west, south, east, north = west - 0.1, south - 0.1, east + 0.1, north + 0.1
    tiles = []
    for lat in range(int(np.floor(south)), int(np.floor(north)) + 1):
        for lon in range(int(np.floor(west)), int(np.floor(east)) + 1):
            name = (f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
                    f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM")
            tiles.append(f"{BUCKET}/{name}/{name}.tif")
    osr.SetPROJEnableNetwork(True)
    mosaic = gdal.BuildVRT("", tiles)
    gdal.Warp(str(work / "dem.tif"), mosaic, srcSRS="EPSG:4326+3855", dstSRS="EPSG:4979",
              outputBounds=(west, south, east, north), xRes=1 / 3600, yRes=1 / 3600,
              resampleAlg="bilinear", outputType=gdal.GDT_Float32)
    gdal.Translate(str(work / "dem4326.tif"), str(work / "dem.tif"), outputSRS="EPSG:4326")
    (work / "dem4326.tif").replace(work / "dem.tif")
    print(gdal.Info(str(work / "dem.tif"), computeMinMax=True).split("Band 1")[1])


def configuration(work):
    import h5py
    from osgeo import ogr

    with h5py.File(work / "reference.h5") as f:
        outline = f["science/LSAR/identification/boundingPolygon"][()].decode()
    centre = ogr.CreateGeometryFromWkt(outline).Centroid()
    utm = (32600 if centre.GetY() > 0 else 32700) + int((centre.GetX() + 180) // 6) + 1
    text = f"""
runconfig:
  name: nisar_window
  groups:
    pge_name_group: {{pge_name: INSAR_L_PGE}}
    input_file_group:
      reference_rslc_file: {work}/reference.h5
      secondary_rslc_file: {work}/secondary.h5
    dynamic_ancillary_file_group: {{dem_file: {work}/dem.tif}}
    product_path_group:
      product_path: {work}/nasa
      scratch_path: {work}/nasa/scratch
      sas_output_file: {work}/nasa/product.h5
    primary_executable: {{product_type: RIFG_RUNW_GUNW}}
    debug_level_group: {{debug_switch: false}}
    processing:
      input_subset:
        list_of_frequencies: {{A: [HH]}}
      geocode:
        output_epsg: {utm}
        top_left: {{y_abs: , x_abs: }}
        bottom_right: {{y_abs: , x_abs: }}
        output_posting:
          A: {{x_posting: 80, y_posting: 80}}
      radar_grid_cubes:
        top_left: {{y_abs: , x_abs: }}
        bottom_right: {{y_abs: , x_abs: }}
        output_posting: {{x_posting: 500, y_posting: 500}}
"""
    path = work / "insar.yaml"
    path.write_text(text)
    return path


def reference(args):
    import sys
    import time
    import types

    # The workflow imports these at the top; its defaults use none (an alternative unwrapper, weather models).
    for unused in ("whirlwind", "pyaps3", "pygrib"):
        sys.modules.setdefault(unused, types.ModuleType(unused))
    from nisar.workflows import h5_prep, insar
    from nisar.workflows.insar_runconfig import InsarRunConfig

    work = Path(args.work).resolve()
    (work / "nasa/scratch").mkdir(parents=True, exist_ok=True)
    chosen = argparse.Namespace(run_config_path=str(configuration(work)), log_file=False, restart=True)
    config = InsarRunConfig(chosen).cfg
    _, outputs = h5_prep.get_products_and_paths(config)
    for step in args.steps or STEPS:
        started = time.time()
        insar.run(config, outputs, {name: name == step for name in STEPS})
        print(f"## {step} {time.time() - started:.1f} s", flush=True)


def product(work, name):
    return next((Path(work) / "nasa").rglob(f"*{name}*.h5"))


def grids(args):
    """The output grids of the reference product's unwrapped and wrapped layers."""
    import h5py

    found = []
    with h5py.File(product(args.work, "GUNW")) as f:
        for name in ("unwrappedInterferogram", "wrappedInterferogram"):
            group = f[f"science/LSAR/GUNW/grids/frequencyA/{name}"]
            x, y = group["xCoordinates"][()], group["yCoordinates"][()]
            epsg = int(np.asarray(group["projection"][()]).item())
            found.append([epsg, x[0], y[0], x[1] - x[0], y[1] - y[0], len(x), len(y)])
    (Path(args.work) / "grids.json").write_text(json.dumps(found))
    print(found)


def read(path, band=1):
    dataset = gdal.Open(str(path))
    return dataset.GetRasterBand(band).ReadAsArray()


def spread(values):
    a = np.abs(values)
    return {n: float(np.percentile(a, p)) for n, p in (("p50", 50), ("p99", 99), ("p99.9", 99.9), ("max", 100))}


def compare(args):
    import h5py

    ours, scratch = Path(args.ours), Path(args.work) / "nasa/scratch"
    result = {}

    def note(name, a, b, valid=None):
        both = np.isfinite(a) & np.isfinite(b)
        if valid is not None:
            both &= valid
        result[name] = {"compared": int(both.sum()), "of": int(both.size), **spread(a[both] - b[both])}

    for axis, name in (("azimuth", "azimuth.off"), ("range", "range.off")):
        for ours_name, folder in (("geometric", "geo2rdr/freqA"), ("refined", "rubbersheet_offsets/freqA/HH")):
            theirs = read(scratch / folder / name)
            theirs = np.where(theirs == -1e6, np.nan, theirs)
            mine = np.fromfile(ours / f"{ours_name}_{axis}.f64").reshape(theirs.shape)
            note(f"{ours_name} {axis} (px)", mine, theirs)
        band = 1 if axis == "azimuth" else 2
        theirs = read(scratch / "dense_offsets/freqA/HH/dense_offsets", band)
        mine = np.fromfile(ours / f"matched_{axis}.f32", np.float32).reshape(theirs.shape)
        note(f"matched {axis} (px)", mine, theirs)
    theirs = read(scratch / "fine_resample_slc/freqA/HH/coregistered_secondary.slc")
    mine = np.fromfile(ours / "secondary.c64", np.complex64).reshape(theirs.shape)
    scale = np.sqrt(np.mean(np.abs(theirs) ** 2))
    note("resampled secondary (relative)", mine / scale, theirs / scale)
    with h5py.File(product(args.work, "RIFG")) as f:
        group = f["science/LSAR/RIFG/swaths/frequencyA/interferogram/HH"]
        wrapped, coherence = group["wrappedInterferogram"][()], group["coherenceMagnitude"][()]
    mine = np.fromfile(ours / "wrapped.c64", np.complex64).reshape(wrapped.shape)
    strong = np.abs(wrapped) > 0
    result["wrapped phase (rad)"] = spread(np.angle(mine[strong] * wrapped[strong].conj()))
    note("coherence", np.fromfile(ours / "coherence.f32", np.float32).reshape(coherence.shape), coherence)


    def unwrapped(name, folder, group, prefix):
        with h5py.File(product(args.work, name)) as f:
            layers = f[f"science/LSAR/{name}/{group}/HH"]
            theirs, labels = layers["unwrappedPhase"][()], layers["connectedComponents"][()]
            coh = layers["coherenceMagnitude"][()]
        mine = np.fromfile(ours / f"{prefix}unwrapped.f32", np.float32).reshape(theirs.shape)
        note(f"{folder} unwrapped (rad)", mine, theirs)
        both = np.isfinite(mine) & np.isfinite(theirs)
        cycles = np.round((mine[both] - theirs[both]) / (2 * np.pi))
        result[f"{folder} unwrapped, on another cycle"] = float((cycles != 0).mean())
        result[f"{folder} footprint differs"] = int((np.isfinite(mine) != np.isfinite(theirs)).sum())
        mine = np.fromfile(ours / f"{prefix}conncomp.u32", np.uint32).reshape(labels.shape)
        result[f"{folder} components differ"] = int((mine != labels).sum())
        if prefix:
            note(f"{folder} coherence",
                 np.fromfile(ours / f"{prefix}coherence.f32", np.float32).reshape(coh.shape), coh)

    def masks(name, group, file):
        with h5py.File(product(args.work, name)) as f:
            theirs = f[f"science/LSAR/{name}/{group}/mask"][()]
        mine = np.fromfile(ours / file, np.uint32).reshape(theirs.shape)
        result[f"{name} mask differs"] = int((mine != theirs).sum())

    masks("RUNW", "swaths/frequencyA/interferogram", "mask.u32")
    masks("GUNW", "grids/frequencyA/unwrappedInterferogram", "geo_mask.u32")
    unwrapped("RUNW", "radar", "swaths/frequencyA/interferogram", "")
    unwrapped("GUNW", "geocoded", "grids/frequencyA/unwrappedInterferogram", "geo_")
    with h5py.File(product(args.work, "GUNW")) as f:
        theirs = f["science/LSAR/GUNW/grids/frequencyA/wrappedInterferogram/HH/wrappedInterferogram"][()]
    mine = np.fromfile(ours / "geo_wrapped.c64", np.complex64).reshape(theirs.shape)
    both = np.isfinite(mine) & np.isfinite(theirs) & (np.abs(theirs) > 0)
    result["geocoded wrapped phase (rad)"] = spread(np.angle(mine[both] * theirs[both].conj()))
    result["geocoded wrapped footprint differs"] = int((np.isfinite(mine) != np.isfinite(theirs)).sum())
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for function in (dem, reference, grids, compare):
        command = commands.add_parser(function.__name__)
        command.add_argument("--work", required=True)
        command.set_defaults(run=function)
        if function is reference:
            command.add_argument("--steps", nargs="+", choices=STEPS)
        if function is compare:
            command.add_argument("--ours", required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

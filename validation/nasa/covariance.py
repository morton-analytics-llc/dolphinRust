"""Terrain correction and covariance geocoding: ISCE3 and dolphin-l1 on the
same Sentinel-1 burst, orbit, DEM and output grid.

    covariance.py reference --raw DIR --dem DEM.tif --work DIR --grid EPSG X0 Y0 POSTING COLS ROWS
    covariance.py compare   --work DIR --ours DIR

The second channel is the first moved by one line, as in
`crates/dolphin-l1/examples/covariance_safe.rs`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
LAYERS = {
    "gamma": np.float32,
    "sigma": np.float32,
    "power0": np.float32,
    "power1": np.float32,
    "looks": np.float32,
    "gamma_to_sigma": np.float32,
    "cross": np.complex64,
}


def reference(args):
    import isce3
    from s1reader import load_bursts

    raw, work = Path(args.raw), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    safe = next(raw.glob("bursts/*/*.SAFE"))
    parent = work / f"{(raw / 'parent').read_text().strip().removesuffix('.SAFE')}.SAFE"
    if not parent.exists():
        parent.symlink_to(safe.resolve())
    burst = load_bursts(str(parent), str(next(raw.glob("orbits/*.EOF"))), args.swath, args.pol)[0]
    radar = burst.as_isce3_radargrid()

    slc = gdal.Open(str(next(parent.glob("measurement/*.tiff")))).ReadAsArray()
    slc = slc.astype(np.complex64)
    assert slc.shape == (radar.length, radar.width)
    moved = np.zeros_like(slc)
    moved[1:] = slc[:-1]
    pair = str(work / "pair.bin")
    out = gdal.GetDriverByName("ENVI").Create(pair, radar.width, radar.length, 2, gdal.GDT_CFloat32)
    out.GetRasterBand(1).WriteArray(slc)
    out.GetRasterBand(2).WriteArray(moved)
    out = None

    epsg, x0, y0, step, cols, rows = args.grid
    epsg, cols, rows = int(epsg), int(cols), int(rows)
    geo = isce3.geocode.GeocodeCFloat32()
    geo.orbit = burst.orbit
    geo.ellipsoid = isce3.core.Ellipsoid()
    geo.doppler = isce3.core.LUT2d()
    geo.threshold_geo2rdr = 1e-7
    geo.numiter_geo2rdr = 50
    geo.geogrid(x0, y0, step, -step, cols, rows, epsg)

    def raster(name, shape, bands, dtype):
        return isce3.io.Raster(str(work / f"{name}.bin"), shape[1], shape[0], bands, dtype, "ENVI")

    ground, swath = (rows, cols), (radar.length, radar.width)
    geo.geocode(
        radar_grid=radar,
        input_raster=isce3.io.Raster(pair),
        output_raster=raster("power", ground, 2, gdal.GDT_Float32),
        dem_raster=isce3.io.Raster(str(Path(args.dem).resolve())),
        output_mode=isce3.geocode.GeocodeOutputMode.AREA_PROJECTION,
        flag_apply_rtc=True,
        input_terrain_radiometry=isce3.geometry.RtcInputTerrainRadiometry.BETA_NAUGHT,
        output_terrain_radiometry=isce3.geometry.RtcOutputTerrainRadiometry.GAMMA_NAUGHT,
        rtc_algorithm=isce3.geometry.RtcAlgorithm.RTC_AREA_PROJECTION,
        rtc_upsampling=2,
        geogrid_upsampling=1,
        out_off_diag_terms=raster("cross", ground, 1, gdal.GDT_CFloat32),
        out_geo_nlooks=raster("looks", ground, 1, gdal.GDT_Float32),
        out_geo_rtc_gamma0_to_sigma0=raster("gamma_to_sigma", ground, 1, gdal.GDT_Float32),
        dem_interp_method=isce3.core.DataInterpMethod.BIQUINTIC,
    )
    # The factors on the whole radar grid; geocode() crops its own.
    isce3.geometry.compute_rtc_bbox(
        isce3.io.Raster(str(Path(args.dem).resolve())),
        raster("gamma", swath, 1, gdal.GDT_Float32),
        radar, burst.orbit, isce3.core.LUT2d(),
        y0, -step, x0, step,
        rows, cols, epsg,
        isce3.geometry.RtcInputTerrainRadiometry.BETA_NAUGHT,
        isce3.geometry.RtcOutputTerrainRadiometry.GAMMA_NAUGHT,
        isce3.geometry.RtcAreaMode.AREA_FACTOR,
        isce3.geometry.RtcAlgorithm.RTC_AREA_PROJECTION,
        isce3.geometry.RtcAreaBetaMode.AUTO,
        2.0,
        out_sigma=raster("sigma", swath, 1, gdal.GDT_Float32),
    )
    json.dump({"ground": ground, "swath": swath}, open(work / "shapes.json", "w"))


def read(path, band):
    dataset = gdal.Open(str(path))
    return dataset.GetRasterBand(band).ReadAsArray()


def spread(values):
    a = np.abs(values)
    return {q: float(np.percentile(a, p)) for q, p in (("p50", 50), ("p99", 99), ("p99.9", 99.9), ("max", 100))}


def compare(args):
    work, ours = Path(args.work), Path(args.ours)
    shapes = json.load(open(work / "shapes.json"))
    result = {}
    for name, dtype in LAYERS.items():
        band = 1
        source = name
        if name.startswith("power"):
            source, band = "power", int(name[-1]) + 1
        ref = read(work / f"{source}.bin", band)
        shape = shapes["swath" if name in ("gamma", "sigma") else "ground"]
        suffix = "c64" if dtype == np.complex64 else "f32"
        new = np.fromfile(ours / f"{name}.{suffix}", dtype).reshape(shape)
        a, b = np.isfinite(ref), np.isfinite(new)
        both = a & b
        scale = np.abs(ref[both])
        if name == "cross":
            power = [read(work / "power.bin", i)[both] for i in (1, 2)]
            scale = np.sqrt(power[0] * power[1])
        keep = scale > 0
        result[name] = {
            "pixels": int(both.sum()),
            "only_reference": int((a & ~b).sum()),
            "only_ours": int((b & ~a).sum()),
            "relative_error": spread(np.abs(new[both] - ref[both])[keep] / scale[keep]),
        }
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("reference")
    p.add_argument("--raw", required=True)
    p.add_argument("--dem", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--swath", type=int, default=2)
    p.add_argument("--pol", default="VV")
    p.add_argument("--grid", type=float, nargs=6, required=True)
    p.set_defaults(run=reference)
    p = sub.add_parser("compare")
    p.add_argument("--work", required=True)
    p.add_argument("--ours", required=True)
    p.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

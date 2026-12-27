"""Sentinel-1 CSLC: COMPASS and dolphin-l1 on the same burst, orbit, DEM and GIM.

    s1_cslc.py reference --raw DIR --dem DEM.tif --grid GRID.sqlite3 --burst T020-041087-IW2 --work DIR
    s1_cslc.py compare   --reference REF.h5 --ours OURS.h5
    s1_cslc.py static    --reference REF_STATIC.h5 --ours OURS_STATIC.h5

`reference` runs COMPASS 0.5.7 on `--raw` (`bursts/*/*.SAFE`, `orbits/*.EOF`,
`ionex/*.INX`, `parent`), keeping full float32 output, or its static layers with `--static`. `compare`
and `static` print JSON. Run with the pinned environment (validation/nasa/README.md).
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def prepare_libraries():
    """Let s1-reader and COMPASS read a one-burst SAFE under NumPy 2."""
    from s1reader import s1_reader

    np.string_ = np.bytes_  # COMPASS 0.5.7 writes attributes with NumPy 1's name
    # A one-burst SAFE keeps the slice's geolocation grid, numbered from the
    # burst: the polygons of negative lines belong to the bursts before it.
    boundaries = s1_reader.get_burst_centers_and_boundaries

    def of_burst(tree, *rest, **options):
        points = tree.iterfind("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
        before = len({p.find("line").text for p in points if int(p.find("line").text) < 0})
        centres, borders = boundaries(tree, *rest, **options)
        return centres[before:], borders[before:]

    s1_reader.get_burst_centers_and_boundaries = of_burst


def one_subswath(runconfig, burst):
    """COMPASS and RTC open all three subswaths of a SAFE; a one-burst SAFE holds one."""
    subswath, load_bursts = int(burst[-1]), runconfig.load_bursts
    runconfig.load_bursts = lambda safe, orbit, i, *rest, **options: (
        load_bursts(safe, orbit, i, *rest, **options) if i == subswath else []
    )


def reference(args):
    prepare_libraries()
    from compass import s1_geocode_slc, s1_static_layers
    from compass.utils import runconfig
    from compass.utils.geo_runconfig import GeoRunConfig
    from ruamel.yaml import YAML

    one_subswath(runconfig, args.burst)
    raw, work = Path(args.raw).resolve(), Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    safe = work / f"{(raw / 'parent').read_text().strip().removesuffix('.SAFE')}.SAFE"
    if not safe.exists():
        safe.symlink_to(next(raw.glob("bursts/*/*.SAFE")))
    config = {
        "runconfig": {
            "name": "cslc_s1_workflow_default",
            "groups": {
                "pge_name_group": {"pge_name": "CSLC_S1_PGE"},
                "input_file_group": {
                    "safe_file_path": [str(safe)],
                    "orbit_file_path": [str(next(raw.glob("orbits/*.EOF")))],
                    "burst_id": [args.burst.lower().replace("-", "_")],
                },
                "dynamic_ancillary_file_group": {
                    "dem_file": str(Path(args.dem).resolve()),
                    "tec_file": str(next(raw.glob("ionex/*INX"))),
                },
                "static_ancillary_file_group": {
                    "burst_database_file": str(Path(args.grid).resolve())
                },
                "product_path_group": {
                    "product_path": str(work / "out"),
                    "scratch_path": str(work / "scratch"),
                    "sas_output_file": str(work / "out"),
                },
                "primary_executable": {
                    "product_type": "CSLC_S1_STATIC" if args.static else "CSLC_S1"
                },
                "processing": {
                    "polarization": "co-pol",
                    "geocoding": {"flatten": True, "x_posting": 5, "y_posting": 10},
                },
                "quality_assurance": {
                    "browse_image": {"enabled": False},
                    "perform_qa": False,
                },
                "output": {"cslc_data_type": "complex64", "compression_level": 1},
            },
        }
    }
    run_yaml = work / "run.yaml"
    with open(run_yaml, "w") as f:
        YAML().dump(config, f)
    (work / "out").mkdir(exist_ok=True)
    (work / "scratch").mkdir(exist_ok=True)
    workflow = s1_static_layers if args.static else s1_geocode_slc
    workflow.run(GeoRunConfig.load_from_yaml(str(run_yaml), "s1_cslc_geo"))
    print(next((work / "out").rglob("*.h5")))


def wrap(phase):
    return np.angle(np.exp(1j * phase))


def spread(values):
    a = np.abs(values)
    return {
        "median": float(np.median(values)),
        "p50_abs": float(np.percentile(a, 50)),
        "p99_abs": float(np.percentile(a, 99)),
        "max_abs": float(a.max()),
    }


def compare(args):
    with h5py.File(args.reference) as r, h5py.File(args.ours) as o:
        ref, ours = r["data/VV"][()], o["data/VV"][()]
        layers = {
            name: (r[f"data/{name}"][()], o[f"data/{name}"][()])
            for name in ("azimuth_carrier_phase", "flattening_phase")
        }
    valid_ref, valid_ours = np.isfinite(ref), np.isfinite(ours)
    both = valid_ref & valid_ours & (ref != 0) & (ours != 0)
    a, b = ref[both].astype(np.complex128), ours[both].astype(np.complex128)
    bright = np.abs(a) >= np.median(np.abs(a))
    correlation = np.abs(np.vdot(a, b)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)
    print(json.dumps({
        "pixels": int(both.sum()),
        "only_reference": int((valid_ref & ~valid_ours).sum()),
        "only_ours": int((valid_ours & ~valid_ref).sum()),
        "one_minus_correlation": float(1 - correlation),
        "phase_rad": spread(np.angle(b[bright] * a[bright].conj())),
        "relative_amplitude": spread(np.abs(b[bright]) / np.abs(a[bright]) - 1),
        **{name: spread(wrap(y[both] - x[both])) for name, (x, y) in layers.items()},
    }, indent=1))


def static(args):
    """Compare the static layers; `masks` counts pixels as [COMPASS value][our value]."""
    with h5py.File(args.reference) as r, h5py.File(args.ours) as o:
        ref, ours = r["data/layover_shadow_mask"][()], o["data/layover_shadow_mask"][()]
        both = (ref != 127) & (ours != 127)
        out = {
            "pixels": int(both.sum()),
            "only_reference": int(((ref != 127) & (ours == 127)).sum()),
            "only_ours": int(((ours != 127) & (ref == 127)).sum()),
            "masks": [[int((both & (ref == i) & (ours == j)).sum()) for j in range(4)]
                      for i in range(4)],
        }
        for name in ("los_east", "los_north"):
            out[name] = spread(o[f"data/{name}"][()][both].astype(float) - r[f"data/{name}"][()][both])
    print(json.dumps(out, indent=1))


def interferogram(args):
    """Compare the interferogram of two dates: COMPASS's against ours."""
    window = np.s_[args.row:args.row + args.size, args.col:args.col + args.size]

    def pair(paths):
        first, second = (h5py.File(path)["data/VV"][window] for path in paths)
        return first * second.conj()

    ref, ours = pair(args.reference), pair(args.ours)
    both = np.isfinite(ref) & np.isfinite(ours) & (ref != 0) & (ours != 0)
    a, b = ref[both].astype(np.complex128), ours[both].astype(np.complex128)
    bright = np.abs(a) >= np.median(np.abs(a))
    print(json.dumps({
        "pixels": int(both.sum()),
        "phase_rad": spread(np.angle(b[bright] * a[bright].conj())),
    }, indent=1))


def corrections(args):
    """Compare each timing correction with the one COMPASS leaves in scratch."""
    from osgeo import gdal

    gdal.UseExceptions()
    folder = Path(args.reference)
    ref = gdal.Open(str(folder / "corrections"))
    ours = gdal.Open(args.ours)
    # COMPASS's bands: Doppler, bistatic, FM mismatch, range tide, azimuth tide, ionosphere.
    layers = {
        name: ref.GetRasterBand(band).ReadAsArray()
        for name, band in (("doppler_m", 1), ("bistatic_s", 2), ("fm_mismatch_s", 3),
                           ("tide_m", 4), ("ionosphere_m", 6))
    }
    incidence, height = (
        gdal.Open(str(folder / f"{name}.tif")).ReadAsArray()
        for name in ("incidence_angle", "height")
    )
    layers["troposphere_m"] = 2.3 / np.cos(np.deg2rad(incidence)) * np.exp(-height / 6000.0)
    out = {}
    for band, (name, layer) in enumerate(layers.items(), 1):
        mine = ours.GetRasterBand(band).ReadAsArray()
        out[name] = {"reference_median": float(np.median(layer)), **spread(mine - layer)}
    print(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("reference")
    for name in ("raw", "dem", "grid", "burst", "work"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--static", action="store_true")
    p.set_defaults(run=reference)
    for name, run in (("compare", compare), ("static", static), ("corrections", corrections)):
        p = sub.add_parser(name)
        p.add_argument("--reference", required=True)
        p.add_argument("--ours", required=True)
        p.set_defaults(run=run)
    p = sub.add_parser("interferogram")
    p.add_argument("--reference", nargs=2, required=True)
    p.add_argument("--ours", nargs=2, required=True)
    for name, default in (("row", 1000), ("col", 6000), ("size", 3000)):
        p.add_argument(f"--{name}", type=int, default=default)
    p.set_defaults(run=interferogram)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""Terrain-corrected Sentinel-1 backscatter: OPERA RTC-S1 and dolphin-l1 on the
same burst, orbit and DEM, with RTC-S1's default settings.

    s1_rtc.py reference --raw DIR --dem DEM.tif --grid GRID.sqlite3 --burst T020-041087-IW2 --work DIR
    s1_rtc.py compare   --work DIR --ours DIR

`reference` also writes grid.json, the output grid `examples/backscatter_safe.rs` reads.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from osgeo import gdal

from s1_cslc import one_subswath, prepare_libraries

gdal.UseExceptions()


def reference(args):
    prepare_libraries()
    from rtc import rtc_s1_single_job, runconfig
    from ruamel.yaml import YAML
    from s1reader.s1_annotation import BurstNoise

    one_subswath(runconfig, args.burst)
    # A one-burst SAFE numbers the azimuth noise vector from the start of the
    # subswath, where s1-reader expects a whole slice: point it at the burst.
    whole = BurstNoise.from_noise_annotation.__func__

    def from_burst(cls, noise, time, first, last, version):
        start = -int(min(noise.rg_list_line))
        return whole(cls, noise, time, start + first, start + last, version)

    BurstNoise.from_noise_annotation = classmethod(from_burst)

    raw, work = Path(args.raw).resolve(), Path(args.work).resolve()
    (work / "scratch").mkdir(parents=True, exist_ok=True)
    safe = work / f"{(raw / 'parent').read_text().strip().removesuffix('.SAFE')}.SAFE"
    if not safe.exists():
        safe.symlink_to(next(raw.glob("bursts/*/*.SAFE")))
    config = {"runconfig": {"name": "rtc_s1_workflow_default", "groups": {
        "primary_executable": {"product_type": "RTC_S1"},
        "pge_name_group": {"pge_name": "RTC_S1_PGE"},
        "input_file_group": {
            "safe_file_path": [str(safe)],
            "orbit_file_path": [str(next(raw.glob("orbits/*.EOF")))],
            "burst_id": [args.burst.lower().replace("-", "_")],
        },
        "dynamic_ancillary_file_group": {"dem_file": str(Path(args.dem).resolve())},
        "static_ancillary_file_group": {"burst_database_file": str(Path(args.grid).resolve())},
        "product_group": {
            "product_path": str(work), "scratch_path": str(work / "scratch"),
            "output_dir": str(work / "out"), "product_id": "RTC", "save_browse": False,
            "save_metadata": False, "output_imagery_format": "GTiff",
        },
        "processing": {"polarization": "co-pol", "check_ancillary_inputs_coverage": False,
                       "geocoding": {"save_nlooks": True}},
    }}}
    with open(work / "run.yaml", "w") as f:
        YAML().dump(config, f)
    settings = runconfig.RunConfig.load_from_yaml(str(work / "run.yaml"))
    runconfig.load_parameters(settings)
    rtc_s1_single_job.run_single_job(settings)
    image = gdal.Open(str(layer(work, "VV")))
    x0, dx, _, y0, _, dy = image.GetGeoTransform()
    epsg = int(image.GetSpatialRef().GetAuthorityCode(None))
    grid = [epsg, x0 + dx / 2, y0 + dy / 2, dx, dy, image.RasterXSize, image.RasterYSize]
    (work / "grid.json").write_text(json.dumps(grid))


def layer(work, name):
    return next((Path(work) / "out").rglob(f"*_{name}.tif"))


def compare(args):
    result = {}
    for name, ours in (("VV", "power0.f32"), ("number_of_looks", "looks.f32")):
        ref = gdal.Open(str(layer(args.work, name))).ReadAsArray()
        new = np.fromfile(Path(args.ours) / ours, np.float32).reshape(ref.shape)
        a, b = np.isfinite(ref), np.isfinite(new)
        both = a & b & (ref > 0)
        error = np.abs(new[both] / ref[both] - 1)
        result[name] = {
            "pixels": int(both.sum()),
            "only_reference": int((a & ~b).sum()),
            "only_ours": int((b & ~a).sum()),
            "relative_error": {f"p{p}": float(np.percentile(error, p)) for p in (50, 99, 99.9, 100)},
        }
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("reference")
    for name in ("raw", "dem", "grid", "burst", "work"):
        command.add_argument(f"--{name}", required=True)
    command.set_defaults(run=reference)
    command = commands.add_parser("compare")
    for name in ("work", "ours"):
        command.add_argument(f"--{name}", required=True)
    command.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

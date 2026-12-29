"""NISAR terrain-corrected covariance: ISCE3's `nisar.workflows.gcov` and dolphin-l1
on the same RSLC file and DEM.

    nisar_gcov.py reference --work DIR
    nisar_gcov.py compare   --work DIR --ours DIR

DIR holds reference.h5 (`nisar_window.py`) and dem.tif (`nisar_insar.py dem`).
Every setting is the workflow's default except the full covariance, the output
posting of 20 m and leaving out the TEC file.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

GRID = "science/LSAR/GCOV/grids/frequencyA"


def reference(args):
    import isce3  # noqa: F401
    from nisar.workflows import gcov
    from nisar.workflows.gcov_runconfig import GCOVRunConfig
    from osgeo import ogr

    work = Path(args.work).resolve()
    out = work / "gcov"
    (out / "scratch").mkdir(parents=True, exist_ok=True)
    with h5py.File(work / "reference.h5") as f:
        outline = f["science/LSAR/identification/boundingPolygon"][()].decode()
        pols = [p.decode() for p in f["science/LSAR/RSLC/swaths/frequencyA/listOfPolarizations"][()]]
    centre = ogr.CreateGeometryFromWkt(outline).Centroid()
    utm = (32600 if centre.GetY() > 0 else 32700) + int((centre.GetX() + 180) // 6) + 1
    path = out / "gcov.yaml"
    path.write_text(f"""
runconfig:
  name: nisar_window
  groups:
    pge_name_group: {{pge_name: GCOV_L_PGE}}
    input_file_group: {{input_file_path: {work}/reference.h5}}
    dynamic_ancillary_file_group: {{dem_file: {work}/dem.tif}}
    product_path_group:
      product_path: {out}
      scratch_path: {out}/scratch
      sas_output_file: {out}/gcov.h5
    primary_executable: {{product_type: GCOV}}
    debug_level_group: {{debug_switch: false}}
    processing:
      input_subset:
        list_of_frequencies: {{A: [{", ".join(pols)}]}}
        fullcovariance: True
      geocode:
        save_rtc_anf_gamma0_to_sigma0: True
        output_epsg: {utm}
        top_left: {{y_abs: , x_abs: }}
        bottom_right: {{y_abs: , x_abs: }}
        output_posting:
          A: {{x_posting: 20, y_posting: 20}}
          B: {{x_posting: 20, y_posting: 20}}
      radar_grid_cubes:
        top_left: {{y_abs: , x_abs: }}
        bottom_right: {{y_abs: , x_abs: }}
        output_posting: {{x_posting: 500, y_posting: 500}}
""")
    chosen = argparse.Namespace(run_config_path=str(path), log_file=False, restart=True)
    (out / "gcov.h5").unlink(missing_ok=True)
    gcov.run(GCOVRunConfig(chosen).cfg)
    with h5py.File(out / "gcov.h5") as f:
        group = f[GRID]
        x, y = group["xCoordinates"][()], group["yCoordinates"][()]
        grid = [utm, x[0], y[0], x[1] - x[0], y[1] - y[0], len(x), len(y)]
        (out / "grid.json").write_text(json.dumps([float(v) for v in grid]))
        print(grid, list(group), " ".join(pols))


def compare(args):
    ours, result = Path(args.ours), {}

    def note(name, mine, theirs, scale=None):
        both = np.isfinite(mine) & np.isfinite(theirs)
        error = np.abs(mine[both] - theirs[both])
        error /= np.abs(theirs[both]) if scale is None else scale[both]
        error = error[np.isfinite(error)]
        result[name] = {
            "pixels": int(both.sum()),
            "footprint differs": int((np.isfinite(mine) != np.isfinite(theirs)).sum()),
            **{f"p{p}": float(np.percentile(error, p)) for p in (50, 99, 99.9, 100)}}

    with h5py.File(Path(args.work) / "gcov/gcov.h5") as f:
        group = f[GRID]
        for path in sorted(ours.glob("????.*")):
            a, b = path.stem[:2], path.stem[2:]
            # The product keeps one of each conjugate pair of terms.
            theirs = group[a + b][()] if a + b in group else group[b + a][()].conj()
            mine = np.fromfile(path, np.float32 if path.suffix == ".f32" else np.complex64)
            scale = np.sqrt(group[a + a][()] * group[b + b][()])
            note(path.stem, mine.reshape(theirs.shape), theirs, scale)
        for name, layer in (("looks", "numberOfLooks"), ("gamma_to_sigma", "rtcGammaToSigmaFactor")):
            theirs = group[layer][()]
            note(name, np.fromfile(ours / f"{name}.f32", np.float32).reshape(theirs.shape), theirs)
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for function in (reference, compare):
        command = commands.add_parser(function.__name__)
        command.add_argument("--work", required=True)
        command.set_defaults(run=function)
        if function is compare:
            command.add_argument("--ours", required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

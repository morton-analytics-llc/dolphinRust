#!/usr/bin/env python
"""dolphinRust against dolphin on real, production-length Sentinel-1 stacks.

Runs dolphin (the Python oracle, version pinned in ``oracle_parity.json``) and
dolphinRust with OPERA DISP-S1's settings on the same cropped CSLC stack, then
fails unless the valid pixels, the temporal coherence and every date's
displacement agree within the limits in ``oracle_parity.json``.

  build: crop a dolphin-l1 CSLC stack into the fixture directory
    python validation/oracle_parity.py build --source <cslc dir> --out <fixture> \
        --row0 R --col0 C --rows H --cols W
  gate: run both engines and apply the limits
    python validation/oracle_parity.py gate --fixture <fixture> --fixture-name <name> \
        --rust-bin target/release/dolphin --work <dir> [--json-out result.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import rasterio

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "oracle_parity.json").read_text())

# GroundPulse's production configuration for Sentinel-1 (eo gp-dolphin
# `displacement_config`): strides, ministack, window, network and PS threshold.
# Reference selection follows dolphin.
PRODUCTION = SPEC["production_config"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# HDF5 dimension scales point at datasets of the source file, so a copy makes its own:
# without them GDAL opens the crop without its position.
DIMENSION_SCALE_ATTRIBUTES = {"CLASS", "NAME", "DIMENSION_LIST", "REFERENCE_LIST"}


def crop(source: Path, destination: Path, window: tuple[int, int, int, int], leave_out=()) -> None:
    """Copy `source` with every `/data` raster cut to `window`, except those in `leave_out`."""
    row0, col0, rows, cols = window
    with h5py.File(source, "r") as src, h5py.File(destination, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for name in src:
            if name != "data":
                src.copy(name, dst)
        data = dst.create_group("data")
        for key, value in src["data"].attrs.items():
            data.attrs[key] = value
        shape = src["data/VV"].shape
        rasters = []
        for name, dataset in src["data"].items():
            if name in leave_out:
                continue
            if dataset.shape == shape:
                rasters.append(name)
                values = dataset[row0 : row0 + rows, col0 : col0 + cols]
            elif name == "x_coordinates":
                values = dataset[col0 : col0 + cols]
            elif name == "y_coordinates":
                values = dataset[row0 : row0 + rows]
            else:
                values = dataset[()]
            out = data.create_dataset(name, data=values)
            for key, value in dataset.attrs.items():
                if key not in DIMENSION_SCALE_ATTRIBUTES:
                    out.attrs[key] = value
        for axis, name in enumerate(["y_coordinates", "x_coordinates"]):
            data[name].make_scale(name)
            for raster in rasters:
                data[raster].dims[axis].attach_scale(data[name])


def build(args: argparse.Namespace) -> None:
    files = sorted(args.source.glob("CSLC-S1_*.h5"))
    if len(files) < SPEC["min_dates"]:
        raise SystemExit(f"{len(files)} dates; the gate needs >= {SPEC['min_dates']}")
    args.out.mkdir(parents=True, exist_ok=True)
    window = (args.row0, args.col0, args.rows, args.cols)
    manifest = {"window": dict(zip(["row0", "col0", "rows", "cols"], window)), "files": []}
    for path in files:
        target = args.out / path.name
        crop(path, target, window)
        manifest["files"].append(
            {"name": path.name, "source_sha256": sha256(path), "sha256": sha256(target)}
        )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"cropped {len(files)} dates to {args.out}")


def cslc_files(fixture: Path) -> list[Path]:
    manifest = json.loads((fixture / "manifest.json").read_text())
    files = [fixture / entry["name"] for entry in manifest["files"]]
    for entry, path in zip(manifest["files"], files):
        if sha256(path) != entry["sha256"]:
            raise SystemExit(f"fixture file {path.name} does not match its manifest sha256")
    return files


def logged(command: list[str], log_path: Path, env: dict[str, str] | None = None) -> None:
    """Run `command` into `log_path`; on failure print the log tail and raise."""
    with log_path.open("w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    if code != 0:
        print("".join(log_path.read_text().splitlines(keepends=True)[-40:]), file=sys.stderr)
        raise subprocess.CalledProcessError(code, command)


def run_oracle(files: list[Path], work: Path, python: str) -> float:
    """dolphin with the production settings it has."""
    work.mkdir(parents=True, exist_ok=True)
    script = f"""
from dolphin.workflows.config import DisplacementWorkflow
cfg = DisplacementWorkflow(
    cslc_file_list={[str(f) for f in files]!r},
    input_options={{"subdataset": "/data/VV", "wavelength": {SPEC["wavelength_m"]}}},
    work_directory={str(work)!r},
    phase_linking={{
        "ministack_size": {PRODUCTION["ministack_size"]},
        "half_window": {{"x": {PRODUCTION["half_window"]["x"]}, "y": {PRODUCTION["half_window"]["y"]}}},
        "shp_method": "glrt",
        "shp_alpha": {PRODUCTION["shp_alpha"]},
    }},
    output_options={{"strides": {{"x": {PRODUCTION["strides"]["x"]}, "y": {PRODUCTION["strides"]["y"]}}}}},
    interferogram_network={{"max_bandwidth": {PRODUCTION["max_bandwidth"]}}},
    ps_options={{"amp_dispersion_threshold": {PRODUCTION["amp_dispersion_threshold"]}}},
    unwrap_options={{
        "run_interpolation": True,
        "preprocess_options": {PRODUCTION["preprocess_options"]!r},
        "snaphu_options": {{"single_tile_reoptimize": True}},
    }},
    timeseries_options={{"method": "L1", "correlation_threshold": 0.0}},
    worker_settings={{"threads_per_worker": 2}},
)
cfg.to_yaml({str(work / "config.yaml")!r})
"""
    # dolphin opens the CSLCs through GDAL's netCDF driver, which does not take
    # their y_coordinates as a CF axis and so reads them bottom-up by default:
    # the oracle's grid came out flipped north-south against the HDF5 array and
    # dolphinRust. Read the array in file order so the grids align pixel for pixel.
    env = os.environ | {"GDAL_NETCDF_BOTTOMUP": "NO"}
    subprocess.run([python, "-c", script], check=True, env=env)
    started = time.time()
    logged([str(Path(python).parent / "dolphin"), "run", str(work / "config.yaml")], work / "oracle.log", env)
    return time.time() - started


def rust_config(files: list[Path], work: Path) -> str:
    p = PRODUCTION
    lines = [
        "input_options:",
        "  subdataset: /data/VV",
        f"  wavelength: {SPEC['wavelength_m']}",
        "cslc_file_list:",
        *[f"  - {f}" for f in files],
        "output_options:",
        f"  strides: {{y: {p['strides']['y']}, x: {p['strides']['x']}}}",
        "phase_linking:",
        f"  ministack_size: {p['ministack_size']}",
        f"  half_window: {{y: {p['half_window']['y']}, x: {p['half_window']['x']}}}",
        "  shp_method: glrt",
        f"  shp_alpha: {p['shp_alpha']}",
        "  calc_average_coh: true",
        "  write_crlb: false",
        "ps_options:",
        "  enabled: true",
        f"  amp_dispersion_threshold: {p['amp_dispersion_threshold']}",
        "interferogram_network:",
        f"  max_bandwidth: {p['max_bandwidth']}",
        "unwrap_options:",
        "  unwrap_method: snaphu",
        "  run_interpolation: true",
        f"  preprocess_options: {json.dumps(p['preprocess_options'])}",
        "  snaphu_options: {single_tile_reoptimize: true}",
        "timeseries_options: {method: L1, correlation_threshold: 0.0}",
        f"work_directory: {work}",
    ]
    return "\n".join(lines) + "\n"


def run_rust(binary: Path, files: list[Path], work: Path) -> float:
    work.mkdir(parents=True, exist_ok=True)
    config = work / "config.yaml"
    config.write_text(rust_config(files, work))
    started = time.time()
    logged([str(binary), "run", "--config", str(config)], work / "rust.log")
    return time.time() - started


def read(path: Path, zero_is_nodata: bool = False) -> np.ndarray:
    with rasterio.open(path) as ds:
        values = ds.read(1).astype(np.float64)
        if ds.nodata is not None and not np.isnan(ds.nodata):
            values[values == ds.nodata] = np.nan
    if zero_is_nodata:
        values[values == 0.0] = np.nan
    return values


def displacement(paths: list[Path]) -> np.ndarray:
    return np.stack([read(path, zero_is_nodata=True) for path in sorted(paths)])


def gate(args: argparse.Namespace) -> int:
    files = cslc_files(args.fixture)
    if len(files) < SPEC["min_dates"]:
        raise SystemExit(f"fixture has {len(files)} dates; needs >= {SPEC['min_dates']}")
    oracle_work, rust_work = args.work / "oracle", args.work / "rust"
    seconds = {
        "oracle": run_oracle(files, oracle_work, args.oracle_python),
        "rust": run_rust(args.rust_bin, files, rust_work),
    }
    oracle = displacement(list((oracle_work / "timeseries").glob("2*_2*.tif")))
    rust = displacement(list(rust_work.glob("displacement_*.tif")))
    coherence = [
        read(next((oracle_work / "interferograms").glob("temporal_coherence*.tif"))),
        read(rust_work / "temporal_coherence.tif"),
    ]
    valid = [np.isfinite(series).all(axis=0) for series in (oracle, rust)]
    apart = np.abs(oracle - rust)
    apart = apart[np.isfinite(apart)]
    quarter_cycle = SPEC["wavelength_m"] / 4
    measured = {
        "valid_fraction_apart": float(np.mean(valid[0] != valid[1])),
        "temporal_coherence_p95_apart": float(np.nanpercentile(np.abs(coherence[0] - coherence[1]), 95)),
        "displacement_median_apart_m": float(np.median(apart)),
        "displacement_on_another_cycle": float(np.mean(apart > quarter_cycle)),
    }
    checks = {
        name: {"value": value, "limit": SPEC["limits"][name], "pass": value <= SPEC["limits"][name]}
        for name, value in measured.items()
    }
    result = {
        "fixture": args.fixture_name,
        "dates": len(files),
        "pixels": int(valid[0].size),
        "oracle_valid_pixels": int(valid[0].sum()),
        "oracle_temporal_coherence_mean": float(np.nanmean(coherence[0])),
        "seconds": seconds,
        "checks": checks,
    }
    print(json.dumps(result, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2))
    failed = [name for name, check in checks.items() if not check["pass"]]
    if failed:
        print(f"oracle parity gate FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    for name in ["row0", "col0", "rows", "cols"]:
        b.add_argument(f"--{name}", type=int, required=True)
    g = sub.add_parser("gate")
    g.add_argument("--fixture", type=Path, required=True)
    g.add_argument("--fixture-name", choices=sorted(SPEC["fixtures"]), required=True)
    g.add_argument("--rust-bin", type=Path, required=True)
    g.add_argument("--work", type=Path, required=True)
    g.add_argument("--json-out", type=Path)
    g.add_argument("--oracle-python", default=sys.executable)
    args = parser.parse_args()
    if args.command == "build":
        build(args)
        return 0
    return gate(args)


if __name__ == "__main__":
    sys.exit(main())

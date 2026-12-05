#!/usr/bin/env python
"""Oracle parity gate on a real, production-length Montana Sentinel-1 stack.

Runs dolphin (the Python oracle, version pinned in ``oracle_parity.json``) and
dolphinRust with the GroundPulse production configuration on the same cropped
real CSLC stack, then fails unless dolphinRust keeps as many valid pixels as the
oracle, matches its temporal coherence, and agrees on velocity. Every step the
oracle does not have (loop-closure QC, phase-bias correction, the polarimetric
VV+VH path) is run on and off on the same stack, and the gate fails if turning
one on removes more valid pixels than its documented allowance. Thresholds and
their rationale live in ``oracle_parity.json``.

  build: crop a dolphin-l1 CSLC stack into the fixture directory
    python validation/oracle_parity.py build --source <cslc dir> --out <fixture> \
        --row0 R --col0 C --rows H --cols W
  gate: run both engines and apply the thresholds. dolphinRust unwraps with
    SNAPHU, the oracle's unwrapper, so the gate measures the port.
    python validation/oracle_parity.py gate --fixture <fixture> --fixture-name <name> \
        --rust-bin target/release/dolphin --work <dir> [--json-out result.json]
  native: the same rows and limits, dolphinRust's native unwrapper against
    dolphinRust with SNAPHU (no oracle run)
    python validation/oracle_parity.py native --fixture <fixture> --fixture-name <name> \
        --rust-bin target/release/dolphin --work <dir> [--json-out result.json]

The fixture is real data (no synthetic content): every file is a crop of a
CSLC that dolphin-l1 produced from Copernicus Sentinel-1 bursts, and the
manifest records each crop's source and sha256.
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
# Reference selection and loop-error masking stay at dolphinRust's defaults,
# which follow dolphin.
PRODUCTION = SPEC["production_config"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crop(source: Path, destination: Path, window: tuple[int, int, int, int]) -> None:
    """Copy `source` with every `/data` raster cut to `window`."""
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
        for name, dataset in src["data"].items():
            if dataset.shape == shape:
                values = dataset[row0 : row0 + rows, col0 : col0 + cols]
            elif name == "x_coordinates":
                values = dataset[col0 : col0 + cols]
            elif name == "y_coordinates":
                values = dataset[row0 : row0 + rows]
            else:
                values = dataset[()]
            out = data.create_dataset(name, data=values)
            for key, value in dataset.attrs.items():
                out.attrs[key] = value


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
        "shp_method": "rect",
    }},
    output_options={{"strides": {{"x": {PRODUCTION["strides"]["x"]}, "y": {PRODUCTION["strides"]["y"]}}}}},
    interferogram_network={{"max_bandwidth": {PRODUCTION["max_bandwidth"]}}},
    ps_options={{"amp_dispersion_threshold": {PRODUCTION["amp_dispersion_threshold"]}}},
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


def rust_config(files: list[Path], work: Path, arm: dict, unwrap_method: str) -> str:
    p = PRODUCTION
    lines = [
        "input_options:",
        "  subdataset: /data/VV",
        f"  wavelength: {SPEC['wavelength_m']}",
        f"  screen_incoherent_acquisitions: {str(arm.get('screen_incoherent_acquisitions', False)).lower()}",
        "cslc_file_list:",
        *[f"  - {f}" for f in files],
        "output_options:",
        f"  strides: {{y: {p['strides']['y']}, x: {p['strides']['x']}}}",
        "phase_linking:",
        f"  ministack_size: {p['ministack_size']}",
        f"  half_window: {{y: {p['half_window']['y']}, x: {p['half_window']['x']}}}",
        "  shp_method: rect",
        "  calc_average_coh: true",
        "  write_crlb: false",
        f"  correct_phase_bias: {str(arm.get('correct_phase_bias', False)).lower()}",
        "ps_options:",
        "  enabled: true",
        f"  amp_dispersion_threshold: {p['amp_dispersion_threshold']}",
        "interferogram_network:",
        f"  max_bandwidth: {p['max_bandwidth']}",
        "unwrap_options:",
        f"  unwrap_method: {unwrap_method}",
        "timeseries_options:",
        f"  mask_unwrap_loop_errors: {str(arm.get('mask_unwrap_loop_errors', False)).lower()}",
        f"work_directory: {work}",
    ]
    if arm.get("channels"):
        lines += ["polarimetry:", f"  channels: [{', '.join(arm['channels'])}]", "  method: esm"]
    return "\n".join(lines) + "\n"


def run_rust(binary: Path, files: list[Path], work: Path, arm: dict, unwrap_method: str) -> float:
    work.mkdir(parents=True, exist_ok=True)
    config = work / "config.yaml"
    config.write_text(rust_config(files, work, arm, unwrap_method))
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


def oracle_products(work: Path) -> dict[str, np.ndarray]:
    coherence = sorted((work / "interferograms").glob("temporal_coherence*.tif"))
    return {
        # dolphin writes masked pixels as 0 in its timeseries rasters.
        "velocity": read(work / "timeseries" / "velocity.tif", zero_is_nodata=True),
        "temporal_coherence": read(coherence[0]),
        "displacement": np.stack([read(path) for path in sorted((work / "timeseries").glob("2*_2*.tif"))]),
    }


def rust_products(work: Path) -> dict[str, np.ndarray]:
    return {
        "velocity": read(work / "velocity.tif"),
        "temporal_coherence": read(work / "temporal_coherence.tif"),
        "displacement": np.stack([read(path) for path in sorted(work.glob("displacement_*.tif"))]),
    }


def summarize(products: dict[str, np.ndarray]) -> dict:
    velocity = products["velocity"]
    coherence = products["temporal_coherence"]
    valid = np.isfinite(velocity)
    return {
        "pixels": int(velocity.size),
        "valid_pixels": int(valid.sum()),
        "valid_fraction": float(valid.mean()),
        "temporal_coherence_mean": float(np.nanmean(np.where(valid, coherence, np.nan))),
    }


def cycle_steps(displacement: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pixels whose series carries an integer-cycle unwrap break.

    At every date t with `window_dates` dates on each side, the step is the
    median of the next `window_dates` displacements minus the median of the
    previous `window_dates`. A pixel is stepped when any step exceeds
    `min_step_cycles` of a cycle (one cycle is wavelength / 2 of LOS
    displacement). Deterministic: a fixed window and threshold, no fitting.
    """
    rule = SPEC["cycle_step"]
    window, limit = rule["window_dates"], rule["min_step_cycles"] * SPEC["wavelength_m"] / 2
    series = displacement[:, valid]
    worst = np.zeros(series.shape[1])
    for t in range(window, series.shape[0] - window + 1):
        step = np.median(series[t : t + window], axis=0) - np.median(series[t - window : t], axis=0)
        worst = np.maximum(worst, np.abs(step))
    stepped = np.zeros(valid.shape, dtype=bool)
    stepped[valid] = worst > limit
    return stepped


def velocity_agreement(oracle: np.ndarray, rust: np.ndarray, keep: np.ndarray | None = None) -> dict:
    both = np.isfinite(oracle) & np.isfinite(rust)
    if keep is not None:
        both &= keep
    o, r = oracle[both], rust[both]
    if o.size < 2:
        return {"pixels_both": int(o.size), "corr": float("nan"), "scale": float("nan"), "offset": float("nan")}
    corr = float(np.corrcoef(o - o.mean(), r - r.mean())[0, 1])
    # dolphin references velocity to a spatial point; the affine slope is the
    # scale agreement independent of that additive constant.
    (slope, offset), *_ = np.linalg.lstsq(np.vstack([r, np.ones_like(r)]).T, o, rcond=None)
    return {"pixels_both": int(both.sum()), "corr": corr, "scale": float(slope), "offset": float(offset)}


def agreement_rows(
    label: str,
    reference: dict[str, np.ndarray],
    rust: dict[str, np.ndarray],
    result: dict,
    check,
) -> np.ndarray:
    """The parity rows of `rust` against `reference` (the oracle, or dolphinRust
    with SNAPHU); returns the pixels both keep."""
    thresholds = SPEC["thresholds"]
    ref, mine = summarize(reference), summarize(rust)
    check(
        f"valid_fraction_vs_{label}",
        mine["valid_fraction"] - ref["valid_fraction"],
        -thresholds["valid_fraction_below_oracle"],
        mine["valid_fraction"] >= ref["valid_fraction"] - thresholds["valid_fraction_below_oracle"],
    )
    check(
        f"temporal_coherence_vs_{label}",
        mine["temporal_coherence_mean"] - ref["temporal_coherence_mean"],
        -thresholds["temporal_coherence_below_oracle"],
        mine["temporal_coherence_mean"]
        >= ref["temporal_coherence_mean"] - thresholds["temporal_coherence_below_oracle"],
    )
    ref_valid, rust_valid = np.isfinite(reference["velocity"]), np.isfinite(rust["velocity"])
    ref_steps = cycle_steps(reference["displacement"], ref_valid)
    rust_steps = cycle_steps(rust["displacement"], rust_valid)
    common = ref_valid & rust_valid
    unstepped = ~ref_steps & ~rust_steps
    result["cycle_steps"] = {
        f"{label}_fraction": float(ref_steps.sum() / ref_valid.sum()),
        "rust_fraction": float(rust_steps.sum() / rust_valid.sum()),
        "common_pixels": int(common.sum()),
        "excluded_pixels": int((common & ~unstepped).sum()),
        "excluded_fraction": float((common & ~unstepped).sum() / common.sum()),
    }
    steps = result["cycle_steps"]
    print(
        f"velocity agreement excludes {steps['excluded_pixels']} of {steps['common_pixels']} "
        f"common pixels ({steps['excluded_fraction']:.1%}) with a cycle step in either run"
    )
    check(
        f"rust_cycle_step_fraction_vs_{label}",
        steps["rust_fraction"] - steps[f"{label}_fraction"],
        thresholds["cycle_step_fraction_above_oracle"],
        steps["rust_fraction"] <= steps[f"{label}_fraction"] + thresholds["cycle_step_fraction_above_oracle"],
    )
    agreement = velocity_agreement(reference["velocity"], rust["velocity"], unstepped)
    result["velocity_agreement"] = agreement
    check("velocity_corr", agreement["corr"], thresholds["velocity_corr_min"], agreement["corr"] >= thresholds["velocity_corr_min"])
    check(
        "velocity_scale",
        agreement["scale"],
        thresholds["velocity_scale_tolerance"],
        abs(agreement["scale"] - 1.0) <= thresholds["velocity_scale_tolerance"],
    )
    return common


def finish(result: dict, args: argparse.Namespace, title: str) -> int:
    print(json.dumps(result, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2))
    failed = [c["check"] for c in result["checks"] if c["gating"] and not c["pass"]]
    for c in result["checks"]:
        if not c["gating"] and not c["pass"]:
            print(f"reported, not gating on this fixture: {c['check']} = {c['value']:.4f}")
    if failed:
        print(f"{title} FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"{title} passed")
    return 0


def checker(result: dict, report_only: set[str]):
    def check(name: str, value: float, limit: float, passed: bool) -> None:
        result["checks"].append(
            {"check": name, "value": value, "limit": limit, "pass": bool(passed), "gating": name not in report_only}
        )

    return check


def gate(args: argparse.Namespace) -> int:
    files = cslc_files(args.fixture)
    fixture = SPEC["fixtures"][args.fixture_name]
    unwrap_method = SPEC["oracle_unwrap_method"]
    result: dict = {
        "fixture": args.fixture_name,
        "dates": len(files),
        "rust_unwrap_method": unwrap_method,
        "thresholds": SPEC["thresholds"],
        "arms": {},
        "checks": [],
    }
    if len(files) < SPEC["min_dates"]:
        raise SystemExit(f"fixture has {len(files)} dates; needs >= {SPEC['min_dates']}")
    oracle_work = args.work / "oracle"
    result["oracle_seconds"] = run_oracle(files, oracle_work, args.oracle_python)
    oracle = oracle_products(oracle_work)
    result["oracle"] = summarize(oracle)
    arms = {name: arm for name, arm in SPEC["arms"].items() if isinstance(arm, dict)}
    products = {}
    for name, arm in arms.items():
        seconds = run_rust(args.rust_bin, files, args.work / name, arm, unwrap_method)
        products[name] = rust_products(args.work / name)
        valid = np.isfinite(products[name]["velocity"])
        result["arms"][name] = summarize(products[name]) | {
            "seconds": seconds,
            "dates": int(products[name]["displacement"].shape[0]) + 1,
            "cycle_step_fraction": float(cycle_steps(products[name]["displacement"], valid).sum() / valid.sum()),
        }

    check = checker(result, set(fixture["report_only_checks"]["checks"]))
    common = agreement_rows("oracle", oracle, products["production"], result, check)
    # The fixture's deformation signal: the oracle's velocity spread over every
    # common pixel, before the cycle-step exclusion.
    result["oracle_velocity_std_mm_yr"] = float(oracle["velocity"][common].std() * 1000)
    if "min_velocity_std_mm_yr" in fixture:
        signal = result["oracle_velocity_std_mm_yr"]
        check("velocity_signal_std_mm_yr", signal, fixture["min_velocity_std_mm_yr"], signal >= fixture["min_velocity_std_mm_yr"])
    for name, step in SPEC["rust_only_steps"].items():
        if not isinstance(step, dict):
            continue
        on, off = result["arms"][step["on"]], result["arms"][step["off"]]
        removed = (off["valid_pixels"] - on["valid_pixels"]) / off["pixels"]
        check(f"{name}_removed_valid_fraction", removed, step["max_removed_fraction"], removed <= step["max_removed_fraction"])
    return finish(result, args, "oracle parity gate")


def native(args: argparse.Namespace) -> int:
    """dolphinRust's native unwrapper against dolphinRust with SNAPHU, same
    production arm, same rows and limits as the oracle gate."""
    files = cslc_files(args.fixture)
    fixture = SPEC["fixtures"][args.fixture_name]
    result: dict = {"fixture": args.fixture_name, "dates": len(files), "thresholds": SPEC["thresholds"], "arms": {}, "checks": []}
    arm = SPEC["arms"]["production"]
    products = {}
    for method in [SPEC["oracle_unwrap_method"], "native"]:
        seconds = run_rust(args.rust_bin, files, args.work / method, arm, method)
        products[method] = rust_products(args.work / method)
        result["arms"][method] = summarize(products[method]) | {"seconds": seconds}
    check = checker(result, set(fixture["report_only_checks"]["checks"]))
    agreement_rows(SPEC["oracle_unwrap_method"], products[SPEC["oracle_unwrap_method"]], products["native"], result, check)
    return finish(result, args, "native unwrap parity")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    for name in ["row0", "col0", "rows", "cols"]:
        b.add_argument(f"--{name}", type=int, required=True)
    for command in ["gate", "native"]:
        g = sub.add_parser(command)
        g.add_argument("--fixture", type=Path, required=True)
        g.add_argument("--fixture-name", choices=sorted(SPEC["fixtures"]), required=True)
        g.add_argument("--rust-bin", type=Path, required=True)
        g.add_argument("--work", type=Path, required=True)
        g.add_argument("--json-out", type=Path)
    sub.choices["gate"].add_argument("--oracle-python", default=sys.executable)
    args = parser.parse_args()
    if args.command == "build":
        build(args)
        return 0
    return gate(args) if args.command == "gate" else native(args)


if __name__ == "__main__":
    sys.exit(main())

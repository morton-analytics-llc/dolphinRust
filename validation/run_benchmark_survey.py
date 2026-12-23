#!/usr/bin/env python
"""Score a finished dolphinRust run against the DWR aqueduct benchmark surveys (issue #168).

The run itself is the caller's: any CSLC stack over the San Luis Field Division,
processed by `dolphin run`. This harness reads its displacement rasters, samples
them at every benchmark pixel and scores the survey-epoch changes
(`benchmark_survey.py`). The acquisition dates come from `--dates-file`, one ISO
date per line, reference date first, because the displacement rasters do not
carry them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import rasterio

import benchmark_survey as survey
import gps_ground_truth as gps

ROOT = Path(__file__).resolve().parent.parent


def read_dates(path: Path) -> list[dt.date]:
    dates = [dt.date.fromisoformat(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if any(later <= earlier for earlier, later in zip(dates, dates[1:])):
        raise ValueError(f"acquisition dates in {path} are not strictly increasing")
    return dates


def displacement_paths(work_directory: Path) -> list[Path]:
    """List `displacement_<index>.tif` in index order, at any index width."""
    indexed = [
        (int(match.group(1)), path)
        for path in work_directory.glob("displacement_*.tif")
        if (match := re.fullmatch(r"displacement_(\d+)\.tif", path.name))
    ]
    return [path for _, path in sorted(indexed)]


def window_mean(band: np.ndarray, pixel: tuple[int, int], size: int, fraction: float) -> float:
    """Window mean at a pixel, or NaN where too few of its pixels are finite."""
    try:
        return gps.window_stats(band, pixel[0], pixel[1], size, fraction).mean
    except gps.NotEvaluable:
        return math.nan


def benchmark_pixel(dataset: rasterio.DatasetReader, benchmark: survey.Benchmark, size: int) -> tuple[int, int]:
    row, col = gps.station_pixel(dataset, benchmark.longitude, benchmark.latitude)
    half = size // 2
    if min(row, col) < half or row + half >= dataset.height or col + half >= dataset.width:
        raise gps.NotEvaluable(f"{size}x{size} benchmark window is outside the raster")
    return row, col


def raster_sampler(
    paths: Sequence[Path],
    dataset: rasterio.DatasetReader,
    recipe: dict[str, Any],
    benchmarks: Sequence[survey.Benchmark],
    los_up_at: Callable[[int, int], float],
    coherence: np.ndarray | None,
) -> survey.Sampler:
    """Sample displacement rasters (secondary epochs, meters) at every benchmark.

    Rasters are read one at a time, so a stack of a thousand dates over a whole
    burst never sits in memory. A band whose window is mostly masked contributes
    NaN, which the epoch-window mean skips; only a benchmark off the raster is
    refused outright.
    """
    size = recipe["primary_window"]
    fraction = recipe["minimum_finite_fraction"]
    pixels: dict[str, tuple[int, int]] = {}
    refused: dict[str, str] = {}
    for benchmark in benchmarks:
        try:
            pixels[survey.benchmark_id(benchmark)] = benchmark_pixel(dataset, benchmark, size)
        except gps.NotEvaluable as error:
            refused[survey.benchmark_id(benchmark)] = str(error)
    series = {identifier: [0.0] for identifier in pixels}
    for path in paths:
        with rasterio.open(path) as band_dataset:
            band = band_dataset.read(1).astype(float)
        for identifier, pixel in pixels.items():
            series[identifier].append(window_mean(band, pixel, size, fraction) * 1000.0)

    def sample(benchmark: survey.Benchmark) -> survey.BenchmarkSample:
        identifier = survey.benchmark_id(benchmark)
        if identifier in refused:
            raise gps.NotEvaluable(refused[identifier])
        row, col = pixels[identifier]
        coherence_mean = None if coherence is None else window_mean(coherence, (row, col), size, fraction)
        return survey.BenchmarkSample(np.array(series[identifier]), los_up_at(row, col), [row, col], coherence_mean)

    return sample


def read_optional_raster(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    with rasterio.open(path) as dataset:
        return dataset.read(1).astype(float)


def score_run(args: argparse.Namespace) -> dict[str, Any]:
    recipe = json.loads(args.recipe.read_text())
    survey.verify_workbook(args.workbook, recipe["workbook"]["sha256"])
    labels, benchmarks = survey.parse_benchmarks(
        survey.read_sheet_rows(args.workbook, recipe["workbook"]["sheet"])
    )
    dates = read_dates(args.dates_file)
    paths = displacement_paths(args.work_directory)
    if len(paths) != len(dates) - 1:
        raise gps.NotEvaluable(
            f"{len(paths)} displacement rasters in {args.work_directory}; {len(dates)} dates need {len(dates) - 1}"
        )
    coherence = read_optional_raster(args.work_directory / "temporal_coherence.tif")
    with rasterio.open(paths[0]) as dataset:
        grid = {"shape": [dataset.height, dataset.width], "crs": str(dataset.crs), "transform": list(dataset.transform)[:6]}

        def los_up_at(row: int, col: int) -> float:
            return float(gps.los_at_output_pixel(args.static, dataset, row, col)[2])

        sampler = raster_sampler(paths, dataset, recipe, benchmarks, los_up_at, coherence)
        result = survey.score_benchmarks(recipe, labels, benchmarks, dates, sampler)
    return {
        "schema": "dolphinrust-benchmark-survey/1",
        "created_at": datetime.now(UTC).isoformat(),
        "cohort_id": recipe["cohort_id"],
        "units": "millimeters_ground_to_sensor_los",
        "sign_convention": "negative_is_motion_away_from_sensor",
        "thresholds": recipe["thresholds"],
        "context": {
            "work_directory": str(args.work_directory),
            "static": str(args.static),
            "workbook": str(args.workbook),
            "workbook_sha256": recipe["workbook"]["sha256"],
            "acquisition_dates": [date.isoformat() for date in dates],
            "grid": grid,
        },
        "limitations": [
            "motion is assumed vertical; horizontal benchmark motion is not modeled",
            "survey epochs carry no day, so each is compared over its declared window",
            "survey precision is not published with the workbook and is not propagated",
        ],
        **result,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=ROOT / "validation" / "dwr_aqueduct_slfd.json")
    parser.add_argument("--workbook", type=Path, required=True, help="the pinned DWR survey .xlsx")
    parser.add_argument("--work-directory", type=Path, required=True, help="a finished dolphin run")
    parser.add_argument("--static", type=Path, required=True, help="CSLC-S1-STATIC product for the LOS")
    parser.add_argument("--dates-file", type=Path, required=True, help="acquisition dates, one per line")
    parser.add_argument("--output", type=Path, required=True, help="where to write the JSON result")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        payload = score_run(args)
    except gps.NotEvaluable as error:
        payload = {"schema": "dolphinrust-benchmark-survey/1", "status": "not_evaluable", "reason": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(gps.json_safe(payload), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": payload["status"], "output": str(args.output)}))
    exit_code = {"pass": 0, "not_evaluable": 2}.get(payload["status"], 1)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()

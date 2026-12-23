#!/usr/bin/env python
"""Score InSAR displacement against repeat benchmark-elevation surveys (issue #168).

The truth set is DWR's California Aqueduct Subsidence Study, San Luis Field
Division: hundreds of canal benchmarks with an elevation per survey epoch. It is
a survey, independent of InSAR and of GNSS time series, so it complements
`gps_ground_truth.py`.

The comparison, per epoch pair:

- **Survey change.** Elevation at the epoch minus elevation at the base epoch,
  the first scorable epoch the InSAR stack covers. Benchmarks missing either
  survey drop out of that pair only.
- **Projection.** Motion is taken as purely vertical: canal subsidence here is
  aquifer compaction. The vertical change is projected onto the LOS by the up
  component of the ground-to-sensor unit vector. Horizontal motion is a stated
  limitation, not modeled.
- **Timing.** Epoch labels give a month, a season or only a year, never a day.
  The recipe declares a date window per label. The InSAR value for an epoch is
  the mean over the acquisitions inside that window, and labels whose window
  exceeds `max_epoch_window_days` are refused.
- **Reference.** InSAR is relative to an arbitrary pixel and the survey is not,
  so the median InSAR-minus-survey difference is removed per pair before scoring.
  The median keeps one unwrapping error from moving the reference.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
import xml.etree.ElementTree as ElementTree
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from gps_ground_truth import NotEvaluable, tls_line

MAIN_NAMESPACE = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELATIONSHIP_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
PACKAGE_RELATIONSHIP = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"
IDENTITY_COLUMNS = ["MEMO", "Latitude", "Longitude", "Mile", "Side", "Date", "Initial"]


@dataclass(frozen=True)
class Benchmark:
    memo: str
    latitude: float
    longitude: float
    mile: float | None
    side: str
    elevations_m: dict[str, float]
    sheet_row: int | None = None


@dataclass(frozen=True)
class BenchmarkSample:
    """InSAR LOS series (mm, one value per acquisition) at a benchmark pixel."""

    series_mm: np.ndarray
    los_up: float
    pixel: list[int]
    temporal_coherence: float | None


Sampler = Callable[[Benchmark], BenchmarkSample]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_workbook(path: Path, expected_sha256: str) -> None:
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise NotEvaluable(f"survey workbook sha256 {digest} does not match the pinned {expected_sha256}")


def column_index(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference)
    if letters is None:
        raise ValueError(f"cell reference has no column: {reference}")
    return sum(26**power * (ord(letter) - 64) for power, letter in enumerate(reversed(letters.group()))) - 1


def cell_text(cell: ElementTree.Element, shared: list[str]) -> str | None:
    match cell.get("t"):
        case "s":
            return shared[int(cell.findtext(f"{MAIN_NAMESPACE}v", "0"))]
        case "inlineStr":
            return "".join(text.text or "" for text in cell.iter(f"{MAIN_NAMESPACE}t"))
        case _:
            return cell.findtext(f"{MAIN_NAMESPACE}v")


def read_sheet_rows(path: Path, sheet: str) -> list[list[str | None]]:
    """Read one worksheet of an .xlsx as rows of cell text, with the standard library.

    Missing cells come back as `None` at their column position.
    """
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            strings = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [
                "".join(text.text or "" for text in item.iter(f"{MAIN_NAMESPACE}t"))
                for item in strings.findall(f"{MAIN_NAMESPACE}si")
            ]
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.get("Id"): item.get("Target", "") for item in relationships.iter(PACKAGE_RELATIONSHIP)}
        sheets = {item.get("name"): targets[item.get(RELATIONSHIP_ID)] for item in workbook.iter(f"{MAIN_NAMESPACE}sheet")}
        if sheet not in sheets:
            raise NotEvaluable(f"survey workbook has no sheet {sheet!r}")
        target = sheets[sheet].removeprefix("/").removeprefix("xl/")
        worksheet = ElementTree.fromstring(archive.read(f"xl/{target}"))
    rows = []
    for row in worksheet.iter(f"{MAIN_NAMESPACE}row"):
        cells = {column_index(cell.get("r", "")): cell_text(cell, shared) for cell in row.findall(f"{MAIN_NAMESPACE}c")}
        rows.append([cells.get(index) for index in range(max(cells, default=-1) + 1)])
    return rows


def optional_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    return float(value)


def parse_benchmarks(rows: list[list[str | None]]) -> tuple[list[str], list[Benchmark]]:
    """Split the survey sheet into epoch labels and benchmarks.

    The identity columns are found by name; every column after `Initial` is a
    survey epoch, labeled as the workbook labels it.
    """
    if not rows:
        raise NotEvaluable("survey sheet is empty")
    header = [(value or "").strip() for value in rows[0]]
    missing = [name for name in IDENTITY_COLUMNS if name not in header]
    if missing:
        raise NotEvaluable(f"survey sheet lacks columns {missing}")
    position = {name: header.index(name) for name in IDENTITY_COLUMNS}
    epochs = [(index, label) for index, label in enumerate(header) if index > position["Initial"] and label]
    benchmarks = []
    for sheet_row, row in enumerate(rows[1:], start=2):
        padded = row + [None] * (len(header) - len(row))
        latitude = optional_float(padded[position["Latitude"]])
        longitude = optional_float(padded[position["Longitude"]])
        if latitude is None or longitude is None:
            continue
        elevations = {
            label: float(padded[index])
            for index, label in epochs
            if optional_float(padded[index]) is not None
        }
        benchmarks.append(
            Benchmark(
                memo=(padded[position["MEMO"]] or "").strip(),
                latitude=latitude,
                longitude=longitude,
                mile=optional_float(padded[position["Mile"]]),
                side=(padded[position["Side"]] or "").strip(),
                elevations_m=elevations,
                sheet_row=sheet_row,
            )
        )
    return [label for _, label in epochs], benchmarks


def benchmark_id(benchmark: Benchmark) -> str:
    """Identify a benchmark by its sheet row, mile, side and memo.

    Mile, side and memo alone repeat in the San Luis workbook (14 collisions), so
    the sheet row keeps each benchmark distinct.
    """
    if benchmark.sheet_row is None:
        return benchmark.memo
    mile = "" if benchmark.mile is None else f"{benchmark.mile:.2f}"
    return f"row {benchmark.sheet_row}: {mile}{benchmark.side} {benchmark.memo}"


def scorable_epochs(recipe: dict[str, Any], labels: Sequence[str]) -> list[tuple[str, tuple[dt.date, dt.date]]]:
    """Return the workbook epochs with a declared window no longer than the maximum."""
    output = []
    for label in labels:
        window = recipe["epoch_windows"].get(label)
        if window is None:
            continue
        start, end = (dt.date.fromisoformat(value) for value in window)
        if (end - start).days + 1 <= recipe["max_epoch_window_days"]:
            output.append((label, (start, end)))
    return output


def excluded_epochs(recipe: dict[str, Any], labels: Sequence[str]) -> dict[str, str]:
    """Explain each declared epoch whose survey window is too long to score."""
    output = {}
    for label in labels:
        window = recipe["epoch_windows"].get(label)
        if window is None:
            continue
        start, end = (dt.date.fromisoformat(value) for value in window)
        span = (end - start).days + 1
        if span > recipe["max_epoch_window_days"]:
            output[label] = f"survey window spans {span} days; maximum is {recipe['max_epoch_window_days']}"
    return output


def vertical_to_los_mm(delta_up_m: float, los_up: float) -> float:
    """Project a vertical change (m) onto the ground-to-sensor LOS, in mm."""
    return delta_up_m * los_up * 1000.0


def insar_epoch_value(
    series_mm: np.ndarray, dates: Sequence[dt.date], window: tuple[dt.date, dt.date]
) -> float | None:
    """Mean InSAR value over the acquisitions inside a survey window."""
    inside = np.array([window[0] <= date <= window[1] for date in dates], dtype=bool)
    values = np.asarray(series_mm, dtype=float)[inside]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(values.mean())


def score_epoch_pair(
    survey_los_mm: np.ndarray,
    insar_mm: np.ndarray,
    thresholds: dict[str, float],
    minimum_benchmarks: int,
) -> dict[str, Any]:
    """Score survey-minus-base LOS changes against InSAR changes at the same benchmarks."""
    truth = np.asarray(survey_los_mm, dtype=float)
    estimate = np.asarray(insar_mm, dtype=float)
    if truth.shape != estimate.shape or truth.ndim != 1:
        raise ValueError("survey and InSAR changes must be equal-length vectors")
    if truth.size < minimum_benchmarks:
        raise NotEvaluable(f"{truth.size} benchmarks in the pair; requires {minimum_benchmarks}")
    offset = float(np.median(estimate - truth))
    referenced = estimate - offset
    residual = referenced - truth
    correlation = float(np.corrcoef(truth, referenced)[0, 1]) if np.ptp(truth) > 0 and np.ptp(referenced) > 0 else math.nan
    if not math.isfinite(correlation):
        raise NotEvaluable("survey/InSAR correlation is undefined for a constant change")
    tls_slope, tls_intercept = tls_line(truth, referenced)
    rmse = float(np.sqrt(np.mean(residual**2)))
    passed = (
        rmse <= thresholds["rmse_mm_max"]
        and thresholds["tls_slope_min"] <= tls_slope <= thresholds["tls_slope_max"]
        and correlation >= thresholds["correlation_min"]
    )
    return {
        "status": "pass" if passed else "fail",
        "benchmark_count": int(truth.size),
        "reference_offset_mm": offset,
        "rmse_mm": rmse,
        "mae_mm": float(np.mean(np.abs(residual))),
        "max_abs_residual_mm": float(np.max(np.abs(residual))),
        "bias_mm": float(np.mean(residual)),
        "correlation": correlation,
        "tls_slope": tls_slope,
        "tls_intercept_mm": tls_intercept,
        "survey_range_mm": float(np.ptp(truth)),
    }


def sample_benchmarks(
    benchmarks: Sequence[Benchmark], sampler: Sampler
) -> tuple[dict[str, tuple[Benchmark, BenchmarkSample]], dict[str, str]]:
    sampled: dict[str, tuple[Benchmark, BenchmarkSample]] = {}
    skipped: dict[str, str] = {}
    for benchmark in benchmarks:
        identifier = benchmark_id(benchmark)
        try:
            sampled[identifier] = (benchmark, sampler(benchmark))
        except NotEvaluable as error:
            skipped[identifier] = str(error)
    return sampled, skipped


def covered_epochs(
    epochs: Sequence[tuple[str, tuple[dt.date, dt.date]]], dates: Sequence[dt.date]
) -> tuple[list[tuple[str, tuple[dt.date, dt.date]]], dict[str, str]]:
    covered = [(label, window) for label, window in epochs if any(window[0] <= date <= window[1] for date in dates)]
    covered_labels = {label for label, _ in covered}
    uncovered = {
        label: "no InSAR acquisition inside the survey window"
        for label, _ in epochs
        if label not in covered_labels
    }
    return covered, uncovered


def score_pair(
    recipe: dict[str, Any],
    sampled: dict[str, tuple[Benchmark, BenchmarkSample]],
    dates: Sequence[dt.date],
    base: tuple[str, tuple[dt.date, dt.date]],
    target: tuple[str, tuple[dt.date, dt.date]],
) -> dict[str, Any]:
    survey_los: dict[str, float] = {}
    insar: dict[str, float] = {}
    for identifier, (benchmark, sample) in sampled.items():
        if base[0] not in benchmark.elevations_m or target[0] not in benchmark.elevations_m:
            continue
        base_value = insar_epoch_value(sample.series_mm, dates, base[1])
        target_value = insar_epoch_value(sample.series_mm, dates, target[1])
        if base_value is None or target_value is None:
            continue
        delta_up = benchmark.elevations_m[target[0]] - benchmark.elevations_m[base[0]]
        survey_los[identifier] = vertical_to_los_mm(delta_up, sample.los_up)
        insar[identifier] = target_value - base_value
    identifiers = sorted(survey_los)
    try:
        metrics = score_epoch_pair(
            np.array([survey_los[key] for key in identifiers]),
            np.array([insar[key] for key in identifiers]),
            recipe["thresholds"],
            recipe["minimum_benchmarks"],
        )
    except NotEvaluable as error:
        metrics = {"status": "not_evaluable", "reason": str(error), "benchmark_count": len(identifiers)}
    return {**metrics, "survey_los_mm": survey_los, "insar_los_mm": insar}


def overall_status(pairs: dict[str, dict[str, Any]]) -> str:
    statuses = {pair["status"] for pair in pairs.values()}
    if "fail" in statuses:
        return "fail"
    if not statuses or "not_evaluable" in statuses:
        return "not_evaluable"
    return "pass"


def score_benchmarks(
    recipe: dict[str, Any],
    labels: Sequence[str],
    benchmarks: Sequence[Benchmark],
    dates: Sequence[dt.date],
    sampler: Sampler,
) -> dict[str, Any]:
    """Score every covered survey epoch against the first covered one."""
    epochs, uncovered = covered_epochs(scorable_epochs(recipe, labels), dates)
    excluded = {**excluded_epochs(recipe, labels), **uncovered}
    if len(epochs) < 2:
        raise NotEvaluable(f"{len(epochs)} survey epochs fall inside the InSAR stack; requires 2")
    sampled, skipped = sample_benchmarks(benchmarks, sampler)
    base = epochs[0]
    for identifier, (benchmark, _) in list(sampled.items()):
        if base[0] not in benchmark.elevations_m:
            skipped[identifier] = f"not surveyed at base epoch {base[0]}"
            del sampled[identifier]
    pairs = {target[0]: score_pair(recipe, sampled, dates, base, target) for target in epochs[1:]}
    return {
        "status": overall_status(pairs),
        "base_epoch": base[0],
        "epoch_windows": {label: [start.isoformat(), end.isoformat()] for label, (start, end) in epochs},
        "excluded_epochs": excluded,
        "skipped_benchmarks": skipped,
        "sampled_benchmarks": {
            identifier: {
                "latitude": benchmark.latitude,
                "longitude": benchmark.longitude,
                "pixel": sample.pixel,
                "los_up": sample.los_up,
                "temporal_coherence": sample.temporal_coherence,
            }
            for identifier, (benchmark, sample) in sampled.items()
        },
        "epoch_pairs": pairs,
    }

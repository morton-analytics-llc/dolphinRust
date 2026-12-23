from __future__ import annotations

import datetime as dt
import json
import math
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import benchmark_survey as survey
import gps_ground_truth as gps
import run_benchmark_survey as runner

RECIPE = Path(__file__).resolve().parents[1] / "dwr_aqueduct_slfd.json"
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RELATIONSHIPS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def cell(reference: str, value: object, shared: list[str]) -> str:
    if isinstance(value, str):
        shared.append(value)
        return f'<c r="{reference}" t="s"><v>{len(shared) - 1}</v></c>'
    return f'<c r="{reference}"><v>{value}</v></c>'


def write_workbook(path: Path, rows: list[list[tuple[str, object]]]) -> None:
    """Write a minimal SpreadsheetML workbook: one data sheet, then a Metadata sheet."""
    shared: list[str] = []
    sheet_rows = "".join(
        f'<row r="{index + 1}">' + "".join(cell(ref, value, shared) for ref, value in row) + "</row>"
        for index, row in enumerate(rows)
    )
    strings = "".join(f"<si><t>{text}</t></si>" for text in shared)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{MAIN}" xmlns:r="{RELATIONSHIPS}"><sheets>'
            '<sheet name="SLFD-NGVD29" sheetId="1" r:id="rId1"/>'
            '<sheet name="Metadata" sheetId="2" r:id="rId2"/>'
            "</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{MAIN}"><sheetData>{sheet_rows}</sheetData></worksheet>',
        )
        archive.writestr(
            "xl/worksheets/sheet2.xml",
            f'<worksheet xmlns="{MAIN}"><sheetData><row r="1">'
            '<c r="A1" t="inlineStr"><is><t>Elevation Units: Meters</t></is></c>'
            "</row></sheetData></worksheet>",
        )
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{MAIN}">{strings}</sst>')


HEADER = [
    ("A1", "MEMO"),
    ("B1", "Latitude"),
    ("C1", "Longitude"),
    ("D1", "Mile"),
    ("E1", "Side"),
    ("F1", "Date"),
    ("G1", "Initial"),
    ("H1", "2017"),
    ("I1", "Jan 2019"),
    ("J1", "Jan 2020"),
]


def scoring_recipe() -> dict:
    return {
        "max_epoch_window_days": 92,
        "minimum_benchmarks": 3,
        "epoch_windows": {
            "2017": ["2017-01-01", "2017-12-31"],
            "Jan 2019": ["2019-01-01", "2019-01-31"],
            "Jan 2020": ["2020-01-01", "2020-01-31"],
        },
        "thresholds": {
            "rmse_mm_max": 20.0,
            "tls_slope_min": 0.85,
            "tls_slope_max": 1.15,
            "correlation_min": 0.9,
        },
    }


class SurveyWorkbookContract(unittest.TestCase):
    def test_parser_reads_named_columns_and_leaves_unsurveyed_epochs_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "survey.xlsx"
            write_workbook(
                path,
                [
                    HEADER,
                    [
                        ("A2", "POLE LINE RD"),
                        ("B2", "+36.904700247"),
                        ("C2", -120.808581072),
                        ("D2", 88.51),
                        ("E2", "R"),
                        ("G2", 104.059),
                        ("H2", 103.548),
                        ("J2", 103.521),
                    ],
                ],
            )
            labels, benchmarks = survey.parse_benchmarks(
                survey.read_sheet_rows(path, "SLFD-NGVD29")
            )
            metadata = survey.read_sheet_rows(path, "Metadata")
        self.assertEqual(labels, ["2017", "Jan 2019", "Jan 2020"])
        self.assertEqual(len(benchmarks), 1)
        benchmark = benchmarks[0]
        self.assertEqual(benchmark.memo, "POLE LINE RD")
        self.assertAlmostEqual(benchmark.latitude, 36.904700247, places=12)
        self.assertAlmostEqual(benchmark.longitude, -120.808581072, places=12)
        self.assertEqual(benchmark.side, "R")
        self.assertEqual(benchmark.elevations_m, {"2017": 103.548, "Jan 2020": 103.521})
        self.assertEqual(survey.benchmark_id(benchmark), "row 2: 88.51R POLE LINE RD")
        self.assertEqual(metadata, [["Elevation Units: Meters"]])

    def test_workbook_digest_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "survey.xlsx"
            write_workbook(path, [HEADER])
            with self.assertRaisesRegex(gps.NotEvaluable, "sha256"):
                survey.verify_workbook(path, "0" * 64)

    def test_pinned_recipe_declares_seasonal_windows_for_the_sentinel_epochs(self) -> None:
        recipe = json.loads(RECIPE.read_text())
        self.assertEqual(recipe["schema"], "dolphinrust-benchmark-survey-recipe/1")
        self.assertRegex(recipe["workbook"]["sha256"], "^[0-9a-f]{64}$")
        scored = survey.scorable_epochs(recipe, list(recipe["epoch_windows"]))
        self.assertEqual(
            [label for label, _ in scored],
            [
                "Mar 2015",
                "Spring 2018",
                "Jan 2019",
                "Aug 2020",
                "Jan-Feb 2021",
                "Jan-Feb 2022",
                "Jan 2023",
                "Jan 2024",
                "Jan 2025",
            ],
        )


class SurveyScoringContract(unittest.TestCase):
    def test_vertical_change_projects_onto_los_by_the_up_component(self) -> None:
        # A pure 0.1 m subsidence at 40 degrees incidence moves the ground away
        # from the sensor by 100 cos(40) mm, negative by the harness convention.
        los_up = math.cos(math.radians(40.0))
        self.assertAlmostEqual(
            survey.vertical_to_los_mm(-0.1, los_up), -76.60444431189780, places=9
        )

    def test_epoch_value_is_the_mean_over_acquisitions_in_the_window(self) -> None:
        dates = [dt.date(2019, 1, 1), dt.date(2019, 1, 13), dt.date(2019, 1, 25), dt.date(2019, 2, 6)]
        series = np.array([0.0, -3.0, -6.0, -9.0])
        window = (dt.date(2019, 1, 10), dt.date(2019, 1, 31))
        self.assertAlmostEqual(survey.insar_epoch_value(series, dates, window), -4.5)
        empty = (dt.date(2019, 3, 1), dt.date(2019, 3, 31))
        self.assertIsNone(survey.insar_epoch_value(series, dates, empty))

    def test_median_reference_offset_is_removed_exactly(self) -> None:
        survey_mm = np.array([-80.0, -40.0, -10.0, 0.0, -120.0])
        insar_mm = survey_mm + 12.5
        metrics = survey.score_epoch_pair(survey_mm, insar_mm, scoring_recipe()["thresholds"], 3)
        self.assertAlmostEqual(metrics["reference_offset_mm"], 12.5, places=9)
        self.assertAlmostEqual(metrics["rmse_mm"], 0.0, places=9)
        self.assertAlmostEqual(metrics["tls_slope"], 1.0, places=9)
        self.assertAlmostEqual(metrics["correlation"], 1.0, places=9)
        self.assertEqual(metrics["benchmark_count"], 5)
        self.assertEqual(metrics["status"], "pass")

    def test_one_unwrapping_outlier_moves_the_rmse_not_the_reference(self) -> None:
        survey_mm = np.array([-80.0, -40.0, -10.0, 0.0, -120.0])
        insar_mm = survey_mm + 12.5
        insar_mm[1] += 100.0
        metrics = survey.score_epoch_pair(survey_mm, insar_mm, scoring_recipe()["thresholds"], 3)
        self.assertAlmostEqual(metrics["reference_offset_mm"], 12.5, places=9)
        self.assertAlmostEqual(metrics["rmse_mm"], 100.0 / math.sqrt(5.0), places=9)
        self.assertAlmostEqual(metrics["max_abs_residual_mm"], 100.0, places=9)
        self.assertEqual(metrics["status"], "fail")

    def test_too_few_benchmarks_is_not_evaluable(self) -> None:
        with self.assertRaisesRegex(gps.NotEvaluable, "benchmarks"):
            survey.score_epoch_pair(np.array([-1.0, -2.0]), np.array([-1.0, -2.0]), scoring_recipe()["thresholds"], 3)

    def test_scores_cumulative_survey_change_from_the_first_covered_epoch(self) -> None:
        # Four benchmarks subsiding at known rates, one acquisition per 12 days
        # through 2019-2020. The InSAR series is the exact vertical motion seen
        # along a 40 degree LOS plus a per-benchmark constant (an arbitrary
        # spatial reference). The year-long 2017 epoch is refused, and the
        # benchmark without a Jan 2019 survey drops out of that pair only.
        los_up = math.cos(math.radians(40.0))
        rates_m_per_day = {"A": -0.0002, "B": -0.0001, "C": -0.00005, "D": 0.0, "E": -0.0003}
        dates = [dt.date(2019, 1, 1) + dt.timedelta(days=12 * index) for index in range(62)]
        # Each survey falls on the mean date of the acquisitions inside its
        # window (days 0, 12, 24 and days 372, 384 after 2019-01-01).
        survey_day = {"Jan 2019": 12, "Jan 2020": 378}
        benchmarks = []
        for memo, rate in rates_m_per_day.items():
            elevations = {label: 100.0 + rate * day for label, day in survey_day.items()}
            elevations["2017"] = 100.5
            if memo == "E":
                del elevations["Jan 2019"]
            benchmarks.append(survey.Benchmark(memo, 36.0, -120.0, None, "R", elevations))

        def sampler(benchmark: survey.Benchmark) -> survey.BenchmarkSample:
            rate = rates_m_per_day[benchmark.memo]
            days = np.array([(date - dt.date(2019, 1, 1)).days for date in dates], dtype=float)
            series_mm = survey.vertical_to_los_mm(rate, los_up) * days + 3.0
            return survey.BenchmarkSample(series_mm, los_up, [0, 0], 1.0)

        result = survey.score_benchmarks(
            scoring_recipe(), ["2017", "Jan 2019", "Jan 2020"], benchmarks, dates, sampler
        )
        self.assertEqual(result["base_epoch"], "Jan 2019")
        self.assertEqual(result["status"], "pass")
        self.assertEqual(
            result["excluded_epochs"],
            {"2017": "survey window spans 365 days; maximum is 92"},
        )
        pair = result["epoch_pairs"]["Jan 2020"]
        self.assertEqual(pair["benchmark_count"], 4)
        self.assertAlmostEqual(pair["rmse_mm"], 0.0, places=9)
        self.assertAlmostEqual(pair["reference_offset_mm"], 0.0, places=9)
        self.assertAlmostEqual(pair["tls_slope"], 1.0, places=9)
        expected_a = survey.vertical_to_los_mm(-0.0002 * 366, los_up)
        self.assertAlmostEqual(pair["survey_los_mm"]["A"], expected_a, places=9)
        self.assertEqual(result["skipped_benchmarks"], {"E": "not surveyed at base epoch Jan 2019"})

    def test_benchmark_outside_the_raster_is_skipped_with_its_reason(self) -> None:
        dates = [dt.date(2019, 1, 1) + dt.timedelta(days=12 * index) for index in range(62)]
        benchmarks = [
            survey.Benchmark(memo, 36.0, -120.0, None, "R", {"Jan 2019": 100.0, "Jan 2020": 100.0 - step})
            for memo, step in [("A", 0.01), ("B", 0.02), ("C", 0.03), ("TYPO", 0.04)]
        ]

        def sampler(benchmark: survey.Benchmark) -> survey.BenchmarkSample:
            if benchmark.memo == "TYPO":
                raise gps.NotEvaluable("station coordinate lies outside displacement raster")
            step_mm = {"A": -10.0, "B": -20.0, "C": -30.0}[benchmark.memo]
            series_mm = np.array([0.0 if date.year == 2019 else step_mm for date in dates])
            return survey.BenchmarkSample(series_mm + 7.0, 1.0, [0, 0], None)

        result = survey.score_benchmarks(
            scoring_recipe(), ["Jan 2019", "Jan 2020"], benchmarks, dates, sampler
        )
        self.assertEqual(
            result["skipped_benchmarks"],
            {"TYPO": "station coordinate lies outside displacement raster"},
        )
        pair = result["epoch_pairs"]["Jan 2020"]
        self.assertEqual(pair["benchmark_count"], 3)
        self.assertAlmostEqual(pair["rmse_mm"], 0.0, places=9)
        self.assertEqual(result["status"], "pass")

    def test_constant_survey_change_is_not_evaluable_rather_than_scored(self) -> None:
        dates = [dt.date(2019, 1, 1) + dt.timedelta(days=12 * index) for index in range(62)]
        benchmarks = [
            survey.Benchmark(memo, 36.0, -120.0, None, "R", {"Jan 2019": 100.0, "Jan 2020": 99.99})
            for memo in ["A", "B", "C"]
        ]

        def sampler(benchmark: survey.Benchmark) -> survey.BenchmarkSample:
            return survey.BenchmarkSample(np.zeros(len(dates)), 1.0, [0, 0], None)

        result = survey.score_benchmarks(
            scoring_recipe(), ["Jan 2019", "Jan 2020"], benchmarks, dates, sampler
        )
        self.assertEqual(result["status"], "not_evaluable")
        self.assertEqual(result["epoch_pairs"]["Jan 2020"]["status"], "not_evaluable")



class RasterSamplerContract(unittest.TestCase):
    def test_sampler_reads_the_window_mean_series_at_the_benchmark_pixel(self) -> None:
        # A 5x5 grid of 1-degree pixels; the benchmark sits in the centre pixel.
        # Its 3x3 window holds -1, -2 mm (plus one NaN) in the two secondary
        # epochs, and the reference epoch is the implicit zero.
        transform = from_origin(-122.5, 38.5, 1.0, 1.0)
        bands = np.zeros((2, 5, 5))
        bands[0, 1:4, 1:4] = -0.001
        bands[1, 1:4, 1:4] = -0.002
        bands[1, 1, 1] = np.nan
        benchmarks = [
            survey.Benchmark("A", 36.0, -120.0, None, "R", {}),
            survey.Benchmark("TYPO", 39.9, -120.0, None, "R", {}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"displacement_{index:02}.tif" for index in range(2)]
            for path, band in zip(paths, bands, strict=True):
                with rasterio.open(
                    path, "w", driver="GTiff", height=5, width=5, count=1, dtype="float32",
                    crs="EPSG:4326", transform=transform,
                ) as dataset:
                    dataset.write(band.astype(np.float32), 1)
            with rasterio.open(paths[0]) as dataset:
                sampler = runner.raster_sampler(
                    paths,
                    dataset,
                    {"primary_window": 3, "minimum_finite_fraction": 0.5},
                    benchmarks,
                    lambda row, col: 0.75,
                    None,
                )
                inside = sampler(benchmarks[0])
                with self.assertRaisesRegex(gps.NotEvaluable, "outside"):
                    sampler(benchmarks[1])
        self.assertEqual(inside.pixel, [2, 2])
        self.assertEqual(inside.los_up, 0.75)
        np.testing.assert_allclose(inside.series_mm, [0.0, -1.0, -2.0], atol=1e-6)
        self.assertIsNone(inside.temporal_coherence)

    def test_displacement_rasters_are_ordered_by_index_past_one_hundred(self) -> None:
        # The workflow names rasters `displacement_{index:02}`, so a stack of more
        # than 101 dates has three-digit names that sort before `_11` as text.
        with tempfile.TemporaryDirectory() as directory:
            for index in [9, 10, 99, 100, 101]:
                (Path(directory) / f"displacement_{index:02}.tif").touch()
            (Path(directory) / "displacement_variance_00.tif").touch()
            names = [path.name for path in runner.displacement_paths(Path(directory))]
        self.assertEqual(
            names,
            [
                "displacement_09.tif",
                "displacement_10.tif",
                "displacement_99.tif",
                "displacement_100.tif",
                "displacement_101.tif",
            ],
        )

    def test_dates_file_must_match_the_displacement_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dates.txt"
            path.write_text("2019-01-01\n2019-01-13\n\n2019-01-25\n")
            self.assertEqual(
                runner.read_dates(path),
                [dt.date(2019, 1, 1), dt.date(2019, 1, 13), dt.date(2019, 1, 25)],
            )
            path.write_text("2019-01-13\n2019-01-01\n")
            with self.assertRaisesRegex(ValueError, "increasing"):
                runner.read_dates(path)


if __name__ == "__main__":
    unittest.main()

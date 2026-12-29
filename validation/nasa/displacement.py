"""Run dolphin with OPERA DISP-S1's production settings on a local CSLC stack.

`reference` writes one configuration from DISP-S1's algorithm parameters file
and runs dolphin on it; the engine is run on the same settings by `ours`, and
`compare` scores every stage both write. The production tiling (5 x 5 tiles, 400
pixel overlap) is made for a full OPERA frame, so a scene smaller than one
tile's overlap is unwrapped as a single tile, by both.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import yaml

DISPLACEMENT_SECTIONS = (
    "ps_options", "phase_linking", "interferogram_network",
    "unwrap_options", "timeseries_options",
)


def settings(args):
    parameters = yaml.safe_load(Path(args.parameters).read_text())
    config = {name: parameters[name] for name in DISPLACEMENT_SECTIONS}
    config["output_options"] = {"strides": parameters["output_options"]["strides"]}
    config["unwrap_options"]["snaphu_options"].update(ntiles=[1, 1], tile_overlap=[0, 0])
    config["unwrap_options"]["n_parallel_jobs"] = args.jobs
    files = sorted(Path(args.cslc).glob("*.h5"), key=lambda p: p.name.split("_")[4])
    config["cslc_file_list"] = [str(p) for p in files[: args.dates]]
    config["input_options"] = {"subdataset": "/data/VV", "wavelength": 0.05546576}
    return config


def reference(args):
    config = settings(args)
    config["work_directory"] = str(Path(args.work).resolve())
    config["worker_settings"] = {"threads_per_worker": args.threads, "n_parallel_bursts": 1}
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    from dolphin.workflows.config import DisplacementWorkflow
    from dolphin.workflows.displacement import run

    if args.unrounded:
        import dolphin.io._utils

        dolphin.io._utils.round_mantissa = lambda *_args, **_kwargs: None
    workflow = DisplacementWorkflow.model_validate(config)
    workflow.to_yaml(work / "config.yaml")
    run(workflow)


def ours(args):
    config = settings(args)
    # DISP-S1 always selects persistent scatterers; the engine asks.
    config["ps_options"]["enabled"] = True
    # The stack is OPERA's own CSLC, which the engine takes only when told to.
    config["input_options"]["input_type"] = "opera_cslc"
    # It always fits a velocity as well, from the finished time series.
    config["timeseries_options"]["run_velocity"] = True
    config["phase_linking"]["write_phase_similarity"] = True
    config["work_directory"] = str(Path(args.work).resolve())
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    subprocess.run([args.binary, "run", "--config", str(work / "config.yaml")],
                   check=True, env={**os.environ, "RUST_LOG": "info"})


def read(path):
    import rasterio

    with rasterio.open(path) as src:
        return src.read(1)


def difference(name, ours, reference, valid):
    error = np.abs(ours[valid] - reference[valid])
    correlation = np.corrcoef(ours[valid], reference[valid])[0, 1]
    p50, p95, p99 = np.percentile(error, [50, 95, 99])
    return {"stage": name, "pixels": int(valid.sum()), "p50": float(p50), "p95": float(p95),
            "p99": float(p99), "max": float(error.max()), "one_minus_corr": float(1 - correlation)}


def compare(args):
    """Score each stage. Displacement is compared after removing each date's median
    difference, because the reference point is a free choice."""
    ours, ref = Path(args.ours), Path(args.reference)
    burst = next(ref.glob("t*/PS")).parent
    results = []

    ps_ours, ps_ref = read(next((ours / "ps").glob("*/ps_pixels.tif"))), read(burst / "PS/ps_pixels.tif")
    results.append({"stage": "persistent scatterers", "ours": int((ps_ours == 1).sum()),
                    "reference": int((ps_ref == 1).sum()),
                    "differ": int(((ps_ours == 1) != (ps_ref == 1)).sum())})
    looked = ref / "interferograms"
    valid = None
    for name, a, pattern in (
        ("temporal coherence", "temporal_coherence.tif", "temporal_coherence_*.tif"),
        ("phase similarity", "phase_similarity.tif", "similarity_*.tif"),
    ):
        x, y = read(ours / a), read(next(looked.glob(pattern)))
        keep = np.isfinite(x) & np.isfinite(y) & (y != 0)
        valid = keep if valid is None else valid
        results.append(difference(name, x, y, keep))

    phase = 4 * np.pi / 0.05546576
    linked = sorted((burst / "linked_phase").glob("2*.slc.tif"))
    first = read(linked[0])
    series = sorted(p for p in (ref / "timeseries").glob("2*.tif"))
    for date, (slc, solution) in enumerate(zip(linked[1:], series, strict=True), start=1):
        x = read(ours / f"displacement_{date - 1:02}.tif")
        y = read(solution)
        link = read(slc) * first.conj()
        keep = np.isfinite(x) & (link != 0) & valid
        wrapped = np.exp(1j * phase * x[keep]) * np.exp(-1j * np.angle(link[keep]))
        wrapped *= np.exp(-1j * np.angle(np.exp(1j * np.angle(wrapped)).mean()))
        p50, p95, p99 = np.percentile(np.abs(np.angle(wrapped)), [50, 95, 99])
        results.append({"stage": f"linked phase {date:02}", "pixels": int(keep.sum()),
                        "p50": float(p50), "p95": float(p95), "p99": float(p99)})
        keep &= np.isfinite(y) & (y != 0)
        shift = np.median(x[keep] - y[keep])
        row = difference(f"displacement {date:02} [m]", x - shift, y, keep)
        cycles = np.rint((x - shift - y)[keep] * phase / (2 * np.pi))
        row["other_cycle"] = float((cycles != 0).mean())
        results.append(row)
    unwrapped = sorted((ref / "unwrapped").glob("2*.unw.tif"))
    scratch = sorted((ours / "scratch").glob("ifg_*"))
    other, exact = [], 0
    for path, folder in zip(unwrapped, scratch, strict=True):
        x = np.fromfile(folder / "regrow_unw.f4", np.float32).reshape(valid.shape)
        y = read(path)
        keep = valid & (x != 0) & (y != 0)
        cycles = np.rint((x - y)[keep] / (2 * np.pi))
        other.append(float((cycles != np.median(cycles)).mean()))
        exact += other[-1] == 0
    results.append({"stage": "unwrapped", "interferograms_on_the_same_cycles": f"{exact}/{len(other)}",
                    "worst_other_cycle": max(other), "mean_other_cycle": float(np.mean(other))})
    for row in results:
        print(json.dumps({k: float(f"{v:.3g}") if isinstance(v, float) else v
                          for k, v in row.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, run in (("reference", reference), ("ours", ours)):
        p = sub.add_parser(name)
        p.add_argument("--cslc", required=True, help="folder of CSLC HDF5 files of one burst")
        p.add_argument("--parameters", required=True, help="DISP-S1 algorithm parameters YAML")
        p.add_argument("--work", required=True)
        p.add_argument("--dates", type=int, default=20)
        p.add_argument("--jobs", type=int, default=2)
        p.add_argument("--threads", type=int, default=4)
        if name == "ours":
            p.add_argument("--binary", required=True)
        else:
            p.add_argument("--unrounded", action="store_true",
                           help="keep full precision in the intermediate rasters, which "
                                "dolphin otherwise rounds to compress")
        p.set_defaults(run=run)
    p = sub.add_parser("compare")
    p.add_argument("--ours", required=True)
    p.add_argument("--reference", required=True)
    p.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

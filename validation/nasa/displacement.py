"""Run dolphin with OPERA DISP-S1's production settings on a local CSLC stack.

`reference` writes one configuration from DISP-S1's algorithm parameters file
and runs dolphin on it; the engine is run on the same settings by `ours`, and
`compare` scores every stage both write, and with more than one burst scores the
seam and the ground away from it separately. `crop` cuts one window out of every
date of a burst. The production tiling (5 x 5 tiles, 400
pixel overlap) is made for a full OPERA frame, so a scene smaller than one
tile's overlap is unwrapped as a single tile, by both.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

DISPLACEMENT_SECTIONS = (
    "ps_options", "phase_linking", "interferogram_network",
    "unwrap_options", "timeseries_options",
)


# How far the 11 x 11 correlation window (sigma 11/3, cut at four sigma) reaches,
# in output pixels: the seam is the bursts' overlap grown by this much.
SEAM_REACH = 15


def date(path):
    return re.search(r"_(\d{8})", path.name)[1]


def crop_burst(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from oracle_parity import crop

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.cslc).glob(f"*{args.burst}*.h5")):
        crop(path, out / path.name, tuple(args.window), leave_out={"VH"})


def settings(args):
    parameters = yaml.safe_load(Path(args.parameters).read_text())
    config = {name: parameters[name] for name in DISPLACEMENT_SECTIONS}
    config["output_options"] = {"strides": parameters["output_options"]["strides"]}
    config["unwrap_options"]["snaphu_options"].update(ntiles=[1, 1], tile_overlap=[0, 0])
    config["unwrap_options"]["n_parallel_jobs"] = args.jobs
    if args.ministack:
        config["phase_linking"]["ministack_size"] = args.ministack
        # DISP-S1's plan is for one ministack a run, and both refuse it for more.
        config["phase_linking"]["compressed_slc_plan"] = "always_first"
    files = sorted(Path(args.cslc).glob("*.h5"), key=lambda p: (date(p), p.name))
    dates = sorted({date(p) for p in files})[: args.dates]
    config["cslc_file_list"] = [str(p) for p in files if date(p) in dates]
    config["input_options"] = {"subdataset": "/data/VV", "wavelength": 0.05546576}
    return config


def reference(args):
    config = settings(args)
    config["work_directory"] = str(Path(args.work).resolve())
    config["worker_settings"] = {"threads_per_worker": args.threads, "n_parallel_bursts": 1}
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    # GDAL's netCDF driver otherwise reads the engine's own CSLCs south up.
    os.environ["GDAL_NETCDF_BOTTOMUP"] = "NO"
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
    # The engine takes OPERA's own CSLCs only when told to.
    config["input_options"]["input_type"] = args.input_type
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


def phase_difference(name, turned, valid):
    error = np.abs(np.angle(turned[valid]))
    p50, p95, p99 = np.percentile(error, [50, 95, 99])
    return {"stage": name, "pixels": int(valid.sum()), "p50": float(p50), "p95": float(p95),
            "p99": float(p99), "max": float(error.max())}


def on_frame(paths, frame):
    """The bursts' rasters on the stitched grid, each NaN where it has no value."""
    import rasterio

    with rasterio.open(frame) as src:
        shape, inverse = src.shape, ~src.transform
    layers = []
    for path in paths:
        with rasterio.open(path) as src:
            col, row = (round(v) for v in inverse @ (src.transform.c, src.transform.f))
            values = src.read(1)
        layer = np.full(shape, np.nan, values.dtype)
        layer[row:row + values.shape[0], col:col + values.shape[1]] = values
        layer[layer == 0] = np.nan
        layers.append(layer)
    return layers


def mosaic(layers):
    """Later bursts over earlier ones, as `gdal_merge.py` lays them."""
    out = np.zeros_like(layers[0])
    for layer in layers:
        out = np.where(np.isfinite(layer), layer, out)
    return out


def other_component(ours, reference, inside):
    """Pixels outside the reference component that theirs mostly overlaps. Component
    numbers are arbitrary; 0 is no component in both."""
    wrong = (ours > 0) != (reference > 0)
    for label in np.unique(ours[inside & (ours > 0)]):
        here = inside & (ours == label)
        wrong |= here & (reference != np.bincount(reference[here]).argmax())
    return wrong


def compare(args):
    """Score each stage. Displacement is compared after removing each date's median
    difference, because the reference point is a free choice."""
    from scipy.ndimage import binary_dilation

    ours, ref = Path(args.ours), Path(args.reference)
    bursts = [p.parent for p in sorted(ref.glob("t*/PS"))]
    results = []

    for burst, path in zip(bursts, sorted((ours / "ps").glob("*/ps_pixels.tif")), strict=True):
        ps_ours, ps_ref = read(path) == 1, read(burst / "PS/ps_pixels.tif") == 1
        results.append({"stage": "persistent scatterers", "burst": burst.name,
                        "ours": int(ps_ours.sum()), "reference": int(ps_ref.sum()),
                        "differ": int((ps_ours != ps_ref).sum())})
    looked = ref / "interferograms"
    frame = next(looked.glob("temporal_coherence_*.tif"))
    linked = [sorted((burst / "linked_phase").glob("2*.slc.tif")) for burst in bursts]
    first_layers = on_frame([dates[0] for dates in linked], frame)
    first = mosaic(first_layers)
    regions = {"all": np.ones(first.shape, bool)}
    if len(bursts) > 1:
        overlap = np.sum([np.isfinite(layer) for layer in first_layers], axis=0) > 1
        seam = binary_dilation(overlap, np.ones((3, 3)), iterations=SEAM_REACH)
        regions = {"seam": seam, "away": ~seam}

    def score(row, valid, *values):
        results.extend({"region": name, **row(*values, valid & region)}
                       for name, region in regions.items())

    valid = None
    for name, a, pattern in (
        ("temporal coherence", "temporal_coherence.tif", "temporal_coherence_*.tif"),
        ("phase similarity", "phase_similarity.tif", "similarity_*.tif"),
    ):
        # The last file is the one dolphin unwraps and picks its reference with.
        x, y = read(ours / a), read(sorted(looked.glob(pattern))[-1])
        has = [np.isfinite(v) & (v != 0) for v in (x, y)]
        results.append({"stage": f"{name}, pixels only one has",
                        "ours": int((has[0] & ~has[1]).sum()),
                        "reference": int((has[1] & ~has[0]).sum())})
        keep = np.isfinite(x) & np.isfinite(y) & (y != 0)
        valid = keep if valid is None else valid
        score(difference, keep, name, x, y)

    phase = 4 * np.pi / 0.05546576
    series = sorted(p for p in (ref / "timeseries").glob("2*.tif"))
    for index, solution in enumerate(series, start=1):
        x = read(ours / f"displacement_{index - 1:02}.tif")
        y = read(solution)
        keep = np.isfinite(x) & (first != 0) & valid & np.isfinite(y) & (y != 0)
        shift = np.median(x[keep] - y[keep])
        score(difference, keep, f"displacement {index:02} [m]", x - shift, y)
        cycles = np.rint(np.where(keep, x - shift - y, 0) * phase / (2 * np.pi))
        score(lambda name, wrong, inside: {"stage": name, "other_cycle": float(wrong[inside].mean())},
              keep, f"displacement {index:02}", cycles != 0)

    rows = {name: {"wrapped": [], "cycles": [], "components": []} for name in regions}
    unwrapped = sorted((ref / "unwrapped").glob("2*.unw.tif"))
    folders = sorted((ours / "scratch").glob("ifg_*"))
    # The first date's linked phase less each later one's, from the interferograms of successive dates.
    dates = [p.name[:8] for p in linked[0]]
    chain, linked_here = np.ones(first.shape, complex), valid & (first != 0)
    for index, (path, folder) in enumerate(zip(unwrapped, folders, strict=True)):
        x = np.fromfile(folder / "regrow_unw.f4", np.float32).reshape(valid.shape)
        y = read(path)
        stitched = read(looked / path.name.replace(".unw.tif", ".int.tif"))
        pair = path.name[:17].split("_")
        step = dates.index(pair[1])
        if dates.index(pair[0]) == step - 1:
            chain, linked_here = chain * np.exp(1j * x), linked_here & (x != 0)
            # The bursts' phases have their own constants, so pair the dates per burst.
            later = on_frame([burst[step] for burst in linked], frame)
            link = mosaic([b * a.conj() for a, b in zip(first_layers, later, strict=True)])
            score(phase_difference, linked_here & (link != 0), f"linked phase {step:02}",
                  chain * np.exp(1j * np.angle(link)))
        labels = [read(ours / f"conncomp_{index:02}.tif"),
                  read(path.with_name(path.name.replace(".unw.tif", ".unw.conncomp.tif")))]
        labels = [np.where(label == 65535, 0, label) for label in labels]
        keep = valid & (x != 0) & (y != 0) & (stitched != 0)
        # Each pixel's unwrapped phase is its stitched interferogram plus whole cycles.
        wrapped = np.abs(np.angle(np.exp(1j * x) * np.exp(-1j * np.angle(stitched))))
        cycles = np.rint(np.where(keep, x - y, 0) / (2 * np.pi))
        cycles -= np.median(cycles[keep])
        moved = other_component(*labels, keep)
        for name, region in regions.items():
            inside = keep & region
            rows[name]["wrapped"].append(np.percentile(wrapped[inside], [50, 99, 100]))
            rows[name]["cycles"].append(float((cycles[inside] != 0).mean()))
            rows[name]["components"].append(float(moved[inside].mean()))
    for name, row in rows.items():
        p50, p99, largest = np.max(row["wrapped"], axis=0)
        results.append({"region": name, "stage": "stitched interferogram, worst of all",
                        "p50": float(p50), "p99": float(p99), "max": float(largest)})
        for stage, values in (("unwrapped, other cycle", row["cycles"]),
                              ("other connected component", row["components"])):
            results.append({"region": name, "stage": stage,
                            "interferograms_the_same": f"{values.count(0.0)}/{len(values)}",
                            "worst": max(values), "mean": float(np.mean(values))})
    for row in results:
        print(json.dumps({k: float(f"{v:.3g}") if isinstance(v, float) else v
                          for k, v in row.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, run in (("reference", reference), ("ours", ours)):
        p = sub.add_parser(name)
        p.add_argument("--cslc", required=True, help="folder of CSLC HDF5 files")
        p.add_argument("--parameters", required=True, help="DISP-S1 algorithm parameters YAML")
        p.add_argument("--work", required=True)
        p.add_argument("--dates", type=int, default=20)
        p.add_argument("--ministack", type=int, help="ministack size, if not DISP-S1's")
        p.add_argument("--jobs", type=int, default=2)
        p.add_argument("--threads", type=int, default=4)
        if name == "ours":
            p.add_argument("--binary", required=True)
            p.add_argument("--input-type", default="opera_cslc",
                           help="l1_cslc for the engine's own CSLCs")
        else:
            p.add_argument("--unrounded", action="store_true",
                           help="keep full precision in the intermediate rasters, which "
                                "dolphin otherwise rounds to compress")
        p.set_defaults(run=run)
    p = sub.add_parser("crop")
    p.add_argument("--cslc", required=True)
    p.add_argument("--burst", required=True, help="as in the file names, T020-041086-IW2")
    p.add_argument("--window", required=True, type=int, nargs=4,
                   metavar=("ROW", "COL", "ROWS", "COLS"))
    p.add_argument("--out", required=True)
    p.set_defaults(run=crop_burst)
    p = sub.add_parser("compare")
    p.add_argument("--ours", required=True)
    p.add_argument("--reference", required=True)
    p.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

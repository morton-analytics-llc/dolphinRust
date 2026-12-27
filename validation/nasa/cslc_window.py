"""Cut one ground window out of every public OPERA CSLC of a burst, by range reads,
with the burst's line-of-sight layers.

    cslc_window.py --env FILE --burst T034-071054-IW2 --start 2022-01-11 --end 2025-01-31
                   --bounds 234000 3286300 259500 3300700 --out DIR

Writes `DIR/cslc/*.h5`, which `dolphin run` opens as ordinary OPERA CSLCs, and
`DIR/static.h5`. `--bounds` is in the burst's own UTM zone.
"""

import argparse
import datetime
import json
import re
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from disp_public import CMR, Remote
from nisar_window import token

BURST = "metadata/processing_information/input_burst_metadata"


def granules(product, pattern, extra=""):
    """The newest granule of each date, {date: (name, url)}."""
    query = (f"{CMR}?short_name={product}&page_size=500&options[granule_ur][pattern]=true"
             f"&granule_ur={pattern}{extra}")
    with urllib.request.urlopen(query, timeout=60) as reply:
        items = json.load(reply)["items"]
    found = {}
    for item in items:
        name = item["umm"]["GranuleUR"]
        links = [link["URL"] for link in item["umm"]["RelatedUrls"]]
        link = next(u for u in links if u.startswith("https") and u.endswith(".h5"))
        date = re.search(r"_(\d{8})", name)[1]
        found[date] = max(found.get(date, ("", "")), (name, link))
    return found


def cut(url, bearer, bounds, layers, target):
    if target.exists():
        return
    part = target.with_suffix(".part")
    with h5py.File(Remote(url, bearer)) as source, h5py.File(part, "w") as out:
        x, y = source["data/x_coordinates"][()], source["data/y_coordinates"][()]
        cols = np.flatnonzero((x >= bounds[0]) & (x < bounds[2]))
        rows = np.flatnonzero((y >= bounds[1]) & (y < bounds[3]))
        for name, value in source.attrs.items():
            out.attrs[name] = value
        data = out.create_group("data")
        for name in ("x_spacing", "y_spacing", "projection"):
            source.copy(f"data/{name}", data)
        data["x_coordinates"], data["y_coordinates"] = x[cols], y[rows]
        for name in layers:
            cells = source[f"data/{name}"][rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            layer = data.create_dataset(name, data=cells, chunks=(128, 128), compression="gzip")
            layer.attrs["grid_mapping"] = np.bytes_("projection")
        if "VV" in layers:
            source.copy("identification", out)
            source.copy("metadata/orbit", out.create_group("metadata"))
            source.copy(BURST, out.create_group(BURST.rsplit("/", 1)[0]))
    part.rename(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--burst", required=True)
    parser.add_argument("--start", type=datetime.date.fromisoformat, required=True)
    parser.add_argument("--end", type=datetime.date.fromisoformat, required=True)
    parser.add_argument("--bounds", type=float, nargs=4, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bearer, stack = token(args.env), args.out / "cslc"
    stack.mkdir(parents=True, exist_ok=True)
    static = granules("OPERA_L2_CSLC-S1-STATIC_V1", f"OPERA_L2_CSLC-S1-STATIC_{args.burst}_*")
    cut(max(static.values())[1], bearer, args.bounds, ("los_east", "los_north"), args.out / "static.h5")
    dates = granules("OPERA_L2_CSLC-S1_V1", f"OPERA_L2_CSLC-S1_{args.burst}_*_VV_*",
                     f"&temporal={args.start}T00:00:00Z,{args.end}T23:59:59Z")
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(cut, url, bearer, args.bounds, ("VV",), stack / f"{name}.h5")
                for name, url in dates.values()]
        for job in jobs:
            job.result()
    print(f"{len(jobs)} dates")


if __name__ == "__main__":
    main()

"""Displacement rates against continuous GNSS, by the rule JPL validates DISP-S1 with.

    ground_rates.py --run DIR --static STATIC.h5 --start 2022-01-11 --end 2025-01-31

From OPERA-Cal-Val/calval-DISP, `run4_DISP-S1_Secular_Requirement_Validation.ipynb`:
a station counts with solutions on 80% of the days and under 10 mm of scatter about
its line, the radar rate is the pixel holding the station at a temporal coherence of
0.6 or more, and over 68.3% of station pairs 0.1 to 50 km apart must agree within
5 mm/yr along the line of sight. JPL calls fewer than 20 pairs sparse. Its outlier
and nonlinear-motion masks, which drop fast ground, are left out.

`--run` is the output folder of `dolphin run`; `STATIC.h5` the burst's CSLC-STATIC.
"""

import argparse
import datetime
import math
import urllib.request
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import rasterio
from pyproj import Transformer

SITE = "https://geodesy.unr.edu"
LIMIT_MM_YR, SHARE, FEWEST_PAIRS = 5.0, 0.683, 20
DISTANCE_KM = 0.1, 50.0


def fetch(path, cache):
    held = cache / path.rsplit("/", 1)[-1]
    if not held.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{SITE}/{path}", timeout=60) as reply:
            held.write_bytes(reply.read())
    return held.read_text(errors="replace").splitlines()[1:]


def positions(name, first, last, cache):
    """Days (MJD) and east, north, up (mm) of a station."""
    rows = [line.split() for line in fetch(f"gps_timeseries/IGS20/tenv3/IGS20/{name}.tenv3", cache)]
    held = np.array([[float(v) for v in (r[3], *r[7:13])] for r in rows])
    held = held[(held[:, 0] >= first) & (held[:, 0] <= last)]
    return held[:, 0], 1000 * (held[:, 1::2] + held[:, 2::2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--static", required=True)
    parser.add_argument("--start", type=datetime.date.fromisoformat, required=True)
    parser.add_argument("--end", type=datetime.date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/dolphin-gnss")
    args = parser.parse_args()
    epoch = datetime.date(1858, 11, 17)
    first, last = (args.start - epoch).days, (args.end - epoch).days

    with rasterio.open(args.run / "velocity.tif") as source:
        rates, inverse, crs = source.read(1), ~source.transform, source.crs
    with rasterio.open(args.run / "temporal_coherence.tif") as source:
        coherence = source.read(1)
    static = h5py.File(args.static)["data"]
    grid_x, grid_y = static["x_coordinates"][()], static["y_coordinates"][()]
    forward = Transformer.from_crs(4326, crs, always_xy=True)

    held = []
    for line in fetch("NGLStationPages/DataHoldings.txt", args.cache):
        part = line.split()
        if len(part) < 11:
            continue
        x, y = forward.transform((float(part[2]) + 180) % 360 - 180, float(part[1]))
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        col, row = (math.floor(v) for v in inverse * (x, y))
        if not (0 <= row < rates.shape[0] and 0 <= col < rates.shape[1]):
            continue
        days, enu = positions(part[0], first, last, args.cache)
        if len(days) < 0.8 * (last - first):
            print(f"{part[0]}: solutions on {len(days) / (last - first):.0%} of the days")
            continue
        at = np.abs(grid_y - y).argmin(), np.abs(grid_x - x).argmin()
        east, north = (float(static[name][at]) for name in ("los_east", "los_north"))
        los = enu @ [east, north, math.sqrt(1 - east**2 - north**2)]
        fit = np.polyfit((days - days[0]) / 365.25, los, 1)
        scatter = np.std(los - np.polyval(fit, (days - days[0]) / 365.25))
        rate = 1000 * float(rates[row, col])
        usable = scatter <= 10 and coherence[row, col] >= 0.6 and math.isfinite(rate)
        print(f"{part[0]}: station {fit[0]:+.1f}, radar {rate:+.1f} mm/yr, coherence "
              f"{coherence[row, col]:.2f}, station scatter {scatter:.1f} mm{'' if usable else ', not used'}")
        if usable:
            held.append((x, y, rate - fit[0]))

    apart = [abs(a[2] - b[2]) for a, b in combinations(held, 2)
             if DISTANCE_KM[0] <= math.dist(a[:2], b[:2]) / 1000 <= DISTANCE_KM[1]]
    if not apart:
        raise SystemExit("no station pairs")
    share = np.mean(np.array(apart) < LIMIT_MM_YR)
    sparse = " (sparse)" if len(apart) < FEWEST_PAIRS else ""
    print(f"{len(apart)} pairs{sparse}: {share:.0%} within {LIMIT_MM_YR:g} mm/yr, median {np.median(apart):.1f} mm/yr: "
          f"{'pass' if share > SHARE else 'fail'}")
    raise SystemExit(int(share <= SHARE))


if __name__ == "__main__":
    main()

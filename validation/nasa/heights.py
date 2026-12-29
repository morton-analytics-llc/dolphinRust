"""Radar-measured heights against USGS 3DEP lidar.

A scatterer above the DEM is imaged nearer the satellite than it stands, by its
height times the cotangent of the incidence angle. Each measured height is
therefore moved to where it must stand before it is compared with the lidar
surface there. The same heights dealt to other pixels give the score of chance.

  lidar: highest return and ground of a window, from a public 3DEP point cloud
         (needs laspy and lazrs)
  score: `dem_error.tif` and `second_scatterer_height.tif` of a run against it
"""

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform
from scipy.ndimage import maximum_filter

CELL = 2.0
REACH_M = 16.0
TOLERANCE_M = 10.0


def lidar(args):
    import laspy
    import requests

    session = requests.Session()
    west, south, east, north = args.bounds
    cube = session.get(f"{args.ept}/ept.json", timeout=60).json()["bounds"]
    xs, ys = transform(args.crs, "EPSG:3857", [west, east, west, east], [south, south, north, north])
    window = min(xs), min(ys), max(xs), max(ys)

    def overlaps(key):
        depth, i, j, _ = map(int, key.split("-"))
        size = (cube[3] - cube[0]) / 2**depth
        x, y = cube[0] + i * size, cube[1] + j * size
        return x < window[2] and x + size > window[0] and y < window[3] and y + size > window[1]

    tiles, pages = [], ["0-0-0-0"]
    while pages:
        page = session.get(f"{args.ept}/ept-hierarchy/{pages.pop()}.json", timeout=60).json()
        for key, count in page.items():
            if int(key.split("-")[0]) <= args.depth and overlaps(key):
                (pages if count == -1 else tiles).append(key)
    cols, rows = int((east - west) / CELL), int((north - south) / CELL)
    top, ground = np.full(rows * cols, -np.inf), np.full(rows * cols, np.inf)

    def points(key):
        reply = session.get(f"{args.ept}/ept-data/{key}.laz", timeout=120)
        reply.raise_for_status()
        return laspy.read(io.BytesIO(reply.content))

    with ThreadPoolExecutor(12) as pool:
        for cloud in pool.map(points, tiles):
            x, y = map(np.asarray, transform("EPSG:3857", args.crs, cloud.x, cloud.y))
            z, kind = np.asarray(cloud.z), np.asarray(cloud.classification)
            i, j = np.floor((north - y) / CELL).astype(int), np.floor((x - west) / CELL).astype(int)
            # 7 and 18 are noise, 2 is ground.
            keep = (i >= 0) & (j >= 0) & (i < rows) & (j < cols) & (kind != 7) & (kind != 18)
            np.maximum.at(top, (i * cols + j)[keep], z[keep])
            keep &= kind == 2
            np.minimum.at(ground, (i * cols + j)[keep], z[keep])
    np.savez(args.out, top=top.reshape(rows, cols), ground=ground.reshape(rows, cols),
             west=west, north=north)


def score(args):
    run = Path(args.run)
    with rasterio.open(run / "dem_error.tif") as raster:
        error, grid, crs = raster.read(1).astype(float), raster.transform, raster.crs
    second = rasterio.open(run / "second_scatterer_height.tif").read(1).astype(float)
    coherence = rasterio.open(run / "temporal_coherence.tif").read(1)
    dem = np.full(error.shape, np.nan)
    with rasterio.open(args.dem) as raster:
        reproject(rasterio.band(raster, 1), dem, dst_transform=grid, dst_crs=crs,
                  resampling=Resampling.bilinear)
    survey = np.load(args.lidar)
    size = 2 * int(REACH_M / CELL) + 1
    top = maximum_filter(survey["top"], size)
    ground = np.where(np.isfinite(survey["ground"]), survey["ground"], np.nan)
    level = np.nanmedian(ground)
    east, north = np.sin(np.radians(args.look_azimuth)), np.cos(np.radians(args.look_azimuth))
    shift = 1 / np.tan(np.radians(args.incidence))

    def surface(rows, cols, heights):
        x = grid.c + (cols + 0.5) * grid.a + heights * shift * east
        y = grid.f + (rows + 0.5) * grid.e + heights * shift * north
        i = np.floor((survey["north"] - y) / CELL).astype(int)
        j = np.floor((x - survey["west"]) / CELL).astype(int)
        inside = (i >= 0) & (j >= 0) & (i < top.shape[0]) & (j < top.shape[1])
        out = np.full(len(rows), np.nan)
        out[inside] = top[i[inside], j[inside]] - level
        return out

    rng = np.random.default_rng(0)
    height = error + dem
    measured = np.isfinite(height) & (error != 0) & (coherence >= args.coherence)
    rows, cols = np.where(measured)
    built = surface(rows, cols, np.zeros(len(rows)))
    covered = np.isfinite(built)
    rows, cols, built = rows[covered], cols[covered], built[covered]
    # The DEM and the lidar have different vertical datums: open ground ties them.
    low = height[rows, cols][built < 6]
    offset = np.median(low)
    spread = 1.4826 * np.median(np.abs(low - offset))
    print(f"open ground: {len(low)} pixels, spread {spread:.1f} m")
    height -= offset

    def reaches(at, heights):
        there = surface(*at, heights)
        seen = np.isfinite(there)
        return np.mean(there[seen] >= heights[seen] - TOLERANCE_M)

    def report(name, at, heights):
        dealt = [rng.integers(0, len(rows), len(heights)) for _ in range(100)]
        chance = np.mean([reaches((rows[k], cols[k]), heights) for k in dealt])
        print(f"{name}: {len(heights)} pixels, {reaches(at, heights):.0%} stand on a surface "
              f"that high, {chance:.0%} by chance")

    first = height[rows, cols]
    tall = first >= 20
    report("dominant scatterers over 20 m", (rows[tall], cols[tall]), first[tall])
    upper = first + np.maximum(second[rows, cols], 0)
    pair = np.isfinite(second[rows, cols])
    tall = pair & (upper >= 20)
    report("upper of two scatterers over 20 m", (rows[tall], cols[tall]), upper[tall])
    for name, where in (("under 10 m", built < 10), ("over 60 m", built > 60)):
        print(f"a second scatterer where the surface is {name}: {pair[where].mean():.1%}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("lidar")
    p.add_argument("--ept", required=True, help="folder of the point cloud's ept.json")
    p.add_argument("--bounds", type=float, nargs=4, required=True)
    p.add_argument("--crs", required=True)
    p.add_argument("--depth", type=int, default=11)
    p.add_argument("--out", required=True)
    p.set_defaults(run_command=lidar)
    p = sub.add_parser("score")
    p.add_argument("--run", required=True)
    p.add_argument("--lidar", required=True)
    p.add_argument("--dem", required=True)
    p.add_argument("--look-azimuth", type=float, required=True)
    p.add_argument("--incidence", type=float, required=True)
    p.add_argument("--coherence", type=float, default=0.6)
    p.set_defaults(run_command=score)
    args = parser.parse_args()
    args.run_command(args)


if __name__ == "__main__":
    main()

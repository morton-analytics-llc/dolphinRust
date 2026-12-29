"""Our displacement rates against the DISP-S1 products NASA publishes for the same dates.

    disp_public.py --env FILE --run DIR --frame F08882 --start 2022-01-11 --end 2025-01-31

`--run` is the output folder of `dolphin run`, on DISP-S1's 30 m grid. Only the pixels
under it are read, by range reads. Each published product is the movement between two
dates; they are chained to one series, and a line is fitted to both on the same pixels.
"""

import argparse
import datetime
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import rasterio
import requests

from nisar_window import token

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
NASA = "asf.alaska.edu", "earthdata.nasa.gov", "asf.earthdatacloud.nasa.gov"
LAYERS = "displacement", "temporal_coherence", "recommended_mask"


class Remote(io.RawIOBase):
    """A file read by 1 MB ranges, with timeouts. The token goes to NASA hosts only."""

    BLOCK = 1 << 20

    def __init__(self, url, bearer):
        self.session, self.at, self.held = requests.Session(), 0, {}
        for _ in range(8):
            host = requests.utils.urlparse(url).hostname
            headers = {"Authorization": f"Bearer {bearer}"} if host.endswith(NASA) else {}
            reply = self.session.get(url, headers={"Range": "bytes=0-0", **headers},
                                     allow_redirects=False, timeout=30)
            if not reply.is_redirect:
                break
            url = requests.compat.urljoin(url, reply.headers["Location"])
        reply.raise_for_status()
        self.url, self.size = url, int(reply.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def block(self, index):
        for attempt in range(4):
            if index in self.held:
                break
            last = min((index + 1) * self.BLOCK, self.size) - 1
            try:
                reply = self.session.get(self.url, headers={"Range": f"bytes={index * self.BLOCK}-{last}"},
                                         timeout=(10, 40))
                reply.raise_for_status()
                self.held[index] = reply.content
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
        return self.held[index]

    def readinto(self, buffer):
        count, done = min(len(buffer), self.size - self.at), 0
        while done < count:
            index, inside = divmod(self.at, self.BLOCK)
            part = self.block(index)[inside:inside + count - done]
            buffer[done:done + len(part)] = part
            done, self.at = done + len(part), self.at + len(part)
        return count


def products(frame, start, end):
    """The newest product of every pair of dates: {(from, to): url}."""
    query = (f"{CMR}?short_name=OPERA_L3_DISP-S1_V1&page_size=500&options[granule_ur][pattern]=true"
             f"&granule_ur=OPERA_L3_DISP-S1_IW_{frame}_VV_*&temporal={start}T00:00:00Z,{end}T23:59:59Z")
    found, headers = {}, {}
    while True:
        with urllib.request.urlopen(urllib.request.Request(query, headers=headers), timeout=60) as reply:
            items, after = json.load(reply)["items"], reply.headers.get("CMR-Search-After")
        for item in items:
            name = item["umm"]["GranuleUR"]
            pair = tuple(re.findall(r"_(\d{8})T\d{6}Z", name)[:2])
            links = [link["URL"] for link in item["umm"]["RelatedUrls"]]
            link = next(u for u in links if u.startswith("https") and u.endswith(".nc"))
            found[pair] = max(found.get(pair, ("", "")), (name, link))
        if not (after and items):
            return {pair: link for pair, (_, link) in found.items()}
        headers = {"CMR-Search-After": after}


def rates(days, series):
    years = (days - days.mean()) / 365.25
    return np.tensordot(years, series, (0, 0)) / np.sum(years**2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--start", type=datetime.date.fromisoformat, required=True)
    parser.add_argument("--end", type=datetime.date.fromisoformat, required=True)
    args = parser.parse_args()
    bearer = token(args.env)

    with rasterio.open(args.run / "velocity.tif") as source:
        ours, grid = 1000 * source.read(1), source.transform
    with rasterio.open(args.run / "temporal_coherence.tif") as source:
        coherence = source.read(1)

    def read(url):
        with h5py.File(Remote(url, bearer)) as file:
            col = np.abs(file["x"][()] - (grid.c + grid.a / 2)).argmin()
            row = np.abs(file["y"][()] - (grid.f + grid.e / 2)).argmin()
            offset = file["x"][col] - grid.c - grid.a / 2, file["y"][row] - grid.f - grid.e / 2
            at = slice(row, row + ours.shape[0]), slice(col, col + ours.shape[1])
            return offset, [file[name][at].astype("f4") for name in LAYERS]

    pairs = sorted(products(args.frame, args.start, args.end).items(), key=lambda item: item[0][1])
    with ThreadPoolExecutor(6) as pool:
        layers = list(pool.map(read, [url for _, url in pairs]))
    first = min(pair[0] for pair, _ in pairs)
    series = {first: np.zeros(ours.shape, "f4")}
    for ((earlier, later), _), (_, (moved, _, _)) in zip(pairs, layers):
        if earlier in series:
            series.setdefault(later, series[earlier] + 1000 * moved)
    held = [d for d in sorted(series) if f"{args.start:%Y%m%d}" <= d <= f"{args.end:%Y%m%d}"]
    days = np.array([datetime.datetime.strptime(d, "%Y%m%d").toordinal() for d in held], float)
    theirs = rates(days, np.stack([series[d] for d in held]))

    # Every date trusted by NASA's own mask, and coherent in both.
    use = np.mean([mask == 1 for _, (_, _, mask) in layers], axis=0) >= 0.9
    use &= (np.median([c for _, (_, c, _) in layers], axis=0) >= 0.6) & (coherence >= 0.6)
    use &= np.isfinite(ours) & np.isfinite(theirs)
    apart = (ours - theirs)[use]
    apart = np.abs(apart - np.median(apart))
    print(f"{len(held)} dates, grid offset {layers[0][0]} m, {use.sum()} pixels")
    print("rate difference p50/95/99", *(f"{v:.2f}" for v in np.percentile(apart, [50, 95, 99])), "mm/yr")
    print(f"correlation {np.corrcoef(ours[use], theirs[use])[0, 1]:.3f}, "
          f"spread ours {np.std(ours[use]):.2f}, theirs {np.std(theirs[use]):.2f} mm/yr")


if __name__ == "__main__":
    main()

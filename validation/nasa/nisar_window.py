"""Cut the same ground window out of two public NISAR RSLC granules, by range
reads, into small RSLC files that both ISCE3's `nisar.workflows` and dolphin-l1
open as ordinary products.

    nisar_window.py --env FILE --reference GRANULE --secondary GRANULE --out DIR
                    --line L --sample S --lines N --samples M

Credentials are read from FILE (`GP_EARTHDATA_TOKEN` or `EARTHDATA_TOKEN`, else `EARTHDATA_USERNAME` and
`EARTHDATA_PASSWORD`) and are only sent to Earthdata Login and ASF.
"""

import argparse
import base64
import json
import os
import shlex
import time
from pathlib import Path

import fsspec
import h5py
import numpy as np
import requests

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
ASF = "https://nisar.asf.earthdatacloud.nasa.gov/"
SWATHS = "science/LSAR/RSLC/swaths"
IMAGES = {"HH", "HV", "VH", "VV", "inputDataExceptionMask"}


def unexpired(token):
    claims = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(claims + "=" * (-len(claims) % 4)))
    return claims.get("exp", 0) > time.time() + 3600


def token(path):
    values = dict(os.environ)
    for line in Path(path).read_text().splitlines():
        key, found, value = line.removeprefix("export ").partition("=")
        if found and not line.startswith("#"):
            values.setdefault(key.strip(), "".join(shlex.split(value)[:1]))
    for name in ("GP_EARTHDATA_TOKEN", "EARTHDATA_TOKEN"):
        if values.get(name) and unexpired(values[name]):
            return values[name]
    user, password = (
        values.get(f"GP_EARTHDATA_{name}") or values.get(f"EARTHDATA_{name}")
        for name in ("USERNAME", "PASSWORD"))
    if not (user and password):
        raise SystemExit(f"{path} has no usable Earthdata token or login")
    reply = requests.post(
        "https://urs.earthdata.nasa.gov/api/users/find_or_create_token",
        auth=(user, password), timeout=60)
    reply.raise_for_status()
    return reply.json()["access_token"]


def open_granule(name, bearer):
    reply = requests.get(CMR, {"provider": "ASF", "readable_granule_name": name}, timeout=60)
    links = [link["href"] for entry in reply.json()["feed"]["entry"] for link in entry["links"]]
    url = next(href for href in links if href.startswith(ASF) and href.endswith(f"{name}.h5"))
    reply = requests.get(url, headers={"Authorization": f"Bearer {bearer}", "Range": "bytes=0-0"},
                         allow_redirects=False, timeout=60)
    remote = fsspec.filesystem("http", block_size=8 << 20).open(reply.headers["Location"])
    return h5py.File(remote, "r", rdcc_nbytes=256 << 20)


def copy(source, target, lines, ranges):
    """Copy the product, its swaths cut to `lines` (a slice) and `ranges` (m)."""
    columns = {}
    for frequency in source[SWATHS]:
        if frequency.startswith("frequency"):
            slant = source[f"{SWATHS}/{frequency}/slantRange"][()]
            inside = np.flatnonzero((slant >= ranges[0]) & (slant <= ranges[1]))
            columns[frequency] = slice(int(inside[0]), int(inside[-1]) + 1)

    def visit(name, item):
        parent, _, leaf = name.rpartition("/")
        if isinstance(item, h5py.Group):
            made = target.require_group(name)
        else:
            cut = columns.get(parent.rpartition("/")[2]) if parent.startswith(SWATHS) else None
            if name == f"{SWATHS}/zeroDopplerTime":
                data = item[lines]
            elif cut and leaf == "slantRange":
                data = item[cut]
            elif cut and leaf in IMAGES:
                data = item[lines, cut]
            elif cut and leaf.startswith("validSamplesSubSwath"):
                data = np.clip(item[lines].astype(np.int64) - cut.start, 0, cut.stop - cut.start)
                data = data.astype(item.dtype)
            else:
                data = item[()]
            made = target.create_dataset(name, data=data, dtype=item.dtype)
        for key, value in item.attrs.items():
            if key not in ("DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME", "_Netcdf4Dimid"):
                made.attrs[key] = value

    target.attrs.update({k: v for k, v in source.attrs.items()})
    source.visititems(visit)


def matching_window(reference_file, secondary, lines, samples, margin):
    """Lines and slant ranges of `secondary` that cover the reference window."""
    import isce3
    from nisar.products.readers import SLC

    slc = SLC(hdf5file=str(reference_file))
    grid, orbit = slc.getRadarGrid("A"), slc.getOrbit()
    group = secondary["science/LSAR/RSLC/metadata/orbit"]
    epoch = group["time"].attrs["units"].decode().split("since ")[1].strip()
    epoch = isce3.core.DateTime(epoch)
    states = [
        isce3.core.StateVector(epoch + isce3.core.TimeDelta(float(t)), p, v)
        for t, p, v in zip(group["time"][()], group["position"][()], group["velocity"][()])
    ]
    other = isce3.core.Orbit(states, epoch)
    times = secondary[f"{SWATHS}/zeroDopplerTime"][()]
    ellipsoid, doppler = isce3.core.Ellipsoid(), isce3.core.LUT2d()
    found = []
    for line in (0, lines - 1):
        for sample in (0, samples - 1):
            time = grid.sensing_start + line / grid.prf
            reach = grid.starting_range + sample * grid.range_pixel_spacing
            point = isce3.geometry.rdr2geo(time, reach, orbit, grid.lookside, 0.0, grid.wavelength,
                                           isce3.geometry.DEMInterpolator(500.0), ellipsoid)
            found.append(isce3.geometry.geo2rdr(point, ellipsoid, other, doppler,
                                                grid.wavelength, grid.lookside))
    az, reach = np.array(found).T
    first = int(np.searchsorted(times, az.min())) - margin
    last = int(np.searchsorted(times, az.max())) + margin
    pad = margin * grid.range_pixel_spacing
    return slice(max(first, 0), min(last, len(times))), (reach.min() - pad, reach.max() + pad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("env", "reference", "secondary", "out"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("line", "sample", "lines", "samples"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--margin", type=int, default=128)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bearer = token(args.env)

    source = open_granule(args.reference, bearer)
    slant = source[f"{SWATHS}/frequencyA/slantRange"]
    print("reference", source[f"{SWATHS}/zeroDopplerTime"].shape, slant.shape, flush=True)
    ranges = slant[args.sample], slant[args.sample + args.samples - 1]
    path = out / "reference.h5"
    with h5py.File(path, "w") as target:
        copy(source, target, slice(args.line, args.line + args.lines), ranges)
    source = open_granule(args.secondary, bearer)
    lines, ranges = matching_window(path, source, args.lines, args.samples, args.margin)
    print("secondary", lines, ranges, flush=True)
    with h5py.File(out / "secondary.h5", "w") as target:
        copy(source, target, lines, ranges)


if __name__ == "__main__":
    main()

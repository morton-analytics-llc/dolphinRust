"""Our NISAR layers against the products NASA publishes for the same acquisition.

    nisar_public.py --env FILE gslc  --granule NAME --ours CSLC-NISAR_*.h5
    nisar_public.py --env FILE gcov  --granule NAME --ours CSLC-NISAR_*.h5
    nisar_public.py --env FILE gunw  --granule NAME --ours DIR --grid X0,Y0,COLS,ROWS

Only the pixels under ours are read, by range reads. `--ours` of `gslc` and `gcov`
is a file of `dolphin nisar`; of `gunw`, the folder of `interferogram_rslc`, whose
80 m grid starts at the pixel centre X0,Y0.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from nisar_window import open_granule, token

LSAR = "science/LSAR"


def percentiles(values):
    return " ".join(f"{v:.3g}" for v in np.percentile(values, [50, 95, 99]))


def window(theirs, x0, y0, rows, cols):
    """Slices of `theirs` from the pixel centred nearest (x0, y0)."""
    x, y = theirs["xCoordinates"][()], theirs["yCoordinates"][()]
    row, col = np.abs(y - y0).argmin(), np.abs(x - x0).argmin()
    print(f"grid offset {x[col] - x0:.3g} {y[row] - y0:.3g} m")
    return slice(row, row + rows), slice(col, col + cols)


def gslc(theirs, args):
    ours = h5py.File(args.ours)[f"{LSAR}/GSLC/grids/frequencyA"]
    theirs = theirs[f"{LSAR}/GSLC/grids/frequencyA"]
    for channel in ours["listOfPolarizations"][()].astype(str):
        image = ours[channel][()]
        at = window(theirs, ours["xCoordinates"][0], ours["yCoordinates"][0], *image.shape)
        other = theirs[channel][at]
        seen = [np.isfinite(a) & (a != 0) for a in (image, other)]
        both = seen[0] & seen[1]
        cross = image[both] * other[both].conj()
        power = np.sqrt(np.sum(np.abs(image[both]) ** 2) * np.sum(np.abs(other[both]) ** 2))
        print(f"{channel}: {both.sum()} pixels, {np.sum(seen[0] != seen[1])} in one only, "
              f"coherence {np.abs(cross.sum()) / power:.5f}, mean phase {np.angle(cross.sum()):.4f} rad, "
              f"phase p50/95/99 {percentiles(np.abs(np.angle(cross)))} rad")


def gcov(theirs, args):
    """Both averaged to 60 m, the coarsest common posting of the two grids."""
    ours = h5py.File(args.ours)["backscatter"]
    theirs = theirs[f"{LSAR}/GCOV/grids/frequencyA"]
    x, y = ours["xCoordinates"][()], ours["yCoordinates"][()]
    across, down = round(60 / (x[1] - x[0])), round(60 / (y[0] - y[1]))
    rows, cols = len(y) // down, len(x) // across
    corner = x[0] - (x[1] - x[0]) / 2 + 10, y[0] + (y[0] - y[1]) / 2 - 10
    at = window(theirs, *corner, 3 * rows, 3 * cols)

    def mean(values, tall, wide):
        cut = values[: rows * tall, : cols * wide]
        return cut.reshape(rows, tall, cols, wide).mean((1, 3))

    channels = list(ours["listOfPolarizations"][()].astype(str))
    power = {c: mean(theirs[c + c][at], 3, 3) for c in channels}
    for k, first in enumerate(channels):
        for second in channels[k:]:
            mine = mean(ours[first + second][()], down, across)
            other = mean(theirs[first + second][at], 3, 3)
            apart = np.abs(mine - other) / np.sqrt(power[first] * power[second])
            apart = apart[np.isfinite(apart)]
            print(f"{first}{second}: {apart.size} cells, relative p50/95/99 {percentiles(apart)}")


def gunw(theirs, args):
    x0, y0, cols, rows = args.grid
    shape = int(rows), int(cols)
    layers = theirs[f"{LSAR}/GUNW/grids/frequencyA/unwrappedInterferogram/HH"]
    at = window(layers, x0, y0, *shape)

    def read(name, kind):
        return np.fromfile(Path(args.ours) / name, kind).reshape(shape)

    phase, coherence = read("geo_unwrapped.f32", "f4"), read("geo_coherence.f32", "f4")
    parts, other_parts = read("geo_conncomp.u32", "u4"), layers["connectedComponents"][at]
    other = layers["unwrappedPhase"][at]
    both = np.isfinite(phase) & np.isfinite(other)
    for part in (parts, other_parts):
        both &= (part > 0) & (part < 60000)
    apart = (phase - other)[both]
    apart -= np.median(apart)
    far = np.abs(coherence - layers["coherenceMagnitude"][at])[both]
    print(f"{both.sum()} pixels, {np.mean(np.abs(apart) > np.pi):.2%} on another cycle, "
          f"phase p50/95/99 {percentiles(np.abs(apart))} rad, coherence {percentiles(far)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("product", choices=["gslc", "gcov", "gunw"])
    parser.add_argument("--granule", required=True)
    parser.add_argument("--ours", required=True)
    parser.add_argument("--grid", type=lambda text: [float(v) for v in text.split(",")])
    args = parser.parse_args()
    theirs = open_granule(args.granule, token(args.env))
    {"gslc": gslc, "gcov": gcov, "gunw": gunw}[args.product](theirs, args)


if __name__ == "__main__":
    main()

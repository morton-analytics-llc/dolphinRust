"""Fixture for the NISAR split-spectrum ionosphere, from DISP-NI's own function.

    python nisar_ionosphere.py DISP_NISAR_SRC OUTPUT.json

Writes two synthetic dates of frequencyA and frequencyB displacement on different
grids and what `estimate_pair_ionosphere` (disp-nisar v0.4.0) makes of them: one with
frequencyB valid at the reference pixel and one without.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

EPSG = 32611
F_A, F_B = 1.239e9, 1.2935e9
MAIN = ((36, 48), [500000.0, 30.0, 0.0, 4000000.0, 0.0, -30.0])
SIDE = ((40, 16), [499905.0, 120.0, 0.0, 4000060.0, 0.0, -30.0])
REFERENCE = (17, 21)


def write(path, values, geotransform):
    rows, cols = values.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=rows, width=cols, count=1, dtype="float32",
        crs=CRS.from_epsg(EPSG), transform=Affine.from_gdal(*geotransform), nodata=0.0,
    ) as dst:
        dst.write(values.astype("float32"), 1)


def displacement(shape, geotransform, frequency, rng):
    rows, cols = np.indices(shape)
    x = (geotransform[0] + (cols + 0.5) * geotransform[1] - 500000.0) / 1440.0
    y = (4000000.0 - geotransform[3] - (rows + 0.5) * geotransform[5]) / 1080.0
    motion = 0.02 * np.exp(-((x - 0.6) ** 2 + (y - 0.4) ** 2) / 0.05)
    ionosphere = (0.05 * x - 0.03 * y + 0.01 * np.sin(5 * x)) * (F_A / frequency) ** 2
    return (motion + ionosphere + 0.001 * rng.standard_normal(shape)).astype("float32")


def main():
    sys.path.insert(0, sys.argv[1])
    from disp_nisar.ionosphere.gslc import estimate_pair_ionosphere

    rng = np.random.default_rng(7)
    a = displacement(*MAIN, F_A, rng)
    a -= a[REFERENCE]
    a[:6, 30:] = 0.0
    b = displacement(*SIDE, F_B, rng)
    b[25:32, 9:13] = 0.0
    gap = b.copy()
    gap[15:24, 4:9] = 0.0
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        path_a, path_b = Path(tmp, "a.tif"), Path(tmp, "b.tif")
        write(path_a, a, MAIN[1])
        for side in (b, gap):
            write(path_b, side, SIDE[1])
            out = estimate_pair_ionosphere(path_a, path_b, F_A, F_B, REFERENCE, 5.0)
            phase = out["dispersive_phase_rad"].astype("float64")
            cases.append({
                "side": side.ravel().tolist(),
                "ionosphere": [None if np.isnan(v) else round(v, 7) for v in phase.ravel()],
            })
    fixture = {
        "generator": "validation/nasa/nisar_ionosphere.py, disp-nisar v0.4.0",
        "epsg": EPSG, "reference": REFERENCE,
        "main_frequency": F_A, "side_frequency": F_B,
        "main_shape": MAIN[0], "main_geotransform": MAIN[1],
        "side_shape": SIDE[0], "side_geotransform": SIDE[1],
        "main": a.ravel().tolist(), "cases": cases,
    }
    Path(sys.argv[2]).write_text(json.dumps(fixture, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

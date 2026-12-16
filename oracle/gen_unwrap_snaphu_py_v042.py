#!/usr/bin/env python
"""SNAPHU oracle through snaphu-py with dolphin v0.42 parameters (issue #302).

dolphin v0.42 unwraps through `unwrap/_snaphu_py.py:unwrap_snaphu_py`, which
calls `snaphu.unwrap` with `nlooks` = the phase-linking window's looks
(`workflows/displacement.py:413-414`), `min_conncomp_frac=0.001`,
`tile_cost_thresh=500` and `min_region_size=300` (`_snaphu_py.py:118-139`), and
init/cost from `SnaphuOptions` (`mcf`/`smooth`). The Rust wrapper must give the
same unwrapped integers and component labels on the same inputs.

Input is real: a 56x64 window of the decorrelated Lolo Creek T173
interferogram 20241211_20250221 (OPERA DISP-S1 config, half-window 8x16 so
nlooks = 17 * 33 = 561), exactly as dolphin hands it to SNAPHU, i.e. after the
pre-unwrap interpolation of `unwrap/_unwrap.py:421-440`. Under these parameters
the window splits into 13 components; at SNAPHU's default MINCONNCOMPFRAC 0.01
it is one, and SNAPHU's default NCORRLOOKS changes the labels too, so the
fixture fails a wrapper that drops either parameter.

dolphin then regrows the components on the ambiguity-transferred phase
(`unwrap/_unwrap.py:565-573`) through `grow_conncomp_snaphu`, whose
`min_conncomp_frac` defaults to 0.0001 (`unwrap/_snaphu_py.py:167-175`).
`unwsnaphupy_ci_regrow.npy` is snaphu-py's `grow_conncomps` on the oracle
unwrapped phase with those parameters.

The committed `unwsnaphupy_ci_{ifg,corr}.npy` are the inputs. With
`SOURCE_DIR` set to a dolphin v0.42 run directory the inputs are re-cut from
its `interferograms/` products first.

Run in the dolphin v0.42 env (needs snaphu-py; rasterio only with SOURCE_DIR):
  oracle/.venv-v042/bin/python oracle/gen_unwrap_snaphu_py_v042.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import snaphu

OUT = Path(__file__).resolve().parent / "fixtures"
TAG = "unwsnaphupy_ci"
PAIR = "20241211_20250221"
WINDOW = np.s_[80:136, 168:232]
NLOOKS = 561.0
DOLPHIN = dict(
    nlooks=NLOOKS,
    init="mcf",
    cost="smooth",
    min_conncomp_frac=0.001,
    tile_cost_thresh=500,
    min_region_size=300,
)


def cut_inputs(source: Path) -> None:
    import rasterio
    from dolphin.interpolation import interpolate

    def read(path: Path) -> np.ndarray:
        with rasterio.open(path) as f:
            return f.read(1)

    ifg = np.nan_to_num(read(source / "interferograms" / f"{PAIR}.int.tif"))
    corr = read(source / "interferograms" / f"{PAIR}.int.cor.tif")
    sim = read(next((source / "interferograms").glob("similarity_*.tif")))
    # unwrap/_unwrap.py:426-440 with interpolation_cor_threshold 0.001,
    # interpolation_similarity_threshold 0.4, max_radius 150.
    coherent = (corr >= 0.001) & (sim >= 0.4)
    interp = interpolate(ifg=ifg, weights=coherent, weight_cutoff=0.001, max_radius=150)
    np.save(OUT / f"{TAG}_ifg.npy", interp[WINDOW].astype(np.complex64))
    np.save(OUT / f"{TAG}_corr.npy", corr[WINDOW].astype(np.float32))


def labels(conncomp: np.ndarray) -> int:
    return len(np.unique(conncomp[conncomp > 0]))


def main() -> None:
    if source := os.environ.get("SOURCE_DIR"):
        cut_inputs(Path(source))
    ifg = np.load(OUT / f"{TAG}_ifg.npy")
    corr = np.load(OUT / f"{TAG}_corr.npy")

    unw, conncomp = snaphu.unwrap(ifg, corr, **DOLPHIN)
    for name, override in (("min_conncomp_frac", 0.01), ("nlooks", 23.8)):
        _, other = snaphu.unwrap(ifg, corr, **{**DOLPHIN, name: override})
        assert not np.array_equal(other, conncomp), f"fixture blind to {name}"

    regrown = snaphu.grow_conncomps(
        unw=unw, corr=corr, nlooks=NLOOKS, cost="smooth", min_conncomp_frac=0.0001
    )
    assert not np.array_equal(regrown, conncomp), "regrow fixture equals the unwrap labels"

    np.save(OUT / f"{TAG}_oracle.npy", unw.astype(np.float32))
    np.save(OUT / f"{TAG}_conncomp.npy", conncomp.astype(np.uint32))
    np.save(OUT / f"{TAG}_regrow.npy", regrown.astype(np.uint32))
    print(f"{TAG}: {ifg.shape}, {labels(conncomp)} components, {labels(regrown)} regrown")


if __name__ == "__main__":
    main()

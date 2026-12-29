#!/usr/bin/env python
"""dolphinRust's native unwrapper against dolphinRust with SNAPHU on the oracle stacks.

Both runs share one configuration and differ only in the unwrapper. Limits and their
rationale are in ``native_unwrap_parity.json``.

    python validation/native_unwrap_parity.py --fixture <fixture> --fixture-name <name> \
        --rust-bin target/release/dolphin --work <dir> [--json-out result.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from oracle_parity import HERE, SPEC, cslc_files, logged, read

LIMITS = json.loads((HERE / "native_unwrap_parity.json").read_text())


def products(binary: Path, files: list[Path], work: Path, unwrap_method: str) -> dict[str, np.ndarray]:
    work.mkdir(parents=True, exist_ok=True)
    p = LIMITS["config"]
    config = {
        "input_options": {"subdataset": "/data/VV", "wavelength": SPEC["wavelength_m"]},
        "cslc_file_list": [str(f) for f in files],
        "output_options": {"strides": p["strides"]},
        "phase_linking": {
            "ministack_size": p["ministack_size"],
            "half_window": p["half_window"],
            "shp_method": "rect",
            "calc_average_coh": True,
            "write_crlb": False,
        },
        "ps_options": {"enabled": True, "amp_dispersion_threshold": p["amp_dispersion_threshold"]},
        "interferogram_network": {"max_bandwidth": p["max_bandwidth"]},
        "unwrap_options": {"unwrap_method": unwrap_method},
        "work_directory": str(work),
    }
    path = work / "config.yaml"
    path.write_text(json.dumps(config))
    logged([str(binary), "run", "--config", str(path)], work / "rust.log")
    return {
        "velocity": read(work / "velocity.tif"),
        "temporal_coherence": read(work / "temporal_coherence.tif"),
        "displacement": np.stack([read(f) for f in sorted(work.glob("displacement_*.tif"))]),
    }


def summarize(products: dict[str, np.ndarray]) -> dict:
    velocity = products["velocity"]
    coherence = products["temporal_coherence"]
    valid = np.isfinite(velocity)
    return {
        "pixels": int(velocity.size),
        "valid_pixels": int(valid.sum()),
        "valid_fraction": float(valid.mean()),
        "temporal_coherence_mean": float(np.nanmean(np.where(valid, coherence, np.nan))),
    }


def cycle_steps(displacement: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pixels whose series carries an integer-cycle unwrap break.

    At every date t with `window_dates` dates on each side, the step is the
    median of the next `window_dates` displacements minus the median of the
    previous `window_dates`. A pixel is stepped when any step exceeds
    `min_step_cycles` of a cycle (one cycle is wavelength / 2 of LOS
    displacement). Deterministic: a fixed window and threshold, no fitting.
    """
    rule = LIMITS["cycle_step"]
    window, limit = rule["window_dates"], rule["min_step_cycles"] * SPEC["wavelength_m"] / 2
    series = displacement[:, valid]
    worst = np.zeros(series.shape[1])
    for t in range(window, series.shape[0] - window + 1):
        step = np.median(series[t : t + window], axis=0) - np.median(series[t - window : t], axis=0)
        worst = np.maximum(worst, np.abs(step))
    stepped = np.zeros(valid.shape, dtype=bool)
    stepped[valid] = worst > limit
    return stepped


def velocity_agreement(oracle: np.ndarray, rust: np.ndarray, keep: np.ndarray | None = None) -> dict:
    both = np.isfinite(oracle) & np.isfinite(rust)
    if keep is not None:
        both &= keep
    o, r = oracle[both], rust[both]
    if o.size < 2:
        return {"pixels_both": int(o.size), "corr": float("nan"), "scale": float("nan"), "offset": float("nan")}
    corr = float(np.corrcoef(o - o.mean(), r - r.mean())[0, 1])
    # dolphin references velocity to a spatial point; the affine slope is the
    # scale agreement independent of that additive constant.
    (slope, offset), *_ = np.linalg.lstsq(np.vstack([r, np.ones_like(r)]).T, o, rcond=None)
    return {"pixels_both": int(both.sum()), "corr": corr, "scale": float(slope), "offset": float(offset)}


def agreement_rows(
    label: str,
    reference: dict[str, np.ndarray],
    rust: dict[str, np.ndarray],
    result: dict,
    check,
) -> np.ndarray:
    """The parity rows of `rust` against `reference`; returns the pixels both keep."""
    thresholds = LIMITS["limits"]
    ref, mine = summarize(reference), summarize(rust)
    check(
        f"valid_fraction_vs_{label}",
        mine["valid_fraction"] - ref["valid_fraction"],
        -thresholds["valid_fraction_below_oracle"],
        mine["valid_fraction"] >= ref["valid_fraction"] - thresholds["valid_fraction_below_oracle"],
    )
    check(
        f"temporal_coherence_vs_{label}",
        mine["temporal_coherence_mean"] - ref["temporal_coherence_mean"],
        -thresholds["temporal_coherence_below_oracle"],
        mine["temporal_coherence_mean"]
        >= ref["temporal_coherence_mean"] - thresholds["temporal_coherence_below_oracle"],
    )
    ref_valid, rust_valid = np.isfinite(reference["velocity"]), np.isfinite(rust["velocity"])
    ref_steps = cycle_steps(reference["displacement"], ref_valid)
    rust_steps = cycle_steps(rust["displacement"], rust_valid)
    common = ref_valid & rust_valid
    unstepped = ~ref_steps & ~rust_steps
    result["cycle_steps"] = {
        f"{label}_fraction": float(ref_steps.sum() / ref_valid.sum()),
        "rust_fraction": float(rust_steps.sum() / rust_valid.sum()),
        "common_pixels": int(common.sum()),
        "excluded_pixels": int((common & ~unstepped).sum()),
        "excluded_fraction": float((common & ~unstepped).sum() / common.sum()),
    }
    steps = result["cycle_steps"]
    print(
        f"velocity agreement excludes {steps['excluded_pixels']} of {steps['common_pixels']} "
        f"common pixels ({steps['excluded_fraction']:.1%}) with a cycle step in either run"
    )
    check(
        f"rust_cycle_step_fraction_vs_{label}",
        steps["rust_fraction"] - steps[f"{label}_fraction"],
        thresholds["cycle_step_fraction_above_oracle"],
        steps["rust_fraction"] <= steps[f"{label}_fraction"] + thresholds["cycle_step_fraction_above_oracle"],
    )
    agreement = velocity_agreement(reference["velocity"], rust["velocity"], unstepped)
    result["velocity_agreement"] = agreement
    check("velocity_corr", agreement["corr"], thresholds["velocity_corr_min"], agreement["corr"] >= thresholds["velocity_corr_min"])
    check(
        "velocity_scale",
        agreement["scale"],
        thresholds["velocity_scale_tolerance"],
        abs(agreement["scale"] - 1.0) <= thresholds["velocity_scale_tolerance"],
    )
    return common


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-name", choices=sorted(SPEC["fixtures"]), required=True)
    parser.add_argument("--rust-bin", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    files = cslc_files(args.fixture)
    report_only = LIMITS["report_only"].get(args.fixture_name, {}).get("checks", [])
    result: dict = {"fixture": args.fixture_name, "dates": len(files), "checks": []}

    def check(name: str, value: float, limit: float, passed: bool) -> None:
        result["checks"].append(
            {"check": name, "value": value, "limit": limit, "pass": bool(passed), "gating": name not in report_only}
        )

    snaphu, native = (products(args.rust_bin, files, args.work / m, m) for m in ("snaphu", "native"))
    agreement_rows("snaphu", snaphu, native, result, check)
    print(json.dumps(result, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2))
    failed = [c["check"] for c in result["checks"] if c["gating"] and not c["pass"]]
    if failed:
        print(f"native unwrap parity FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("native unwrap parity passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

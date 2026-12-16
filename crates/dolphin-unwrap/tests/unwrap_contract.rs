//! Phase-9 (unwrapping) contract test.
//!
//! The Rust SNAPHU wrapper must reproduce a direct SNAPHU invocation: same
//! wrapped ifg + correlation in, same unwrapped phase + connected components
//! out. Skips when fixtures or the `snaphu` binary are absent.

use std::path::{Path, PathBuf};

use dolphin_core::Cf32;
use dolphin_unwrap::{regrow_conncomps, snaphu_available, unwrap, write_correlation, UnwrapConfig};
use ndarray::{Array2, ArrayView2};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures")
}

fn max_abs_err(a: ArrayView2<f32>, b: ArrayView2<f32>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .fold(0.0, f64::max)
}

#[test]
fn unwrap_matches_direct_snaphu() {
    let dir = fixtures();
    if !dir.join("unw_oracle.npy").exists() {
        eprintln!("skipping unwrap oracle: no fixtures");
        return;
    }
    if !snaphu_available() {
        eprintln!("skipping unwrap oracle: snaphu not on PATH");
        return;
    }
    let ifg: Array2<Cf32> = ndarray_npy::read_npy(dir.join("unw_ifg.npy")).unwrap();
    let corr: Array2<f32> = ndarray_npy::read_npy(dir.join("unw_corr.npy")).unwrap();
    let unw_o: Array2<f32> = ndarray_npy::read_npy(dir.join("unw_oracle.npy")).unwrap();
    let cc_o: Array2<u32> = ndarray_npy::read_npy(dir.join("unw_conncomp.npy")).unwrap();

    let scratch = std::env::temp_dir().join("dolphinrust_unwrap_test");
    std::fs::create_dir_all(&scratch).unwrap();

    let out = unwrap(ifg.view(), corr.view(), &UnwrapConfig::default(), &scratch).unwrap();

    assert!(
        max_abs_err(out.unwrapped.view(), unw_o.view()) < 1e-3,
        "unwrapped phase differs"
    );
    assert_eq!(out.conncomp, cc_o, "connected components differ");
}

/// Issue #302: with dolphin v0.42's parameters (`NCORRLOOKS` = the 17x33
/// phase-linking window's 561 looks, `MINCONNCOMPFRAC 0.001`, MCF init, smooth
/// cost) the wrapper reproduces snaphu-py's `snaphu.unwrap` on a real
/// decorrelated window: same 2π integers at every pixel and the same component
/// labels. At SNAPHU's defaults the window is one component instead of 13
/// (`oracle/gen_unwrap_snaphu_py_v042.py`).
#[test]
fn unwrap_matches_snaphu_py_with_dolphin_parameters() {
    let dir = fixtures();
    if !snaphu_available() {
        eprintln!("skipping snaphu-py oracle: snaphu not on PATH");
        return;
    }
    let read = |name: &str| dir.join(format!("unwsnaphupy_ci_{name}.npy"));
    let ifg: Array2<Cf32> = ndarray_npy::read_npy(read("ifg")).unwrap();
    let corr: Array2<f32> = ndarray_npy::read_npy(read("corr")).unwrap();
    let unw_o: Array2<f32> = ndarray_npy::read_npy(read("oracle")).unwrap();
    let cc_o: Array2<u32> = ndarray_npy::read_npy(read("conncomp")).unwrap();
    let scratch =
        std::env::temp_dir().join(format!("dolphinrust_snaphu_py_{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let cfg = UnwrapConfig {
        ncorrlooks: Some(561.0),
        min_conncomp_frac: Some(0.001),
        ..UnwrapConfig::default()
    };

    let out = unwrap(ifg.view(), corr.view(), &cfg, &scratch).unwrap();
    std::fs::remove_dir_all(&scratch).unwrap();

    let cycles = |unw: &Array2<f32>| {
        ndarray::Zip::from(unw)
            .and(&ifg)
            .map_collect(|&u, z| ((u - z.arg()) / std::f32::consts::TAU).round() as i32)
    };
    assert_eq!(cycles(&out.unwrapped), cycles(&unw_o), "2π integers differ");
    assert_eq!(out.conncomp, cc_o, "connected components differ");
}

/// Issue #302: dolphin v0.42 regrows components on the ambiguity-transferred
/// phase with `MINCONNCOMPFRAC 0.0001`; the wrapper's regrow gives snaphu-py
/// `grow_conncomps`'s labels (32 here, against 13 from the unwrap itself).
#[test]
fn regrow_matches_snaphu_py_grow_conncomps() {
    let dir = fixtures();
    if !snaphu_available() {
        eprintln!("skipping snaphu-py regrow oracle: snaphu not on PATH");
        return;
    }
    let read = |name: &str| dir.join(format!("unwsnaphupy_ci_{name}.npy"));
    let corr: Array2<f32> = ndarray_npy::read_npy(read("corr")).unwrap();
    let unw_o: Array2<f32> = ndarray_npy::read_npy(read("oracle")).unwrap();
    let regrow_o: Array2<u32> = ndarray_npy::read_npy(read("regrow")).unwrap();
    let scratch = std::env::temp_dir().join(format!("dolphinrust_regrow_{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let cfg = UnwrapConfig {
        ncorrlooks: Some(561.0),
        ..UnwrapConfig::default()
    };

    let corr_path = write_correlation(&scratch, corr.view()).unwrap();
    let labels = regrow_conncomps(unw_o.view(), &corr_path, &cfg, 0.0001, &scratch).unwrap();
    std::fs::remove_dir_all(&scratch).unwrap();

    assert_eq!(labels, regrow_o, "regrown components differ");
}

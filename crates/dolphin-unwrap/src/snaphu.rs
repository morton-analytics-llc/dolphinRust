//! SNAPHU subprocess wrapper (port of dolphin's `unwrap/` SNAPHU dispatch).
//!
//! dolphin contains no unwrapping math — it drives the external SNAPHU solver,
//! and so do we. The wrapped interferogram and correlation are written as flat
//! binary, SNAPHU is invoked, and the unwrapped phase + connected-component
//! labels are read back. Flat-binary I/O assumes a little-endian host (matches
//! SNAPHU's native-endian format and numpy's `.tofile`).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use dolphin_core::Cf32;
use ndarray::{Array2, ArrayView2};

/// SNAPHU cost mode.
#[derive(Debug, Clone, Copy)]
pub enum CostMode {
    /// Smooth-solution cost (SNAPHU `-s`); dolphin's default.
    Smooth,
    /// Deformation cost (SNAPHU `-d`).
    Defo,
    /// Topography cost (SNAPHU `-t`).
    Topo,
}

/// SNAPHU initialization method.
#[derive(Debug, Clone, Copy)]
pub enum InitMethod {
    /// Minimum-cost-flow initialization (SNAPHU `--mcf`).
    Mcf,
    /// Minimum-spanning-tree initialization (SNAPHU `--mst`).
    Mst,
}

/// SNAPHU invocation configuration.
#[derive(Debug, Clone)]
pub struct UnwrapConfig {
    /// SNAPHU statistical cost mode.
    pub cost: CostMode,
    /// SNAPHU phase-unwrapping initialization method.
    pub init: InitMethod,
    /// Tile grid as `(rows, cols)`; `(1, 1)` disables tiling.
    pub ntiles: (usize, usize),
    /// Tile overlap in pixels as `(row_overlap, col_overlap)`.
    pub tile_overlap: (usize, usize),
    /// Re-optimize the tiled solution as one tile (`SINGLETILEREOPTIMIZE`).
    pub single_tile_reoptimize: bool,
    /// Number of parallel tile-solving processes (`--nproc`).
    pub nproc: usize,
    /// Path to (or name of) the SNAPHU executable.
    pub snaphu_path: String,
    /// Effective looks behind the correlation (`NCORRLOOKS`); `None` keeps
    /// SNAPHU's default.
    pub ncorrlooks: Option<f64>,
    /// Smallest connected component as a fraction of the grid
    /// (`MINCONNCOMPFRAC`); `None` keeps SNAPHU's default.
    pub min_conncomp_frac: Option<f64>,
}

impl Default for UnwrapConfig {
    fn default() -> Self {
        Self {
            cost: CostMode::Smooth,
            init: InitMethod::Mcf,
            ntiles: (1, 1),
            tile_overlap: (0, 0),
            single_tile_reoptimize: false,
            nproc: 1,
            snaphu_path: "snaphu".to_string(),
            ncorrlooks: None,
            min_conncomp_frac: None,
        }
    }
}

/// Unwrapped phase + connected-component labels.
pub struct UnwrapResult {
    /// Unwrapped phase in radians, `(rows, cols)`.
    pub unwrapped: Array2<f32>,
    /// Connected-component labels, `(rows, cols)` (0 = masked/no component).
    pub conncomp: Array2<u32>,
}

/// Errors from the SNAPHU dispatch.
#[derive(Debug, thiserror::Error)]
pub enum UnwrapError {
    /// Scratch-file read/write failure.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// SNAPHU exited non-zero; carries its stderr.
    #[error("snaphu failed: {0}")]
    Snaphu(String),
    /// A SNAPHU output raster did not match the expected shape.
    #[error("output shape mismatch: {0}")]
    Shape(String),
}

/// Convenience alias for fallible unwrapping.
pub type Result<T> = std::result::Result<T, UnwrapError>;

/// Unwrap a wrapped interferogram with SNAPHU, writing scratch files in `scratch`.
///
/// # Errors
/// Returns `Err` if scratch I/O fails, SNAPHU exits non-zero, or the outputs are
/// the wrong size.
pub fn unwrap(
    wrapped: ArrayView2<Cf32>,
    correlation: ArrayView2<f32>,
    cfg: &UnwrapConfig,
    scratch: &Path,
) -> Result<UnwrapResult> {
    let corr_path = write_correlation(scratch, correlation)?;
    unwrap_with_corr(wrapped, &corr_path, cfg, scratch)
}

/// Serialize the correlation raster to `corr.f4` in `dir`, returning its path.
///
/// The network unwrap hoists this out of the per-ifg loop: the correlation is
/// identical across every pair, so it is written once and the file reused for
/// all ifgs (Tier-1 #3).
///
/// # Errors
/// Returns `Err` if the write fails.
pub fn write_correlation(dir: &Path, correlation: ArrayView2<f32>) -> Result<PathBuf> {
    let corr_path = dir.join("corr.f4");
    std::fs::write(&corr_path, f32_bytes(correlation))?;
    Ok(corr_path)
}

/// Unwrap a wrapped interferogram with SNAPHU, reusing a correlation raster
/// already written to `corr_path`. The ifg + outputs live in `scratch`; only the
/// shared correlation file is supplied externally.
///
/// # Errors
/// Returns `Err` if scratch I/O fails, SNAPHU exits non-zero, or the outputs are
/// the wrong size.
pub fn unwrap_with_corr(
    wrapped: ArrayView2<Cf32>,
    corr_path: &Path,
    cfg: &UnwrapConfig,
    scratch: &Path,
) -> Result<UnwrapResult> {
    let (rows, cols) = wrapped.dim();
    let ifg_path = scratch.join("ifg.c8");
    let unw_path = scratch.join("unw.f4");
    let cc_path = scratch.join("conncomp.u4");

    std::fs::write(&ifg_path, complex_bytes(wrapped))?;
    run_snaphu(cfg, &ifg_path, corr_path, &unw_path, &cc_path, cols)?;

    let unwrapped = read_f32(&unw_path, (rows, cols))?;
    let conncomp = read_u32(&cc_path, (rows, cols))?;
    Ok(UnwrapResult {
        unwrapped,
        conncomp,
    })
}

/// Whether a `snaphu` binary on `PATH` can be run.
///
/// The probe is spawned through [`dolphin_core::process::spawn_isolated`]: a
/// plain spawn hands the child every HDF5 file this process has open, and the
/// child holds their locks until it exits (#191).
pub fn snaphu_available() -> bool {
    let mut probe = Command::new("snaphu");
    probe
        .arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    dolphin_core::process::spawn_isolated(&mut probe)
        .and_then(|mut child| child.wait())
        .is_ok()
}

/// Build and run the SNAPHU command, erroring on a non-zero exit.
fn run_snaphu(
    cfg: &UnwrapConfig,
    ifg: &Path,
    corr: &Path,
    unw: &Path,
    cc: &Path,
    cols: usize,
) -> Result<()> {
    let mut cmd = Command::new(&cfg.snaphu_path);
    cmd.arg(cost_flag(cfg.cost)).arg(init_flag(cfg.init));
    cmd.args(["-C", "CONNCOMPOUTTYPE UINT"]);
    cmd.args(["-C", "OUTFILEFORMAT FLOAT_DATA"]);
    cmd.args(["-C", "CORRFILEFORMAT FLOAT_DATA"]);
    if let Some(looks) = cfg.ncorrlooks {
        cmd.args(["-C", &format!("NCORRLOOKS {looks}")]);
    }
    if let Some(fraction) = cfg.min_conncomp_frac {
        cmd.args(["-C", &format!("MINCONNCOMPFRAC {fraction}")]);
    }
    cmd.arg("-c").arg(corr).arg("-o").arg(unw).arg("-g").arg(cc);
    add_tiling(&mut cmd, cfg);
    cmd.arg(ifg).arg(cols.to_string());
    execute(&mut cmd)
}

/// Relabel connected components on an already-unwrapped phase with SNAPHU's
/// `REGROWCONNCOMPS` mode, as snaphu-py `grow_conncomps` does
/// (`snaphu/_conncomp.py:regrow_conncomp_from_unw`). dolphin v0.42 runs it
/// after transferring ambiguities back to the original phase
/// (`unwrap/_unwrap.py:565-573`). Non-finite phase is written as zero, as
/// snaphu-py's `nan_to_zero` does.
///
/// # Errors
/// Returns `Err` if scratch I/O fails, SNAPHU exits non-zero, or the labels are
/// the wrong size.
pub fn regrow_conncomps(
    unwrapped: ArrayView2<f32>,
    corr_path: &Path,
    cfg: &UnwrapConfig,
    min_conncomp_frac: f64,
    scratch: &Path,
) -> Result<Array2<u32>> {
    let (rows, cols) = unwrapped.dim();
    let unw_path = scratch.join("regrow_unw.f4");
    let cc_path = scratch.join("regrow_conncomp.u4");
    let finite = unwrapped.mapv(|value| if value.is_finite() { value } else { 0.0 });
    std::fs::write(&unw_path, f32_bytes(finite.view()))?;

    let mut cmd = Command::new(&cfg.snaphu_path);
    cmd.arg(cost_flag(cfg.cost));
    cmd.args(["-C", "REGROWCONNCOMPS TRUE"]);
    cmd.args(["-C", "INFILEFORMAT FLOAT_DATA"]);
    cmd.args(["-C", "UNWRAPPEDINFILEFORMAT FLOAT_DATA"]);
    cmd.args(["-C", "CORRFILEFORMAT FLOAT_DATA"]);
    cmd.args(["-C", "CONNCOMPOUTTYPE UINT"]);
    if let Some(looks) = cfg.ncorrlooks {
        cmd.args(["-C", &format!("NCORRLOOKS {looks}")]);
    }
    cmd.args(["-C", &format!("MINCONNCOMPFRAC {min_conncomp_frac}")]);
    cmd.arg("-c").arg(corr_path).arg("-g").arg(&cc_path);
    cmd.arg("-o").arg(scratch.join("regrow_out.f4"));
    cmd.arg(&unw_path).arg(cols.to_string());
    execute(&mut cmd)?;
    read_u32(&cc_path, (rows, cols))
}

/// Run a SNAPHU command, erroring with its stderr on a non-zero exit.
fn execute(cmd: &mut Command) -> Result<()> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = dolphin_core::process::spawn_isolated(cmd)?.wait_with_output()?;
    if output.status.success() {
        return Ok(());
    }
    Err(UnwrapError::Snaphu(
        String::from_utf8_lossy(&output.stderr).into_owned(),
    ))
}

/// Add multi-tile flags when more than one tile is requested.
///
/// The region parameters follow dolphin v0.42 `unwrap/_snaphu_py.py:136-138`
/// (`tile_cost_thresh=500`, `min_region_size=300`); SNAPHU reads them only
/// when tiled.
fn add_tiling(cmd: &mut Command, cfg: &UnwrapConfig) {
    if cfg.ntiles == (1, 1) {
        return;
    }
    let (nrow, ncol) = cfg.ntiles;
    let (rov, cov) = cfg.tile_overlap;
    cmd.args([
        "--tile",
        &nrow.to_string(),
        &ncol.to_string(),
        &rov.to_string(),
        &cov.to_string(),
    ]);
    cmd.args(["--nproc", &cfg.nproc.to_string()]);
    cmd.args(["-C", "TILECOSTTHRESH 500"]);
    cmd.args(["-C", "MINREGIONSIZE 300"]);
    if cfg.single_tile_reoptimize {
        cmd.args(["-C", "SINGLETILEREOPTIMIZE TRUE"]);
    }
}

fn cost_flag(cost: CostMode) -> &'static str {
    match cost {
        CostMode::Smooth => "-s",
        CostMode::Defo => "-d",
        CostMode::Topo => "-t",
    }
}

fn init_flag(init: InitMethod) -> &'static str {
    match init {
        InitMethod::Mcf => "--mcf",
        InitMethod::Mst => "--mst",
    }
}

/// Serialize a complex array as interleaved little-endian `(re, im)` floats.
fn complex_bytes(arr: ArrayView2<Cf32>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(arr.len() * 8);
    arr.iter().for_each(|z| {
        bytes.extend_from_slice(&z.re.to_le_bytes());
        bytes.extend_from_slice(&z.im.to_le_bytes());
    });
    bytes
}

/// Serialize an f32 array as little-endian floats.
fn f32_bytes(arr: ArrayView2<f32>) -> Vec<u8> {
    arr.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Read a row-major little-endian f32 raster of the given shape.
fn read_f32(path: &Path, shape: (usize, usize)) -> Result<Array2<f32>> {
    let bytes = std::fs::read(path)?;
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Array2::from_shape_vec(shape, values).map_err(|e| UnwrapError::Shape(e.to_string()))
}

/// Read a row-major little-endian u32 raster of the given shape.
fn read_u32(path: &Path, shape: (usize, usize)) -> Result<Array2<u32>> {
    let bytes = std::fs::read(path)?;
    let values: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Array2::from_shape_vec(shape, values).map_err(|e| UnwrapError::Shape(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::os::unix::fs::PermissionsExt;

    /// #214: SNAPHU runs without the parent's open files (libhdf5 opens them
    /// without `O_CLOEXEC`), so it cannot hold their `flock`s while it runs.
    #[test]
    fn snaphu_child_does_not_inherit_open_descriptors() {
        let scratch =
            std::env::temp_dir().join(format!("dolphin_snaphu_fds_{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let held = CString::new(scratch.join("held").to_str().unwrap()).unwrap();
        // SAFETY: plain open of a scratch file; closed below.
        let descriptor = unsafe { libc::open(held.as_ptr(), libc::O_RDWR | libc::O_CREAT, 0o600) };
        assert!(descriptor > 2);
        let probe = scratch.join("probe.sh");
        std::fs::write(
            &probe,
            format!("#!/bin/sh\nif [ -e /dev/fd/{descriptor} ]; then echo inherited >&2; else echo isolated >&2; fi\nexit 1\n"),
        )
        .unwrap();
        std::fs::set_permissions(&probe, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cfg = UnwrapConfig {
            snaphu_path: probe.to_str().unwrap().to_string(),
            ..UnwrapConfig::default()
        };
        let wrapped = ndarray::Array2::from_elem((2, 2), Cf32::new(1.0, 0.0));
        let result = unwrap_with_corr(wrapped.view(), &scratch.join("corr.f4"), &cfg, &scratch);
        // SAFETY: closes the descriptor opened above.
        unsafe { libc::close(descriptor) };
        std::fs::remove_dir_all(&scratch).unwrap();
        match result {
            Err(UnwrapError::Snaphu(stderr)) => assert_eq!(stderr.trim(), "isolated"),
            Err(other) => panic!("probe should fail with its stderr, got {other}"),
            Ok(_) => panic!("probe exits non-zero"),
        }
    }
}

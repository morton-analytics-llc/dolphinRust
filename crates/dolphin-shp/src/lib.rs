//! Statistically homogeneous pixel (SHP) selection — port of `dolphin/shp/`.
//!
//! GLRT test under a Rayleigh amplitude model (`_glrt.py`, chi-squared
//! threshold via `statrs`) and the non-parametric KS test (`_ks.py`, the
//! numba `njit(parallel=True)` hot loop → `rayon`). Produces the boolean
//! neighbor array `(out_rows, out_cols, win_h, win_w)` consumed by covariance
//! estimation for adaptive multilooking. `shape` refines a mask with a
//! complex-angular-central-Gaussian shape test (opt-in `glrt_shape`, #109).
#![warn(missing_docs)]

pub mod glrt;
pub mod ks;
pub mod shape;
pub mod window;

pub use glrt::estimate_neighbors_glrt;
pub use ks::estimate_neighbors_ks;
pub use shape::{refine_neighbors_shape, shape_threshold, tyler_shape};

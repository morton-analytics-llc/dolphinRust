//! Statistically homogeneous pixel (SHP) selection — port of `dolphin/shp/`.
//!
//! GLRT test under a Rayleigh amplitude model (`_glrt.py`, chi-squared
//! threshold via `statrs`) and the non-parametric KS test (`_ks.py`, the
//! numba `njit(parallel=True)` hot loop → `rayon`). Produces the boolean
//! neighbor array `(out_rows, out_cols, win_h, win_w)` consumed by covariance
//! estimation for adaptive multilooking. `shape` refines a mask with a
//! complex-angular-central-Gaussian shape test (opt-in `glrt_shape`, #109).
//! `gaussian` gives dolphin v0.42.8's fixed Gaussian multilook weights and
//! Kish's effective number of looks (research layer, #177). `spatial_coherence`
//! gives spatial phase coherence, its NSPC mask statistic, the phase coherence
//! indicator and the PCI-scaled search window of adaptive neighborhood sizing
//! (research layer, #269).
#![warn(missing_docs)]

pub mod gaussian;
pub mod glrt;
pub mod ks;
pub mod shape;
pub mod spatial_coherence;
pub mod window;

pub use gaussian::{effective_number_of_looks, gaussian_weights};
pub use glrt::estimate_neighbors_glrt;
pub use ks::estimate_neighbors_ks;
pub use shape::{refine_neighbors_shape, shape_threshold, tyler_shape};
pub use spatial_coherence::{
    ans_window_scale, corrected_spatial_phase_coherence, minimum_window_scale, neighborhood_spc,
    pci_ring, phase_coherence_indicator, ring_spc, scaled_window_support, valid_pixels,
};

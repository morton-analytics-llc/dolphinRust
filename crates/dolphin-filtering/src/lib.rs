//! Phase filters — port of `dolphin/filtering.py` and `goldstein.py`.
//!
//! Long-wavelength FFT Gaussian high-pass filter and the Goldstein adaptive
//! filter, both via `rustfft`. Used as optional pre-unwrap stages.
#![warn(missing_docs)]

pub mod fft;
pub mod filters;

pub use filters::{
    filter_long_wavelength, goldstein, masked_gaussian_fill, masked_gaussian_lowpass,
    weighted_gaussian_lowpass,
};

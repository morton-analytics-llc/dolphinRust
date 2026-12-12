//! Atmospheric phase corrections (ionospheric + tropospheric) for the dolphinRust
//! displacement pipeline.
//!
//! Both corrections produce a **per-acquisition range delay in meters** on the
//! frame grid; [`apply::subtract_delay`] removes the per-date delay (referenced to
//! acquisition 0) from the LOS-phase displacement time series, before velocity.
//! Both are **opt-in** (off by default): the workflow enables them only when
//! correction files are supplied (matching dolphin, where corrections are auxiliary
//! product layers).
//!
//! - [`ionosphere`] — IONEX TEC maps → `1/f²`-scaled L-band range delay. The
//!   dominant atmospheric term at L-band (~18× C-band for the same TEC).
//! - [`troposphere`] — OPERA L4 netCDF ingest (non-dispersive delay), resampled to
//!   the frame grid; [`raider`] is the gated fallback.
//! - [`solid_earth_tide`] — lunisolar solid-earth tide. Not a propagation delay
//!   but real ground motion; modelled as an equivalent range delay so it goes
//!   through the same subtraction. Needs no external data file, only the
//!   acquisition time and per-pixel LOS geometry.
//! - [`plate_motion`] — rigid tectonic plate motion (ITRF2020 PMM Euler poles).
//!   Also real ground motion, not a propagation delay; modelled as an
//!   equivalent range-rate delay that accumulates linearly over the stack.
//!   Needs no external data file, only the acquisition time and per-pixel LOS
//!   geometry, like [`solid_earth_tide`].
//! - [`split_spectrum`] — NISAR main/side-band (`frequencyA`/`frequencyB`)
//!   split-spectrum ionosphere from the two bands' unwrapped phase, with a
//!   `dolphin-filtering` Gaussian low-pass.
//!
//! See `CLAUDE.md` in this crate for the delay math.
#![warn(missing_docs)]

pub mod apply;
pub mod error;
pub mod geometry;
pub mod ionosphere;
pub mod plate_motion;
pub mod raider;
pub mod ramp;
pub mod solid_earth_tide;
pub mod split_spectrum;
pub mod troposphere;

pub use apply::subtract_delay;
pub use error::{CorrectionError, Result};
pub use geometry::{resolve_los_geometry, LosGeometry};
pub use ionosphere::{read_ionex, vtec_to_range_delay, IonexMaps, K_IONO, SPEED_OF_LIGHT};
pub use plate_motion::{
    plate_by_name, plate_motion_range_delay_rate_grid, resolve_euler_pole, EulerPoleVector,
    ITRF2020_PMM,
};
pub use solid_earth_tide::{tide_displacement_enu, tide_range_delay_grid, LonLatGrid};
pub use split_spectrum::{
    correct_band_cycles, estimate_ionosphere, lowpass_ionosphere, side_band_cycle_offset,
    split_spectrum_sigma, weighted_lowpass_ionosphere, BandPhase, SplitSpectrumError,
    IONOSPHERE_COHERENCE_THRESHOLD, IONOSPHERE_FILTER_SIGMA_M, IONOSPHERE_POSTING_M,
};
pub use troposphere::{read_l4_netcdf, resample_bilinear, DelayGrid};

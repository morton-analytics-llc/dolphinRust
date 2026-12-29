//! Unwrapping dispatch — port of `dolphin/unwrap/`.
//!
//! Thin orchestration over external unwrappers (SNAPHU, tophu, spurt,
//! whirlwind). dolphin contains no unwrapping math; this crate shells out to
//! the SNAPHU binary and manages tiling, nodata propagation, and connected
//! components. Not a reimplementation target.
#![warn(missing_docs)]

mod bridge;
pub mod native;
pub mod snaphu;
pub mod tophu;
pub mod whirlwind;

pub use bridge::{bridge, nearest_pixels, BridgeConfig};
pub use snaphu::{
    regrow_conncomps, snaphu_available, unwrap, unwrap_with_corr, write_correlation, CostMode,
    InitMethod, UnwrapConfig, UnwrapError, UnwrapResult,
};
pub use tophu::{unwrap_multiscale, TophuConfig};
pub use whirlwind::{unwrap_whirlwind, WhirlwindConfig, WhirlwindError};

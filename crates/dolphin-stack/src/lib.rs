//! Ministack planning for the Ansari et al. (2017) sequential estimator —
//! port of `dolphin/stack.py` `MiniStackPlanner`. Pure planning logic, no
//! numerics.
//!
//! A stack of `num_slc` real SLCs is partitioned into `ministack_size` batches.
//! Each ministack compresses to one SLC, carried forward as the leading
//! element(s) of later ministacks (up to `max_num_compressed`). The
//! [`CompressedSlcPlan`] sets the reference-index convention.
//!
//! [`adaptive_segments`] is a data-driven alternative to the fixed size: it
//! partitions the dates from a temporal coherence matrix (issue #108), and
//! [`MiniStackPlanner::plan_segments`] plans the resulting variable sizes.
#![warn(missing_docs)]

mod adaptive;

pub use adaptive::{adaptive_segments, otsu_threshold, SegmentLimits};

use dolphin_core::config::CompressedSlcPlan;

/// One planned ministack: prepended compressed SLCs followed by real SLCs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MiniStack {
    /// Global zero-based block identifier, including any resumed prefix.
    pub block_id: usize,
    /// Number of prior compressed SLCs prepended to this ministack.
    pub num_compressed: usize,
    /// Index (into the real SLC list) of this ministack's first real SLC.
    pub real_start: usize,
    /// Number of real SLCs in this ministack.
    pub num_real: usize,
    /// Reference index for phase-linking output (may be -1 = last).
    pub output_reference_idx: isize,
    /// Reference index for compressed-SLC creation (may be -1 = last).
    pub compressed_reference_idx: isize,
}

impl MiniStack {
    /// Total SLCs in the ministack (compressed + real).
    #[must_use]
    pub fn size(&self) -> usize {
        self.num_compressed + self.num_real
    }

    /// Global block IDs whose compressed SLCs are carried into this block.
    ///
    /// The range is oldest to newest and already reflects
    /// [`MiniStackPlanner::max_num_compressed`] eviction.
    pub fn carried_parent_ids(&self) -> std::ops::Range<usize> {
        self.block_id - self.num_compressed..self.block_id
    }

    /// Resolve and validate the phase-link output reference for this block.
    ///
    /// # Errors
    /// Returns `Err` when the reference is less than `-1` or outside the
    /// combined compressed-plus-real stack.
    pub fn resolved_output_reference_idx(&self) -> Result<usize, &'static str> {
        resolve_reference_index(self.output_reference_idx, self.size())
    }

    /// Resolve and validate the compression reference for this block.
    ///
    /// # Errors
    /// Returns `Err` when the reference is less than `-1` or outside the
    /// combined compressed-plus-real stack.
    pub fn resolved_compressed_reference_idx(&self) -> Result<usize, &'static str> {
        resolve_reference_index(self.compressed_reference_idx, self.size())
    }
}

/// Resolve a dolphin-style reference index against `len`.
///
/// `-1` selects the last element. Other negative values, an empty input, and
/// non-negative indices outside the input fail before a consumer can index.
///
/// # Errors
/// Returns `Err` when `reference_idx` cannot identify an element of `len`.
pub fn resolve_reference_index(reference_idx: isize, len: usize) -> Result<usize, &'static str> {
    if len == 0 {
        return Err("cannot resolve a reference in an empty ministack");
    }
    if reference_idx == -1 {
        return Ok(len - 1);
    }
    let resolved =
        usize::try_from(reference_idx).map_err(|_| "reference index must be -1 or non-negative")?;
    if resolved >= len {
        return Err("reference index is outside the ministack");
    }
    Ok(resolved)
}

/// Plans the sequence of ministacks for a stack of real SLCs.
#[derive(Debug, Clone, Copy)]
pub struct MiniStackPlanner {
    /// Number of real SLCs in the full stack.
    pub num_slc: usize,
    /// Cap on the number of compressed SLCs carried into any ministack.
    pub max_num_compressed: usize,
    /// Configured phase-linking output reference index; `None` takes the
    /// plan's default (dolphin `MiniStackPlanner.output_reference_idx`).
    pub output_reference_idx: Option<isize>,
    /// Compressed-SLC carry-forward convention.
    pub compressed_slc_plan: CompressedSlcPlan,
}

impl MiniStackPlanner {
    /// Partition the stack into ministacks of `ministack_size` real SLCs each,
    /// resolving the compressed carry-forward and reference indices.
    ///
    /// # Errors
    /// Returns `Err` if `ministack_size < 2` (dolphin's minimum).
    pub fn plan(&self, ministack_size: usize) -> Result<Vec<MiniStack>, &'static str> {
        self.plan_with_offset(ministack_size, 0)
    }

    /// Plan ministacks for a stack that **resumes** an earlier run, where
    /// `batch_offset` ministacks have already been sealed and compressed. The
    /// batch index (which sets `num_compressed` and the reference indices) is
    /// shifted by `batch_offset` so the carried-compressed accounting continues
    /// the prior sequence, while `real_start` stays relative to this (tail) stack.
    /// `plan` is the special case `batch_offset = 0`.
    ///
    /// The resumed tail must begin on a ministack boundary — guaranteed because a
    /// sealed ministack is always full, so `batch_offset · ministack_size` real
    /// SLCs precede the tail.
    ///
    /// # Errors
    /// Returns `Err` if `ministack_size < 2` (dolphin's minimum), or if
    /// `LastPerMinistack` would span more than one ministack: from the third
    /// ministack on it references each to the previous ministack's last date,
    /// and the series is stitched as single-referenced, so displacement would
    /// silently carry that offset (#164; dolphin ≥ 0.40 raises here too).
    pub fn plan_with_offset(
        &self,
        ministack_size: usize,
        batch_offset: usize,
    ) -> Result<Vec<MiniStack>, &'static str> {
        if ministack_size < 2 {
            return Err("cannot create ministacks with size < 2");
        }
        if self.compressed_slc_plan == CompressedSlcPlan::LastPerMinistack
            && (batch_offset > 0 || self.num_slc > ministack_size)
        {
            return Err("'last_per_ministack' cannot be used for multiple ministacks");
        }
        let segments = (0..self.num_slc)
            .step_by(ministack_size)
            .map(|start| ministack_size.min(self.num_slc - start));
        self.plan_from_segments(segments, batch_offset)
    }

    /// Plan ministacks of the given real-SLC counts, in date order — the
    /// variable-size alternative to [`Self::plan`], e.g. for the
    /// [`adaptive_segments`] partition (issue #108). Uniform segments
    /// reproduce `plan` exactly.
    ///
    /// # Errors
    /// Returns `Err` if a segment is empty, the segments do not sum to
    /// `num_slc`, or `LastPerMinistack` would span more than one ministack.
    pub fn plan_segments(&self, segments: &[usize]) -> Result<Vec<MiniStack>, &'static str> {
        if segments.contains(&0) {
            return Err("cannot create an empty ministack");
        }
        if segments.iter().sum::<usize>() != self.num_slc || segments.is_empty() {
            return Err("ministack segments must tile the stack exactly");
        }
        if self.compressed_slc_plan == CompressedSlcPlan::LastPerMinistack && segments.len() > 1 {
            return Err("'last_per_ministack' cannot be used for multiple ministacks");
        }
        self.plan_from_segments(segments.iter().copied(), 0)
    }

    /// Lay `segments` end to end as ministacks, the first carrying
    /// `batch_offset` prior batches, and validate every reference index.
    fn plan_from_segments(
        &self,
        segments: impl Iterator<Item = usize>,
        batch_offset: usize,
    ) -> Result<Vec<MiniStack>, &'static str> {
        let starts = segments.scan(0, |next_start, num_real| {
            let start = *next_start;
            *next_start += num_real;
            Some((start, num_real))
        });
        let ministacks = starts
            .enumerate()
            .map(|(batch, (start, num_real))| self.batch(batch + batch_offset, start, num_real))
            .collect::<Vec<_>>();
        for ministack in &ministacks {
            ministack.resolved_output_reference_idx()?;
            ministack.resolved_compressed_reference_idx()?;
        }
        Ok(ministacks)
    }

    /// Build the `batch`-th ministack of `num_real` SLCs starting at real-SLC
    /// index `start`. `batch` equals the number of compressed SLCs produced so far.
    fn batch(&self, batch: usize, start: usize, num_real: usize) -> MiniStack {
        let num_compressed = batch.min(self.max_num_compressed);
        let (output_reference_idx, compressed_reference_idx) = self.references(num_compressed);
        MiniStack {
            block_id: batch,
            num_compressed,
            real_start: start,
            num_real,
            output_reference_idx,
            compressed_reference_idx,
        }
    }

    /// Resolve `(output_reference_idx, compressed_reference_idx)` for a ministack
    /// carrying `num_compressed` compressed SLCs, per the plan.
    ///
    /// `AlwaysFirst` is dolphin v0.42.9 `stack.py`: the compressed SLC is formed
    /// against the newest carried one, and so is the output unless configured.
    /// That count is a position because the carried compressed SLCs always lead
    /// the combined ministack (#176). `LastPerMinistack` takes the same output
    /// default and forms the compressed SLC against the last date (#206).
    fn references(&self, num_compressed: usize) -> (isize, isize) {
        let ncc = num_compressed as isize;
        let newest = (ncc - 1).max(0);
        let configured = self.output_reference_idx;
        match self.compressed_slc_plan {
            CompressedSlcPlan::AlwaysFirst => (configured.unwrap_or(newest), newest),
            CompressedSlcPlan::AlwaysFirstLegacy => {
                let oldest = configured.unwrap_or(0);
                (oldest, oldest)
            }
            CompressedSlcPlan::FirstPerMinistack => (configured.unwrap_or(0), ncc),
            CompressedSlcPlan::LastPerMinistack => (configured.unwrap_or(newest), -1),
        }
    }
}

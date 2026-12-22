//! Data-driven ministack partitioning (issue #108), after the Adaptive
//! Sequential Estimator of Wang et al. (2025, Int. J. Appl. Earth Obs.
//! Geoinf. 139): Otsu's threshold on the temporal coherence matrix separates
//! coherent from decorrelated date pairs, the stack is cut wherever adjacent
//! dates fall in the decorrelated class, and subsets shorter than the minimum
//! merge into the neighbour they are more coherent with.
//!
//! The partition is a sequence of real-SLC counts for
//! [`crate::MiniStackPlanner::plan_segments`]; it is not wired into the
//! workflow, which still plans fixed `ministack_size` batches.

use ndarray::ArrayView2;

/// Size bounds on an adaptive partition's segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentLimits {
    /// Smallest segment kept on its own (dolphin's minimum ministack is 2).
    pub min_size: usize,
    /// Largest segment; longer coherent runs split into balanced segments.
    /// At least `2 * min_size`, so a split never yields a short segment.
    pub max_size: usize,
}

/// Otsu's threshold: the value splitting `values` into a low and a high class
/// with the largest between-class variance `w_low · w_high · (μ_low − μ_high)²`.
///
/// Returns the low class's largest value (values `≤` it are low), or `None`
/// when `values` holds fewer than two distinct values. Ties keep the lowest
/// split.
#[must_use]
pub fn otsu_threshold(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let count = sorted.len() as f64;
    let total: f64 = sorted.iter().sum();
    let prefix_sums = sorted.iter().scan(0.0, |sum, value| {
        *sum += value;
        Some(*sum)
    });
    let splits = prefix_sums
        .enumerate()
        .zip(sorted.windows(2))
        .filter(|(_, pair)| pair[0] < pair[1])
        .map(|((index, low_sum), pair)| {
            let low_count = (index + 1) as f64;
            let high_count = count - low_count;
            let mean_gap = low_sum / low_count - (total - low_sum) / high_count;
            let variance = low_count * high_count * mean_gap * mean_gap / (count * count);
            (variance, pair[0])
        });
    splits
        .reduce(|best, split| if split.0 > best.0 { split } else { best })
        .map(|(_, threshold)| threshold)
}

/// Partition the dates of a `num_dates × num_dates` temporal coherence matrix
/// into contiguous segments (real-SLC counts, in date order).
///
/// The Otsu threshold is taken over the strictly upper triangle (the matrix is
/// symmetric); the stack is cut between dates `i` and `i + 1` when their
/// coherence is at or below it. A segment shorter than `min_size` merges into
/// the neighbour whose boundary coherence is higher (the earlier on a tie),
/// then segments longer than `max_size` split into the fewest balanced pieces.
/// A matrix with one coherence class is not cut.
///
/// # Errors
/// Returns `Err` if `min_size < 2`, `max_size < 2 * min_size`, or the matrix
/// is empty, not square, or holds a non-finite value.
pub fn adaptive_segments(
    coherence: ArrayView2<f64>,
    limits: SegmentLimits,
) -> Result<Vec<usize>, &'static str> {
    validate(coherence, limits)?;
    let num_dates = coherence.nrows();
    let upper: Vec<f64> = coherence
        .indexed_iter()
        .filter(|((row, col), _)| row < col)
        .map(|(_, value)| *value)
        .collect();
    let adjacent: Vec<f64> = (1..num_dates)
        .map(|date| coherence[(date - 1, date)])
        .collect();
    let threshold = otsu_threshold(&upper).unwrap_or(f64::NEG_INFINITY);
    let (segments, boundaries) = cut(&adjacent, threshold);
    let segments = merge_short(segments, boundaries, limits.min_size);
    Ok(segments
        .into_iter()
        .flat_map(|length| balanced_split(length, limits.max_size))
        .collect())
}

fn validate(coherence: ArrayView2<f64>, limits: SegmentLimits) -> Result<(), &'static str> {
    if limits.min_size < 2 {
        return Err("cannot create ministacks with size < 2");
    }
    if limits.max_size < 2 * limits.min_size {
        return Err("max_size must be at least twice min_size");
    }
    if coherence.is_empty() || !coherence.is_square() {
        return Err("coherence matrix must be square and non-empty");
    }
    if !coherence.iter().all(|value| value.is_finite()) {
        return Err("coherence matrix holds a non-finite value");
    }
    Ok(())
}

/// Cut where adjacent-date coherence is at or below `threshold`: segment
/// lengths and the coherence across each cut (one fewer than the segments).
fn cut(adjacent: &[f64], threshold: f64) -> (Vec<usize>, Vec<f64>) {
    let boundaries: Vec<(usize, f64)> = adjacent
        .iter()
        .enumerate()
        .filter(|(_, value)| **value <= threshold)
        .map(|(date, value)| (date + 1, *value))
        .collect();
    let edges = std::iter::once(0)
        .chain(boundaries.iter().map(|(date, _)| *date))
        .chain(std::iter::once(adjacent.len() + 1));
    let edges: Vec<usize> = edges.collect();
    let segments = edges.windows(2).map(|pair| pair[1] - pair[0]).collect();
    (
        segments,
        boundaries.into_iter().map(|(_, value)| value).collect(),
    )
}

/// Local subset merging: fold each segment shorter than `min_size` into the
/// neighbour across the more coherent boundary until none remain (or one
/// segment is left).
fn merge_short(mut segments: Vec<usize>, mut boundaries: Vec<f64>, min_size: usize) -> Vec<usize> {
    while segments.len() > 1 {
        let Some(short) = segments.iter().position(|length| *length < min_size) else {
            break;
        };
        let left = short.checked_sub(1).map(|index| boundaries[index]);
        let right = boundaries.get(short).copied();
        let into_right = match (left, right) {
            (Some(left), Some(right)) => right > left,
            (left, _) => left.is_none(),
        };
        let (target, boundary) = match into_right {
            true => (short + 1, short),
            false => (short - 1, short - 1),
        };
        segments[target] += segments[short];
        segments.remove(short);
        boundaries.remove(boundary);
    }
    segments
}

/// Split `length` into the fewest pieces no longer than `max_size`, as equal
/// as possible (longer pieces first).
fn balanced_split(length: usize, max_size: usize) -> impl Iterator<Item = usize> {
    let pieces = length.div_ceil(max_size);
    let (base, remainder) = (length / pieces, length % pieces);
    (0..pieces).map(move |piece| base + usize::from(piece < remainder))
}

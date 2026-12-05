//! Screen for acquisitions whose phase is decorrelated from every temporal
//! neighbour, run before phase linking (issue #274).
//!
//! For acquisition `i` and each neighbour `j` within [`NEIGHBOURS`] positions,
//! the boxcar coherence `|Σ a·b*| / √(Σ|a|² Σ|b|²)` is estimated over the
//! phase-linking window at every window position whose pixels are all valid in
//! both acquisitions. The pair's coherence excess is the [`QUANTILE`] of that
//! distribution minus the same quantile with `b` displaced two window widths in
//! columns: the estimator's zero-coherence floor (its bias, Touzi et al. 1999)
//! measured on the same data, so window size and oversampling cancel. An
//! acquisition's excess is the best over its neighbours, and it is screened when
//! that falls below [`MIN_EXCESS_FRACTION`] of the stack median: it keeps less
//! than half the coherent signal a typical acquisition of the same stack keeps
//! against its best neighbour. The rule is relative, so a stack that is
//! uniformly low in coherence screens nothing.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::{Context, Result};
use dolphin_core::config::DisplacementWorkflow;
use dolphin_core::{BlockIndices, Cf64};
use dolphin_io::read_cslc_shape;
use ndarray::{s, Array2, ArrayView2, ArrayView3, Axis};
use rayon::prelude::*;

use crate::burst::workflow_groups;
use crate::displacement::read_burst_tile;

/// Temporal neighbours on each side an acquisition is compared against (the
/// nearest-2 network GroundPulse runs).
pub const NEIGHBOURS: usize = 2;
/// Quantile of the windowed-coherence distribution that summarizes a pair: the
/// coherent targets every scene carries, not the decorrelated majority.
pub const QUANTILE: f64 = 0.9;
/// An acquisition is screened when its best-neighbour coherence excess is below
/// this fraction of the stack median.
pub const MIN_EXCESS_FRACTION: f64 = 0.5;
/// Histogram resolution of the coherence quantiles (0.001).
const BINS: usize = 1000;

/// Per-acquisition result of the screen.
#[derive(Debug, Clone, PartialEq)]
pub struct AcquisitionScreen {
    /// Best-neighbour coherence excess per acquisition; NaN where no window
    /// position was valid against any neighbour (not judged, never screened).
    pub coherence_excess: Vec<f64>,
    /// Median of the finite excesses (NaN with fewer than three).
    pub median_excess: f64,
    /// Positions (in acquisition order) of the screened acquisitions.
    pub screened: Vec<usize>,
}

/// Counts of windowed coherence in [`BINS`] equal bins over `[0, 1]`.
#[derive(Clone)]
struct CoherenceHistogram {
    counts: Vec<u64>,
    total: u64,
}

impl CoherenceHistogram {
    fn new() -> Self {
        Self {
            counts: vec![0; BINS],
            total: 0,
        }
    }

    fn add(&mut self, coherence: f64) {
        // Truncation is the binning; coherence is in [0, 1] by Cauchy–Schwarz.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bin = ((coherence * BINS as f64) as usize).min(BINS - 1);
        self.counts[bin] += 1;
        self.total += 1;
    }

    /// Centre of the bin holding the `q` quantile, or `None` when empty.
    fn quantile(&self, q: f64) -> Option<f64> {
        if self.total == 0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rank = ((q * self.total as f64).ceil() as u64).max(1);
        let mut seen = 0;
        let bin = self.counts.iter().position(|&count| {
            seen += count;
            seen >= rank
        })?;
        Some((bin as f64 + 0.5) / BINS as f64)
    }
}

/// Zero-shift and decorrelating-shift coherence histograms of one pair.
#[derive(Clone)]
struct PairStatistics {
    pair: (usize, usize),
    aligned: CoherenceHistogram,
    shifted: CoherenceHistogram,
}

impl PairStatistics {
    fn excess(&self) -> Option<f64> {
        Some(self.aligned.quantile(QUANTILE)? - self.shifted.quantile(QUANTILE)?)
    }
}

/// Accumulates windowed-coherence statistics over sample blocks of one stack.
pub struct CoherenceScreen {
    acquisitions: usize,
    window: (usize, usize),
    pairs: Vec<PairStatistics>,
}

impl CoherenceScreen {
    /// A screen for `acquisitions` dates estimating coherence over `window`
    /// `(rows, cols)`.
    #[must_use]
    pub fn new(acquisitions: usize, window: (usize, usize)) -> Self {
        let pairs = (0..acquisitions)
            .flat_map(|i| (i + 1..acquisitions.min(i + NEIGHBOURS + 1)).map(move |j| (i, j)))
            .map(|pair| PairStatistics {
                pair,
                aligned: CoherenceHistogram::new(),
                shifted: CoherenceHistogram::new(),
            })
            .collect();
        Self {
            acquisitions,
            window: (window.0.max(1), window.1.max(1)),
            pairs,
        }
    }

    /// Add one sample block, `(acquisitions, rows, cols)`. Non-finite or zero
    /// pixels are nodata; windows touching one are not samples.
    ///
    /// # Panics
    /// If the block's first axis is not the screen's acquisition count.
    pub fn add_block(&mut self, block: ArrayView3<Cf64>) {
        assert_eq!(block.dim().0, self.acquisitions, "block acquisition count");
        let window = self.window;
        let shift = 2 * window.1;
        self.pairs.par_iter_mut().for_each(|statistics| {
            let (i, j) = statistics.pair;
            let first = block.index_axis(Axis(0), i);
            let second = block.index_axis(Axis(0), j);
            accumulate(first, second, window, 0, &mut statistics.aligned);
            accumulate(first, second, window, shift, &mut statistics.shifted);
        });
    }

    /// The per-acquisition excesses and the screened positions.
    #[must_use]
    pub fn finish(self) -> AcquisitionScreen {
        let mut coherence_excess = vec![f64::NAN; self.acquisitions];
        for statistics in &self.pairs {
            let Some(excess) = statistics.excess() else {
                continue;
            };
            let (i, j) = statistics.pair;
            for k in [i, j] {
                coherence_excess[k] = coherence_excess[k].max(excess);
            }
        }
        let (median_excess, screened) = screened_positions(&coherence_excess);
        AcquisitionScreen {
            coherence_excess,
            median_excess,
            screened,
        }
    }
}

/// Stack median of the finite excesses and the positions below
/// [`MIN_EXCESS_FRACTION`] of it. Fewer than three judged acquisitions, or a
/// non-positive median, screens nothing.
fn screened_positions(excess: &[f64]) -> (f64, Vec<usize>) {
    let mut finite: Vec<f64> = excess.iter().copied().filter(|e| e.is_finite()).collect();
    if finite.len() < 3 {
        return (f64::NAN, Vec::new());
    }
    finite.sort_by(f64::total_cmp);
    let middle = finite.len() / 2;
    let median = match finite.len() % 2 {
        0 => 0.5 * (finite[middle - 1] + finite[middle]),
        _ => finite[middle],
    };
    if median <= 0.0 {
        return (median, Vec::new());
    }
    let screened = excess
        .iter()
        .enumerate()
        .filter(|(_, &e)| e < MIN_EXCESS_FRACTION * median)
        .map(|(position, _)| position)
        .collect();
    (median, screened)
}

/// Add the windowed coherence of `first` against `second` displaced `shift`
/// columns to `histogram`, at every fully valid window position.
fn accumulate(
    first: ArrayView2<Cf64>,
    second: ArrayView2<Cf64>,
    window: (usize, usize),
    shift: usize,
    histogram: &mut CoherenceHistogram,
) {
    let (rows, cols) = first.dim();
    if cols < shift + window.1 || rows < window.0 {
        return;
    }
    let first = first.slice(s![.., ..cols - shift]);
    let second = second.slice(s![.., shift..]);
    let tables = WindowSums::new(first, second);
    let looks = (window.0 * window.1) as f64;
    let (rows, cols) = first.dim();
    (0..=rows - window.0)
        .flat_map(|row| (0..=cols - window.1).map(move |col| (row, col)))
        .filter_map(|corner| tables.coherence(corner, window, looks))
        .for_each(|coherence| histogram.add(coherence));
}

/// Summed-area tables of the products the coherence estimator needs.
struct WindowSums {
    cross_re: Array2<f64>,
    cross_im: Array2<f64>,
    first_power: Array2<f64>,
    second_power: Array2<f64>,
    valid: Array2<f64>,
}

impl WindowSums {
    fn new(first: ArrayView2<Cf64>, second: ArrayView2<Cf64>) -> Self {
        let pixel = |(row, col): (usize, usize)| -> Option<(Cf64, Cf64)> {
            let (a, b) = (first[(row, col)], second[(row, col)]);
            let usable = |z: Cf64| z.is_finite() && z.norm_sqr() > 0.0;
            (usable(a) && usable(b)).then_some((a, b))
        };
        let shape = first.dim();
        Self {
            cross_re: summed_area(shape, |p| pixel(p).map_or(0.0, |(a, b)| (a * b.conj()).re)),
            cross_im: summed_area(shape, |p| pixel(p).map_or(0.0, |(a, b)| (a * b.conj()).im)),
            first_power: summed_area(shape, |p| pixel(p).map_or(0.0, |(a, _)| a.norm_sqr())),
            second_power: summed_area(shape, |p| pixel(p).map_or(0.0, |(_, b)| b.norm_sqr())),
            valid: summed_area(shape, |p| f64::from(u8::from(pixel(p).is_some()))),
        }
    }

    /// Coherence of the window at `corner`, or `None` unless every pixel is valid.
    fn coherence(&self, corner: (usize, usize), window: (usize, usize), looks: f64) -> Option<f64> {
        let sum = |table: &Array2<f64>| window_sum(table, corner, window);
        if sum(&self.valid) < looks - 0.5 {
            return None;
        }
        let power = sum(&self.first_power) * sum(&self.second_power);
        let cross = sum(&self.cross_re).hypot(sum(&self.cross_im));
        (power > 0.0).then(|| (cross / power.sqrt()).clamp(0.0, 1.0))
    }
}

/// `(rows + 1, cols + 1)` table whose `(r, c)` entry is the sum of `value`
/// over the pixels above and left of `(r, c)`.
fn summed_area(shape: (usize, usize), value: impl Fn((usize, usize)) -> f64) -> Array2<f64> {
    let mut table = Array2::zeros((shape.0 + 1, shape.1 + 1));
    for row in 0..shape.0 {
        let mut running = 0.0;
        for col in 0..shape.1 {
            running += value((row, col));
            table[(row + 1, col + 1)] = table[(row, col + 1)] + running;
        }
    }
    table
}

fn window_sum(
    table: &Array2<f64>,
    (row, col): (usize, usize),
    (height, width): (usize, usize),
) -> f64 {
    table[(row + height, col + width)] - table[(row, col + width)] - table[(row + height, col)]
        + table[(row, col)]
}

/// Sample block size per burst, `(rows, cols)`.
const SAMPLE_BLOCK: (usize, usize) = (256, 512);
/// Sample blocks per burst axis, spread evenly over the grid.
const SAMPLE_BLOCKS_PER_AXIS: usize = 3;

/// The config a displacement run proceeds with, and the input files the
/// screen dropped from it.
pub(crate) struct ScreenedInputs<'a> {
    pub(crate) config: Cow<'a, DisplacementWorkflow>,
    pub(crate) screened: Vec<PathBuf>,
}

/// Run the screen when `input_options.screen_incoherent_acquisitions` is on.
/// An acquisition screened in any burst is dropped from every burst, since the
/// workflow requires one date list across bursts; per-date correction lists are
/// filtered with it.
///
/// # Errors
/// If the CSLC grids cannot be read.
pub(crate) fn screen_inputs(cfg: &DisplacementWorkflow) -> Result<ScreenedInputs<'_>> {
    if !cfg.input_options.screen_incoherent_acquisitions {
        return Ok(ScreenedInputs {
            config: Cow::Borrowed(cfg),
            screened: Vec::new(),
        });
    }
    let groups = workflow_groups(cfg)?;
    let positions: BTreeSet<usize> = groups
        .values()
        .map(|indices| screen_burst(cfg, indices))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let screened: BTreeSet<usize> = groups
        .values()
        .flat_map(|indices| positions.iter().filter_map(|&p| indices.get(p).copied()))
        .collect();
    let dates = groups.values().map(Vec::len).max().unwrap_or(0);
    Ok(ScreenedInputs {
        screened: screened
            .iter()
            .map(|&i| cfg.cslc_file_list[i].clone())
            .collect(),
        config: Cow::Owned(without_acquisitions(cfg, &screened, &positions, dates)),
    })
}

/// Screened date positions of one burst's stack.
fn screen_burst(cfg: &DisplacementWorkflow, indices: &[usize]) -> Result<Vec<usize>> {
    let subdataset = cfg
        .input_options
        .subdataset
        .as_deref()
        .context("input_options.subdataset is required to screen acquisitions")?;
    let files: Vec<PathBuf> = indices
        .iter()
        .map(|&i| cfg.cslc_file_list[i].clone())
        .collect();
    let first = files.first().context("burst has no CSLC files")?;
    let half = cfg.phase_linking.half_window;
    let mut screen = CoherenceScreen::new(files.len(), (2 * half.y + 1, 2 * half.x + 1));
    for block in sample_blocks(read_cslc_shape(first, subdataset)?) {
        let stack = read_burst_tile(cfg.input_options.input_type, &files, subdataset, block)?;
        screen.add_block(stack.view());
    }
    let result = screen.finish();
    for &position in &result.screened {
        tracing::warn!(
            stage = "acquisition_screening",
            file = %files[position].display(),
            coherence_excess = result.coherence_excess[position],
            median_excess = result.median_excess,
            "dropping an acquisition decorrelated from every temporal neighbour"
        );
    }
    Ok(result.screened)
}

/// Up to [`SAMPLE_BLOCKS_PER_AXIS`]² blocks of [`SAMPLE_BLOCK`], evenly spread
/// over a `shape` grid (one block covering it when it is smaller).
fn sample_blocks(shape: (usize, usize)) -> Vec<BlockIndices> {
    let starts = |extent: usize, block: usize| -> Vec<(usize, usize)> {
        let size = extent.min(block);
        let count = extent.div_ceil(size.max(1)).min(SAMPLE_BLOCKS_PER_AXIS);
        let span = extent - size;
        (0..count)
            .map(|k| (span * k / (count - 1).max(1), size))
            .collect()
    };
    let rows = starts(shape.0, SAMPLE_BLOCK.0);
    let cols = starts(shape.1, SAMPLE_BLOCK.1);
    rows.iter()
        .flat_map(|&(row, height)| {
            cols.iter().map(move |&(col, width)| BlockIndices {
                row_start: row,
                row_stop: row + height,
                col_start: col,
                col_stop: col + width,
            })
        })
        .collect()
}

/// `cfg` without the `screened` inputs; per-date lists of length `dates` lose
/// the screened date `positions`.
fn without_acquisitions(
    cfg: &DisplacementWorkflow,
    screened: &BTreeSet<usize>,
    positions: &BTreeSet<usize>,
    dates: usize,
) -> DisplacementWorkflow {
    let mut out = cfg.clone();
    out.cslc_file_list = cfg
        .cslc_file_list
        .iter()
        .enumerate()
        .filter(|(i, _)| !screened.contains(i))
        .map(|(_, path)| path.clone())
        .collect();
    let kept = &out.cslc_file_list;
    out.input_options
        .acquisition_metadata
        .retain(|metadata| kept.contains(&metadata.path));
    let corrections = &mut out.correction_options;
    retain_dates(&mut corrections.acquisition_utc, positions, dates);
    retain_dates(&mut corrections.ionosphere_files, positions, dates);
    retain_dates(&mut corrections.troposphere_files, positions, dates);
    out
}

/// Drop `positions` from a one-per-date `list`; other lengths are left for
/// config validation to report.
fn retain_dates<T>(list: &mut Vec<T>, positions: &BTreeSet<usize>, dates: usize) {
    if list.len() != dates {
        return;
    }
    let mut position = 0;
    list.retain(|_| {
        position += 1;
        !positions.contains(&(position - 1))
    });
}

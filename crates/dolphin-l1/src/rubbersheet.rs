//! Cleaning of dense pixel offsets and their transfer to the SLC grid: a port of
//! the NISAR workflow's rubbersheeting with its default settings
//! (`python/packages/nisar/workflows/rubbersheet.py`, ISCE3 v0.25.24):
//! median-filter culling, neighbour refinement, smoothed filling, linear
//! interpolation of what is left, and a 5 x 5 boxcar.

use ndarray::parallel::prelude::*;
use ndarray::{Array2, ArrayView2, Axis};

/// Median window of the first cull (templates).
const MEDIAN_WINDOW: usize = 9;
/// Largest departure from the local median (pixels).
const OUTLIER_THRESHOLD: f32 = 0.75;
/// Median window of the second cull, and the neighbourhood its gaps are counted in.
const REFINE_WINDOW: usize = 5;
/// Most missing neighbours a template may have.
const MAX_MISSING_NEIGHBOURS: usize = 5;
/// Neighbourhood averaged to fill a gap, applied twice.
const FILL_WINDOW: usize = 3;
/// Final smoothing window.
const BOXCAR_WINDOW: usize = 5;

/// Clean the azimuth and range offsets of a template grid. Templates outside
/// `valid` (the subswaths of both acquisitions) are not used.
pub fn clean(
    azimuth: ArrayView2<f32>,
    range: ArrayView2<f32>,
    valid: Option<ArrayView2<bool>>,
) -> [Array2<f64>; 2] {
    let mut offsets = [azimuth.to_owned(), range.to_owned()];
    if let Some(valid) = valid {
        for offset in &mut offsets {
            offset.zip_mut_with(&valid, |value, &valid| {
                if !valid {
                    *value = f32::NAN;
                }
            });
        }
    }
    cull(&mut offsets, MEDIAN_WINDOW);
    cull(&mut offsets, REFINE_WINDOW);
    offsets.map(|mut offset| {
        drop_isolated(&mut offset);
        for _ in 0..2 {
            offset = fill_from_neighbours(&offset);
        }
        boxcar(&interpolate_gaps(&offset))
    })
}

/// Drop templates where either offset departs from its local median
/// (`compute_mad_mask`).
fn cull(offsets: &mut [Array2<f32>; 2], window: usize) {
    let medians = [0, 1].map(|k| median_filter(&offsets[k], window));
    let shape = offsets[0].dim();
    for position in ndarray::indices(shape) {
        let outlier = [0, 1]
            .iter()
            .any(|&k| (offsets[k][position] - medians[k][position]).abs() > OUTLIER_THRESHOLD);
        if outlier {
            offsets.iter_mut().for_each(|o| o[position] = f32::NAN);
        }
    }
}

/// `scipy.ndimage.median_filter`: reflected edges, and its own selection
/// routine, whose answer for a window holding NaN depends on their order.
fn median_filter(image: &Array2<f32>, window: usize) -> Array2<f32> {
    let (rows, cols) = image.dim();
    let half = (window / 2) as isize;
    let mut out = Array2::zeros((rows, cols));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(row, mut out)| {
            let mut buffer = Vec::with_capacity(window * window);
            for (col, out) in out.iter_mut().enumerate() {
                buffer.clear();
                for dr in -half..=half {
                    let r = reflect(row as isize + dr, rows);
                    buffer.extend(
                        (-half..=half).map(|dc| image[(r, reflect(col as isize + dc, cols))]),
                    );
                }
                let rank = buffer.len() / 2;
                *out = select(&mut buffer, rank);
            }
        });
    out
}

/// Index mirrored about the edge, the edge sample repeated.
fn reflect(index: isize, size: usize) -> usize {
    let period = 2 * size as isize;
    let index = index.rem_euclid(period);
    index.min(period - 1 - index) as usize
}

/// `NI_Select` (`scipy/ndimage/src/ni_filters.c`).
fn select(mut buffer: &mut [f32], mut rank: usize) -> f32 {
    loop {
        if buffer.len() == 1 {
            return buffer[0];
        }
        let pivot = buffer[0];
        let (mut low, mut high) = (0, buffer.len() - 1);
        loop {
            while buffer[high] > pivot {
                high -= 1;
            }
            while buffer[low] < pivot {
                low += 1;
            }
            if low >= high {
                break;
            }
            buffer.swap(low, high);
            low += 1;
            high -= 1;
        }
        let (left, right) = buffer.split_at_mut(high + 1);
        if rank < left.len() {
            buffer = left;
        } else {
            rank -= left.len();
            buffer = right;
        }
    }
}

/// Drop templates with too many missing neighbours
/// (`remove_pixels_with_many_nans`).
fn drop_isolated(offset: &mut Array2<f32>) {
    let missing = offset.mapv(f32::is_nan);
    let shape = offset.dim();
    for (position, value) in offset.indexed_iter_mut() {
        let around = neighbourhood(position, shape, REFINE_WINDOW)
            .filter(|&near| near != position && missing[near])
            .count();
        if around > MAX_MISSING_NEIGHBOURS {
            *value = f32::NAN;
        }
    }
}

/// Replace gaps by the mean of their valid neighbours (`_fill_nan_with_mean`).
fn fill_from_neighbours(offset: &Array2<f32>) -> Array2<f32> {
    Array2::from_shape_fn(offset.dim(), |position| {
        if !offset[position].is_nan() {
            return offset[position];
        }
        let (mut sum, mut count) = (0.0_f64, 0.0_f32);
        for near in neighbourhood(position, offset.dim(), FILL_WINDOW) {
            if offset[near].is_finite() {
                sum += f64::from(offset[near]);
                count += 1.0;
            }
        }
        // 0 / 0: still a gap.
        sum as f32 / count
    })
}

/// Fill the remaining gaps linearly over a Delaunay triangulation of the valid
/// templates, zero outside their hull (`_interpolate_offsets`). Templates on a
/// grid have no unique triangulation, so this can differ from Qhull's choice.
fn interpolate_gaps(offset: &Array2<f32>) -> Array2<f64> {
    let mut out = offset.mapv(f64::from);
    if out.iter().all(|value| !value.is_nan()) {
        return out;
    }
    let points: Vec<delaunator::Point> = offset
        .indexed_iter()
        .filter(|(_, value)| !value.is_nan())
        .map(|((row, col), _)| delaunator::Point {
            x: col as f64,
            y: row as f64,
        })
        .collect();
    let mut filled = out.mapv(|value| if value.is_nan() { 0.0 } else { value });
    for corners in delaunator::triangulate(&points).triangles.chunks_exact(3) {
        let corner = [0, 1, 2].map(|k| (points[corners[k]].y, points[corners[k]].x));
        let value = corner.map(|(row, col)| f64::from(offset[(row as usize, col as usize)]));
        let bounds = |pick: fn(&(f64, f64)) -> f64| {
            let values = corner.iter().map(pick);
            let low = values.clone().fold(f64::INFINITY, f64::min) as usize;
            low..=values.fold(0.0, f64::max) as usize
        };
        let [a, b, c] = corner;
        let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1);
        for row in bounds(|p| p.0) {
            for col in bounds(|p| p.1) {
                if !out[(row, col)].is_nan() {
                    continue;
                }
                let at = (row as f64 - a.0, col as f64 - a.1);
                let second = (at.0 * (c.1 - a.1) - (c.0 - a.0) * at.1) / area;
                let third = ((b.0 - a.0) * at.1 - at.0 * (b.1 - a.1)) / area;
                let first = 1.0 - second - third;
                if first.min(second).min(third) >= -1e-12 {
                    let sum = first * value[0] + second * value[1] + third * value[2];
                    out[(row, col)] = sum;
                    filled[(row, col)] = sum;
                }
            }
        }
    }
    filled
}

/// Mean over a square, counting samples outside the grid as zero
/// (`scipy.signal.convolve2d(mode="same")`).
fn boxcar(offset: &Array2<f64>) -> Array2<f64> {
    let count = (BOXCAR_WINDOW * BOXCAR_WINDOW) as f64;
    Array2::from_shape_fn(offset.dim(), |position| {
        neighbourhood(position, offset.dim(), BOXCAR_WINDOW)
            .map(|near| offset[near])
            .sum::<f64>()
            / count
    })
}

/// Positions inside the grid within a square window, row by row.
fn neighbourhood(
    (row, col): (usize, usize),
    (rows, cols): (usize, usize),
    window: usize,
) -> impl Iterator<Item = (usize, usize)> {
    let half = window / 2;
    let span = move |at: usize, size: usize| at.saturating_sub(half)..(at + half + 1).min(size);
    span(row, rows).flat_map(move |r| span(col, cols).map(move |c| (r, c)))
}

/// Resample a template grid to every pixel of the SLC, bilinearly, holding the
/// edge values beyond it (`_resample_offsets_to_slc`). `rows` and `cols` are the
/// fractional SLC line and sample of each template row and column.
pub fn to_slc_grid(
    offset: ArrayView2<f64>,
    rows: &[f64],
    cols: &[f64],
    shape: (usize, usize),
) -> Array2<f64> {
    let across = bracket(cols, shape.1);
    let down = bracket(rows, shape.0);
    let mut out = Array2::zeros(shape);
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(&down)
        .for_each(|(mut line, &(r0, r1, w))| {
            let along: Vec<f64> = (0..cols.len())
                .map(|c| offset[(r0, c)] * (1.0 - w) + offset[(r1, c)] * w)
                .collect();
            for (value, &(c0, c1, w)) in line.iter_mut().zip(&across) {
                *value = along[c0] * (1.0 - w) + along[c1] * w;
            }
        });
    out
}

/// For each pixel, the templates either side of it and the weight of the second.
fn bracket(positions: &[f64], size: usize) -> Vec<(usize, usize, f64)> {
    let last = positions.len() - 1;
    (0..size)
        .map(|pixel| {
            let pixel = pixel as f64;
            let after = positions.partition_point(|&position| position <= pixel);
            let index = if after == 0 {
                0.0
            } else if after > last {
                last as f64
            } else {
                let (low, high) = (positions[after - 1], positions[after]);
                (after - 1) as f64 + (pixel - low) / (high - low)
            };
            let first = (index as usize).min(last.saturating_sub(1));
            (first, (first + 1).min(last), index - first as f64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane with one bad template and a hole; expected values from the
    /// NISAR workflow's own functions (ISCE3 v0.25.23). The filled
    /// gap and the culled outlier have no unique triangulation: the workflow's own values there move by
    /// up to 0.012 pixel when the same grid is flipped.
    #[test]
    fn outliers_and_gaps_are_replaced() {
        let plane = |r: usize, c: usize| 0.02 * r as f32 - 0.03 * c as f32 + 1.0;
        let mut azimuth = Array2::from_shape_fn((40, 40), |(r, c)| plane(r, c));
        azimuth[(20, 20)] = 15.0;
        let range = azimuth.mapv(|_| 0.5);
        let valid = Array2::from_shape_fn((40, 40), |(r, c)| {
            !((10..18).contains(&r) && (10..18).contains(&c))
        });
        let [azimuth, range] = clean(azimuth.view(), range.view(), Some(valid.view()));
        for (position, expected) in [
            ((10, 15), 0.715_129_504_636_228_3),
            ((14, 14), 0.859_922_357_025_916_5),
            ((17, 17), 0.828_433_601_041_876_7),
            ((20, 20), 0.796_479_651_847_687_9),
            ((0, 0), 0.356_399_990_698_695_2),
            ((30, 5), 1.449_999_967_589_974_4),
        ] {
            let ours = azimuth[position];
            let filled = (10..=20).contains(&position.0);
            let tolerance = if filled { 0.012 } else { 1e-6 };
            assert!((ours - expected).abs() < tolerance, "{position:?} {ours}");
        }
        assert!((range[(14, 14)] - 0.5).abs() < 1e-6);
        assert!((range[(0, 0)] - 0.18).abs() < 1e-6);
    }

    #[test]
    fn templates_are_spread_to_pixels() {
        let offset = Array2::from_shape_fn((2, 3), |(r, c)| (10 * r + c) as f64);
        let out = to_slc_grid(offset.view(), &[2.0, 6.0], &[1.0, 3.0, 5.0], (9, 8));
        assert_eq!(out[(4, 2)], 5.5);
        assert_eq!(out[(0, 0)], 0.0);
        assert_eq!(out[(8, 7)], 12.0);
    }
}

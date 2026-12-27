//! Automatic spatial reference-point selection.
//!
//! dolphin references the displacement time series to a single high-quality pixel
//! so every date is relative to stable ground. [`select_dolphin_reference_point`]
//! is its rule.

use ndarray::{Array2, Array3, ArrayView2, Axis};

/// dolphin v0.42's hard-coded reference candidate threshold
/// (`workflows/displacement.py:run` passes `reference_candidate_threshold=0.95`).
pub const DOLPHIN_CANDIDATE_THRESHOLD: f64 = 0.95;

/// Port of dolphin v0.42 `timeseries.py:select_reference_point`.
///
/// `in_conncomps` marks pixels whose unwrap component is nonzero in every
/// interferogram (dolphin's `conncomp_intersection`, nodata excluded as its
/// `.filled(0)` does). Candidates are finite pixels with `quality > threshold`
/// inside the largest 8-connected region of that intersection (every pixel when
/// the intersection is empty or not given). The reference is the pixel of the
/// largest 8-connected candidate region nearest the region's unweighted centre
/// of mass; with no candidate, the first maximum of `quality` in row-major
/// order (`argmax_index`). Equal-size regions and equal distances go to the
/// first in row-major order, as `scipy.ndimage.label` numbers regions and
/// `np.argmin` scans. Returns `None` only when no pixel of `quality` is finite.
#[must_use]
pub fn select_dolphin_reference_point(
    quality: ArrayView2<f64>,
    threshold: f64,
    in_conncomps: Option<ArrayView2<bool>>,
) -> Option<(usize, usize)> {
    let largest_conncomp = in_conncomps
        .and_then(|mask| largest_component(mask.mapv(f64::from).view(), 0.5))
        .map(|region| {
            let mut inside = Array2::from_elem(quality.dim(), false);
            for point in region {
                inside[point] = true;
            }
            inside
        });
    let candidates = Array2::from_shape_fn(quality.dim(), |point| {
        match largest_conncomp.as_ref().is_none_or(|inside| inside[point]) {
            true => quality[point],
            false => f64::NAN,
        }
    });
    let Some(region) = largest_component(candidates.view(), threshold) else {
        return quality
            .indexed_iter()
            .filter(|(_, value)| value.is_finite())
            .fold(
                None,
                |best: Option<((usize, usize), f64)>, (point, &value)| match best {
                    Some((_, top)) if top >= value => best,
                    _ => Some((point, value)),
                },
            )
            .map(|(point, _)| point);
    };
    let n = region.len() as f64;
    let centroid_r = region.iter().map(|&(r, _)| r as f64).sum::<f64>() / n;
    let centroid_c = region.iter().map(|&(_, c)| c as f64).sum::<f64>() / n;
    region.into_iter().min_by(|&a, &b| {
        dist2(a, centroid_r, centroid_c)
            .total_cmp(&dist2(b, centroid_r, centroid_c))
            .then(a.cmp(&b))
    })
}

/// Reference every date band of `series` `(n_dates, rows, cols)` to `point` by
/// subtracting that pixel's value from the whole band — so the reference pixel
/// reads zero at every date and all displacements are relative to it.
pub fn reference_to_point(series: &mut Array3<f64>, point: (usize, usize)) {
    let (n_dates, _, _) = series.dim();
    for t in 0..n_dates {
        let v = series[(t, point.0, point.1)];
        if v.is_finite() {
            series.index_axis_mut(Axis(0), t).mapv_inplace(|x| x - v);
        }
    }
}

/// Squared Euclidean distance from pixel `(r, c)` to the centroid.
fn dist2((r, c): (usize, usize), centroid_r: f64, centroid_c: f64) -> f64 {
    (r as f64 - centroid_r).powi(2) + (c as f64 - centroid_c).powi(2)
}

/// In-bounds 8-connected neighbours of `(r, c)` (dolphin labels candidate
/// regions with `structure=np.ones((3, 3))`).
fn neighbors8(r: usize, c: usize, rows: usize, cols: usize) -> Vec<(usize, usize)> {
    (r.saturating_sub(1)..(r + 2).min(rows))
        .flat_map(|nr| (c.saturating_sub(1)..(c + 2).min(cols)).map(move |nc| (nr, nc)))
        .filter(|&neighbour| neighbour != (r, c))
        .collect()
}

/// Flood-fill the candidate component containing `start`, marking `seen`.
fn flood(
    start: (usize, usize),
    quality: ArrayView2<f64>,
    threshold: f64,
    seen: &mut Array2<bool>,
) -> Vec<(usize, usize)> {
    let (rows, cols) = quality.dim();
    let ok = |r: usize, c: usize| quality[(r, c)].is_finite() && quality[(r, c)] > threshold;
    let mut stack = vec![start];
    seen[start] = true;
    let mut component = Vec::new();
    while let Some((r, c)) = stack.pop() {
        component.push((r, c));
        let next: Vec<(usize, usize)> = neighbors8(r, c, rows, cols)
            .into_iter()
            .filter(|&(nr, nc)| !seen[(nr, nc)] && ok(nr, nc))
            .collect();
        for p in next {
            seen[p] = true;
            stack.push(p);
        }
    }
    component
}

/// Largest 8-connected component of pixels with `quality > threshold`;
/// on equal sizes the component reached first in row-major order.
fn largest_component(quality: ArrayView2<f64>, threshold: f64) -> Option<Vec<(usize, usize)>> {
    let (rows, cols) = quality.dim();
    let ok = |r: usize, c: usize| quality[(r, c)].is_finite() && quality[(r, c)] > threshold;
    let mut seen = Array2::from_elem((rows, cols), false);
    let mut best: Vec<(usize, usize)> = Vec::new();
    let starts: Vec<(usize, usize)> = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (r, c)))
        .collect();
    for (r, c) in starts {
        if seen[(r, c)] || !ok(r, c) {
            continue;
        }
        let component = flood((r, c), quality, threshold, &mut seen);
        if component.len() > best.len() {
            best = component;
        }
    }
    (!best.is_empty()).then_some(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dolphin_rule_takes_the_candidate_nearest_the_centre_of_the_largest_region() {
        let mut quality = Array2::from_elem((7, 9), 0.5);
        // Largest candidate region: a 3x3 block whose centre is (2, 5).
        for r in 1..4 {
            for c in 4..7 {
                quality[(r, c)] = 0.97;
            }
        }
        quality[(6, 0)] = 0.99;
        assert_eq!(
            select_dolphin_reference_point(quality.view(), 0.95, None),
            Some((2, 5))
        );
        // Outside the largest unwrap-component region the block is no candidate,
        // and with none left the first maximum of the quality wins.
        let mut conncomp = Array2::from_elem((7, 9), false);
        for r in 4..7 {
            for c in 0..9 {
                conncomp[(r, c)] = true;
            }
        }
        conncomp[(0, 0)] = true;
        quality[(6, 0)] = 0.5;
        assert_eq!(
            select_dolphin_reference_point(quality.view(), 0.95, Some(conncomp.view())),
            Some((1, 4))
        );
    }

    /// Referencing zeroes the reference pixel at every date and shifts each band
    /// by that pixel's value.
    #[test]
    fn reference_to_point_zeroes_the_pixel() {
        let mut s = Array3::<f64>::from_shape_fn((3, 2, 2), |(t, r, c)| (t + r + c) as f64);
        reference_to_point(&mut s, (1, 1));
        for t in 0..3 {
            assert_eq!(s[(t, 1, 1)], 0.0, "ref pixel must be 0 at date {t}");
        }
        // Band shifted by a constant: relative structure preserved.
        assert_eq!(s[(0, 0, 0)], 0.0 - 2.0);
    }
}

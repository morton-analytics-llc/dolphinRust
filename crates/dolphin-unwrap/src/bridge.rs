//! Bridging of separately unwrapped regions: a port of
//! `isce3.unwrap.bridge_phase.bridge_unwrapped_phase` (v0.25.24) as the NISAR
//! workflow runs it (no ramp). Regions are joined along a minimum spanning tree
//! of the gaps between them, each shifted by the whole cycles that bring its
//! median near the gap closest to its neighbour's.

use std::collections::VecDeque;
use std::f32::consts::TAU;

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

/// Bridging settings; the defaults are the NISAR workflow's
/// (`phase_unwrap.bridge` in `insar.yaml`).
#[derive(Debug, Clone, Copy)]
pub struct BridgeConfig {
    /// Half width of the square around a bridge end whose median is taken.
    pub radius: usize,
    /// Pixels a region needs to be bridged.
    pub min_pixels: usize,
    /// Size of the erosion a region must survive.
    pub erosion: usize,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            radius: 300,
            min_pixels: 14,
            erosion: 2,
        }
    }
}

type Pixel = (usize, usize);

/// Shift disconnected regions of `unwrapped` (zero between them) by whole cycles
/// so that neighbours agree across the gap.
pub fn bridge(unwrapped: &mut Array2<f32>, config: BridgeConfig) {
    let (_, found) = label(unwrapped.mapv(|value| value != 0.0).view());
    if found <= 1 {
        return;
    }
    let (labels, count) = bridgeable_regions(unwrapped, config);
    let Some(start) = reference_region(&labels, count) else {
        return;
    };
    let radius = config
        .radius
        .min(unwrapped.nrows().min(unwrapped.ncols()) / 2);
    for Bridge { from, to, ends } in spanning_bridges(&labels, count, start) {
        let near = |region: u32, end: Pixel| {
            let (rows, cols) = (span(end.0, radius), span(end.1, radius));
            let values = labels
                .indexed_iter()
                .filter(|((r, c), &label)| label == region && rows.contains(r) && cols.contains(c))
                .map(|(pixel, _)| unwrapped[pixel])
                .filter(|value| !value.is_nan())
                .collect();
            median(values)
        };
        let step = near(to, ends.1) - near(from, ends.0);
        let mut cycles = ((step.abs() + TAU / 2.0) / TAU).floor();
        if step > 0.0 {
            cycles = -cycles;
        }
        unwrapped.zip_mut_with(&labels, |value, &label| {
            if label == to {
                *value += TAU * cycles;
            }
        });
    }
}

fn span(centre: usize, radius: usize) -> std::ops::RangeInclusive<usize> {
    centre.saturating_sub(radius)..=centre + radius
}

fn median(mut values: Vec<f32>) -> f32 {
    let middle = values.len() / 2;
    let odd = values.len() % 2 == 1;
    let (below, &mut upper, _) = values.select_nth_unstable_by(middle, f32::total_cmp);
    if odd {
        return upper;
    }
    0.5 * (upper + below.iter().copied().fold(f32::MIN, f32::max))
}

/// Eight-connected regions of `mask`, numbered from 1 in scan order.
fn label(mask: ArrayView2<bool>) -> (Array2<u32>, u32) {
    let (rows, cols) = mask.dim();
    let mut labels = Array2::zeros((rows, cols));
    let mut count = 0;
    let mut queue = VecDeque::new();
    for seed in ndarray::indices((rows, cols)) {
        if !mask[seed] || labels[seed] != 0 {
            continue;
        }
        count += 1;
        labels[seed] = count;
        queue.push_back(seed);
        while let Some((row, col)) = queue.pop_front() {
            for r in row.saturating_sub(1)..(row + 2).min(rows) {
                for c in col.saturating_sub(1)..(col + 2).min(cols) {
                    if mask[(r, c)] && labels[(r, c)] == 0 {
                        labels[(r, c)] = count;
                        queue.push_back((r, c));
                    }
                }
            }
        }
    }
    (labels, count)
}

/// Regions kept for bridging (`label_conn_comp`, then `label_boundary`): large
/// enough, and still there after eroding by a square and then by a disc.
fn bridgeable_regions(unwrapped: &Array2<f32>, config: BridgeConfig) -> (Array2<u32>, u32) {
    let (mut labels, count) = label(unwrapped.mapv(|value| value != 0.0).view());
    let mut sizes = vec![0_usize; count as usize + 1];
    labels.iter().for_each(|&label| sizes[label as usize] += 1);
    labels.mapv_inplace(|label| {
        if sizes[label as usize] < config.min_pixels {
            0
        } else {
            label
        }
    });
    let size = config.erosion as isize;
    let square: Vec<_> = (0..size)
        .flat_map(|r| (0..size).map(move |c| (r - size / 2, c - size / 2)))
        .collect();
    let disc: Vec<_> = (-size..=size)
        .flat_map(|r| (-size..=size).map(move |c| (r, c)))
        .filter(|(r, c)| r * r + c * c <= size * size)
        .collect();
    let mut regions = label(labels.mapv(|label| label != 0).view());
    if config.erosion > 0 {
        for structure in [square, disc] {
            regions = surviving(regions, &structure);
        }
    }
    regions
}

/// Regions with at least one pixel whose whole neighbourhood is labelled.
fn surviving(
    (labels, count): (Array2<u32>, u32),
    structure: &[(isize, isize)],
) -> (Array2<u32>, u32) {
    let mut survives = vec![false; count as usize + 1];
    for ((row, col), &region) in labels.indexed_iter() {
        survives[region as usize] |= region != 0
            && structure.iter().all(|&(dr, dc)| {
                let at = (row.wrapping_add_signed(dr), col.wrapping_add_signed(dc));
                labels.get(at).is_some_and(|&label| label != 0)
            });
    }
    label(labels.mapv(|region| survives[region as usize]).view())
}

/// The region everything is tied to: the largest sum of label numbers over a
/// region's bounding box, which is ISCE3's measure of size.
fn reference_region(labels: &Array2<u32>, count: u32) -> Option<u32> {
    let mut boxes = vec![(usize::MAX, 0, usize::MAX, 0); count as usize];
    for ((row, col), &region) in labels.indexed_iter() {
        if region > 0 {
            let (top, bottom, left, right) = &mut boxes[region as usize - 1];
            (*top, *bottom) = ((*top).min(row), (*bottom).max(row));
            (*left, *right) = ((*left).min(col), (*right).max(col));
        }
    }
    let mut best = None;
    for (region, &(top, bottom, left, right)) in (1..).zip(&boxes) {
        let sum: u64 = labels
            .slice(ndarray::s![top..=bottom, left..=right])
            .iter()
            .map(|&label| u64::from(label))
            .sum();
        if best.is_none_or(|(most, _)| sum > most) {
            best = Some((sum, region));
        }
    }
    best.map(|(_, region)| region)
}

struct Bridge {
    from: u32,
    to: u32,
    /// Closest pixels of the two regions.
    ends: (Pixel, Pixel),
}

/// Bridges of the minimum spanning tree over the gaps, outward from `start`.
fn spanning_bridges(labels: &Array2<u32>, count: u32, start: u32) -> Vec<Bridge> {
    let mut gaps: Vec<(f32, [u32; 2], [Pixel; 2])> = (1..count)
        .into_par_iter()
        .flat_map_iter(|region| {
            let nearest = nearest_pixels(labels, region);
            let mut closest = vec![(u64::MAX, (0, 0)); count as usize + 1];
            for (pixel, &other) in labels.indexed_iter() {
                if other > region {
                    let gap = squared_distance(pixel, nearest[pixel]);
                    if gap < closest[other as usize].0 {
                        closest[other as usize] = (gap, pixel);
                    }
                }
            }
            (region + 1..=count).map(move |other| {
                let (gap, pixel) = closest[other as usize];
                let distance = (gap as f64).sqrt() as f32;
                (distance, [region, other], [nearest[pixel], pixel])
            })
        })
        .collect();
    gaps.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Kruskal's algorithm.
    let mut group: Vec<u32> = (0..=count).collect();
    let mut links = vec![Vec::new(); count as usize + 1];
    for (_, [a, b], [end_a, end_b]) in gaps {
        let (keep, merge) = (group[a as usize], group[b as usize]);
        if keep == merge {
            continue;
        }
        group
            .iter_mut()
            .filter(|g| **g == merge)
            .for_each(|g| *g = keep);
        links[a as usize].push((b, (end_a, end_b)));
        links[b as usize].push((a, (end_b, end_a)));
    }
    let mut bridges = Vec::new();
    let mut queue = VecDeque::from([(start, 0)]);
    while let Some((from, parent)) = queue.pop_front() {
        for &(to, ends) in links[from as usize].iter().filter(|(to, _)| *to != parent) {
            bridges.push(Bridge { from, to, ends });
            queue.push_back((to, from));
        }
    }
    bridges
}

fn squared_distance(a: Pixel, b: Pixel) -> u64 {
    (a.0.abs_diff(b.0).pow(2) + a.1.abs_diff(b.1).pow(2)) as u64
}

/// The pixel of `region` nearest every pixel: along columns first, then the
/// lower envelope of the parabolas along each row (Felzenszwalb & Huttenlocher).
/// `region` must have a pixel.
#[must_use]
pub fn nearest_pixels(labels: &Array2<u32>, region: u32) -> Array2<Pixel> {
    let (rows, cols) = labels.dim();
    // Nearest row of the region in the same column.
    let mut above = Array2::<Option<usize>>::from_elem((rows, cols), None);
    for col in 0..cols {
        let mut last = None;
        for row in 0..rows {
            if labels[(row, col)] == region {
                last = Some(row);
            }
            above[(row, col)] = last;
        }
        let mut next: Option<usize> = None;
        for row in (0..rows).rev() {
            if labels[(row, col)] == region {
                next = Some(row);
            }
            if let Some(below) = next {
                if above[(row, col)].is_none_or(|up| below - row < row - up) {
                    above[(row, col)] = next;
                }
            }
        }
    }
    let mut nearest = Array2::from_elem((rows, cols), (0, 0));
    let mut envelope: Vec<(usize, f64)> = Vec::with_capacity(cols);
    for row in 0..rows {
        let height =
            |col: usize| above[(row, col)].map(|r| (r.abs_diff(row).pow(2) + col * col) as f64);
        envelope.clear();
        for col in 0..cols {
            let Some(at) = height(col) else { continue };
            loop {
                let Some(&(other, from)) = envelope.last() else {
                    envelope.push((col, f64::NEG_INFINITY));
                    break;
                };
                let before = height(other).unwrap_or(f64::INFINITY);
                let crossing = (at - before) / (2 * (col - other)) as f64;
                if crossing > from {
                    envelope.push((col, crossing));
                    break;
                }
                envelope.pop();
            }
        }
        let mut part = 0;
        for col in 0..cols {
            while envelope
                .get(part + 1)
                .is_some_and(|&(_, from)| from < col as f64)
            {
                part += 1;
            }
            let (site, _) = envelope[part];
            nearest[(row, col)] = (above[(row, site)].unwrap_or(row), site);
        }
    }
    nearest
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth phase split by gaps, its parts off by whole cycles, comes back
    /// smooth; a speck too small to bridge is left as it was. ISCE3 keeps the
    /// cycle of the region with the largest sum of labels, here the last.
    #[test]
    fn regions_are_brought_to_the_same_cycle() {
        let truth = |r: usize, c: usize| 1.0 + 0.01 * r as f32 + 0.02 * c as f32;
        let mut unwrapped = Array2::from_shape_fn((60, 120), |(r, c)| match c {
            0..60 => truth(r, c),
            64..90 if r < 40 => truth(r, c) + 3.0 * TAU,
            95..120 => truth(r, c) - 2.0 * TAU,
            _ => 0.0,
        });
        unwrapped[(50, 80)] = 40.0;
        bridge(&mut unwrapped, BridgeConfig::default());
        for ((r, c), &value) in unwrapped.indexed_iter() {
            if (r, c) == (50, 80) {
                assert_eq!(value, 40.0);
            } else if value != 0.0 {
                let expected = truth(r, c) - 2.0 * TAU;
                assert!((value - expected).abs() < 1e-4, "{r} {c} {value}");
            }
        }
    }

    #[test]
    fn nearest_pixels_match_a_direct_search() {
        let labels = Array2::from_shape_fn((13, 17), |(r, c)| u32::from((r * 7 + c * 5) % 23 == 0));
        let nearest = nearest_pixels(&labels, 1);
        for (pixel, &found) in nearest.indexed_iter() {
            let direct = labels
                .indexed_iter()
                .filter(|(_, &label)| label == 1)
                .map(|(at, _)| squared_distance(pixel, at))
                .min();
            assert_eq!(labels[found], 1);
            assert_eq!(Some(squared_distance(pixel, found)), direct);
        }
    }
}

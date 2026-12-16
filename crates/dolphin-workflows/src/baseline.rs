//! Per-pair perpendicular/parallel baseline (issue #101).
//!
//! A standalone SAR-geometry diagnostic — spatial-baseline decorrelation risk and
//! network-design QC — not wired into phase-linking/inversion (dolphin's own
//! `src/dolphin/baseline.py` is likewise a standalone utility, not a core-pipeline
//! dependency). Reuses the orbit ingest already built for geometry provenance
//! (`dolphin_io::CslcOrbit`, read via `read_cslc_orbit`).
//!
//! # Method
//!
//! Matches dolphin's along-track-shift correction (PR #681, ISCE2 issue #137
//! lineage): the raw ECEF vector between two satellites' positions at a shared
//! orbit-time epoch carries a spurious along-track offset, because the two
//! platforms are not in general at exactly the same along-track position at that
//! epoch — only close to it. Left uncorrected, that offset leaks into the
//! reported perpendicular baseline. The fix removes it before decomposing the
//! baseline into components that actually describe imaging geometry:
//!
//! ```text
//! L̂  = normalize(target − S_ref)      // look vector, reference satellite → target
//! V̂  = normalize(velocity_ref)         // reference platform's along-track direction
//! B   = S_sec − S_ref                  // raw ECEF baseline
//! B′  = B − (B·V̂) V̂                    // along-track component removed
//! B∥  = B′ · L̂                         // parallel (range/line-of-sight) baseline
//! B⊥  = B′ · n̂                         // perpendicular baseline, n̂ below
//! ```
//!
//! `n̂` is the unit vector orthogonal to `L̂`, in the plane spanned by `L̂` and the
//! target's local vertical (its ECEF position direction, i.e. radial from Earth's
//! center) — the plane perpendicular baseline is conventionally measured in. This
//! matches the ISCE2/dolphin sign convention: positive when the secondary orbit is
//! displaced away from Earth's center relative to the reference, in that plane.
//! `L̂` is by construction (the zero-Doppler imaging condition) orthogonal to `V̂`,
//! so `B∥` and `B⊥` carry none of the along-track offset once `B′` has removed it.

use std::path::PathBuf;

use dolphin_io::CslcOrbit;

/// Grid the NISAR GSLC granule centre is read from. Both frequency bands cover
/// the same ground; `frequencyA` is present in every product.
const NISAR_CENTER_GRID: &str = "/science/LSAR/GSLC/grids/frequencyA/HH";

/// WGS84 semi-major axis, meters.
const WGS84_A_M: f64 = 6_378_137.0;
/// WGS84 semi-minor axis, meters.
const WGS84_B_M: f64 = 6_356_752.314_245;

/// Perpendicular/parallel decomposition of one orbit pair's baseline at one
/// ground target, dolphin's along-track-corrected convention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairBaseline {
    /// Signed perpendicular (cross-track) baseline, meters. Positive when the
    /// secondary orbit sits farther from Earth's center than the reference, in
    /// the look/vertical plane.
    pub perpendicular_m: f64,
    /// Parallel (range/line-of-sight) baseline, meters.
    pub parallel_m: f64,
}

/// Perpendicular/parallel baseline between two satellite ECEF states imaging a
/// common ground target.
///
/// `ref_position`/`ref_velocity` and `sec_position` are ECEF meters and
/// meters/second; `target` is the ECEF ground point the reference platform
/// images at zero Doppler (so that `target − ref_position` is orthogonal to
/// `ref_velocity` by construction).
#[must_use]
pub fn pair_baseline(
    target: [f64; 3],
    ref_position: [f64; 3],
    ref_velocity: [f64; 3],
    sec_position: [f64; 3],
) -> PairBaseline {
    let look = normalize(subtract(target, ref_position));
    let track = normalize(ref_velocity);
    let raw = subtract(sec_position, ref_position);
    let corrected = subtract(raw, scale(track, dot(raw, track)));

    let parallel_m = dot(corrected, look);
    let vertical_perp = normalize(subtract(
        normalize(target),
        scale(look, dot(normalize(target), look)),
    ));
    let perpendicular_m = dot(corrected, vertical_perp);

    PairBaseline {
        perpendicular_m,
        parallel_m,
    }
}

/// [`pair_baseline`] sourced directly from two CSLC orbits and a common ground
/// target, interpolating each orbit to `ref_time_s` / `sec_time_s` (seconds
/// since each orbit's own `reference_epoch` — typically each granule's
/// zero-Doppler mid-time, matching `dolphin_workflows::provenance`'s heading
/// derivation).
///
/// # Errors
/// `Err` when either orbit carries fewer than two state vectors, or when the
/// requested time falls outside an orbit's state-vector span — clamped
/// extrapolation would silently produce a plausible-but-wrong baseline.
pub fn orbit_pair_baseline(
    target_lonlat_deg: [f64; 2],
    ref_orbit: &CslcOrbit,
    ref_time_s: f64,
    sec_orbit: &CslcOrbit,
    sec_time_s: f64,
) -> Result<PairBaseline, String> {
    let (ref_position, ref_velocity) = interpolate_span(ref_orbit, ref_time_s, "reference")?;
    let (sec_position, _) = interpolate_span(sec_orbit, sec_time_s, "secondary")?;
    let [lon_deg, lat_deg] = target_lonlat_deg;
    let target = geodetic_to_ecef(lon_deg, lat_deg, 0.0);
    Ok(pair_baseline(
        target,
        ref_position,
        ref_velocity,
        sec_position,
    ))
}

/// Per-date DEM-error sensitivity `B⊥(t) / (R sin θ)` (metres of LOS
/// displacement per metre of height error) at the first granule's burst centre,
/// one value per granule, zero at acquisition 0 (issue #143).
///
/// `nisar` selects the NISAR GSLC layout (`nisar_gslc`, `l1_nisar`): the orbit
/// under `/science/LSAR/GSLC/metadata/orbit` and the target at the centre of the
/// `frequencyA` grid. A NISAR frame spans about 35 s of azimuth time, so the
/// platform is placed at the zero-Doppler time of that centre rather than at the
/// frame's mid time. The CSLC layout (`l1_cslc`, `opera_cslc`) keeps the burst's
/// mid zero-Doppler time and its `input_burst_metadata/center`.
///
/// `B⊥(t)` is [`pair_baseline`]'s perpendicular baseline from granule 0 to
/// granule `t`, each platform at its own mid zero-Doppler time; `R` is the
/// slant range from granule 0's platform to the centre; `θ` is the incidence
/// there, the angle between the target-to-satellite vector and the ellipsoid
/// normal. Positive `B⊥` with a scatterer above the DEM shortens the secondary's
/// range, so the product of this value and the height error is an apparent
/// displacement toward the satellite.
///
/// These are burst-centre values. Across one IW burst's range extent the
/// incidence changes by about 5°, so `R sin θ` is up to about ±10% off at the
/// near and far edges. That error scales the fitted height error by the same
/// fraction; the rate is unaffected, because the column's shape in time is the
/// same up to that scale.
///
/// # Errors
/// `Err` naming the granule when its orbit, identification or burst metadata
/// cannot be read, its times do not parse, or a time falls outside its orbit.
pub fn dem_error_sensitivity(granules: &[PathBuf], nisar: bool) -> Result<Vec<f64>, String> {
    let read = match nisar {
        true => nisar_granule_state,
        false => granule_state,
    };
    let states = granules
        .iter()
        .map(|path| read(path).map_err(|e| format!("{}: {e}", path.display())))
        .collect::<Result<Vec<_>, String>>()?;
    sensitivity_from_states(&states)
}

fn sensitivity_from_states(states: &[GranuleState]) -> Result<Vec<f64>, String> {
    let Some(reference) = states.first() else {
        return Err("DEM-error sensitivity needs at least one granule".into());
    };
    let [lon_deg, lat_deg] = reference.center_lonlat_deg;
    let target = geodetic_to_ecef(lon_deg, lat_deg, 0.0);
    let to_satellite = subtract(reference.position, target);
    let (lon, lat) = (lon_deg.to_radians(), lat_deg.to_radians());
    let normal = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
    let slant_range = dot(to_satellite, to_satellite).sqrt();
    let cos_incidence = dot(normalize(to_satellite), normal);
    let denominator = slant_range * (1.0 - cos_incidence * cos_incidence).sqrt();
    Ok(states
        .iter()
        .map(|state| {
            pair_baseline(
                target,
                reference.position,
                reference.velocity,
                state.position,
            )
            .perpendicular_m
                / denominator
        })
        .collect())
}

/// One granule's platform state at its mid zero-Doppler time.
struct GranuleState {
    position: [f64; 3],
    velocity: [f64; 3],
    center_lonlat_deg: [f64; 2],
}

fn granule_state(path: &std::path::Path) -> Result<GranuleState, String> {
    const FORMAT: &str = "%Y-%m-%d %H:%M:%S%.f";
    let orbit = dolphin_io::read_cslc_orbit(path).map_err(|e| e.to_string())?;
    let ident = dolphin_io::read_cslc_identification(path).map_err(|e| e.to_string())?;
    let burst = dolphin_io::read_cslc_burst_metadata(path).map_err(|e| e.to_string())?;
    let parse = |raw: &str, what: &str| {
        chrono::NaiveDateTime::parse_from_str(raw.trim(), FORMAT)
            .map_err(|e| format!("unparseable {what} {raw:?}: {e}"))
    };
    let epoch = parse(&orbit.reference_epoch, "orbit reference_epoch")?;
    let start = parse(&ident.zero_doppler_start_time, "zero_doppler_start_time")?;
    let end = parse(&ident.zero_doppler_end_time, "zero_doppler_end_time")?;
    let mid = start + (end - start) / 2;
    let seconds = (mid - epoch)
        .num_microseconds()
        .ok_or("mid zero-Doppler time overflows")? as f64
        / 1e6;
    let (position, velocity) = interpolate_span(&orbit, seconds, "granule")?;
    Ok(GranuleState {
        position,
        velocity,
        center_lonlat_deg: burst.center_lonlat_deg,
    })
}

/// A NISAR GSLC granule's platform state at the zero-Doppler time of its grid
/// centre.
fn nisar_granule_state(path: &std::path::Path) -> Result<GranuleState, String> {
    let orbit = dolphin_io::read_nisar_orbit(path).map_err(|e| e.to_string())?;
    let center_lonlat_deg =
        dolphin_io::read_nisar_center_lonlat(path, NISAR_CENTER_GRID).map_err(|e| e.to_string())?;
    let [lon_deg, lat_deg] = center_lonlat_deg;
    let seconds = zero_doppler_time(&orbit, geodetic_to_ecef(lon_deg, lat_deg, 0.0))?;
    let (position, velocity) = interpolate_span(&orbit, seconds, "granule")?;
    Ok(GranuleState {
        position,
        velocity,
        center_lonlat_deg,
    })
}

/// Orbit time (seconds since its epoch) at which `target` is at zero Doppler,
/// `(target − S(t)) · V(t) = 0`, by bisection over the state-vector span. The
/// function decreases through zero as the platform passes the target.
fn zero_doppler_time(orbit: &CslcOrbit, target: [f64; 3]) -> Result<f64, String> {
    let doppler = |t: f64| -> Result<f64, String> {
        let (position, velocity) = interpolate_span(orbit, t, "zero-Doppler")?;
        Ok(dot(subtract(target, position), velocity))
    };
    let (Some(&first), Some(&last)) = (orbit.time_s.first(), orbit.time_s.last()) else {
        return Err("orbit has no state vectors".into());
    };
    let (mut early, mut late) = (first, last);
    let (f_early, f_late) = (doppler(early)?, doppler(late)?);
    if f_early.signum() == f_late.signum() {
        return Err(format!(
            "target is not at zero Doppler within the orbit span [{first:.1}, {last:.1}]s"
        ));
    }
    // 60 halvings of a span of minutes resolve the time to well under a microsecond.
    for _ in 0..60 {
        let mid = 0.5 * (early + late);
        match doppler(mid)?.signum() == f_early.signum() {
            true => early = mid,
            false => late = mid,
        }
    }
    Ok(0.5 * (early + late))
}

/// Platform position and velocity at `time_s` by cubic Hermite interpolation of
/// the bracketing state vectors, which uses the velocities as the end
/// derivatives (ISCE's orbit interpolation). Linear interpolation of 10 s
/// state vectors cuts the chord inside the orbit arc, up to `a·Δt²/8` ≈ 100 m
/// low at S1/NISAR orbital acceleration; that error lands in the perpendicular
/// baseline whenever two dates fall at different fractions between their state
/// vectors.
fn interpolate_span(
    orbit: &CslcOrbit,
    time_s: f64,
    which: &str,
) -> Result<([f64; 3], [f64; 3]), String> {
    if orbit.time_s.len() < 2 {
        return Err(format!("{which} orbit has fewer than 2 state vectors"));
    }
    let (first, last) = (orbit.time_s[0], orbit.time_s[orbit.time_s.len() - 1]);
    if !time_s.is_finite() || time_s < first || time_s > last {
        return Err(format!(
            "{which} orbit time {time_s:.1}s outside state-vector span [{first:.1}, {last:.1}]s"
        ));
    }
    let t = &orbit.time_s;
    let hi = t.partition_point(|&ti| ti < time_s).clamp(1, t.len() - 1);
    let lo = hi - 1;
    let h = t[hi] - t[lo];
    if h <= 0.0 {
        return Err(format!("{which} orbit times are not increasing"));
    }
    let s = (time_s - t[lo]) / h;
    let (s2, s3) = (s * s, s * s * s);
    // Hermite basis for value and its derivative in s; derivatives scale by 1/h.
    let (h00, h10, h01, h11) = (
        2.0 * s3 - 3.0 * s2 + 1.0,
        s3 - 2.0 * s2 + s,
        -2.0 * s3 + 3.0 * s2,
        s3 - s2,
    );
    let (d00, d10, d01, d11) = (
        6.0 * s2 - 6.0 * s,
        3.0 * s2 - 4.0 * s + 1.0,
        -6.0 * s2 + 6.0 * s,
        3.0 * s2 - 2.0 * s,
    );
    let (p0, p1) = (orbit.position_m[lo], orbit.position_m[hi]);
    let (v0, v1) = (orbit.velocity_mps[lo], orbit.velocity_mps[hi]);
    let position =
        std::array::from_fn(|i| h00 * p0[i] + h10 * h * v0[i] + h01 * p1[i] + h11 * h * v1[i]);
    let velocity =
        std::array::from_fn(|i| (d00 * p0[i] + d01 * p1[i]) / h + d10 * v0[i] + d11 * v1[i]);
    Ok((position, velocity))
}

/// Geodetic (lon, lat, ellipsoidal height) → WGS84 ECEF meters.
fn geodetic_to_ecef(lon_deg: f64, lat_deg: f64, height_m: f64) -> [f64; 3] {
    let (lon, lat) = (lon_deg.to_radians(), lat_deg.to_radians());
    let e2 = 1.0 - (WGS84_B_M / WGS84_A_M).powi(2);
    let prime_vertical = WGS84_A_M / (1.0 - e2 * lat.sin() * lat.sin()).sqrt();
    [
        (prime_vertical + height_m) * lat.cos() * lon.cos(),
        (prime_vertical + height_m) * lat.cos() * lon.sin(),
        (prime_vertical * (1.0 - e2) + height_m) * lat.sin(),
    ]
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    std::array::from_fn(|i| a[i] * s)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    scale(a, 1.0 / dot(a, a).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference and target of the #143 fixtures: a satellite at 700 km
    /// altitude in the equatorial plane looking 30° off nadir at the target on
    /// the equator at longitude 0, flying along `+Z`.
    fn equatorial_reference() -> ([f64; 3], [f64; 3], f64) {
        let target = geodetic_to_ecef(0.0, 0.0, 0.0);
        let look = 30.0_f64.to_radians();
        let slant = 700_000.0 / look.cos();
        let reference = [
            target[0] + slant * look.cos(),
            target[1] + slant * look.sin(),
            0.0,
        ];
        (target, reference, slant)
    }

    fn state(position: [f64; 3]) -> GranuleState {
        GranuleState {
            position,
            velocity: [0.0, 0.0, 7_500.0],
            center_lonlat_deg: [0.0, 0.0],
        }
    }

    /// The secondary of the #143 fixtures: the reference moved `metres` along
    /// the perpendicular-baseline direction, away from Earth.
    fn raised_secondary(target: [f64; 3], reference: [f64; 3], metres: f64) -> [f64; 3] {
        let up = [1.0, 0.0, 0.0];
        let to_satellite = normalize(subtract(reference, target));
        let perpendicular = normalize(subtract(up, scale(to_satellite, dot(up, to_satellite))));
        std::array::from_fn(|i| reference[i] + metres * perpendicular[i])
    }

    /// #143: a secondary displaced 100 m along the perpendicular-baseline
    /// direction gives `+B⊥ / (R sin θ)` with the closed-form `R` and `θ`;
    /// acquisition 0 is zero.
    #[test]
    fn dem_error_sensitivity_matches_closed_form_geometry() {
        let (target, reference, slant) = equatorial_reference();
        let secondary = raised_secondary(target, reference, 100.0);
        let values = sensitivity_from_states(&[state(reference), state(secondary)]).unwrap();
        assert_eq!(values[0], 0.0);
        let expected = 100.0 / (slant * 30.0_f64.to_radians().sin());
        assert!(
            (values[1] - expected).abs() < 1e-9 * expected,
            "{} vs {expected}",
            values[1]
        );
    }

    /// #143, sign and size against ranges computed directly: raise the
    /// scatterer 20 m above the ellipsoid at the same range from the reference
    /// (the pixel it is imaged in) and measure how much nearer the secondary
    /// sees it than the flattening to the ellipsoid assumed. That apparent
    /// motion toward the satellite must equal `sensitivity · height`.
    #[test]
    fn dem_error_sensitivity_predicts_the_range_change_of_a_raised_scatterer() {
        let (target, reference, _) = equatorial_reference();
        let secondary = raised_secondary(target, reference, 100.0);
        let range = |from: [f64; 3], to: [f64; 3]| {
            let d = subtract(to, from);
            dot(d, d).sqrt()
        };
        let height = 20.0;
        let reference_range = range(reference, target);
        // Bisect the longitude at which the raised scatterer keeps the
        // reference's range; the satellite is east of the target.
        let (mut west, mut east) = (-1.0e-3_f64, 1.0e-3_f64);
        for _ in 0..200 {
            let mid = 0.5 * (west + east);
            let raised = geodetic_to_ecef(mid, 0.0, height);
            match range(reference, raised) > reference_range {
                true => west = mid,
                false => east = mid,
            }
        }
        let raised = geodetic_to_ecef(0.5 * (west + east), 0.0, height);
        let range_difference = |point| range(secondary, point) - range(reference, point);
        let toward_satellite = -(range_difference(raised) - range_difference(target));
        let sensitivity =
            sensitivity_from_states(&[state(reference), state(secondary)]).unwrap()[1];
        let predicted = sensitivity * height;
        assert!(predicted > 0.0, "{predicted}");
        assert!(
            (toward_satellite - predicted).abs() < 1e-3 * predicted,
            "measured {toward_satellite} m, predicted {predicted} m"
        );
    }

    /// A circular orbit through `reference`, flying `+Z`, sampled every 10 s
    /// with the samples offset by `phase_s` from the closest approach to the
    /// equator, and translated by `offset`.
    fn circular_orbit(reference: [f64; 3], phase_s: f64, offset: [f64; 3]) -> CslcOrbit {
        let radius = dot(reference, reference).sqrt();
        let u = normalize(reference);
        let omega = 7_500.0 / radius;
        let time_s: Vec<f64> = (-6..=6).map(|k| f64::from(k) * 10.0 + phase_s).collect();
        let position_m = time_s
            .iter()
            .map(|&t| {
                let (c, s) = ((omega * t).cos(), (omega * t).sin());
                [
                    radius * c * u[0] + offset[0],
                    radius * c * u[1] + offset[1],
                    radius * s + offset[2],
                ]
            })
            .collect();
        let velocity_mps = time_s
            .iter()
            .map(|&t| {
                let (c, s) = ((omega * t).cos(), (omega * t).sin());
                [
                    -radius * omega * s * u[0],
                    -radius * omega * s * u[1],
                    radius * omega * c,
                ]
            })
            .collect();
        CslcOrbit {
            time_s,
            position_m,
            velocity_mps,
            reference_epoch: "2026-07-09 00:00:00".into(),
        }
    }

    /// Hermite interpolation between 10 s state vectors stays on the orbit arc;
    /// the linear chord it replaces sat about 100 m inside it at mid-interval.
    #[test]
    fn orbit_interpolation_stays_on_the_arc_between_state_vectors() {
        let (_, reference, _) = equatorial_reference();
        let orbit = circular_orbit(reference, 0.0, [0.0; 3]);
        let radius = dot(reference, reference).sqrt();
        let (position, velocity) = interpolate_span(&orbit, 5.0, "test").unwrap();
        assert!(
            (dot(position, position).sqrt() - radius).abs() < 1e-3,
            "{position:?}"
        );
        assert!((dot(velocity, velocity).sqrt() - 7_500.0).abs() < 1e-3);
    }

    /// Write the NISAR GSLC fields the sensitivity reads: the orbit group and a
    /// 3 × 3 `frequencyA` grid in EPSG:4326 centred on lon 0, lat 0.
    fn write_nisar_orbit_fixture(path: &std::path::Path, orbit: &CslcOrbit) {
        use hdf5::types::FixedAscii;
        let file = hdf5::File::create(path).unwrap();
        let group = file
            .create_group("science/LSAR/GSLC/metadata/orbit")
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(&orbit.time_s)
            .create("time")
            .unwrap()
            .new_attr::<FixedAscii<64>>()
            .create("units")
            .unwrap()
            .write_scalar(
                &FixedAscii::<64>::from_ascii("seconds since 2026-07-09T00:00:00").unwrap(),
            )
            .unwrap();
        for (name, rows) in [
            ("position", &orbit.position_m),
            ("velocity", &orbit.velocity_mps),
        ] {
            let flat: Vec<f64> = rows.iter().flatten().copied().collect();
            group
                .new_dataset_builder()
                .with_data(&ndarray::Array2::from_shape_vec((rows.len(), 3), flat).unwrap())
                .create(name)
                .unwrap();
        }
        let grid = file
            .create_group("science/LSAR/GSLC/grids/frequencyA")
            .unwrap();
        for (name, values) in [
            ("xCoordinates", [-0.001, 0.0, 0.001]),
            ("yCoordinates", [0.001, 0.0, -0.001]),
        ] {
            grid.new_dataset_builder()
                .with_data(&values)
                .create(name)
                .unwrap();
        }
        grid.new_dataset::<i64>()
            .create("projection")
            .unwrap()
            .new_attr::<i64>()
            .create("epsg_code")
            .unwrap()
            .write_scalar(&4326)
            .unwrap();
    }

    /// #1113: NISAR GSLC granules (orbit under `/science/LSAR`, no OPERA
    /// `/identification`) give the closed-form `B⊥ / (R sin θ)`, with the two
    /// dates' state vectors at different offsets from the zero-Doppler time.
    #[test]
    fn dem_error_sensitivity_reads_the_nisar_gslc_layout() {
        let _hdf5 = crate::corrections::hdf5_guard();
        let (target, reference, slant) = equatorial_reference();
        let offset = subtract(raised_secondary(target, reference, 100.0), reference);
        let dir = std::env::temp_dir().join(format!("dolphin-nisar-dem-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files = [dir.join("a.h5"), dir.join("b.h5")];
        write_nisar_orbit_fixture(&files[0], &circular_orbit(reference, 2.0, [0.0; 3]));
        write_nisar_orbit_fixture(&files[1], &circular_orbit(reference, 6.7, offset));
        let values = dem_error_sensitivity(&files, true).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let expected = 100.0 / (slant * 30.0_f64.to_radians().sin());
        assert_eq!(values[0], 0.0);
        assert!(
            (values[1] - expected).abs() < 1e-5 * expected,
            "{} vs {expected}",
            values[1]
        );
    }

    /// A synthetic side-looking geometry: target on the `+X` axis (its own ECEF
    /// direction is `up = [1,0,0]`), 30° incidence look vector in the X/Y plane,
    /// and an along-track direction on the `Z` axis — orthogonal to the look
    /// vector by construction, matching the zero-Doppler condition.
    fn scene() -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let target = [7_000_000.0, 0.0, 0.0];
        let look = normalize([30f64.to_radians().cos(), 30f64.to_radians().sin(), 0.0]);
        let track = [0.0, 0.0, 1.0];
        let range_m = 800_000.0;
        let ref_position = subtract(target, scale(look, range_m));
        let ref_velocity = scale(track, 7_000.0);
        (target, ref_position, ref_velocity, look)
    }

    /// Perpendicular baseline direction used to build fixtures, independently of
    /// the function under test's internal derivation.
    fn vertical_perp(target: [f64; 3], look: [f64; 3]) -> [f64; 3] {
        normalize(subtract(
            normalize(target),
            scale(look, dot(normalize(target), look)),
        ))
    }

    #[test]
    fn pure_along_track_offset_yields_zero_baseline() {
        let (target, ref_position, ref_velocity, _look) = scene();
        let track = normalize(ref_velocity);
        let sec_position = subtract(ref_position, scale(track, -450.0)); // +450 m along-track
        let result = pair_baseline(target, ref_position, ref_velocity, sec_position);
        assert!(result.perpendicular_m.abs() < 1e-6, "{result:?}");
        assert!(result.parallel_m.abs() < 1e-6, "{result:?}");
    }

    #[test]
    fn pure_perpendicular_offset_recovers_known_magnitude() {
        let (target, ref_position, ref_velocity, look) = scene();
        let n_perp = vertical_perp(target, look);
        let sec_position = subtract(ref_position, scale(n_perp, -200.0)); // +200 m perpendicular
        let result = pair_baseline(target, ref_position, ref_velocity, sec_position);
        assert!((result.perpendicular_m - 200.0).abs() < 1e-6, "{result:?}");
        assert!(result.parallel_m.abs() < 1e-6, "{result:?}");
    }

    #[test]
    fn pure_parallel_offset_recovers_known_magnitude() {
        let (target, ref_position, ref_velocity, look) = scene();
        let sec_position = subtract(ref_position, scale(look, -120.0)); // +120 m in range
        let result = pair_baseline(target, ref_position, ref_velocity, sec_position);
        assert!((result.parallel_m - 120.0).abs() < 1e-6, "{result:?}");
        assert!(result.perpendicular_m.abs() < 1e-6, "{result:?}");
    }

    /// The case PR #681 exists for: an along-track-contaminated offset must
    /// report the same perpendicular baseline as the clean case above, not a
    /// mixture of the two.
    #[test]
    fn along_track_contamination_is_removed_before_perpendicular_baseline() {
        let (target, ref_position, ref_velocity, look) = scene();
        let n_perp = vertical_perp(target, look);
        let track = normalize(ref_velocity);
        let contaminated = subtract(
            subtract(ref_position, scale(n_perp, -200.0)),
            scale(track, -75.0),
        );
        let result = pair_baseline(target, ref_position, ref_velocity, contaminated);
        assert!((result.perpendicular_m - 200.0).abs() < 1e-6, "{result:?}");
        assert!(result.parallel_m.abs() < 1e-6, "{result:?}");
    }

    #[test]
    fn orbit_pair_baseline_rejects_time_outside_span() {
        let orbit = CslcOrbit {
            time_s: vec![0.0, 10.0],
            position_m: vec![[7_000_000.0, 0.0, 0.0], [7_000_000.0, 70_000.0, 0.0]],
            velocity_mps: vec![[0.0, 7_000.0, 0.0], [0.0, 7_000.0, 0.0]],
            reference_epoch: "2026-01-01 00:00:00.000000".into(),
        };
        let err = orbit_pair_baseline([0.0, 0.0], &orbit, 20.0, &orbit, 5.0).unwrap_err();
        assert!(err.contains("outside state-vector span"), "{err}");
    }

    #[test]
    fn orbit_pair_baseline_agrees_with_pair_baseline_at_interpolated_states() {
        let orbit = CslcOrbit {
            time_s: vec![0.0, 10.0],
            position_m: vec![[7_000_000.0, 0.0, 0.0], [6_999_300.0, 70_000.0, 0.0]],
            velocity_mps: vec![[-70.0, 7_000.0, 0.0], [-70.0, 7_000.0, 0.0]],
            reference_epoch: "2026-01-01 00:00:00.000000".into(),
        };
        let sec = CslcOrbit {
            position_m: vec![[7_000_150.0, 100.0, 300.0], [6_999_450.0, 70_100.0, 300.0]],
            ..orbit.clone()
        };
        let got = orbit_pair_baseline([0.0, 89.9], &orbit, 5.0, &sec, 5.0).unwrap();

        let (ref_position, ref_velocity) = interpolate_span(&orbit, 5.0, "reference").unwrap();
        let (sec_position, _) = interpolate_span(&sec, 5.0, "secondary").unwrap();
        let target = geodetic_to_ecef(0.0, 89.9, 0.0);
        let want = pair_baseline(target, ref_position, ref_velocity, sec_position);

        assert!((got.perpendicular_m - want.perpendicular_m).abs() < 1e-9);
        assert!((got.parallel_m - want.parallel_m).abs() < 1e-9);
    }
}

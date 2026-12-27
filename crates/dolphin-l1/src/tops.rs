//! TOPS azimuth carrier and the Sentinel-1 timing corrections.
//!
//! **Carrier.** The TOPS antenna sweep leaves each burst with an azimuth
//! chirp: the Doppler centroid moves linearly through the burst at rate
//! `k_t(τ) = k_s k_a / (k_a − k_s)`, `k_s = 2 v_s ψ̇ / λ`. Its phase
//! `φ(η, τ) = π k_t(τ) (η − η_ref(τ))²` (η from the burst centre line,
//! `η_ref(τ) = f_dc(τ₀)/k_a(τ₀) − f_dc(τ)/k_a(τ)`) is removed before any
//! azimuth interpolation and restored afterwards (ESA, *Sentinel-1 TOPS SLC
//! Deramping*, S1-TN-MDA-52-7445; s1-reader `az_carrier_components`).
//!
//! **Timing corrections** (Gisinger et al. 2021, TGRS 59(2); ETAD ATBD,
//! ETAD-DLR-DD-0008), the set OPERA CSLC-S1 applies to geolocation:
//! - bistatic azimuth delay `τ_mid/2 + τ/2 − rank·PRI` (IPF removed only the
//!   bulk term at the IW2 mid-swath);
//! - azimuth FM-rate mismatch: the annotated `k_a` against the one the orbit
//!   and target geometry imply;
//! - Doppler-induced range shift: (geometric + steering Doppler) / chirp rate;
//! - static troposphere: 2.3 m zenith delay, scale height 6 km, mapped by
//!   `1/cos(incidence)`.
//!
//! [`crate::correction_grid`] adds them up, with the solid earth tide and the
//! ionosphere, and applies them.

use crate::correction_grid::{axes, AZIMUTH_STEP};
use crate::error::{L1Error, Result};
use crate::geometry::{dot, norm, sub};
use crate::orbit::{Orbit, PlatformState, Vec3};
use crate::safe::{RangePolynomial, S1Burst, SPEED_OF_LIGHT};

/// Static troposphere zenith delay (m).
const STATIC_ZENITH_DELAY: f64 = 2.3;
/// Static troposphere scale height (m).
const STATIC_SCALE_HEIGHT: f64 = 6_000.0;

/// The TOPS azimuth carrier of one burst.
#[derive(Debug, Clone)]
pub struct TopsCarrier {
    steering_rate_hz: f64,
    azimuth_time_interval: f64,
    centre_line: f64,
    starting_range: f64,
    range_spacing: f64,
    eta_ref_origin: f64,
    doppler: RangePolynomial,
    fm_rate: RangePolynomial,
}

impl TopsCarrier {
    /// The carrier of `burst`, with the platform speed at the burst middle.
    pub fn new(burst: &S1Burst, orbit: &Orbit) -> Result<Self> {
        let mid = orbit.seconds(burst.sensing_start)
            + 0.5 * burst.lines as f64 * burst.azimuth_time_interval;
        let speed = norm(orbit.state(mid)?.velocity);
        let doppler = burst.doppler()?.clone();
        let fm_rate = burst.fm_rate()?.clone();
        let r0 = burst.starting_range();
        Ok(Self {
            steering_rate_hz: 2.0 * speed * burst.azimuth_steering_rate / burst.wavelength(),
            azimuth_time_interval: burst.azimuth_time_interval,
            centre_line: (burst.lines / 2) as f64,
            starting_range: r0,
            range_spacing: burst.range_pixel_spacing(),
            eta_ref_origin: doppler.eval_range(r0) / fm_rate.eval_range(r0),
            doppler,
            fm_rate,
        })
    }

    /// Range-dependent terms `(k_t, η_ref)` at slant range `range`.
    pub fn range_terms(&self, range: f64) -> (f64, f64) {
        let ka = self.fm_rate.eval_range(range);
        let kt = self.steering_rate_hz / (1.0 - self.steering_rate_hz / ka);
        let eta_ref = self.eta_ref_origin - self.doppler.eval_range(range) / ka;
        (kt, eta_ref)
    }

    /// η (s from the burst centre line) of fractional burst line `line`.
    pub fn eta(&self, line: f64) -> f64 {
        (line - self.centre_line) * self.azimuth_time_interval
    }

    /// Carrier phase (rad) at fractional `line` and slant range `range`.
    pub fn phase(&self, line: f64, range: f64) -> f64 {
        let (kt, eta_ref) = self.range_terms(range);
        let d = self.eta(line) - eta_ref;
        std::f64::consts::PI * kt * d * d
    }

    /// The carrier phase COMPASS takes off and restores: s1-reader's
    /// `get_az_carrier_poly` places the phase of line `i`, sample `j` at line
    /// `i + 1`, sample `j + 1`.
    pub fn compass_phase(&self, line: f64, range: f64) -> f64 {
        self.phase(line - 1.0, range - self.range_spacing)
    }

    /// Steering Doppler (Hz) at fractional `line` and slant range `range`.
    pub fn steering_doppler(&self, line: f64, range: f64) -> f64 {
        let (kt, eta_ref) = self.range_terms(range);
        kt * (self.eta(line) - eta_ref)
    }

    /// Total Doppler (steering + geometric, Hz).
    pub fn total_doppler(&self, line: f64, range: f64) -> f64 {
        self.steering_doppler(line, range) + self.doppler.eval_range(range)
    }

    /// Slant range of the first burst sample (m).
    pub fn starting_range(&self) -> f64 {
        self.starting_range
    }

    /// Geometric Doppler centroid (Hz) at slant range `range`: what the
    /// deramped burst is centred on, taken off each chip before the sinc
    /// (ISCE3 `geocodeSlc`'s `nativeDoppler`).
    pub fn centroid(&self, range: f64) -> f64 {
        self.doppler.eval_range(range)
    }
}

/// Polynomial coefficients interpolated linearly along azimuth time.
#[derive(Debug, Clone)]
struct PolynomialTrack {
    times: Vec<f64>,
    t0: Vec<f64>,
    coefficients: Vec<[f64; 3]>,
}

impl PolynomialTrack {
    fn new(list: &[RangePolynomial], orbit: &Orbit) -> Result<Self> {
        if list.len() < 2 {
            return Err(L1Error::Product(
                "fewer than two Doppler/FM-rate estimates span the burst".into(),
            ));
        }
        let coefficient =
            |p: &RangePolynomial, i: usize| p.coefficients.get(i).copied().unwrap_or(0.0);
        Ok(Self {
            times: list.iter().map(|p| orbit.seconds(p.azimuth_time)).collect(),
            t0: list.iter().map(|p| p.t0).collect(),
            coefficients: list
                .iter()
                .map(|p| [coefficient(p, 0), coefficient(p, 1), coefficient(p, 2)])
                .collect(),
        })
    }

    /// Estimate before azimuth time `t` and the fraction of the way to the next.
    fn bracket(&self, t: f64) -> (usize, f64) {
        let last = self.times.len() - 1;
        let i = self.times.partition_point(|&x| x <= t).clamp(1, last) - 1;
        (i, (t - self.times[i]) / (self.times[i + 1] - self.times[i]))
    }

    /// Reference two-way range time τ₀ at `t`, held at the end values outside
    /// the span.
    fn t0(&self, t: f64) -> f64 {
        let (i, w) = self.bracket(t);
        self.t0[i] + w.clamp(0.0, 1.0) * (self.t0[i + 1] - self.t0[i])
    }

    /// Evaluate at azimuth time `t` and two-way range time `tau`; the
    /// coefficients extrapolate linearly.
    fn eval(&self, t: f64, tau: f64) -> f64 {
        let (i, w) = self.bracket(t);
        let c: [f64; 3] = std::array::from_fn(|k| {
            self.coefficients[i][k] + w * (self.coefficients[i + 1][k] - self.coefficients[i][k])
        });
        let x = tau - self.t0(t);
        c[0] + x * (c[1] + x * c[2])
    }
}

/// The timing corrections of one burst.
#[derive(Debug, Clone)]
pub struct TimingCorrections {
    carrier: TopsCarrier,
    radar_frequency: f64,
    steering_rate_rad: f64,
    bistatic_offset: f64,
    range_chirp_rate: f64,
    first_line_time: f64,
    azimuth_time_interval: f64,
    fm_track: PolynomialTrack,
    dc_track: PolynomialTrack,
    burst_mid_time: f64,
    burst_mid_doppler_over_fm: f64,
}

impl TimingCorrections {
    /// Corrections for `burst` on `orbit`.
    pub fn new(burst: &S1Burst, orbit: &Orbit) -> Result<Self> {
        let carrier = TopsCarrier::new(burst, orbit)?;
        let fm_track = PolynomialTrack::new(burst.spanning(&burst.azimuth_fm_rates), orbit)?;
        let dc_track = PolynomialTrack::new(burst.spanning(&burst.doppler_centroids), orbit)?;
        let first_line_time = orbit.seconds(burst.sensing_start);
        // s1-reader takes the burst middle from the grid the correction is
        // evaluated on, and range times from the FM-rate reference time.
        let (times, ranges) = axes(burst, orbit, AZIMUTH_STEP);
        let burst_mid_time = 0.5 * (times[0] + times[times.len() - 1]);
        let mid_row = times[(times.len() as f64 / 2.0 + 0.5) as usize];
        let mid_tau =
            fm_track.t0(mid_row) + (ranges[ranges.len() - 1] - ranges[0]) / SPEED_OF_LIGHT;
        let pri = 1.0 / burst.prf_raw;
        Ok(Self {
            radar_frequency: burst.radar_frequency,
            steering_rate_rad: burst.azimuth_steering_rate,
            bistatic_offset: burst.iw2_mid_range / SPEED_OF_LIGHT - f64::from(burst.rank) * pri,
            range_chirp_rate: burst.range_chirp_rate,
            first_line_time,
            azimuth_time_interval: burst.azimuth_time_interval,
            burst_mid_doppler_over_fm: dc_track.eval(mid_row, mid_tau)
                / fm_track.eval(mid_row, mid_tau),
            fm_track,
            dc_track,
            burst_mid_time,
            carrier,
        })
    }

    /// The burst's TOPS carrier.
    pub fn carrier(&self) -> &TopsCarrier {
        &self.carrier
    }

    /// Bistatic azimuth delay (s) at slant range `range`.
    pub fn bistatic_delay(&self, range: f64) -> f64 {
        self.bistatic_offset + range / SPEED_OF_LIGHT
    }

    /// Azimuth FM-rate mismatch (s) for a target imaged at `t`, `offset`
    /// metres of slant range past the first sample: `f_dc (1/k_true − 1/k_a)`
    /// (s1-reader `az_fm_rate_mismatch_from_llh`, which counts range time
    /// from the FM-rate polynomial's reference).
    pub fn fm_rate_mismatch(
        &self,
        t: f64,
        offset: f64,
        target: Vec3,
        platform: &PlatformState,
    ) -> f64 {
        let tau = self.fm_track.t0(t) + 2.0 * offset / SPEED_OF_LIGHT;
        let ka = self.fm_track.eval(t, tau);
        let ks = 2.0 * norm(platform.velocity) / SPEED_OF_LIGHT
            * self.radar_frequency
            * self.steering_rate_rad;
        let kt = ka * ks / (ka - ks);
        let fdc_geometric = self.dc_track.eval(t, tau);
        let fdc = fdc_geometric
            + kt * ((t - self.burst_mid_time)
                + (self.burst_mid_doppler_over_fm - fdc_geometric / ka));
        let look = sub(platform.position, target);
        let ka_true = -2.0 * self.radar_frequency / (SPEED_OF_LIGHT * norm(look))
            * (dot(look, platform.acceleration) + dot(platform.velocity, platform.velocity));
        fdc * (1.0 / ka_true - 1.0 / ka)
    }

    /// Fractional burst line of azimuth time `t`.
    pub fn line(&self, t: f64) -> f64 {
        (t - self.first_line_time) / self.azimuth_time_interval
    }

    /// Doppler-induced slant-range shift `f_dc / K_r · c/2` (m) at `t` /
    /// `range` (s1-reader `doppler_induced_range_shift`).
    pub fn doppler_range_shift(&self, t: f64, range: f64) -> f64 {
        self.carrier.total_doppler(self.line(t), range) / self.range_chirp_rate * SPEED_OF_LIGHT
            / 2.0
    }

    /// Static slant-range tropospheric delay (m) at ellipsoidal `height` (m)
    /// and `incidence` (rad from the ellipsoid normal).
    pub fn static_troposphere(&self, height: f64, incidence: f64) -> f64 {
        STATIC_ZENITH_DELAY / incidence.cos() * (-height / STATIC_SCALE_HEIGHT).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{DateTime, Duration, Utc};

    const RADIUS: f64 = 7.07e6;
    const OMEGA: f64 = 1.06e-3;
    /// Target offset from the platform: radially down and across track (m).
    const DOWN: f64 = 6.0e5;
    const ACROSS: f64 = 5.0e5;
    const GEOMETRIC_DOPPLER: f64 = -20.0;
    const ANNOTATED_FM_RATE: f64 = -2380.0;

    fn platform(t: f64) -> PlatformState {
        let (s, c) = (OMEGA * t).sin_cos();
        PlatformState {
            position: [RADIUS * c, RADIUS * s, 0.0],
            velocity: [-RADIUS * OMEGA * s, RADIUS * OMEGA * c, 0.0],
            acceleration: [
                -RADIUS * OMEGA * OMEGA * c,
                -RADIUS * OMEGA * OMEGA * s,
                0.0,
            ],
        }
    }

    /// The target whose zero-Doppler time is `t`.
    fn target(t: f64) -> Vec3 {
        let (s, c) = (OMEGA * t).sin_cos();
        [(RADIUS - DOWN) * c, (RADIUS - DOWN) * s, -ACROSS]
    }

    fn constant(epoch: DateTime<Utc>, seconds: f64, value: f64) -> RangePolynomial {
        RangePolynomial {
            azimuth_time: epoch + Duration::milliseconds((seconds * 1e3) as i64),
            t0: 5.0e-3,
            coefficients: vec![value, 0.0, 0.0],
        }
    }

    fn synthetic_burst(epoch: DateTime<Utc>) -> (S1Burst, Orbit) {
        let times: Vec<f64> = (0..13).map(|i| f64::from(i) * 10.0).collect();
        let orbit = Orbit {
            reference_epoch: epoch,
            positions: times.iter().map(|&t| platform(t).position).collect(),
            velocities: times.iter().map(|&t| platform(t).velocity).collect(),
            times,
            orbit_type: "test".into(),
        };
        let burst = S1Burst {
            mission: "S1A".into(),
            swath: "IW2".into(),
            polarization: "VV".into(),
            ipf_version: "3.71".into(),
            absolute_orbit: 1,
            pass_direction: "Ascending".into(),
            sensing_start: epoch + Duration::seconds(50),
            azimuth_time_interval: 2.055_556e-3,
            lines: 1500,
            samples: 20_000,
            slant_range_time: 5.15e-3,
            range_sampling_rate: 64.345_238e6,
            radar_frequency: 5.405e9,
            azimuth_steering_rate: 1.590_368_784_f64.to_radians(),
            prf_raw: 1_717.128_973,
            rank: 9,
            range_chirp_rate: 1.078_230_321e12,
            range_bandwidth: 42.8e6,
            range_window_type: "Hamming".into(),
            range_window_coefficient: 0.75,
            iw2_mid_range: 8.5e5,
            first_valid_line: 0,
            last_valid_line: 1499,
            first_valid_sample: 0,
            last_valid_sample: 19_999,
            doppler_centroids: vec![
                constant(epoch, 49.0, GEOMETRIC_DOPPLER),
                constant(epoch, 55.0, GEOMETRIC_DOPPLER),
            ],
            azimuth_fm_rates: vec![
                constant(epoch, 49.0, ANNOTATED_FM_RATE),
                constant(epoch, 55.0, ANNOTATED_FM_RATE),
            ],
            measurement: "unused.tiff".into(),
            annotation: "unused.xml".into(),
            beta_nought: None,
            radiometry: None,
        };
        (burst, orbit)
    }

    /// The Doppler-dependent terms, checked at the start and end of a burst
    /// where the steering Doppler has opposite signs: range shift
    /// `f_dc / K_r · c/2` and FM mismatch `f_dc (1/k_true − 1/k_a)`.
    #[test]
    fn doppler_and_fm_rate_terms_follow_the_steering_doppler() {
        let epoch = DateTime::from_timestamp(1_700_000_000, 0).unwrap();
        let (burst, orbit) = synthetic_burst(epoch);
        let corrections = TimingCorrections::new(&burst, &orbit).unwrap();
        let (times, _) = axes(&burst, &orbit, AZIMUTH_STEP);
        let t_mid = 0.5 * (times[0] + times[times.len() - 1]);
        let speed = RADIUS * OMEGA;
        let ks = 2.0 * speed / SPEED_OF_LIGHT * burst.radar_frequency * burst.azimuth_steering_rate;
        let kt = ANNOTATED_FM_RATE * ks / (ANNOTATED_FM_RATE - ks);
        let mut shifts = Vec::new();
        for line in [150.0, 1350.0] {
            let t = times[0] + line * burst.azimuth_time_interval;
            let (state, point) = (platform(t), target(t));
            let range = norm(sub(state.position, point));
            let doppler = corrections.carrier().total_doppler(line, range);
            let shift = corrections.doppler_range_shift(t, range);
            let expected = doppler / burst.range_chirp_rate * SPEED_OF_LIGHT / 2.0;
            assert!((shift - expected).abs() < 1e-9 && shift.abs() > 0.05);
            shifts.push(shift);

            let ka_true = -2.0 * burst.radar_frequency / (SPEED_OF_LIGHT * range)
                * RADIUS
                * OMEGA
                * OMEGA
                * (RADIUS - DOWN);
            let f_total = GEOMETRIC_DOPPLER + kt * (t - t_mid);
            let expected = f_total * (1.0 / ka_true - 1.0 / ANNOTATED_FM_RATE);
            let mismatch =
                corrections.fm_rate_mismatch(t, range - burst.starting_range(), point, &state);
            assert!(expected.abs() > 1e-5);
            assert!((mismatch - expected).abs() < 1e-9, "{mismatch} {expected}");
        }
        assert!(shifts[0] < 0.0 && shifts[1] > 0.0, "{shifts:?}");
    }
}

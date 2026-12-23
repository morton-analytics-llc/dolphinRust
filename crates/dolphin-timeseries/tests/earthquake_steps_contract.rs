//! Contract for sourcing `velocity_step_dates` from a USGS ComCat catalog
//! (issue #268).
//!
//! Analytic fixture: a 12-day acquisition axis at ~14:00 UTC and a hand-built
//! ComCat GeoJSON catalog whose events each exercise one selection rule. The
//! expected step dates follow from the fit's `t >= t_step` Heaviside convention
//! alone. The end-to-end case feeds the selected dates into
//! `estimate_velocity_with_model` on a noiseless series carrying steps at the
//! true event instants and must recover rate and step magnitudes to 1e-8 — the
//! tolerance the existing step-term tests hold.

use chrono::{DateTime, Duration, NaiveDate, Utc};
use dolphin_timeseries::earthquake_steps::{
    earthquake_step_dates, parse_comcat_geojson, ComcatQuery, Earthquake, EarthquakeCatalogError,
    StepSelection,
};
use dolphin_timeseries::velocity_model::{estimate_velocity_with_model, VelocityModel};
use ndarray::Array3;

fn utc(text: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(text)
        .unwrap()
        .with_timezone(&Utc)
}

fn date(text: &str) -> NaiveDate {
    NaiveDate::parse_from_str(text, "%Y-%m-%d").unwrap()
}

/// Ten acquisitions, 12 days apart from 2023-01-01, at 14:00 UTC with a few
/// seconds of orbit-to-orbit jitter either side.
fn acquisitions() -> Vec<DateTime<Utc>> {
    let first = utc("2023-01-01T14:00:00Z");
    let jitter_seconds = [0, -3, 2, -1, 4, -2, 1, -4, 3, 0];
    jitter_seconds
        .iter()
        .enumerate()
        .map(|(index, &jitter)| {
            first + Duration::days(12 * index as i64) + Duration::seconds(jitter)
        })
        .collect()
}

fn feature(id: &str, time: &str, magnitude: &str, depth_km: f64) -> String {
    let millis = utc(time).timestamp_millis();
    format!(
        r#"{{"type":"Feature","id":"{id}","properties":{{"mag":{magnitude},"time":{millis},"type":"earthquake"}},"geometry":{{"type":"Point","coordinates":[37.0,37.2,{depth_km}]}}}}"#
    )
}

/// Each event is named for the rule it exercises.
fn catalog() -> String {
    let features = [
        // Same calendar day as the 2023-02-06 acquisition, but before it.
        feature(
            "before_acquisition_same_day",
            "2023-02-06T01:17:00Z",
            "7.8",
            10.0,
        ),
        // Same inter-acquisition gap as the event above: merged, smaller.
        feature("same_gap_smaller", "2023-02-06T10:24:00Z", "7.5", 10.0),
        // Same calendar day as the 2023-03-02 acquisition, but after it.
        feature(
            "after_acquisition_same_day",
            "2023-03-02T20:00:00Z",
            "6.0",
            15.0,
        ),
        feature("below_magnitude", "2023-01-10T00:00:00Z", "5.0", 10.0),
        feature("too_deep", "2023-02-20T00:00:00Z", "6.5", 300.0),
        feature(
            "before_first_acquisition",
            "2022-12-25T00:00:00Z",
            "7.0",
            10.0,
        ),
        feature(
            "after_last_acquisition",
            "2023-05-01T00:00:00Z",
            "7.0",
            10.0,
        ),
        feature("no_magnitude", "2023-04-01T00:00:00Z", "null", 10.0),
        feature("interior_day", "2023-03-20T00:00:00Z", "5.6", 5.0),
    ];
    format!(
        r#"{{"type":"FeatureCollection","metadata":{{"count":{}}},"features":[{}]}}"#,
        features.len(),
        features.join(",")
    )
}

fn selection() -> StepSelection {
    StepSelection {
        min_magnitude: 5.5,
        max_depth_km: 70.0,
    }
}

#[test]
fn query_url_is_the_fdsn_event_query_for_the_aoi_and_window() {
    let query = ComcatQuery {
        west: 36.0,
        south: 36.5,
        east: 38.5,
        north: 38.0,
        start: utc("2023-01-01T14:00:00Z"),
        end: utc("2023-04-19T14:00:00Z"),
        min_magnitude: 5.5,
    };
    assert_eq!(
        query.url().unwrap(),
        "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&eventtype=earthquake\
         &orderby=time-asc&starttime=2023-01-01T14:00:00&endtime=2023-04-19T14:00:00\
         &minlatitude=36.5&maxlatitude=38&minlongitude=36&maxlongitude=38.5&minmagnitude=5.5"
    );
}

#[test]
fn query_rejects_inverted_bounds_and_window() {
    let valid = ComcatQuery {
        west: 36.0,
        south: 36.5,
        east: 38.5,
        north: 38.0,
        start: utc("2023-01-01T00:00:00Z"),
        end: utc("2023-02-01T00:00:00Z"),
        min_magnitude: 5.5,
    };
    let cases = [
        ComcatQuery {
            west: 39.0,
            ..valid.clone()
        },
        ComcatQuery {
            south: 38.5,
            ..valid.clone()
        },
        ComcatQuery {
            north: 91.0,
            ..valid.clone()
        },
        ComcatQuery {
            end: valid.start,
            ..valid.clone()
        },
        ComcatQuery {
            min_magnitude: f64::NAN,
            ..valid.clone()
        },
    ];
    for query in cases {
        assert!(
            matches!(query.url(), Err(EarthquakeCatalogError::InvalidQuery(_))),
            "{query:?}"
        );
    }
}

#[test]
fn parses_comcat_geojson_features() {
    let events = parse_comcat_geojson(&catalog()).unwrap();
    assert_eq!(events.len(), 9);
    assert_eq!(
        events[0],
        Earthquake {
            id: "before_acquisition_same_day".into(),
            time: utc("2023-02-06T01:17:00Z"),
            magnitude: Some(7.8),
            longitude: 37.0,
            latitude: 37.2,
            depth_km: 10.0,
        }
    );
    let no_magnitude = events.iter().find(|e| e.id == "no_magnitude").unwrap();
    assert_eq!(no_magnitude.magnitude, None);
}

#[test]
fn parse_rejects_malformed_catalogs() {
    assert!(matches!(
        parse_comcat_geojson("not json"),
        Err(EarthquakeCatalogError::Json(_))
    ));
    let missing_time = r#"{"type":"FeatureCollection","features":[
        {"type":"Feature","id":"x","properties":{"mag":6.0},
         "geometry":{"type":"Point","coordinates":[1.0,2.0,3.0]}}]}"#;
    assert_eq!(
        parse_comcat_geojson(missing_time),
        Err(EarthquakeCatalogError::MissingField {
            index: 0,
            field: "properties.time"
        })
    );
}

#[test]
fn selects_one_identifiable_step_per_inter_acquisition_gap() {
    let events = parse_comcat_geojson(&catalog()).unwrap();
    let steps = earthquake_step_dates(&events, &acquisitions(), &selection()).unwrap();

    let summary: Vec<(NaiveDate, Vec<&str>, f64)> = steps
        .iter()
        .map(|step| {
            (
                step.date,
                step.event_ids.iter().map(String::as_str).collect(),
                step.max_magnitude,
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            (
                date("2023-02-05"),
                vec!["before_acquisition_same_day", "same_gap_smaller"],
                7.8
            ),
            (date("2023-03-03"), vec!["after_acquisition_same_day"], 6.0),
            (date("2023-03-20"), vec!["interior_day"], 5.6),
        ]
    );
    let config: Vec<String> = steps.iter().map(|step| step.config_date()).collect();
    assert_eq!(config, ["2023-02-05", "2023-03-03", "2023-03-20"]);
}

#[test]
fn rejects_unsorted_acquisitions_and_gaps_without_an_interior_day() {
    let events = parse_comcat_geojson(&catalog()).unwrap();
    let mut unsorted = acquisitions();
    unsorted.swap(2, 3);
    assert_eq!(
        earthquake_step_dates(&events, &unsorted, &selection()),
        Err(EarthquakeCatalogError::UnsortedAcquisitions)
    );

    // A selected event between acquisitions on consecutive days: no calendar
    // date lies strictly between them, so no step date is unambiguous.
    let short = vec![
        utc("2023-03-20T14:00:00Z"),
        utc("2023-03-21T14:00:00Z"),
        utc("2023-04-02T14:00:00Z"),
    ];
    let event = vec![Earthquake {
        id: "short_gap".into(),
        time: utc("2023-03-21T02:00:00Z"),
        magnitude: Some(6.0),
        longitude: 0.0,
        latitude: 0.0,
        depth_km: 10.0,
    }];
    assert_eq!(
        earthquake_step_dates(&event, &short, &selection()),
        Err(EarthquakeCatalogError::GapTooShort {
            event_id: "short_gap".into()
        })
    );
}

/// Decimal days from acquisition 0, exactly as the workflow's
/// `dates::acquisition_days` computes them from acquisition UTC.
fn acquisition_days(acquisitions: &[DateTime<Utc>]) -> Vec<f64> {
    acquisitions
        .iter()
        .map(|t| (*t - acquisitions[0]).num_milliseconds() as f64 / 86_400_000.0)
        .collect()
}

/// Step epochs in days from acquisition 0's calendar date, exactly as the
/// workflow's `velocity_model` resolves `velocity_step_dates`.
fn step_days(acquisitions: &[DateTime<Utc>], dates: &[String]) -> Vec<f64> {
    let anchor = acquisitions[0].date_naive();
    dates
        .iter()
        .map(|raw| (date(raw) - anchor).num_days() as f64)
        .collect()
}

fn fit(acquisitions: &[DateTime<Utc>], values: &[f64], dates: &[String]) -> (f64, Vec<f64>) {
    let days = acquisition_days(acquisitions);
    let series = Array3::from_shape_vec((values.len(), 1, 1), values.to_vec()).unwrap();
    let model = VelocityModel {
        seasonal: false,
        step_days: step_days(acquisitions, dates),
        relaxation: Vec::new(),
        dem_error_sensitivity: Vec::new(),
    };
    let out = estimate_velocity_with_model(&days, series.view(), None, &model);
    let steps = out.step_magnitude.iter().map(|m| m[(0, 0)]).collect();
    (out.velocity[(0, 0)], steps)
}

/// Sum of every true step whose event precedes acquisition `t`.
fn offset_after(t: &DateTime<Utc>, truth: &[(DateTime<Utc>, f64)]) -> f64 {
    truth
        .iter()
        .filter(|(event, _)| t > event)
        .map(|(_, magnitude)| magnitude)
        .sum()
}

#[test]
fn selected_dates_recover_coseismic_steps_in_the_joint_fit() {
    let acquisitions = acquisitions();
    let events = parse_comcat_geojson(&catalog()).unwrap();
    let steps = earthquake_step_dates(&events, &acquisitions, &selection()).unwrap();
    let dates: Vec<String> = steps.iter().map(|step| step.config_date()).collect();

    // Truth: each step applies to every acquisition after its event instant.
    let rate_per_year = 12.0;
    let truth = [
        (utc("2023-02-06T01:17:00Z"), -35.0),
        (utc("2023-03-02T20:00:00Z"), 8.0),
        (utc("2023-03-20T00:00:00Z"), -4.0),
    ];
    let days = acquisition_days(&acquisitions);
    let values: Vec<f64> = acquisitions
        .iter()
        .zip(&days)
        .map(|(t, &day)| rate_per_year * day / 365.25 + offset_after(t, &truth))
        .collect();

    let (rate, magnitudes) = fit(&acquisitions, &values, &dates);
    assert!((rate - rate_per_year).abs() < 1e-8, "rate {rate}");
    for ((_, expected), got) in truth.iter().zip(&magnitudes) {
        assert!((got - expected).abs() < 1e-8, "step {got} vs {expected}");
    }

    // The naive event calendar date for the before-acquisition event
    // (2023-02-06) is that acquisition's own day: its -1 s orbit jitter puts it
    // just before the step epoch, so the first post-event acquisition is fitted
    // as pre-event and the fit no longer reproduces the truth.
    let naive = vec![
        "2023-02-06".to_string(),
        "2023-03-02".to_string(),
        "2023-03-20".to_string(),
    ];
    let (naive_rate, naive_magnitudes) = fit(&acquisitions, &values, &naive);
    let naive_error = naive_magnitudes
        .iter()
        .zip(&truth)
        .map(|(got, (_, expected))| (got - expected).abs())
        .fold((naive_rate - rate_per_year).abs(), f64::max);
    assert!(
        naive_error > 1.0,
        "naive event dates should misplace a step; error {naive_error}"
    );
}

#[test]
fn every_selected_date_is_strictly_inside_its_gap() {
    let acquisitions = acquisitions();
    let events = parse_comcat_geojson(&catalog()).unwrap();
    let steps = earthquake_step_dates(&events, &acquisitions, &selection()).unwrap();
    for step in &steps {
        let after = acquisitions
            .iter()
            .position(|t| t.date_naive() > step.date)
            .unwrap();
        assert!(acquisitions[after - 1].date_naive() < step.date, "{step:?}");
    }
}

//! Earthquake step dates from a USGS ComCat catalog (issue #268).
//!
//! [`velocity_model`](crate::velocity_model) fits a Heaviside step at each
//! configured `timeseries_options.velocity_step_dates` epoch but never finds
//! one. This module sources those epochs from the USGS ComCat earthquake
//! catalog, as LiCSBAS v1.16+ does through its `comcat` extra: build the FDSN
//! event query for the AOI and acquisition window ([`ComcatQuery::url`]), parse
//! the GeoJSON response ([`parse_comcat_geojson`]), and keep the events that
//! can bias the rate ([`earthquake_step_dates`]). The HTTP fetch is the
//! caller's; nothing here touches the network.
//!
//! A step's column in the fit is `H(t − t_step)` sampled at the acquisitions
//! (`t >= t_step` is post-step), so its date matters only through the
//! inter-acquisition gap it falls in. Each selected event therefore maps to
//! the gap between the last acquisition before it and the first at or after
//! it, events sharing a gap collapse into one step (two would be identical
//! columns), and an event outside the acquisition span is dropped (its column
//! is constant, collinear with the intercept or zero). The emitted date is the
//! event's UTC calendar date clamped strictly inside the gap: the workflow
//! resolves dates to whole days from acquisition 0's calendar date while
//! acquisition times carry seconds of orbit jitter, so a date equal to an
//! acquisition's day can fall on either side of it.
//!
//! Library API only: no config field or workflow stage calls it, and the
//! spatial filter is the query's bounding box, so a catalog supplied from
//! elsewhere must already be restricted to the AOI.

use chrono::{DateTime, Days, NaiveDate, Utc};
use serde_json::Value;

/// ComCat's FDSN event web service.
pub const COMCAT_EVENT_QUERY_URL: &str = "https://earthquake.usgs.gov/fdsnws/event/1/query";

/// Why a catalog query, parse, or step selection failed.
#[derive(Debug, Clone, PartialEq)]
pub enum EarthquakeCatalogError {
    /// The query's bounds, window, or magnitude are not a valid request.
    InvalidQuery(String),
    /// The response is not JSON or not a GeoJSON `FeatureCollection`.
    Json(String),
    /// Feature `index` lacks a required field (dotted path).
    MissingField {
        /// Position of the feature in `features`.
        index: usize,
        /// Dotted path of the missing or mistyped field.
        field: &'static str,
    },
    /// Acquisition times are not strictly increasing.
    UnsortedAcquisitions,
    /// A selected event's gap spans fewer than two calendar days, so no date
    /// lies strictly between its bounding acquisitions.
    GapTooShort {
        /// ComCat id of the event.
        event_id: String,
    },
}

impl std::fmt::Display for EarthquakeCatalogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidQuery(reason) => write!(f, "invalid ComCat query: {reason}"),
            Self::Json(reason) => write!(f, "ComCat response is not GeoJSON: {reason}"),
            Self::MissingField { index, field } => {
                write!(f, "ComCat feature {index} has no valid {field}")
            }
            Self::UnsortedAcquisitions => {
                write!(f, "acquisition times must be strictly increasing")
            }
            Self::GapTooShort { event_id } => write!(
                f,
                "earthquake {event_id} falls between acquisitions less than two days apart"
            ),
        }
    }
}

impl std::error::Error for EarthquakeCatalogError {}

/// An FDSN event query for the AOI bounding box (degrees, WGS84) and the
/// acquisition window, restricted to earthquakes of at least `min_magnitude`.
#[derive(Debug, Clone, PartialEq)]
pub struct ComcatQuery {
    /// Western longitude bound.
    pub west: f64,
    /// Southern latitude bound.
    pub south: f64,
    /// Eastern longitude bound; must exceed `west` (no antimeridian wrap).
    pub east: f64,
    /// Northern latitude bound.
    pub north: f64,
    /// Window start (first acquisition).
    pub start: DateTime<Utc>,
    /// Window end (last acquisition).
    pub end: DateTime<Utc>,
    /// Minimum catalog magnitude.
    pub min_magnitude: f64,
}

impl ComcatQuery {
    /// The GeoJSON query URL, events in time order.
    ///
    /// # Errors
    /// [`EarthquakeCatalogError::InvalidQuery`] for non-finite or inverted
    /// bounds, latitudes outside ±90°, an empty window, or a non-finite
    /// magnitude.
    pub fn url(&self) -> Result<String, EarthquakeCatalogError> {
        self.validate()?;
        let time = |t: &DateTime<Utc>| t.format("%Y-%m-%dT%H:%M:%S").to_string();
        Ok(format!(
            "{COMCAT_EVENT_QUERY_URL}?format=geojson&eventtype=earthquake&orderby=time-asc\
             &starttime={}&endtime={}&minlatitude={}&maxlatitude={}&minlongitude={}\
             &maxlongitude={}&minmagnitude={}",
            time(&self.start),
            time(&self.end),
            self.south,
            self.north,
            self.west,
            self.east,
            self.min_magnitude
        ))
    }

    fn validate(&self) -> Result<(), EarthquakeCatalogError> {
        let invalid = |reason: &str| Err(EarthquakeCatalogError::InvalidQuery(reason.into()));
        let values = [
            self.west,
            self.south,
            self.east,
            self.north,
            self.min_magnitude,
        ];
        if !values.iter().all(|v| v.is_finite()) {
            return invalid("bounds and magnitude must be finite");
        }
        if self.west >= self.east || self.south >= self.north {
            return invalid("bounds must satisfy west < east and south < north");
        }
        if self.south < -90.0 || self.north > 90.0 {
            return invalid("latitudes must lie within [-90, 90]");
        }
        if self.start >= self.end {
            return invalid("start must precede end");
        }
        Ok(())
    }
}

/// One catalog event.
#[derive(Debug, Clone, PartialEq)]
pub struct Earthquake {
    /// ComCat event id.
    pub id: String,
    /// Origin time.
    pub time: DateTime<Utc>,
    /// Preferred magnitude; ComCat publishes `null` for some events.
    pub magnitude: Option<f64>,
    /// Epicentre longitude, degrees.
    pub longitude: f64,
    /// Epicentre latitude, degrees.
    pub latitude: f64,
    /// Hypocentre depth, km.
    pub depth_km: f64,
}

/// Parse a ComCat GeoJSON `FeatureCollection` into events, in catalog order.
///
/// # Errors
/// [`EarthquakeCatalogError::Json`] when the text is not JSON or has no
/// `features` array, [`EarthquakeCatalogError::MissingField`] when a feature
/// lacks its id, origin time, or three-element coordinates.
pub fn parse_comcat_geojson(text: &str) -> Result<Vec<Earthquake>, EarthquakeCatalogError> {
    let root: Value =
        serde_json::from_str(text).map_err(|e| EarthquakeCatalogError::Json(e.to_string()))?;
    let features = root
        .get("features")
        .and_then(Value::as_array)
        .ok_or_else(|| EarthquakeCatalogError::Json("no features array".into()))?;
    features
        .iter()
        .enumerate()
        .map(|(index, feature)| parse_feature(index, feature))
        .collect()
}

fn parse_feature(index: usize, feature: &Value) -> Result<Earthquake, EarthquakeCatalogError> {
    let missing = |field| EarthquakeCatalogError::MissingField { index, field };
    let id = feature
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| missing("id"))?;
    let properties = feature
        .get("properties")
        .ok_or_else(|| missing("properties"))?;
    let time = properties
        .get("time")
        .and_then(Value::as_i64)
        .and_then(DateTime::from_timestamp_millis)
        .ok_or_else(|| missing("properties.time"))?;
    let coordinates: Vec<f64> = feature
        .pointer("/geometry/coordinates")
        .and_then(Value::as_array)
        .map(|values| values.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    let [longitude, latitude, depth_km] = coordinates[..] else {
        return Err(missing("geometry.coordinates"));
    };
    Ok(Earthquake {
        id: id.to_string(),
        time,
        magnitude: properties.get("mag").and_then(Value::as_f64),
        longitude,
        latitude,
        depth_km,
    })
}

/// Which catalog events are large and shallow enough to warrant a step term.
/// Both thresholds are the caller's: detectability depends on mechanism,
/// wavelength, and the deformation the AOI can resolve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepSelection {
    /// Events below this magnitude (or without one) are ignored.
    pub min_magnitude: f64,
    /// Events deeper than this hypocentral depth, km, are ignored.
    pub max_depth_km: f64,
}

/// One step term: the date to configure and the events it stands for.
#[derive(Debug, Clone, PartialEq)]
pub struct EarthquakeStep {
    /// Step date, strictly between the bounding acquisitions' calendar dates.
    pub date: NaiveDate,
    /// ComCat ids of every selected event in this inter-acquisition gap, in
    /// time order.
    pub event_ids: Vec<String>,
    /// Largest magnitude among those events.
    pub max_magnitude: f64,
}

impl EarthquakeStep {
    /// The date as a `timeseries_options.velocity_step_dates` entry.
    #[must_use]
    pub fn config_date(&self) -> String {
        self.date.format("%Y-%m-%d").to_string()
    }
}

/// One step per inter-acquisition gap holding a selected event, in time order.
///
/// An event is selected when its magnitude is at least
/// `selection.min_magnitude`, its depth at most `selection.max_depth_km`, and
/// it falls after the first acquisition and at or before the last. The step's
/// date is the largest event's UTC date clamped strictly inside its gap.
///
/// # Errors
/// [`EarthquakeCatalogError::UnsortedAcquisitions`] when `acquisitions` is not
/// strictly increasing, [`EarthquakeCatalogError::GapTooShort`] when a selected
/// event's bounding acquisitions are under two calendar days apart.
pub fn earthquake_step_dates(
    events: &[Earthquake],
    acquisitions: &[DateTime<Utc>],
    selection: &StepSelection,
) -> Result<Vec<EarthquakeStep>, EarthquakeCatalogError> {
    if acquisitions.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(EarthquakeCatalogError::UnsortedAcquisitions);
    }
    let mut selected: Vec<(usize, &Earthquake, f64)> = events
        .iter()
        .filter_map(|event| select(event, acquisitions, selection))
        .collect();
    selected.sort_by_key(|(gap, event, _)| (*gap, event.time));
    selected
        .chunk_by(|a, b| a.0 == b.0)
        .map(|group| gap_step(group, acquisitions))
        .collect()
}

/// `(gap, event, magnitude)` for a selected event, `gap` indexing its first
/// post-event acquisition; `None` when the event fails the selection or falls
/// outside the acquisition span.
fn select<'a>(
    event: &'a Earthquake,
    acquisitions: &[DateTime<Utc>],
    selection: &StepSelection,
) -> Option<(usize, &'a Earthquake, f64)> {
    if event.depth_km > selection.max_depth_km {
        return None;
    }
    let magnitude = event.magnitude.filter(|m| *m >= selection.min_magnitude)?;
    let gap = acquisitions.partition_point(|t| *t < event.time);
    (1..acquisitions.len())
        .contains(&gap)
        .then_some((gap, event, magnitude))
}

/// The step for one non-empty gap's events; `gap` indexes its first post-event acquisition.
fn gap_step(
    group: &[(usize, &Earthquake, f64)],
    acquisitions: &[DateTime<Utc>],
) -> Result<EarthquakeStep, EarthquakeCatalogError> {
    // `chunk_by` never yields an empty group; ties keep the earliest event.
    let (gap, largest, max_magnitude) =
        group.iter().copied().fold(
            group[0],
            |best, next| if next.2 > best.2 { next } else { best },
        );
    let too_short = || EarthquakeCatalogError::GapTooShort {
        event_id: largest.id.clone(),
    };
    let first_inside = acquisitions[gap - 1]
        .date_naive()
        .checked_add_days(Days::new(1))
        .ok_or_else(too_short)?;
    let last_inside = acquisitions[gap]
        .date_naive()
        .checked_sub_days(Days::new(1))
        .ok_or_else(too_short)?;
    if first_inside > last_inside {
        return Err(too_short());
    }
    Ok(EarthquakeStep {
        date: largest.time.date_naive().clamp(first_inside, last_inside),
        event_ids: group.iter().map(|(_, event, _)| event.id.clone()).collect(),
        max_magnitude,
    })
}

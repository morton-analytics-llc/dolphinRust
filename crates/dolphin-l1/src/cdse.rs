//! Copernicus Data Space Ecosystem (CDSE): Sentinel-1 bursts and orbit files.
//!
//! - **Auth:** OIDC password grant against the CDSE realm with the public
//!   `cdse-public` client, minted once per run and refreshed before expiry
//!   (measured 2026-11-21: access token 1800 s, refresh token 3600 s).
//! - **Bursts:** the OData `Bursts` catalogue (no auth) returns one record per
//!   IW burst; `POST Bursts({Id})/$value` with the Bearer token answers 301 to
//!   the burst service, which must be POSTed again with the token re-attached.
//!   The body is a zip holding a one-burst SAFE (manifest, annotation,
//!   calibration, noise, measurement TIFF).
//! - **Orbits:** `AUX_POEORB` (precise) from the same catalogue, falling back to
//!   `AUX_RESORB` (restituted) when no precise file covers the window yet.
//!
//! Credentials come from `CDSE_USERNAME` / `CDSE_PASSWORD`; they are sent only
//! to the CDSE identity endpoint and never logged.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use reqwest::blocking::{Client, RequestBuilder, Response};
use reqwest::header::{AUTHORIZATION, LOCATION};
use reqwest::redirect::Policy;
use serde::Deserialize;

use crate::error::{L1Error, Result};

const TOKEN_URL: &str =
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token";
const CATALOGUE_URL: &str = "https://catalogue.dataspace.copernicus.eu/odata/v1";
const ZIPPER_URL: &str = "https://zipper.dataspace.copernicus.eu/odata/v1";
/// Refresh the access token this long before it expires.
const TOKEN_MARGIN: Duration = Duration::from_secs(120);
/// Attempts per request (transient 429/5xx answers and dropped connections
/// are retried with linear backoff).
const ATTEMPTS: u32 = 4;
/// Backoff step between attempts.
const RETRY_STEP: Duration = Duration::from_secs(10);
/// Hosts under this domain receive the Bearer token; nothing else does.
const CDSE_DOMAIN: &str = "dataspace.copernicus.eu";
/// Redirect hops followed by hand (so the Bearer token survives each hop).
const MAX_REDIRECTS: usize = 5;

/// Sentinel-1 IW sub-swath.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Swath {
    /// IW1 (near range).
    Iw1,
    /// IW2.
    Iw2,
    /// IW3 (far range).
    Iw3,
}

impl Swath {
    /// `"IW1"`, `"IW2"` or `"IW3"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Swath::Iw1 => "IW1",
            Swath::Iw2 => "IW2",
            Swath::Iw3 => "IW3",
        }
    }

    /// Parse `IW1`..`IW3` (case-insensitive).
    pub fn parse(text: &str) -> Result<Self> {
        match text.to_ascii_uppercase().as_str() {
            "IW1" => Ok(Swath::Iw1),
            "IW2" => Ok(Swath::Iw2),
            "IW3" => Ok(Swath::Iw3),
            other => Err(L1Error::Product(format!("unknown IW swath {other:?}"))),
        }
    }
}

/// An OPERA/ESA burst identifier: relative orbit, burst number, sub-swath.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BurstId {
    /// Relative orbit (track) number, 1..=175.
    pub relative_orbit: u32,
    /// ESA burst number along the track.
    pub burst: u32,
    /// IW sub-swath.
    pub swath: Swath,
}

impl BurstId {
    /// Parse `T100-213486-IW2`, `t100_213486_iw2` or `100_213486_IW2`.
    pub fn parse(text: &str) -> Result<Self> {
        let cleaned = text.trim().trim_start_matches(['T', 't']).replace('-', "_");
        let parts: Vec<&str> = cleaned.split('_').collect();
        let bad = || L1Error::Product(format!("burst id {text:?} is not T<track>-<burst>-IW<n>"));
        let [track, burst, swath] = parts.as_slice() else {
            return Err(bad());
        };
        Ok(Self {
            relative_orbit: track.parse().map_err(|_| bad())?,
            burst: burst.parse().map_err(|_| bad())?,
            swath: Swath::parse(swath)?,
        })
    }

    /// OPERA form, `t100_213486_iw2`.
    pub fn opera(&self) -> String {
        format!(
            "t{:03}_{:06}_{}",
            self.relative_orbit,
            self.burst,
            self.swath.as_str().to_ascii_lowercase()
        )
    }

    /// The next burst along track in the same sub-swath (burst numbers grow
    /// with azimuth time).
    pub fn next(&self) -> Self {
        Self {
            burst: self.burst + 1,
            ..*self
        }
    }
}

/// One burst record from the CDSE `Bursts` catalogue.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct BurstRecord {
    /// CDSE burst UUID (the download key).
    pub id: String,
    /// Burst name, e.g. `S1A-SLC-20230110T133459-213486-IW2-VV-367066`.
    pub name: String,
    /// Parent SAFE name.
    pub parent_product_name: String,
    /// Parent SAFE product UUID.
    pub parent_product_id: String,
    /// When CDSE received the parent product (set by [`CdseClient::search_bursts`]
    /// only to choose between duplicates from reprocessed parents).
    #[serde(skip)]
    pub parent_origin: Option<DateTime<Utc>>,
    /// Burst number along the track.
    pub burst_id: u32,
    /// Relative orbit.
    pub relative_orbit_number: u32,
    /// `IW1`..`IW3`.
    pub swath_identifier: String,
    /// Polarisation, e.g. `VV`.
    pub polarisation_channels: String,
    /// Azimuth time of the first line of the burst.
    pub azimuth_time: DateTime<Utc>,
    /// Byte offset of the burst inside the parent measurement TIFF.
    pub byte_offset: u64,
    /// `ASCENDING` / `DESCENDING`.
    pub orbit_direction: String,
}

impl BurstRecord {
    /// Mission, e.g. `S1C`, from the parent SAFE name. The burst `Name` is not
    /// used: CDSE writes it as `S1A-SLC-...` for S1C bursts too (#238).
    pub fn mission(&self) -> &str {
        self.parent_product_name
            .split('_')
            .next()
            .unwrap_or_default()
    }
}

/// An orbit file record from the CDSE catalogue.
#[derive(Debug, Clone)]
pub struct OrbitRecord {
    /// CDSE product UUID.
    pub id: String,
    /// File name, e.g. `S1A_OPER_AUX_POEORB_OPOD_..._V..._....EOF`.
    pub name: String,
    /// Validity start.
    pub valid_start: DateTime<Utc>,
    /// Validity stop.
    pub valid_stop: DateTime<Utc>,
}

impl OrbitRecord {
    /// `true` for a precise (POEORB) orbit, `false` for restituted (RESORB).
    pub fn is_precise(&self) -> bool {
        self.name.contains("POEORB")
    }
}

/// Burst search: one burst id and polarisation over a date window.
#[derive(Debug, Clone)]
pub struct BurstQuery {
    /// Burst to find.
    pub burst_id: BurstId,
    /// Polarisation, e.g. `VV`.
    pub polarization: String,
    /// Window start (inclusive).
    pub start: DateTime<Utc>,
    /// Window end (exclusive).
    pub end: DateTime<Utc>,
}

#[derive(Deserialize)]
struct ODataPage<T> {
    value: Vec<T>,
    #[serde(rename = "@odata.nextLink")]
    next_link: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ProductRow {
    id: String,
    name: String,
    content_date: ContentDate,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ContentDate {
    start: DateTime<Utc>,
    end: DateTime<Utc>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ParentRow {
    origin_date: Option<DateTime<Utc>>,
    publication_date: Option<DateTime<Utc>>,
}

#[derive(Deserialize)]
struct NodeListing {
    result: Vec<NodeRow>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct NodeRow {
    name: String,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    expires_in: u64,
    refresh_token: Option<String>,
    refresh_expires_in: Option<u64>,
}

struct Token {
    access: String,
    expires_at: Instant,
    refresh: Option<(String, Instant)>,
}

/// CDSE client: catalogue search plus authenticated burst and orbit download.
pub struct CdseClient {
    http: Client,
    username: String,
    password: String,
    token: Option<Token>,
    retry_step: Duration,
}

impl CdseClient {
    /// Build a client from `CDSE_USERNAME` / `CDSE_PASSWORD`.
    pub fn from_env() -> Result<Self> {
        let username = std::env::var("CDSE_USERNAME")
            .map_err(|_| L1Error::MissingCredential("CDSE_USERNAME"))?;
        let password = std::env::var("CDSE_PASSWORD")
            .map_err(|_| L1Error::MissingCredential("CDSE_PASSWORD"))?;
        let http = Client::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(900))
            .connect_timeout(Duration::from_secs(30))
            .build()?;
        Ok(Self {
            http,
            username,
            password,
            token: None,
            retry_step: RETRY_STEP,
        })
    }

    /// Every burst matching `query`, oldest first.
    pub fn search_bursts(&self, query: &BurstQuery) -> Result<Vec<BurstRecord>> {
        let filter = format!(
            "BurstId eq {} and SwathIdentifier eq '{}' and RelativeOrbitNumber eq {} \
             and PolarisationChannels eq '{}' and ContentDate/Start ge {} and ContentDate/Start lt {}",
            query.burst_id.burst,
            query.burst_id.swath.as_str(),
            query.burst_id.relative_orbit,
            query.polarization,
            odata_time(query.start),
            odata_time(query.end),
        );
        let records: Vec<BurstRecord> = self.paged(
            &format!("{CATALOGUE_URL}/Bursts"),
            &[
                ("$filter", filter.as_str()),
                ("$orderby", "ContentDate/Start asc"),
                ("$top", "1000"),
            ],
        )?;
        self.newest_processing(records)
    }

    /// Collapse bursts listed more than once (the same acquisition in a
    /// reprocessed parent) to the one from the most recently received parent;
    /// ties go to the later parent name.
    fn newest_processing(&self, records: Vec<BurstRecord>) -> Result<Vec<BurstRecord>> {
        let mut groups: Vec<Vec<BurstRecord>> = Vec::new();
        for record in records {
            match groups.last_mut() {
                Some(group) if same_acquisition(&group[0], &record) => group.push(record),
                _ => groups.push(vec![record]),
            }
        }
        groups
            .into_iter()
            .map(|mut group| {
                if group.len() > 1 {
                    for record in &mut group {
                        record.parent_origin = Some(self.parent_origin(&record.parent_product_id)?);
                    }
                }
                Ok(pick_newest(group))
            })
            .collect()
    }

    fn parent_origin(&self, id: &str) -> Result<DateTime<Utc>> {
        let url = format!("{CATALOGUE_URL}/Products({id})");
        let row: ParentRow = self
            .with_retry(|| Ok(checked(self.http.get(&url).send()?, "CDSE catalogue")?.json()?))?;
        row.origin_date.or(row.publication_date).ok_or_else(|| {
            L1Error::Product(format!("parent {id} has no origin or publication date"))
        })
    }

    /// The best orbit file covering `[start, stop]` for `mission` (`S1A`, `S1B`,
    /// `S1C`): precise when available, otherwise restituted.
    pub fn search_orbit(
        &self,
        mission: &str,
        start: DateTime<Utc>,
        stop: DateTime<Utc>,
    ) -> Result<OrbitRecord> {
        for kind in ["AUX_POEORB", "AUX_RESORB"] {
            let filter = format!(
                "Collection/Name eq 'SENTINEL-1' and startswith(Name,'{mission}_OPER_{kind}') \
                 and ContentDate/Start lt {} and ContentDate/End gt {}",
                odata_time(start),
                odata_time(stop),
            );
            let rows: Vec<ProductRow> = self.paged(
                &format!("{CATALOGUE_URL}/Products"),
                &[
                    ("$filter", filter.as_str()),
                    ("$orderby", "ContentDate/Start desc"),
                    ("$top", "20"),
                ],
            )?;
            // The newest production of a validity window wins (names sort by
            // production time after the mission/type prefix).
            let best = rows.into_iter().max_by(|a, b| a.name.cmp(&b.name));
            if let Some(row) = best {
                return Ok(OrbitRecord {
                    id: row.id,
                    name: row.name,
                    valid_start: row.content_date.start,
                    valid_stop: row.content_date.end,
                });
            }
        }
        Err(L1Error::NotFound(format!(
            "no {mission} POEORB or RESORB covering {start} .. {stop}"
        )))
    }

    /// Download one burst and unpack its one-burst SAFE under `dest_dir`.
    /// Returns the `.SAFE` directory. An existing unpacked burst is reused.
    ///
    /// The zip is unpacked into a sibling `.unpacking` directory that is
    /// renamed into place, and the zip is removed only after that rename. A
    /// zip still on disk therefore means the unpack was never confirmed: the
    /// directory beside it is discarded and the (complete) zip unpacked again.
    pub fn download_burst(&mut self, record: &BurstRecord, dest_dir: &Path) -> Result<PathBuf> {
        let unpack_dir = dest_dir.join(&record.name);
        let zip_path = dest_dir.join(format!("{}.zip", record.name));
        if !zip_path.is_file() {
            if let Some(safe) = find_safe_dir(&unpack_dir)? {
                return Ok(safe);
            }
            std::fs::create_dir_all(dest_dir)?;
            let url = format!("{CATALOGUE_URL}/Bursts({})/$value", record.id);
            self.download_authorized(&url, Method::Post, &zip_path)?;
        }
        unpack_into_place(&zip_path, &unpack_dir)?;
        std::fs::remove_file(&zip_path)?;
        find_safe_dir(&unpack_dir)?
            .ok_or_else(|| L1Error::Product(format!("{} unpacked without a .SAFE", record.name)))
    }

    /// Download the parent product's IW2 annotation for `record`'s
    /// polarisation into `dest_dir` and return its path.
    ///
    /// The bistatic-delay correction is referenced to the IW2 mid-swath range,
    /// which a one-burst IW1 or IW3 SAFE does not carry. The single annotation
    /// file comes from the parent product's node tree, not the whole product.
    pub fn download_iw2_annotation(
        &mut self,
        record: &BurstRecord,
        dest_dir: &Path,
    ) -> Result<PathBuf> {
        let dest = dest_dir.join(format!(
            "{}-iw2-{}.xml",
            record.parent_product_name.trim_end_matches(".SAFE"),
            record.polarisation_channels.to_ascii_lowercase()
        ));
        if dest.is_file() {
            return Ok(dest);
        }
        std::fs::create_dir_all(dest_dir)?;
        let folder = format!(
            "{ZIPPER_URL}/Products({})/Nodes({})/Nodes(annotation)/Nodes",
            record.parent_product_id, record.parent_product_name
        );
        let listing: NodeListing =
            self.with_retry(|| Ok(checked(self.http.get(&folder).send()?, "CDSE nodes")?.json()?))?;
        let wanted = format!(
            "-iw2-slc-{}-",
            record.polarisation_channels.to_ascii_lowercase()
        );
        let name = listing
            .result
            .into_iter()
            .map(|n| n.name)
            .find(|n| n.contains(&wanted) && n.ends_with(".xml"))
            .ok_or_else(|| {
                L1Error::NotFound(format!(
                    "{wanted} annotation in {}",
                    record.parent_product_name
                ))
            })?;
        let url = format!("{}({name})/$value", folder);
        self.download_authorized(&url, Method::Get, &dest)?;
        Ok(dest)
    }

    /// Download an orbit file into `dest_dir`; returns the `.EOF` path.
    pub fn download_orbit(&mut self, record: &OrbitRecord, dest_dir: &Path) -> Result<PathBuf> {
        let eof_name = record.name.trim_end_matches(".zip");
        let eof_path = dest_dir.join(eof_name);
        if eof_path.is_file() {
            return Ok(eof_path);
        }
        std::fs::create_dir_all(dest_dir)?;
        let part = dest_dir.join(format!("{eof_name}.part"));
        let url = format!("{ZIPPER_URL}/Products({})/$value", record.id);
        self.download_authorized(&url, Method::Get, &part)?;
        if is_zip(&part)? {
            extract_member_with_suffix(&part, ".EOF", &eof_path)?;
            std::fs::remove_file(&part)?;
        } else {
            std::fs::rename(&part, &eof_path)?;
        }
        Ok(eof_path)
    }

    /// Every row of an OData listing, following `@odata.nextLink`; each page
    /// request is retried on transient failures.
    fn paged<T: for<'de> Deserialize<'de>>(
        &self,
        url: &str,
        query: &[(&str, &str)],
    ) -> Result<Vec<T>> {
        let fetch = |request: &dyn Fn() -> RequestBuilder| -> Result<ODataPage<T>> {
            self.with_retry(|| Ok(checked(request().send()?, "CDSE catalogue")?.json()?))
        };
        let mut out = Vec::new();
        let mut page = fetch(&|| self.http.get(url).query(query))?;
        loop {
            out.append(&mut page.value);
            let Some(next) = page.next_link.take() else {
                return Ok(out);
            };
            page = fetch(&|| self.http.get(&next))?;
        }
    }

    /// Run `call` up to [`ATTEMPTS`] times while it fails transiently.
    fn with_retry<T>(&self, mut call: impl FnMut() -> Result<T>) -> Result<T> {
        let mut attempt = 1;
        loop {
            match call() {
                Err(error) if is_transient(&error) && attempt < ATTEMPTS => {
                    tracing::warn!(%error, attempt, "CDSE transient failure; retrying");
                    std::thread::sleep(self.retry_step * attempt);
                    attempt += 1;
                }
                other => return other,
            }
        }
    }

    fn access_token(&mut self) -> Result<String> {
        let now = Instant::now();
        if let Some(token) = self
            .token
            .as_ref()
            .filter(|t| t.expires_at > now + TOKEN_MARGIN)
        {
            return Ok(token.access.clone());
        }
        let refresh = self
            .token
            .as_ref()
            .and_then(|t| t.refresh.clone())
            .filter(|(_, until)| *until > now + TOKEN_MARGIN);
        let refreshed = match refresh {
            Some((refresh_token, _)) => {
                let grant = [
                    ("client_id", "cdse-public"),
                    ("grant_type", "refresh_token"),
                    ("refresh_token", refresh_token.as_str()),
                ];
                match self.token_grant(&grant) {
                    // The server can revoke a refresh token before its stated
                    // expiry (session ended, password changed): log in again.
                    Err(L1Error::Service {
                        status: 400 | 401, ..
                    }) => {
                        tracing::info!("CDSE refresh token rejected; using the password grant");
                        None
                    }
                    other => Some(other?),
                }
            }
            None => None,
        };
        let body = match refreshed {
            Some(body) => body,
            None => self.token_grant(&[
                ("client_id", "cdse-public"),
                ("grant_type", "password"),
                ("username", self.username.as_str()),
                ("password", self.password.as_str()),
            ])?,
        };
        let issued = Instant::now();
        let token = Token {
            access: body.access_token,
            expires_at: issued + Duration::from_secs(body.expires_in),
            refresh: body
                .refresh_token
                .zip(body.refresh_expires_in)
                .map(|(t, s)| (t, issued + Duration::from_secs(s))),
        };
        let access = token.access.clone();
        self.token = Some(token);
        Ok(access)
    }

    fn token_grant(&self, form: &[(&str, &str)]) -> Result<TokenResponse> {
        self.with_retry(|| {
            Ok(checked(
                self.http.post(TOKEN_URL).form(form).send()?,
                "CDSE identity",
            )?
            .json()?)
        })
    }

    fn download_authorized(&mut self, url: &str, method: Method, dest: &Path) -> Result<()> {
        let part = dest.with_extension("download");
        let mut attempt = 1;
        loop {
            let result = self.try_download(url, method, &part);
            if result.is_err() {
                // Never leave a partial file where a later run could take it
                // for a complete one.
                let _ = std::fs::remove_file(&part);
            }
            match result {
                Ok(()) => return Ok(std::fs::rename(&part, dest)?),
                Err(error) if is_transient(&error) && attempt < ATTEMPTS => {
                    tracing::warn!(%error, attempt, "CDSE download failed; retrying");
                    std::thread::sleep(self.retry_step * attempt);
                    attempt += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// One download into `part`, following redirects by hand. The Bearer
    /// token goes only to HTTPS hosts under `dataspace.copernicus.eu`.
    fn try_download(&mut self, url: &str, method: Method, part: &Path) -> Result<()> {
        let mut current = url.to_string();
        tracing::info!(url, "CDSE download");
        for _ in 0..=MAX_REDIRECTS {
            let request = match method {
                Method::Get => self.http.get(&current),
                Method::Post => self.http.post(&current),
            };
            let request = match is_cdse_host(&current) {
                true => request.header(AUTHORIZATION, format!("Bearer {}", self.access_token()?)),
                false => request,
            };
            let response = request.send()?;
            if response.status().is_redirection() {
                current = redirect_target(&response)?;
                continue;
            }
            let mut response = checked(response, "CDSE download")?;
            let expected = response.content_length();
            let mut file = File::create(part)?;
            let written = response.copy_to(&mut file)?;
            file.flush()?;
            if let Some(expected) = expected.filter(|&e| e != written) {
                return Err(L1Error::Incomplete {
                    url: current,
                    expected,
                    written,
                });
            }
            return Ok(());
        }
        Err(L1Error::Product(format!("too many redirects from {url}")))
    }
}

#[derive(Clone, Copy)]
enum Method {
    Get,
    Post,
}

/// RFC 3339 UTC timestamp in the form the CDSE OData filter accepts.
fn odata_time(time: DateTime<Utc>) -> String {
    time.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string()
}

fn redirect_target(response: &Response) -> Result<String> {
    let location = response
        .headers()
        .get(LOCATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| L1Error::Product("redirect without a Location header".into()))?;
    let base = response.url();
    Ok(base
        .join(location)
        .map_err(crate::error::product)?
        .to_string())
}

/// Pass a 2xx response through; turn anything else into [`L1Error::Service`].
fn checked(response: Response, service: &'static str) -> Result<Response> {
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status().as_u16();
    let url = response.url().to_string();
    let body: String = response
        .text()
        .unwrap_or_default()
        .chars()
        .take(300)
        .collect();
    Err(L1Error::Service {
        service,
        status,
        url,
        body,
    })
}

fn is_transient(error: &L1Error) -> bool {
    match error {
        L1Error::Service { status, .. } => *status == 429 || *status >= 500,
        L1Error::Http(e) => e.is_timeout() || e.is_connect() || e.is_body() || e.is_decode(),
        L1Error::Incomplete { .. } => true,
        _ => false,
    }
}

/// `true` for an HTTPS URL whose host is `dataspace.copernicus.eu` or a
/// subdomain of it.
fn is_cdse_host(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|u| {
        u.scheme() == "https"
            && u.host_str().is_some_and(|h| {
                h == CDSE_DOMAIN
                    || h.strip_suffix(CDSE_DOMAIN)
                        .is_some_and(|p| p.ends_with('.'))
            })
    })
}

/// Two catalogue rows for the same burst acquisition (first-line times
/// within a second; distinct acquisitions of one burst id are days apart).
fn same_acquisition(a: &BurstRecord, b: &BurstRecord) -> bool {
    (a.azimuth_time - b.azimuth_time).num_milliseconds().abs() < 1000
}

/// The record from the most recently received parent; ties go to the
/// later parent name.
fn pick_newest(group: Vec<BurstRecord>) -> BurstRecord {
    group
        .into_iter()
        .max_by(|a, b| {
            a.parent_origin
                .cmp(&b.parent_origin)
                .then_with(|| a.parent_product_name.cmp(&b.parent_product_name))
        })
        .expect("groups are never empty")
}

fn is_zip(path: &Path) -> Result<bool> {
    let mut magic = [0u8; 2];
    let read = File::open(path)?.read(&mut magic)?;
    Ok(read == 2 && &magic == b"PK")
}

fn unzip(zip_path: &Path, dest: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(File::open(zip_path)?)?;
    std::fs::create_dir_all(dest)?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index)?;
        let Some(relative) = entry.enclosed_name() else {
            continue;
        };
        let out = dest.join(relative);
        if entry.is_dir() {
            std::fs::create_dir_all(&out)?;
            continue;
        }
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::io::copy(&mut entry, &mut File::create(&out)?)?;
    }
    Ok(())
}

/// Unpack `zip_path` into a sibling `.unpacking` directory, then rename it to
/// `dest`, replacing whatever `dest` held. A zip that fails to unpack is
/// removed so the next call downloads it again.
fn unpack_into_place(zip_path: &Path, dest: &Path) -> Result<()> {
    let mut staging = dest.as_os_str().to_owned();
    staging.push(".unpacking");
    let staging = PathBuf::from(staging);
    remove_dir_if_present(&staging)?;
    if let Err(error) = unzip(zip_path, &staging) {
        let _ = std::fs::remove_dir_all(&staging);
        let _ = std::fs::remove_file(zip_path);
        return Err(error);
    }
    remove_dir_if_present(dest)?;
    Ok(std::fs::rename(&staging, dest)?)
}

fn remove_dir_if_present(dir: &Path) -> Result<()> {
    match std::fs::remove_dir_all(dir) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(()),
    }
}

fn extract_member_with_suffix(zip_path: &Path, suffix: &str, dest: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(File::open(zip_path)?)?;
    let name = archive
        .file_names()
        .filter_map(std::result::Result::ok)
        .find(|n| n.ends_with(suffix))
        .map(|n| n.into_owned())
        .ok_or_else(|| L1Error::Product(format!("{} holds no *{suffix}", zip_path.display())))?;
    let mut entry = archive.by_name(&name)?;
    std::io::copy(&mut entry, &mut File::create(dest)?)?;
    Ok(())
}

/// The first `*.SAFE` directory under `root` (depth ≤ 2), if `root` exists.
fn find_safe_dir(root: &Path) -> Result<Option<PathBuf>> {
    if !root.is_dir() {
        return Ok(None);
    }
    if root.extension().is_some_and(|e| e == "SAFE") && root.join("manifest.safe").is_file() {
        return Ok(Some(root.to_path_buf()));
    }
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "SAFE") && path.join("manifest.safe").is_file() {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burst_id_parses_opera_and_dashed_forms() {
        let dashed = BurstId::parse("T100-213486-IW2").unwrap();
        let opera = BurstId::parse("t100_213486_iw2").unwrap();
        assert_eq!(dashed, opera);
        assert_eq!(dashed.opera(), "t100_213486_iw2");
        assert_eq!(
            BurstId::parse("034_071054_IW3").unwrap().opera(),
            "t034_071054_iw3"
        );
        assert!(BurstId::parse("T100-IW2").is_err());
    }

    #[test]
    fn bearer_goes_only_to_cdse_https_hosts() {
        assert!(is_cdse_host(
            "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
        ));
        assert!(is_cdse_host(
            "https://bursts.dataspace.copernicus.eu/v1/product/x"
        ));
        assert!(is_cdse_host("https://dataspace.copernicus.eu/"));
        assert!(!is_cdse_host("http://zipper.dataspace.copernicus.eu/x"));
        assert!(!is_cdse_host("https://evil-dataspace.copernicus.eu/x"));
        assert!(!is_cdse_host(
            "https://dataspace.copernicus.eu.example.com/x"
        ));
        assert!(!is_cdse_host("https://s3.amazonaws.com/bucket"));
    }

    /// A burst listed by an original and a reprocessed parent resolves to the
    /// parent CDSE received last; distinct dates are kept.
    #[test]
    fn duplicate_bursts_resolve_to_newest_parent() {
        let record = |time: &str, parent: &str, origin: &str| BurstRecord {
            id: parent.into(),
            name: format!("S1A-SLC-{parent}"),
            parent_product_name: parent.into(),
            parent_product_id: parent.into(),
            parent_origin: Some(origin.parse().unwrap()),
            burst_id: 71054,
            relative_orbit_number: 34,
            swath_identifier: "IW3".into(),
            polarisation_channels: "VV".into(),
            azimuth_time: time.parse().unwrap(),
            byte_offset: 0,
            orbit_direction: "ASCENDING".into(),
        };
        let a = record("2022-01-11T00:27:06.1Z", "A", "2022-01-11T09:00:00Z");
        let b = record("2022-01-11T00:27:06.1Z", "B", "2023-05-01T00:00:00Z");
        let c = record("2022-01-23T00:27:06.0Z", "C", "2022-01-23T09:00:00Z");
        assert!(same_acquisition(&a, &b));
        assert!(!same_acquisition(&a, &c));
        assert_eq!(
            pick_newest(vec![a.clone(), b.clone()]).parent_product_name,
            "B"
        );
        assert_eq!(pick_newest(vec![b, a]).parent_product_name, "B");
    }

    /// CDSE names S1C bursts `S1A-SLC-...`; the orbit mission comes from the
    /// parent SAFE (observed over Malta, MT, track 78, 2026-11-14).
    #[test]
    fn mission_comes_from_the_parent_product_not_the_burst_name() {
        let record = BurstRecord {
            id: "x".into(),
            name: "S1A-SLC-20261114T005600-165677-IW1-VV-000000".into(),
            parent_product_name:
                "S1C_IW_SLC__1SDV_20261114T005545_20261114T005612_005123_00A1B2_C3D4.SAFE".into(),
            parent_product_id: "p".into(),
            parent_origin: None,
            burst_id: 165_677,
            relative_orbit_number: 78,
            swath_identifier: "IW1".into(),
            polarisation_channels: "VV".into(),
            azimuth_time: "2026-11-14T00:56:00.317367Z".parse().unwrap(),
            byte_offset: 0,
            orbit_direction: "ASCENDING".into(),
        };
        assert_eq!(record.mission(), "S1C");
    }

    /// A run stopped inside `unzip` leaves the downloaded zip and a `.SAFE`
    /// with a short measurement TIFF (#315). The next call must return the
    /// complete SAFE, not the truncated one.
    #[test]
    fn partly_unpacked_burst_is_unpacked_again() {
        let name = "S1A-SLC-20230110T133459-213486-IW2-VV-367066";
        let safe = "S1A_IW_SLC__1SDV_20230110T133458_20230110T133525_046712_0599B3_1A2B.SAFE";
        let tiff = vec![7u8; 4096];
        let dest_dir = std::env::temp_dir().join(format!("dolphin-cdse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest_dir);
        std::fs::create_dir_all(&dest_dir).unwrap();

        let mut zip =
            zip::ZipWriter::new(File::create(dest_dir.join(format!("{name}.zip"))).unwrap());
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zip.start_file(format!("{safe}/manifest.safe"), stored)
            .unwrap();
        zip.write_all(b"<manifest/>").unwrap();
        zip.start_file(format!("{safe}/measurement/iw2-vv.tiff"), stored)
            .unwrap();
        zip.write_all(&tiff).unwrap();
        zip.finish().unwrap();

        let partial = dest_dir.join(name).join(safe);
        std::fs::create_dir_all(partial.join("measurement")).unwrap();
        std::fs::write(partial.join("manifest.safe"), b"<manifest/>").unwrap();
        std::fs::write(partial.join("measurement/iw2-vv.tiff"), &tiff[..1000]).unwrap();

        let record = BurstRecord {
            id: "burst-uuid".into(),
            name: name.into(),
            parent_product_name: safe.into(),
            parent_product_id: "parent-uuid".into(),
            parent_origin: None,
            burst_id: 213_486,
            relative_orbit_number: 100,
            swath_identifier: "IW2".into(),
            polarisation_channels: "VV".into(),
            azimuth_time: "2023-01-10T13:34:59Z".parse().unwrap(),
            byte_offset: 0,
            orbit_direction: "ASCENDING".into(),
        };
        let mut client = CdseClient {
            http: Client::new(),
            username: String::new(),
            password: String::new(),
            token: None,
            retry_step: Duration::ZERO,
        };
        let unpacked = client.download_burst(&record, &dest_dir).unwrap();

        let measured = std::fs::read(unpacked.join("measurement/iw2-vv.tiff")).unwrap();
        assert_eq!(measured.len(), tiff.len());
        assert!(!dest_dir.join(format!("{name}.zip")).exists());
        assert_eq!(client.download_burst(&record, &dest_dir).unwrap(), unpacked);
        std::fs::remove_dir_all(&dest_dir).unwrap();
    }

    #[test]
    fn odata_time_is_millisecond_utc() {
        let t: DateTime<Utc> = "2023-01-10T13:34:58.375289Z".parse().unwrap();
        assert_eq!(odata_time(t), "2023-01-10T13:34:58.375Z");
    }
}

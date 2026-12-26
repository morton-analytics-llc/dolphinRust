//! Terrain-correct and geocode one local Sentinel-1 burst as a two-channel
//! covariance, for `validation/nasa/covariance.py` to compare with ISCE3. The
//! second channel is the first moved by one line, so the cross term has a
//! known, non-trivial phase.
//!
//! `covariance_safe <burst.SAFE> <pol> <orbit.EOF> <dem.tif> <epsg> <x0> <y0> <posting> <cols> <rows> <out dir>`
//! where `x0`, `y0` is the outer corner of the north-west cell.

use std::path::Path;

use dolphin_l1::covariance::{area_factors, geocode_covariance, RadarGrid, Scene};
use dolphin_l1::dem::Dem;
use dolphin_l1::geometry::LookSide;
use dolphin_l1::grid::GeoGrid;
use dolphin_l1::orbit::Orbit;
use dolphin_l1::safe::S1Burst;
use ndarray::{s, Array2};

fn write<T: Copy, const N: usize>(
    dir: &Path,
    name: &str,
    data: &Array2<T>,
    bytes: impl Fn(T) -> [u8; N],
) -> std::io::Result<()> {
    let raw: Vec<u8> = data.iter().flat_map(|&v| bytes(v)).collect();
    std::fs::write(dir.join(name), raw)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [safe, pol, eof, dem, epsg, x0, y0, posting, cols, rows, out] = args.as_slice() else {
        return Err("expected 11 arguments".into());
    };
    let burst = S1Burst::open(Path::new(safe), pol, None)?;
    let orbit = Orbit::from_eof(
        Path::new(eof),
        burst.sensing_start,
        burst.sensing_start,
        burst.sensing_stop(),
        chrono::Duration::seconds(60),
    )?;
    let step: f64 = posting.parse()?;
    let grid = GeoGrid {
        epsg: epsg.parse()?,
        x0: x0.parse::<f64>()? + 0.5 * step,
        y0: y0.parse::<f64>()? - 0.5 * step,
        dx: step,
        dy: -step,
        cols: cols.parse()?,
        rows: rows.parse()?,
    };
    let radar = RadarGrid {
        start: 0.0,
        line_interval: burst.azimuth_time_interval,
        starting_range: burst.starting_range(),
        range_spacing: burst.range_pixel_spacing(),
        lines: burst.lines,
        samples: burst.samples,
        look: LookSide::Right,
    };
    let dem = Dem::open(Path::new(dem))?;
    let scene = Scene {
        orbit: &orbit,
        dem: &dem,
        shift: &|_, _| (0.0, 0.0),
    };
    let first = burst.read_all()?;
    let mut second = Array2::zeros(first.dim());
    second
        .slice_mut(s![1.., ..])
        .assign(&first.slice(s![..-1, ..]));
    let started = std::time::Instant::now();
    let factors = area_factors(&scene, radar, &grid, 2)?;
    println!("area factors {:.1} s", started.elapsed().as_secs_f64());
    let started = std::time::Instant::now();
    let channels = [first.view(), second.view()];
    let result = geocode_covariance(&scene, radar, &grid, &channels, &factors, &|_, _| true)?;
    println!("geocoding {:.1} s", started.elapsed().as_secs_f64());
    let dir = Path::new(out);
    std::fs::create_dir_all(dir)?;
    let real = f32::to_le_bytes;
    write(dir, "gamma.f32", &factors.gamma, real)?;
    write(dir, "sigma.f32", &factors.sigma, real)?;
    write(dir, "power0.f32", &result.power[0], real)?;
    write(dir, "power1.f32", &result.power[1], real)?;
    write(dir, "looks.f32", &result.looks, real)?;
    write(dir, "gamma_to_sigma.f32", &result.gamma_to_sigma, real)?;
    write(dir, "cross.c64", &result.cross[0], |v| {
        let mut out = [0; 8];
        out[..4].copy_from_slice(&v.re.to_le_bytes());
        out[4..].copy_from_slice(&v.im.to_le_bytes());
        out
    })?;
    Ok(())
}

//! Geometry-provenance contract tests (dolphinRust #1 / eo #120).
//!
//! Oracle constants come from `validation/make_geomprov_fixture.py` (independent
//! Python derivation on the real OPERA_L2_CSLC-S1_T144-308011-IW2 granules), which
//! also writes the committed fixtures `oracle/fixtures/geomprov_ci_*.h5`:
//!   heading (orbit ENU)        = 189.981317°
//!   heading (LOS-implied)      = 190.0904°
//!   native_range_spacing_m     = 2.329562114715323 (pure read)
//!   native_azimuth_spacing_m   = 14.063791 m
//!   incidence mean, 64×64 crop = 39.329207°

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use dolphin_core::config::{
    DemAccuracyStatistic, DemProduct, DemSurfaceModel, DemVerticalAccuracy, DisplacementWorkflow,
    InputType, PlateMotionModel, TroposphereEpoch, VelocityRelaxation,
};
use dolphin_corrections::geometry::resolve_los_geometry;
use dolphin_corrections::LosGeometry;
use dolphin_workflows::provenance::{
    assemble_geometry_provenance, assemble_geometry_provenance_with_coverage,
    BurstCoverageProvenance, FieldProvenance, GeometryProvenance, InputCoverageProvenance,
    GEOMETRY_PROVENANCE_FILENAME, INPUT_COVERAGE_POLICY_VERSION,
};
use ndarray::Array2;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../oracle/fixtures")
}

/// Serialize HDF5 access across this binary's parallel tests (`hdf5-metno` links
/// a non-thread-safe HDF5; dolphin-io's guard is `pub(crate)`, so cross-crate test
/// binaries carry their own).
static HDF5_LOCK: Mutex<()> = Mutex::new(());

fn hdf5_guard() -> MutexGuard<'static, ()> {
    HDF5_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn cfg_with_inputs(files: &[PathBuf]) -> DisplacementWorkflow {
    DisplacementWorkflow {
        cslc_file_list: files.to_vec(),
        ..Default::default()
    }
}

fn orbit_type_fixture(value: Option<&str>, suffix: &str) -> PathBuf {
    let source = fixtures().join("geomprov_ci_cslc.h5");
    let target = std::env::temp_dir().join(format!("dolphin_geomprov_orbit_type_{suffix}.h5"));
    let _ = std::fs::remove_file(&target);
    std::fs::copy(source, &target).unwrap();
    let file = hdf5::File::open_rw(&target).unwrap();
    let orbit = file.group("metadata/orbit").unwrap();
    match value {
        Some(value) => orbit
            .dataset("orbit_type")
            .unwrap()
            .write_scalar(&hdf5::types::FixedAscii::<64>::from_ascii(value).unwrap())
            .unwrap(),
        None => orbit.unlink("orbit_type").unwrap(),
    }
    target
}

/// Copy `source` to a fresh temp file and set (or, for `None`, leave absent)
/// `/metadata/processing_information/inputs/dem_source`, creating the group
/// chain when the base granule (e.g. the real STATIC fixture) doesn't already
/// carry it.
fn dem_source_fixture(source: &Path, value: Option<&str>, suffix: &str) -> PathBuf {
    let target = std::env::temp_dir().join(format!("dolphin_geomprov_dem_source_{suffix}.h5"));
    let _ = std::fs::remove_file(&target);
    std::fs::copy(source, &target).unwrap();
    let Some(value) = value else {
        return target;
    };
    let file = hdf5::File::open_rw(&target).unwrap();
    let metadata = file
        .group("metadata")
        .or_else(|_| file.create_group("metadata"))
        .unwrap();
    let processing = metadata
        .group("processing_information")
        .or_else(|_| metadata.create_group("processing_information"))
        .unwrap();
    let inputs = processing
        .group("inputs")
        .or_else(|_| processing.create_group("inputs"))
        .unwrap();
    inputs
        .new_dataset::<hdf5::types::FixedAscii<64>>()
        .create("dem_source")
        .unwrap()
        .write_scalar(&hdf5::types::FixedAscii::<64>::from_ascii(value).unwrap())
        .unwrap();
    target
}

/// Config whose `geometry_files` mirror the run invariant that a resolved
/// [`LosGeometry`] always came from supplied CSLC-S1-STATIC granules.
fn cfg_with_static(static_file: &Path) -> DisplacementWorkflow {
    let mut cfg = cfg_with_inputs(&[fixtures().join("geomprov_ci_cslc.h5")]);
    cfg.correction_options.geometry_files = vec![static_file.to_path_buf()];
    cfg
}

fn sourced(prov: &GeometryProvenance, field: &str) -> bool {
    matches!(
        prov.geometry_provenance.fields.get(field),
        Some(FieldProvenance::Sourced { .. })
    )
}

fn absent_reason<'a>(prov: &'a GeometryProvenance, field: &str) -> &'a str {
    match prov.geometry_provenance.fields.get(field) {
        Some(FieldProvenance::Absent { reason }) => reason,
        other => panic!("{field}: expected absent, got {other:?}"),
    }
}

/// Contract 1: the real output-metadata sample maps to the exported fields, with
/// exact source keys recorded.
#[test]
fn real_metadata_sample_maps_to_exported_fields() {
    let _hdf5 = hdf5_guard();
    let cfg = cfg_with_inputs(&[fixtures().join("geomprov_ci_cslc.h5")]);
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.orbit_direction.as_deref(), Some("descending"));
    let Some(FieldProvenance::Sourced {
        source_keys,
        raw_value,
        ..
    }) = prov.geometry_provenance.fields.get("orbit_direction")
    else {
        panic!("orbit_direction not sourced");
    };
    assert!(
        source_keys.contains(&"/identification/orbit_pass_direction".to_string()),
        "orbit_direction source key: {source_keys:?}"
    );
    assert_eq!(raw_value.as_deref(), Some("Descending"));

    let heading = prov.heading_deg.expect("heading sourced");
    assert!(
        (heading - 189.981_317).abs() < 0.1,
        "heading {heading} vs oracle 189.981317"
    );
    assert_eq!(prov.native_range_spacing_m, Some(2.329_562_114_715_323));
    assert_eq!(prov.orbit_ephemeris_class.as_deref(), Some("precise"));
    let Some(FieldProvenance::Sourced {
        source_keys,
        raw_value,
        ..
    }) = prov.geometry_provenance.fields.get("orbit_ephemeris_class")
    else {
        panic!("orbit_ephemeris_class not sourced");
    };
    assert_eq!(raw_value.as_deref(), Some("POEORB"));
    assert_eq!(source_keys, &["/metadata/orbit/orbit_type"]);
    // The committed real T144 sample has no `inputs/dem_source` group at all —
    // an honest absent, not a guess (issue #167).
    assert_eq!(prov.cslc_dem_source, None);
    assert!(!absent_reason(&prov, "cslc_dem_source").is_empty());
    let decoded: GeometryProvenance =
        serde_json::from_str(&serde_json::to_string(&prov).unwrap()).unwrap();
    assert_eq!(decoded.schema, "dolphinrust-geometry-provenance/8");
    assert_eq!(decoded.orbit_ephemeris_class.as_deref(), Some("precise"));
    assert!(matches!(
        decoded.geometry_provenance.fields.get("orbit_ephemeris_class"),
        Some(FieldProvenance::Sourced { source_keys, .. })
            if source_keys == &["/metadata/orbit/orbit_type"]
    ));
    let az = prov
        .native_azimuth_spacing_m
        .expect("azimuth spacing sourced");
    assert!(
        (az - 14.063_791).abs() < 0.02,
        "azimuth spacing {az} vs oracle 14.063791"
    );
    assert!(sourced(&prov, "heading_deg"));
    assert!(sourced(&prov, "native_range_spacing_m"));
    assert!(sourced(&prov, "native_azimuth_spacing_m"));

    // No STATIC geometry supplied: incidence is explicitly absent, so the
    // decomposition-safety bit must be off even with everything else sourced.
    assert_eq!(prov.incidence_angle_deg, None);
    absent_reason(&prov, "incidence_angle_deg");
    assert!(!prov.decomposition_geometry_complete);
}

#[test]
fn phase_linking_coherence_provenance_is_optional_and_never_aliases_temporal() {
    let mut cfg = DisplacementWorkflow::default();
    let absent = assemble_geometry_provenance(&cfg, None);
    assert_eq!(absent.phase_linking_coherence, None);

    cfg.phase_linking.calc_average_coh = true;
    let present = assemble_geometry_provenance(&cfg, None);
    assert_eq!(
        present.phase_linking_coherence.as_deref(),
        Some("phase_linking_coherence.tif")
    );
    assert_ne!(
        present.phase_linking_coherence.as_deref(),
        Some("temporal_coherence.tif")
    );
}

#[test]
fn coverage_v3_round_trips_without_identifiers() {
    let coverage = InputCoverageProvenance {
        policy_version: INPUT_COVERAGE_POLICY_VERSION.into(),
        total_tiles: 3,
        linked_tiles: 2,
        nodata_tiles: 1,
        bursts: vec![BurstCoverageProvenance {
            burst_index: 0,
            acquisition_count: 4,
            total_tiles: 3,
            linked_tiles: 2,
            nodata_tiles: 1,
        }],
        output_pixels: 48,
        valid_pixels: 32,
        valid_fraction: 2.0 / 3.0,
        excluded_bursts: Vec::new(),
    };
    let provenance = assemble_geometry_provenance_with_coverage(
        &DisplacementWorkflow::default(),
        None,
        None,
        None,
        Some(coverage.clone()),
    );
    let json = serde_json::to_string(&provenance).unwrap();
    let decoded: GeometryProvenance = serde_json::from_str(&json).unwrap();

    assert_eq!(decoded.schema, "dolphinrust-geometry-provenance/8");
    assert_eq!(decoded.input_coverage, Some(coverage));
    for forbidden in [
        "source_path",
        "object_key",
        "aoi_geometry",
        "acquisition_id",
    ] {
        assert!(!json.contains(forbidden), "coverage leaked {forbidden}");
    }
}

#[test]
fn provenance_v2_without_coverage_still_deserializes() {
    let current = assemble_geometry_provenance(&DisplacementWorkflow::default(), None);
    let mut value = serde_json::to_value(current).unwrap();
    let object = value.as_object_mut().unwrap();
    object.insert(
        "schema".into(),
        serde_json::Value::String("dolphinrust-geometry-provenance/2".into()),
    );
    object.insert(
        "method_version".into(),
        serde_json::Value::String("2.0.0".into()),
    );
    object.remove("input_coverage");

    let decoded: GeometryProvenance = serde_json::from_value(value).unwrap();
    assert_eq!(decoded.schema, "dolphinrust-geometry-provenance/2");
    assert_eq!(decoded.input_coverage, None);
    assert_eq!(decoded.orbit_ephemeris_class, None);
    assert_eq!(decoded.cslc_dem_source, None);
}

/// Issue #130 / eo#483: disclose which corrections ran and the velocity
/// time-function model. Every variant below is an analytic fixture — the
/// expected string is composed by hand from the config, not read back from
/// the implementation.
#[test]
fn no_corrections_and_linear_model_by_default() {
    let prov = assemble_geometry_provenance(&DisplacementWorkflow::default(), None);
    assert_eq!(prov.corrections_applied, Vec::<String>::new());
    assert_eq!(prov.time_function_model, "linear");
}

#[test]
fn each_correction_source_adds_its_own_stable_name() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.correction_options.solid_earth_tide = true;
    cfg.correction_options.plate_motion_model =
        Some(PlateMotionModel::Plate("NorthAmerica".into()));
    cfg.correction_options.ionosphere_files = vec![PathBuf::from("ionex_2024001.tif")];
    cfg.correction_options.troposphere_files = vec![PathBuf::from("tropo_2024001.nc")];
    cfg.correction_options.nonlinear_ramp = true;
    cfg.layover_shadow_mask_files = vec![PathBuf::from("layover_shadow.tif")];

    let prov = assemble_geometry_provenance(&cfg, None);
    assert_eq!(
        prov.corrections_applied,
        vec![
            "solid_earth_tide",
            "plate_motion",
            "ionosphere",
            "troposphere",
            "nonlinear_ramp",
            "layover_shadow_mask",
        ]
    );
}

/// Issue #195: `apply_native_input_masks` on OPERA inputs applies the STATIC
/// `/data/layover_shadow_mask` at publication, the same layer
/// `layover_shadow_mask_files` supplies before phase linking, so it discloses
/// under the same name, once. NISAR's native mask is a different quality layer.
#[test]
fn native_opera_input_mask_counts_as_the_layover_shadow_mask() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.input_options.apply_native_input_masks = true;
    assert_eq!(
        assemble_geometry_provenance(&cfg, None).corrections_applied,
        vec!["layover_shadow_mask"]
    );

    cfg.layover_shadow_mask_files = vec![PathBuf::from("layover_shadow.tif")];
    assert_eq!(
        assemble_geometry_provenance(&cfg, None).corrections_applied,
        vec!["layover_shadow_mask"]
    );
}

/// #210: NISAR's native mask is the GSLC's own quality layer, not the OPERA
/// STATIC layover/shadow mask, so it is disclosed under its own name, after
/// `layover_shadow_mask` when explicit layover/shadow files are also given.
#[test]
fn native_nisar_input_mask_counts_as_the_native_quality_mask() {
    let mut nisar = DisplacementWorkflow::default();
    nisar.input_options.input_type = InputType::NisarGslc;
    assert_eq!(
        assemble_geometry_provenance(&nisar, None).corrections_applied,
        Vec::<String>::new()
    );

    nisar.input_options.apply_native_input_masks = true;
    assert_eq!(
        assemble_geometry_provenance(&nisar, None).corrections_applied,
        vec!["native_quality_mask"]
    );

    nisar.layover_shadow_mask_files = vec![PathBuf::from("layover_shadow.tif")];
    assert_eq!(
        assemble_geometry_provenance(&nisar, None).corrections_applied,
        vec!["layover_shadow_mask", "native_quality_mask"]
    );
}

#[test]
fn troposphere_epochs_also_count_as_the_troposphere_correction() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.correction_options.troposphere_epochs = vec![TroposphereEpoch {
        path: PathBuf::from("tropo_2024001.nc"),
        epoch: chrono::DateTime::UNIX_EPOCH,
    }];

    let prov = assemble_geometry_provenance(&cfg, None);
    assert_eq!(prov.corrections_applied, vec!["troposphere"]);
}

#[test]
fn time_function_model_composes_seasonal_step_and_relaxation_in_fixed_order() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.timeseries_options.velocity_seasonal = true;
    assert_eq!(
        assemble_geometry_provenance(&cfg, None).time_function_model,
        "linear+seasonal"
    );

    cfg.timeseries_options.velocity_step_dates = vec!["2024-01-01".into(), "2024-06-01".into()];
    assert_eq!(
        assemble_geometry_provenance(&cfg, None).time_function_model,
        "linear+seasonal+step(2)"
    );

    cfg.timeseries_options.velocity_relaxation = vec![VelocityRelaxation {
        onset_date: "2024-01-01".into(),
        tau_days: 30.0,
    }];
    assert_eq!(
        assemble_geometry_provenance(&cfg, None).time_function_model,
        "linear+seasonal+step(2)+relaxation(1)"
    );
}

#[test]
fn provenance_v5_without_corrections_fields_still_deserializes() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.correction_options.solid_earth_tide = true;
    cfg.timeseries_options.velocity_seasonal = true;
    let current = assemble_geometry_provenance(&cfg, None);
    assert_eq!(current.corrections_applied, vec!["solid_earth_tide"]);
    assert_eq!(current.time_function_model, "linear+seasonal");

    let mut value = serde_json::to_value(current).unwrap();
    let object = value.as_object_mut().unwrap();
    object.insert(
        "schema".into(),
        serde_json::Value::String("dolphinrust-geometry-provenance/5".into()),
    );
    object.insert(
        "method_version".into(),
        serde_json::Value::String("5.0.0".into()),
    );
    object.remove("corrections_applied");
    object.remove("time_function_model");

    let decoded: GeometryProvenance = serde_json::from_value(value).unwrap();
    assert_eq!(decoded.schema, "dolphinrust-geometry-provenance/5");
    assert_eq!(decoded.corrections_applied, Vec::<String>::new());
    assert_eq!(decoded.time_function_model, "");
}

#[test]
fn orbit_type_normalizes_resorb_without_changing_geometry() {
    let _hdf5 = hdf5_guard();
    let path = orbit_type_fixture(Some("RESORB"), "resorb");
    let prov = assemble_geometry_provenance(&cfg_with_inputs(std::slice::from_ref(&path)), None);

    assert_eq!(prov.orbit_ephemeris_class.as_deref(), Some("restituted"));
    assert_eq!(prov.orbit_direction.as_deref(), Some("descending"));
    assert!(prov.heading_deg.is_some());
    let _ = std::fs::remove_file(path);
}

#[test]
fn missing_or_unknown_orbit_type_is_absent_only_for_new_field() {
    let _hdf5 = hdf5_guard();
    for (value, suffix, expected_reason) in [
        (None, "missing", "orbit_type"),
        (Some("UNKNOWN"), "unknown", "unrecognized orbit_type"),
    ] {
        let path = orbit_type_fixture(value, suffix);
        let prov =
            assemble_geometry_provenance(&cfg_with_inputs(std::slice::from_ref(&path)), None);
        assert_eq!(prov.orbit_ephemeris_class, None);
        assert!(absent_reason(&prov, "orbit_ephemeris_class").contains(expected_reason));
        assert_eq!(prov.orbit_direction.as_deref(), Some("descending"));
        assert!(prov.heading_deg.is_some());
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn mixed_orbit_types_are_absent_without_erasing_geometry() {
    let _hdf5 = hdf5_guard();
    let precise = orbit_type_fixture(Some("POEORB"), "mixed_precise");
    let restituted = orbit_type_fixture(Some("RESORB"), "mixed_restituted");
    let prov = assemble_geometry_provenance(
        &cfg_with_inputs(&[precise.clone(), restituted.clone()]),
        None,
    );

    assert_eq!(prov.orbit_ephemeris_class, None);
    assert!(absent_reason(&prov, "orbit_ephemeris_class").contains("inconsistent"));
    assert_eq!(prov.orbit_direction.as_deref(), Some("descending"));
    assert!(prov.heading_deg.is_some());
    let _ = std::fs::remove_file(precise);
    let _ = std::fs::remove_file(restituted);
}

#[test]
fn nisar_orbit_type_is_explicitly_absent() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.input_options.input_type = InputType::NisarGslc;
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.orbit_ephemeris_class, None);
    assert!(absent_reason(&prov, "orbit_ephemeris_class").contains("NISAR"));
}

/// Issue #167 / eo#483 Table 5: `cslc_dem_source` agrees across a CSLC and a
/// CSLC-S1-STATIC granule and trims incidental whitespace without altering the
/// reported value, while the untrimmed original survives in `raw_value`.
#[test]
fn dem_source_agrees_across_cslc_and_static_and_trims_whitespace() {
    let _hdf5 = hdf5_guard();
    let cslc = dem_source_fixture(
        &fixtures().join("geomprov_ci_cslc.h5"),
        Some("Copernicus DEM 30 m (WGS84 ellipsoid) "),
        "agree_cslc",
    );
    let static_file = dem_source_fixture(
        &fixtures().join("geomprov_ci_static.h5"),
        Some("Copernicus DEM 30 m (WGS84 ellipsoid)"),
        "agree_static",
    );
    let mut cfg = cfg_with_inputs(std::slice::from_ref(&cslc));
    cfg.correction_options.geometry_files = vec![static_file.clone()];
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(
        prov.cslc_dem_source.as_deref(),
        Some("Copernicus DEM 30 m (WGS84 ellipsoid)")
    );
    let Some(FieldProvenance::Sourced {
        source_files,
        source_keys,
        raw_value,
        ..
    }) = prov.geometry_provenance.fields.get("cslc_dem_source")
    else {
        panic!("cslc_dem_source not sourced");
    };
    assert_eq!(
        source_keys,
        &["/metadata/processing_information/inputs/dem_source".to_string()]
    );
    assert_eq!(
        source_files.len(),
        2,
        "expected both granules named, got {source_files:?}"
    );
    assert_eq!(
        raw_value.as_deref(),
        Some("Copernicus DEM 30 m (WGS84 ellipsoid) ")
    );
    let _ = std::fs::remove_file(cslc);
    let _ = std::fs::remove_file(static_file);
}

#[test]
fn dem_source_mismatch_across_granules_is_absent_with_distinct_count() {
    let _hdf5 = hdf5_guard();
    let cslc = dem_source_fixture(
        &fixtures().join("geomprov_ci_cslc.h5"),
        Some("Copernicus DEM 30 m (WGS84 ellipsoid)"),
        "mismatch_cslc",
    );
    let static_file = dem_source_fixture(
        &fixtures().join("geomprov_ci_static.h5"),
        Some("Copernicus DEM 90 m (WGS84 ellipsoid)"),
        "mismatch_static",
    );
    let mut cfg = cfg_with_inputs(std::slice::from_ref(&cslc));
    cfg.correction_options.geometry_files = vec![static_file.clone()];
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.cslc_dem_source, None);
    let reason = absent_reason(&prov, "cslc_dem_source");
    assert!(reason.contains("mixed"), "{reason}");
    assert!(reason.contains('2'), "{reason}");
    let _ = std::fs::remove_file(cslc);
    let _ = std::fs::remove_file(static_file);
}

#[test]
fn dem_source_missing_on_one_granule_names_it() {
    let _hdf5 = hdf5_guard();
    let cslc = dem_source_fixture(
        &fixtures().join("geomprov_ci_cslc.h5"),
        Some("Copernicus DEM 30 m (WGS84 ellipsoid)"),
        "missing_cslc",
    );
    let mut cfg = cfg_with_inputs(std::slice::from_ref(&cslc));
    // The real STATIC fixture has no `/metadata` group at all, so dem_source is
    // genuinely unreadable there.
    cfg.correction_options.geometry_files = vec![fixtures().join("geomprov_ci_static.h5")];
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.cslc_dem_source, None);
    let reason = absent_reason(&prov, "cslc_dem_source");
    assert!(
        reason.contains("geomprov_ci_static.h5"),
        "expected the STATIC granule named: {reason}"
    );
    let _ = std::fs::remove_file(cslc);
}

#[test]
fn nisar_dem_source_is_explicitly_absent() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.input_options.input_type = InputType::NisarGslc;
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.cslc_dem_source, None);
    assert!(absent_reason(&prov, "cslc_dem_source").contains("NISAR"));
}

#[test]
fn cslc_dem_source_omitted_from_json_when_absent() {
    let prov = assemble_geometry_provenance(&DisplacementWorkflow::default(), None);
    assert_eq!(prov.cslc_dem_source, None);
    let value = serde_json::to_value(&prov).unwrap();
    assert!(
        !value.as_object().unwrap().contains_key("cslc_dem_source"),
        "top-level scalar should be skipped when absent: {value}"
    );
    // The absence reason still lives in the per-field provenance block, same as
    // every other geometry-provenance field.
    assert!(prov
        .geometry_provenance
        .fields
        .contains_key("cslc_dem_source"));
}

/// Real-source gate: an opt-in exact match against real T035 CSLC and
/// CSLC-S1-STATIC granules. Ignored unless both are staged — see issue #167.
#[test]
#[ignore = "requires staged real-source input; run explicitly with --ignored"]
fn real_t035_dem_source_matches_copernicus_identity() {
    let cslc = std::env::var("T035_CSLC_REAL")
        .expect("T035_CSLC_REAL must name a staged real CSLC granule");
    let static_file = std::env::var("T035_STATIC_REAL")
        .expect("T035_STATIC_REAL must name a staged real CSLC-S1-STATIC granule");
    let mut cfg = cfg_with_inputs(&[PathBuf::from(cslc)]);
    cfg.correction_options.geometry_files = vec![PathBuf::from(static_file)];
    let prov = assemble_geometry_provenance(&cfg, None);
    let value = prov
        .cslc_dem_source
        .expect("dem_source sourced on real T035 CSLC and STATIC granules");
    assert!(
        value.to_lowercase().contains("copernicus"),
        "unexpected dem_source {value}"
    );
}

/// Contract 2a: a /data-only granule (cropped, no metadata groups) yields explicit
/// absence for every geometry field — never a default.
#[test]
fn data_only_granule_is_explicitly_absent() {
    let _hdf5 = hdf5_guard();
    let cfg = cfg_with_inputs(&[fixtures().join("geomprov_ci_data_only.h5")]);
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.orbit_direction, None);
    assert_eq!(prov.orbit_ephemeris_class, None);
    assert_eq!(prov.incidence_angle_deg, None);
    assert_eq!(prov.heading_deg, None);
    assert_eq!(prov.native_range_spacing_m, None);
    assert_eq!(prov.native_azimuth_spacing_m, None);
    assert_eq!(prov.acquisition_time_of_day_utc_s, None);
    assert!(!prov.decomposition_geometry_complete);
    for field in [
        "orbit_direction",
        "orbit_ephemeris_class",
        "incidence_angle_deg",
        "heading_deg",
        "native_range_spacing_m",
        "native_azimuth_spacing_m",
        "acquisition_time_of_day_utc_s",
    ] {
        assert!(
            !absent_reason(&prov, field).is_empty(),
            "{field} carries a reason"
        );
    }
}

/// Contract 2b (adversarial): the atmospheric-projection scalar knob
/// (`correction_options.incidence_angle_deg`) can never leak into provenance.
#[test]
fn incidence_knob_never_leaks_into_provenance() {
    let _hdf5 = hdf5_guard();
    let mut cfg = cfg_with_inputs(&[fixtures().join("geomprov_ci_cslc.h5")]);
    cfg.correction_options.incidence_angle_deg = 55.0; // distinctive non-default
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(
        prov.incidence_angle_deg, None,
        "knob leaked into provenance"
    );
    absent_reason(&prov, "incidence_angle_deg");
}

/// Contract 2c: a mixed stack (one full-metadata granule + one data-only granule)
/// is absent, not sourced-from-the-readable-subset.
#[test]
fn mixed_stack_is_absent_not_partially_sourced() {
    let _hdf5 = hdf5_guard();
    let cfg = cfg_with_inputs(&[
        fixtures().join("geomprov_ci_cslc.h5"),
        fixtures().join("geomprov_ci_data_only.h5"),
    ]);
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.orbit_direction, None);
    assert_eq!(prov.heading_deg, None);
    assert_eq!(prov.native_range_spacing_m, None);
    assert!(!prov.decomposition_geometry_complete);
}

/// Contract 3a: constant synthetic LOS → exact incidence stats, zero spread, and a
/// fully-sourced provenance flips the decomposition-safety bit on.
#[test]
fn constant_los_yields_exact_incidence_and_complete_geometry() {
    let _hdf5 = hdf5_guard();
    let theta = 34.0_f64.to_radians();
    let (az_sin, az_cos) = 30.0_f64.to_radians().sin_cos();
    let los = LosGeometry {
        east: Array2::from_elem((8, 8), theta.sin() * az_sin),
        north: Array2::from_elem((8, 8), theta.sin() * az_cos),
        up: Array2::from_elem((8, 8), theta.cos()),
    };
    let cfg = cfg_with_static(&fixtures().join("geomprov_ci_static.h5"));
    let prov = assemble_geometry_provenance(&cfg, Some(&los));

    let inc = prov.incidence_angle_deg.expect("incidence sourced");
    assert!((inc - 34.0).abs() < 1e-9, "incidence {inc}");
    assert!(prov.incidence_angle_spread_deg.expect("spread") < 1e-9);
    assert!(sourced(&prov, "incidence_angle_deg"));
    assert!(prov.decomposition_geometry_complete);
}

/// Contract 3b: the real STATIC crop reproduces the Python oracle mean incidence
/// on the identical 64×64 window.
#[test]
fn real_static_crop_matches_incidence_oracle() {
    let _hdf5 = hdf5_guard();
    let layers =
        dolphin_io::read_los_layers(&fixtures().join("geomprov_ci_static.h5"), "/data").unwrap();
    let shape = layers.east.dim();
    let (gt, epsg) = (layers.geo.geotransform, layers.geo.epsg);
    let los = resolve_los_geometry(&[layers], gt, epsg, shape).unwrap();

    let cfg = cfg_with_static(&fixtures().join("geomprov_ci_static.h5"));
    let prov = assemble_geometry_provenance(&cfg, Some(&los));

    let inc = prov.incidence_angle_deg.expect("incidence sourced");
    assert!(
        (inc - 39.329_207).abs() < 0.05,
        "incidence {inc} vs oracle 39.329207 (identical crop)"
    );
    assert!(prov.incidence_angle_min_deg.unwrap() <= inc);
    assert!(prov.incidence_angle_max_deg.unwrap() >= inc);
    assert!(prov.decomposition_geometry_complete);
}

/// Contract 3c: incidence spread beyond the 3° gate (multi-subswath-like mix)
/// keeps the raw stats but turns the decomposition-safety bit off.
#[test]
fn wide_incidence_spread_gates_decomposition() {
    let _hdf5 = hdf5_guard();
    // Two halves at 31° and 45° — spread far beyond any single subswath.
    let mut up = Array2::from_elem((8, 8), 31.0_f64.to_radians().cos());
    up.slice_mut(ndarray::s![4.., ..])
        .fill(45.0_f64.to_radians().cos());
    let east = up.mapv(|u: f64| (1.0 - u * u).sqrt());
    let los = LosGeometry {
        east,
        north: Array2::zeros((8, 8)),
        up,
    };
    let cfg = cfg_with_static(&fixtures().join("geomprov_ci_static.h5"));
    let prov = assemble_geometry_provenance(&cfg, Some(&los));

    assert!(prov.incidence_angle_deg.is_some(), "stats stay populated");
    assert!(prov.incidence_angle_spread_deg.unwrap() > 3.0);
    assert!(
        !prov.decomposition_geometry_complete,
        "spread gate must disable decomposition safety"
    );
}

/// Contract 5: heading from orbit velocity agrees with the heading implied by the
/// real STATIC LOS signs + right-looking geometry to 2° (measured 0.12°; the gate
/// catches a ground-track-convention error at 3.2° and any ±90°/sign mistake).
#[test]
fn heading_cross_derivation_agrees() {
    let _hdf5 = hdf5_guard();
    let cfg = cfg_with_inputs(&[fixtures().join("geomprov_ci_cslc.h5")]);
    let prov = assemble_geometry_provenance(&cfg, None);
    let heading = prov.heading_deg.expect("heading sourced");

    let layers =
        dolphin_io::read_los_layers(&fixtures().join("geomprov_ci_static.h5"), "/data").unwrap();
    let (e, n) = (layers.east.mean().unwrap(), layers.north.mean().unwrap());
    let los_heading = (e.atan2(n).to_degrees() + 90.0).rem_euclid(360.0);

    let delta = (heading - los_heading + 540.0).rem_euclid(360.0) - 180.0;
    assert!(
        delta.abs() < 2.0,
        "orbit heading {heading} vs LOS-implied {los_heading}"
    );
}

/// Contract 4: the run emits `geometry_provenance.json` next to the rasters; it
/// parses, mirrors `DisplacementOutput.geometry_provenance`, and names the
/// phase-linking coherence artifact. Data-only inputs → all-absent, explicitly.
#[test]
fn run_writes_geometry_provenance_artifact() {
    let _hdf5 = hdf5_guard();
    let dir = fixtures();
    let config = dir.join("disp/config.yaml");
    if !config.exists() {
        eprintln!("skipping artifact e2e: no disp fixtures");
        return;
    }
    if !dolphin_unwrap::snaphu_available() {
        eprintln!("skipping artifact e2e: snaphu not on PATH");
        return;
    }

    let mut cfg =
        DisplacementWorkflow::from_yaml(&std::fs::read_to_string(&config).unwrap()).unwrap();
    cfg.work_directory = std::env::temp_dir().join("dolphinrust_geomprov_e2e");
    std::fs::create_dir_all(&cfg.work_directory).unwrap();
    cfg.cslc_file_list = cfg
        .cslc_file_list
        .iter()
        .map(|source| {
            let target = cfg.work_directory.join(source.file_name().unwrap());
            std::fs::copy(source, &target).unwrap();
            let file = hdf5::File::open_rw(&target).unwrap();
            let group = file.group("data").unwrap();
            let shape = group.dataset("VV").unwrap().shape();
            let x = (0..shape[1])
                .map(|col| 500_015.0 + col as f64 * 30.0)
                .collect::<Vec<_>>();
            let y = (0..shape[0])
                .map(|row| 4_200_015.0 - row as f64 * 30.0)
                .collect::<Vec<_>>();
            group
                .new_dataset_builder()
                .with_data(&x)
                .create("x_coordinates")
                .unwrap();
            group
                .new_dataset_builder()
                .with_data(&y)
                .create("y_coordinates")
                .unwrap();
            group
                .new_dataset::<i64>()
                .create("projection")
                .unwrap()
                .write_scalar(&32611_i64)
                .unwrap();
            target
        })
        .collect();
    let out = dolphin_workflows::run_displacement(&cfg).unwrap();

    let artifact = cfg.work_directory.join(GEOMETRY_PROVENANCE_FILENAME);
    let parsed: GeometryProvenance =
        serde_json::from_str(&std::fs::read_to_string(&artifact).unwrap()).unwrap();

    assert_eq!(parsed.phase_linking_coherence, None);
    assert_eq!(parsed.orbit_direction, None, "disp fixtures are data-only");
    assert_eq!(parsed.incidence_angle_deg, None);
    assert_eq!(parsed.heading_deg, None);
    assert_eq!(parsed.native_range_spacing_m, None);
    assert_eq!(parsed.native_azimuth_spacing_m, None);
    assert_eq!(parsed.acquisition_time_of_day_utc_s, None);
    assert!(!parsed.decomposition_geometry_complete);
    assert_eq!(
        parsed.orbit_direction,
        out.geometry_provenance.orbit_direction
    );
    assert_eq!(
        parsed.decomposition_geometry_complete,
        out.geometry_provenance.decomposition_geometry_complete
    );
}

/// A STATIC granule from the wrong pass must not source incidence: `up` is
/// sign-insensitive, so a wrong-pass LOS yields perfectly plausible incidence —
/// the identity cross-check is the only guard.
#[test]
fn wrong_pass_static_is_absent_not_sourced() {
    let _hdf5 = hdf5_guard();
    let path = std::env::temp_dir().join("geomprov_wrong_pass_static.h5");
    let _ = std::fs::remove_file(&path);
    // The CSLC stack is Descending.
    write_static_identification(&path, "Ascending", "t144_308011_iw2");

    let cfg = cfg_with_static(&path);
    let prov = assemble_geometry_provenance(&cfg, Some(&plausible_los()));

    assert_eq!(prov.incidence_angle_deg, None, "wrong-pass STATIC sourced");
    assert!(
        absent_reason(&prov, "incidence_angle_deg").contains("orbit_pass_direction"),
        "reason names the mismatch"
    );
    assert!(!prov.decomposition_geometry_complete);
    let _ = std::fs::remove_file(&path);
}

/// #39: the along-track neighbour STATIC is the granule the LOS mosaic needs when
/// the frame extends past the processed burst's valid LOS. Its burst is by
/// definition not in the CSLC stack, so requiring burst identity silently dropped
/// LOS to the scalar-incidence fallback. Same track + pass must be accepted.
#[test]
fn same_track_neighbour_burst_static_is_sourced() {
    let _hdf5 = hdf5_guard();
    let path = std::env::temp_dir().join("geomprov_neighbour_burst_static.h5");
    let _ = std::fs::remove_file(&path);
    // Stack burst is t144_308011_iw2; this is the along-track neighbour.
    write_static_identification(&path, "Descending", "t144_308012_iw2");

    let cfg = cfg_with_static(&path);
    let prov = assemble_geometry_provenance(&cfg, Some(&plausible_los()));

    assert!(
        prov.incidence_angle_deg.is_some(),
        "same-track neighbour STATIC not sourced: {}",
        absent_reason(&prov, "incidence_angle_deg")
    );
    assert!(sourced(&prov, "incidence_angle_deg"));
    let _ = std::fs::remove_file(&path);
}

/// The relaxation is track-scoped, not a removal: a STATIC from a different track
/// that happens to share the pass direction is still rejected. The GNSS-fixture
/// frame intersects T041/T078/T143, whose LOS would be wrong to mosaic.
#[test]
fn wrong_track_static_is_absent_not_sourced() {
    let _hdf5 = hdf5_guard();
    let path = std::env::temp_dir().join("geomprov_wrong_track_static.h5");
    let _ = std::fs::remove_file(&path);
    write_static_identification(&path, "Descending", "t041_308011_iw2");

    let cfg = cfg_with_static(&path);
    let prov = assemble_geometry_provenance(&cfg, Some(&plausible_los()));

    assert_eq!(prov.incidence_angle_deg, None, "wrong-track STATIC sourced");
    assert!(
        absent_reason(&prov, "incidence_angle_deg").contains("t041"),
        "reason names the offending track"
    );
    assert!(!prov.decomposition_geometry_complete);
    let _ = std::fs::remove_file(&path);
}

/// A uniform LOS with plausible S1 incidence — the identity cross-check, not the
/// LOS values, is what these tests exercise.
fn plausible_los() -> LosGeometry {
    LosGeometry {
        east: Array2::from_elem((8, 8), 0.62),
        north: Array2::from_elem((8, 8), -0.11),
        up: Array2::from_elem((8, 8), (1.0_f64 - 0.62 * 0.62 - 0.11 * 0.11).sqrt()),
    }
}

const DEM_SPACING_DEG: f64 = 0.000_25;

const DEM_FIELDS: [&str; 4] = [
    "dem_grid_spacing_x",
    "dem_grid_spacing_y",
    "dem_grid_spacing_units",
    "dem_vertical_datum",
];

/// Synthetic single-band DEM with a known geotransform and CRS. EPSG 9707 is
/// `WGS 84 + EGM96 height` — a compound CRS whose vertical component is what the
/// DEM-identity fields must read.
fn write_dem(path: &Path, epsg: u32) {
    let _ = std::fs::remove_file(path);
    dolphin_io::write_raster(
        path,
        Array2::<f32>::zeros((8, 8)).view(),
        [-99.5, DEM_SPACING_DEG, 0.0, 19.5, 0.0, -DEM_SPACING_DEG],
        Some(epsg),
        None,
    )
    .unwrap();
}

fn cfg_with_dem(dem: &Path) -> DisplacementWorkflow {
    let mut cfg = cfg_with_inputs(&[fixtures().join("geomprov_ci_cslc.h5")]);
    cfg.correction_options.dem_file = Some(dem.to_path_buf());
    cfg
}

/// Contract: a DEM carrying a vertical CRS yields sourced grid spacing and the
/// vertical datum name read from the file — never inferred from the filename.
#[test]
fn dem_with_vertical_crs_sources_spacing_and_datum() {
    let dem = std::env::temp_dir().join("dolphin_geomprov_dem_compound.tif");
    write_dem(&dem, 9707);
    let cfg = cfg_with_dem(&dem);

    let _hdf5 = hdf5_guard();
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.dem_grid_spacing_x, Some(DEM_SPACING_DEG));
    assert_eq!(prov.dem_grid_spacing_y, Some(DEM_SPACING_DEG));
    assert_eq!(prov.dem_grid_spacing_units.as_deref(), Some("degree"));
    assert_eq!(prov.dem_vertical_datum.as_deref(), Some("EGM96 height"));
    for field in DEM_FIELDS {
        assert!(sourced(&prov, field), "{field} not sourced");
    }
    let Some(FieldProvenance::Sourced { source_files, .. }) =
        prov.geometry_provenance.fields.get("dem_vertical_datum")
    else {
        panic!("dem_vertical_datum not sourced");
    };
    assert_eq!(source_files, &["dolphin_geomprov_dem_compound.tif"]);
}

/// Contract: a DEM with no vertical CRS keeps its grid spacing sourced and marks
/// the datum explicitly absent rather than defaulting it to an ellipsoidal claim.
#[test]
fn dem_without_vertical_crs_leaves_the_datum_absent() {
    let dem = std::env::temp_dir().join("dolphin_geomprov_dem_horizontal.tif");
    write_dem(&dem, 4326);
    let cfg = cfg_with_dem(&dem);

    let _hdf5 = hdf5_guard();
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.dem_grid_spacing_x, Some(DEM_SPACING_DEG));
    assert_eq!(prov.dem_grid_spacing_units.as_deref(), Some("degree"));
    assert!(sourced(&prov, "dem_grid_spacing_x"));
    assert_eq!(prov.dem_vertical_datum, None);
    assert!(
        absent_reason(&prov, "dem_vertical_datum").contains("no vertical CRS"),
        "reason: {}",
        absent_reason(&prov, "dem_vertical_datum")
    );
}

/// Contract: no DEM configured leaves every DEM field null with an explicit
/// reason — never silently omitted.
#[test]
fn no_dem_configured_marks_every_dem_field_absent() {
    let _hdf5 = hdf5_guard();
    let cfg = cfg_with_inputs(&[fixtures().join("geomprov_ci_cslc.h5")]);
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.dem_grid_spacing_x, None);
    assert_eq!(prov.dem_grid_spacing_y, None);
    assert_eq!(prov.dem_grid_spacing_units, None);
    assert_eq!(prov.dem_vertical_datum, None);
    for field in DEM_FIELDS {
        assert!(
            absent_reason(&prov, field).contains("no DEM configured"),
            "{field}: {}",
            absent_reason(&prov, field)
        );
    }
}

/// Minimal STATIC-shaped file carrying only `/identification` (the group the
/// consistency check reads).
fn write_static_identification(path: &Path, orbit_pass: &str, burst_id: &str) {
    let f = hdf5::File::create(path).unwrap();
    let g = f.create_group("identification").unwrap();
    for (key, value) in [
        ("orbit_pass_direction", orbit_pass),
        ("look_direction", "Right"),
        ("burst_id", burst_id),
        ("zero_doppler_start_time", "2014-04-03 00:00:00.000000"),
        ("zero_doppler_end_time", "2014-04-03 00:00:03.000000"),
    ] {
        let ascii = hdf5::types::FixedAscii::<64>::from_ascii(value).unwrap();
        g.new_dataset::<hdf5::types::FixedAscii<64>>()
            .create(key)
            .unwrap()
            .write_scalar(&ascii)
            .unwrap();
    }
}

/// Issue #131 / eo#483 Table 5: the caller's Copernicus GLO-30 assertion (DSM,
/// < 4 m LE90 absolute vertical accuracy, TanDEM-X acquisitions Dec 2010 –
/// Jan 2015, per the Copernicus DEM Product Handbook).
fn glo30_product() -> DemProduct {
    DemProduct {
        name: "Copernicus GLO-30 DEM 2023_1".into(),
        surface_model: Some(DemSurfaceModel::Dsm),
        vertical_accuracy: Some(DemVerticalAccuracy {
            value_m: 4.0,
            statistic: DemAccuracyStatistic::Le90,
        }),
        validity_epoch: Some("2010-12/2015-01".into()),
    }
}

const DEM_PRODUCT_FIELDS: [&str; 5] = [
    "dem_product_name",
    "dem_surface_model",
    "dem_vertical_accuracy_m",
    "dem_vertical_accuracy_statistic",
    "dem_validity_epoch",
];

/// Issue #131: the asserted DEM product is recorded verbatim (exact equality —
/// no arithmetic touches it), attributed to the config, never to the raster.
#[test]
fn asserted_dem_product_is_recorded_verbatim() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.correction_options.dem_file = Some(PathBuf::from("/aux/glo30_dem.tif"));
    cfg.correction_options.dem_product = Some(glo30_product());
    let prov = assemble_geometry_provenance(&cfg, None);

    assert_eq!(prov.schema, "dolphinrust-geometry-provenance/8");
    assert_eq!(prov.method_version, "8.0.0");
    assert_eq!(
        prov.dem_product_name.as_deref(),
        Some("Copernicus GLO-30 DEM 2023_1")
    );
    assert_eq!(prov.dem_surface_model.as_deref(), Some("dsm"));
    assert_eq!(prov.dem_vertical_accuracy_m, Some(4.0));
    assert_eq!(
        prov.dem_vertical_accuracy_statistic.as_deref(),
        Some("le90")
    );
    assert_eq!(prov.dem_validity_epoch.as_deref(), Some("2010-12/2015-01"));
    for field in DEM_PRODUCT_FIELDS {
        let Some(FieldProvenance::Sourced {
            source_files,
            source_keys,
            method,
            ..
        }) = prov.geometry_provenance.fields.get(field)
        else {
            panic!("{field} not sourced");
        };
        assert_eq!(source_files, &["glo30_dem.tif".to_string()], "{field}");
        assert!(
            source_keys[0].starts_with("correction_options.dem_product."),
            "{field}: {source_keys:?}"
        );
        assert!(method.contains("caller-asserted"), "{field}: {method}");
    }
    let decoded: GeometryProvenance =
        serde_json::from_value(serde_json::to_value(&prov).unwrap()).unwrap();
    assert_eq!(decoded.dem_vertical_accuracy_m, Some(4.0));
    assert_eq!(decoded.dem_product_name, prov.dem_product_name);
}

/// Issue #131: no assertion means every product field is explicitly absent —
/// never inferred from the raster or defaulted — and omitted from the JSON.
#[test]
fn unasserted_dem_product_is_absent_and_omitted() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.correction_options.dem_file = Some(PathBuf::from("/aux/glo30_dem.tif"));
    let prov = assemble_geometry_provenance(&cfg, None);
    assert_eq!(prov.dem_product_name, None);
    assert_eq!(prov.dem_surface_model, None);
    assert_eq!(prov.dem_vertical_accuracy_m, None);
    assert_eq!(prov.dem_vertical_accuracy_statistic, None);
    assert_eq!(prov.dem_validity_epoch, None);
    let value = serde_json::to_value(&prov).unwrap();
    for field in DEM_PRODUCT_FIELDS {
        assert!(
            absent_reason(&prov, field).contains("correction_options.dem_product"),
            "{field}"
        );
        assert!(!value.as_object().unwrap().contains_key(field), "{field}");
    }
}

/// Issue #131: a name-only assertion records the name and marks each
/// unasserted attribute absent under its own config key.
#[test]
fn partial_dem_product_marks_only_unasserted_fields_absent() {
    let mut cfg = DisplacementWorkflow::default();
    cfg.correction_options.nisar_ellipsoidal_dem_file = Some(PathBuf::from("/aux/nisar_dem.tif"));
    cfg.correction_options.dem_product = Some(DemProduct {
        surface_model: None,
        vertical_accuracy: None,
        validity_epoch: None,
        ..glo30_product()
    });
    let prov = assemble_geometry_provenance(&cfg, None);
    assert!(sourced(&prov, "dem_product_name"));
    assert_eq!(
        prov.dem_product_name.as_deref(),
        Some("Copernicus GLO-30 DEM 2023_1")
    );
    assert!(absent_reason(&prov, "dem_surface_model").contains("surface_model"));
    assert!(absent_reason(&prov, "dem_vertical_accuracy_m").contains("vertical_accuracy"));
    assert!(absent_reason(&prov, "dem_vertical_accuracy_statistic").contains("vertical_accuracy"));
    assert!(absent_reason(&prov, "dem_validity_epoch").contains("validity_epoch"));
}

/// Records written before issue #131 deserialize with the product fields absent.
#[test]
fn provenance_v7_without_dem_product_still_deserializes() {
    let v7 = serde_json::json!({
        "schema": "dolphinrust-geometry-provenance/7",
        "method_version": "7.0.0",
        "orbit_direction": null,
        "incidence_angle_deg": null,
        "incidence_angle_spread_deg": null,
        "incidence_angle_min_deg": null,
        "incidence_angle_max_deg": null,
        "heading_deg": null,
        "native_range_spacing_m": null,
        "native_azimuth_spacing_m": null,
        "acquisition_time_of_day_utc_s": null,
        "phase_linking_coherence": null,
        "phase_similarity": null,
        "decomposition_geometry_complete": false,
        "geometry_provenance": {"method_version": "7.0.0", "fields": {}}
    });
    let decoded: GeometryProvenance = serde_json::from_value(v7).unwrap();
    assert_eq!(decoded.dem_product_name, None);
    assert_eq!(decoded.dem_vertical_accuracy_m, None);
}

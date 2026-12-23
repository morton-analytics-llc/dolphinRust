//! Contract tests for the workflow config tree.
//!
//! Defaults must match dolphin's pydantic `DisplacementWorkflow`, enum strings
//! must match dolphin's YAML values, a real dolphin YAML (including option
//! groups we don't model) must deserialize, and our own emit must round-trip.

use dolphin_core::config::{
    CompressedSlcPlan, DemAccuracyStatistic, DemProduct, DemSurfaceModel, DemVerticalAccuracy,
    DisplacementWorkflow, InputType, ShpMethod, TimeseriesMethod, UnwrapMethod,
};

#[test]
fn defaults_match_dolphin() {
    let c = DisplacementWorkflow::default();
    assert_eq!(c.phase_linking.ministack_size, 15);
    assert_eq!(c.phase_linking.max_num_compressed, 10);
    assert_eq!(c.phase_linking.half_window.y, 7);
    assert_eq!(c.phase_linking.half_window.x, 14);
    assert_eq!(c.phase_linking.shp_method, ShpMethod::Glrt);
    assert_eq!(c.phase_linking.shp_alpha, 0.001);
    assert_eq!(
        c.phase_linking.compressed_slc_plan,
        CompressedSlcPlan::AlwaysFirst
    );
    assert!(c.phase_linking.write_crlb);
    assert!(!c.phase_linking.write_closure_phase);
    assert!(!c.phase_linking.calc_average_coh);
    assert_eq!(c.ps_options.amp_dispersion_threshold, 0.25);
    assert_eq!(c.timeseries_options.method, TimeseriesMethod::L1);
    assert_eq!(c.timeseries_options.correlation_threshold, 0.2);
    assert_eq!(c.timeseries_options.block_shape, (256, 256));
    assert!(c.timeseries_options.use_coherence_weights);
    assert!(!c.timeseries_options.write_posterior_uncertainty);
    assert!(!c.timeseries_options.write_velocity_uncertainty);
    assert_eq!(c.output_options.strides.y, 1);
    assert_eq!(c.output_options.strides.x, 1);
    assert_eq!(c.output_options.overview_levels, vec![4, 8, 16, 32, 64]);
    // Deliberate divergence from dolphin's `snaphu` default: dolphinRust defaults
    // to the in-process clean-room Native unwrapper (SNAPHU-parity <=0.5%,
    // IP-clean). `unwrap_method: snaphu` restores the dolphin backend.
    assert_eq!(c.unwrap_options.unwrap_method, UnwrapMethod::Native);
    assert_eq!(c.unwrap_options.snaphu_options.init_method, "mcf");
    assert_eq!(c.unwrap_options.snaphu_options.cost, "smooth");
    assert_eq!(c.worker_settings.block_shape, (512, 512));
}

#[test]
fn empirical_source_factor_defaults_are_frozen() {
    let source = DisplacementWorkflow::default()
        .phase_linking
        .empirical_source_factor;
    assert_eq!(source.half_window.y, 7);
    assert_eq!(source.half_window.x, 14);
    assert_eq!(source.shrinkage_alpha, 0.1);
    assert_eq!(source.relative_diagonal_floor, 1e-8);
}

#[test]
fn pinned_preprocess_default_matches_dolphin_v035() {
    assert_eq!(
        DisplacementWorkflow::default()
            .unwrap_options
            .preprocess_options
            .interpolation_cor_threshold,
        0.3
    );
}

#[test]
fn enum_yaml_values_match_dolphin() {
    assert_eq!(
        serde_yaml::to_string(&ShpMethod::Glrt).unwrap().trim(),
        "glrt"
    );
    assert_eq!(serde_yaml::to_string(&ShpMethod::Ks).unwrap().trim(), "ks");
    assert_eq!(
        serde_yaml::to_string(&CompressedSlcPlan::AlwaysFirst)
            .unwrap()
            .trim(),
        "always_first"
    );
    assert_eq!(
        serde_yaml::to_string(&UnwrapMethod::Snaphu).unwrap().trim(),
        "snaphu"
    );
    assert_eq!(
        serde_yaml::to_string(&UnwrapMethod::Tophu).unwrap().trim(),
        "tophu"
    );
    assert_eq!(
        serde_yaml::to_string(&UnwrapMethod::Native).unwrap().trim(),
        "native"
    );
    assert_eq!(
        serde_yaml::from_str::<UnwrapMethod>("native").unwrap(),
        UnwrapMethod::Native
    );
    assert_eq!(
        serde_yaml::to_string(&TimeseriesMethod::L1).unwrap().trim(),
        "L1"
    );
}

#[test]
fn default_config_round_trips() {
    let original = DisplacementWorkflow::default();
    original.validate_supported_options().unwrap();
    let yaml = original.to_yaml().unwrap();
    let parsed = DisplacementWorkflow::from_yaml(&yaml).unwrap();
    assert_eq!(original, parsed);
    parsed.validate_supported_options().unwrap();
}

#[test]
fn compatibility_only_values_still_round_trip_before_runtime_validation() {
    let mut original = DisplacementWorkflow::default();
    original.worker_settings.threads_per_worker = 6;
    original.unwrap_options.preprocess_options.alpha = 0.75;

    let yaml = original.to_yaml().unwrap();
    let parsed = DisplacementWorkflow::from_yaml(&yaml).unwrap();
    assert_eq!(parsed, original);
    let error = parsed.validate_supported_options().unwrap_err().to_string();
    assert!(error.contains("unwrap_options.preprocess_options.alpha"));
}

/// dolphin v0.43.0 (PR #744) `InterferogramNetwork.compressed_reference_anchor`:
/// default `false`, a dolphin YAML that sets it deserializes and round-trips,
/// and a non-default value is refused by name before any run (issue #286).
#[test]
fn compressed_reference_anchor_matches_dolphin_v043_and_round_trips() {
    let defaults = DisplacementWorkflow::default();
    assert!(!defaults.interferogram_network.compressed_reference_anchor);
    let yaml = defaults.to_yaml().unwrap();
    assert!(yaml.contains("compressed_reference_anchor: false"));

    let dolphin_v043 = r#"
cslc_file_list: [/data/a.h5, /data/b.h5, /data/c.h5]
interferogram_network:
  indexes: [[0, 1], [1, 2]]
  compressed_reference_anchor: true
"#;
    let parsed = DisplacementWorkflow::from_yaml(dolphin_v043).unwrap();
    assert!(parsed.interferogram_network.compressed_reference_anchor);
    let reparsed = DisplacementWorkflow::from_yaml(&parsed.to_yaml().unwrap()).unwrap();
    assert_eq!(reparsed, parsed);
    let error = reparsed
        .validate_supported_options()
        .unwrap_err()
        .to_string();
    assert!(error.contains("interferogram_network.compressed_reference_anchor"));
}

/// Forward divergence: `input_options.input_type` is dolphinRust-only. A legacy
/// dolphin YAML (no `input_type`) defaults to the in-house CSLC built from raw
/// Sentinel-1 (`l1_cslc`); OPERA CSLC needs an explicit `opera_cslc`; a NISAR
/// config must parse `nisar_gslc` and round-trip. The enum string is
/// `snake_case`.
#[test]
fn input_type_round_trips_and_defaults_to_raw_l1() {
    assert_eq!(
        DisplacementWorkflow::default().input_options.input_type,
        InputType::L1Cslc
    );
    assert_eq!(
        serde_yaml::to_string(&InputType::NisarGslc).unwrap().trim(),
        "nisar_gslc"
    );
    assert_eq!(
        serde_yaml::to_string(&InputType::L1Cslc).unwrap().trim(),
        "l1_cslc"
    );

    // Legacy dolphin YAML with no input_type → raw-derived default.
    let legacy = DisplacementWorkflow::from_yaml("cslc_file_list: [/data/a.h5]").unwrap();
    assert_eq!(legacy.input_options.input_type, InputType::L1Cslc);
    let backtest = DisplacementWorkflow::from_yaml(
        "input_options:\n  input_type: opera_cslc\ncslc_file_list: [/data/a.h5]",
    )
    .unwrap();
    assert_eq!(backtest.input_options.input_type, InputType::OperaCslc);

    // A NISAR config parses and round-trips with the L-band wavelength + grid path.
    let yaml = r#"
input_options:
  input_type: nisar_gslc
  subdataset: /science/LSAR/GSLC/grids/frequencyA/HH
  wavelength: 0.238403545
cslc_file_list: [/data/nisar_20240601.h5]
"#;
    let c = DisplacementWorkflow::from_yaml(yaml).unwrap();
    assert_eq!(c.input_options.input_type, InputType::NisarGslc);
    assert_eq!(
        c.input_options.subdataset.as_deref(),
        Some("/science/LSAR/GSLC/grids/frequencyA/HH")
    );
    assert_eq!(c.input_options.wavelength, Some(0.238_403_545));
    let reparsed = DisplacementWorkflow::from_yaml(&c.to_yaml().unwrap()).unwrap();
    assert_eq!(reparsed, c, "NISAR config round-trips");
}

/// A dolphin-style YAML: partial fields set, plus the `tophu_options` solver
/// block. Modeled fields (now including `tophu_options`) must parse; unspecified
/// fields must take dolphin defaults; the YAML must round-trip.
#[test]
fn real_dolphin_yaml_deserializes_with_defaults() {
    let yaml = r#"
cslc_file_list:
  - /data/t087_burst01_20200101.h5
  - /data/t087_burst01_20200113.h5
phase_linking:
  ministack_size: 20
  half_window:
    y: 11
    x: 5
  write_crlb: false
  write_closure_phase: true
  calc_average_coh: true
output_options:
  strides:
    y: 6
    x: 3
unwrap_options:
  unwrap_method: spurt
  tophu_options:
    ntiles: [2, 2]
    downsample_factor: [3, 3]
work_directory: /work/run1
"#;
    let c = DisplacementWorkflow::from_yaml(yaml).unwrap();

    // Explicitly-set fields.
    assert_eq!(c.cslc_file_list.len(), 2);
    assert_eq!(c.phase_linking.ministack_size, 20);
    assert_eq!(c.phase_linking.half_window.y, 11);
    assert_eq!(c.phase_linking.half_window.x, 5);
    assert_eq!(c.output_options.strides.y, 6);
    assert_eq!(c.output_options.strides.x, 3);
    assert!(
        !c.phase_linking.write_crlb,
        "explicit write_crlb: false parsed"
    );
    assert!(
        c.phase_linking.write_closure_phase,
        "write_closure_phase: true parsed"
    );
    assert!(
        c.phase_linking.calc_average_coh,
        "calc_average_coh: true parsed"
    );
    assert_eq!(c.unwrap_options.unwrap_method, UnwrapMethod::Spurt);
    assert_eq!(c.unwrap_options.tophu_options.ntiles, (2, 2));
    assert_eq!(c.unwrap_options.tophu_options.downsample_factor, (3, 3));

    // The quality flags survive a serialize → parse round-trip.
    let reparsed = DisplacementWorkflow::from_yaml(&c.to_yaml().unwrap()).unwrap();
    assert_eq!(
        reparsed, c,
        "real dolphin YAML round-trips with quality flags"
    );

    // Unspecified fields fall back to dolphin defaults.
    assert_eq!(c.phase_linking.max_num_compressed, 10);
    assert_eq!(c.ps_options.amp_dispersion_threshold, 0.25);
    assert_eq!(c.timeseries_options.method, TimeseriesMethod::L1);
    assert_eq!(c.unwrap_options.snaphu_options.init_method, "mcf");
}

/// A dolphin `correction_options` block (dolphin's `ionosphere_files` /
/// `geometry_files` / `dem_file` names) deserializes into [`CorrectionOptions`],
/// and corrections are off by default. The dolphinRust-only `troposphere_files`
/// forward divergence parses alongside.
#[test]
fn dolphin_correction_options_round_trips() {
    // Default: corrections disabled (no files).
    let bare = DisplacementWorkflow::default();
    assert!(!bare.correction_options.is_enabled(), "off by default");
    assert_eq!(bare.correction_options.incidence_angle_deg, 37.0);

    let yaml = r#"
work_directory: /work/run1
correction_options:
  ionosphere_files:
    - /aux/jplg0010.23i
    - /aux/jplg0130.23i
  geometry_files:
    - /aux/los_east.tif
  dem_file: /aux/dem.tif
  troposphere_files:
    - /aux/l4_20230101.nc
    - /aux/l4_20230113.nc
"#;
    let c = DisplacementWorkflow::from_yaml(yaml).unwrap();
    assert_eq!(c.correction_options.ionosphere_files.len(), 2);
    assert_eq!(c.correction_options.geometry_files.len(), 1);
    assert_eq!(
        c.correction_options.dem_file.as_deref(),
        Some(std::path::Path::new("/aux/dem.tif"))
    );
    assert_eq!(c.correction_options.troposphere_files.len(), 2);
    assert!(c.correction_options.is_enabled(), "files → enabled");
    // Round-trips through serialize → parse.
    let reparsed = DisplacementWorkflow::from_yaml(&c.to_yaml().unwrap()).unwrap();
    assert_eq!(reparsed, c, "correction_options round-trips");
}

/// #165: `glrt` is dolphin's whole-stack test and stays the default;
/// `glrt_ministack` names the earlier per-ministack behaviour.
#[test]
fn glrt_ministack_is_a_separate_shp_method() {
    assert_eq!(
        serde_yaml::to_string(&ShpMethod::GlrtMinistack)
            .unwrap()
            .trim(),
        "glrt_ministack"
    );
    let parsed =
        DisplacementWorkflow::from_yaml("phase_linking:\n  shp_method: glrt_ministack\n").unwrap();
    assert_eq!(parsed.phase_linking.shp_method, ShpMethod::GlrtMinistack);
    assert_eq!(
        DisplacementWorkflow::default().phase_linking.shp_method,
        ShpMethod::Glrt
    );
}

/// #109: `glrt_shape` is an opt-in SHP method; `glrt` stays the default.
#[test]
fn glrt_shape_is_an_opt_in_shp_method() {
    assert_eq!(
        serde_yaml::to_string(&ShpMethod::GlrtShape).unwrap().trim(),
        "glrt_shape"
    );
    let parsed =
        DisplacementWorkflow::from_yaml("phase_linking:\n  shp_method: glrt_shape\n").unwrap();
    assert_eq!(parsed.phase_linking.shp_method, ShpMethod::GlrtShape);
    let reparsed = DisplacementWorkflow::from_yaml(&parsed.to_yaml().unwrap()).unwrap();
    assert_eq!(reparsed, parsed);
}

/// #232: PS is opt-in; its dependent options are refused while it is off, and
/// covariance capture refuses it until PS cells have an operator form.
#[test]
fn ps_options_are_opt_in_and_validated() {
    let defaults = DisplacementWorkflow::default();
    assert!(!defaults.ps_options.enabled, "PS is off by default");
    defaults.validate_supported_options().unwrap();

    let parsed =
        DisplacementWorkflow::from_yaml("ps_options:\n  enabled: true\n  amp_dispersion_threshold: 0.3\nphase_linking:\n  mask_input_ps: true\n")
            .unwrap();
    parsed.validate_supported_options().unwrap();

    let mut masked_without_ps = DisplacementWorkflow::default();
    masked_without_ps.phase_linking.mask_input_ps = true;
    assert!(masked_without_ps.validate_supported_options().is_err());

    let mut bad_threshold = parsed.clone();
    bad_threshold.ps_options.amp_dispersion_threshold = 0.0;
    assert!(bad_threshold.validate_supported_options().is_err());

    let mut with_capture = parsed;
    with_capture.phase_linking.write_covariance_operator = true;
    let message = with_capture
        .validate_supported_options()
        .unwrap_err()
        .to_string();
    assert!(message.contains("ps_options.enabled"), "{message}");
}

/// #131: `correction_options.dem_product` is the caller's assertion of the DEM
/// product identity. It parses from snake_case YAML, round-trips, is omitted
/// while unset, and is refused when blank, non-physical, or describing no DEM.
#[test]
fn dem_product_assertion_parses_and_is_validated() {
    let bare = DisplacementWorkflow::default();
    assert_eq!(bare.correction_options.dem_product, None);
    assert!(!bare.to_yaml().unwrap().contains("dem_product"));

    let yaml = r#"
correction_options:
  dem_file: /aux/glo30_dem.tif
  dem_product:
    name: Copernicus GLO-30 DEM 2023_1
    surface_model: dsm
    vertical_accuracy:
      value_m: 4.0
      statistic: le90
    validity_epoch: 2010-12/2015-01
"#;
    let parsed = DisplacementWorkflow::from_yaml(yaml).unwrap();
    let expected = DemProduct {
        name: "Copernicus GLO-30 DEM 2023_1".into(),
        surface_model: Some(DemSurfaceModel::Dsm),
        vertical_accuracy: Some(DemVerticalAccuracy {
            value_m: 4.0,
            statistic: DemAccuracyStatistic::Le90,
        }),
        validity_epoch: Some("2010-12/2015-01".into()),
    };
    assert_eq!(
        parsed.correction_options.dem_product,
        Some(expected.clone())
    );
    parsed.validate_supported_options().unwrap();
    let reparsed = DisplacementWorkflow::from_yaml(&parsed.to_yaml().unwrap()).unwrap();
    assert_eq!(reparsed, parsed);

    let three_dep_yaml = "correction_options:\n  dem_file: /aux/dem.tif\n  dem_product:\n    name: USGS 3DEP 1/3 arc-second\n    surface_model: dtm\n    vertical_accuracy: {value_m: 1.55, statistic: rmse}\n";
    let three_dep = DisplacementWorkflow::from_yaml(three_dep_yaml).unwrap();
    three_dep.validate_supported_options().unwrap();
    assert!(DisplacementWorkflow::from_yaml(
        "correction_options:\n  dem_product:\n    name: x\n    accuracy: 1.0\n"
    )
    .is_err());

    let refused = |edit: fn(&mut DisplacementWorkflow)| {
        let mut cfg = parsed.clone();
        edit(&mut cfg);
        cfg.validate_supported_options().unwrap_err().to_string()
    };
    assert!(refused(|cfg| cfg.correction_options.dem_file = None).contains("dem_file"));
    assert!(refused(|cfg| {
        cfg.correction_options.dem_product.as_mut().unwrap().name = "  ".into();
    })
    .contains("name"));
    assert!(refused(|cfg| {
        cfg.correction_options
            .dem_product
            .as_mut()
            .unwrap()
            .validity_epoch = Some(String::new());
    })
    .contains("validity_epoch"));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut cfg = parsed.clone();
        let product = cfg.correction_options.dem_product.as_mut().unwrap();
        product.vertical_accuracy.as_mut().unwrap().value_m = bad;
        let error = cfg.validate_supported_options().unwrap_err().to_string();
        assert!(error.contains("value_m"), "{bad}: {error}");
    }
}

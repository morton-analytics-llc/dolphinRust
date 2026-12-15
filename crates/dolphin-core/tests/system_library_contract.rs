//! Contract for the README claim (#285): the numerical crates build with a
//! pure-Rust dependency set, so only the I/O, unwrap, and workflow layers need
//! the system GDAL and HDF5 libraries.
//!
//! Each crate's normal and build dependency tree, with its default features, is
//! resolved by `cargo tree` and must not reach a binding crate that links one of
//! those libraries.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

/// The crates the README names as building without system libraries.
const NUMERICAL_CRATES: [&str; 7] = [
    "dolphin-core",
    "dolphin-phaselink",
    "dolphin-shp",
    "dolphin-ps",
    "dolphin-stack",
    "dolphin-timeseries",
    "dolphin-filtering",
];

/// Binding crates that link the README's system libraries (GDAL, HDF5).
const SYSTEM_LIBRARY_BINDINGS: [&str; 2] = ["gdal-sys", "hdf5-metno-sys"];

/// Package names in `crate_name`'s resolved normal and build dependency tree.
fn dependency_names(crate_name: &str) -> BTreeSet<String> {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    // No HDF5 file is open in this test process, so a plain spawn leaks no lock.
    #[allow(clippy::disallowed_methods)]
    let output = Command::new(env!("CARGO"))
        .current_dir(workspace_root)
        .args(["tree", "--offline", "--locked", "-p", crate_name])
        .args(["-e", "normal,build", "--prefix", "none", "--format", "{p}"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "cargo tree -p {crate_name} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_owned)
        .collect()
}

/// `crate_name -> binding` for each system-library binding in its tree.
fn system_library_bindings(crate_name: &str) -> Vec<String> {
    let names = dependency_names(crate_name);
    SYSTEM_LIBRARY_BINDINGS
        .iter()
        .filter(|binding| names.contains(**binding))
        .map(|binding| format!("{crate_name} -> {binding}"))
        .collect()
}

#[test]
fn numerical_crates_link_no_system_library() {
    let violations: Vec<String> = NUMERICAL_CRATES
        .iter()
        .flat_map(|crate_name| system_library_bindings(crate_name))
        .collect();
    assert!(
        violations.is_empty(),
        "numerical crates reach system-library bindings: {violations:?}"
    );
}

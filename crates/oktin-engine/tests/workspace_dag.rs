//! Chaos Test 10: Enforces the strict monotonic pure-engine workspace DAG.
//!
//! Verifies via `cargo metadata`:
//! - `oktin-tui` and `oktin-ctx` are permanently removed from the workspace.
//! - No backend crate depends on `oktin-engine` or `oktin-daemon`.
//! - `oktin-edge` does NOT depend on `oktin-daemon`.

use std::process::Command;

#[test]
fn test_strict_pure_engine_workspace_dag() {
    let output = Command::new(env!("CARGO"))
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .output()
        .expect("run cargo metadata");
    assert!(output.status.success(), "cargo metadata failed");
    let json = String::from_utf8(output.stdout).expect("utf8 metadata");

    assert!(
        !json.contains("\"name\":\"oktin-tui\""),
        "oktin-tui must not exist"
    );
    assert!(
        !json.contains("\"name\":\"oktin-ctx\""),
        "oktin-ctx must not exist"
    );

    let backend_crates = [
        "oktin-backend",
        "oktin-cuda",
        "oktin-rocm",
        "oktin-metal",
        "oktin-vulkan",
    ];
    for crate_name in backend_crates {
        let pkg_marker = format!("\"name\":\"{crate_name}\"");
        let start = json.find(&pkg_marker).expect("backend crate present");
        let slice_end = json[start..]
            .find("\"targets\"")
            .unwrap_or(json.len() - start);
        let deps_slice = &json[start..start + slice_end];
        assert!(
            !deps_slice.contains("\"name\":\"oktin-engine\""),
            "{crate_name} must not depend on oktin-engine"
        );
        assert!(
            !deps_slice.contains("\"name\":\"oktin-daemon\""),
            "{crate_name} must not depend on oktin-daemon"
        );
    }

    let edge_marker = "\"name\":\"oktin-edge\"";
    let edge_start = json.find(edge_marker).expect("oktin-edge present");
    let edge_end = json[edge_start..]
        .find("\"targets\"")
        .unwrap_or(json.len() - edge_start);
    let edge_slice = &json[edge_start..edge_start + edge_end];
    assert!(
        !edge_slice.contains("\"name\":\"oktin-daemon\""),
        "oktin-edge must not depend on oktin-daemon"
    );
}

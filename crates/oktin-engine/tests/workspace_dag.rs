//! Chaos Test 10: Enforces the strict monotonic pure-engine workspace DAG.
//!
//! Verifies via `cargo metadata`:
//! - `oktin-tui` and `oktin-ctx` are permanently removed from the workspace.
//! - No backend crate has a runtime dependency on `oktin-engine`, `oktin-daemon`, or `oktin-core`.
//! - `oktin-edge` does NOT have a runtime dependency on `oktin-daemon`.

use std::process::Command;

fn non_dev_deps_for_package<'a>(json: &'a str, crate_name: &str) -> Vec<&'a str> {
    let pkg_marker = format!("\"name\":\"{crate_name}\",\"version\":");
    let pkg_start = json
        .find(&pkg_marker)
        .unwrap_or_else(|| panic!("package {crate_name} present in cargo metadata"));
    let pkg_tail = &json[pkg_start..];
    let deps_key = "\"dependencies\":[";
    let deps_start = pkg_tail
        .find(deps_key)
        .unwrap_or_else(|| panic!("dependencies array present for {crate_name}"))
        + deps_key.len();
    let deps_tail = &pkg_tail[deps_start..];
    let deps_end = deps_tail
        .find("],\"targets\"")
        .unwrap_or_else(|| panic!("targets key follows dependencies for {crate_name}"));
    let deps_array = &deps_tail[..deps_end];

    let mut result = Vec::new();
    let mut depth = 0usize;
    let mut obj_start = None;
    let mut in_str = false;
    let mut escaped = false;

    for (idx, ch) in deps_array.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    obj_start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0
                    && let Some(start) = obj_start.take()
                {
                    let obj = &deps_array[start..=idx];
                    if !obj.contains("\"kind\":\"dev\"") {
                        result.push(obj);
                    }
                }
            }
            _ => {}
        }
    }
    result
}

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
        for dep in non_dev_deps_for_package(&json, crate_name) {
            assert!(
                !dep.contains("\"name\":\"oktin-engine\""),
                "{crate_name} must not depend on oktin-engine"
            );
            assert!(
                !dep.contains("\"name\":\"oktin-daemon\""),
                "{crate_name} must not depend on oktin-daemon"
            );
            assert!(
                !dep.contains("\"name\":\"oktin-core\""),
                "{crate_name} must not depend on oktin-core"
            );
        }
    }

    for dep in non_dev_deps_for_package(&json, "oktin-edge") {
        assert!(
            !dep.contains("\"name\":\"oktin-daemon\""),
            "oktin-edge must not depend on oktin-daemon"
        );
    }
}

#[test]
fn test_non_dev_deps_detects_forbidden_runtime_dep_and_ignores_dev() {
    let synthetic = r#"{"packages":[{"name":"oktin-fake","version":"0.1.0","dependencies":[{"name":"oktin-core","kind":null},{"name":"oktin-daemon","kind":"dev"}],"targets":[]}]}"#;
    let deps = non_dev_deps_for_package(synthetic, "oktin-fake");
    assert_eq!(
        deps.len(),
        1,
        "only non-dev dependencies should be returned"
    );
    assert!(
        deps[0].contains("\"name\":\"oktin-core\""),
        "runtime dependency on oktin-core must be detected"
    );
    assert!(
        !deps.iter().any(|d| d.contains("\"name\":\"oktin-daemon\"")),
        "dev dependency must be ignored"
    );
}

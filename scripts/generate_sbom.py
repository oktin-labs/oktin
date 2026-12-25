#!/usr/bin/env python3
"""Generate a CycloneDX 1.5 JSON SBOM from `cargo metadata --locked`.

Zero-dependency Python 3 stdlib script.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import uuid

CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"


def get_timestamp() -> str:
    """Return ISO-8601 UTC timestamp, honoring SOURCE_DATE_EPOCH if set."""
    epoch_raw = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch_raw:
        dt = datetime.fromtimestamp(int(epoch_raw), tz=timezone.utc)
    else:
        dt = datetime.now(tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def run_cargo_metadata() -> dict:
    """Execute `cargo metadata --locked --format-version 1` and parse JSON."""
    proc = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return json.loads(proc.stdout)


def make_component(pkg: dict, is_workspace: bool) -> dict:
    """Build a CycloneDX component object for a Cargo package."""
    name = pkg["name"]
    version = pkg["version"]
    source = pkg.get("source")
    purl = f"pkg:cargo/{name}@{version}" if source == CRATES_IO_SOURCE else None

    comp: dict = {
        "type": "application" if name == "oktin-daemon" else "library",
        "bom-ref": pkg["id"],
        "name": name,
        "version": version,
    }

    if purl:
        comp["purl"] = purl

    license_expr = pkg.get("license")
    if license_expr:
        comp["licenses"] = [{"expression": license_expr}]

    if is_workspace:
        comp["scope"] = "required"
    else:
        comp["scope"] = "required"

    return comp


def build_sbom(metadata: dict, release_version: str | None) -> dict:
    """Convert Cargo metadata JSON into a CycloneDX 1.5 JSON BOM."""
    workspace_members = set(metadata.get("workspace_members", []))
    packages_by_id = {pkg["id"]: pkg for pkg in metadata.get("packages", [])}

    resolve = metadata.get("resolve") or {}
    nodes = resolve.get("nodes", [])
    resolved_ids = {node["id"] for node in nodes} if nodes else set(packages_by_id)

    components = []
    for pkg_id in sorted(resolved_ids):
        pkg = packages_by_id.get(pkg_id)
        if not pkg:
            continue
        components.append(make_component(pkg, pkg_id in workspace_members))

    dependencies = []
    for node in sorted(nodes, key=lambda n: n["id"]):
        if node["id"] not in packages_by_id:
            continue
        dep_refs = sorted(
            {dep_id for dep_id in node.get("dependencies", []) if dep_id in packages_by_id}
        )
        dependencies.append({"ref": node["id"], "dependsOn": dep_refs})

    root_version = release_version or "workspace"
    if not release_version:
        for pkg_id in workspace_members:
            pkg = packages_by_id.get(pkg_id)
            if pkg and pkg.get("name") == "oktin-daemon":
                root_version = pkg["version"]
                break

    serial_seed = f"oktin:{root_version}:{len(components)}:{len(dependencies)}"
    serial_uuid = uuid.uuid5(uuid.NAMESPACE_URL, serial_seed)

    bom: dict = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{serial_uuid}",
        "version": 1,
        "metadata": {
            "timestamp": get_timestamp(),
            "tools": [
                {
                    "vendor": "oktin-labs",
                    "name": "scripts/generate_sbom.py",
                    "version": "1.0.0",
                }
            ],
            "component": {
                "type": "application",
                "name": "oktin",
                "version": root_version,
            },
        },
        "components": components,
        "dependencies": dependencies,
    }
    return bom


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a CycloneDX 1.5 JSON SBOM from cargo metadata --locked."
    )
    parser.add_argument(
        "--version",
        dest="version",
        default=None,
        help="Optional release version/tag (e.g. v0.1.3) for the root BOM component.",
    )
    args = parser.parse_args(argv)

    try:
        metadata = run_cargo_metadata()
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(exc.stderr)
        return exc.returncode or 1

    bom = build_sbom(metadata, args.version)
    json.dump(bom, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

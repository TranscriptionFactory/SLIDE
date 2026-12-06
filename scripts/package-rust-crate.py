#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["tomli-w==1.2.0"]
# ///
"""Stage the workspace CLI as one standalone crates.io source package."""

import argparse
import shutil
import subprocess
import tomllib
from pathlib import Path

import tomli_w


def manifest(directory):
    return tomllib.loads((directory / "Cargo.toml").read_text())


def merge_dependencies(destination, dependencies, shared):
    for name, spec in dependencies.items():
        if isinstance(spec, dict) and "path" in spec:
            continue  # The workspace libraries become private Rust modules.
        if isinstance(spec, dict) and spec.get("workspace"):
            spec = shared[name]
        spec = {"version": spec} if isinstance(spec, str) else spec.copy()
        features = spec.pop("features", [])
        existing = destination.setdefault(name, spec.copy())
        if {k: v for k, v in existing.items() if k != "features"} != spec:
            raise ValueError(f"Incompatible dependency declarations for {name}")
        if features:
            existing["features"] = sorted(set(existing.get("features", [])) | set(features))


def stage(root, destination):
    workspace = manifest(root)["workspace"]
    cli = Path("crates/slide-cli")
    solver = Path("crates/slide-dsdp")
    main_rs = cli / "src/main.rs"
    members = {Path(member): manifest(root / member) for member in workspace["members"]}
    modules = {
        member: config["package"]["name"].replace("-", "_")
        for member, config in members.items()
        if member != cli
    }
    package = dict(workspace["package"])
    cli_package = members[cli]["package"]
    package.update(
        name=cli_package["name"],
        description=cli_package["description"],
        license="MIT AND GPL-3.0-or-later",
        readme="README.md",
        publish=["crates-io"],
        include=["build.rs", "crates/**", "src/slide_py/dsdp_solver/**", "LICENSE", "README.md"],
    )
    dependencies = {}
    build_dependencies = {}
    destination.mkdir(parents=True, exist_ok=False)
    for member, config in members.items():
        merge_dependencies(dependencies, config.get("dependencies", {}), workspace["dependencies"])
        merge_dependencies(
            build_dependencies, config.get("build-dependencies", {}), workspace["dependencies"]
        )
        imports = [
            name.replace("-", "_")
            for name, spec in config.get("dependencies", {}).items()
            if isinstance(spec, dict) and "path" in spec
        ]
        for source in (root / member / "src").rglob("*.rs"):
            target = destination / source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if imports and source != root / main_rs:
                with target.open("a") as output:
                    output.write(
                        "\n#[allow(unused_imports)]\nuse crate::{" + ", ".join(imports) + "};\n"
                    )

    with (destination / main_rs).open("a") as main:
        for member, name in modules.items():
            # The executable uses a subset of each workspace library's public API.
            main.write("\n#[allow(dead_code, unused_imports)]")
            if member == solver:
                main.write("\n#[allow(unsafe_code)]")
            main.write(f'\n#[path = "../../{member.name}/src/lib.rs"]\nmod {name};\n')

    native = Path("src/slide_py/dsdp_solver")
    for directory, pattern in [("allc", "*.c"), ("allinclude", "*.h")]:
        path = native / "dsdp/C" / directory
        (destination / path).mkdir(parents=True)
        for source in (root / path).glob(pattern):
            shutil.copyfile(source, destination / path / source.name)
    for path in [
        native / "LICENSE",
        solver / "build.rs",
        solver / "src/diagonal.c",
        Path("LICENSE"),
        Path("README.md"),
        Path("Cargo.lock"),
    ]:
        shutil.copyfile(root / path, destination / path)
    (destination / "build.rs").write_text(
        '#[allow(dead_code)]\n#[path = "crates/slide-dsdp/build.rs"]\nmod dsdp;\n'
        'fn main() { dsdp::build(std::path::Path::new("crates/slide-dsdp")); }\n'
    )
    config = {
        "package": package,
        "workspace": {},
        "bin": [{"name": "slide", "path": main_rs.as_posix(), "test": False}],
        "lints": {"rust": {"unsafe_code": "deny"}},
        "dependencies": dependencies,
        "build-dependencies": build_dependencies,
    }
    (destination / "Cargo.toml").write_text(tomli_w.dumps(config))
    # Cargo retains pinned registry versions while removing private package entries.
    subprocess.run(["cargo", "tree", "--depth", "0"], cwd=destination, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory for the standalone crate")
    stage(Path(__file__).resolve().parents[1], parser.parse_args().destination.resolve())

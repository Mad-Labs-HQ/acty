"""Check every locked dependency and require actionable RustSec exceptions."""

import json
import subprocess
import tempfile
import tomllib
from pathlib import Path


def check_policy():
    config = tomllib.loads(Path("deny.toml").read_text())
    policy = config["advisories"]
    if policy.get("disable-yank-checking", False) is not False:
        raise SystemExit("deny.toml requires advisories.disable-yank-checking = false")
    # cargo-deny also accepts the legacy top-level exclude setting.
    if config.get("graph", {}).get("exclude") or config.get("exclude"):
        raise SystemExit("deny.toml requires empty graph.exclude and top-level exclude")
    for key, required in {
        "unused-ignored-advisory": "deny",
        "patched": "deny",
        "yanked": "deny",
        "unmaintained": "all",
        "unsound": "all",
    }.items():
        if policy.get(key) != required:
            raise SystemExit(f"deny.toml requires advisories.{key} = '{required}'")
    for entry in policy.get("ignore", []):
        if not isinstance(entry, dict) or not entry.get("id"):
            raise SystemExit(
                "deny.toml requires an advisory ID and reason per exception"
            )
        why, _, removal = entry.get("reason", "").partition("Remove when ")
        if not why.strip() or not removal.strip():
            raise SystemExit(
                f"{entry['id']} needs a reason followed by 'Remove when ...'"
            )


def main():
    check_policy()
    version = tomllib.loads(Path(".config/gate-tools.toml").read_text())["versions"][
        "cargo-deny"
    ]
    try:
        installed = subprocess.check_output(
            ["cargo-deny", "--version"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        installed = "unavailable"
    if installed != f"cargo-deny {version}":
        raise SystemExit(
            f"Found {installed}. Run cargo install cargo-deny --locked --version {version}"
        )

    # cargo-deny reads the local index for yanks and compatible fixes. Refresh
    # it even on warm builders, without writing the proposed lockfile changes.
    subprocess.run(["cargo", "update", "--dry-run", "--quiet"], check=True)
    with tempfile.TemporaryDirectory() as directory:
        graph = Path(directory) / "metadata.json"
        with graph.open("wb") as output:
            subprocess.run(
                [
                    "cargo",
                    "metadata",
                    "--format-version",
                    "1",
                    "--locked",
                    "--all-features",
                ],
                stdout=output,
                check=True,
            )
        metadata = json.loads(graph.read_text())
        packages = metadata["packages"]
        resolved = {(p["name"], p["version"], p["source"]) for p in packages}
        for package in tomllib.loads(Path("Cargo.lock").read_text())["package"]:
            key = package["name"], package["version"], package.get("source")
            if key not in resolved:
                raise SystemExit(f"Locked package missing from Cargo metadata: {key}")
        # Cargo resolves weak optional features into the lockfile even when
        # no active edge reaches them. Give the advisory scan every package
        # as a root, preserving dependency requirements for patch detection.
        metadata["workspace_members"] = [package["id"] for package in packages]
        graph.write_text(json.dumps(metadata))
        result = subprocess.run(
            [
                "cargo",
                "deny",
                "--workspace",
                "--all-features",
                "--locked",
                "--metadata-path",
                str(graph),
                "--config",
                "deny.toml",
                "check",
                "advisories",
                "--deny",
                "warnings",
            ]
        )
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

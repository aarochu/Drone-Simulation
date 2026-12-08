"""Record the locked simulation setup to sim/sim_manifest.json.

Captures the PX4 tag/SHA, the gz models submodule (X500 assets), Gazebo and toolchain package
versions, OS, Python and MAVSDK versions. All experiment runs use the recorded setup; rerun
after any change to the flight stack and commit the result with the smoke evidence.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PX4_DIR = Path(os.environ.get("PX4_HOME", Path.home() / "px4")) / "PX4-Autopilot"

APT_PACKAGES = [
    "gz-jetty",
    "gz-tools2",
    "libgz-sim10-dev",
    "libgz-transport15-dev",
    "libgz-msgs12-dev",
    "libopencv-dev",
    "cmake",
    "ninja-build",
    "gcc",
    "g++",
]


def run(*cmd: str, cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def apt_versions() -> dict[str, str | None]:
    out = {}
    for pkg in APT_PACKAGES:
        try:
            out[pkg] = run("dpkg-query", "-W", "-f=${Version}", pkg)
        except subprocess.CalledProcessError:
            out[pkg] = None
    return out


def os_release() -> dict[str, str]:
    fields = dict(
        line.split("=", 1)
        for line in Path("/etc/os-release").read_text().splitlines()
        if "=" in line
    )
    return {k: fields[k].strip('"') for k in ("PRETTY_NAME", "VERSION_ID", "VERSION_CODENAME")}


def main() -> None:
    gz_models = run("git", "submodule", "status", "Tools/simulation/gz", cwd=PX4_DIR).split()[0]
    manifest = {
        "recorded_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "px4": {
            "tag": run("git", "describe", "--tags", "--exact-match", cwd=PX4_DIR),
            "sha": run("git", "rev-parse", "HEAD", cwd=PX4_DIR),
            "gz_models_submodule_sha": gz_models.lstrip("+-U"),
            "airframe": "gz_x500 (SYS_AUTOSTART 4001), upstream, unmodified",
        },
        "gazebo": {"gz_sim_version": run("gz", "sim", "--versions")},
        "apt_packages": apt_versions(),
        "os": {**os_release(), "kernel": platform.release(), "arch": platform.machine()},
        "python": {"version": platform.python_version(), "mavsdk": version("mavsdk")},
    }
    out = REPO / "sim" / "sim_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

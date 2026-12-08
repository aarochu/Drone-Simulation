#!/usr/bin/env bash
# System packages for PX4 SITL + Gazebo. Needs sudo; run once.
#
# PX4's Tools/setup/ubuntu.sh targets 22.04/24.04 and installs Gazebo Harmonic, which has no
# Ubuntu 26.04 packages. PX4 v1.18 builds against Gazebo Jetty (gz-transport15), which OSRF
# publishes for 26.04, so this script mirrors ubuntu.sh's package list with gz-jetty instead.
# PX4's Python build requirements are installed into a venv by setup_px4.sh, not system pip.
set -euo pipefail

FOOTPRINT_LOG="$(cd "$(dirname "$0")" && pwd)/footprint.log"
free_kb() { df --output=avail -k / | tail -1 | tr -d ' '; }
before=$(free_kb)

. /etc/os-release
echo "[install] Ubuntu ${VERSION_ID} (${VERSION_CODENAME})"

sudo apt-get update -y --quiet
sudo DEBIAN_FRONTEND=noninteractive apt-get -y --quiet --no-install-recommends install \
	build-essential ccache cmake file g++ gcc gdb git make ninja-build \
	libssl-dev libxml2-dev libxml2-utils \
	python3 python3-dev rsync unzip zip wget curl lsb-release gnupg ca-certificates \
	bc dmidecode libeigen3-dev libunwind-dev cppzmq-dev pkg-config protobuf-compiler \
	libopencv-dev
# libopencv-dev: required by PX4's gz optical_flow plugin at configure time. GStreamer (camera
# streaming plugin) is optional in PX4's CMake and not needed here, so it is skipped.

# Gazebo apt repository (OSRF)
if [[ ! -f /etc/apt/sources.list.d/gazebo-stable.list ]]; then
	sudo wget -q https://packages.osrfoundation.org/gazebo.gpg \
		-O /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
	echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable ${VERSION_CODENAME} main" |
		sudo tee /etc/apt/sources.list.d/gazebo-stable.list >/dev/null
	sudo apt-get update -y --quiet
fi
sudo DEBIAN_FRONTEND=noninteractive apt-get -y --quiet --no-install-recommends install gz-jetty

# Regenerable download cache
sudo apt-get clean

after=$(free_kb)
used_mb=$(((before - after) / 1024))
{
	echo "$(date -u +%FT%TZ) install_system_deps: ${used_mb} MB used, $((after / 1024 / 1024)) GB free"
} | tee -a "$FOOTPRINT_LOG"
gz sim --versions || true

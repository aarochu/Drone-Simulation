#!/usr/bin/env bash
# Clone the pinned PX4 release, create its Python build venv, and build SITL. No sudo.
#
#   PX4_HOME   where the checkout and venv live (default: ~/px4)
#   PX4_REF    PX4 tag to pin (default: v1.18.0)
set -euo pipefail

PX4_HOME="${PX4_HOME:-$HOME/px4}"
PX4_REF="${PX4_REF:-v1.18.0}"
PX4_DIR="$PX4_HOME/PX4-Autopilot"
VENV="$PX4_HOME/venv"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
FOOTPRINT_LOG="$(cd "$(dirname "$0")" && pwd)/footprint.log"
free_kb() { df --output=avail -k "$PX4_HOME" | tail -1 | tr -d ' '; }

mkdir -p "$PX4_HOME"
before=$(free_kb)
if ((before < 20 * 1024 * 1024)); then
	echo "[setup_px4] only $((before / 1024 / 1024)) GB free under $PX4_HOME; plan targets 25-30 GB" >&2
	exit 1
fi

if [[ ! -d "$PX4_DIR/.git" ]]; then
	echo "[setup_px4] cloning PX4 $PX4_REF into $PX4_DIR"
	git clone --branch "$PX4_REF" --depth 1 --recurse-submodules --shallow-submodules \
		https://github.com/PX4/PX4-Autopilot.git "$PX4_DIR"
else
	echo "[setup_px4] using existing checkout $PX4_DIR ($(git -C "$PX4_DIR" describe --tags --always))"
fi
# PX4 derives its version from tags; a shallow clone of a tag keeps it.
git -C "$PX4_DIR" describe --tags --exact-match >/dev/null

if [[ ! -x "$VENV/bin/python" ]]; then
	"$UV" venv --python 3.12 "$VENV"
fi
VIRTUAL_ENV="$VENV" "$UV" pip install --quiet -r "$PX4_DIR/Tools/setup/requirements.txt"

echo "[setup_px4] building px4_sitl_default"
(
	export PATH="$VENV/bin:$PATH"
	cd "$PX4_DIR"
	make px4_sitl_default
)
if ! grep -q "gz-transport" "$PX4_DIR/build/px4_sitl_default/CMakeCache.txt"; then
	echo "[setup_px4] WARNING: gz-transport not found at configure time; gz_bridge was not built" >&2
fi

"$UV" cache prune --quiet || true
after=$(free_kb)
echo "$(date -u +%FT%TZ) setup_px4 ($PX4_REF): $(((before - after) / 1024)) MB used," \
	"$((after / 1024 / 1024)) GB free; checkout+build $(du -sh "$PX4_DIR" | cut -f1)," \
	"venv $(du -sh "$VENV" | cut -f1)" | tee -a "$FOOTPRINT_LOG"

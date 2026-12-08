#!/usr/bin/env bash
# Launch headless PX4 SITL with the upstream X500, run the smoke flight, tear everything down.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PX4_HOME="${PX4_HOME:-$HOME/px4}"
PX4_DIR="$PX4_HOME/PX4-Autopilot"
VENV="$PX4_HOME/venv"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
OUT="$REPO/runs/sitl-smoke-$(date -u +%Y%m%dT%H%M%SZ)"

[[ -x "$PX4_DIR/build/px4_sitl_default/bin/px4" ]] || {
	echo "PX4 SITL not built; run 'make px4-setup' first" >&2
	exit 1
}
if pgrep -x px4 >/dev/null || pgrep -x gz-sim-main >/dev/null; then
	echo "A px4 or gz sim process is already running; stop it first" >&2
	exit 1
fi

mkdir -p "$OUT"
echo "[sitl-smoke] starting PX4 SITL (headless gz_x500); log: $OUT/px4.log"
# PX4's interactive shell exits on EOF, so feed it a stdin that stays open.
setsid bash -c "sleep infinity | PATH='$VENV/bin:$PATH' HEADLESS=1 make -C '$PX4_DIR' px4_sitl gz_x500" \
	>"$OUT/px4.log" 2>&1 &
PX4_PGID=$!

cleanup() {
	echo "[sitl-smoke] stopping PX4 and Gazebo"
	kill -TERM -- "-$PX4_PGID" 2>/dev/null || true
	sleep 2
	kill -KILL -- "-$PX4_PGID" 2>/dev/null || true
	pkill -x gz-sim-main 2>/dev/null || true
}
trap cleanup EXIT

status=0
"$UV" run --project "$REPO" --group sim python "$REPO/sim/smoke/sitl_flight.py" --out "$OUT" ||
	status=$?
exit $status

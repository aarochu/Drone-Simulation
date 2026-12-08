.PHONY: check test lint world-smoke sim-deps px4-setup sitl-smoke sim-manifest adapter evaluate-smoke-px4 benchmark-final viewer watch

UV ?= $(shell command -v uv || echo $(HOME)/.local/bin/uv)

check: lint test world-smoke

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

world-smoke:
	$(UV) run ballcatch world-smoke

# --- PX4 SITL (Ticket 2) ---
sim-deps:          ## system packages incl. Gazebo Jetty (sudo)
	bash sim/bootstrap/install_system_deps.sh

px4-setup:         ## clone pinned PX4, venv, build SITL (no sudo)
	bash sim/bootstrap/setup_px4.sh

sitl-smoke:        ## headless X500 arm/takeoff/hold/east/north/land with logs
	bash sim/smoke/run_sitl_smoke.sh

sim-manifest:      ## record PX4 SHA, Gazebo/toolchain versions to sim/sim_manifest.json
	$(UV) run python sim/bootstrap/write_manifest.py

adapter:           ## build the C++ Gazebo -> Python adapter
	cmake -S sim/adapter -B sim/build/adapter -G Ninja -DCMAKE_BUILD_TYPE=Release
	cmake --build sim/build/adapter

evaluate-smoke-px4: adapter  ## Ticket 3 acceptance: ballistic controller on the smoke suite in SITL
	$(UV) run ballcatch evaluate --suite smoke --backend px4 --controller ballistic

benchmark-final: adapter  ## Ticket 6: all controllers on the final suite in SITL (resumable)
	$(UV) run ballcatch benchmark --suite final --backend px4 --replays viewer/replays

viewer:            ## open the offline replay viewer
	xdg-open viewer/index.html

watch: adapter     ## fly the example catch in SITL with the Gazebo window, half speed
	$(UV) run ballcatch watch --suite final --controller ppo-forecast-s3 --cases final-p0025-delay final-p0001-delay --speed 0.5

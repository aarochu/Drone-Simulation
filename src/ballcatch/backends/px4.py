"""PX4 SITL backend: upstream X500 in the custom court world, driven through MAVSDK.

Process layout (each in its own process group, torn down by ``close``):

* ``gz sim`` headless with ``sim/worlds/ballcatch_court.sdf`` and ``sim/worlds/server.config``
* ``sim/build/adapter/gz_adapter`` forwarding Gazebo truth over a Unix socket (NDJSON)
* PX4 ``bin/px4 -d`` in standalone mode, which spawns ``x500_0`` at the court spawn point

Gazebo world time is authoritative: ``advance_to`` blocks until a truth sample at or beyond the
target exists. MAVSDK runs on its own asyncio loop thread; its 20 Hz setpoint resend keeps the
offboard stream alive independently of inference.
"""

from __future__ import annotations

import asyncio
import bisect
import gc
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from ballcatch.backends.base import InfrastructureError
from ballcatch.contracts import AircraftState, Scenario
from ballcatch.court.geometry import COURT, Court
from ballcatch.court.limits import altitude_hold_velocity
from ballcatch.frames import enu_to_ned, ned_to_enu

REPO = Path(__file__).resolve().parents[3]
WORLD = "ballcatch_court"
MODEL = "x500_0"
# `gz sim` execs a process named gz-sim-main (Jetty). Match exact process names, never
# command-line substrings, which would also match shells mentioning them.
GZ_SERVER_PROCESS = "gz-sim-main"

READY_TIMEOUT_S = 60.0  # wall clock, initial readiness
EPISODE_WATCH_S = 20.0  # wall clock, per episode (includes return to spawn)
TRUTH_GAP_S = 0.10  # sim time without a bracketing truth sample -> infrastructure error
STABLE_POS_M = 0.20
STABLE_SPEED_M_S = 0.15
STABLE_FOR_S = 1.0
TRUTH_BUFFER_S = 10.0


class PX4Backend:
    name = "px4"

    def __init__(
        self,
        px4_home: str | Path | None = None,
        log_dir: Path | None = None,
        court: Court = COURT,
        gui: bool = False,
        speed: float = 1.0,
    ):
        self.px4_dir = Path(px4_home or os.environ.get("PX4_HOME", Path.home() / "px4"))
        self.px4_dir = self.px4_dir / "PX4-Autopilot"
        self.court = court
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        self.log_dir = Path(log_dir or REPO / "runs" / f"sitl-{stamp}")
        self.started = False
        self.startup_report: dict = {}
        # Watch mode: a Gazebo GUI client, per-tick ball/net visuals and an optional slower
        # real-time factor. Wall-clock watchdogs scale with 1/speed; sim-time checks do not.
        self.gui = gui
        self.speed = float(speed)
        if not 0.05 <= self.speed <= 1.0:
            raise ValueError("speed must be in [0.05, 1.0]")
        self.live_view = gui
        self._watch_s = EPISODE_WATCH_S / self.speed

        self._procs: list[subprocess.Popen] = []
        self._cv = threading.Condition()
        self._truth_t: list[float] = []
        self._truth_p: deque[np.ndarray] = deque()
        self._clock_t = -1.0
        self._sock: socket.socket | None = None
        self._sock_lock = threading.Lock()
        self._reader: threading.Thread | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._mavsdk = None
        self._system = None
        self._action = self._offboard = self._telemetry = None
        self._tasks: list[asyncio.Task] = []
        self._loop_thread: threading.Thread | None = None
        self._pv = None  # latest MAVSDK PositionVelocityNed
        self._pv_world_t = 0.0
        # Sim time between issuing a setpoint and MAVSDK handing it to the link (last command).
        self.last_command_latency: float | None = None
        self._flight_mode = None
        self._armed = False
        self._origin_offset = np.zeros(3)  # world ENU = PX4 local ENU + offset
        self._t0 = 0.0
        self._episode_wall_start = 0.0
        self._pending_cmd = None

    # ------------------------------------------------------------------ lifecycle

    def _ensure_started(self) -> None:
        if self.started:
            return
        try:
            self._launch()
            self._run(self._startup(), timeout=READY_TIMEOUT_S + 60.0)
        except InfrastructureError:
            raise
        except Exception as exc:  # noqa: BLE001 - every startup failure is infrastructure
            raise InfrastructureError("startup_failed", repr(exc)) from exc
        if self.speed != 1.0:
            self._set_real_time_factor(self.speed)
        self.started = True
        (self.log_dir / "startup_report.json").write_text(
            json.dumps(self.startup_report, indent=2) + "\n"
        )

    def _launch(self) -> None:
        build = self.px4_dir / "build" / "px4_sitl_default"
        adapter = REPO / "sim" / "build" / "adapter" / "gz_adapter"
        if not (build / "bin" / "px4").exists():
            raise InfrastructureError("px4_not_built", "run 'make px4-setup'")
        if not adapter.exists():
            raise InfrastructureError("adapter_not_built", "run 'make adapter'")
        if shutil.which("gz") is None:
            raise InfrastructureError("gz_missing")
        if _running_exact(GZ_SERVER_PROCESS) or _running_exact("px4"):
            raise InfrastructureError("sim_already_running", "stop other px4/gz processes")

        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = {
            **os.environ,
            "GZ_IP": "127.0.0.1",
            "GZ_SIM_SERVER_CONFIG_PATH": str(REPO / "sim" / "worlds" / "server.config"),
            "GZ_SIM_RESOURCE_PATH": str(self.px4_dir / "Tools" / "simulation" / "gz" / "models"),
            "GZ_SIM_SYSTEM_PLUGIN_PATH": str(
                build / "src" / "modules" / "simulation" / "gz_plugins"
            ),
        }
        world = REPO / "sim" / "worlds" / f"{WORLD}.sdf"
        self._spawn("gz", ["gz", "sim", "-r", "-s", "--headless-rendering", str(world)], env)
        if self.gui:
            gui_config = REPO / "sim" / "worlds" / "gui.config"
            self._spawn("gz-gui", ["gz", "sim", "-g", "--gui-config", str(gui_config)], env)

        sock_path = self.log_dir / "gz.sock"
        self._spawn(
            "adapter",
            [str(adapter), "--world", WORLD, "--model", MODEL, "--socket", str(sock_path)],
            env,
        )
        self._connect_adapter(sock_path)

        spawn = f"{self.court.spawn_east},{self.court.spawn_north},0,0,0,{math.pi / 2:.6f}"
        px4_env = {
            **env,
            "PX4_GZ_STANDALONE": "1",
            "PX4_SYS_AUTOSTART": "4001",
            "PX4_SIM_MODEL": "gz_x500",
            "PX4_GZ_WORLD": WORLD,
            "PX4_GZ_MODEL_POSE": spawn,  # ENU yaw pi/2 == NED yaw 0 (facing north)
            "PX4_GZ_NO_FOLLOW": "1",
        }
        self._spawn("px4", [str(build / "bin" / "px4"), "-d"], px4_env, cwd=build / "rootfs")

        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._loop_thread.start()

    def _spawn(self, name: str, cmd: list[str], env: dict, cwd: Path | None = None) -> None:
        log = (self.log_dir / f"{name}.log").open("ab")
        self._procs.append(
            subprocess.Popen(
                cmd,
                env=env,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )

    async def _shutdown_mavsdk(self) -> None:
        # MAVSDK 4 aborts if the Mavsdk instance dies while a System or plugin still references
        # it: stop subscriptions, destroy plugins, drop the System, then destroy Mavsdk.
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        for name in ("_offboard", "_action", "_telemetry"):
            plugin = getattr(self, name)
            if plugin is not None:
                plugin.destroy()
                setattr(self, name, None)
        self._system = None
        self._pending_cmd = None
        gc.collect()
        if self._mavsdk is not None:
            self._mavsdk.destroy()
            self._mavsdk = None

    def close(self) -> None:
        if self._loop is not None:
            try:
                asyncio.run_coroutine_threadsafe(self._shutdown_mavsdk(), self._loop).result(10)
            except Exception as exc:  # noqa: BLE001 - best effort during teardown
                print(f"[px4] MAVSDK shutdown error: {exc!r}")
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._loop_thread is not None:
                self._loop_thread.join(timeout=5)
            self._loop = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        for proc in reversed(self._procs):
            _kill_group(proc, signal.SIGTERM)
        deadline = time.monotonic() + 5
        for proc in reversed(self._procs):
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                _kill_group(proc, signal.SIGKILL)
        self._procs.clear()
        self.started = False

    # ------------------------------------------------------------------ adapter

    def _connect_adapter(self, path: Path) -> None:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(str(path))
                self._sock = sock
                self._reader = threading.Thread(target=self._read_adapter, daemon=True)
                self._reader.start()
                return
            except OSError:
                time.sleep(0.2)
        raise InfrastructureError("adapter_connect_timeout")

    def _read_adapter(self) -> None:
        with self._sock.makefile("rb") as stream:
            for line in stream:
                msg = json.loads(line)
                with self._cv:
                    if msg["type"] == "pose":
                        self._truth_t.append(msg["t"])
                        self._truth_p.append(np.array(msg["p"]))
                        while self._truth_t and self._truth_t[0] < msg["t"] - TRUTH_BUFFER_S:
                            self._truth_t.pop(0)
                            self._truth_p.popleft()
                    self._clock_t = max(self._clock_t, msg["t"])
                    self._cv.notify_all()

    def _set_real_time_factor(self, factor: float) -> None:
        req = f"real_time_factor: {factor} max_step_size: 0.004"
        cmd = [
            "gz",
            "service",
            "-s",
            f"/world/{WORLD}/set_physics",
            "--reqtype",
            "gz.msgs.Physics",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "3000",
            "--req",
            req,
        ]
        env = {**os.environ, "GZ_IP": "127.0.0.1"}
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
        if "true" not in out.stdout:
            raise InfrastructureError("set_physics_failed", out.stdout + out.stderr)

    def show_ball(self, position) -> None:
        """Move the Gazebo ball visual (display only; scoring uses the Python integrator)."""
        self._set_visual("ball", position)

    def show_net(self, position) -> None:
        """Move the Gazebo net visual to the net center (display only)."""
        self._set_visual("net", position)

    def _set_visual(self, name: str, position) -> None:
        if self._sock is None:
            return
        p = [round(float(x), 4) for x in position]
        line = json.dumps({"type": "set_pose", "name": name, "p": p}) + "\n"
        with self._sock_lock:
            try:
                self._sock.sendall(line.encode())
            except OSError as exc:
                raise InfrastructureError("adapter_disconnected", repr(exc)) from exc

    def _latest_truth(self) -> tuple[float, np.ndarray]:
        with self._cv:
            if not self._truth_t:
                raise InfrastructureError("no_truth")
            return self._truth_t[-1], self._truth_p[-1].copy()

    def _world_time(self) -> float:
        with self._cv:
            return self._truth_t[-1] if self._truth_t else self._clock_t

    # ------------------------------------------------------------------ MAVSDK

    def _run(self, coro, timeout: float):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return fut.result(timeout=timeout)
        except InfrastructureError:
            raise
        except TimeoutError as exc:
            fut.cancel()
            raise InfrastructureError("mavsdk_timeout", repr(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - MAVSDK/action failures are infrastructure
            raise InfrastructureError("mavsdk_error", repr(exc)) from exc

    async def _startup(self) -> None:
        from mavsdk.asyncio import ComponentType, Configuration, Mavsdk
        from mavsdk.asyncio.plugins.action import ActionAsync
        from mavsdk.asyncio.plugins.offboard import OffboardAsync
        from mavsdk.asyncio.plugins.telemetry import TelemetryAsync

        t_start = time.monotonic()
        self._mavsdk = Mavsdk(
            Configuration.create_with_component_type(ComponentType.GROUND_STATION)
        )
        await self._mavsdk.add_any_connection("udpin://0.0.0.0:14540")
        self._system = await self._mavsdk.first_autopilot(timeout_s=READY_TIMEOUT_S)
        if self._system is None:
            raise InfrastructureError("no_heartbeat")
        self._action = ActionAsync(self._system)
        self._offboard = OffboardAsync(self._system)
        self._telemetry = TelemetryAsync(self._system)
        await self._telemetry.set_rate_position_velocity_ned(50.0)
        self._tasks = [
            self._loop.create_task(self._watch_pv()),
            self._loop.create_task(self._watch_mode()),
            self._loop.create_task(self._watch_armed()),
        ]

        while True:
            h = await self._telemetry.health()
            have_truth = bool(self._truth_t)
            if h.is_local_position_ok and h.is_home_position_ok and h.is_armable and have_truth:
                break
            if time.monotonic() - t_start > READY_TIMEOUT_S:
                raise InfrastructureError(
                    "readiness_timeout",
                    f"local={h.is_local_position_ok} home={h.is_home_position_ok} "
                    f"armable={h.is_armable} truth={have_truth}",
                )
            await asyncio.sleep(0.2)
        self.startup_report["ready_after_s"] = round(time.monotonic() - t_start, 2)

        # Origin alignment while stationary: world ENU = PX4 local ENU + offset.
        await asyncio.sleep(1.0)
        _, truth = self._latest_truth()
        local = self._local_enu()[0]
        self._origin_offset = truth - local
        self.startup_report["origin_offset_enu"] = self._origin_offset.round(4).tolist()

        await self._action.set_takeoff_altitude(self.court.hold_altitude)
        await self._action.arm()
        await self._action.takeoff()
        await self._wait_async(lambda: self._est_world()[0][2] > self.court.hold_altitude - 0.3, 30)

        from mavsdk.asyncio.plugins.offboard import VelocityNedYaw

        await self._offboard.set_velocity_ned(VelocityNedYaw(0.0, 0.0, 0.0, 0.0))
        await self._offboard.start()
        # The flight-mode subscription lags the mode switch; wait for it before guarding on it.
        await self._wait_async(self._in_offboard, 5.0, "offboard mode report")
        await self._fly_to_spawn_async(timeout=30.0)

        self.startup_report["cardinal"] = await self._cardinal_check()

        # Setpoint stream independence: stop sending for 1 s; MAVSDK's resend must hold offboard.
        await asyncio.sleep(1.0)
        if not self._in_offboard():
            raise InfrastructureError("offboard_stream_dropped")
        self.startup_report["offboard_stream_check"] = "ok"
        self.startup_report["startup_s"] = round(time.monotonic() - t_start, 2)

    async def _watch_pv(self) -> None:
        async for pv in self._telemetry.subscribe_position_velocity_ned():
            self._pv = pv
            self._pv_world_t = self._world_time()

    async def _watch_mode(self) -> None:
        async for mode in self._telemetry.subscribe_flight_mode():
            self._flight_mode = mode

    async def _watch_armed(self) -> None:
        async for armed in self._telemetry.subscribe_armed():
            self._armed = armed

    def _in_offboard(self) -> bool:
        return self._flight_mode is not None and self._flight_mode.name == "OFFBOARD"

    def _local_enu(self) -> tuple[np.ndarray, np.ndarray]:
        pv = self._pv
        if pv is None:
            raise InfrastructureError("no_estimate")
        p = ned_to_enu([pv.position.north_m, pv.position.east_m, pv.position.down_m])
        v = ned_to_enu([pv.velocity.north_m_s, pv.velocity.east_m_s, pv.velocity.down_m_s])
        return p, v

    def _est_world(self) -> tuple[np.ndarray, np.ndarray]:
        p, v = self._local_enu()
        return p + self._origin_offset, v

    async def _wait_async(self, predicate, timeout: float, what: str = "condition") -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise InfrastructureError("timeout", what)
            await asyncio.sleep(0.05)

    async def _send(self, horizontal_en, vertical_up: float) -> None:
        from mavsdk.asyncio.plugins.offboard import VelocityNedYaw

        n, e, d = enu_to_ned([horizontal_en[0], horizontal_en[1], vertical_up])
        await self._offboard.set_velocity_ned(VelocityNedYaw(float(n), float(e), float(d), 0.0))

    async def _fly_to_spawn_async(
        self, timeout: float, target_en=None, speed_tol: float = STABLE_SPEED_M_S
    ) -> None:
        """P-control to ``target_en`` (default: spawn) until stable for STABLE_FOR_S sim time."""
        target = np.array(
            [self.court.spawn_east, self.court.spawn_north] if target_en is None else target_en,
            dtype=float,
        )
        deadline = time.monotonic() + timeout
        stable_since = None
        while True:
            if not self._in_offboard() or not self._armed:
                raise InfrastructureError("offboard_lost", str(self._flight_mode))
            p, v = self._est_world()
            err = target - p[:2]
            cmd = 1.0 * err
            speed = np.linalg.norm(cmd)
            if speed > 1.0:
                cmd /= speed
            await self._send(cmd, altitude_hold_velocity(p[2], self.court))
            ok = (
                np.linalg.norm(err) <= STABLE_POS_M
                and abs(p[2] - self.court.hold_altitude) <= STABLE_POS_M
                and np.linalg.norm(v) <= speed_tol
            )
            now = self._world_time()
            stable_since = (stable_since or now) if ok else None
            if stable_since is not None and now - stable_since >= STABLE_FOR_S:
                return
            if time.monotonic() > deadline:
                raise InfrastructureError("not_stable_at_spawn", f"err={err.round(2).tolist()}")
            await asyncio.sleep(0.05)

    async def _cardinal_check(self) -> dict:
        """Fly briefly east then north; truth and estimate must agree in sign and magnitude."""
        report = {}
        for axis, cmd in (("east", np.array([0.6, 0.0])), ("north", np.array([0.0, 0.6]))):
            t_truth0, truth0 = self._latest_truth()
            est0 = self._est_world()[0]
            t_end = t_truth0 + 1.5
            while self._world_time() < t_end:
                await self._send(cmd, altitude_hold_velocity(self._est_world()[0][2], self.court))
                await asyncio.sleep(0.05)
            await self._send(np.zeros(2), 0.0)
            await asyncio.sleep(0.8)
            truth_d = self._latest_truth()[1][:2] - truth0[:2]
            est_d = self._est_world()[0][:2] - est0[:2]
            i, j = (0, 1) if axis == "east" else (1, 0)
            ok = (
                truth_d[i] > 0.3
                and est_d[i] > 0.3
                and abs(truth_d[j]) < 0.25
                and np.linalg.norm(truth_d - est_d) < 0.2
            )
            report[axis] = {
                "truth_delta": truth_d.round(3).tolist(),
                "estimate_delta": est_d.round(3).tolist(),
                "ok": bool(ok),
            }
            if not ok:
                raise InfrastructureError("cardinal_check_failed", json.dumps(report))
            await self._fly_to_spawn_async(timeout=20.0)
        return report

    # ------------------------------------------------------------------ calibration

    def fly_maneuver(self, name: str, start_en, segments, holdout: bool = False):
        """Hover stably at ``start_en``, then issue ``segments`` [((east, north), seconds), ...]
        through the common limits at the 20 Hz decision rate. Returns a calibration Maneuver
        with the commands at their actual issue ticks and true velocity on the 100 Hz grid."""
        self._ensure_started()
        total = sum(d for _, d in segments)
        return self._run(
            self._fly_maneuver_async(name, start_en, segments, holdout),
            timeout=total + EPISODE_WATCH_S + 30,
        )

    async def _fly_maneuver_async(self, name, start_en, segments, holdout):
        from ballcatch.backends.calibration import Maneuver
        from ballcatch.court.geometry import DECISION_PERIOD_TICKS, TICKS_PER_SECOND
        from ballcatch.court.limits import limit_command

        # Step responses need a near-still start; episodes use the looser plan threshold.
        await self._fly_to_spawn_async(timeout=30.0, target_en=start_en, speed_tol=0.05)
        t_start = self._world_time()
        dt = DECISION_PERIOD_TICKS / TICKS_PER_SECOND
        applied = np.zeros(2)
        cmd_ticks, cmds = [], []
        k = 0
        for desired, duration in segments:
            n = round(duration / dt)
            for _ in range(n):
                while self._world_time() < t_start + k * dt:
                    await asyncio.sleep(0.002)
                if not self._in_offboard() or not self._armed:
                    raise InfrastructureError("offboard_lost", str(self._flight_mode))
                p, _ = self._est_world()
                applied = limit_command(desired, applied, p[:2], court=self.court)
                issued = self._world_time()
                await self._send(applied, altitude_hold_velocity(p[2], self.court))
                cmd_ticks.append(round((issued - t_start) * TICKS_PER_SECOND))
                cmds.append([float(applied[0]), float(applied[1])])
                k += 1
        t_end = t_start + k * dt
        while self._world_time() < t_end + 0.05:
            await asyncio.sleep(0.01)
        await self._send(np.zeros(2), 0.0)

        with self._cv:
            times = np.array(self._truth_t)
            pos = np.array(self._truth_p)
        grid = t_start + np.arange(0, round((t_end - t_start) * TICKS_PER_SECOND) + 1) / 100.0
        half = 0.02  # central difference over +/- 20 ms of truth
        if times[0] > grid[0] - half or times[-1] < grid[-1] + half:
            raise InfrastructureError("truth_unavailable", "maneuver not fully in truth buffer")
        if np.max(np.diff(times[(times >= grid[0] - 0.1) & (times <= grid[-1] + 0.1)])) > 0.05:
            raise InfrastructureError("truth_gap", f"maneuver {name}")
        vel = np.stack(
            [
                (
                    np.interp(grid + half, times, pos[:, i])
                    - np.interp(grid - half, times, pos[:, i])
                )
                / (2 * half)
                for i in range(2)
            ],
            axis=1,
        )
        return Maneuver(name, holdout, cmd_ticks, cmds, vel.round(5).tolist())

    # ------------------------------------------------------------------ AircraftBackend

    def start_episode(self, scenario: Scenario) -> None:
        self._ensure_started()
        self._episode_wall_start = time.monotonic()
        self._run(self._fly_to_spawn_async(timeout=self._watch_s), timeout=self._watch_s + 5)
        self.show_ball(scenario.launch_position)
        self._t0, _ = self._latest_truth()

    def advance_to(self, t: float) -> None:
        target = self._t0 + t
        with self._cv:
            while not self._truth_t or self._truth_t[-1] < target - 1e-9:
                if self._clock_t >= target + TRUTH_GAP_S:
                    raise InfrastructureError("truth_gap", f"no pose for t={t:.3f}")
                if time.monotonic() - self._episode_wall_start > self._watch_s:
                    raise InfrastructureError("episode_watchdog")
                if not self._cv.wait(timeout=1.0):
                    raise InfrastructureError("truth_stalled", f"t={t:.3f}")
        if not self._in_offboard() or not self._armed:
            raise InfrastructureError("offboard_lost", str(self._flight_mode))

    def truth_at(self, t: float) -> np.ndarray:
        target = self._t0 + t
        with self._cv:
            i = bisect.bisect_left(self._truth_t, target - 1e-9)
            if i >= len(self._truth_t):
                raise InfrastructureError("truth_unavailable", f"t={t:.3f}")
            t1, p1 = self._truth_t[i], self._truth_p[i]
            if abs(t1 - target) < 1e-9 or i == 0:
                return p1.copy()
            t0, p0 = self._truth_t[i - 1], self._truth_p[i - 1]
        if t1 - t0 > TRUTH_GAP_S:
            raise InfrastructureError("truth_gap", f"{t0:.3f}..{t1:.3f}")
        s = (target - t0) / (t1 - t0)
        return (1 - s) * p0 + s * p1

    def estimate(self) -> AircraftState:
        p, v = self._est_world()
        return AircraftState(
            timestamp=self._pv_world_t - self._t0,
            position=tuple(float(x) for x in p),
            velocity=tuple(float(x) for x in v),
            flight_mode=str(self._flight_mode.name if self._flight_mode else "unknown").lower(),
            healthy=self._armed,
        )

    def command(self, horizontal_en, vertical_up: float = 0.0) -> None:
        if self._pending_cmd is not None and self._pending_cmd.done():
            exc = self._pending_cmd.exception()
            if exc is not None:
                raise InfrastructureError("command_failed", repr(exc))
        h = np.asarray(horizontal_en, float).copy()
        issued = self._world_time()

        async def send_and_stamp() -> None:
            await self._send(h, vertical_up)
            self.last_command_latency = self._world_time() - issued

        self._pending_cmd = asyncio.run_coroutine_threadsafe(send_and_stamp(), self._loop)

    def end_episode(self) -> None:
        if self.started:
            self.command(np.zeros(2), 0.0)


def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _running_exact(name: str) -> bool:
    return subprocess.run(["pgrep", "-x", name], capture_output=True).returncode == 0

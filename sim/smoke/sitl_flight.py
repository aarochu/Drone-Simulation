"""SITL airframe smoke flight (Ticket 2).

Connects over MAVSDK, arms, takes off, holds 1.6 m in offboard velocity control, flies east,
stops, flies north, stops and lands. Commands pass through the project's common limits and
altitude-hold law; command vs actual velocity and altitude are logged at 20 Hz.

Run through ``make sitl-smoke``, which launches and tears down PX4 + Gazebo.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mavsdk.asyncio import ComponentType, Configuration, Mavsdk
from mavsdk.asyncio.plugins.action import ActionAsync
from mavsdk.asyncio.plugins.offboard import OffboardAsync, VelocityNedYaw
from mavsdk.asyncio.plugins.telemetry import TelemetryAsync

from ballcatch.court.geometry import COURT
from ballcatch.court.limits import altitude_hold_velocity, limit_command
from ballcatch.frames import enu_to_ned, ned_to_enu

DECISION_DT = 0.05
READY_TIMEOUT_S = 60.0
CONNECT_TIMEOUT_S = 120.0  # first Gazebo start can be slow

# (name, east m/s, north m/s, duration s)
PHASES = [
    ("hold", 0.0, 0.0, 4.0),
    ("east", 1.0, 0.0, 3.0),
    ("stop_east", 0.0, 0.0, 3.0),
    ("north", 0.0, 1.0, 3.0),
    ("stop_north", 0.0, 0.0, 3.0),
]

ALT_TOLERANCE_M = 0.25
MIN_LEG_DISPLACEMENT_M = 2.0
MAX_CROSS_TRACK_M = 0.5
STOPPED_SPEED_M_S = 0.15


@dataclass
class Row:
    t: float
    phase: str
    cmd_e: float
    cmd_n: float
    cmd_u: float
    vel_e: float
    vel_n: float
    vel_u: float
    pos_e: float
    pos_n: float
    pos_u: float


async def read_state(telemetry: TelemetryAsync) -> tuple[np.ndarray, np.ndarray]:
    """Local position and velocity, converted to ENU."""
    pv = await telemetry.position_velocity_ned()
    pos = ned_to_enu([pv.position.north_m, pv.position.east_m, pv.position.down_m])
    vel = ned_to_enu([pv.velocity.north_m_s, pv.velocity.east_m_s, pv.velocity.down_m_s])
    return pos, vel


async def wait_for(predicate, timeout_s: float, what: str, poll_s: float = 0.2):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if await predicate():
            return
        await asyncio.sleep(poll_s)
    raise TimeoutError(f"timed out after {timeout_s:.0f}s waiting for {what}")


async def fly(url: str) -> list[Row]:
    config = Configuration.create_with_component_type(ComponentType.GROUND_STATION)
    async with Mavsdk(config) as mavsdk:
        await mavsdk.add_any_connection(url)
        print(f"[smoke] waiting for autopilot on {url}")
        system = await mavsdk.first_autopilot(timeout_s=CONNECT_TIMEOUT_S)
        if system is None:
            raise TimeoutError("no autopilot heartbeat")
        action, offboard, telemetry = (
            ActionAsync(system),
            OffboardAsync(system),
            TelemetryAsync(system),
        )

        async def ready():
            h = await telemetry.health()
            return h.is_local_position_ok and h.is_home_position_ok and h.is_armable

        await wait_for(ready, READY_TIMEOUT_S, "estimator readiness")
        print("[smoke] estimator ready; arming")

        await action.set_takeoff_altitude(COURT.hold_altitude)
        await action.arm()
        await action.takeoff()

        async def airborne():
            pos, _ = await read_state(telemetry)
            return pos[2] > COURT.hold_altitude - 0.3

        await wait_for(airborne, 30.0, "takeoff")
        print("[smoke] airborne; entering offboard")

        # Seed the setpoint stream before switching modes.
        await offboard.set_velocity_ned(VelocityNedYaw(0.0, 0.0, 0.0, 0.0))
        await offboard.start()

        rows: list[Row] = []
        applied = np.zeros(2)
        t0 = time.monotonic()
        next_tick = t0
        for name, ve, vn, duration in PHASES:
            print(f"[smoke] phase {name}")
            phase_end = next_tick + duration
            while next_tick < phase_end:
                pos, vel = await read_state(telemetry)
                applied = limit_command((ve, vn), applied, pos[:2])
                vu = altitude_hold_velocity(pos[2])
                n, e, d = enu_to_ned([applied[0], applied[1], vu])
                await offboard.set_velocity_ned(VelocityNedYaw(n, e, d, 0.0))
                rows.append(Row(time.monotonic() - t0, name, *applied, vu, *vel, *pos))
                next_tick += DECISION_DT
                await asyncio.sleep(max(0.0, next_tick - time.monotonic()))

        await offboard.set_velocity_ned(VelocityNedYaw(0.0, 0.0, 0.0, 0.0))
        await offboard.stop()
        print("[smoke] landing")
        await action.land()
        await wait_for(lambda: _not(telemetry.in_air()), 30.0, "touchdown")
        await wait_for(lambda: _not(telemetry.armed()), 15.0, "auto-disarm")
        print("[smoke] landed and disarmed")
        return rows


async def _not(coro) -> bool:
    return not await coro


def evaluate(rows: list[Row]) -> dict:
    """Pass/fail checks on altitude hold, leg directions and stopping."""
    by_phase: dict[str, list[Row]] = {}
    for r in rows:
        by_phase.setdefault(r.phase, []).append(r)

    checks = {}
    settled = [r for r in rows if r.t > 2.0]
    alt_err = np.array([r.pos_u - COURT.hold_altitude for r in settled])
    checks["altitude_hold"] = {
        "max_abs_error_m": float(np.abs(alt_err).max()),
        "rms_error_m": float(np.sqrt((alt_err**2).mean())),
        "ok": bool(np.abs(alt_err).max() <= ALT_TOLERANCE_M),
    }

    for leg, along, across in (("east", "pos_e", "pos_n"), ("north", "pos_n", "pos_e")):
        # Displacement measured to the end of the following stop phase.
        start = by_phase[leg][0]
        end = by_phase[f"stop_{leg}"][-1]
        d_along = getattr(end, along) - getattr(start, along)
        d_across = getattr(end, across) - getattr(start, across)
        checks[f"{leg}_leg"] = {
            "displacement_m": float(d_along),
            "cross_track_m": float(d_across),
            "ok": bool(d_along >= MIN_LEG_DISPLACEMENT_M and abs(d_across) <= MAX_CROSS_TRACK_M),
        }
        tail = by_phase[f"stop_{leg}"][-10:]
        speed = max(float(np.hypot(r.vel_e, r.vel_n)) for r in tail)
        checks[f"stop_after_{leg}"] = {
            "max_speed_last_0p5s_m_s": speed,
            "ok": bool(speed <= STOPPED_SPEED_M_S),
        }

    moving = [r for r in rows if r.phase in ("east", "north")]
    track = np.array([[r.cmd_e - r.vel_e, r.cmd_n - r.vel_n] for r in moving])
    checks["velocity_tracking_rms_m_s"] = float(np.sqrt((track**2).sum(axis=1).mean()))
    checks["passed"] = all(v["ok"] for v in checks.values() if isinstance(v, dict))
    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="udpin://0.0.0.0:14540")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = asyncio.run(fly(args.url))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "telemetry.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(Row.__dataclass_fields__)
        writer.writerows([[getattr(r, k) for k in Row.__dataclass_fields__] for r in rows])
    result = evaluate(rows)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"[smoke] {'PASSED' if result['passed'] else 'FAILED'}; logs in {args.out}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

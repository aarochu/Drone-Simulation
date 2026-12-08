"""Typed contracts shared by every producer and consumer.

Units are meters, seconds and radians. The shared world frame is East-North-Up (ENU) with the
court floor at z=0. Bump SCHEMA_VERSION together with producers, consumers and fixtures on any
breaking change.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 3

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ObservationProfile(_Frozen):
    """How ball position measurements are corrupted. Shared by both backends."""

    name: str
    noise_std: float = Field(ge=0.0, description="Gaussian position noise per axis [m]")
    delay_s: float = Field(ge=0.0, description="Additional fixed delivery delay [s]")
    dropout_prob: float = Field(ge=0.0, lt=1.0, description="Independent sample loss probability")


class Scenario(_Frozen):
    schema_version: int = SCHEMA_VERSION
    scenario_id: str
    split: str
    condition: str
    pitch_id: str = Field(description="Underlying pitch draw; shared across profiles in a suite")
    pitch_seed: int
    sensor_seed: int
    launch_position: Vec3
    launch_velocity: Vec3
    drag_k: float = Field(ge=0.0, description="Quadratic drag coefficient [1/m]")
    observation_profile: ObservationProfile
    max_duration: float = Field(default=4.0, gt=0.0)


class Observation(_Frozen):
    seq: int = Field(ge=0, description="Monotonically increasing capture sequence")
    capture_time: float
    delivery_time: float
    position: Vec3
    available: bool = True


class AircraftState(_Frozen):
    timestamp: float
    position: Vec3
    velocity: Vec3
    flight_mode: str = "offboard"
    healthy: bool = True


class HorizontalCommand(_Frozen):
    """Policy output: desired east and north velocity [m/s]."""

    east: float
    north: float


class Outcome(StrEnum):
    CATCH = "catch"
    MISS = "miss"
    INFRA_ERROR = "infrastructure_error"


class OutcomeReason(StrEnum):
    CAUGHT = "caught"
    OUTSIDE_RADIUS = "outside_radius"
    BALL_HIT_FLOOR = "ball_hit_floor"
    BALL_LEFT_COURT = "ball_left_court"
    AIRCRAFT_LEFT_COURT = "aircraft_left_court"
    TIMEOUT = "timeout"
    INFRASTRUCTURE = "infrastructure"


class TickTrace(_Frozen):
    episode_id: str
    tick: int
    time: float
    ball_position: Vec3
    ball_velocity: Vec3
    aircraft_position: Vec3
    aircraft_estimate: Vec3 | None = None
    last_observation_seq: int | None = None
    desired_command: Vec2 | None = None
    limited_command: Vec2 | None = None
    prediction: Vec3 | None = None
    forecast: list[float] | None = None  # flattened (k, 3) predicted ball positions


class TruthBracket(_Frozen):
    """One truth sample of the pair bracketing the scoring event (enables recomputation)."""

    time: float
    ball_position: Vec3
    ball_velocity: Vec3
    net_center: Vec3


class EpisodeResult(_Frozen):
    schema_version: int = SCHEMA_VERSION
    scenario_id: str
    controller_id: str
    backend: Literal["world", "lightweight", "px4"]
    checkpoint_id: str | None = None
    attempt: int = Field(default=1, ge=1, description="1 = first try; 2 = retry in fresh instance")
    outcome: Outcome
    reason: OutcomeReason
    event_time: float | None = Field(description="Scorer event time since launch [s]")
    horizontal_error: float | None = Field(
        default=None, description="Ball-to-net horizontal distance at the crossing, if any [m]"
    )
    trace_path: str | None = None
    infra_error_code: str | None = None
    # v3: scoring bracket, inference timing and travel
    crossing_fraction: float | None = None
    event_before: TruthBracket | None = None
    event_after: TruthBracket | None = None
    n_decisions: int | None = None
    inference_ms_p50: float | None = None
    inference_ms_p95: float | None = None
    inference_ms_max: float | None = None
    deadline_misses: int | None = Field(
        default=None, description="Decisions whose inference exceeded the 50 ms period"
    )
    commanded_travel_m: float | None = Field(
        default=None, description="Integral of the applied horizontal command magnitude [m]"
    )
    actual_travel_m: float | None = Field(
        default=None, description="Horizontal path length of the aircraft truth [m]"
    )

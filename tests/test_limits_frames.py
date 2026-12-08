import numpy as np
import pytest

from ballcatch.court.limits import altitude_hold_velocity, limit_command
from ballcatch.frames import enu_to_ned, ned_to_enu


def test_magnitude_clip():
    cmd = limit_command((30.0, 40.0), (1.8, 2.4), (6.0, 0.0))
    assert np.linalg.norm(cmd) == pytest.approx(3.0)


def test_rate_limit_0p1_per_decision():
    cmd = limit_command((3.0, 0.0), (0.0, 0.0), (6.0, 0.0))
    assert cmd == pytest.approx([0.1, 0.0])
    cmd = limit_command((0.0, 0.05), (0.0, 0.0), (6.0, 0.0))
    assert cmd == pytest.approx([0.0, 0.05])


@pytest.mark.parametrize(
    ("pos", "prev", "desired", "expected"),
    [
        ((0.3, 0.0), (-1.0, 0.0), (-1.0, 0.0), (0.0, 0.0)),  # west wall, moving out
        ((0.3, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 0.0)),  # west wall, moving in
        ((11.6, 0.0), (1.0, 0.5), (1.0, 0.5), (0.0, 0.5)),  # east wall keeps tangential
        ((6.0, -3.6), (0.0, -1.0), (0.0, -1.0), (0.0, 0.0)),
        ((6.0, 3.6), (0.0, 1.0), (0.0, 1.0), (0.0, 0.0)),
    ],
)
def test_boundary_suppression(pos, prev, desired, expected):
    assert limit_command(desired, prev, pos) == pytest.approx(expected)


def test_altitude_hold():
    assert altitude_hold_velocity(1.6) == 0.0
    assert altitude_hold_velocity(1.4) == pytest.approx(0.3)
    assert altitude_hold_velocity(0.0) == 0.5
    assert altitude_hold_velocity(3.0) == -0.5


def test_cardinal_frame_mapping():
    east, north, up = np.eye(3)
    assert enu_to_ned(east) == pytest.approx([0, 1, 0])
    assert enu_to_ned(north) == pytest.approx([1, 0, 0])
    assert enu_to_ned(up) == pytest.approx([0, 0, -1])
    v = np.array([1.5, -2.0, 0.3])
    assert ned_to_enu(enu_to_ned(v)) == pytest.approx(v)

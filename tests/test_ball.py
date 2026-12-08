import numpy as np

from ballcatch.court.ball import BallIntegrator, ball_acceleration, step_ball


def test_no_drag_matches_parabola():
    ball = BallIntegrator((0.0, 0.0, 1.0), (5.0, 1.0, 7.0), drag_k=0.0)
    ball.advance_to(100)
    t = 1.0
    expected = np.array([5.0 * t, 1.0 * t, 1.0 + 7.0 * t - 0.5 * 9.81 * t**2])
    # semi-implicit Euler error is O(dt): about g*t*dt/2 in z
    assert np.allclose(ball.position, expected, atol=0.06)
    assert np.isclose(ball.velocity[2], 7.0 - 9.81 * t)


def test_semi_implicit_order():
    p, v = step_ball(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.0, dt=0.01)
    assert np.isclose(v[2], -0.0981)
    assert np.isclose(p[2], -0.0981 * 0.01)  # position uses the updated velocity


def test_drag_opposes_velocity_and_shortens_range():
    v = np.array([3.0, 0.0, 4.0])
    a = ball_acceleration(v, 0.1) - ball_acceleration(v, 0.0)
    assert np.allclose(a, -0.1 * 5.0 * v)

    free = BallIntegrator((0, 0, 1), (6, 0, 7), 0.0)
    dragged = BallIntegrator((0, 0, 1), (6, 0, 7), 0.05)
    free.advance_to(120)
    dragged.advance_to(120)
    assert dragged.position[0] < free.position[0]


def test_deterministic():
    a = BallIntegrator((0.5, 0, 1.1), (6, 0.3, 7), 0.015)
    b = BallIntegrator((0.5, 0, 1.1), (6, 0.3, 7), 0.015)
    a.advance_to(250)
    b.advance_to(250)
    assert np.array_equal(a.position, b.position)

import numpy as np

from court_survival.km import km_curve


def test_km_steps_include_initial_level_and_zero_time_event():
    times = np.array([0, 1, 1, 2, 2, 2, 4, 5], dtype=float)
    events = np.array([1, 1, 0, 1, 0, 1, 0, 1], dtype=bool)
    x, survival = km_curve(times, events)
    np.testing.assert_allclose(x, [0, 0, 1, 2, 4, 5])
    np.testing.assert_allclose(survival, [1, 7/8, 3/4, 9/20, 9/20, 0])

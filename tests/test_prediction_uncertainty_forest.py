"""Native-estimator parity and boundary tests for compact forest inference."""
import numpy as np
import pytest
from scipy import sparse
from sksurv.ensemble import RandomSurvivalForest


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(40, 3))
    y = np.empty(40, dtype=[("event", "?"), ("time", "f8")])
    y["event"] = np.arange(40) % 3 != 0
    y["time"] = 8 + 2 * np.arange(40)
    return RandomSurvivalForest(n_estimators=9, min_samples_leaf=2, n_jobs=1,
                                random_state=31).fit(x, y), x


def native(estimator, x, times):
    functions = estimator.predict_survival_function(x)
    # Canonical predict_matrix uses survival=1 before the first observed time;
    # a bare StepFunction would extend its first stored level backwards.
    return np.array([[1. if day < fn.x[0] else fn(day) for day in times] for fn in functions])


def test_matches_native_steps_for_dense_sparse_and_many_new_profiles(fitted):
    from court_survival.uncertainty.forest import pack_forest, predict_forest
    estimator, x = fitted
    times = np.array([1, 8, 9, 10, 15, 31, 60, 86])
    profiles = np.vstack([x, np.random.default_rng(21).normal(size=(257, 3))])
    packed = pack_forest(estimator, times)
    expected = native(estimator, profiles, times)
    np.testing.assert_array_equal(predict_forest(packed, profiles), expected)
    np.testing.assert_array_equal(predict_forest(packed, sparse.csr_matrix(profiles)), expected)
    assert predict_forest(packed, profiles[:0]).shape == (0, len(times))


def test_initial_event_free_grid_has_no_invented_changes(fitted):
    from court_survival.uncertainty.forest import pack_forest, predict_forest
    estimator, x = fitted
    np.testing.assert_array_equal(predict_forest(pack_forest(estimator, [1, 2, 3]), x),
                                  np.ones((len(x), 3)))


@pytest.mark.parametrize("times", [[], [0, 1], [2, 1], [1, 1], [1.5], [181], [87],
                                  [np.nan], [[1]], [True], ["1"]])
def test_rejects_invalid_or_unsupported_target_days(fitted, times):
    from court_survival.uncertainty.forest import pack_forest
    with pytest.raises(ValueError):
        pack_forest(fitted[0], times)


def test_compares_native_float32_inputs_against_float64_split_thresholds():
    from court_survival.uncertainty.forest import pack_forest, predict_forest
    left = np.nextafter(np.float32(2.), np.float32(np.inf), dtype=np.float32)
    right = np.nextafter(left, np.float32(np.inf), dtype=np.float32)
    # This midpoint rounds to the upper float32 endpoint: converting the input
    # is essential, while rounding the saved threshold would change a split.
    x = np.repeat([[left], [right]], 6, axis=0)
    y = np.array([(True, 2.)] * 6 + [(True, 10.)] * 6,
                 dtype=[("event", "?"), ("time", "f8")])
    estimator = RandomSurvivalForest(n_estimators=1, bootstrap=False, min_samples_leaf=1,
                                     min_samples_split=2, random_state=4).fit(x, y)
    threshold = estimator.estimators_[0].tree_.threshold[0]
    assert float(left) < threshold < float(right)
    assert np.float32(threshold) == right
    probe = threshold
    profiles = np.array([[left], [right], [probe]])
    np.testing.assert_array_equal(predict_forest(pack_forest(estimator, [1, 2, 10]), profiles),
                                  native(estimator, profiles, [1, 2, 10]))


def test_accepts_empty_design_only_for_computational_zero_column():
    from court_survival.uncertainty.forest import pack_forest, predict_forest
    y = np.array([(True, 3.), (False, 5.), (True, 8.), (True, 10.)],
                 dtype=[("event", "?"), ("time", "f8")])
    estimator = RandomSurvivalForest(n_estimators=3, min_samples_leaf=1,
                                     random_state=12, n_jobs=1).fit(np.zeros((4, 1)), y)
    packed = pack_forest(estimator, [1, 3, 8])
    np.testing.assert_array_equal(predict_forest(packed, sparse.csr_matrix((5, 0))),
                                  native(estimator, np.zeros((5, 1)), [1, 3, 8]))


def test_rejects_wrong_feature_count_and_nonfinite_profiles(fitted):
    from court_survival.uncertainty.forest import pack_forest, predict_forest
    packed = pack_forest(fitted[0], [1, 10])
    for profiles in (np.zeros((2, 0)), np.zeros((2, 2)), np.array([[np.nan, 0, 1]]),
                     np.array([[np.inf, 0, 1]]), np.zeros(3)):
        with pytest.raises(ValueError):
            predict_forest(packed, profiles)

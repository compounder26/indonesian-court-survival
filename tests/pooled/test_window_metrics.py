import numpy as np
import pandas as pd
import pytest
from sksurv.metrics import brier_score, integrated_brier_score
from court_survival.pooled.metrics import brier_curve, score_ibs_windows, survival_target


def test_day_one_brier_is_estimable_before_any_event_or_observation():
    frame = pd.DataFrame({"event": [True, False, True], "residual_days": [10., 20., 30.]})
    times = np.arange(1., 6.)
    result = brier_curve(frame, frame, np.ones((3, 5)), times, {"support": {"min_effective_n": 0}})
    assert result.supported.all()
    np.testing.assert_array_equal(result.brier, 0.)


def test_brier_and_ibs_match_native_library_on_shared_supported_times():
    frame = pd.DataFrame({"event": [True, False, True, True], "residual_days": [2., 5., 8., 12.]})
    times = np.arange(2., 10.)
    probability = np.exp(-times[None, :] / np.array([5., 8., 12., 15.])[:, None])
    cfg = {"support": {"minimum_G": .01, "max_ipcw_weight": 100, "min_effective_n": 0}}
    ours = brier_curve(frame, frame, probability, times, cfg)
    y = survival_target(frame)
    np.testing.assert_allclose(ours.brier, brier_score(y, y, probability, times)[1])
    assert np.trapezoid(ours.brier, times)/(times[-1]-times[0]) == pytest.approx(
        integrated_brier_score(y, y, probability, times))


def test_window_scoring_keeps_each_exact_window_and_does_not_require_auc():
    frame = pd.DataFrame({"event": [True, False, True], "residual_days": [10., 20., 30.]})
    times = np.arange(1., 31.)
    scores = score_ibs_windows(frame, frame, np.ones((3, 30)), times, [5, 15, 30],
                              {"support": {"min_effective_n": 0}})
    assert scores[5]["supported"] and scores[15]["supported"]
    assert not scores[30]["supported"]  # No extrapolation past observed follow-up.
    assert scores[5]["ibs"] == 0.

import numpy as np
import pandas as pd
import pytest
from sksurv.metrics import brier_score, integrated_brier_score
from court_survival.pooled.percentile_brier import percentile_grid, score_percentile_brier
from court_survival.pooled.metrics import survival_target


def test_grid_matches_guide_and_uses_observed_event_and_censor_times():
    frame = pd.DataFrame({'event': [True, False, True, False], 'residual_days': [2., 10., 20., 40.]})
    times, bounds = percentile_grid(frame)
    low, high = np.percentile(frame.residual_days, [10, 90])
    np.testing.assert_array_equal(times, np.arange(low, high + 1))
    assert bounds == (low, high)


def test_brier_and_ibs_match_native_with_unsupported_times_suppressed():
    frame = pd.DataFrame({'event': [True, True, False, True, False, True], 'residual_days': [2., 6., 15., 20., 30., 40.]})
    times = np.arange(6., 21.)
    pred = np.exp(-np.arange(1, 7)[:, None] * times / 100)
    cfg = {'support': {'min_horizon_events': 1, 'min_horizon_controls': 1, 'minimum_G': .1, 'min_effective_n': 1, 'max_ipcw_weight': 10}}
    daily, ibs = score_percentile_brier(frame, pred, times, cfg)
    y = survival_target(frame)
    np.testing.assert_allclose(daily.brier, brier_score(y, y, pred, times)[1])
    assert ibs == pytest.approx(integrated_brier_score(y, y, pred, times))
    cfg['support']['min_horizon_events'] = 100
    daily, ibs = score_percentile_brier(frame, pred, times, cfg)
    assert daily.brier.isna().all() and np.isnan(ibs)

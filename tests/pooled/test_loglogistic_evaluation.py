"""Matched evaluation must preserve row identity and independent metric support."""
import numpy as np
import pandas as pd
import pytest


def sample():
    return pd.DataFrame(dict(case_id=np.arange(120), residual_days=np.tile(np.arange(1,31),4),
        event=np.arange(120)%3 != 0, court_type='PA',court_name=np.repeat(np.arange(12),10)))


def test_fixed_window_scoring_keeps_ibs_when_endpoint_auc_unavailable():
    from court_survival.parametric.evaluation import score_matrix
    frame = sample()
    frame['event'] = False
    frame.loc[frame.residual_days.ge(10),'event'] = True
    times = np.arange(1,6,dtype=float)
    probability = np.full((len(frame),len(times)),.9)
    score, daily, calibration = score_matrix(frame,probability,times,{},horizons=[5])
    assert score['supported_ibs']
    assert np.isfinite(score['test_ibs'])
    assert np.isnan(score['auc'])
    assert len(daily) == 5 and len(calibration) > 0


def test_saved_parametric_predictions_reject_different_checkpoint_rows():
    from court_survival.parametric.evaluation import checked_loglogistic_predictions
    frame = sample()
    task = dict(row_identity={'test_evaluation':'incorrect'}, encoder=None, models={})
    with pytest.raises(ValueError,match='identity'):
        checked_loglogistic_predictions(task,frame,30,np.arange(1,31))


def test_fixed_window_scoring_never_shortens_an_unsupported_window():
    from court_survival.parametric.evaluation import score_matrix
    frame = sample()
    times = np.arange(1,41,dtype=float)
    score, _, _ = score_matrix(frame,np.full((len(frame),len(times)),.9),times,{},horizons=[30])
    assert not score['supported_ibs'] and np.isnan(score['test_ibs'])
    assert score['ibs_end'] == 40

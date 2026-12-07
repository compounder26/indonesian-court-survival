"""Supplementary resampling contracts on tiny censored data, not coverage claims."""
import copy
import importlib

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sksurv.nonparametric import kaplan_meier_estimator


def module(name):
    return importlib.import_module('court_survival.uncertainty.' + name)


@pytest.fixture
def filings():
    return pd.DataFrame({
        'case_id': ['a', 'b', 'c', 'd', 'e', 'f'],
        'court_type': ['PA'] * 4 + ['PN'] * 2,
        'court_name': ['Court A'] * 4 + ['Court B'] * 2,
        'registration_date': pd.to_datetime(['2026-01-01', '2026-01-02',
            '2026-01-09', '2026-01-16', '2026-01-01', '2026-01-09'])})


def test_keyed_weights_preserve_courts_and_checkpoint_block_draws(filings):
    resampling = module('resampling')
    before = filings.copy(deep=True)
    weights = resampling.block_weights(filings, 4)
    assert np.isfinite(weights).all() and (weights > 0).all()
    np.testing.assert_allclose([weights[:4].sum(), weights[4:].sum()], [4., 2.])
    assert weights[0] == weights[1]
    order = [5, 0, 4, 2, 1, 3]
    np.testing.assert_array_equal(resampling.block_weights(filings.iloc[order], 4), weights[order])
    subset = resampling.block_weights(filings.iloc[[0, 2, 3]], 4)
    # Removing filings changes only the common within-court normalization.
    np.testing.assert_allclose(subset / subset[0], weights[[0, 2, 3]] / weights[0])
    assert not np.allclose(weights, resampling.block_weights(filings, 5))
    pd.testing.assert_frame_equal(filings, before)


def test_block_summary_flags_few_blocks_without_exporting_filings(filings):
    result = module('resampling').block_summary(filings)
    assert result['block_days'] == 7
    assert [(r['n'], r['n_blocks'], r['available']) for r in result['courts']] == [
        (4, 3, False), (2, 2, False)]
    assert all(r['reason'] for r in result['courts'])
    assert all(set(r) == {'court_type', 'court_name', 'n', 'n_blocks', 'available', 'reason'}
               for r in result['courts'])
    assert module('resampling').block_summary(filings, min_blocks=2)['courts'][0]['available']


@pytest.mark.parametrize('change', ['missing_court', 'missing_date', 'zero_block', 'negative_replicate'])
def test_block_weights_reject_unknown_identity_and_invalid_controls(filings, change):
    kwargs = {}
    if change == 'missing_court':
        filings.loc[0, 'court_name'] = None
    elif change == 'missing_date':
        filings.loc[0, 'registration_date'] = pd.NaT
    elif change == 'zero_block':
        kwargs['block_days'] = 0
    with pytest.raises(ValueError):
        module('resampling').block_weights(filings, -1 if change == 'negative_replicate' else 0, **kwargs)


@pytest.fixture
def aft_data():
    from court_survival.parametric.models import fit
    rng = np.random.default_rng(41)
    x = sparse.csr_matrix(rng.normal(size=(140, 2)))
    latent = np.exp(2.5 + np.asarray(x @ [.25, -.1]).ravel() + rng.logistic(size=140) / 2.)
    censor = rng.uniform(5, 40, 140)
    time, event = np.minimum(latent, censor), latent <= censor
    point = fit('loglogistic', 'aft', x, time, event, .001)
    return point, x, time, event


def test_aft_draw_refits_shape_scale_and_coefficients_without_mutating_point(aft_data):
    point, x, time, event = aft_data
    original = copy.deepcopy(point)
    weights = np.linspace(.2, 1.8, len(time))
    draw = module('aft').fit_one(point, x, time, event, weights)
    assert draw['baseline'].shape == (2,) and draw['coefficients'].shape == (2,)
    assert np.isfinite(np.r_[draw['baseline'], draw['coefficients']]).all()
    assert np.all(np.abs(draw['baseline'] - point['baseline']) > 1e-5)
    assert np.max(np.abs(draw['coefficients'] - point['coefficients'])) > 1e-5
    from court_survival.parametric.models import objective
    parameters = np.r_[draw['baseline'], draw['coefficients']]
    _, gradient = objective('loglogistic', 'aft', x, time, event, point['alpha'], weights)(parameters)
    assert np.max(np.abs(gradient)) < 3e-4
    np.testing.assert_array_equal(point['baseline'], original['baseline'])
    np.testing.assert_array_equal(point['coefficients'], original['coefficients'])
    assert point['alpha'] == original['alpha']


def test_aft_iterator_keeps_failed_replicate_positions(aft_data):
    point, x, time, event = aft_data
    count = len(time)
    result = module('aft').fit_draws(point, x, time, event,
        iter([np.ones(count), np.zeros(count), np.linspace(.5, 1.5, count)]))
    assert result['attempted'] == 3 and result['successful'] == [0, 2]
    assert result['failed'][0]['replicate'] == 1 and result['failed'][0]['reason']
    assert result['baseline_draws'].shape == (3, 2)
    assert result['coefficient_draws'].shape == (3, 2)
    assert np.isnan(result['baseline_draws'][1]).all()
    assert np.isnan(result['coefficient_draws'][1]).all()
    np.testing.assert_allclose(result['baseline_draws'][0], point['baseline'], atol=2e-4)


def test_aft_iterator_records_optimizer_nonconvergence(aft_data):
    point, x, time, event = aft_data
    result = module('aft').fit_draws(point, x, time, event,
        [np.linspace(.05, 2., len(time))], maxiter=1)
    assert result['successful'] == [] and len(result['failed']) == 1
    assert np.isnan(result['baseline_draws']).all()


def test_weighted_km_matches_literal_replication_with_event_censor_ties():
    time = np.array([1., 1., 2., 3., 3., 4.])
    event = np.array([1, 0, 1, 0, 1, 1], bool)
    weights = np.array([2, 3, 1, 2, 1, 2])
    query = np.array([0., 1., 1.5, 2., 3., 4.])
    u, survival = kaplan_meier_estimator(np.repeat(event, weights), np.repeat(time, weights))
    expected = np.r_[1., survival[0], survival[0], survival[1:]]
    actual = module('km').weighted_curve(event, time, weights, query)
    np.testing.assert_allclose(actual, expected, atol=1e-15)
    np.testing.assert_allclose(module('km').weighted_curve(event, time, weights * 3.7, query), expected)
    assert (np.diff(actual) <= 0).all() and actual[-1] == 0


def test_km_iterator_keeps_invalid_draw_and_pending_filings():
    event, time = np.array([1, 0, 1], bool), np.array([1., 2., 3.])
    result = module('km').fit_draws(event, time, iter([[1., 1., 1.], [1., -1., 1.]]), [1., 2., 3.])
    assert result['attempted'] == 2 and result['successful'] == [0]
    assert result['failed'][0]['replicate'] == 1 and result['failed'][0]['reason']
    np.testing.assert_allclose(result['survival_draws'][0], [2 / 3, 2 / 3, 0])
    assert np.isnan(result['survival_draws'][1]).all()
    np.testing.assert_array_equal(module('km').weighted_curve([0, 0], [1., 2.], [1., 1.], [1., 2.]), [1., 1.])


@pytest.mark.parametrize('event,time,weights,query', [
    ([1, 0], [1., 0.], [1., 1.], [1.]),
    ([1, 2], [1., 2.], [1., 1.], [1.]),
    ([1, 0], [1., 2.], [1., np.nan], [1.]),
    ([1, 0], [1., 2.], [1., 1.], [2., 1.]),
])
def test_km_rejects_malformed_outcomes_weights_and_query(event, time, weights, query):
    with pytest.raises(ValueError):
        module('km').weighted_curve(event, time, weights, query)

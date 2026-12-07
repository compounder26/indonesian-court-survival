"""Censoring-aware diagnostics and resumable selection on synthetic partitions."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def test_censoring_sampler_retains_unidentified_tail_mass():
    from court_survival.parametric.diagnostics import censoring_sample
    # At day 2, one judgment leaves before one of the two remaining cases
    # is censored. G drops to 1/2 and keeps its remaining mass at infinity.
    t = np.array([1., 2., 2., 3.])
    e = np.array([True, True, False, True])
    values = censoring_sample(t, e, 30000, np.random.default_rng(12))
    assert set(values[np.isfinite(values)]) == {2.}
    assert .48 < np.isfinite(values).mean() < .52


def test_ks_distance_checks_both_sides_of_judgment_steps():
    from court_survival.parametric.diagnostics import ks_distance
    # Two complete events: S just before time 1 is 1 and after is 1/2.
    statistic = ks_distance(np.array([1., 2.]), np.ones(2, bool),
        dict(family='exponential', baseline=np.array([0.])), end=2)
    np.testing.assert_allclose(statistic, 1-np.exp(-1), atol=1e-12)


def test_ks_includes_support_endpoint_when_no_observation_occurs_there():
    from court_survival.parametric.diagnostics import ks_distance
    value = ks_distance(np.array([1.,10.]), np.array([False,True]),
        dict(family='exponential',baseline=np.array([0.])),end=5.)
    np.testing.assert_allclose(value,1-np.exp(-5),atol=1e-12)


def test_bootstrap_ks_is_reproducible_and_refits_censored_data():
    from court_survival.parametric.diagnostics import distribution_fit
    rng = np.random.default_rng(60)
    raw = np.maximum(1., np.rint(rng.exponential(30, 300)))
    censor = rng.integers(15, 110, 300)
    t, e = np.minimum(raw, censor), raw <= censor
    a = distribution_fit('exponential', t, e, window=60, replicates=9, seed=5)
    b = distribution_fit('exponential', t, e, window=60, replicates=9, seed=5)
    assert a['summary']['n'] == 300
    assert a['summary']['events'] == int(e.sum())
    assert a['summary']['ks_bootstrap_success'] == 9
    assert a['summary']['ks_p_working_iid'] == b['summary']['ks_p_working_iid']
    assert 0 < a['summary']['ks_p_working_iid'] <= 1
    assert a['summary']['aic'] == pytest.approx(-2*a['summary']['log_likelihood']+2)


def frames():
    rng = np.random.default_rng(71)
    n = 720
    frame = pd.DataFrame(dict(case_id=np.arange(n).astype(str), court_type='PA',
        province='P', court_class='I', court_name=np.where(np.arange(n)%2, 'A', 'B'),
        case_classification=np.where(np.arange(n)%3, 'civil', 'other'),
        partition=np.repeat(['train', 'tune', 'test'], [360, 180, 180])))
    t = rng.exponential(55*np.exp(.4*(frame.court_name == 'A')), n)
    censor = rng.uniform(30, 180, n)
    frame['residual_days'] = np.maximum(1., np.rint(np.minimum(t, censor)))
    frame['event'] = t <= censor
    return dict(train=frame.iloc[:360].copy(), tune_evaluation=frame.iloc[360:540].copy(),
        development=frame.iloc[:540].copy(), test_evaluation=frame.iloc[540:].copy())


def test_parallel_task_selects_validation_and_rejects_stale_or_modified_cache(tmp_path):
    from court_survival.parametric.analysis import make_bundle, fit_task, load_task, settings
    options = settings(dict(windows=[10, 20], alphas=[0., .001], ks_replicates=9,
                            bootstrap_replicates=9, maxiter=300))
    cfg = dict(support=dict(minimum_G=.05, min_effective_n=5, max_ipcw_weight=20))
    bundle = make_bundle(frames(), 'context', cfg, options)
    result = fit_task(bundle, 'weibull', 'aft', options, tmp_path, 'source-binding')
    assert len(result['scores']) == 2
    assert len(result['candidates']) == 4
    assert all(row['status'] == 'complete' for row in result['candidates'])
    for score in result['scores']:
        candidates = [c for c in result['candidates'] if c['window'] == score['window']]
        assert score['validation_ibs'] == min(c['validation_ibs'] for c in candidates)
        assert np.isfinite(score['test_ibs'])
    cached = load_task(tmp_path, result['signature'])
    assert cached['signature'] == result['signature']
    assert load_task(tmp_path, 'different-producer') is None
    with (tmp_path/'result.joblib').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='artifact'):
        load_task(tmp_path, result['signature'])


def test_model_selection_ignores_test_scores_and_marks_absent_candidates():
    from court_survival.parametric.runner import select_winners
    table = pd.DataFrame([
        dict(day=0, arm='context', window=30, family='weibull', structure='aft', alpha=.001,
             validation_ibs=.15, test_ibs=.23, status='complete'),
        dict(day=0, arm='context', window=30, family='gamma', structure='ph', alpha=0.,
             validation_ibs=.17, test_ibs=.12, status='complete'),
        dict(day=15, arm='process', window=30, family='weibull', structure='aft', alpha=.001,
             validation_ibs=np.nan, test_ibs=np.nan, status='failed'),
    ])
    winners = select_winners(table)
    assert len(winners) == 1
    assert winners.iloc[0].family == 'weibull'
    table.loc[0, 'test_ibs'] = .9
    assert select_winners(table).iloc[0].family == 'weibull'


def test_test_calibration_failure_cannot_change_selected_penalty(tmp_path, monkeypatch):
    from court_survival.parametric import analysis
    options = analysis.settings(dict(windows=[10,20],alphas=[.001,.01],ks_replicates=9,
        bootstrap_replicates=9,maxiter=300))
    bundle = analysis.make_bundle(frames(),'context',dict(support=dict(minimum_G=.05,min_effective_n=5,max_ipcw_weight=20)),options)
    original = analysis.fit_task(bundle,'weibull','aft',options,tmp_path/'good','source')
    def failed_calibration(*args, **kwargs):
        raise ValueError('test-only calibration failure')
    monkeypatch.setattr(analysis,'_calibration',failed_calibration)
    failed = analysis.fit_task(bundle,'weibull','aft',options,tmp_path/'failed','source')
    assert [r.get('alpha') for r in failed['scores']] == [r.get('alpha') for r in original['scores']]
    assert set(failed['models']) == {10,20}
    assert any(r['phase'] == 'test_calibration' for r in failed['failures'])


def test_changed_aggregation_dependency_invalidates_saved_results(tmp_path, monkeypatch):
    import json
    from court_survival.parametric import runner, analysis
    from court_survival.runtime import sha256
    options = analysis.settings()
    aggregate = runner.aggregate_producers()
    receipt = dict(status='complete',settings=options,producer_sha256=runner.fit_producers(),
        versions=runner.versions(),runner_sha256=sha256(runner.__file__),
        diagnostic_producer_sha256={},aggregate_producer_sha256=aggregate,
        inputs={},references={str(w):{} for w in options['windows']},task_receipts={},artifacts={})
    monkeypatch.setattr(analysis,'OUT',tmp_path)
    monkeypatch.setattr(runner,'reference_bindings',lambda w:{})
    (tmp_path/'receipt.json').write_text(json.dumps(receipt),encoding='utf8')
    assert runner.read_results()['receipt']['status'] == 'complete'
    changed = dict(aggregate)
    changed['code/court_survival/pooled/comparisons.py'] = 'changed-statistical-code'
    monkeypatch.setattr(runner,'aggregate_producers',lambda:changed)
    with pytest.raises(ValueError,match='aggregation'):
        runner.read_results()

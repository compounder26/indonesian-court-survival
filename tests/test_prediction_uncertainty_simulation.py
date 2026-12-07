"""Small synthetic pilot checks; these do not validate production coverage."""
import importlib
import json

import numpy as np
import pytest


def api():
    return importlib.import_module('court_survival.uncertainty.simulation')


def test_protocol_is_reproducible_and_hash_binds_the_declared_budget():
    first = api().protocol(datasets=2, replicates=3, seed=71, seconds=10)
    second = api().protocol(datasets=2, replicates=3, seed=71, seconds=10)
    assert first == second
    assert first['config_sha256'] != api().protocol(datasets=2, replicates=4, seed=71, seconds=10)['config_sha256']
    assert first['config']['max_rss_bytes'] == 2**30
    assert first['config']['release_validation'] is False
    assert first['config']['confidence_level'] == .95
    assert first['config']['release_claim'] == 'pointwise_survival_and_median'
    assert first['config']['windows'] == [30, 60, 90, 180]
    assert first['config']['times'] == list(range(1, 181))
    assert first['config']['administrative_cutoff_days'] == 400
    assert first['config']['random_censor_lower_days'] == 15
    assert first['config']['random_censor_upper_days'] == 300
    assert first['config']['censoring_law'] == 'minimum_of_administrative_and_independent_uniform'
    assert set(first['config']['methods']) == {'cox_influence','cox_elastic_frw','cox_lasso_frw','aft','aft_unpenalized','km','forest'}
    assert first['config']['aft_unpenalized_alpha'] == 0.
    assert first['config']['aft_uncertainty_method'] == 'stratified_block_bootstrap_t_logit_information_curve_union'
    assert first['config']['singleton_stratum_policy'] == 'condition_fixed'
    assert first['config']['aft_bread_policy'] == 'equilibrated_estimable_subspace'


def test_confirmation_resource_extension_is_explicit_and_bounded():
    config = api().protocol(datasets=25, replicates=199, seconds=1150)['config']
    assert config['seconds'] == 1150
    assert config['replicates'] == 199 and config['confidence_level'] == .95
    with pytest.raises(ValueError):
        api().protocol(seconds=2401)


def test_gaussian_copula_samples_preserve_known_marginal_truth_and_named_courts():
    declared = api().protocol(datasets=1, replicates=3, seed=71, seconds=10)
    sample = api().generate_sample('aft', 'shared_week', 0, declared['config'])
    repeated = api().generate_sample('aft', 'shared_week', 0, declared['config'])
    np.testing.assert_array_equal(sample['frame'].residual_days, repeated['frame'].residual_days)
    np.testing.assert_allclose(sample['truth_survival'][19], 1 / (1 + (20 / 90)**2))
    assert sample['truth_median'] == 90
    assert sample['frame'].court_name.nunique() == 8
    assert sample['x'].shape == (400, 9)
    assert (sample['frame'].residual_days > 0).all()
    assert sample['frame'].event.any() and not sample['frame'].event.all()
    assert ((~sample['frame'].event) & (sample['frame'].residual_days < 180)).any()
    assert np.all(sample['censor_time'] <= 300)
    assert sample['dependence_rho'] == .35
    assert set(sample['profiles']) == {'reference', 'zero_effect_court_contrast'}
    contrast = sample['profiles']['zero_effect_court_contrast']
    assert contrast['x'][5] == 1 and np.count_nonzero(contrast['x']) == 1
    np.testing.assert_array_equal(contrast['truth_survival'], sample['truth_survival'])


def test_sparse_block_controls_are_unavailable_without_nominal_coverage_claim():
    controls = api().negative_controls()
    assert {row['name'] for row in controls} == {'few_blocks', 'rare_court'}
    assert all(row['available'] is False and row['nominal_coverage_claim'] is False for row in controls)
    assert all(row['reason'] for row in controls)


def test_wilson_reports_sampling_precision_including_zero_coverage():
    result = api().wilson(0, 20)
    assert result['lower'] == 0
    assert result['upper'] == pytest.approx(.161125, abs=1e-5)
    assert result['estimate'] == 0 and result['n'] == 20
    assert api().wilson(0, 0)['estimate'] is None


def test_chunk_aggregation_recomputes_precision_and_weights_bias_by_dataset_count():
    chunks = []
    for seed, n, covered, median, bias in [(1, 2, 1, 2, .1), (2, 5, 4, 2, -.2)]:
        chunks.append(dict(protocol=dict(config=dict(seed=seed)), results=[dict(
            scenario='independent', method='aft', attempted_datasets=n + 1, completed_datasets=n,
            profile='reference', whole_curve_coverage=dict(covered=covered, n=n),
            survival_coverage=dict(covered=covered), median_coverage=dict(covered=median),
            failures=[dict(dataset=3, reason='explicit failure')], failed_replicate_count=1,
            mean_survival_point_bias=bias, mean_survival_interval_width=.2,
            unbounded_median_upper_count=1)]))
    row = api().aggregate_chunks(chunks)[0]
    assert row['attempted_datasets'] == 9 and row['completed_datasets'] == 7
    assert row['survival_coverage']['estimate'] == pytest.approx(5 / 7)
    assert row['median_coverage']['estimate'] == pytest.approx(4 / 7)
    assert row['failure_as_noncoverage']['estimate'] == pytest.approx(5 / 9)
    assert row['whole_curve_coverage']['estimate'] == pytest.approx(5 / 7)
    assert row['whole_curve_failure_as_noncoverage']['estimate'] == pytest.approx(5 / 9)
    assert row['mean_survival_point_bias'] == pytest.approx(-.8 / 7)
    assert row['unbounded_median_upper_count'] == 2 and row['failed_replicate_count'] == 2
    assert [failure['chunk_seed'] for failure in row['failures']] == [1, 2]


def test_larger_protocol_declares_actual_tail_rule_and_precision_limit():
    config = api().protocol(datasets=25, replicates=199)['config']
    assert config['interval_quantile_method'] == 'weibull_type6'
    assert config['band_method'] == 'union_supremum_daily_grid'
    assert config['band_construction'] == 'union_standardized_and_probability_supremum'
    assert config['gaussian_replicates'] == 1999 and config['gaussian_seed'] == 20261106
    assert '199' in config['precision_reason'] and '25' in config['precision_reason']


def test_median_beyond_prefix_is_a_reporting_category_requiring_the_upper_flag():
    summary = dict(median_lower_days=20., median_upper_days=None,
        median_lower_beyond_window=False, median_upper_beyond_window=True)
    target = api()._median_target(summary, truth_median=90, window=60)
    assert target == dict(median_covered=True, finite_median_truth=False,
        beyond_window_median_truth=True, truth_median_category='not_identified_within_horizon')
    assert api()._median_target(summary, 30, 60)['median_covered']
    finite_upper = dict(summary, median_upper_days=50., median_upper_beyond_window=False)
    assert not api()._median_target(finite_upper, 90, 60)['median_covered']
    beyond_lower = dict(summary, median_lower_days=None, median_lower_beyond_window=True)
    assert not api()._median_target(beyond_lower, 30, 60)['median_covered']


def test_prefix_aggregation_keeps_windows_and_median_subgroups_separate():
    base = dict(scenario='independent', method='aft', profile='reference',
        attempted_datasets=2, completed_datasets=2, survival_coverage=dict(covered=2),
        endpoint_probability_coverage=dict(covered=2), median_coverage=dict(covered=1),
        finite_median_truth_count=0, beyond_window_median_truth_count=2,
        finite_median_coverage=dict(covered=0, n=0), beyond_window_median_coverage=dict(covered=1, n=2),
        failures=[], failed_replicate_count=0, unbounded_median_upper_count=1)
    chunk = dict(protocol=dict(config=dict(seed=1)), results=[dict(base, window=window)
        for window in (30, 60)])
    rows = api().aggregate_chunks([chunk])
    assert [row['window'] for row in rows] == [30, 60]
    assert all(row['endpoint_probability_coverage']['n'] == 2 for row in rows)
    assert all(row['finite_median_coverage']['n'] == 0 for row in rows)
    assert all(row['beyond_window_median_coverage']['estimate'] == .5 for row in rows)


def test_every_prefix_reinvokes_inference_on_the_same_fitted_draw_state(monkeypatch):
    module = api()
    config = module.protocol(datasets=1, replicates=3, n=80, trees=1)['config']
    sample = module.generate_sample('km', 'independent', 0, config)
    monkeypatch.setattr(module.producer, 'fit_draw', lambda *args:
        dict(survival=np.exp(-np.asarray(config['times']) / 90)))
    calls = []
    def interval(state, x, point):
        calls.append((id(state), len(state['times']), len(point)))
        summary = dict(median_lower_days=None, median_upper_days=None,
            median_lower_beyond_window=True, median_upper_beyond_window=True)
        return summary, np.zeros(len(point)), np.ones(len(point))
    monkeypatch.setattr(module.inference, 'intervals', interval)
    class Budget:
        def check(self):
            pass
    results = module._evaluate('km', sample, config, Budget())
    assert [row['window'] for row in results] == [30, 60, 90, 180]
    assert [call[2] for call in calls] == [30, 60, 90, 180]
    assert {call[1] for call in calls} == {180}
    assert len({call[0] for call in calls}) == 1


@pytest.mark.parametrize('method,alpha', [('aft',.0001),('aft_unpenalized',0.)])
def test_aft_simulation_uses_production_factor_state_and_explicit_policies(monkeypatch,method,alpha):
    module = api()
    config = module.protocol(datasets=1,replicates=3,seed=71)['config']
    sample = module.generate_sample('aft','independent',0,config)
    q = sample['x'].shape[1]+2
    point = dict(family='loglogistic',structure='aft',alpha=alpha,
        baseline=np.array([np.log(90.),np.log(2.)]),coefficients=np.zeros(q-2))
    fits, draws, states = [], [], []
    def fitting(family,structure,x,time,event,penalty):
        fits.append(penalty)
        return point
    monkeypatch.setattr(module.models,'fit',fitting)
    monkeypatch.setattr(module.models,'predict',lambda fit,x,times:
        np.broadcast_to(sample['truth_survival'],(len(x),len(times))).copy())
    def draw(family,fit,x,frame,times,replicate,settings):
        assert family == 'loglogistic_aft' and fit is point
        assert settings['aft_uncertainty_method'] == 'stratified_block_bootstrap_t_logit_information_curve_union'
        assert settings['singleton_stratum_policy'] == 'condition_fixed'
        assert settings['aft_bread_policy'] == 'equilibrated_estimable_subspace'
        draws.append(replicate)
        result = dict(coefficient=point['coefficients'],baseline=point['baseline'],
            covariance_factor_tri=np.eye(q)[np.tril_indices(q)],null_basis=np.empty((q,0)),
            studentized=True,**{key:settings[key] for key in
                ('aft_uncertainty_method','singleton_stratum_policy','aft_bread_policy')})
        if replicate == 0:
            result.update(point_theta=np.r_[point['baseline'],point['coefficients']],
                point_covariance_factor_tri=np.eye(q)[np.tril_indices(q)],point_null_basis=np.empty((q,0)),
                point_information_projection=np.eye(q))
        return result
    monkeypatch.setattr(module.producer,'fit_draw',draw)
    def intervals(state,x,curve):
        assert state['kind'] == 'aft' and state['studentized'] is True
        assert state['covariance_factor_tri_draws'].shape == (3,q*(q+1)//2)
        assert len(state['null_bases_draws']) == 3 and state['point_null_basis'].shape == (q,0)
        np.testing.assert_array_equal(state['point_information_projection'],np.eye(q))
        states.append((id(state),len(curve)))
        summary = dict(median_lower_days=1.,median_upper_days=None,median_lower_beyond_window=False,
            median_upper_beyond_window=True,unidentified_time_count=0)
        return summary,np.maximum(0,curve-.05),np.minimum(1,curve+.05)
    monkeypatch.setattr(module.inference,'intervals',intervals)
    import sksurv.ensemble
    monkeypatch.setattr(sksurv.ensemble,'RandomSurvivalForest',lambda **kwargs:pytest.fail('AFT was routed to forest fitting'))
    class Budget:
        def check(self):
            pass
    results = module._evaluate(method,sample,config,Budget())
    assert fits == [alpha] and draws == [0,1,2]
    assert len(results) == 8 and all(not row.get('failure') for row in results)
    assert len({identity for identity,_ in states}) == 1
    assert [width for _,width in states] == [30,60,90,180]*2


def test_correlated_profiles_never_double_the_wilson_dataset_count():
    base = dict(scenario='independent', method='aft', attempted_datasets=2, completed_datasets=2,
        survival_coverage=dict(covered=1), median_coverage=dict(covered=1), failures=[],
        failed_replicate_count=0, mean_survival_point_bias=0., mean_survival_interval_width=.2,
        unbounded_median_upper_count=0)
    chunk = dict(protocol=dict(config=dict(seed=1)), results=[dict(base, profile=name)
        for name in ('reference', 'zero_effect_court_contrast')])
    rows = api().aggregate_chunks([chunk])
    assert len(rows) == 2
    assert {row['profile'] for row in rows} == {'reference', 'zero_effect_court_contrast'}
    assert all(row['survival_coverage']['n'] == 2 for row in rows)


def test_daily_coverage_keeps_each_probability_target_denominator_separate():
    value = api()._daily_coverage([1, 2, 3], [2, 1, 0], 2)
    assert value['times'] == [1, 2, 3] and value['covered'] == [2, 1, 0]
    assert value['n'] == 2 and value['estimate'] == [1., .5, 0.]
    assert value['upper'][-1] == pytest.approx(.657620, abs=1e-5)
    assert api()._daily_coverage([1], [0], 0)['estimate'] == [None]


def test_daily_chunk_counts_are_combined_only_on_the_same_grid():
    base = dict(scenario='independent', method='km', profile='pooled_reference',
        failures=[], failed_replicate_count=0, mean_survival_point_bias=0.,
        mean_survival_interval_width=.2, unbounded_median_upper_count=0)
    chunks = []
    for seed, n, counts in [(1, 2, [2, 1, 0]), (2, 1, [0, 1, 1])]:
        row = dict(base, attempted_datasets=n, completed_datasets=n,
            survival_coverage=dict(covered=1), median_coverage=dict(covered=1),
            pointwise_coverage=dict(times=[1, 2, 3], covered=counts, n=n))
        chunks.append(dict(protocol=dict(config=dict(seed=seed)), results=[row]))
    row = api().aggregate_chunks(chunks)[0]
    assert row['pointwise_coverage']['covered'] == [2, 2, 1]
    assert row['pointwise_coverage']['n'] == 3
    chunks[1]['results'][0]['pointwise_coverage']['times'] = [1, 2, 4]
    with pytest.raises(ValueError, match='grid'):
        api().aggregate_chunks(chunks)






def test_tiny_pilot_exercises_all_families_and_writes_one_honest_receipt(tmp_path):
    output = tmp_path / 'simulation.json'
    result = api().run_pilot(datasets=1, replicates=3, seed=71, seconds=45,
                             output=output, n=160, trees=3)
    saved = json.loads(output.read_text('utf8'))
    assert result['status'] == saved['status'] == 'pilot_insufficient_precision'
    assert saved['protocol']['config']['release_validation'] is False
    assert saved['declared_utc'] <= saved['completed_utc']
    expected = {'cox_influence', 'cox_elastic_frw', 'cox_lasso_frw', 'aft', 'aft_unpenalized', 'km', 'forest'}
    assert {row['method'] for row in result['results']} == expected
    assert {row['scenario'] for row in result['results']} == {'independent', 'shared_week'}
    assert all(row['attempted_datasets'] == 1 for row in result['results'])
    assert all(row['completed_datasets'] == 1 for row in result['results'])
    assert all(row['completed_datasets'] + len(row['failures']) == 1 for row in result['results'])
    assert len(result['results']) == 104
    assert {row['window'] for row in result['results']} == {30, 60, 90, 180}
    assert all(row['whole_curve_coverage']['n'] == 1 for row in result['results'])
    assert all('mean_band_width' in row and 'mean_max_band_width' in row for row in result['results'])
    assert all(row['pointwise_coverage']['n'] == 1 for row in result['results'])
    assert all(len(row['pointwise_coverage']['covered']) == row['window'] for row in result['results'])
    assert all(row['endpoint_probability_coverage'] == row['survival_coverage'] for row in result['results'])
    assert all(row['finite_median_truth_count'] + row['beyond_window_median_truth_count'] == 1
               for row in result['results'])
    assert all(row['finite_median_coverage']['n'] == row['finite_median_truth_count']
               for row in result['results'])
    assert result['resource']['peak_rss_bytes'] < 2**30
    assert result['release_validation'] is False


def test_exhausted_budget_returns_an_honest_partial_receipt(tmp_path, monkeypatch):
    module = api()
    ticks = iter([0.] + [1.] * 100)
    monkeypatch.setattr(module.clock, 'monotonic', lambda: next(ticks))
    result = module.run_pilot(datasets=1, replicates=3, seconds=1e-6,
        output=tmp_path / 'simulation.json', n=80, trees=1)
    assert result['status'] == 'pilot_budget_exhausted'
    assert sum(row['attempted_datasets'] for row in result['results']) == 0
    assert result['release_validation'] is False


@pytest.mark.parametrize('datasets,replicates,seconds', [(0, 3, 10), (1, 1, 10), (1, 3, 0)])
def test_invalid_pilot_budgets_are_rejected(datasets, replicates, seconds):
    with pytest.raises(ValueError):
        api().protocol(datasets=datasets, replicates=replicates, seconds=seconds)

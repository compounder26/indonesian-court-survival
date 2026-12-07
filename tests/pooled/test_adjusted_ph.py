"""Residual time variation must account for the already fitted time effects."""
import numpy as np
import pytest

from court_survival.ph.adjusted_diagnostics import (
    interval_diagnostics, global_diagnostics, interval_scores, BOUNDS,
)


def simulated():
    rng = np.random.default_rng(622)
    n = 18000
    x = rng.normal(size=(n, 2))
    coefficients = np.array([[.9, .25], [-.7, .25], [.4, .25]])
    eta = x @ coefficients.T
    remaining = -np.log(rng.random(n))
    failure = np.full(n, np.inf)
    for k in range(3):
        rate = .012 * np.exp(eta[:, k])
        hit = (failure == np.inf) & (remaining <= 30*rate)
        failure[hit] = 30*k + remaining[hit]/rate[hit]
        remaining -= 30*rate
    censor = rng.uniform(65, 140, n)
    time = np.minimum(np.minimum(failure, censor), 90)
    event = (failure <= censor) & (failure <= 90)
    frozen = np.repeat(eta[:, [0]], 6, axis=1)
    adjusted = np.repeat(eta, 2, axis=1)
    return x, time, event, np.arange(n) % 120, frozen, adjusted


def test_offset_corrections_detect_unmodelled_but_not_already_modelled_changes():
    x, time, event, court, frozen, adjusted = simulated()
    old = interval_diagnostics(x, time, event, court, frozen, {'changing': [0], 'constant': [1]})
    new = interval_diagnostics(x, time, event, court, adjusted, {'changing': [0], 'constant': [1]})
    assert old['tests'][0]['p'] < 1e-12
    assert new['tests'][0]['p'] > .01
    assert all(r['p'] > .01 for r in new['tests'])
    assert old['tests'][0]['max_rms_correction_change'] > 1.
    assert new['tests'][0]['max_rms_correction_change'] < .15
    assert max(abs(np.array(f['coefficients'])).max() for f in new['fits']) < .13
    assert all(r['within_band_df'] == 3 for r in new['tests'])


def test_global_calibration_and_residuals_respect_score_at_risk_time():
    _, time, event, court, frozen, adjusted = simulated()
    old = global_diagnostics(frozen, time, event, court)
    new = global_diagnostics(adjusted, time, event, court)
    assert old['test']['p'] < 1e-12
    assert new['test']['p'] > .01
    assert abs(new['common_multiplier']-1) < .06
    assert max(abs(f['multiplier']-1) for f in new['fits']) < .16
    assert max(abs(b['mean']) for b in new['residual_bins']) < .3


def test_residuals_use_raw_calibration_multiplier_units_not_arbitrary_score_sd():
    _, time, event, court, _, eta = simulated()
    a = global_diagnostics(eta, time, event, court)
    b = global_diagnostics(eta*5, time, event, court)
    np.testing.assert_allclose(b['common_multiplier'], a['common_multiplier']/5, rtol=1e-8)
    np.testing.assert_allclose([r['mean'] for r in b['residual_bins']],
                               np.array([r['mean'] for r in a['residual_bins']])/5, atol=1e-8)


def test_common_support_removes_directions_not_identified_among_interval_events():
    from court_survival.ph.adjusted_diagnostics import supported_design
    x, time, event, _, _, eta = simulated()
    # Curvature supported only by censored observations cannot support a full
    # finite unpenalized effect diagnostic; retain the source's linear piece.
    rare = (~event).astype(float)
    matrix = np.column_stack([x, rare])
    meta = [dict(source_feature='a', column='linear_a'), dict(source_feature='b', column='linear_b'),
            dict(source_feature='a', column='rare_curvature')]
    values, metadata, omitted, blocks = supported_design(matrix, meta, [], time, event, [eta])
    assert values.shape[1] == 2 and len(omitted) == 1
    assert blocks == {'a': [0], 'b': [1]}


def test_interval_likelihood_with_offsets_matches_native_counting_process_and_case_scores():
    from statsmodels.duration.hazard_regression import PHReg
    from court_survival.presentation.predictor_ph import BreslowDesign
    x, time, event, _, _, eta = simulated()
    active = time > 30
    stop = np.minimum(time[active], 45)
    observed = event[active] & (time[active] <= 45)
    offset = eta[active, 2]
    design = BreslowDesign(x[active], stop-30, observed, offset)
    beta = np.array([.1, -.1])
    native = PHReg(stop, x[active], status=observed,
                   entry=np.full(active.sum(), np.nextafter(30., np.inf)), offset=offset, ties='breslow')
    r = design.evaluate(beta, details=True)
    np.testing.assert_allclose(r['loglike'], native.loglike(beta), atol=1e-8)
    np.testing.assert_allclose(r['score'], native.score(beta), atol=1e-9)
    np.testing.assert_allclose(design.case_scores(r).sum(axis=0), r['score'], atol=1e-9)


def test_exact_window_support_failure_is_unavailable_not_truncated():
    x, time, event, court, _, eta = simulated()
    time = np.minimum(time, 70)
    event = event & (time < 70)
    answer = interval_diagnostics(x, time, event, court, eta, {'a': [0]})
    assert answer['status'] == 'unsupported'
    assert answer['tests'] == [] and answer['fits'] == []
    assert global_diagnostics(eta, time, event, court)['status'] == 'unsupported'


def test_score_expansion_uses_correct_band_at_each_event_time():
    import pandas as pd
    from scipy import sparse
    class View:
        def transform(self, frame):
            return sparse.csr_matrix(frame[['x']].to_numpy())
        def time_terms(self, frame):
            return frame[['x']].to_numpy(), ['x']
    frame = pd.DataFrame(dict(x=[1., 2.]))
    model = dict(coefficients=np.array([.2, .5, -.4]), base_keep=[0],
                 time_names=['x'], cuts=[30, 60], stratified=False)
    actual = interval_scores(View(), frame, model)
    np.testing.assert_allclose(actual, np.array([[.2,.2,.7,.7,-.2,-.2],[.4,.4,1.4,1.4,-.4,-.4]]))
    with pytest.raises(ValueError, match='cross'):
        interval_scores(View(), frame, model, bounds=[0, 45, 90])


def test_adjusted_report_keeps_failed_tests_missing_and_labels_multiplier(tmp_path):
    from court_survival.ph.adjusted_report import render_adjusted
    import matplotlib
    matplotlib.use('Agg')
    fit = dict(start=0, end=15, multiplier=1.2, low=.9, high=1.5)
    models = []
    for label in ('original_coxnet', 'spline_ordinary', 'spline_time_varying'):
        models.append(dict(model=label, context_alias=False, **{'global': dict(status='estimable',
            fits=[fit], residual_bins=[dict(day=5., mean=.1)], test=dict(q=.02)),
            'predictors': dict(status='estimable', tests=[dict(source_feature='history_event_count_to_date',
                status='estimable', p=.03, q=.04, within_band_status='unsupported cluster covariance')], fits=[])}))
    receipt = dict(results=[dict(day=30, arm='process', n_cases=4000, n_courts=100, models=models)],
                   completed_utc='synthetic')
    result = render_adjusted(receipt, tmp_path)
    assert len(result['figures']) == 4
    assert all(p.is_file() and p.stat().st_size > 1000 for p in result['figures'])
    assert result['summary'].iloc[0].significant_blocks == 1
    assert result['summary'].iloc[0].supported_within_band_blocks == 0
    assert 'multiplier' in result['captions'][0].lower()
    assert 'total hazard ratio' in ' '.join(result['captions']).lower()


def test_cached_diagnostics_reject_changed_csv_before_display(tmp_path, monkeypatch):
    import json
    from court_survival.ph import adjusted_diagnostics as module
    from court_survival.ph import analysis
    from court_survival.pooled import training
    from court_survival.pooled.utils import signature
    from court_survival.runtime import sha256
    monkeypatch.setattr(module, '_bindings', lambda options: {'inputs': {}})
    monkeypatch.setattr(training, 'fitted_config', lambda: {})
    monkeypatch.setattr(analysis, 'input_bindings', lambda cfg: {})
    monkeypatch.setattr(analysis, 'OUT', tmp_path)
    table = tmp_path/'adjusted_global.csv'
    table.write_text('value\n1\n')
    receipt = dict(signature=signature({'inputs': {}}), status='complete', artifacts={table.name: sha256(table)})
    (tmp_path/'adjusted_diagnostics.json').write_text(json.dumps(receipt))
    assert module.adjusted_diagnostics() == receipt
    table.write_text('value\n2\n')
    with pytest.raises(ValueError, match='artifact changed'):
        module.adjusted_diagnostics()

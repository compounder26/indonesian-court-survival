"""Synthetic consumers of the exploratory PH report, without fitted study data."""
import numpy as np
import pandas as pd
import pytest


def test_stratum_support_counts_events_at_cuts_and_remaining_followup():
    from court_survival.ph.report import stratum_counts
    frame = pd.DataFrame(dict(court_type=['PA', 'PA', 'PN'], court_name=['A', 'B', 'C'],
        residual_days=[30., 90., 100.], event=[True, False, True]))
    table = stratum_counts(frame, day=15, partition='development').set_index('court_type')
    assert table.loc['PA', 'cases'] == 2
    assert table.loc['PA', 'courts'] == 2
    assert table.loc['PA', 'events_through_30'] == 1
    assert table.loc['PA', 'events_through_90'] == 1
    assert table.loc['PA', 'remaining_after_30'] == 1
    assert table.loc['PA', 'remaining_after_90'] == 0
    assert table.loc['PN', 'events_all_followup'] == 1
    assert table.loc['PN', 'events_through_90'] == 0
    assert table.loc['PN', 'remaining_after_90'] == 1


def test_stratum_support_cache_survives_repeated_display_of_the_same_results(tmp_path, monkeypatch):
    import json
    from court_survival.ph import analysis, report
    monkeypatch.setattr(analysis, 'OUT', tmp_path)
    monkeypatch.setattr(analysis, 'fitted_config', lambda: {})
    frame = pd.DataFrame(dict(court_type=['PA', 'PN'], court_name=['A', 'B'],
        residual_days=[30., 100.], event=[True, False]))
    calls = []
    def load(cfg):
        calls.append(1)
        return frame, {}
    monkeypatch.setattr(analysis, 'load_checkpoint_rows', load)
    monkeypatch.setattr(analysis, 'select_cohort', lambda rows, *args: rows)
    monkeypatch.setattr(analysis, 'pooled_frames', lambda *args: dict.fromkeys(
        ('train', 'tune_evaluation', 'development', 'test_evaluation'), frame))
    receipt = dict(status='complete', tasks=[{}], inputs={'frozen': 'bound'}, artifacts={})
    (tmp_path/'receipt.json').write_text(json.dumps(receipt))
    results = dict(receipt=receipt, scores=pd.DataFrame([
        dict(day=day, n_cases=2, n=2) for day in (0, 15, 30, 45, 60)]))
    assert report._with_stratum_support(results) is results
    assert report._with_stratum_support(results) is results
    assert len(calls) == 1
    assert json.loads((tmp_path/'receipt.json').read_text()) == results['receipt']
    assert len(results['stratum_support']) == 40


def synthetic_results():
    forms = ('ordinary', 'stratified', 'time_varying', 'combined')
    comparison, contrasts, scores, daily, calibration, coefficients = [], [], [], [], [], []
    for day in (0, 15, 30, 45, 60):
        for arm in (('context',) if day == 0 else ('context', 'process')):
            for j, form in enumerate(forms):
                value = .18 - .004*j - (.01 if arm == 'process' else 0)
                comparison.append(dict(day=day, arm=arm, formulation=form, ibs=value, n=120))
                scores.append(dict(day=day, arm=arm, formulation=form, selected_form='spline',
                                   alpha=.001, validation_ibs=value+.002, test_ibs=value, n=120,
                                   n_rows=240, n_cases=180, iterations=17, max_gradient=1e-7,
                                   context_alias=arm == 'context' and form in ('time_varying', 'combined')))
                for t in (1, 30, 60, 90):
                    daily.append(dict(day=day, arm=arm, formulation=form, time=t, brier=value,
                                      supported=True, reason=''))
                for t in (30, 60, 90):
                    for risk in (.2, .5, .8):
                        calibration.append(dict(day=day, arm=arm, formulation=form, time=t,
                                                predicted_risk=risk, observed_km_risk=risk+.02,
                                                lower=risk-.05, upper=risk+.08, bin_n=40,
                                                supported=True, reason=''))
                if arm == 'process' and form in ('time_varying', 'combined'):
                    for feature in ('history_event_count_to_date', 'hearing_activity_joint'):
                        for period in (1, 2):
                            coefficients.append(dict(day=day, arm=arm, formulation=form,
                                feature=f'tv__{feature}::period{period}', coefficient=.1*period))
                if form != 'ordinary':
                    contrasts.append(dict(day=day, kind='extension', left=f'ordinary / {arm}',
                                          right=f'{form} / {arm}', delta_ibs=.004*j,
                                          lower=.004*j-.002, upper=.004*j+.002, supported=True))
                if day and arm == 'process':
                    contrasts.append(dict(day=day, kind='information', left=f'{form} / context',
                                          right=f'{form} / process', delta_ibs=.01,
                                          lower=.005, upper=.015, supported=True))
            if arm == 'process':
                for form, value in [('form_linear', .18), ('form_spline', .16)]:
                    comparison.append(dict(day=day, arm=arm, formulation=form, ibs=value, n=120))
                contrasts.append(dict(day=day, kind='functional_form', left='form_linear / process',
                                      right='form_spline / process', delta_ibs=.02,
                                      lower=.01, upper=.03, supported=True))
    candidates = pd.DataFrame([
        dict(day=30, form='linear', formulation='ordinary', alpha=.001,
             validation_ibs=.18, status='complete', iterations=17, max_gradient=1e-7),
        dict(day=30, form='spline', formulation='combined', alpha=.0001,
             status='failed', error='nonconvergence <not a result>'),
    ])
    return dict(receipt=dict(settings=dict(window=90, cuts=[30, 60], alphas=[.0001, .001, .01],
                                          bootstrap_replicates=200),
                             status='complete', exploratory_after_previous_results=True),
                comparison=pd.DataFrame(comparison), contrasts=pd.DataFrame(contrasts),
                scores=pd.DataFrame(scores), daily=pd.DataFrame(daily),
                calibration=pd.DataFrame(calibration), candidates=candidates,
                coefficients=pd.DataFrame(coefficients), discrimination=pd.DataFrame())


def test_display_embeds_six_figures_and_retains_failed_candidates(tmp_path, monkeypatch):
    from court_survival.ph import report
    from court_survival.pooled import training
    def unexpected_primary_read():
        raise AssertionError('Unbound synthetic results must not open primary study inputs')
    monkeypatch.setattr(training, 'fitted_config', unexpected_primary_read)
    outputs = []
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    monkeypatch.setattr(report, 'display', outputs.append)
    report.display_results(synthetic_results())
    pictures = [output for output in outputs if isinstance(getattr(output, 'data', None), bytes)]
    documents = '\n'.join(output.data for output in outputs if isinstance(getattr(output, 'data', None), str))
    assert len(pictures) == 6
    assert all(picture.data.startswith(b'\x89PNG\r\n\x1a\n') for picture in pictures)
    assert len(list((tmp_path/'outputs/expanded_pooled/ph_assumptions/figures').glob('*.png'))) == 6
    assert 'nonconvergence &lt;not a result&gt;' in documents
    assert 'IBS(linear) − IBS(spline)' in documents
    assert 'conditional' in documents
    assert 'form_linear' in documents and 'form_spline' in documents


def test_contrast_plot_does_not_invent_zero_or_intervals_for_unavailable_results():
    import matplotlib.pyplot as plt
    from court_survival.ph import report
    frame = pd.DataFrame([
        dict(day=15, delta_ibs=.01, lower=.005, upper=.02, supported=True),
        dict(day=30, delta_ibs=np.nan, lower=np.nan, upper=np.nan, supported=False),
        dict(day=45, delta_ibs=.03, lower=np.nan, upper=np.nan, supported=False),
    ])
    fig, ax = plt.subplots()
    try:
        report.draw_contrast(ax, frame, label='comparison', color='blue')
        locations = [(float(x), float(y)) for line in ax.lines
                     for x, y in zip(line.get_xdata(), line.get_ydata())
                     if np.isscalar(x) and np.isscalar(y) and np.isfinite(x) and np.isfinite(y)]
        assert (15., .01) in locations
        assert (45., .03) in locations
        assert not any(x == 30. for x, _ in locations)
        intervals = [segment for collection in ax.collections for segment in collection.get_segments()]
        assert len(intervals) == 1
        np.testing.assert_allclose(intervals[0], [[15., .005], [15., .02]])
    finally:
        plt.close(fig)


def bound_results(tmp_path, monkeypatch):
    import json
    from court_survival.ph import analysis, report
    from court_survival.pooled import training
    from court_survival.runtime import sha256
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    monkeypatch.setattr(analysis, 'ROOT', tmp_path)
    cfg = {'_source_root': str(tmp_path), 'analysis_dir': 'data/analysis'}
    monkeypatch.setattr(training, 'fitted_config', lambda: cfg)
    source = tmp_path/'data/analysis/first/landmarks.parquet'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'original source bytes; no data parsing is required')
    reference = tmp_path/'outputs/reference'
    reference.mkdir(parents=True)
    model = reference/'model.joblib'
    model.write_bytes(b'frozen reference model')
    receipt = reference/'receipt.json'
    receipt.write_text(json.dumps({'status': 'complete', 'artifacts': {'model.joblib': sha256(model)}}))
    results = {'receipt': {'inputs': analysis.input_bindings(cfg),
                          'references': {str(receipt.relative_to(tmp_path)): sha256(receipt)}}}
    return results, source, model, receipt


def test_production_preflight_accepts_matching_inventory_and_reference_artifacts(tmp_path, monkeypatch):
    from court_survival.ph import report
    results, _, _, _ = bound_results(tmp_path, monkeypatch)
    report.preflight_results(results)


@pytest.mark.parametrize('damage, message', [
    ('added_landmarks', 'input inventory changed'),
    ('reference_artifact', 'Changed expanded artifact'),
    ('reference_receipt', 'reference receipt changed'),
])
def test_production_preflight_rejects_new_sources_and_corrupt_references_before_rendering(
        tmp_path, monkeypatch, damage, message):
    from court_survival.ph import report
    results, source, model, receipt = bound_results(tmp_path, monkeypatch)
    if damage == 'added_landmarks':
        added = source.parent.parent/'new_partition/landmarks.parquet'
        added.parent.mkdir()
        added.write_bytes(b'new source omitted by the old receipt')
    elif damage == 'reference_artifact':
        model.write_bytes(b'changed model; the receipt bytes remain identical')
    else:
        receipt.write_text(receipt.read_text()+'\n')
    with pytest.raises(ValueError, match=message):
        report.render_results(results)
    assert not (tmp_path/'outputs/expanded_pooled/ph_assumptions/figures').exists()

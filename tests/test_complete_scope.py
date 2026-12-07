from court_survival.pooled.training import planned_tasks


def test_complete_case_tasks_cover_existing_models_without_original_cohort():
    tasks = planned_tasks()
    assert len(tasks) == 23
    from court_survival.pooled.training import planned_models
    assert len(planned_models()) == 77
    assert {task[5] for task in planned_models() if task[3] != "km"} == {30, 60, 90, 180}
    assert {task[0] for task in tasks} == {'complete_case'}
    assert {task[1] for task in tasks} == {0, 15, 30, 45, 60}
    assert all(task[4] == 'context' for task in tasks if task[1] == 0)


def test_complete_case_filter_uses_context_at_zero_and_all_features_later():
    import pandas as pd
    from court_survival.pooled.training import select_cohort
    cfg = {'populations': ['PA'], 'features': {'context': ['context'], 'process': ['process']}}
    rows = pd.DataFrame([
        {'origin_days': 0, 'court_type': 'PA', 'context': 'a', 'process': None},
        {'origin_days': 15, 'court_type': 'PA', 'context': 'a', 'process': None},
        {'origin_days': 15, 'court_type': 'PA', 'context': 'a', 'process': 0},
        {'origin_days': 15, 'court_type': 'PA', 'context': None, 'process': 0},
    ])
    assert select_cohort(rows, 'complete_case', 0, cfg).index.tolist() == [0]
    assert select_cohort(rows, 'complete_case', 15, cfg).index.tolist() == [2]


def test_original_cohort_is_not_supported():
    import pandas as pd
    import pytest
    from court_survival.pooled.training import select_cohort
    rows = pd.DataFrame({'origin_days': [0], 'court_type': ['PA'], 'context': ['a']})
    cfg = {'populations': ['PA'], 'features': {'context': ['context'], 'process': []}}
    with pytest.raises(ValueError):
        select_cohort(rows, 'original', 0, cfg)


def test_entrypoint_exposes_complete_case_workflow_only():
    import subprocess
    import sys
    from pathlib import Path
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'run.py'), '--help'], capture_output=True, text=True, check=True)
    assert 'expanded' in result.stdout
    assert 'original' not in result.stdout
    assert 'revised' not in result.stdout


def test_delayed_and_pending_stages_are_retained_without_future_value_backfill():
    import numpy as np
    import pandas as pd
    from court_survival.pooled.training import select_cohort
    stage = ['first_hearing_setting_delay_days', 'earliest_day_recorded_judge_count']
    cfg = {'populations': ['PA', 'PN', 'MS'], 'features': {
        'context': ['court_name'], 'process': ['ledger'] + stage}}
    base = dict(origin_days=15, court_type='PA', court_name='A', ledger=100.,
                first_hearing_setting_delay_days=np.nan, earliest_day_recorded_judge_count=3.,
                event=True, partition='test')
    base.update({'observed_before_end__'+f: True for f in stage})
    rows = pd.DataFrame([
        dict(base, first_hearing_setting_delay_days=2.),
        base,
        dict(base, event=False, earliest_day_recorded_judge_count=np.nan,
             observed_before_end__first_hearing_setting_delay_days=False,
             observed_before_end__earliest_day_recorded_judge_count=False),
        dict(base, observed_before_end__first_hearing_setting_delay_days=False),
        dict(base, ledger=np.nan, event=False),
        dict(base, court_type='PTUN'),
        dict(base, court_type='DILMIL'),
        dict(base, earliest_day_recorded_judge_count=np.nan,
             observed_before_end__earliest_day_recorded_judge_count=False),
        dict(base, court_name=None),
    ])
    retained = select_cohort(rows, 'complete_case', 15, cfg)
    assert retained.index.tolist() == [0, 1, 2]
    assert retained.partition.eq('test').all()
    assert pd.isna(retained.loc[1, 'first_hearing_setting_delay_days'])
    assert pd.isna(retained.loc[2, 'earliest_day_recorded_judge_count'])
    assert retained.retention_reason.tolist() == ['observed', 'recovered_before_endpoint', 'pending_unknown']


def test_judged_missing_stage_requires_bound_availability_evidence():
    import pandas as pd
    import pytest
    from court_survival.pooled.training import select_cohort
    field = 'first_hearing_setting_delay_days'
    cfg = {'populations': ['PA'], 'features': {'context': ['court_name'], 'process': [field]}}
    rows = pd.DataFrame([dict(origin_days=15, court_type='PA', court_name='A', event=True,
                              first_hearing_setting_delay_days=None)])
    with pytest.raises(ValueError, match='availability evidence'):
        select_cohort(rows, 'complete_case', 15, cfg)


def test_recovery_evidence_rejects_endpoint_day_and_later_roster_replacement():
    from court_survival.pooled.cohort import stage_evidence, evidence_column
    outcome = dict(registration_date='2026-01-01', endpoint_date='2026-02-01', duration_days=31)
    chosen = {name: {'source_id': name} for name in ['first_hearing_settings', 'judge_appointments']}
    selected = {
        'first_hearing_settings': [dict(row_id='s1', source_id='first_hearing_settings', setting_date='2026-02-01')],
        'judge_appointments': [
            dict(row_id='j1', source_id='judge_appointments', appointment_date='2026-01-03', role='member', seat_ordinal=1),
            dict(row_id='j2', source_id='judge_appointments', appointment_date='2026-01-10', role='single_judge', seat_ordinal=2)],
    }
    result = stage_evidence(outcome, selected, chosen)
    assert not result[evidence_column('first_hearing_setting_delay_days')]
    assert not result[evidence_column('earliest_day_recorded_judge_count')]
    selected['first_hearing_settings'][0]['setting_date'] = '2026-01-31'
    assert stage_evidence(outcome, selected, chosen)[evidence_column('first_hearing_setting_delay_days')]


def test_stage_imputation_uses_fitting_values_and_preserves_unknown_indicator():
    import numpy as np
    from pooled.test_encoding import sample
    from court_survival.pooled.encoding import ExpandedEncoder
    fitting = sample()
    field = 'first_hearing_setting_delay_days'
    fitting.loc[0, field] = np.nan
    encoder = ExpandedEncoder('process').fit(fitting)
    medians = encoder.medians_.copy()
    heldout = fitting.iloc[:2].copy()
    heldout.loc[1, field] = 10000.
    encoded = encoder.transform(heldout)
    np.testing.assert_array_equal(encoder.medians_, medians)
    flag = encoder.names_.index('missing__'+field)
    assert encoded[0, flag] > 0 and encoded[1, flag] == 0
    assert np.isfinite(encoded.data).all()

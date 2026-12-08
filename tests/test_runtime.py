"""Prevent mislabeled inputs and silent unsupported execution claims."""
import copy
import json

import pytest

from court_survival.runtime import ROOT, load_config, verify_extract_cache


@pytest.fixture
def config():
    cfg=json.loads((ROOT / 'config/study.json').read_text(encoding='utf-8'))
    cfg.update(run_scope='bounded_verification',output='outputs/development/test-current-scope',stage=2)
    return cfg


def test_pruned_scope_keeps_cumulative_amounts_and_counts():
    cfg = json.loads((ROOT / 'config/study.json').read_text(encoding='utf-8'))
    assert cfg['context_features'] == ['court_name', 'case_classification', 'province', 'branch', 'court_class', 'court_type']
    assert cfg['immutable_context_features'] == ['court_name']
    assert len(cfg['context_features'] + cfg['process_features']) == 14
    assert 'all_ledger_income_idr_to_date' in cfg['process_features']
    assert 'history_event_count_to_date' in cfg['process_features']
    assert 'all_ledger_refund_idr_to_date' not in cfg['process_features']
    assert 'first_hearing_setting_delay_days' in cfg['process_features']
    assert 'past_scheduled_hearing_row_count' in cfg['process_features']


def test_nonfinal_labels_cannot_relabel_final_data(config, tmp_path):
    for mode in ('synthetic', 'pilot'):
        config['mode'] = mode
        path = tmp_path / 'study.json'
        path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match='never be relabelled'):
            load_config(path)


def test_historical_deployment_requires_fit_date_path(config, tmp_path):
    config['historical_deployment_simulation'] = True
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='fit-date'):
        load_config(path)


def test_outcome_cannot_become_predictor(config, tmp_path):
    config['context_features'].append('event_observed')
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='leaked'):
        load_config(path)


def test_full_run_cannot_overwrite_stage2_outputs(config, tmp_path):
    config['run_scope'] = 'bounded_verification'
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='[Ss]tage 3'):
        load_config(path)


def test_changed_typed_cache_fails(tmp_path):
    (tmp_path / 'cases.parquet').write_bytes(b'acquired typed table')
    (tmp_path / 'extraction_receipt.json').write_text('{}')
    verify_extract_cache(tmp_path)
    (tmp_path / 'cases.parquet').write_bytes(b'changed after freeze')
    with pytest.raises(ValueError, match='cache changed'):
        verify_extract_cache(tmp_path)


@pytest.mark.parametrize('name', [
    'case_number_category', 'registration_month',
    'last_past_scheduled_hearing_date',
    'earliest_recorded_judge_appointment_date',
    'observed_scheduled_hearing_row_count', 'observed_scheduled_hearing_day_count',
    'observed_active_judge_count', 'next_recorded_scheduled_hearing_date',
    'first_hearing_scheduled_date',
])
def test_user_exclusions_cannot_reenter_predictors(config, tmp_path, name):
    config['context_features'].append(name)
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='User-excluded'):
        load_config(path)


def test_raw_date_not_allowed_as_predictor(config, tmp_path):
    config['process_features'].append('first_hearing_setting_date')
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='Calendar labels/raw dates'):
        load_config(path)


def test_immutable_arm_cannot_bypass_predictor_scope(config, tmp_path):
    config['immutable_context_features'].append('registration_month')
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='subset'):
        load_config(path)


def test_immutable_arm_remains_court_only(config, tmp_path):
    config['immutable_context_features'].append('case_classification')
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='not declared for immutable_context_features'):
        load_config(path)


def test_elapsed_setting_feature_needs_approved_derivation(config, tmp_path):
    config['derived_features'] = {}
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='semantic whitelist'):
        load_config(path)


def test_scope_revision_must_match(config, tmp_path):
    config['predictor_scope_revision'] = 'older-selection'
    path = tmp_path / 'study.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='scope revision'):
        load_config(path)


def test_reinstated_hearing_entries_remain_process_not_context(config,tmp_path):
    assert 'past_scheduled_hearing_row_count' in config['process_features']
    config['context_features'].append('past_scheduled_hearing_row_count')
    path=tmp_path/'study.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='not declared for context_features'):
        load_config(path)

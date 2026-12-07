import pandas as pd
import pytest

from court_survival.pooled.checkpoints import make_checkpoint_rows, validate_frozen_partitions


def test_checkpoints_keep_early_cases_at_zero_and_require_positive_followup():
    outcomes = pd.DataFrame(dict(case_id=['early', 'late', 'unknown'],
        registration_date=['2026-01-01'] * 3, duration_days=[10., 70., 20.],
        event_observed=[1, 0, 0], model_eligible=[True, True, False],
        outcome_eligible=[True, True, False], partition=['train', 'test', 'train']))
    rows = make_checkpoint_rows(outcomes, [0, 15, 30, 45, 60], process_features=lambda case, day: {})
    assert list(rows.loc[rows.case_id.eq('early'), 'origin_days']) == [0]
    assert list(rows.loc[rows.case_id.eq('late'), 'origin_days']) == [0, 15, 30, 45, 60]
    assert rows.residual_days.gt(0).all()
    assert rows.groupby('case_id').partition.nunique().eq(1).all()


def test_checkpoint_partition_validation_rejects_filing_metadata_changes():
    manifest = pd.DataFrame(dict(case_id=['a'], partition=['test'], court_type=['PA'],
                                 court_name=['A'], case_classification=['C']))
    rows = manifest.copy()
    validate_frozen_partitions(rows, manifest)
    rows['partition'] = 'train'
    with pytest.raises(ValueError, match='partition'):
        validate_frozen_partitions(rows, manifest)

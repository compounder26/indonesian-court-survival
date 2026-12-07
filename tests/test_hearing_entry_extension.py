import numpy as np
import pandas as pd
from court_survival.features.temporal import FEATURES, reconstruct_features
from court_survival.features.hearing import add_hearing_entries


def test_recorded_entries_keep_same_day_multiplicity_and_exclude_future_endpoint_rows():
    source={'source_id':'chosen'}
    rows=[dict(row_id=str(i),source_id='chosen',scheduled_date=day) for i,day in enumerate(['2026-01-03','2026-01-03','2026-01-05','2026-02-15'])]
    rows.append(rows[0].copy())  # a repeated identity is not a second retained entry
    result=reconstruct_features('2026-01-01',30,{'hearing_schedule':rows},{'hearing_schedule':source})
    assert result['past_scheduled_hearing_day_count']==2
    assert result['past_scheduled_hearing_row_count']==3
    result=reconstruct_features('2026-01-01',2,{'hearing_schedule':rows},{'hearing_schedule':source})
    assert result['past_scheduled_hearing_day_count']==1 and result['past_scheduled_hearing_row_count']==2
    result=reconstruct_features('2026-01-01',30,{'hearing_schedule':rows},{'hearing_schedule':source},endpoint_date='2026-01-05')
    assert result['past_scheduled_hearing_row_count'] is None


def test_hearing_entries_share_complete_source_unknown_and_zero_guards():
    src={'source_id':'chosen'}
    future=[dict(row_id='future',source_id='chosen',scheduled_date='2026-03-01')]
    result=reconstruct_features('2026-01-01',30,{'hearing_schedule':future},{'hearing_schedule':src})
    assert result['past_scheduled_hearing_row_count']==0
    invalid=future+[dict(row_id='bad',source_id='chosen',scheduled_date='bad')]
    result=reconstruct_features('2026-01-01',30,{'hearing_schedule':invalid},{'hearing_schedule':src})
    assert result['past_scheduled_hearing_row_count'] is None and result['past_scheduled_hearing_day_count'] is None
    assert reconstruct_features('2026-01-01',30,{}, {})['past_scheduled_hearing_row_count'] is None


def test_append_count_preserves_every_prior_value_and_masks_excluded_origins():
    frame=pd.DataFrame({name:[0.,0.,0.] for name in FEATURES if name!='past_scheduled_hearing_row_count'})
    frame['case_id']=['a','b','c'];frame['landmark_eligible']=[True,True,False]
    frame['past_scheduled_hearing_day_count']=[2.,np.nan,0.]
    frame['hearing_schedule_eligible_dated_rows']=[3.,0.,0.]
    frame['selected_process_features_observed']=8
    updated=add_hearing_entries(frame,{'process_features':list(FEATURES)})
    assert updated.past_scheduled_hearing_row_count.iloc[0]==3
    assert updated.past_scheduled_hearing_row_count.iloc[1:].isna().all()
    pd.testing.assert_frame_equal(updated[frame.columns.drop('selected_process_features_observed')],frame.drop(columns='selected_process_features_observed'))

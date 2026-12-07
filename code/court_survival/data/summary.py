"""Exact unique-filing/checkpoint denominators for the revised presentation."""
from court_survival.runtime import artifact_path
from pathlib import Path
import json
import pandas as pd
from court_survival.runtime import ROOT,numerical_output,write_json,sha256

def build_revision_summary(cfg):
    out=Path(cfg['output_path']);os=[];ls=[]
    for path in sorted((artifact_path(out, 'constructed')).glob('*/outcomes.parquet')):
        os.append(pd.read_parquet(path,columns=['case_id','partition','model_eligible','event','duration_days']))
        ls.append(pd.read_parquet(path.parent/'landmarks.parquet',columns=['case_id','partition','origin_days']))
    o=pd.concat(os,ignore_index=True);l=pd.concat(ls,ignore_index=True)
    assert o.case_id.is_unique and not l.duplicated(['case_id','origin_days']).any()
    eligible=o[o.model_eligible];rows=[]
    numerical_output(cfg,'model_registration_outcome_counts',pd.DataFrame([dict(unique_filings=len(eligible),
        observed_judgments=int(eligible.event.eq(1).sum()),justified_censors=int(eligible.event.eq(0).sum()))]),
        'Final outcomes within the registration-eligible model cohort only; excludes resolved but unvalidated filing clocks')
    for unit,frame in [('registration_eligible_unique_filings',eligible),('day30_eligible_case_checkpoint',l[l.origin_days.eq(30)]),
                       ('day60_eligible_case_checkpoint',l[l.origin_days.eq(60)]),('combined_case_checkpoints',l)]:
        row=dict(unit=unit,rows=len(frame),unique_filings=int(frame.case_id.nunique()))
        row.update({p:int(frame.partition.eq(p).sum()) for p in ['train','tune','test']});rows.append(row)
    numerical_output(cfg,'cohort_units',pd.DataFrame(rows),'Units explicitly separated: unique registration-eligible filings and eligible case/checkpoint observations; combined rows can repeat filings')
    membership=l.groupby('case_id').origin_days.agg(list)
    e=eligible.copy();e['day30']=e.case_id.map(lambda c:30 in membership.get(c,[]));e['day60']=e.case_id.map(lambda c:60 in membership.get(c,[]))
    assert not (e.day60&~e.day30).any()
    participation=e.groupby(['partition','day30','day60']).size().rename('unique_filings').reset_index()
    numerical_output(cfg,'cohort_checkpoint_participation',participation,'Mutually exclusive participation of unique registration-eligible filings')
    reasons=[]
    for day in [30,60]:
        early=eligible.duration_days.le(day)
        for name,mask in [('judgment_on_or_before_checkpoint',early&eligible.event.eq(1)),('documented_followup_ends_on_or_before_checkpoint',early&eligible.event.eq(0)),('eligible',~early)]:
            for part,g in eligible.loc[mask].groupby('partition'):
                reasons.append(dict(origin_days=day,partition=part,reason=name,unique_filings=len(g)))
    numerical_output(cfg,'cohort_checkpoint_timing',pd.DataFrame(reasons),'Mutually exclusive checkpoint timing accounting within accepted registration cohort')
    applied=pd.read_csv(artifact_path(out, 'input/applied_pending_adjudications.csv'))
    numerical_output(cfg,'reviewed_pending_addition_counts',applied.groupby('observation_basis').size().rename('unique_filings').reset_index(),'Exactly the approved keyed pending-listing amendment; no conditional Sela-only additions')
    choice_path=ROOT/cfg['feature_comparison_decision'];choice=json.loads(choice_path.read_text())
    assert sha256(choice_path)==cfg['feature_comparison_decision_sha256']
    table=pd.DataFrame([dict(arm=arm,mean_validation_brier=value,selected=arm==choice['selected_arm'],common_tasks=len(choice['common_tasks'])) for arm,value in choice['mean_tune_brier'].items()])
    numerical_output(cfg,'feature_arm_validation_summary',table,'Development-only Cox representation comparison; equal task weighting, fixed common validation domains; not unbiased test accuracy')
    assert sha256(choice_path.parent/'task_scores.csv')==choice['task_scores_sha256']
    assert sha256(choice_path.parent/'candidate_ledger.csv')==choice['ledger_sha256']
    tasks=pd.read_csv(choice_path.parent/'task_scores.csv')
    numerical_output(cfg,'feature_arm_validation_tasks',tasks,'All population/checkpoint/arm validation comparisons and support failures; test targets excluded')
    result=dict(status='passed',config_sha256=cfg['config_sha256'],units=rows,selected_arm=choice['selected_arm'],
        distinct_checkpoint_participants=int(l.case_id.nunique()),no_day60_only_cases=True,
        source_choice_sha256=sha256(choice_path),producer_sha256=sha256(Path(__file__)))
    write_json(artifact_path(out, 'cohort_units_receipt.json'),result);return result

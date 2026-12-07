"""Exact approved pending amendments, independent of earlier study versions."""
from pathlib import Path
import json
import pandas as pd
from court_survival.runtime import ROOT,sha256
from court_survival.features.temporal import as_day,as_instant

def reviewed_additions(cfg):
    source=Path(cfg.get('adjudication_source_root',ROOT/'data/adjudications/source'))
    if not source.is_absolute():source=ROOT/source
    proof=json.loads((source/'pending/proposal_verification.json').read_text(encoding='utf-8'))
    path=ROOT/cfg['pending_adjudications']
    if sha256(path)!=proof['hashes']['recommended_core_additions.csv']:
        raise ValueError('Approved reviewed cases differ from the independently checked 2,950')
    adds=pd.read_csv(path,keep_default_na=False)
    if len(adds)!=2950 or not adds.case_id.is_unique:raise ValueError('Expected exactly 2,950 unique reviewed cases')
    assert adds.recommendation.eq('core_add').all()
    assert adds.population_mapping_valid.all() and adds.registration_linked.all()
    assert adds.endpoint_candidate_rows.eq(0).all() and ~adds.other_terminal_wording.any() and ~adds.typed_terminal_history.any()
    return adds.set_index('case_id',drop=False)


def apply_pending_adjudications(outcomes,pending,additions,cfg):
    outcomes,pending=outcomes.copy(),pending.copy();changed=[];observations=[]
    for cid in sorted(set(outcomes.case_id)&set(additions.index)):
        a=additions.loc[cid];old=outcomes.loc[outcomes.case_id.eq(cid)].iloc[0]
        if old.model_eligible or old.exclusion_reason!='no_admissible_event_or_reasonable_pending_followup':
            raise ValueError('Approved pending amendment does not match the unamended construction')
        if not old.filing_clock_validated or pd.notna(old.endpoint_date):raise ValueError('Invalid adjudicated clock or judgment')
        bound=as_day(a.proposed_censor_day);reg=as_day(old.registration_date);stamp=as_instant(a.supporting_observed_at)
        if not reg<=bound<=as_day(cfg['study_end']) or stamp>as_instant(cfg['evidence_freeze_utc']):raise ValueError('Invalid adjudicated temporal domain')
        mask=pending.case_id.eq(cid)&pending.listing_observation_id.eq(a.supporting_listing_observation_id)
        if mask.sum()!=1:raise ValueError('Approved source observation is not unique')
        row=pending.loc[mask].iloc[0]
        if row.capped_pending_day!=a.proposed_censor_day or as_instant(row.observed_at)!=stamp or row.listing_status!=a.supporting_status:
            raise ValueError('Approved source observation differs')
        updates=dict(event_observed=0,event=0,analysis_end_date=a.proposed_censor_day,duration_days=(bound-reg).days,
            outcome_eligible=True,model_eligible=True,exclusion_reason='',observation_basis='reviewed_pending_listing_complete_day',
            outcome_state='justified_censor',outcome_ascertainment_time=a.supporting_observed_at)
        for field,value in updates.items():outcomes.loc[outcomes.case_id.eq(cid),field]=value
        pending.loc[mask,'accepted']=True;pending.loc[mask,'exclusion_reason']=''
        pending.loc[mask,'successful_source_basis']='reviewed_keyed_listing_journal_assumption'
        changed.append(dict(case_id=cid,**updates));observations.append(dict(case_id=cid,listing_observation_id=a.supporting_listing_observation_id,censor_day=a.proposed_censor_day,observed_at=a.supporting_observed_at))
    return outcomes,pending,changed,observations


def verify_current_adjudications(cfg):
    """Read-only checks of the retained cohort against exact approved decisions."""
    from court_survival.data.pipeline import load_constructed
    additions=reviewed_additions(cfg)
    o=load_constructed(cfg,'outcomes',columns=['case_id','event','model_eligible','analysis_end_date','observation_basis'])
    rows=o.loc[o.case_id.isin(additions.index)]
    if len(rows)!=len(additions) or not rows.case_id.is_unique:raise ValueError('Approved pending identities missing or repeated')
    if not rows.event.eq(0).all() or not rows.model_eligible.all() or not rows.observation_basis.eq('reviewed_pending_listing_complete_day').all():raise ValueError('Approved pending outcome semantics differ')
    if not rows.analysis_end_date.eq(rows.case_id.map(additions.proposed_censor_day)).all():raise ValueError('Approved pending bounds differ')
    return dict(status='passed',approved_pending_cases=len(rows),prior_study_versions_read=False)

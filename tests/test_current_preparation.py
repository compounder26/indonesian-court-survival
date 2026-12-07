"""The current constructor needs a snapshot and decisions, never an old run."""
import json
from pathlib import Path
import sqlite3

import pandas as pd
import pytest

from court_survival.data.adjudication import apply_pending_adjudications
from court_survival.data.pipeline import prepare_current
from court_survival.runtime import ROOT, sha256
from test_temporal import case, tables


def test_notebook_loader_uses_canonical_data_partition_manifest(tmp_path, monkeypatch):
    import court_survival.runtime as runtime
    from court_survival.data.notebook_inputs import load_analysis
    cfg = json.loads((ROOT/'config/study.json').read_text('utf-8'))
    cfg.update(output_path=str(tmp_path/'outputs'), config_sha256='fixture', expected_case_count=1,
               context_features=[], process_features=[])
    cfg['split']['manifest'] = 'data/splits/partition_manifest.parquet'
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    chunk = tmp_path/'data/analysis/0000'
    chunk.mkdir(parents=True)
    common = dict(case_id='A', court_name='Court A', population_group='PA|first_instance',
        partition='train', event=True, model_eligible=True, registration_date='2026-01-01',
        registration_month='2026-01', case_classification='Pdt.G', court_type='PA', court_level='first_instance')
    pd.DataFrame([dict(common, duration_days=60, outcome_state='judged', zero_day_event=False,
        outcome_eligible=True, observation_basis='judgment', analysis_end_date='2026-03-02')]).to_parquet(chunk/'outcomes.parquet')
    pd.DataFrame([dict(common, origin_days=30, residual_days=30, landmark_eligible=True)]).to_parquet(chunk/'landmarks.parquet')
    manifest = tmp_path/'data/splits/partition_manifest.parquet'
    manifest.parent.mkdir(parents=True)
    pd.DataFrame([{'case_id':'A', 'partition':'train'}]).to_parquet(manifest)
    receipt = tmp_path/'outputs/provenance/partition_receipt.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({'config_sha256':'fixture', 'manifest_sha256':sha256(manifest)}), encoding='utf-8')
    outcomes, checkpoints = load_analysis(cfg)
    assert outcomes.case_id.tolist() == ['A']
    assert checkpoints.partition.tolist() == ['train']


def test_direct_snapshot_rebuild_requires_no_previous_version(tmp_path,monkeypatch):
    cfg=json.loads((ROOT/"config/study.json").read_text(encoding="utf-8"))
    cfg.update(output_path=str(tmp_path/"run"),snapshot_database=str(tmp_path/"accepted.sqlite"),
               config_sha256="synthetic-current",expected_case_count=1,rebuild_current_data=True)
    cfg["split"]["manifest"]="input/partition_manifest.parquet"
    cfg["resources"].update(chunk_cases=2,query_seconds=10,extraction_total_seconds=60)
    c=case(branch="synthetic",court_class="synthetic",province="synthetic")
    source=tables(c)
    with sqlite3.connect(cfg["snapshot_database"]) as db:
        for name,frame in source.items():
            frame.to_sql(name,db,index=False)
            db.execute('CREATE INDEX "'+name+'_case" ON "'+name+'"(case_id)')
    cfg["snapshot_sha256"]=sha256(cfg["snapshot_database"])
    monkeypatch.setattr("court_survival.data.adjudication.reviewed_additions",lambda config:pd.DataFrame(columns=["case_id"]).set_index("case_id",drop=False))
    result=prepare_current(cfg,rebuild=True)
    assert result["status"]=="passed" and result["case_count"]==1
    assert result["previous_run_dependencies"] is False
    assert (tmp_path/"run/constructed/0000/outcomes.parquet").is_file()
    assert not any("base_run" in key for key in result)


def test_pending_amendment_is_exact_and_cannot_override_a_judgment():
    cfg=dict(study_end="2026-10-14",evidence_freeze_utc="2026-10-21T00:00:00Z")
    outcomes=pd.DataFrame([dict(case_id="approved",model_eligible=False,
        exclusion_reason="no_admissible_event_or_reasonable_pending_followup",filing_clock_validated=True,
        endpoint_date=None,registration_date="2026-01-01",event=0)])
    pending=pd.DataFrame([dict(case_id="approved",listing_observation_id="obs",capped_pending_day="2026-10-13",
                              observed_at="2026-10-14T00:00:00Z",listing_status="Persidangan",accepted=False)])
    additions=pd.DataFrame([dict(case_id="approved",proposed_censor_day="2026-10-13",
        supporting_observed_at="2026-10-14T00:00:00Z",supporting_listing_observation_id="obs",supporting_status="Persidangan")]).set_index("case_id",drop=False)
    current,_,ledger,_=apply_pending_adjudications(outcomes,pending,additions,cfg)
    assert current.model_eligible.all() and len(ledger)==1
    outcomes.loc[0,"endpoint_date"]="2026-02-01"
    with pytest.raises(ValueError,match="judgment"):
        apply_pending_adjudications(outcomes,pending,additions,cfg)

"""Shared prepared inputs and frozen filing-allocation checks for EDA."""
from pathlib import Path
import json
import pandas as pd
from court_survival.runtime import load_config, artifact_path, sha256
from .pipeline import load_constructed
from .splitting import manifest_path as split_manifest_path

def load_analysis(cfg=None):
    cfg = load_config() if cfg is None else cfg
    OUT = Path(cfg["output_path"])
    context=list(dict.fromkeys(['case_id','court_name','population_group','partition','event','model_eligible','registration_date','registration_month','case_classification','court_type','court_level']+cfg['context_features']))
    outcomes=load_constructed(OUT,'outcomes',columns=list(dict.fromkeys(context+['duration_days','outcome_state','zero_day_event','outcome_eligible','observation_basis','analysis_end_date'])))
    landmarks=load_constructed(OUT,'landmarks',columns=list(dict.fromkeys(context+['origin_days','residual_days','landmark_eligible']+cfg['process_features'])))
    receipt=json.loads((artifact_path(OUT, 'partition_receipt.json')).read_text())
    manifest_path=split_manifest_path(cfg)
    assert receipt['config_sha256']==cfg['config_sha256']
    assert sha256(manifest_path)==receipt['manifest_sha256']
    manifest=pd.read_parquet(manifest_path,columns=['case_id','partition'])
    assert manifest.case_id.is_unique and len(manifest)==cfg['expected_case_count']
    assert set(outcomes.case_id)==set(manifest.case_id)
    assigned=manifest.set_index('case_id').partition
    for frame in (outcomes,landmarks):
        assert frame.case_id.map(assigned).notna().all()
        assert frame.partition.eq(frame.case_id.map(assigned)).all()
    return outcomes,landmarks

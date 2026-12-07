import json

import pandas as pd
import pytest

from court_survival.pooled import cohort
from court_survival.runtime import sha256


def test_stage_evidence_cannot_be_reused_after_bound_typed_input_changes(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    typed = source / 'selected.parquet'
    pd.DataFrame({'day': [1]}).to_parquet(typed)
    data = tmp_path / 'availability.parquet'
    receipt_path = tmp_path / 'receipt.json'
    monkeypatch.setattr(cohort, 'DATA', data)
    monkeypatch.setattr(cohort, 'RECEIPT', receipt_path)
    pd.DataFrame({'case_id': ['A'], **{cohort.evidence_column(f): [True] for f in cohort.STAGES}}).to_parquet(data)
    receipt_path.write_text(json.dumps(dict(status='complete', policy=cohort.POLICY,
        populations=['PA'], data_sha256=sha256(data), producer_sha256=cohort._producer(),
        source_sha256={'selected.parquet': sha256(typed)}, filings=1)), encoding='utf-8')
    cfg = {'populations': ['PA'], '_source_root': str(source)}
    assert len(cohort.load_availability(cfg)[0]) == 1
    pd.DataFrame({'day': [2]}).to_parquet(typed)
    with pytest.raises(ValueError, match='stale stage availability'):
        cohort.load_availability(cfg)

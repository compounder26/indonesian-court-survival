"""Behavioral checks for global filing allocation and partition-only extension."""
import json
from pathlib import Path

import pandas as pd
import pytest

from court_survival.data.splitting import (METHOD, METADATA, allocate_filings,
    assignment_sha256, hamilton, load_frozen_manifest, lookup_partitions,
    metadata_sha256, replace_partition, validate_split_config)


def split_config():
    return dict(method=METHOD, basis="filing_identity_and_baseline_metadata",
        ratios=dict(train=.7, tune=.15, test=.15), seed=20261022,
        algorithm_version="stratified-v1", stratification=["court_type", "case_classification"],
        rare_min_count=10, court_balance=["court_type", "court_name"], court_train_anchor=True,
        manifest="input/partition_manifest.parquet", known_court_policy="actual_fit_population_origin",
        claim="fixed_evidence_retrospective_internal_same_archive_known_court_validation")


def filings():
    rows = []
    for typ in ("PN", "PA"):
        for i in range(60):
            rows.append(dict(case_id=f"{typ}-{i}", court_type=typ,
                court_name=f"court-{i%4}", case_classification="common" if i<45 else f"rare-{i%9}"))
    rows.append(dict(case_id="singleton", court_type="PTTUN", court_name="tiny", case_classification=None))
    return pd.DataFrame(rows)


def test_allocation_is_order_independent_outcome_blind_and_exhaustive():
    cases = filings()
    manifest, summary, audits = allocate_filings(cases, split_config())
    changed = cases.sample(frac=1, random_state=32).assign(event=1,
        duration_days=-100, model_eligible=False, process_total=1000000,
        registration_date="1900-01-01", partition="test")
    other, other_summary, _ = allocate_filings(changed, split_config())
    pd.testing.assert_frame_equal(manifest, other)
    assert summary == other_summary
    assert manifest.case_id.is_unique and len(manifest)==len(cases)
    assert set(manifest.partition)=={"train", "tune", "test"}
    assert manifest.loc[manifest.training_anchor,"partition"].eq("train").all()
    assert manifest.training_anchor.sum()==9
    assert manifest.loc[manifest.case_id.eq("singleton"),"partition"].item()=="train"
    assert len(audits["partition_raw_strata"])==21
    assert summary["metadata_sha256"]==metadata_sha256(cases)
    assert summary["assignment_sha256"]==assignment_sha256(manifest.set_index("case_id",drop=False))


def test_common_type_class_quotas_and_rare_labels_are_separate_from_x():
    manifest, summary, audits = allocate_filings(filings(), split_config())
    for typ in ("PN","PA"):
        common=manifest[manifest.court_type.eq(typ)&manifest.case_classification.eq("common")]
        observed=[int(common.partition.eq(p).sum()) for p in ("train","tune","test")]
        assert observed==hamilton(45,(typ,"class","common")).tolist()
    rare=manifest[manifest.raw_stratum_n.lt(10)]
    assert rare.split_stratum_kind.eq("pooled_rare").all()
    assert rare.case_classification.dropna().str.startswith("rare-").all()
    assert summary["quota_overrides"]==[]
    assert audits["partition_raw_strata"].n.sum()==len(manifest)
    assert audits["partition_courts"].train_n.gt(0).all()


def test_joint_keys_do_not_conflate_types_nulls_or_pool_spellings():
    cases=pd.DataFrame(dict(case_id=["a","b","c","d"],court_type=["PN","PA","PN","PN"],
        court_name=["same","same","same","same"],case_classification=[None,"pooled_rare","null","pooled_rare"]))
    manifest, summary, _=allocate_filings(cases,split_config())
    assert summary["court_count"]==2 and summary["raw_type_classification_strata"]==4
    assert manifest.court_key.nunique()==2
    assert manifest.case_classification.isna().sum()==1
    assert len(manifest)==4


def test_invalid_or_duplicate_identity_and_changed_contract_fail_closed():
    cases=filings()
    with pytest.raises(ValueError,match="unique"):
        allocate_filings(pd.concat([cases,cases.iloc[[0]]]),split_config())
    cases.loc[0,"court_name"]=None
    with pytest.raises(ValueError,match="court identity"):
        allocate_filings(cases,split_config())
    with pytest.raises(ValueError,match="allocation contract"):
        validate_split_config({**split_config(),"seed":1})


def test_anchor_quota_conflict_is_explicit_without_duplication():
    cases=pd.DataFrame(dict(case_id=[str(i) for i in range(10)],court_type="PN",
        court_name=["court"+str(i) for i in range(10)],case_classification="common"))
    manifest, summary, audits=allocate_filings(cases,split_config())
    assert manifest.partition.eq("train").all() and manifest.case_id.is_unique
    assert len(summary["quota_overrides"])==1
    assert audits["partition_split_strata"].train_quota.item()==10


def _frozen(tmp_path):
    from court_survival.data.partition import freeze_partition_manifest
    cfg=dict(split=split_config(),output_path=str(tmp_path),config_sha256="new",snapshot_sha256="snap",
        expected_case_count=len(filings()),run_scope="full_study",stage=3,mode="final")
    manifest,receipt=freeze_partition_manifest(cfg,filings(),{"fixture":True})
    return cfg,manifest,receipt


def test_global_lookup_validates_identity_and_repeated_rows_inherit(tmp_path):
    from court_survival.runtime import case_partitions
    cfg,manifest,_=_frozen(tmp_path)
    wanted=filings().iloc[[7,2,99]].reset_index(drop=True)
    answer=case_partitions(wanted,cfg)
    assert answer.case_id.tolist()==wanted.case_id.tolist()
    expanded=pd.concat([wanted,wanted]).assign(partition="old",origin_days=[30]*3+[60]*3)
    updated=replace_partition(expanded,manifest)
    assert updated.groupby("case_id").partition.nunique().eq(1).all()
    pd.testing.assert_frame_equal(updated.drop(columns="partition"),expanded.drop(columns="partition"))
    wanted.loc[0,"court_name"]="different"
    with pytest.raises(ValueError,match="metadata mismatch"):
        lookup_partitions(wanted,cfg)
    wanted.loc[0,"case_id"]="unseen"
    with pytest.raises(ValueError,match="missing from"):
        lookup_partitions(wanted,cfg)


def test_frozen_manifest_and_configuration_tampering_are_detected(tmp_path):
    cfg,manifest,_=_frozen(tmp_path)
    with pytest.raises(ValueError,match="this configuration"):
        load_frozen_manifest({**cfg,"config_sha256":"other"})
    path=tmp_path/"input/partition_manifest.parquet"
    manifest.loc[0,"partition"]="test" if manifest.loc[0,"partition"]!="test" else "train"
    manifest.to_parquet(path,index=False)
    with pytest.raises(ValueError,match="bytes changed"):
        load_frozen_manifest(cfg)







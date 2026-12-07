"""Freeze and audit one metadata-only filing allocation; never opens SQLite."""
from __future__ import annotations
from court_survival.runtime import artifact_path

from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import time

import pandas as pd
import psutil

from court_survival.data.cohort import assert_traffic_free
from court_survival.runtime import ROOT, numerical_output, sha256, write_json
from court_survival.data.splitting import (METADATA, allocate_filings, assignment_sha256,
    load_frozen_manifest, manifest_path, metadata_sha256, replace_partition,
    validate_split_config)

CHANGED_TABLES = {"outcomes.parquet", "landmarks_all.parquet", "landmarks.parquet"}




def _code_hashes():
    return {name: sha256(ROOT / "code/court_survival" / name)
        for name in ("data/splitting.py", "data/partition.py", "runtime.py")}






def freeze_partition_manifest(cfg, cases, signature):
    """Freeze the global allocation before writing any current constructed chunk."""
    out = Path(cfg["output_path"])
    path = manifest_path(cfg)
    receipt_path = artifact_path(out, 'partition_receipt.json')
    if path.exists() or receipt_path.exists():
        if not path.is_file() or not receipt_path.is_file():
            raise ValueError("Incomplete existing partition freeze; do not overwrite it")
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        if saved.get("signature") != signature:
            raise ValueError("Frozen global partition signature changed")
        manifest = load_frozen_manifest(cfg).reset_index(drop=True)
        if metadata_sha256(cases) != saved["metadata_sha256"]:
            raise ValueError("Base metadata differ from the frozen global partition")
        for name, digest in saved["audit_sha256"].items():
            if sha256(artifact_path(out, 'numerical') / (name + ".csv")) != digest:
                raise ValueError("Frozen partition margin audit changed")
        return manifest, saved
    manifest, summary, audits = allocate_filings(cases, cfg["split"])
    if len(manifest) != cfg["expected_case_count"]:
        raise ValueError("Allocation does not cover the accepted complete retained cohort")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(path, index=False, compression="zstd")
    hashes = {}
    for name, frame in audits.items():
        numerical_output(cfg, name, frame,
            "Frozen metadata-only filing allocation; target and achieved margins before model performance")
        hashes[name] = sha256(artifact_path(out, 'numerical') / (name + ".csv"))
    receipt = dict(summary, status="frozen_before_model_performance", signature=signature,
        config_sha256=cfg["config_sha256"], snapshot_sha256=cfg["snapshot_sha256"],
        frozen_utc=datetime.now(timezone.utc).isoformat(), manifest=str(path),
        manifest_sha256=sha256(path), audit_sha256=hashes,
        validation_scope="redesigned internal same-archive validation after earlier chronological analyses; actual fitting-court restriction required",
        rare_policy="n<10 exact type/class cells pooled only for allocation; raw labels unchanged and may be absent from fitting",
        retained_court_anchors_are_not_actual_fit_coverage=True)
    write_json(receipt_path, receipt)
    return manifest, receipt






def audit_partition_construction(cfg):
    """Independent global manifest-join check over saved outcome/landmark rows."""
    out = Path(cfg["output_path"])
    manifest = load_frozen_manifest(cfg)
    rows, outcome_ids = [], []
    for chunk in sorted((artifact_path(out, 'constructed')).iterdir()):
        if not (chunk / "receipt.json").is_file():
            continue
        saved = json.loads((chunk / "receipt.json").read_text(encoding="utf-8"))
        if saved["config_sha256"] != cfg["config_sha256"]:
            raise ValueError("Partition audit found a chunk from another configuration")
        for name in sorted(CHANGED_TABLES):
            path = chunk / name
            frame = pd.read_parquet(path, columns=[*METADATA, "partition"])
            expected = replace_partition(frame, manifest)
            mismatch = int(frame.partition.ne(expected.partition).sum())
            if mismatch:
                raise ValueError("Saved expanded rows disagree with the frozen filing partition")
            if name == "outcomes.parquet":
                outcome_ids.extend(frame.case_id.tolist())
            rows.append(dict(chunk=chunk.name, file=name, rows=len(frame),
                unique_filings=int(frame.case_id.nunique()), partition_mismatches=mismatch,
                unmatched_filings=0, nonpartition_columns_changed=0))
    if len(outcome_ids) != cfg["expected_case_count"] or len(set(outcome_ids)) != len(outcome_ids):
        raise ValueError("Saved outcome filing identity is incomplete or duplicated across chunks")
    if set(outcome_ids) != set(manifest.index):
        raise ValueError("Saved outcome identities differ from the global manifest")
    audit = pd.DataFrame(rows)
    reviewed=cfg.get('cohort_revision')=='reviewed_pending_2950_v6'
    if reviewed:
        audit=audit.drop(columns='nonpartition_columns_changed')
        audit['authorized_pending_amendment_present']=True
    numerical_output(cfg, "partition_join_audit", audit,
        "Independent filing partition lookup on every saved outcome and repeated landmark row; nonpartition equality checked during extension")
    receipt = dict(status="passed", config_sha256=cfg["config_sha256"],
        manifest_sha256=sha256(manifest_path(cfg)), assignment_sha256=assignment_sha256(manifest),
        case_count=len(outcome_ids), checked_tables=len(audit), checked_rows=int(audit.rows.sum()),
        partition_mismatches=0, unmatched_filings=0, duplicate_outcome_filings=0,
        nonpartition_columns_changed=0, audit_sha256=sha256(artifact_path(out, 'numerical/partition_join_audit.csv')))
    if reviewed:
        receipt.pop('nonpartition_columns_changed')
        receipt['nonpartition_verification']='Separate reviewed_cohort_qa_receipt checks unchanged nonadjudicated cases and exact approved additions'
    write_json(artifact_path(out, 'partition_audit_receipt.json'), receipt)
    return receipt



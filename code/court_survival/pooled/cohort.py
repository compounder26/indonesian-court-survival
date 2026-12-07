"""Shared delayed-stage cohort policy; endpoint evidence never supplies model X.

The retained on-disk scope name is ``complete_case`` for path compatibility.
Missing non-stage predictors remain exclusionary. Future stage observations
affect retrospective membership only, never a checkpoint's recorded values.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..runtime import ROOT, sha256, write_json
from ..features.temporal import reconstruct_features

STAGES = ("first_hearing_setting_delay_days", "earliest_day_recorded_judge_count")
DATA = ROOT / "data/predictor_availability.parquet"
RECEIPT = ROOT / "data/predictor_availability.receipt.json"
POLICY = ("PA/PN/MS; context and non-stage process observed; missing stages admitted "
          "when observed before endpoint or filing censored; no future value backfill")


def evidence_column(field):
    return "observed_before_end__" + field


def classify_cohort(rows, cfg):
    """Return membership/reasons on the original index without modifying X."""
    context = cfg["features"]["context"]
    process = cfg["features"]["process"]
    stages = [f for f in STAGES if f in process]
    fixed = [f for f in process if f not in stages]
    positive = rows.origin_days.gt(0)
    keep = rows.court_type.isin(cfg["populations"]) & rows[context].notna().all(axis=1)
    keep &= ~positive | rows[fixed].notna().all(axis=1)
    reason = pd.Series("observed", index=rows.index, dtype=object)
    for field in stages:
        missing = keep & positive & rows[field].isna()
        if not missing.any():
            continue
        if "event" not in rows or rows.loc[missing, "event"].isna().any():
            raise ValueError("Known event/censor status required for stage availability evidence")
        judged = missing & rows.event.eq(True)
        column = evidence_column(field)
        if judged.any() and (column not in rows or rows.loc[judged, column].isna().any()):
            raise ValueError("Missing bound availability evidence for a judged incomplete row")
        observed_later = rows[column].eq(True) if column in rows else pd.Series(False, index=rows.index)
        keep &= ~judged | observed_later
        reason.loc[missing & rows.event.eq(True)] = "recovered_before_endpoint"
        reason.loc[missing & rows.event.eq(False)] = "pending_unknown"
    reason.loc[~keep] = "excluded"
    return pd.DataFrame({"retained": keep, "retention_reason": reason}, index=rows.index)


def stage_evidence(outcome, selected_rows, selected_sources):
    """Admit only stage records strictly before the observed endpoint.

    Use the original temporal helper at the final event-free daily checkpoint.
    Retain boolean evidence only; no eventual predictor value is exported.
    """
    last = int(outcome["duration_days"]) - 1
    if last < 0:
        return {evidence_column(f): False for f in STAGES}
    result = reconstruct_features(outcome["registration_date"], last, selected_rows,
                                  selected_sources, endpoint_date=outcome.get("endpoint_date"))
    return {evidence_column(f): bool(pd.notna(result[f])) for f in STAGES}


def _producer():
    return {"pooled/cohort.py": sha256(Path(__file__)),
            "features/temporal.py": sha256(ROOT / "code/court_survival/features/temporal.py")}


def build_availability(cfg):
    """Build one compact projection from frozen selected typed Parquet records."""
    from ..data.construction import records
    source = Path(cfg["_source_root"])
    paths = sorted((source / cfg["analysis_dir"]).glob("*/outcomes.parquet"))
    if not paths:
        raise FileNotFoundError("Prepared outcome chunks are required")
    columns = {
        "judge_appointments": ["case_id", "row_id", "source_id", "appointment_date", "role", "seat_ordinal"],
        "first_hearing_settings": ["case_id", "row_id", "source_id", "setting_date"],
    }
    bindings, output = {}, []
    for number, path in enumerate(paths, 1):
        outcomes = pd.read_parquet(path, columns=["case_id", "court_type", "registration_date",
            "endpoint_date", "duration_days", "model_eligible", "outcome_eligible"])
        outcomes = outcomes.loc[outcomes.model_eligible.eq(True) & outcomes.outcome_eligible.eq(True)
                                & outcomes.duration_days.gt(0) & outcomes.court_type.isin(cfg["populations"])]
        manifest_path = path.with_name("source_manifest.parquet")
        inputs = [path, manifest_path]
        ids = set(outcomes.case_id)
        chosen, selected = defaultdict(dict), defaultdict(lambda: defaultdict(list))
        manifest = pd.read_parquet(manifest_path, columns=["case_id", "table", "source_id", "observed_at"])
        for row in records(manifest.loc[manifest.case_id.isin(ids) & manifest.table.isin(columns)]):
            if row["table"] in chosen[row["case_id"]]:
                raise ValueError("Duplicate selected stage source")
            chosen[row["case_id"]][row["table"]] = (
                {"source_id": row["source_id"], "observed_at": row["observed_at"]} if row["source_id"] else None)
        for table, fields in columns.items():
            raw_path = source / "data/extracted" / path.parent.name / (table + ".parquet")
            inputs.append(raw_path)
            raw = pd.read_parquet(raw_path, columns=fields)
            for row in records(raw.loc[raw.case_id.isin(ids)]):
                selected_source = chosen[row["case_id"]].get(table)
                if selected_source and row["source_id"] == selected_source["source_id"]:
                    selected[row["case_id"]][table].append(row)
        for outcome in records(outcomes):
            cid = outcome["case_id"]
            output.append(dict(case_id=cid, **stage_evidence(outcome, selected[cid], chosen[cid])))
        for item in inputs:
            if not item.resolve().is_relative_to(source.resolve()):
                raise ValueError("Availability source leaves the study")
            bindings[str(item.relative_to(source))] = sha256(item)
        if number == 1 or number % 50 == 0 or number == len(paths):
            print(f"Stage availability: {number}/{len(paths)} chunks; {len(output):,} filings", flush=True)
    result = pd.DataFrame(output).sort_values("case_id", kind="stable").reset_index(drop=True)
    if result.case_id.isna().any() or not result.case_id.is_unique:
        raise ValueError("Stage availability requires unique filing identities")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(DATA, index=False, compression="zstd")
    receipt = dict(status="complete", policy=POLICY, populations=cfg["populations"],
        data_sha256=sha256(DATA), producer_sha256=_producer(), source_sha256=bindings,
        filings=len(result), completed_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        future_values_exported=False, database_opened=False)
    write_json(RECEIPT, receipt)
    return result, receipt


def load_availability(cfg, *, allow_build=False):
    if RECEIPT.is_file() and DATA.is_file():
        receipt = json.loads(RECEIPT.read_text("utf-8"))
        if (receipt.get("status") == "complete" and receipt.get("policy") == POLICY
                and receipt.get("populations") == cfg["populations"]
                and receipt.get("producer_sha256") == _producer()
                and receipt.get("data_sha256") == sha256(DATA)):
            source = Path(cfg["_source_root"]).resolve()
            bindings = receipt.get("source_sha256", {})
            if not bindings:
                raise ValueError("Missing source bindings in stale stage availability evidence")
            for relative, expected in bindings.items():
                path = (source / relative).resolve()
                if not path.is_relative_to(source) or not path.is_file() or sha256(path) != expected:
                    raise ValueError(f"Changed input in stale stage availability evidence: {relative}")
            frame = pd.read_parquet(DATA)
            if frame.case_id.is_unique and frame.case_id.notna().all() and len(frame) == receipt["filings"]:
                return frame, receipt
    if allow_build:
        return build_availability(cfg)
    raise ValueError("Missing or stale stage availability evidence; deliberately prepare it before fitting")


def attach_availability(rows, cfg):
    evidence, _ = load_availability(cfg)
    index = evidence.set_index("case_id")
    included = rows.court_type.isin(cfg["populations"])
    if not rows.loc[included, "case_id"].isin(index.index).all():
        raise ValueError("Checkpoint filing absent from bound stage availability evidence")
    result = rows.copy()
    for field in STAGES:
        column = evidence_column(field)
        result[column] = result.case_id.map(index[column]).astype("boolean")
    return result

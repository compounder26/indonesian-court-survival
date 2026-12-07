"""Shared typed-row cohort, source-choice and landmark construction.

Only permitted source columns are declared here; current SQLite projection
lives in data.pipeline and all temporal features share features.temporal.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Mapping, Sequence

import pandas as pd

from court_survival.features.temporal import (
    FEATURES, KINDS, MODE, STUDY_END, as_day, as_instant, end_of_day_boundary,
    missing, pending_evidence, reconcile_endpoint, reconstruct_features,
    select_source_version,
)

# Explicit projection is a privacy and scientific-scope boundary. In particular,
# row prose, names, URLs and raw_detail_json never enter this extract.
COLUMNS = {
    "cases_clean": ("case_id", "court_name", "court_type", "court_level", "branch", "court_class", "province", "case_classification",
        "case_number_category", "registration_date", "registration_month", "judgment_date", "event_observed",
        "event_status_conflict", "history_terminal_marker", "terminal_event_type", "terminal_event_date",
        "terminal_event_date_basis", "terminal_quality_flags", "detail_observed_utc", "listing_observed_utc",
        "pending_status_observed", "listing_status", "detail_available", "listing_detail_registration_match",
        "listing_detail_run_match", "listing_detail_status_match", "atomic_record_sha256"),
    "cases": ("case_id", "court_name", "court_type", "registration_date"),
    "source_status": ("source_id", "case_id", "kind", "observed_at", "origin", "status", "body_sha256", "row_count", "quality_flags"),
    "decision_dates": ("row_id", "event_key", "source_id", "case_id", "decision_date", "label", "eligible_date", "observed_at", "quality_flags"),
    "listing_observations": ("listing_observation_id", "case_id", "observed_at", "listing_status", "source_path"),
    "cost_transactions": ("row_id", "event_key", "source_id", "case_id", "table_index", "row_number", "ledger_stage", "transaction_date", "income_idr", "expense_idr", "transaction_type", "observed_at", "quality_flags"),
    "history_events": ("row_id", "event_key", "source_id", "case_id", "row_number", "event_date", "event_type", "occurrence_status", "observed_at", "quality_flags"),
    "hearing_schedule": ("row_id", "event_key", "source_id", "case_id", "row_number", "scheduled_date", "occurrence_status", "actual_date", "observed_at", "quality_flags"),
    "judge_appointments": ("row_id", "event_key", "source_id", "case_id", "seat_ordinal", "appointment_date", "role", "active_at_observation", "observed_at", "quality_flags"),
    "first_hearing_settings": ("row_id", "event_key", "source_id", "case_id", "row_number", "setting_date", "observed_at", "quality_flags"),
}

# Narrow internal filing-clock mapping, frozen before model fitting. The
# endpoint/registration identity guards are still applied separately per case.
# These categories identify this filing's permitted source code, not a general
# legal crosswalk. PTTUN's sampled G code does not establish an appellate clock;
# DILMILTI mixes levels, so neither receives an automatic mapping.
MAPPING_EVIDENCE = (
    "protocol/study_protocol.md sections 2-4; audit/sample_cases.csv; "
    "outputs/development/bounded-final/extract/extraction_receipt.json; "
    "2026-10-21 bounded keyed category/registration inspection"
)
DEFAULT_POPULATION_RULES = {
    "PN|first_instance": dict(filing_level="first_instance", validated=True, evidence=MAPPING_EVIDENCE,
        category_whitelist=["Pid.LL", "Pid.C", "Pdt.P", "Pid.Sus", "Pdt.G", "Pid.B", "Pdt.G.S", "Pid.Sus-Anak"]),
    "PA|first_instance": dict(filing_level="first_instance", validated=True, evidence=MAPPING_EVIDENCE,
        category_whitelist=["Pdt.G", "Pdt.P"]),
    "MS|first_instance": dict(filing_level="first_instance", validated=True, evidence=MAPPING_EVIDENCE,
        category_whitelist=["Pdt.G", "Pdt.P", "JN", "JN.Pra"]),
    "PTUN|first_instance": dict(filing_level="first_instance", validated=True, evidence=MAPPING_EVIDENCE,
        category_whitelist=["G"]),
    "DILMIL|first_instance": dict(filing_level="first_instance", validated=True, evidence=MAPPING_EVIDENCE,
        category_whitelist=["PM.III-12", "PM.III-15", "PM.III-19", "PM.II-08", "PM.III-10", "PM.V-20",
            "PM.II-09", "PM I-07", "PM.V-22", "PM.III-18", "PM.I-01", "PM.I-04", "PM.III-17", "PM.I-03",
            "PM.III-14", "PM.V-19", "PM.II-07", "PM.II-06", "PM.I-06", "PM.V-17", "PM.I-07", "PM.II-11",
            "PM.III-13", "PM.I-05", "PM.III-16"]),
}
DEFAULT_PENDING_RULES = {
    key: dict(statuses=["Persidangan", "Sidang pertama", "Pendaftaran Perkara"] +
              (["Pemeriksaan Persiapan"] if key.startswith("PTUN|") else []),
              filing_level_validated=True, evidence=MAPPING_EVIDENCE)
    for key in DEFAULT_POPULATION_RULES
}




def records(frame: pd.DataFrame) -> list[dict]:
    """Pandas missing scalars become None without filling unknown values with 0."""
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")




def _by_case(tables: Mapping[str, pd.DataFrame]) -> dict[str, dict[str, list[dict]]]:
    result = {}
    for table, frame in tables.items():
        grouped = defaultdict(list)
        for row in records(frame):
            grouped[row["case_id"]].append(row)
        result[table] = grouped
    return result


def _population(case: Mapping, rules: Mapping | None) -> dict:
    key = str(case.get("court_type")) + "|" + str(case.get("court_level"))
    rule = (rules or {}).get(key, {})
    category = case.get("case_number_category")
    valid = bool(rule.get("evidence") and rule.get("filing_level") and rule.get("validated") is True)
    valid &= case.get("listing_detail_registration_match") == 1
    if rule.get("category_whitelist") is not None and category not in rule["category_whitelist"]:
        valid = False
    return dict(population_group=(case.get("court_type") + "|" + rule["filing_level"]) if valid else None,
                filing_level=rule.get("filing_level") if valid else None,
                filing_clock_validated=valid, filing_level_evidence=rule.get("evidence"),
                pooling_exclusion_reason="" if valid else "filing_level_or_population_mapping_unvalidated")


def prepare_outcomes(tables: Mapping[str, pd.DataFrame], *, study_end: str = STUDY_END,
                     pending_rules: Mapping | None = None, population_rules: Mapping | None = None,
                     adjudications: Mapping | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One outcome row per filing, plus endpoint/pending evidence ledgers.

    ``event_observed`` uses pandas nullable integer: unknown is <NA>, censored
    is 0, target event is 1. Censoring after a fully reconciled first event beyond
    study end does not require a separate pending status. An unreconciled target
    candidate or terminal contradiction cannot become an assumed-pending censor.
    """
    cap = as_day(study_end)
    if not cap:
        raise ValueError("Valid study_end required")
    grouped = _by_case(tables)
    pending_rules = DEFAULT_PENDING_RULES if pending_rules is None else pending_rules
    population_rules = DEFAULT_POPULATION_RULES if population_rules is None else population_rules
    outcome_rows, candidates, pending_rows = [], [], []
    for case in records(tables["cases_clean"]):
        cid, reg = case["case_id"], as_day(case.get("registration_date"))
        endpoint, evidence = reconcile_endpoint(case, grouped["decision_dates"][cid], grouped["source_status"][cid],
                                                study_end=study_end, adjudication=(adjudications or {}).get(cid))
        candidates.extend(evidence)
        key = str(case.get("court_type")) + "|" + str(case.get("court_level"))
        pending = pending_evidence(case, grouped["listing_observations"][cid], rule=(pending_rules or {}).get(key),
                                   endpoint_date=endpoint["endpoint_date"], study_end=study_end)
        pending_rows.extend(pending)
        reasons = []
        if not reg or not as_day("2026-01-01") <= reg <= cap:
            reasons.append("invalid_or_out_of_window_registration")
        process_case = grouped["cases"][cid]
        if len(process_case) != 1:
            reasons.append("process_case_missing_or_nonunique")
        elif any(case.get(name) != process_case[0].get(name) for name in ("registration_date", "court_name")) or (
                not missing(process_case[0].get("court_type")) and case.get("court_type") != process_case[0].get("court_type")):
            reasons.append("keyed_case_identity_or_registration_mismatch")
        if case.get("listing_detail_registration_match") == 0:
            reasons.append("listing_detail_registration_conflict")
        if case.get("event_status_conflict") == 1:
            reasons.append("stored_event_pending_conflict")
        event = as_day(endpoint["endpoint_date"])
        event_flag, observed_end, basis = None, None, "unresolved"
        if event:
            event_flag = int(event <= cap)
            observed_end = min(event, cap)
            basis = "admissible_target_event" if event_flag else "admissible_first_target_after_study_end"
        elif endpoint["endpoint_candidate_distinct_dates"] or any(
                e["path"] == "casewide" or e["label"] == "Tanggal Putusan" for e in evidence) or not missing(case.get("judgment_date")):
            reasons.append(endpoint["endpoint_resolution"])
            reasons.append("unresolved_explicit_target_evidence")
        else:
            accepted = [r for r in pending if r["accepted"]]
            if accepted:
                last = max(accepted, key=lambda r: as_instant(r["observed_at"]))
                observed_end = as_day(last["capped_pending_day"])
                event_flag, basis = 0, "last_reasonably_pending_successful_listing_complete_day"
                endpoint["outcome_ascertainment_time"] = last["observed_at"]
            else:
                reasons.append("no_admissible_event_or_reasonable_pending_followup")
        if observed_end and reg and observed_end < reg:
            reasons.append("negative_followup")
        if reasons:
            event_flag, observed_end = None, None
        population = _population(case, population_rules)
        row = {name: case.get(name) for name in ("case_id", "court_name", "court_type", "court_level", "case_classification", "case_number_category", "registration_date", "registration_month")}
        row.update(endpoint, **population, event_observed=event_flag,
                   analysis_end_date=observed_end.isoformat() if observed_end else None,
                   duration_days=(observed_end - reg).days if observed_end and reg else None,
                   observation_basis=basis, outcome_eligible=not reasons and event_flag is not None,
                   model_eligible=not reasons and event_flag is not None and population["filing_clock_validated"],
                   exclusion_reason=";".join(reasons), zero_day_event=bool(event_flag == 1 and observed_end == reg),
                   potential_administrative_limit=None,
                   administrative_opportunity_status="not_established_for_event_and_censored_cases",
                   study_end_day=study_end, temporal_mode=MODE)
        outcome_rows.append(row)
    outcomes = pd.DataFrame(outcome_rows)
    for col in ("event_observed", "duration_days"):
        outcomes[col] = pd.array(outcomes[col], dtype="Int64")
    return outcomes, pd.DataFrame(candidates), pd.DataFrame(pending_rows)


def source_manifest(tables: Mapping[str, pd.DataFrame], *, evidence_freeze_utc: str) -> pd.DataFrame:
    """Fixed per-case/table versions; unavailable and conflicting choices visible."""
    grouped = _by_case(tables)
    result = []
    for cid in tables["cases_clean"]["case_id"]:
        for table, kind in KINDS.items():
            if table == "decision_dates":
                continue  # endpoints reconcile all admissible versions, never erase an earlier date
            selection_rows = grouped[table][cid]
            # Both concepts use the same appointment page. Preserve the judge
            # source already selected for that page, rather than mixing versions.
            if table == "first_hearing_settings" and grouped["judge_appointments"][cid]:
                selection_rows = grouped["judge_appointments"][cid]
            chosen, status = select_source_version(grouped["source_status"][cid], selection_rows,
                                                   kind=kind, evidence_freeze_utc=evidence_freeze_utc)
            if table == "first_hearing_settings" and chosen and grouped["judge_appointments"][cid]:
                # Equal-time/body sources can agree on judges yet disagree on
                # settings. Validate both projections before using a setting.
                rank_sources = [s for s in grouped["source_status"][cid]
                                if as_instant(s.get("observed_at")) == as_instant(chosen["observed_at"])]
                page_rows = [dict(row, shared_page_table=name)
                             for name in ("judge_appointments", "first_hearing_settings")
                             for row in grouped[name][cid]]
                validated, reason = select_source_version(rank_sources, page_rows,
                    kind=kind, evidence_freeze_utc=evidence_freeze_utc)
                if validated is None:
                    chosen, status = None, reason
            content = defaultdict(list)
            ignored = {"row_id", "event_key", "source_id", "case_id", "observed_at"}
            for row in grouped[table][cid]:
                content[row["source_id"]].append(json.dumps({k: v for k, v in row.items() if k not in ignored}, sort_keys=True))
            signatures = {sid: hashlib.sha256(json.dumps(sorted(payload)).encode()).hexdigest() for sid, payload in content.items()}
            result.append(dict(case_id=cid, table=table, kind=kind, selection_status=status,
                source_id=(chosen or {}).get("source_id"), observed_at=(chosen or {}).get("observed_at"),
                body_sha256=(chosen or {}).get("body_sha256"), quality_flags=(chosen or {}).get("quality_flags"),
                retained_source_versions=len([s for s in grouped["source_status"][cid] if s["kind"] == kind]),
                typed_content_versions=len(set(signatures.values())),
                selected_typed_content_sha256=signatures.get((chosen or {}).get("source_id")),
                typed_content_changed=len(set(signatures.values())) > 1,
                fixed_across_origins=True, historical_publication_verified=False))
    return pd.DataFrame(result)


def reconstruct_landmarks(tables: Mapping[str, pd.DataFrame], outcomes: pd.DataFrame, *,
                          origins: Sequence[int] = (30, 60), study_end: str = STUDY_END,
                          evidence_freeze_utc: str, require_model_eligible: bool = False) -> pd.DataFrame:
    """Return every candidate case-origin with explicit inclusion/exclusion reasons.

    Outcome support T>s is mandatory; censored at s has no positive future
    follow-up and is excluded. Rows with unknown histories can remain eligible
    under the separately prespecified missing-history model strategy. Source
    selection occurs before origin expansion and never uses outcome prediction.
    """
    grouped = _by_case(tables)
    source_by_id = {s["source_id"]: s for s in records(tables["source_status"])}
    manifests = _by_case({"manifest": source_manifest(tables, evidence_freeze_utc=evidence_freeze_utc)})["manifest"]
    cap, result = as_day(study_end), []
    for outcome in records(outcomes):
        reg, end = as_day(outcome.get("registration_date")), as_day(outcome.get("analysis_end_date"))
        cid = outcome["case_id"]
        chosen = {m["table"]: source_by_id.get(m["source_id"]) for m in manifests[cid]}
        selected = {t: [r for r in grouped[t][cid] if chosen[t] and r["source_id"] == chosen[t]["source_id"]] for t in chosen}
        for s in origins:
            if not reg:
                continue
            boundary = end_of_day_boundary(reg, s)
            origin_day = boundary.date() - timedelta(days=1)
            reasons = []
            if not outcome.get("outcome_eligible"): reasons.append("outcome_unresolved")
            if require_model_eligible and not outcome.get("model_eligible"): reasons.append("filing_clock_or_pooling_unvalidated")
            if origin_day >= cap: reasons.append("origin_at_or_after_study_end")
            if not end or end <= origin_day: reasons.append("event_or_followup_ends_on_or_before_origin")
            feature = reconstruct_features(reg, s, selected, chosen, endpoint_date=outcome.get("endpoint_date"))
            row = dict(outcome, origin_days=int(s), origin_day=origin_day.isoformat(),
                       prediction_cutoff_utc=boundary.astimezone(timezone.utc).isoformat(),
                       landmark_eligible=not reasons, landmark_exclusion_reason=";".join(reasons),
                       residual_duration_days=(end - origin_day).days if end and end > origin_day else None,
                       residual_event_observed=outcome.get("event_observed") if not reasons else None)
            row.update(feature)
            row["selected_process_features_observed"] = sum(row.get(f) is not None for f in FEATURES)
            result.append(row)
    frame = pd.DataFrame(result)
    for col in ("residual_duration_days", "residual_event_observed"):
        if col in frame:
            frame[col] = pd.array(frame[col], dtype="Int64")
    return frame


def aggregate_support(landmarks: pd.DataFrame, horizons: Sequence[int] = (30,)) -> pd.DataFrame:
    """Audit label support without silently declaring metric or population support."""
    rows = []
    if landmarks.empty:
        return pd.DataFrame()
    for (s, ct, level), group in landmarks.groupby(["origin_days", "court_type", "court_level"], dropna=False):
        eligible = group[group["landmark_eligible"]]
        for h in horizons:
            events = eligible["residual_event_observed"].eq(1) & eligible["residual_duration_days"].le(h)
            through = eligible["residual_duration_days"].ge(h) & ~(eligible["residual_event_observed"].eq(1) & eligible["residual_duration_days"].eq(h))
            rows.append(dict(origin_days=int(s), horizon_days=int(h), court_type=ct, court_level=level,
                candidate_origins=len(group), eligible_origins=len(eligible),
                selected_features_all_observed=int(eligible["selected_process_features_observed"].eq(len(FEATURES)).sum()),
                events_by_horizon=int(events.sum()), known_event_free_through_horizon=int(through.sum()),
                outcome_unknown_before_horizon=int(len(eligible) - events.sum() - through.sum()),
                administrative_opportunity_established=False,
                metric_readiness="pending censoring support, filing-level mapping and precision gates",
                sample_inference="diagnostic sample only"))
    return pd.DataFrame(rows)

"""Incremental postconstruction evidence audit over narrow Parquet projections.

No database, raw body, participant text or model is read. Invalid retained dates
are diagnostic observations. Critical identity/selection contradictions are
written to the receipt and then fail the audit instead of becoming model input.
"""
from __future__ import annotations
from court_survival.runtime import artifact_path

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from court_survival.runtime import numerical_output, sha256, write_json
from court_survival.features.temporal import KINDS, as_instant


DATE_FIELDS = {
    "cost_transactions": "transaction_date", "history_events": "event_date",
    "hearing_schedule": "scheduled_date", "judge_appointments": "appointment_date",
    "decision_dates": "decision_date",
}
CONTEXT = ["court_type", "court_class", "registration_month"]
REFUND_FEATURE = "all_ledger_refund_idr_to_date"
SETTING_FEATURE = "first_hearing_setting_delay_days"
KNOWN_TRANSACTION_TYPES = {
    "refund", "deposit", "deposit_topup", "judgment_related_expense",
    "mixed_transaction", "other_income", "procedural_expense",
}


def _day(values):
    """Strict daily strings; non-daily and impossible dates remain NaT."""
    text = values.astype("string")
    daily = text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False)
    return pd.to_datetime(text.where(daily), format="%Y-%m-%d", errors="coerce"), daily


def _instant(values):
    """Parse aware instants only; never assign UTC to a naive timestamp."""
    text = values.astype("string")
    aware = text.str.contains(r"(?:T|\s)\d{2}:\d{2}.*(?:Z|[+-]\d{2}(?::?\d{2})?)$", regex=True).fillna(False)
    return pd.to_datetime(text.where(aware), format="mixed", utc=True, errors="coerce")


def _present(values):
    return values.notna() & values.astype("string").ne("").fillna(False)


def _local_days(instants):
    return instants.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None).dt.normalize()


def _truth(values):
    return values.eq(True).fillna(False)


def _receipt_identity(receipt):
    """Resolve v1 root or v2 signature bindings without changing the receipt.

    Chunk receipts also repeat these fields inside extension_signature. Every
    explicitly present copy must agree; null/conflicting copies never silently
    override a valid nested identity.
    """
    locations = [("root", receipt)]
    for name in ("signature", "extension_signature"):
        if name in receipt:
            if not isinstance(receipt[name], dict):
                raise ValueError("Invalid receipt metadata mapping: " + name)
            locations.append((name, receipt[name]))
    resolved = {}
    for key in ("config_sha256", "snapshot_sha256", "code_hashes"):
        copies = [(name, item[key]) for name, item in locations if key in item]
        if not copies:
            raise ValueError("Missing receipt identity: " + key)
        value = copies[0][1]
        if any(other != value for _name, other in copies[1:]):
            raise ValueError("Conflicting receipt identity: " + key)
        if key == "code_hashes":
            valid = isinstance(value, dict) and bool(value) and all(isinstance(k, str) and isinstance(v, str) and v for k, v in value.items())
        else:
            valid = isinstance(value, str) and bool(value)
        if not valid:
            raise ValueError("Invalid receipt identity: " + key)
        resolved[key] = value
    return resolved


def _extension_value_checks(rows, manifest, landmarks, regmap, endmap, *, table, field, feature, origins):
    """Independent raw-row reconstruction of either appended v2 concept.

    The full extension computes new X only for eligible origins. An absent prior
    setting stays unknown; a classified ledger with no prior refunds can be zero.
    All selected dates must be assignable, while type/expense guards concern the
    prior ledger rows only. No shared reconstruction helper is called here.
    """
    choices = manifest.loc[manifest.table.eq(table)].drop_duplicates("case_id").set_index("case_id")
    selected = rows.source_id.eq(rows.case_id.map(choices.source_id))
    day, _ = _day(rows[field])
    reg, target = rows.case_id.map(regmap), rows.case_id.map(endmap)
    bad_dates = selected & (day.isna() | reg.isna() | day.lt(reg))
    usable_cases = set(rows.loc[selected, "case_id"]) - set(rows.loc[bad_dates, "case_id"])
    results = []
    for s in origins:
        lm = landmarks.loc[landmarks.origin_days.eq(s)].set_index("case_id")
        expected = pd.Series(np.nan, index=lm.index, dtype=float)
        prior = selected & day.notna() & reg.notna() & day.ge(reg) & day.le(reg + pd.Timedelta(days=int(s))) & (target.isna() | day.lt(target))
        eligible = _truth(lm.landmark_eligible)
        usable = eligible & lm.index.to_series().isin(usable_cases)
        bad_prior = set()
        if feature == REFUND_FEATURE:
            expense = pd.to_numeric(rows.expense_idr, errors="coerce")
            refund = rows.transaction_type.eq("refund").fillna(False)
            unparsed = rows.quality_flags.astype("string").str.contains(
                r'"expense_amount_unparsed"|^expense_amount_unparsed$', regex=True, na=False)
            invalid_refund = refund & (expense.isna() | ~np.isfinite(expense) | expense.lt(0) | unparsed)
            unknown_type = ~rows.transaction_type.isin(KNOWN_TRANSACTION_TYPES)
            bad_prior = set(rows.loc[prior & (invalid_refund | unknown_type), "case_id"])
            usable &= ~lm.index.to_series().isin(bad_prior)
            totals = expense.loc[prior & refund].groupby(rows.loc[prior & refund, "case_id"]).sum()
            expected.loc[usable] = lm.index.to_series().map(totals).fillna(0).loc[usable]
        else:
            earliest = day.loc[prior].groupby(rows.loc[prior, "case_id"]).min()
            delays = (lm.index.to_series().map(earliest) - lm.index.to_series().map(regmap)).dt.days
            expected.loc[usable] = delays.loc[usable]
        actual = pd.to_numeric(lm[feature], errors="coerce")
        mismatch = (expected.notna() != lm[feature].notna()) | (
            expected.notna() & (actual.isna() | ~np.isclose(actual, expected, rtol=0, atol=1e-8, equal_nan=True)))
        frame = lm[["origin_days"]].copy()
        frame["rows"] = 1
        frame["expected_known"] = expected.notna()
        frame["actual_known"] = lm[feature].notna()
        frame["expected_zero"] = expected.eq(0)
        frame["value_mismatch"] = mismatch
        frame["eligible_origin"] = eligible
        frame["unknown_selected_history"] = ~lm.index.to_series().isin(usable_cases)
        frame["invalid_prior_refund_or_type"] = lm.index.to_series().isin(bad_prior)
        frame["refund_subset_failure"] = False
        if feature == REFUND_FEATURE:
            outflow = pd.to_numeric(lm.all_ledger_outflow_idr_to_date, errors="coerce")
            frame["refund_subset_failure"] = actual.notna() & (actual.lt(0) | (outflow.notna() & actual.gt(outflow)))
        results.append(frame.reset_index())
    return pd.concat(results, ignore_index=True)


def _setting_source_checks(settings, judges, sources, manifest, freeze):
    """Check shared-page source choice and equal-rank tagged content conflicts."""
    setting_choice = manifest.loc[manifest.table.eq("first_hearing_settings")].drop_duplicates("case_id").set_index("case_id")
    judge_choice = manifest.loc[manifest.table.eq("judge_appointments")].drop_duplicates("case_id").set_index("case_id")
    has_judges = setting_choice.index.to_series().isin(set(judges.case_id))
    chosen = setting_choice.source_id.notna()
    mismatch = chosen & has_judges & setting_choice.source_id.ne(setting_choice.index.to_series().map(judge_choice.source_id))
    conflicts = 0
    stamp = _instant(sources.observed_at)
    successful = sources.kind.eq("show_penetapan") & sources.status.eq("available") & sources.origin.isin(["archive", "audit_live"]) & _present(sources.body_sha256) & stamp.notna() & stamp.le(pd.Timestamp(freeze))
    source_stamp = pd.Series(stamp.to_numpy(), index=sources.source_id)
    # The outer audit records duplicate identities as critical; keep this
    # diagnostic branch executable so the failure receipt can still be saved.
    source_stamp = source_stamp.loc[~source_stamp.index.duplicated(keep="first")]
    selected_stamp = setting_choice.source_id.map(source_stamp)
    rank = sources.loc[successful & stamp.eq(sources.case_id.map(selected_stamp)) & sources.case_id.isin(setting_choice.index[chosen])].copy()
    rank = rank.loc[rank.case_id.duplicated(keep=False)]
    ignored = {"row_id", "event_key", "source_id", "case_id", "observed_at"}
    for cid, tied in rank.groupby("case_id"):
        signatures = defaultdict(list)
        for table, raw in (("judge_appointments", judges), ("first_hearing_settings", settings)):
            typed = raw.loc[raw.case_id.eq(cid) & raw.source_id.isin(tied.source_id)]
            for record in typed.astype(object).where(pd.notna(typed), None).to_dict("records"):
                signatures[record["source_id"]].append(json.dumps(
                    {"table": table, **{k: v for k, v in record.items() if k not in ignored}}, sort_keys=True, default=str))
        usable_tied = tied.loc[tied.source_id.isin(signatures)]
        if len(usable_tied) > 1 and (usable_tied.body_sha256.nunique() > 1 or len({tuple(sorted(signatures[sid])) for sid in usable_tied.source_id}) > 1):
            conflicts += 1
    return int(mismatch.sum()), conflicts


def audit_evidence(run_dir, cfg):
    """Audit completed matching extract/constructed chunks; save hashed tables.

    The lead should run this after the single-reader construction has completed.
    Raw versions and selected versions get separate totals. Only aggregate data
    are written; source and case identifiers remain in the existing local cache.
    """
    out = Path(run_dir).resolve()
    if out != Path(cfg["output_path"]).resolve():
        raise ValueError("Audit run directory must match the accepted output configuration")
    construction_path = artifact_path(out, 'construction_receipt.json')
    construction = json.loads(construction_path.read_text(encoding="utf-8"))
    if construction.get("status") != "passed":
        raise ValueError("Evidence audit requires a completed full construction")
    construction_identity = _receipt_identity(construction)
    if construction_identity["config_sha256"] != cfg["config_sha256"]:
        raise ValueError("Evidence audit configuration differs from construction")
    if cfg.get("snapshot_sha256") is not None and cfg["snapshot_sha256"] != construction_identity["snapshot_sha256"]:
        raise ValueError("Evidence audit snapshot differs from construction")
    freeze = as_instant(cfg["evidence_freeze_utc"])
    if freeze is None:
        raise ValueError("A timezone-aware evidence freeze is required")
    cap = pd.Timestamp(cfg["study_end"])
    setting_selected = SETTING_FEATURE in cfg["process_features"]
    refund_selected = REFUND_FEATURE in cfg["process_features"]
    date_fields = dict(DATE_FIELDS)
    if setting_selected:
        date_fields["first_hearing_settings"] = "setting_date"
    began = time.monotonic()
    parts = defaultdict(list)
    definitions = {}
    critical = []
    chunks = []

    def add(name, frame, dims, measures=None, description=""):
        if frame.empty:
            return
        measures = list(measures or [])
        dims = list(dims)
        if measures:
            grouped = frame.groupby(dims, dropna=False, observed=True)[measures].sum().reset_index()
        else:
            grouped = frame.groupby(dims, dropna=False, observed=True).size().rename("n").reset_index()
            measures = ["n"]
        if name in definitions and definitions[name][:2] != (dims, measures):
            raise ValueError("Inconsistent audit aggregation schema: " + name)
        definitions[name] = (dims, measures, description)
        parts[name].append(grouped)

    def check(chunk, label, count):
        count = int(count)
        if count:
            critical.append(dict(chunk=chunk, issue=label, n=count))

    expected_chunks = {c["chunk"]: c for c in construction["chunks"]}
    for label, accepted in sorted(expected_chunks.items()):
        start = time.monotonic()
        raw, built = artifact_path(out, 'extract') / label, artifact_path(out, 'constructed') / label
        chunk_receipt_path = built / "receipt.json"
        saved = json.loads(chunk_receipt_path.read_text(encoding="utf-8"))
        if (_receipt_identity(saved) != construction_identity
                or _receipt_identity(accepted) != construction_identity
                or saved.get("case_count") != accepted.get("case_count")):
            raise ValueError("Nonmatching accepted chunk receipt: " + label)
        cases = pd.read_parquet(raw / "cases_clean.parquet")
        outcomes = pd.read_parquet(built / "outcomes.parquet")
        manifest = pd.read_parquet(built / "source_manifest.parquet")
        sources = pd.read_parquet(raw / "source_status.parquet")
        landmarks = pd.read_parquet(built / "landmarks_all.parquet")
        if setting_selected and not (raw / "first_hearing_settings.parquet").is_file():
            raise FileNotFoundError("Selected first-setting feature requires its raw table: " + label)
        check(label, "duplicate_case_identity", cases.case_id.duplicated().sum())
        check(label, "duplicate_outcome_identity", outcomes.case_id.duplicated().sum())
        check(label, "duplicate_case_origin", landmarks.duplicated(["case_id", "origin_days"]).sum())
        check(label, "outcome_identity_not_in_chunk", (~outcomes.case_id.isin(cases.case_id)).sum())
        if set(outcomes.case_id) != set(cases.case_id):
            check(label, "outcome_case_set_differs", len(set(outcomes.case_id) ^ set(cases.case_id)))
        check(label, "duplicate_case_table_manifest", manifest.duplicated(["case_id", "table"]).sum())
        context = cases.set_index("case_id")
        reg, _ = _day(cases.registration_date)
        regmap = pd.Series(reg.to_numpy(), index=cases.case_id)
        endpoint, _ = _day(outcomes.endpoint_date)
        endmap = pd.Series(endpoint.to_numpy(), index=outcomes.case_id)
        source_dups = sources.source_id.duplicated(keep=False)
        duplicate_source_ids = set(sources.loc[source_dups, "source_id"])
        source_unique = sources.drop_duplicates("source_id").set_index("source_id")
        source_stamps = _instant(sources.observed_at)
        sources = sources.assign(
            timestamp_valid=source_stamps.notna(), after_evidence_freeze=source_stamps.gt(pd.Timestamp(freeze)),
            hash_present=_present(sources.body_sha256), duplicate_source_id=source_dups)
        for name in CONTEXT:
            sources[name] = sources.case_id.map(context[name])
        add("evidence_source_status", sources,
            CONTEXT + ["kind", "origin", "status", "timestamp_valid", "after_evidence_freeze", "hash_present", "quality_flags"],
            description="Retained source versions; source success, parser flags and capture availability are separate")
        coverage = manifest.merge(cases[["case_id"] + CONTEXT + ["case_classification"]], on="case_id", how="left", validate="many_to_one")
        add("evidence_process_coverage", coverage,
            CONTEXT + ["case_classification", "table", "selection_status", "typed_content_changed", "quality_flags"],
            description="One fixed selection attempt per case/table; source absence is not observed zero")
        selected_ids = set(manifest.source_id.dropna())
        check(label, "selected_duplicate_source_id", sum(s in duplicate_source_ids for s in selected_ids))

        extension_rows = {}
        for table, field in date_fields.items():
            rows = pd.read_parquet(raw / (table + ".parquet"))
            if (table == "cost_transactions" and refund_selected) or (setting_selected and table in {"judge_appointments", "first_hearing_settings"}):
                extension_rows[table] = rows
            if table == "first_hearing_settings":
                check(label, "first_setting_forbidden_scheduled_date_projected", int("scheduled_date" in rows))
            if rows.empty:
                continue
            row = rows.copy()
            for name in CONTEXT:
                row[name] = row.case_id.map(context[name])
            row["table"] = table
            row["source_exists"] = row.source_id.isin(source_unique.index)
            row["source_case"] = row.source_id.map(source_unique.case_id)
            row["source_kind"] = row.source_id.map(source_unique.kind)
            row["source_observed_at"] = row.source_id.map(source_unique.observed_at)
            row["source_case_mismatch"] = row.source_exists & row.case_id.ne(row.source_case)
            row["source_kind_mismatch"] = row.source_exists & row.source_kind.ne(KINDS[table])
            row["source_id_duplicated"] = row.source_id.isin(duplicate_source_ids)
            row["row_id_duplicated"] = row.row_id.duplicated(keep=False)
            if table == "decision_dates":
                row["selected_version"] = False  # all endpoint versions are reconciled independently
            else:
                sm = manifest.loc[manifest.table.eq(table)].drop_duplicates("case_id").set_index("case_id")
                row["selected_version"] = row.source_id.eq(row.case_id.map(sm.source_id))
                bad_manifest = sm.source_id.notna() & ~sm.source_id.isin(source_unique.index)
                check(label, "selected_manifest_missing_source:" + table, bad_manifest.sum())
                selected_manifest = sm.source_id.notna()
                check(label, "selected_manifest_source_case_mismatch:" + table,
                      (selected_manifest & sm.index.to_series().ne(sm.source_id.map(source_unique.case_id))).sum())
                check(label, "selected_manifest_source_kind_mismatch:" + table,
                      (selected_manifest & sm.source_id.map(source_unique.kind).ne(KINDS[table])).sum())
                used = source_unique.loc[source_unique.index.isin(sm.source_id.dropna())].copy()
                used_stamp = _instant(used.observed_at)
                success = (used.status.eq("available") & used.origin.isin(["archive", "audit_live"])
                           & _present(used.body_sha256) & used_stamp.notna() & used_stamp.le(pd.Timestamp(freeze)))
                check(label, "selected_unsuccessful_or_after_freeze_source:" + table, (~success).sum())
            row_stamp, source_stamp = _instant(row.observed_at), _instant(row.source_observed_at)
            row["source_row_capture_mismatch"] = ((row_stamp.notna() != source_stamp.notna())
                                                  | (row_stamp.notna() & source_stamp.notna() & row_stamp.ne(source_stamp)))
            row["source_missing"] = ~row.source_exists
            linkage = ["source_missing", "source_case_mismatch", "source_kind_mismatch", "source_id_duplicated", "row_id_duplicated", "source_row_capture_mismatch"]
            row["rows"] = 1
            add("evidence_row_linkage", row, ["table", "selected_version"], ["rows"] + linkage,
                "Typed row linkage; selected-version identity failures must not enter process features")
            # Capture mismatch is diagnostic, while identity failures in the
            # selected feature version invalidate the selected rows.
            identity_bad = row[linkage[:-1]].any(axis=1)
            check(label, "selected_typed_row_identity_failure:" + table, (row.selected_version & identity_bad).sum())

            day, daily_format = _day(row[field])
            registration, target = row.case_id.map(regmap), row.case_id.map(endmap)
            capture_day = _local_days(source_stamp)
            row["written_day"] = day
            row["missing_written_date"] = ~_present(row[field])
            row["non_daily_written_date"] = _present(row[field]) & ~daily_format
            row["invalid_calendar_date"] = daily_format & day.isna()
            row["before_registration"] = day.notna() & registration.notna() & day.lt(registration)
            row["before_capture_day"] = day.notna() & capture_day.notna() & day.lt(capture_day)
            row["on_capture_day"] = day.notna() & capture_day.notna() & day.eq(capture_day)
            row["after_capture_day"] = day.notna() & capture_day.notna() & day.gt(capture_day)
            row["capture_time_unresolved"] = source_stamp.isna()
            row["before_endpoint_day"] = day.notna() & target.notna() & day.lt(target)
            row["on_endpoint_day"] = day.notna() & target.notna() & day.eq(target)
            row["after_endpoint_day"] = day.notna() & target.notna() & day.gt(target)
            row["endpoint_unresolved"] = target.isna()
            timing = ["rows", "missing_written_date", "non_daily_written_date", "invalid_calendar_date", "before_registration",
                      "before_capture_day", "on_capture_day", "after_capture_day", "capture_time_unresolved",
                      "before_endpoint_day", "on_endpoint_day", "after_endpoint_day", "endpoint_unresolved"]
            add("evidence_row_dates", row, CONTEXT + ["table", "selected_version"], timing,
                "Retained/selected typed dates; postcapture schedules may be plans; postendpoint rows cannot be earlier predictors")
            add("evidence_typed_quality", row, CONTEXT + ["table", "selected_version", "quality_flags"],
                description="Typed parser quality by court type/class and filing month")
            if table != "decision_dates":
                bad_selected_dates = row.selected_version & (
                    row.missing_written_date | row.non_daily_written_date
                    | row.invalid_calendar_date | row.before_registration)
                bad_cases = set(row.loc[bad_selected_dates, "case_id"])
                selected_cases = set(row.loc[row.selected_version, "case_id"])
                table_features = {
                    "cost_transactions": ["all_ledger_income_idr_to_date", "all_ledger_outflow_idr_to_date", "all_ledger_transaction_count_to_date"],
                    "history_events": ["history_event_count_to_date"],
                    "hearing_schedule": ["past_scheduled_hearing_day_count"] + (["past_scheduled_hearing_row_count"] if "past_scheduled_hearing_row_count" in cfg["process_features"] else []),
                    "judge_appointments": ["earliest_day_recorded_judge_count"],
                    "first_hearing_settings": [SETTING_FEATURE],
                }[table]
                for s in cfg["origins_days"]:
                    lm = landmarks.loc[landmarks.origin_days.eq(s)].set_index("case_id")
                    unknown_history = ~lm.index.to_series().isin(selected_cases) | lm.index.to_series().isin(bad_cases)
                    check(label, "unavailable_or_bad_dated_history_has_primary_feature:" + table + ":s" + str(s),
                          (unknown_history & lm[table_features].notna().any(axis=1)).sum())
                    eligible_rows = (row.selected_version & day.notna() & registration.notna()
                                     & day.ge(registration) & day.le(registration + pd.Timedelta(days=int(s)))
                                     & (target.isna() | day.lt(target)))
                    count = row.loc[eligible_rows].groupby("case_id").size()
                    diagnostic = table + "_eligible_dated_rows"
                    if diagnostic in lm:
                        available = lm[diagnostic].notna()
                        expected = lm.index.to_series().map(count).fillna(0)
                        mismatch = available & lm[diagnostic].ne(expected)
                        check(label, "derived_dated_row_count_mismatch:" + table + ":s" + str(s), mismatch.sum())
                    if table == "hearing_schedule" and "past_scheduled_hearing_row_count" in cfg["process_features"]:
                        usable = _truth(lm.landmark_eligible) & lm.index.to_series().isin(selected_cases) & ~lm.index.to_series().isin(bad_cases)
                        expected_count = lm.index.to_series().map(count).fillna(0).where(usable)
                        actual_count = pd.to_numeric(lm.past_scheduled_hearing_row_count, errors="coerce")
                        mismatch = expected_count.notna().ne(actual_count.notna()) | (expected_count.notna() & actual_count.ne(expected_count))
                        check(label, "hearing_entry_primary_value_mismatch:s"+str(s), mismatch.sum())
                        check(label, "hearing_entries_less_than_distinct_days:s"+str(s), (actual_count.notna() & actual_count.lt(lm.past_scheduled_hearing_day_count)).sum())
            if table == "hearing_schedule":
                actual, actual_daily = _day(row.actual_date)
                row["actual_date_state"] = np.select(
                    [~_present(row.actual_date), ~actual_daily, actual.isna()],
                    ["missing", "non_daily", "invalid"], default="valid_daily")
                add("evidence_schedule_semantics", row,
                    CONTEXT + ["selected_version", "occurrence_status", "actual_date_state"],
                    description="Scheduled dates and occurrence/actual-date evidence are distinct; no session count inferred")
            elif table == "judge_appointments":
                row["active_flag"] = row.active_at_observation.astype("string").fillna("unknown")
                add("evidence_roster_semantics", row, CONTEXT + ["selected_version", "role", "active_flag"],
                    description="Recorded roles and current active flags; flags are not historical active membership")
            elif table == "cost_transactions":
                income = pd.to_numeric(row.income_idr, errors="coerce")
                expense = pd.to_numeric(row.expense_idr, errors="coerce")
                income_present, expense_present = _present(row.income_idr), _present(row.expense_idr)
                invalid = ((income_present & income.isna()) | (expense_present & expense.isna()) | income.lt(0) | expense.lt(0))
                row["direction_state"] = np.select(
                    [invalid, income_present & expense_present, income_present, expense_present],
                    ["invalid_amount", "both_directions", "income_only", "expense_only"], default="neither_direction")
                row["income_idr"] = income.fillna(0)
                row["expense_idr"] = expense.fillna(0)
                refund = row.transaction_type.eq("refund")
                row["refund_outflow_idr"] = expense.where(refund, 0).fillna(0)
                row["refund_without_valid_outflow"] = refund & (expense.isna() | expense.lt(0))
                add("evidence_ledger_semantics", row,
                    CONTEXT + ["selected_version", "ledger_stage", "transaction_type", "direction_state"],
                    ["rows", "income_idr", "expense_idr", "refund_outflow_idr", "refund_without_valid_outflow"],
                    "Amounts sum finite parsed directions only; refund outflow is a subset of expense, never an added expense total")
            del row, rows

        for feature, table, field in ((REFUND_FEATURE, "cost_transactions", "transaction_date"), (SETTING_FEATURE, "first_hearing_settings", "setting_date")):
            if feature not in cfg["process_features"]:
                continue
            values = _extension_value_checks(extension_rows[table], manifest, landmarks, regmap, endmap,
                table=table, field=field, feature=feature, origins=cfg["origins_days"])
            check(label, "reconstructed_value_mismatch:" + feature, values.value_mismatch.sum())
            check(label, "refund_outflow_subset_failure", values.refund_subset_failure.sum())
            for name in CONTEXT:
                values[name] = values.case_id.map(context[name])
            add("evidence_extension_reconstruction_" + ("refund" if feature == REFUND_FEATURE else "setting"), values,
                CONTEXT + ["origin_days", "eligible_origin"],
                ["rows", "expected_known", "actual_known", "expected_zero", "value_mismatch", "unknown_selected_history", "invalid_prior_refund_or_type", "refund_subset_failure"],
                "Independent selected raw-row reconstruction; new features stay unknown in excluded origins")
        if setting_selected:
            mismatch, conflicts = _setting_source_checks(extension_rows["first_hearing_settings"], extension_rows["judge_appointments"], sources, manifest, freeze)
            check(label, "first_setting_differs_from_selected_judge_source", mismatch)
            check(label, "selected_first_setting_equal_rank_content_conflict", conflicts)

        # Verify the actual constructed landmark output blocks postendpoint X.
        landmark_endpoint, _ = _day(landmarks.endpoint_date)
        landmark_origin, _ = _day(landmarks.origin_day)
        blocked = landmark_endpoint.notna() & landmark_endpoint.le(landmark_origin)
        check(label, "postendpoint_origin_has_primary_feature", (blocked & landmarks[cfg["process_features"]].notna().any(axis=1)).sum())
        check(label, "postendpoint_origin_is_eligible", (blocked & _truth(landmarks.landmark_eligible)).sum())
        candidates = pd.read_parquet(built / "endpoint_candidates.parquet")
        if not candidates.empty:
            for name in CONTEXT:
                candidates[name] = candidates.case_id.map(context[name])
            add("evidence_endpoint_candidates", candidates, CONTEXT + ["path", "label", "admissible", "exclusion_reason", "quality_flags"],
                description="All endpoint candidate paths/reasons; shared-date agreement is reconciliation, not independent ground truth")
            process = candidates.loc[candidates.path.eq("process")].copy()
            if not process.empty:
                accepted_process = _truth(process.admissible)
                bad = (~process.source_id.isin(source_unique.index)
                       | process.case_id.ne(process.source_id.map(source_unique.case_id))
                       | process.source_id.map(source_unique.kind).ne("show_putusan")
                       | process.source_id.isin(duplicate_source_ids))
                check(label, "admissible_endpoint_source_identity_failure", (accepted_process & bad).sum())
            admissible_dates = candidates.loc[_truth(candidates.admissible)].groupby("case_id").decision_date.nunique()
            recorded_dates = outcomes.set_index("case_id").endpoint_candidate_distinct_dates
            check(label, "endpoint_distinct_date_guard_mismatch", recorded_dates.ne(recorded_dates.index.to_series().map(admissible_dates).fillna(0)).sum())
        outcome_check = outcomes.copy()
        for name in CONTEXT:
            outcome_check[name] = outcome_check.case_id.map(context[name])
        add("evidence_endpoint_disposition", outcome_check,
            CONTEXT + ["endpoint_resolution", "endpoint_candidate_distinct_dates", "endpoint_after_study_end", "outcome_state"],
            description="Full reconciliation dispositions; one-path/conflicting dates remain unknown without keyed adjudication")
        outcome_end, _ = _day(outcomes.analysis_end_date)
        outcome_target, _ = _day(outcomes.endpoint_date)
        event = outcomes.event_observed.eq(1).fillna(False)
        censor = outcomes.event_observed.eq(0).fillna(False)
        check(label, "event_date_not_admissible_within_cap", (event & (outcome_target.isna() | outcome_target.gt(cap) | outcome_end.ne(outcome_target))).sum())
        check(label, "outcome_end_beyond_cap", (outcome_end.notna() & outcome_end.gt(cap)).sum())
        check(label, "negative_observed_followup", (outcome_end.notna() & outcome_end.lt(outcomes.case_id.map(regmap))).sum())
        check(label, "unknown_outcome_marked_model_eligible", (_truth(outcomes.model_eligible) & ~_truth(outcomes.outcome_eligible)).sum())
        after_target = outcomes.observation_basis.eq("admissible_first_target_after_study_end")
        check(label, "after_cap_target_censor_inconsistent", (after_target & (~censor | outcome_target.isna() | outcome_target.le(cap) | outcome_end.ne(cap))).sum())

        pending = pd.read_parquet(built / "pending_evidence.parquet")
        if not pending.empty:
            listing = pd.read_parquet(raw / "listing_observations.parquet")
            listing_index = listing.drop_duplicates("listing_observation_id").set_index("listing_observation_id")
            stamp = _instant(pending.observed_at)
            expected_bound = _local_days(stamp) - pd.Timedelta(days=1)
            expected_capped = expected_bound.where(expected_bound.le(cap), cap).where(expected_bound.notna())
            bound, _ = _day(pending.complete_day_bound)
            capped, _ = _day(pending.capped_pending_day)
            accepted_pending = _truth(pending.accepted)
            pending["rows"] = 1
            pending["invalid_timestamp"] = stamp.isna()
            pending["after_evidence_freeze"] = stamp.gt(pd.Timestamp(freeze))
            pending["complete_day_mismatch"] = bound.ne(expected_bound) & (bound.notna() | expected_bound.notna())
            pending["capped_bound_mismatch"] = capped.ne(expected_capped) & (capped.notna() | expected_capped.notna())
            pending["bound_before_registration"] = capped.notna() & capped.lt(pending.case_id.map(regmap))
            linked_case = pending.listing_observation_id.map(listing_index.case_id)
            linked_path = pending.listing_observation_id.map(listing_index.source_path)
            linked_stamp = _instant(pending.listing_observation_id.map(listing_index.observed_at))
            pending["journal_linkage_failure"] = (pending.case_id.ne(linked_case) | ~_present(linked_path)
                                                    | stamp.ne(linked_stamp) | ~pending.listing_observation_id.isin(listing_index.index))
            target = pending.case_id.map(endmap)
            pending["pending_on_or_after_endpoint"] = target.notna() & target.le(_local_days(stamp))
            for name in CONTEXT:
                pending[name] = pending.case_id.map(context[name])
            checks = ["invalid_timestamp", "after_evidence_freeze", "complete_day_mismatch", "capped_bound_mismatch",
                      "bound_before_registration", "journal_linkage_failure", "pending_on_or_after_endpoint"]
            for issue in checks:
                check(label, "accepted_pending_" + issue, (accepted_pending & pending[issue]).sum())
            add("evidence_pending_observations", pending,
                CONTEXT + ["listing_status", "accepted", "exclusion_reason", "successful_source_basis"], ["rows"] + checks,
                "Accepted listing-journal assumption; exact statuses, linked timestamps, previous complete Jakarta day and cap")
            latest = pending.loc[accepted_pending].groupby("case_id").capped_pending_day.max()
            pending_censor = outcomes.observation_basis.isin(["last_reasonably_pending_successful_listing_complete_day", "reviewed_pending_listing_complete_day"]) & censor
            expected_end = outcomes.case_id.map(latest)
            check(label, "pending_censor_not_last_accepted_bound", (pending_censor & outcomes.analysis_end_date.ne(expected_end)).sum())
        else:
            check(label, "pending_censor_without_evidence_rows", outcomes.observation_basis.isin(["last_reasonably_pending_successful_listing_complete_day", "reviewed_pending_listing_complete_day"]).sum())
        chunks.append(dict(chunk=label, cases=len(cases), seconds=round(time.monotonic() - start, 3),
                           chunk_receipt_sha256=sha256(chunk_receipt_path)))
        if len(chunks) % 50 == 0:
            print(f"Evidence audit: {len(chunks)} chunks, {sum(c['cases'] for c in chunks)} cases, {time.monotonic()-began:.1f} s", flush=True)

    output_hashes = {}
    for name, frames in parts.items():
        dims, measures, description = definitions[name]
        final = pd.concat(frames, ignore_index=True).groupby(dims, dropna=False, observed=True)[measures].sum().reset_index()
        target = numerical_output(cfg, name, final, description)
        output_hashes[target.name] = sha256(target)
    failures = pd.DataFrame(critical, columns=["chunk", "issue", "n"])
    if not failures.empty:
        failures = failures.groupby("issue", dropna=False)["n"].sum().reset_index()
    target = numerical_output(cfg, "evidence_critical_checks", failures,
        "Empty means no detected critical selected-row, endpoint, pending-bound or derived date-count contradiction")
    output_hashes[target.name] = sha256(target)
    total = sum(c["cases"] for c in chunks)
    if total != construction["case_count"]:
        raise ValueError("Evidence audit does not cover the accepted constructed case count")
    receipt = dict(
        status="failed_critical_checks" if critical else "passed", cases=total, chunks=len(chunks),
        elapsed_seconds=round(time.monotonic() - began, 3), finished_utc=datetime.now(timezone.utc).isoformat(),
        config_sha256=cfg["config_sha256"], snapshot_sha256=construction_identity["snapshot_sha256"],
        construction_receipt_sha256=sha256(construction_path), construction_code_hashes=construction_identity["code_hashes"],
        audit_code_sha256=sha256(Path(__file__)), parquet_only=True, database_reads=False, raw_bodies_read=False,
        model_fitting=False, critical_issue_count=sum(c["n"] for c in critical),
        appended_features_audited=[f for f in (REFUND_FEATURE, SETTING_FEATURE, "past_scheduled_hearing_row_count") if f in cfg["process_features"]],
        output_sha256=output_hashes, chunk_receipts=chunks,
        observation_assumptions=[
            "Retained written-date rows reconstruct earlier history; publication/revision timing is unverified.",
            "An accepted timestamped listing-journal pending state reasonably represents pending status; it may be stale.",
            "Independent per-listing HTTP/body authentication is not stored in this narrow journal projection.",
            "Previous complete Jakarta day bounds and the 14 October 2026 follow-up cap apply.",
            "Detail-only or decision-only explicit pending corroboration is unavailable in this projection and is not inferred from empty/available tabs.",
            "A successful aggregate audit does not certify missing outcomes, legal filing clocks, national coverage or independent censoring.",
        ],
    )
    write_json(artifact_path(out, 'evidence_audit_receipt.json'), receipt)
    if critical:
        raise RuntimeError("Critical evidence contradictions detected; inspect evidence_critical_checks.csv before fitting")
    return receipt

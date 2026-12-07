"""Daily-time guards for the selected retrospective prediction construction.

These helpers do not certify historical publication. A fixed successful later
source supplies dated records; an end-of-day origin includes its calendar day.
Unknown outcomes and incomplete source histories stay unknown. No epsilon is
added to zero-day events. Outcome resolution is deliberately agreement-only
unless a keyed adjudication receipt explicitly accepts a one-path candidate.

Pending status mappings are scientific input: no universal jurisdiction mapping
is inferred from a word occurring in an institution's current listing. The
institution level alone does not certify a filing's procedural level.
"""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
import json
import re
from typing import Any, Iterable, Mapping

import pandas as pd

JAKARTA = timezone(timedelta(hours=7))
UTC = timezone.utc
MODE = "retrospective_date_filtered_unverified"
STUDY_END = "2026-10-14"
KINDS = {
    "cost_transactions": "show_biaya_perkara",
    "history_events": "show_riwayat_perkara",
    "hearing_schedule": "show_jadwal_sidang",
    "judge_appointments": "show_penetapan",
    "first_hearing_settings": "show_penetapan",
    "decision_dates": "show_putusan",
}
FEATURES = (
    "all_ledger_income_idr_to_date", "all_ledger_outflow_idr_to_date",
    "all_ledger_transaction_count_to_date", "history_event_count_to_date",
    "past_scheduled_hearing_day_count", "earliest_day_recorded_judge_count",
    "all_ledger_refund_idr_to_date", "first_hearing_setting_delay_days", "past_scheduled_hearing_row_count",
)


def missing(value: Any) -> bool:
    if isinstance(value, str):
        return value == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False  # non-scalar containers are handled by their calling helper


def as_day(value: Any) -> date | None:
    """Parse date-only values strictly; timestamps require ``as_instant``."""
    if missing(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


def as_instant(value: Any) -> datetime | None:
    """A naive timestamp has unknown timezone and is never silently UTC."""
    if missing(value):
        return None
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return stamp.astimezone(UTC) if stamp.tzinfo is not None else None
    except (ValueError, TypeError):
        return None


def local_day(value: Any) -> date | None:
    stamp = as_instant(value)
    return stamp.astimezone(JAKARTA).date() if stamp else None


def end_of_day_boundary(registration: Any, origin_days: int) -> datetime:
    """B_s in Jakarta: midnight after elapsed day s; date s is included."""
    reg = as_day(registration)
    if not reg or origin_days < 0 or int(origin_days) != origin_days:
        raise ValueError("Valid registration and a nonnegative integer origin are required")
    return datetime.combine(reg + timedelta(days=int(origin_days) + 1), time(), JAKARTA)


def complete_day_bound(observed_at: Any, *, end_of_day_evidence: bool = False) -> date | None:
    day = local_day(observed_at)
    return day if day and end_of_day_evidence else day - timedelta(days=1) if day else None


def flags(value: Any) -> set[str]:
    if missing(value):
        return set()
    if isinstance(value, (list, tuple, set)):
        return set(map(str, value))
    try:
        parsed = json.loads(str(value))
        return set(map(str, parsed)) if isinstance(parsed, list) else {str(value)}
    except (ValueError, TypeError):
        return {str(value)}


def source_success(source: Mapping[str, Any], freeze: Any = None) -> bool:
    """Only authenticated, parsed bodies; empty/unparsed pages are not zeros."""
    stamp, cap = as_instant(source.get("observed_at")), as_instant(freeze)
    return bool(source.get("status") == "available"
                and source.get("origin") in {"archive", "audit_live"}
                and not missing(source.get("body_sha256")) and stamp
                and (cap is None or stamp <= cap))


def unique_row_identity(rows: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Remove repeat retrieval of one row_id, preserving genuine multiplicity.

    event_key is not a uniqueness key. Identical payloads with different row IDs
    are retained. Conflicting copies of a row ID fail instead of choosing one.
    """
    found: dict[str, dict] = {}
    result = []
    for item in rows:
        row = dict(item)
        rid = row.get("row_id")
        if missing(rid):
            raise ValueError("Event row_id is required for auditable source identity")
        if rid in found:
            if found[rid] != row:
                raise ValueError("Conflicting copies of the same event row_id")
            continue
        found[rid] = row
        result.append(row)
    return result


def select_source_version(sources: Iterable[Mapping[str, Any]], rows: Iterable[Mapping[str, Any]],
                          *, kind: str, evidence_freeze_utc: Any) -> tuple[dict | None, str]:
    """Choose one version independently of origins; tied different bodies quarantine.

    A version must contain rows of the requested table/concept. Unknown capture
    times remain unresolved because the evidence freeze cannot be verified.
    A later failed/empty page does not erase a previous usable version.
    """
    if not as_instant(evidence_freeze_utc):
        raise ValueError("An explicit timezone-aware evidence freeze is required")
    rows = list(rows)
    present = {r.get("source_id") for r in rows}
    eligible = [dict(s) for s in sources if s.get("kind") == kind
                and s.get("source_id") in present and source_success(s, evidence_freeze_utc)]
    if not eligible:
        return None, "no_successful_usable_source_under_freeze"
    newest = max(as_instant(s["observed_at"]) for s in eligible)
    tied = [s for s in eligible if as_instant(s["observed_at"]) == newest]
    if len({s["body_sha256"] for s in tied}) > 1:
        return None, "conflicting_bodies_at_latest_capture"
    # Same-body copies should also agree on the selected typed table. Parser
    # disagreement at equal rank is not resolved by arbitrary source-id order.
    if len(tied) > 1:
        ignore = {"row_id", "event_key", "source_id", "case_id", "observed_at"}
        signatures = {tuple(sorted(json.dumps({k: v for k, v in r.items() if k not in ignore}, sort_keys=True)
                                   for r in rows if r.get("source_id") == s["source_id"])) for s in tied}
        if len(signatures) > 1:
            return None, "conflicting_typed_content_at_latest_capture"
    chosen = min(tied, key=lambda s: str(s["source_id"]))
    return chosen, "latest_successful_usable_source"


def panel_status(rows: Iterable[Mapping[str, Any]]) -> tuple[int | None, str]:
    """Preserve the reviewed roster guard: seats, not people or active history."""
    rows = list(rows)
    roles = Counter(r.get("role") for r in rows)
    seats = [r.get("seat_ordinal") for r in rows if not missing(r.get("seat_ordinal"))]
    if len(seats) != len(set(seats)):
        return None, "ambiguous_repeated_seat_ordinal"
    if roles == Counter(single_judge=1):
        return 1, "single_judge"
    if roles.get("chair") == 1 and roles.get("member", 0) >= 2 and sum(roles.values()) == roles["member"] + 1:
        return len(rows), "panel_consistent_roles"
    return None, "missing_roster" if not rows else "inconsistent_or_partial_roster"


def reconstruct_features(registration: Any, origin_days: int, selected_rows: Mapping[str, list[dict]],
                         selected_sources: Mapping[str, Mapping | None], *, endpoint_date: Any = None) -> dict:
    """Nine selected summaries, with partial sums/counts kept as audit diagnostics.

    The endpoint guard is applied even to diagnostic calls. A case whose event
    occurred on/before s receives no process predictors. Invalid/undated rows in
    a retained source make its corresponding primary history unknown.
    """
    reg = as_day(registration)
    boundary = end_of_day_boundary(registration, origin_days).date()
    endpoint = as_day(endpoint_date)
    result = {name: None for name in FEATURES}
    if endpoint and endpoint < boundary:
        return dict(result, feature_quality="endpoint_on_or_before_origin", post_endpoint_features_blocked=True)
    quality = []
    for table, field in (("cost_transactions", "transaction_date"), ("history_events", "event_date"),
                         ("hearing_schedule", "scheduled_date"), ("judge_appointments", "appointment_date"),
                         ("first_hearing_settings", "setting_date")):
        source = selected_sources.get(table)
        all_rows = unique_row_identity(selected_rows.get(table, []))
        all_rows = [r for r in all_rows if source and r.get("source_id") == source.get("source_id")]
        day_errors = sum(as_day(r.get(field)) is None for r in all_rows)
        negative = sum(bool(as_day(r.get(field)) and as_day(r[field]) < reg) for r in all_rows)
        prior = [r for r in all_rows if as_day(r.get(field)) and reg <= as_day(r[field]) < boundary
                 and (not endpoint or as_day(r[field]) < endpoint)]
        result[table + "_source_id"] = source.get("source_id") if source else None
        result[table + "_source_observed_at"] = source.get("observed_at") if source else None
        result[table + "_selected_rows"] = len(all_rows)
        result[table + "_eligible_dated_rows"] = len(prior)
        result[table + "_undated_or_invalid_rows"] = day_errors
        result[table + "_before_registration_rows"] = negative
        result[table + "_future_dated_rows"] = sum(bool(as_day(r.get(field)) and as_day(r[field]) >= boundary) for r in all_rows)
        usable = bool(source and all_rows and not day_errors and not negative)
        if not usable:
            quality.append(table + ":" + ("unavailable" if not source else "incomplete_or_invalid_dates"))
        if table == "cost_transactions":
            result["partial_ledger_transaction_count"] = len(prior)
            for direction, feature, badflag in (
                ("income_idr", FEATURES[0], "income_amount_unparsed"),
                ("expense_idr", FEATURES[1], "expense_amount_unparsed"),
            ):
                bad = any(badflag in flags(r.get("quality_flags")) or
                          (not missing(r.get(direction)) and (not isinstance(r[direction], (int, float)) or r[direction] < 0))
                          for r in prior)
                # NULL in the opposite direction is normal; two NULL amounts
                # or a parser flag cannot be converted into a zero transaction.
                bad |= any(missing(r.get("income_idr")) and missing(r.get("expense_idr")) for r in prior)
                total = sum(r[direction] for r in prior if not missing(r.get(direction)))
                result["partial_" + feature] = total
                result[feature] = total if usable and not bad else None
                if bad:
                    quality.append(feature + ":unparsed_or_invalid_amount")
            result[FEATURES[2]] = len(prior) if usable else None
            refunds = [r for r in prior if r.get("transaction_type") == "refund"]
            refund_bad = any(missing(r.get("expense_idr")) or
                not isinstance(r.get("expense_idr"), (int, float)) or r["expense_idr"] < 0 or
                "expense_amount_unparsed" in flags(r.get("quality_flags")) for r in refunds)
            classified_types = {"refund", "deposit", "deposit_topup", "judgment_related_expense",
                                "mixed_transaction", "other_income", "procedural_expense"}
            unknown_type = any(r.get("transaction_type") not in classified_types for r in prior)
            result[FEATURES[6]] = sum(r["expense_idr"] for r in refunds) if usable and not refund_bad and not unknown_type else None
            if refund_bad or unknown_type:
                quality.append("refund:unknown_type_or_invalid_amount")
        elif table == "history_events":
            result[FEATURES[3]] = len(prior) if usable else None
        elif table == "hearing_schedule":
            result[FEATURES[4]] = len({r[field] for r in prior}) if usable else None
            result[FEATURES[8]] = len(prior) if usable else None
            result["scheduled_rows_are_completed_sessions"] = False
        elif table == "judge_appointments":
            earliest = min((r[field] for r in prior), default=None)
            roster = [r for r in prior if r[field] == earliest]
            count, status = panel_status(roster)
            result[FEATURES[5]] = count if usable else None
            result["earliest_roster_status"] = status if usable else "source_or_date_quality_unknown"
            result["earliest_roster_date"] = earliest
        else:
            # This is the administrative setting date, not the planned hearing
            # date. A future scheduled occurrence is never read for this X.
            earliest = min((as_day(r[field]) for r in prior), default=None)
            result[FEATURES[7]] = (earliest - reg).days if usable and earliest else None
    result.update(feature_quality=";".join(quality) or "complete_selected_dated_sources",
                  post_endpoint_features_blocked=False, temporal_mode=MODE)
    return result


def reconcile_endpoint(case: Mapping, decisions: Iterable[Mapping], sources: Iterable[Mapping],
                       *, study_end: Any = STUDY_END, adjudication: Mapping | None = None) -> tuple[dict, list[dict]]:
    """Resolve agreeing admissible target dates, preserving every candidate reason."""
    reg, cap = as_day(case.get("registration_date")), as_day(study_end)
    source_map = {s["source_id"]: s for s in sources}
    candidates = []
    for row in decisions:
        s = source_map.get(row.get("source_id"), {})
        d, obs = as_day(row.get("decision_date")), local_day(s.get("observed_at"))
        reasons = []
        if row.get("label") != "Tanggal Putusan": reasons.append("not_explicit_target_label")
        if row.get("eligible_date") != 1: reasons.append("stored_candidate_not_eligible")
        if not source_success(s): reasons.append("unsuccessful_or_unverified_decision_source")
        if s.get("kind") != "show_putusan": reasons.append("wrong_source_kind")
        if s.get("case_id") != case.get("case_id") or row.get("case_id") != case.get("case_id"): reasons.append("case_identity_mismatch")
        if not d: reasons.append("invalid_decision_date")
        if not reg or (d and d < reg): reasons.append("before_or_invalid_registration")
        if d and (not obs or d > obs): reasons.append("after_or_missing_source_observation")
        candidates.append(dict(case_id=case.get("case_id"), path="process", source_id=row.get("source_id"),
                               row_id=row.get("row_id"), label=row.get("label"), decision_date=row.get("decision_date"),
                               observed_at=s.get("observed_at"), admissible=not reasons, exclusion_reason=";".join(reasons),
                               quality_flags=row.get("quality_flags")))
    cw = as_day(case.get("judgment_date"))
    cwobs = local_day(case.get("detail_observed_utc"))
    cw_reasons = []
    if not cw: cw_reasons.append("missing_or_invalid_casewide_date")
    if case.get("event_observed") != 1: cw_reasons.append("casewide_not_guarded_event")
    if not reg or (cw and cw < reg): cw_reasons.append("before_or_invalid_registration")
    if cw and (not cwobs or cw > cwobs): cw_reasons.append("after_or_missing_detail_observation")
    if case.get("casewide_evidence_under_freeze") is False:
        cw_reasons.append("casewide_detail_after_evidence_freeze")
    if cw:
        candidates.append(dict(case_id=case.get("case_id"), path="casewide", source_id=None, row_id=None,
                               label="canonical judgment_date", decision_date=cw.isoformat(),
                               observed_at=case.get("detail_observed_utc"), admissible=not cw_reasons,
                               exclusion_reason=";".join(cw_reasons), quality_flags=case.get("terminal_quality_flags")))
    process_dates = {as_day(c["decision_date"]) for c in candidates if c["path"] == "process" and c["admissible"]}
    valid_cw = cw if not cw_reasons else None
    dates = process_dates | ({valid_cw} if valid_cw else set())
    agreement = bool(len(dates) == 1 and process_dates and valid_cw)
    status = "agreement" if agreement else "conflicting_admissible_dates" if len(dates) > 1 else "process_only_needs_adjudication" if process_dates else "casewide_only_needs_adjudication" if valid_cw else "no_admissible_endpoint"
    accepted = next(iter(dates)) if agreement else None
    receipt = None
    if adjudication and adjudication.get("accept") is True:
        chosen = as_day(adjudication.get("endpoint_date"))
        receipt = adjudication.get("evidence")
        if chosen not in dates or not receipt:
            raise ValueError("Endpoint adjudication requires a valid candidate date and evidence receipt")
        # Resolving multiple real/corrected dates requires the adjudicator's
        # explicit first-target conclusion, rather than an automatic min().
        if len(dates) > 1 and not adjudication.get("first_target_confirmed"):
            raise ValueError("Conflicting dates require explicit first-target adjudication")
        accepted, status = chosen, "adjudicated_endpoint"
    if case.get("event_status_conflict") == 1:
        accepted, status = None, "stored_event_pending_conflict_needs_adjudication"
    ascertainment = max((c["observed_at"] for c in candidates if c["admissible"] and as_day(c["decision_date"]) == accepted and c["observed_at"]), default=None)
    return dict(endpoint_date=accepted.isoformat() if accepted else None, endpoint_resolution=status,
                outcome_ascertainment_time=ascertainment, endpoint_adjudication_evidence=receipt,
                endpoint_candidate_distinct_dates=len(dates), endpoint_after_study_end=bool(accepted and accepted > cap)), candidates


def pending_evidence(case: Mapping, listings: Iterable[Mapping], *, rule: Mapping | None = None,
                     endpoint_date: Any = None, study_end: Any = STUDY_END) -> list[dict]:
    """Evaluate each accepted listing sighting; do not carry status to a later scrape.

    ``rule`` must give exact statuses, evidence, and filing_level_validated=True.
    Listing rows come from the accepted listing journal adapter, which stores no
    independent HTTP/body success fields. This linkage limitation is recorded.
    """
    reg, cap, event = as_day(case.get("registration_date")), as_day(study_end), as_day(endpoint_date)
    allowed = {" ".join(str(s).casefold().split()) for s in (rule or {}).get("statuses", [])}
    verified_rule = bool(rule and rule.get("evidence") and rule.get("filing_level_validated") is True)
    rows = []
    for item in listings:
        text = " ".join(str(item.get("listing_status") or "").casefold().split())
        stamp = as_instant(item.get("observed_at"))
        bound = complete_day_bound(item.get("observed_at"))
        reasons = []
        if not verified_rule: reasons.append("pending_mapping_or_filing_level_unvalidated")
        if text not in allowed: reasons.append("status_not_in_validated_pending_whitelist")
        if not stamp or missing(item.get("source_path")): reasons.append("missing_listing_timestamp_or_linkage")
        if case.get("listing_detail_registration_match") != 1:
            reasons.append("listing_detail_registration_linkage_unverified")
        if item.get("case_id") != case.get("case_id"): reasons.append("case_identity_mismatch")
        if not reg or not bound or bound < reg: reasons.append("no_complete_observed_day_after_registration")
        if event and stamp and event <= stamp.astimezone(JAKARTA).date(): reasons.append("pending_after_target_event")
        if case.get("event_status_conflict") == 1: reasons.append("stored_event_pending_conflict")
        if case.get("history_terminal_marker") == 1 or case.get("terminal_event_type") not in {None, "", "unknown", "unresolved", "pending", "none"}:
            reasons.append("contradictory_terminal_evidence")
        if re.search(r"putusan|putus|dicabut|gugur|minutasi|akta cerai|ikrar talak|eksekusi|banding|kasasi", str(case.get("listing_status") or ""), re.I):
            reasons.append("casewide_terminal_or_later_procedure_status")
        rows.append(dict(case_id=case.get("case_id"), listing_observation_id=item.get("listing_observation_id"),
                         observed_at=item.get("observed_at"), listing_status=item.get("listing_status"),
                         complete_day_bound=bound.isoformat() if bound else None,
                         capped_pending_day=min(bound, cap).isoformat() if bound else None,
                         accepted=not reasons, exclusion_reason=";".join(reasons),
                         mapping_evidence=(rule or {}).get("evidence"),
                         successful_source_basis="accepted_listing_journal_row; independent_HTTP_status_not_stored"))
    return rows

"""Full-freeze selected-feature dictionary, aggregated one saved chunk at a time.

This module never opens SQLite.  It consumes only the explicit typed extraction
and constructed Parquet caches.  Source identifiers are used for joins but never
serialized.  Retained source versions, the one selected source, and rows eligible
at a checkpoint have deliberately different denominators.
"""
from __future__ import annotations
from court_survival.runtime import artifact_path

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from court_survival.presentation.fields import HTML as BASE_HTML, definitions
from court_survival.data.cohort import assert_traffic_free
from court_survival.runtime import ROOT, write_json
from court_survival.features.temporal import FEATURES, as_day, as_instant


GROUPS = ("court_type", "court_name", "case_classification", "registration_month", "origin_days")
CONTEXT = ("case_id", "court_type", "court_name", "case_classification", "registration_month", "registration_date", "province", "branch", "court_class", "court_level")
TABLE_FIELDS = {
    "cost_transactions": ("transaction_date", "income_idr", "expense_idr", "ledger_stage", "transaction_type", "quality_flags", "observed_at"),
    "history_events": ("event_date", "event_type", "history_occurrence_status", "quality_flags", "observed_at"),
    "hearing_schedule": ("scheduled_date", "hearing_occurrence_status", "actual_date", "quality_flags", "observed_at"),
    "judge_appointments": ("appointment_date", "role", "seat_ordinal", "active_at_observation", "quality_flags", "observed_at"),
    "first_hearing_settings": ("setting_date", "quality_flags", "observed_at"),
    "decision_dates": ("decision_date", "decision_label", "eligible_date", "quality_flags", "observed_at"),
}
DATE_FIELDS = {"transaction_date", "event_date", "scheduled_date", "appointment_date", "decision_date", "actual_date", "setting_date"}
DATE_FOR = {"cost_transactions": "transaction_date", "history_events": "event_date", "hearing_schedule": "scheduled_date", "judge_appointments": "appointment_date", "first_hearing_settings": "setting_date"}
ALIASES = {"event_observed": "event", "residual_event_observed": "residual_event", "residual_duration_days": "residual_days", "earliest_roster_status": "panel_status"}
IDR_BINS = (0, 1, 10_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 100_000_000, 1_000_000_000, float("inf"))
COUNT_BINS = (0, 1, 2, 3, 4, 5, 10, 20, 50, 100, 500, 1000, float("inf"))
DAY_BINS = (0, 1, 7, 14, 30, 60, 90, 120, 180, 270, 365, float("inf"))


def _meta(name, meaning, unit="category", domain="retained source labels or unknown", source="", role="construction support", timing="", related=""):
    return dict(name=name, meaning=meaning, unit_type=unit, domain=domain, source=source,
                role=role, timing_derivation=timing, related=related)


def _definitions(cfg):
    result = {d["name"]: dict(d) for d in definitions()}
    if cfg.get('cohort_revision')=='reviewed_pending_2950_v6':
        result['earliest_day_recorded_judge_count']['display_name']='Recorded roster rows on earliest admitted appointment day'
        result['earliest_day_recorded_judge_count']['meaning']='Number of recorded roster rows on the earliest admitted appointment day; not a verified simultaneous panel size'
        result['earliest_day_recorded_judge_count']['timing_derivation']='Counts source rows passing the role guard, not independently identified people or verified simultaneous active panels. Parser ordinals identify row order. Captured active flags are not historical membership. Raw counts remain numeric for audit; model representation is declared separately in the configuration.'
    result["registration_date"]["domain"] = "valid calendar date; cohort window is defined in the frozen configuration"
    result["case_classification"]["domain"] = "recorded source labels after excluding road-traffic classifications containing the normalized phrase Lalu Lintas; missing remains unknown"
    result["origin_days"]["domain"] = "prespecified candidate elapsed days: " + ", ".join(map(str, cfg.get("origins_days", [30, 60])))
    result["panel_status"]["source"] = "constructed landmarks.earliest_roster_status"
    result["panel_status"]["domain"] = "single_judge, panel_consistent_roles, missing_roster, inconsistent_or_partial_roster, ambiguous_repeated_seat_ordinal or source_or_date_quality_unknown"
    result["transaction_date"]["related"] = "income_idr, expense_idr, ledger_stage"
    extras = [
        _meta("income_idr", "Recorded inflow on one typed ledger row", "IDR", "nonnegative rupiah or unknown; an opposite-direction NULL can be structural", "cost_transactions.income_idr", timing="Eligible dated income is summed once in the selected source. Refunds are not additional income.", related="expense_idr, ledger_stage, transaction_type"),
        _meta("expense_idr", "Recorded outflow on one typed ledger row", "IDR", "nonnegative rupiah or unknown; an opposite-direction NULL can be structural", "cost_transactions.expense_idr", timing="Eligible outflow includes refunds once; an absent amount is not automatically zero.", related="income_idr, ledger_stage, transaction_type"),
        _meta("ledger_stage", "Recorded accounting stage of a ledger row", source="cost_transactions.ledger_stage", timing="The selected feature sums all recorded stages; it is not limited to a first-instance accounting stage.", related="transaction_date, income_idr, expense_idr"),
        _meta("transaction_type", "Typed ledger transaction classification", source="cost_transactions.transaction_type", timing="Used to explain accounting content; not an additional predictor.", related="ledger_stage, expense_idr"),
        _meta("hearing_occurrence_status", "Parser-assigned occurrence classification on a hearing-tab row", source="hearing_schedule.occurrence_status", timing="The parser assigns scheduled_occurrence_unverified to schedule rows. This is not an independent court statement that a hearing did not occur or that the source lacks occurrence evidence. It is not a selected predictor.", related="scheduled_date, actual_date"),
        _meta("history_occurrence_status", "Recorded occurrence status on a history row", source="history_events.occurrence_status", timing="Administrative history can include plans and is not a count of completed sessions.", related="event_date, event_type"),
        _meta("actual_date", "Parser actual-date slot on a hearing-tab row", "ISO calendar date", "date or unknown", "hearing_schedule.actual_date", timing="The current parser leaves this slot empty; it does not classify the original time, agenda and adjournment text into verified occurrence. Nulls do not independently establish absence of court occurrence evidence. The selected predictor counts distinct recorded Tanggal Sidang dates through the checkpoint.", related="scheduled_date, hearing_occurrence_status"),
        _meta("event_type", "Typed classification of a history entry", source="history_events.event_type", timing="No participant names or event prose are retained in this dictionary.", related="event_date, history_occurrence_status"),
        _meta("role", "Recorded judge-seat role", source="judge_appointments.role", timing="The earliest eligible appointment-day group must be one single judge, or one chair with at least two members and no additional roles.", related="seat_ordinal, appointment_date, panel_status"),
        _meta("seat_ordinal", "Recorded judge-seat ordinal", "integer seat index", "source integer index or unknown; no assumed universal panel size", "judge_appointments.seat_ordinal", timing="Repeated nonmissing ordinals make an earliest-day group ambiguous. Seats are not unique people.", related="role, appointment_date"),
        _meta("active_at_observation", "Active-seat flag at collector observation", "binary / missing", "source flag or unknown", "judge_appointments.active_at_observation", timing="Never backdated to the prediction checkpoint and not a selected predictor.", related="appointment_date, observed_at"),
        _meta("earliest_roster_date", "Earliest eligible written appointment day", "ISO calendar date", "valid prior appointment day or unknown", "constructed landmarks.earliest_roster_date", "construction quality only", "The count uses the group on this day. A later complete group never replaces an earlier partial group.", "panel_status, earliest_day_recorded_judge_count"),
        _meta("endpoint_date", "First admissible reconciled recorded Tanggal Putusan", "ISO calendar date", "valid same-filing target date or unknown", "constructed outcomes.endpoint_date", "endpoint, never predictor", "Agreement-only reconciliation unless a documented keyed adjudication accepts a candidate; may lie after study end.", "judgment_date, decision_date, event"),
        _meta("decision_date", "Typed process endpoint candidate date", "ISO calendar date", "valid date or unknown", "decision_dates.decision_date", "endpoint candidate, never predictor", "All admissible endpoint source versions are reconciled; no single latest version can erase an earlier target.", "decision_label, eligible_date, endpoint_date"),
        _meta("decision_label", "Typed process decision-date field label", source="decision_dates.label", role="endpoint audit", timing="Only explicit Tanggal Putusan can identify this study's target.", related="decision_date, eligible_date"),
        _meta("eligible_date", "Stored endpoint-candidate eligibility flag", "binary / missing", "1, 0 or unknown", "decision_dates.eligible_date", "endpoint audit", "This stored flag is checked alongside source success, date and filing-identity guards.", "decision_date, decision_label"),
        _meta("analysis_end_date", "Observed event day or justified event-free bound", "ISO calendar date", "valid same-filing date or unknown", "constructed outcomes.analysis_end_date", "outcome, never predictor", "Missing target is not a censoring date. Pending follow-up uses accepted evidence and the previous complete Jakarta day.", "event, duration_days, observation_basis"),
        _meta("observation_basis", "Evidence basis for observed follow-up", source="constructed outcomes.observation_basis", role="outcome audit", timing="Separates admissible events, target after study end, justified pending follow-up and unresolved observations.", related="event, outcome_state"),
        _meta("outcome_eligible", "Resolved outcome under protocol guards", "binary", "true or false", "constructed outcomes.outcome_eligible", "eligibility/audit", "An outcome can be resolved while its filing-level population mapping remains unvalidated.", "model_eligible, exclusion_reason"),
        _meta("model_eligible", "Resolved outcome and validated filing clock", "binary", "true or false", "constructed outcomes.model_eligible", "eligibility/audit", "Applies the accepted court-type, filing-level and category rules, not a universal jurisdiction crosswalk.", "outcome_eligible, filing_clock_validated"),
        _meta("exclusion_reason", "Outcome exclusion guard reasons", source="constructed outcomes.exclusion_reason", role="eligibility/audit", timing="An empty value means no recorded outcome exclusion; model/population exclusions are separate.", related="outcome_state, model_eligible"),
        _meta("landmark_eligible", "Positive supported follow-up beyond the checkpoint", "binary", "true or false", "constructed landmarks_all.landmark_eligible", "eligibility/audit", "Excludes event/follow-up ending on or before the origin and origins at or beyond study end.", "origin_days, residual_days"),
        _meta("landmark_exclusion_reason", "Candidate checkpoint exclusion reasons", source="constructed landmarks_all.landmark_exclusion_reason", role="eligibility/audit", timing="Candidate-origin denominator differs from the eligible case-origin denominator.", related="landmark_eligible"),
        _meta("feature_quality", "Combined source/date/amount feature-quality guards", source="constructed landmarks.feature_quality", role="construction quality only", timing="Primary features remain unknown when required source dates or amounts are invalid; partial diagnostic sums are not silently substituted.", related="selected_process_features_observed"),
        _meta("selected_process_features_observed", "Number of captured process features observed before representation selection" if cfg.get('construction_process_features') else "Number of selected process features observed", "count", "integer 0–" + str(len(cfg.get("construction_process_features",cfg.get("process_features", FEATURES)))), "constructed landmarks.selected_process_features_observed", "coverage audit", "Unknown features are retained as missing under the prespecified model strategy. The captured-field count can include audit fields subsequently omitted from X.", "feature_quality"),
        _meta("residual_event", "Resolved event indicator after an eligible checkpoint", "binary / missing", "1=event; 0=justified censoring; missing=unknown", "constructed landmarks.residual_event_observed", "outcome, never predictor", "Used with residual follow-up; it is not a future covariate.", "residual_days, event"),
        _meta("source_selection_status", "Fixed source-version selection outcome", source="constructed source_manifest.selection_status", role="provenance / quality", timing="One source is selected per filing and process table under the evidence freeze, independently of origins. Failed, empty and conflicting versions do not imply zero history.", related="retained_source_versions, typed_content_versions"),
        _meta("retained_source_versions", "Source-status versions retained for this filing/table", "count", "nonnegative integer", "constructed source_manifest.retained_source_versions", "source-version audit", "Includes unsuccessful or unusable versions; not a count of independent cases.", "source_selection_status"),
        _meta("typed_content_versions", "Distinct retained typed-content signatures", "count", "nonnegative integer", "constructed source_manifest.typed_content_versions", "source-version audit", "Rows from different versions are never summed to create a feature.", "typed_content_changed"),
        _meta("typed_content_changed", "Retained typed content differs across versions", "binary", "true or false", "constructed source_manifest.typed_content_changed", "source-version audit", "Shows revisions under the freeze without proving when a row first became public.", "typed_content_versions, observed_at"),
        _meta("quality_flags", "Retained parser or source-quality flag sets", source="typed source rows or selected source manifest.quality_flags", role="construction quality only", timing="Flag sets are summarized as recorded; interpretation also uses date, amount and roster guards.", related="feature_quality, source_selection_status"),
        _meta("source_status", "Retained source availability state", source="source_status.status", role="provenance / quality", timing="Only successful authenticated, parsed and dated source evidence can support selected histories.", related="source_origin, observed_at"),
        _meta("source_origin", "Retained source acquisition route", source="source_status.origin", role="provenance / quality", timing="Accepted successful archived or audited live observations remain retrospective evidence.", related="source_status, observed_at"),
        _meta("source_kind", "Typed process-page source kind", source="source_status.kind or source_manifest.kind", role="provenance / quality", timing="Source-specific row populations are reported separately.", related="source_selection_status"),
    ]
    for table in DATE_FOR:
        for suffix, meaning in (("selected_rows", "Rows in the one selected source"), ("eligible_dated_rows", "Dated selected rows admitted through the checkpoint"), ("undated_or_invalid_rows", "Selected rows with missing or invalid written dates"), ("before_registration_rows", "Selected rows dated before this filing's registration"), ("future_dated_rows", "Selected rows dated after the checkpoint")):
            extras.append(_meta(table + "_" + suffix, meaning + ": " + table, "count", "nonnegative integer", "constructed landmarks." + table + "_" + suffix, "construction quality only", "Counts are per case-origin. A retained source's invalid or pre-registration date makes its corresponding complete feature unknown.", "feature_quality"))
    result.update({d["name"]: d for d in extras})
    selected = set(cfg.get("context_features", ["court_name", "case_classification"])) | set(cfg.get("process_features", FEATURES))
    if "past_scheduled_hearing_row_count" in selected:
        result["past_scheduled_hearing_row_count"] = _meta(
            "past_scheduled_hearing_row_count",
            "Count of recorded hearing-table entries through the prediction checkpoint",
            "count of recorded hearing-table entries",
            "nonnegative integer or unknown",
            "hearing_schedule rows and scheduled_date (Tanggal Sidang)",
            "process predictor (X)",
            "Count eligible rows from one fixed usable hearing-tab source, dated from registration through the end of the prediction day and before any known endpoint. Preserve multiple entries on the same written hearing day, including listed adjournments and postponements; do not combine source versions. This measures recorded entries, not actually held sessions. An unusable source or invalid required dates makes the complete count unknown. A usable source with valid required dates and no eligible prior rows gives an observed zero. The distinct-day predictor separately counts each admitted written hearing date once.",
            "past_scheduled_hearing_day_count, scheduled_date",
        )
        result["past_scheduled_hearing_row_count"]["display_name"] = "Recorded hearing entries to date"
        result["past_scheduled_hearing_day_count"]["related"] = "past_scheduled_hearing_row_count, history_event_count_to_date, scheduled_date"
        result["scheduled_date"]["related"] = "past_scheduled_hearing_day_count, past_scheduled_hearing_row_count"
        result["actual_date"]["timing_derivation"] = "The current parser leaves this slot empty; it does not classify the original time, agenda and adjournment text into verified occurrence. Nulls do not independently establish absence of court occurrence evidence. The two selected hearing predictors count admitted recorded entries and distinct recorded Tanggal Sidang dates through the checkpoint, rather than verified sessions held."
    # Filing-clock category codes stay in the private construction caches. The
    # user excluded this field from X and from the regenerated field explorer.
    if "case_number_category" not in selected:
        result.pop("case_number_category", None)
        result["case_classification"]["related"] = "court_type, court_name"
    for name, item in result.items():
        item["selected_predictor"] = name in selected
        if cfg.get('cohort_revision')=='reviewed_pending_2950_v6' and name in {'court_level','all_ledger_refund_idr_to_date'} and name not in selected:
            item['role']='cohort/construction audit metadata; excluded from revised model X'
            item['timing_derivation']+=' This field remains visible for audit and is omitted from the revised predictor specification.'
        if name in {"registration_month", "case_number_category"} and name not in selected:
            item["role"] = "technical cohort/calendar/filing-clock audit only; excluded from model X"
        item["coverage"] = {}
        item["examples"] = "Observed examples are aggregate histogram/category labels or extrema in each population; no individual filing or person is shown."
    return result


def _kind(meta):
    name, unit = meta["name"], meta["unit_type"]
    if name == "source_id":
        return "identifier"
    if "ISO calendar" in unit:
        return "date"
    if "timestamp" in unit:
        return "instant"
    if unit == "IDR":
        return "idr"
    if unit.startswith(("count", "calendar days", "integer", "positive integer")) or name in {"origin_days", "duration_days", "residual_days"}:
        return "days" if unit.startswith("calendar days") or name in {"origin_days", "duration_days", "residual_days"} else "count"
    return "category"


def _missing(s):
    return s.isna() | s.eq("").fillna(False)


def _label(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return json.dumps(list(value), default=str, ensure_ascii=False)
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)) or isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _number(value):
    value = value.item() if hasattr(value, "item") else value
    return int(value) if float(value).is_integer() else float(value)


class _Accumulator:
    """Exact counts/extrema with fixed bins; no individual observations stored."""
    def __init__(self, kind, all_categories=False):
        self.kind, self.n, self.missing, self.invalid = kind, 0, 0, 0
        self.all_categories = all_categories
        self.counts, self.minimum, self.maximum = Counter(), None, None
        self.zero, self.negative, self.nonintegral = 0, 0, 0

    def add(self, series):
        self.n += len(series)
        missing = _missing(series)
        self.missing += int(missing.sum())
        s = series[~missing]
        if self.kind == "identifier":
            return
        if self.kind in {"date", "instant"}:
            parser = as_day if self.kind == "date" else as_instant
            parsed = s.map(parser)
            self.invalid += int(parsed.isna().sum())
            valid = parsed.dropna()
            if len(valid):
                lo, hi = min(valid).isoformat(), max(valid).isoformat()
                self.minimum = min(self.minimum, lo) if self.minimum is not None else lo
                self.maximum = max(self.maximum, hi) if self.maximum is not None else hi
                self.counts.update(valid.map(lambda v: v.strftime("%Y-%m")).value_counts().to_dict())
        elif self.kind in {"idr", "count", "days"}:
            values = pd.to_numeric(s, errors="coerce")
            finite = values.notna() & np.isfinite(values.astype(float))
            self.invalid += int((~finite).sum())
            values = values[finite]
            if not len(values):
                return
            lo, hi = _number(values.min()), _number(values.max())
            self.minimum = min(self.minimum, lo) if self.minimum is not None else lo
            self.maximum = max(self.maximum, hi) if self.maximum is not None else hi
            self.zero += int(values.eq(0).sum())
            self.negative += int(values.lt(0).sum())
            self.nonintegral += int(values.mod(1).ne(0).sum())
            bins = IDR_BINS if self.kind == "idr" else DAY_BINS if self.kind == "days" else COUNT_BINS
            labels = np.searchsorted(bins, values.to_numpy(dtype=float), side="right") - 1
            self.counts.update({int(k): int(v) for k, v in pd.Series(labels).value_counts().items()})
        else:
            self.counts.update(s.map(_label).value_counts().to_dict())

    def finish(self):
        valid = self.n - self.missing - self.invalid
        result = dict(n=int(self.n), missing=int(self.missing), invalid=int(self.invalid), observed=int(valid),
                      missing_percent=round(100 * self.missing / self.n, 4) if self.n else None,
                      denominator="rows in this explicitly named population", bars=[])
        if self.kind == "identifier":
            result["values_suppressed"] = "Technical identifiers are used only for joins and are never embedded."
            return result
        if self.minimum is not None:
            result.update(min=self.minimum, max=self.maximum)
        if self.kind in {"idr", "count", "days"}:
            bins = IDR_BINS if self.kind == "idr" else DAY_BINS if self.kind == "days" else COUNT_BINS
            def label(i):
                if i < 0:
                    return "< 0"
                low, high = bins[i], bins[i + 1]
                if high == float("inf"):
                    return f"≥ {low:,}"
                return str(low) if high == low + 1 and not self.nonintegral else f"[{low:,}, {high:,})"
            result.update(zero_count=self.zero, negative_count=self.negative, nonintegral_count=self.nonintegral,
                          histogram_rule="Fixed left-closed, right-open bins; exact extrema, no approximate median.",
                          bars=[[label(i), int(self.counts[i])] for i in sorted(self.counts)])
        elif self.kind in {"date", "instant"}:
            result.update(histogram_rule="Calendar month; timestamps grouped in UTC; dates use their written calendar month.",
                          bars=[[k, int(v)] for k, v in sorted(self.counts.items())], distinct=None)
        elif self.all_categories:
            # Classification is a user-requested census of the observed labels,
            # including rare labels in every population/group. Never replace
            # the tail with a synthetic category or treat it as missing.
            categories = sorted(self.counts.items(), key=lambda item: (-item[1], item[0].casefold(), item[0]))
            result.update(distinct=len(self.counts), bars=[[k, int(v)] for k, v in categories],
                          category_display="all_observed",
                          histogram_rule="Every observed classification is shown, ordered by count then label; no top-N truncation or Other bucket. Missing values remain separate.")
        else:
            top = self.counts.most_common(12)
            other = sum(self.counts.values()) - sum(v for _, v in top)
            result.update(distinct=len(self.counts), bars=[[k, int(v)] for k, v in top], other_category_count=int(other),
                          histogram_rule="Twelve most frequent observed categories; residual count is explicit.")
            if other:
                result["bars"].append(["Other observed categories", int(other)])
        return result


class _Bank:
    def __init__(self, entries):
        self.entries, self.data = entries, {}

    def add(self, population, frame, fields, grain, group_origin=True):
        fields = list(dict.fromkeys(c for c in fields if c in frame and c in self.entries))
        if not fields:
            return
        target = self.data.setdefault(population, dict(grain=grain, fields={}))
        # Factorize context once, parse each field once, then aggregate entire
        # columns. There is no field × court DataFrame.loc/parsing loop.
        groups = [(None, np.zeros(len(frame), dtype=np.int64), ["All rows"])]
        for group in GROUPS:
            if group in frame and (group != "origin_days" or group_origin):
                labels = frame[group].map(lambda value: "(unknown)" if pd.isna(value) else _label(value))
                codes, unique = pd.factorize(labels, sort=False)
                groups.append((group, codes, [group + ": " + label for label in unique]))
        for field in fields:
            stats = target["fields"].setdefault(field, {})
            kind = _kind(self.entries[field])
            series = frame[field].reset_index(drop=True)
            missing = _missing(series).to_numpy(dtype=bool)
            invalid = np.zeros(len(frame), dtype=bool)
            minimum_values, bins = None, None
            zero = negative = nonintegral = np.zeros(len(frame), dtype=bool)
            if kind in {"date", "instant"}:
                parsed = series.map(as_day if kind == "date" else as_instant)
                valid = (~missing) & parsed.notna().to_numpy()
                invalid = (~missing) & ~valid
                minimum_values = parsed.map(lambda v: v.isoformat() if v is not None and not pd.isna(v) else None).to_numpy()
                bins = parsed.map(lambda v: v.strftime("%Y-%m") if v is not None and not pd.isna(v) else None).to_numpy()
            elif kind in {"idr", "count", "days"}:
                numeric = pd.to_numeric(series.where(~missing), errors="coerce")
                values = numeric.to_numpy(dtype=float, na_value=np.nan)
                valid = (~missing) & np.isfinite(values)
                invalid = (~missing) & ~valid
                minimum_values = numeric.to_numpy()
                bounds = IDR_BINS if kind == "idr" else DAY_BINS if kind == "days" else COUNT_BINS
                bins = np.searchsorted(bounds, values, side="right") - 1
                zero, negative, nonintegral = valid & (values == 0), valid & (values < 0), valid & (values % 1 != 0)
            else:
                valid = ~missing
                if kind != "identifier":
                    bins = series.map(lambda v: _label(v) if not pd.isna(v) else None).to_numpy() if not series.map(lambda v: isinstance(v, (list, tuple, np.ndarray))).any() else np.array([None if m else _label(v) for v, m in zip(series, missing)], dtype=object)
            extrema_values = minimum_values[valid] if minimum_values is not None else None
            ordered_dates = None
            if kind in {"date", "instant"} and valid.any():
                # ISO strings sort chronologically here (all instants are UTC).
                # Integer ranks enable fast C-level grouped extrema, avoiding
                # pandas' Python fallback once per court/date subgroup.
                extrema_values, ordered_dates = pd.factorize(extrema_values, sort=True)
            for dimension, codes, labels in groups:
                if dimension == field:
                    continue
                length = len(labels)
                if not length:
                    continue
                total = np.bincount(codes, minlength=length)
                missed = np.bincount(codes[missing], minlength=length)
                bad = np.bincount(codes[invalid], minlength=length)
                zeros = np.bincount(codes[zero], minlength=length)
                negatives = np.bincount(codes[negative], minlength=length)
                fractions = np.bincount(codes[nonintegral], minlength=length)
                accumulators = []
                for i, label in enumerate(labels):
                    acc = stats.setdefault(label, _Accumulator(kind, all_categories=field == "case_classification"))
                    acc.n += int(total[i]); acc.missing += int(missed[i]); acc.invalid += int(bad[i])
                    acc.zero += int(zeros[i]); acc.negative += int(negatives[i]); acc.nonintegral += int(fractions[i])
                    accumulators.append(acc)
                if minimum_values is not None and valid.any():
                    extrema = pd.Series(extrema_values).groupby(codes[valid], sort=False).agg(["min", "max"])
                    for code, low, high in extrema.itertuples(name=None):
                        acc = accumulators[int(code)]
                        if ordered_dates is not None: low, high = ordered_dates[int(low)], ordered_dates[int(high)]
                        if kind in {"idr", "count", "days"}: low, high = _number(low), _number(high)
                        acc.minimum = min(acc.minimum, low) if acc.minimum is not None else low
                        acc.maximum = max(acc.maximum, high) if acc.maximum is not None else high
                if bins is not None and valid.any():
                    counts = pd.DataFrame({"group": codes[valid], "bin": bins[valid]}).groupby(["group", "bin"], sort=False).size()
                    for (code, label), count in counts.items():
                        accumulators[int(code)].counts[label] += int(count)

    def finish(self):
        for population, info in self.data.items():
            for field, groups in info["fields"].items():
                self.entries[field]["coverage"][population] = dict(grain=info["grain"], groups={name: acc.finish() for name, acc in groups.items()})


def _read(path, columns, manifest):
    if not path.exists():
        raise FileNotFoundError(f"Required full-freeze typed cache is missing: {path}")
    names = pq.ParquetFile(path).schema_arrow.names
    available = list(dict.fromkeys(c for c in columns if c in names))
    stat = path.stat()
    manifest.append(dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, columns_read=available))
    return pd.read_parquet(path, columns=available)


def _context(frame, cases):
    add = [c for c in CONTEXT if c in cases and c not in frame]
    if add:
        frame = frame.merge(cases[["case_id"] + add], on="case_id", how="left", validate="many_to_one")
    return frame


def _assert_study_rows(frame, cases, chunk, population):
    """Refuse stale pre-exclusion caches instead of reporting their raw counts."""
    if "case_id" not in frame or frame["case_id"].isna().any() or not frame["case_id"].isin(cases["case_id"]).all():
        raise ValueError(f"{population} contains rows outside the filtered study filings in chunk {chunk}")


def _assert_no_traffic_classification(cases):
    """The revised study excludes this recorded classification, not a code proxy."""
    if "case_classification" not in cases:
        raise ValueError("Filtered study filings require the recorded case_classification")
    assert_traffic_free(cases)


def _renamed(frame, table=None):
    names = dict(ALIASES)
    if table in {"history_events", "hearing_schedule"}:
        names["occurrence_status"] = "history_occurrence_status" if table == "history_events" else "hearing_occurrence_status"
    if table == "decision_dates":
        names["label"] = "decision_label"
    # Stage-3 caches can retain both the original constructor spelling and an
    # analysis alias. Keep the already materialized alias, avoiding duplicate
    # columns (notably event, residual_days and panel_status).
    frame = frame.rename(columns={old: new for old, new in names.items() if new not in frame})
    for field in ("exclusion_reason", "landmark_exclusion_reason"):
        if field in frame:
            frame[field] = frame[field].replace("", "(no recorded exclusion)")
    return frame


def build_full_dictionary(run_dir, cfg):
    """Build dictionary.json/md/explorer.html and stats_manifest.json.

    ``run_dir/extract/<chunk>`` and ``constructed/<chunk>`` must be complete.
    Returns the dictionary directory. Memory is bounded by one typed chunk and
    exact aggregate category counters; no full raw table is concatenated.
    """
    run_dir = Path(run_dir).resolve()
    if not as_instant(cfg.get("evidence_freeze_utc")):
        raise ValueError("The full-freeze dictionary requires the accepted timezone-aware evidence freeze")
    receipt_path = artifact_path(run_dir, 'construction_receipt.json')
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else None
    if receipt and receipt.get("status") != "passed":
        raise ValueError("Full-freeze dictionary requires a passed complete construction receipt")
    extension_path = Path(cfg.get("extension_receipt", artifact_path(run_dir, 'extension_receipt.json')))
    if not extension_path.is_absolute(): extension_path = ROOT / extension_path
    extension = json.loads(extension_path.read_text(encoding="utf-8")) if extension_path.exists() else None
    expanded = "first_hearing_setting_delay_days" in cfg.get("process_features", [])
    if expanded and (not extension or extension.get("status") != "passed"):
        raise ValueError("Expanded predictor dictionary requires the passed current construction receipt; old predictor caches are insufficient")
    for field in ("context_features", "process_features"):
        if expanded and field in extension and extension[field] != cfg[field]:
            raise ValueError("Expanded predictor extension/configuration mismatch: " + field)
    output = artifact_path(run_dir, 'dictionary')
    chunks = sorted(p.parent for p in (artifact_path(run_dir, 'constructed')).glob("*/outcomes.parquet"))
    if not chunks:
        raise FileNotFoundError(f"No constructed full-freeze chunks under {artifact_path(run_dir, 'constructed')}")
    extract_names = {p.parent.name for p in (artifact_path(run_dir, 'extract')).glob("*/cases_clean.parquet")}
    if {p.name for p in chunks} != extract_names:
        raise ValueError("Constructed and extracted chunk names differ; do not describe an incomplete freeze")
    entries, inputs, chunk_counts = _definitions(cfg), [], []
    bank = _Bank(entries)
    totals = Counter()
    case_fields = list(dict.fromkeys(["court_name", "case_classification", "registration_month", "registration_date", "judgment_date", "court_type", "court_level", "court_class", "province", "branch"] + cfg.get("context_features", [])))
    outcome_fields = ["endpoint_date", "analysis_end_date", "duration_days", "event", "outcome_state", "observation_basis", "outcome_eligible", "model_eligible", "exclusion_reason"]
    quality_fields = ["panel_status", "earliest_roster_date", "feature_quality", "selected_process_features_observed"] + [n for n in entries if any(n.startswith(t + "_") for t in DATE_FOR)]
    feature_fields = list(cfg.get("context_features", ["court_name", "case_classification"])) + list(cfg.get("process_features", FEATURES))
    for constructed in chunks:
        chunk, raw = constructed.name, artifact_path(run_dir, 'extract') / constructed.name
        counts = dict(chunk=chunk)
        cases = _read(raw / "cases_clean.parquet", list(CONTEXT) + case_fields, inputs)
        cases = cases.loc[:, ~cases.columns.duplicated()]
        if cases.case_id.duplicated().any():
            raise ValueError("Nonunique filing identity in chunk " + chunk)
        _assert_no_traffic_classification(cases)
        outcomes = _renamed(_read(constructed / "outcomes.parquet", ["case_id"] + list(CONTEXT)[1:] + ["event_observed"] + outcome_fields, inputs))
        if outcomes.case_id.duplicated().any() or set(outcomes.case_id) != set(cases.case_id):
            raise ValueError("Outcome/filing identity mismatch in chunk " + chunk)
        outcomes = _context(outcomes, cases)
        if "outcome_state" not in outcomes:
            state = pd.Series("unresolved", index=outcomes.index, dtype="object")
            state.loc[outcomes["outcome_eligible"].fillna(False) & outcomes["event"].eq(1).fillna(False)] = "observed_target_event"
            state.loc[outcomes["outcome_eligible"].fillna(False) & outcomes["event"].eq(0).fillna(False)] = "justified_censored"
            outcomes["outcome_state"] = state
        bank.add("All study filings — recorded context", cases, case_fields, "one study filing after the traffic exclusion", False)
        bank.add("All study filings — resolved and unresolved outcomes", outcomes, outcome_fields, "one study filing after the traffic exclusion", False)
        counts["filings"] = len(cases)
        totals["filings"] += len(cases)
        totals["outcome_eligible_filings"] += int(outcomes.get("outcome_eligible", pd.Series(dtype=bool)).fillna(False).sum())
        totals["model_eligible_filings"] += int(outcomes.get("model_eligible", pd.Series(dtype=bool)).fillna(False).sum())
        all_columns = ["case_id"] + list(CONTEXT)[1:] + feature_fields + outcome_fields + quality_fields + list(ALIASES) + ["origin_days", "origin_day", "landmark_eligible", "landmark_exclusion_reason", "endpoint_date"]
        all_columns = list(dict.fromkeys(all_columns))
        candidates = _renamed(_read(constructed / "landmarks_all.parquet", all_columns, inputs))
        _assert_study_rows(candidates, cases, chunk, "Candidate case-origins")
        candidates = _context(candidates, cases)
        bank.add("All candidate case-origins — eligibility audit", candidates, ["origin_days", "landmark_eligible", "landmark_exclusion_reason"], "one candidate filing/checkpoint")
        eligible = _renamed(_read(constructed / "landmarks.parquet", all_columns, inputs))
        _assert_study_rows(eligible, cases, chunk, "Eligible case-origins")
        eligible = _context(eligible, cases)
        missing_features = [name for name in feature_fields if name not in eligible]
        if missing_features:
            raise ValueError("Selected features missing from constructed full-freeze cache: " + ", ".join(missing_features))
        if "landmark_eligible" in eligible and not eligible["landmark_eligible"].fillna(False).all():
            raise ValueError("Ineligible rows found in the eligible landmark cache: " + chunk)
        if eligible.duplicated(["case_id", "origin_days"]).any():
            raise ValueError("Repeated eligible case-origin in chunk " + chunk)
        bank.add("Eligible case-origins — actual selected features", eligible, feature_fields + quality_fields + ["origin_days", "residual_days", "residual_event"], "one eligible filing/checkpoint")
        counts.update(candidate_origins=len(candidates), eligible_origins=len(eligible), eligible_filings=int(eligible.case_id.nunique()))
        totals["candidate_origins"] += len(candidates)
        totals["eligible_origins"] += len(eligible)
        totals["eligible_filings"] += int(eligible.case_id.nunique())
        manifest_fields = ["source_id", "observed_at", "selection_status", "retained_source_versions", "typed_content_versions", "typed_content_changed", "quality_flags", "kind"]
        sources = _read(constructed / "source_manifest.parquet", ["case_id", "table"] + manifest_fields, inputs)
        _assert_study_rows(sources, cases, chunk, "Fixed source choices")
        if sources.duplicated(["case_id", "table"]).any():
            raise ValueError("Repeated fixed source-manifest choice in chunk " + chunk)
        if expanded and int(sources["table"].eq("first_hearing_settings").sum()) != len(cases):
            raise ValueError("Expanded source manifest lacks one first-setting source choice per filing: " + chunk)
        counts["source_choices"] = len(sources)
        source_context = _context(sources, cases).rename(columns={"selection_status": "source_selection_status", "kind": "source_kind"})
        source_meta = ["source_id", "observed_at", "source_selection_status", "retained_source_versions", "typed_content_versions", "typed_content_changed", "quality_flags", "source_kind"]
        bank.add("Fixed source choices — all process tables", source_context, source_meta, "one filing/process-table choice", False)
        for table, rows in source_context.groupby("table", sort=False):
            bank.add(f"Fixed source choices — {table}", rows, source_meta, "one filing/process-table choice", False)
        status = _read(raw / "source_status.parquet", ["case_id", "source_id", "observed_at", "status", "origin", "kind", "quality_flags"], inputs)
        _assert_study_rows(status, cases, chunk, "Retained source-status versions")
        status = _context(status, cases).rename(columns={"status": "source_status", "origin": "source_origin", "kind": "source_kind"})
        bank.add("All retained source-status versions", status, ["source_id", "observed_at", "source_status", "source_origin", "source_kind", "quality_flags"], "one retained source-status version", False)
        counts["retained_source_status_rows"] = len(status)
        for table, fields in TABLE_FIELDS.items():
            if table == "first_hearing_settings" and not expanded and not (raw / (table + ".parquet")).exists():
                continue
            read_fields = ["case_id", "source_id"] + ["occurrence_status" if f.endswith("_occurrence_status") else "label" if f == "decision_label" else f for f in fields]
            rows = _renamed(_read(raw / (table + ".parquet"), read_fields, inputs), table)
            _assert_study_rows(rows, cases, chunk, "Retained typed rows: " + table)
            rows = _context(rows, cases)
            bank.add(f"All retained typed rows — {table}", rows, fields, "one typed row in a retained source version", False)
            counts[table + "_retained_rows"] = len(rows)
            if table == "decision_dates":
                continue  # endpoints use all admissible versions, not a latest page
            choice = sources.loc[sources["table"].eq(table), ["case_id", "source_id"]].dropna(subset=["source_id"])
            selected = rows.merge(choice, on=["case_id", "source_id"], how="inner", validate="many_to_one")
            bank.add(f"Selected source typed rows — {table}", selected, fields, "one typed row in the fixed selected source", False)
            counts[table + "_selected_rows"] = len(selected)
            if len(selected) and len(eligible):
                # Expansion is limited to this chunk and at most the prespecified
                # checkpoint count. Counts are row-origins, not independent rows.
                origin_fields = ["case_id", "origin_days", "origin_day", "endpoint_date"]
                relevant = [f for f in origin_fields if f in eligible]
                dated = selected.merge(eligible[relevant], on="case_id", how="inner", validate="many_to_many", suffixes=("", "_origin"))
                day = dated[DATE_FOR[table]].map(as_day)
                reg = dated["registration_date"].map(as_day)
                origin = dated["origin_day"].map(as_day) if "origin_day" in dated else pd.Series([None] * len(dated))
                endpoint = dated["endpoint_date"].map(as_day) if "endpoint_date" in dated else pd.Series([None] * len(dated))
                keep = pd.Series([d is not None and r is not None and o is not None and r <= d <= o and (e is None or d < e) for d, r, o, e in zip(day, reg, origin, endpoint)], index=dated.index)
                prior = dated.loc[keep]
                bank.add(f"Selected dated rows through eligible origins — {table}", prior, fields, "one selected written-date row/eligible checkpoint")
                counts[table + "_eligible_dated_row_origins"] = len(prior)
        chunk_counts.append(counts)
    if cfg.get("expected_case_count") is not None and totals["filings"] != cfg["expected_case_count"]:
        raise ValueError("Dictionary filing count differs from the accepted full-freeze count")
    if receipt and (receipt.get("case_count") != totals["filings"] or len(receipt.get("chunks", [])) != len(chunks)):
        raise ValueError("Dictionary chunks/count differ from the passed construction receipt")
    bank.finish()
    # Group values are descriptive marginals. No case identity, participant or
    # prose example enters this JSON, Markdown or standalone browser document.
    payload = dict(schema_version=1, stage=3, label="FULL ACCEPTED FREEZE — non-traffic study cohort", mode=cfg.get("mode", "final"),
                   historical_pilot_statistics_used=False, construction=cfg.get("construction"),
                   historical_publication_verified=False, evidence_freeze_utc=cfg.get("evidence_freeze_utc"), study_end=cfg.get("study_end"),
                   case_count=totals["filings"], landmark_rows=totals["eligible_origins"], counts=dict(totals),
                   selected_predictors=feature_fields, entries=entries,
                   cohort_exclusions=cfg.get("cohort_exclusions"),
                   scope_revision=cfg.get("cohort_scope_revision", cfg.get("predictor_scope_revision", cfg.get("scope_revision"))), extension_receipt=str(extension_path) if extension else None,
                   observation_notes=["All filing, source-row and case-origin distributions describe the study cohort after excluding road-traffic classifications containing the normalized phrase Lalu Lintas, including Perkara Lalu-Lintas; excluded filings do not enter retained-source denominators.",
                                      "Case-classification distributions include every observed label in the selected population/group. Search changes only the display; there is no top-N truncation or Other bucket. Missing values remain separate.",
                                      "Written process dates are reconstructed under the accepted retrospective freeze; source capture is not first publication.",
                                      "Only eligible case-origins describe model features. Raw typed-row counts can repeat filings and retained source versions.",
                                      "All retained typed rows, fixed-source rows and checkpoint-admitted row-origins have separate denominators.",
                                      "Dated row-origin distributions are construction diagnostics. A different invalid or undated row in the selected source can still make the complete primary feature unknown.",
                                      "A valid usable source with no eligible prior row can yield an observed zero. Missing/unusable or incomplete required source evidence stays unknown.",
                                      "Ledger amount NULLs can be structural in the opposite direction; both amounts unknown, invalid amounts and parser flags prevent complete primary totals.",
                                      "Chunk identities and frozen cache provenance inherit the run's extraction and construction receipts; this dictionary does not repeat a database integrity scan.",
                                      "All figures are unweighted descriptions of this accepted freeze, not national population estimates or causal court rankings."])
    output.mkdir(parents=True, exist_ok=True)
    write_json(artifact_path(output, 'dictionary.json'), payload)
    md = ["# Selected-feature dictionary: full accepted freeze", "", payload["label"], "", *payload["observation_notes"], "",
          f"Study filings after the road-traffic exclusion: {totals['filings']:,}; candidate case-origins: {totals['candidate_origins']:,}; eligible case-origins: {totals['eligible_origins']:,}.", "",
          "Conceptual domains are definitions. Observed distributions below are computed from saved full-freeze typed chunks. Exact medians are deliberately omitted; extrema and counts are exact. Interactive group coverage is available in [explorer.html](explorer.html).", ""]
    for name, item in entries.items():
        md += [f"## {name}", "", item["meaning"], "", f"- Model role: {item['role']}; selected predictor: {item['selected_predictor']}.",
               f"- Type/unit: {item['unit_type']}. Conceptual domain: {item['domain']}.", f"- Source: `{item['source']}`.",
               f"- Timing and construction: {item['timing_derivation']}", f"- Related fields: {item['related']}."]
        for population, coverage in item["coverage"].items():
            summary = coverage["groups"].get("All rows", {})
            md.append(f"- Observed {population} ({coverage['grain']}): `{json.dumps(summary, ensure_ascii=False)}`")
        if not item["coverage"]:
            md.append("- No observed distribution is embedded for this technical/conceptual field; no values were invented.")
        md.append("")
    (output / "dictionary.md").write_text("\n".join(md), encoding="utf-8")
    packed = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    artifact_path(run_dir,"dictionary/explorer.html").write_text(_html().replace("__DATA__", packed), encoding="utf-8")
    stats_manifest = dict(schema_version=1, stage=3, code_sha256={name: hashlib.sha256((ROOT/'code/court_survival'/name).read_bytes()).hexdigest() for name in ("presentation/dictionary.py","presentation/fields.py")}, generated_utc=datetime.now(timezone.utc).isoformat(),
                          scope="All saved full-freeze chunks; selected variables and necessary construction support only", database_opened=False,
                          aggregation="Incremental chunk-wise exact counts/extrema; fixed numeric bins; exact category counters; every observed case classification shown; monthly dates; no approximate median",
                          cohort_exclusions=cfg.get("cohort_exclusions"), traffic_classification_guard_passed=True,
                          provenance= {k: cfg.get(k) for k in ("config_sha256", "snapshot_sha256", "evidence_freeze_utc", "study_end", "construction", "run_scope", "database")},
                          construction_receipt_sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest() if receipt else None,
                          extension_receipt_sha256=hashlib.sha256(extension_path.read_bytes()).hexdigest() if extension else None,
                          chunk_count=len(chunks), totals=dict(totals), chunks=chunk_counts, projected_inputs=inputs,
                          outputs={p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (artifact_path(output, 'dictionary.json'), output / "dictionary.md", artifact_path(run_dir,"dictionary/explorer.html"))})
    write_json(artifact_path(output, 'stats_manifest.json'), stats_manifest)
    return output


def _html():
    # Reuse the reviewed offline dictionary styles, with stage-3-specific scope,
    # populations and a rendering path that does not invent a numeric median.
    prefix = BASE_HTML.split("<header>", 1)[0] + "<style>.bar{grid-template-columns:minmax(0,220px) minmax(35px,1fr) max-content}.bar span:first-child{overflow-wrap:anywhere}.bar span:last-child{white-space:nowrap;text-align:right}.category-controls{display:flex;align-items:end;gap:14px;flex-wrap:wrap;margin:18px 0 8px}.category-controls label{flex:1 1 240px}.category-controls button{font:inherit;padding:10px;border:1px solid #8da99c;border-radius:6px;background:#f4f1e9;color:#18332e;cursor:pointer}.category-bars{max-height:36rem;overflow-y:auto;padding:0 12px;border:1px solid #cdd9d0;border-radius:6px;scrollbar-gutter:stable}.category-bars:focus-visible{outline:3px solid #b66a37;outline-offset:3px}.category-bars:empty{display:none}.category-status{margin:8px 0;font-size:14px}@media(max-width:650px){.bar{grid-template-columns:minmax(0,95px) minmax(35px,1fr) max-content;gap:8px}.category-bars{padding:0 6px}.category-controls label{min-width:0}}</style>"
    return prefix + r'''<header><div class="small" style="color:#dcebe3">2026 SIPP · Stage 3 · full accepted freeze</div><h1>What does each selected variable mean?</h1><p>Explore the actual selected features, their dated construction evidence and outcome fields. Conceptual domains and measured observations are shown separately. Written histories remain retrospective reconstructions under the accepted evidence freeze.</p></header>
<main><p id="scope" class="warning"></p><div class="controls"><label>Search feature or meaning<input id="search" type="search" placeholder="Try ledger, schedule, judge…"></label><label>Feature<select id="feature"></select></label><label>Observation population<select id="population"></select></label><label>Coverage group<select id="group"></select></label></div><section id="content" aria-live="polite"></section><p class="small">Only aggregate observations are embedded. No case identities or participant details are included. Unknown is not zero. Road-traffic classifications containing Lalu Lintas are excluded from the study, including retained-source counts. Recorded hearing days include listed adjournments and are not independently verified sessions held; judge seats are not a historical active roster.</p></main>
<script>const DATA=__DATA__;const byId=id=>document.getElementById(id);const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const all=Object.values(DATA.entries),fmt=x=>typeof x==='number'?x.toLocaleString():String(x);byId('scope').textContent=`${DATA.label}. ${DATA.case_count.toLocaleString()} study filings after the road-traffic exclusion; ${DATA.landmark_rows.toLocaleString()} eligible case-origins. Evidence freeze ${DATA.evidence_freeze_utc}; study end ${DATA.study_end}. Repeated origins and retained source versions are separate observation grains.`;
function setOptions(id,items,old){byId(id).innerHTML=items.map(x=>`<option value="${esc(x)}">${esc(id==='feature'?(DATA.entries[x]?.display_name||x):x)}</option>`).join('');if(items.includes(old))byId(id).value=old}
function options(){const q=byId('search').value.toLowerCase(),old=byId('feature').value;setOptions('feature',all.filter(x=>JSON.stringify([x.name,x.display_name,x.meaning,x.role,x.source]).toLowerCase().includes(q)).map(x=>x.name),old);populations()}
function populations(){const d=DATA.entries[byId('feature').value],old=byId('population').value;setOptions('population',d?Object.keys(d.coverage):[],old);groups()}
function groups(){const d=DATA.entries[byId('feature').value],p=d?.coverage[byId('population').value],old=byId('group').value;setOptions('group',p?Object.keys(p.groups):[],old);render()}
function barsHtml(bars,max){return bars.map(([k,n])=>`<div class="bar" role="listitem"><span>${esc(k)}</span><div class="track" aria-hidden="true"><div class="fill" style="width:${100*n/max}%"></div></div><span>${fmt(n)}</span></div>`).join('')}
function categoryFilter(){const d=DATA.entries[byId('feature').value],s=d?.coverage[byId('population').value]?.groups[byId('group').value];if(!s||!byId('category-search'))return;const q=byId('category-search').value.trim().toLocaleLowerCase(),bars=s.bars.filter(([label])=>label.toLocaleLowerCase().includes(q)),max=s.bars.reduce((m,x)=>Math.max(m,x[1]),1);byId('category-bars').innerHTML=barsHtml(bars,max);byId('category-status').textContent=`Showing ${fmt(bars.length)} of ${fmt(s.bars.length)} observed classifications; ${fmt(bars.reduce((n,x)=>n+x[1],0))} matching observed rows. ${q?'Search filters the display only; clear it to show every classification.':'Every observed classification is available below; scroll to see the complete list.'}`;byId('category-empty').hidden=bars.length>0}
function render(){
const d=DATA.entries[byId('feature').value];if(!d){byId('content').innerHTML='<p class="empty">No field matches this search.</p>';return}
const p=d.coverage[byId('population').value],s=p?.groups[byId('group').value];let chart='No measured distribution is embedded for this conceptual or technical field. No coverage was invented.';
if(s){
const max=s.bars.reduce((m,x)=>Math.max(m,x[1]),1),complete=d.name==='case_classification';
chart=`<p><b>${fmt(s.n)}</b> denominator rows · <b>${fmt(s.observed)}</b> observed · <b>${fmt(s.missing)}</b> missing (${s.missing_percent??0}%) · <b>${fmt(s.invalid)}</b> invalid nonmissing values</p>`+(s.distinct!=null?`<p>${fmt(s.distinct)} distinct observed categories.</p>`:'')+(s.min!==undefined?`<p>Exact observed minimum <b>${esc(fmt(s.min))}</b>; maximum <b>${esc(fmt(s.max))}</b>.</p>`:'')+(s.zero_count!==undefined?`<p>${fmt(s.zero_count)} observed zeros; ${fmt(s.negative_count)} negative values; ${fmt(s.nonintegral_count)} noninteger values. Unknown values are excluded from these counts.</p>`:'')+(s.values_suppressed?`<p>${esc(s.values_suppressed)}</p>`:'');
chart+=complete?'<div class="category-controls"><label for="category-search">Search all observed classifications<input id="category-search" type="search" placeholder="Type any part of a classification" aria-controls="category-bars" aria-describedby="category-status"></label><button type="button" id="category-reset">Show all classifications</button></div><p id="category-status" class="category-status" aria-live="polite"></p><p id="category-empty" class="empty" hidden>No observed classification matches this search.</p><div id="category-bars" class="category-bars" role="list" tabindex="0" aria-label="Complete observed case-classification distribution"></div>':`<div role="list">${barsHtml(s.bars,max)}</div>`;
chart+=`<p class="small">${esc(s.histogram_rule||'')}${!complete&&s.other_category_count!==undefined?' Residual rows outside the top twelve categories: '+fmt(s.other_category_count)+'.':''}</p>`;
}
byId('content').innerHTML=`<article><span class="tag">${d.selected_predictor?'Selected predictor':esc(d.role)}</span><h2>${esc(d.display_name||d.name)}</h2><p>${esc(d.meaning)}</p><dl><dt>Type / unit</dt><dd>${esc(d.unit_type)}</dd><dt>Conceptual domain</dt><dd>${esc(d.domain)}</dd><dt>Source fields</dt><dd>${esc(d.source)}</dd><dt>Timing / construction</dt><dd>${esc(d.timing_derivation)}</dd><dt>Model role</dt><dd>${esc(d.role)}</dd><dt>Related fields</dt><dd>${esc(d.related)}</dd><dt>Observation grain</dt><dd>${esc(p?.grain||'Not measured')}</dd></dl><h3>Measured full-freeze observations</h3>${chart}<p class="small">Examples above are aggregate categories, bins and extrema. Ranges describe this accepted freeze and do not define validation limits. Court and classification views are unweighted marginal descriptions. A single filing can appear at more than one eligible checkpoint.</p></article>`;
if(byId('category-search')){byId('category-search').addEventListener('input',categoryFilter);byId('category-reset').addEventListener('click',()=>{byId('category-search').value='';categoryFilter();byId('category-search').focus()});categoryFilter()}
}
byId('search').addEventListener('input',options);byId('feature').addEventListener('change',populations);byId('population').addEventListener('change',groups);byId('group').addEventListener('change',render);options();</script></html>'''

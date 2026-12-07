"""Explicit unique-filing/checkpoint explorer, using saved constructed caches only.

Call after ``build_full_dictionary``. Existing field documentation and source-row
audits are preserved. No case identifiers are embedded, and no models are fitted.
"""
from __future__ import annotations
from court_survival.runtime import artifact_path

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from court_survival.data.cohort import assert_traffic_free
from court_survival.presentation.dictionary import _Bank, _html, _missing, _renamed


STATE = "__checkpoint_applicability"
SOURCE_TABLE = {
    "all_ledger_income_idr_to_date": "cost_transactions",
    "all_ledger_outflow_idr_to_date": "cost_transactions",
    "all_ledger_refund_idr_to_date": "cost_transactions",
    "all_ledger_transaction_count_to_date": "cost_transactions",
    "history_event_count_to_date": "history_events",
    "past_scheduled_hearing_day_count": "hearing_schedule",
    "past_scheduled_hearing_row_count": "hearing_schedule",
    "earliest_day_recorded_judge_count": "judge_appointments",
    "first_hearing_setting_delay_days": "first_hearing_settings",
}
APPLICABILITY = {
    "eligible": "Eligible at checkpoint",
    "judged": "Not applicable: target judgment recorded on/before checkpoint",
    "followup_ended": "Not applicable: observed follow-up ended on/before checkpoint",
    "unsupported": "Not applicable: checkpoint otherwise unsupported",
}


def _project(path, columns):
    names = set(pq.read_schema(path).names)
    return _renamed(pd.read_parquet(path, columns=[c for c in dict.fromkeys(columns) if c in names]))


def checkpoint_frame(outcomes, landmarks, origin, process_fields):
    """One row per eligible registration, including structural nonapplicability."""
    base = outcomes.loc[outcomes.model_eligible.fillna(False)].copy()
    if base.case_id.duplicated().any():
        raise ValueError("Registration view requires unique filing identities")
    current = landmarks.loc[landmarks.origin_days.eq(origin)].copy()
    if current.case_id.duplicated().any() or not current.case_id.isin(base.case_id).all():
        raise ValueError("Checkpoint identities must uniquely belong to eligible registrations")
    ids = set(current.case_id)
    base[STATE] = "unsupported"
    duration = pd.to_numeric(base.duration_days, errors="raise")
    ended = duration.le(origin)
    base.loc[ended, STATE] = "followup_ended"
    base.loc[ended & base.event.eq(1), STATE] = "judged"
    base.loc[base.case_id.isin(ids), STATE] = "eligible"
    if (base.case_id.isin(ids) & ended).any():
        raise ValueError("Eligible checkpoint has follow-up ending on/before origin")
    sources = [c + "_source_id" for c in set(SOURCE_TABLE.values())]
    columns = [c for c in list(process_fields) + sources if c in current]
    base = base.drop(columns=[c for c in columns if c in base], errors="ignore")
    return base.merge(current[["case_id"] + columns], on="case_id", how="left", validate="one_to_one")


def aggregate_unit_counts(run_dir, origins=(30, 60), expected_counts=None):
    """Quick read-only denominator check, without dictionary or raw-table scans."""
    totals, states, seen = Counter(), {str(s): Counter() for s in origins}, set()
    paths = sorted((artifact_path(run_dir,"constructed")).glob("*/outcomes.parquet"))
    if not paths:
        raise FileNotFoundError("No constructed outcomes found")
    for path in paths:
        outcomes = _project(path, ["case_id", "model_eligible", "duration_days", "event", "event_observed"])
        landmarks = _project(path.parent / "landmarks.parquet", ["case_id", "origin_days"])
        if outcomes.case_id.duplicated().any() or seen.intersection(outcomes.case_id):
            raise ValueError("Duplicate filing identity across constructed chunks")
        seen.update(outcomes.case_id)
        if not landmarks.origin_days.isin(origins).all():
            raise ValueError("Unexpected checkpoint in landmark cache")
        totals["study_filings"] += len(outcomes)
        totals["registration"] += int(outcomes.model_eligible.fillna(False).sum())
        totals["combined"] += len(landmarks)
        totals["unique_checkpoint_filings"] += landmarks.case_id.nunique()
        for origin in origins:
            frame = checkpoint_frame(outcomes, landmarks, origin, [])
            states[str(origin)].update(frame[STATE].value_counts().to_dict())
            totals[str(origin)] += int(frame[STATE].eq("eligible").sum())
    for key, expected in (expected_counts or {}).items():
        if totals[str(key)] != expected:
            raise ValueError(f"Expected {key}={expected}, observed {totals[str(key)]}")
    return dict(totals=dict(totals), applicability={s:dict(c) for s,c in states.items()})


def _state_metadata(name):
    return dict(name=name, unit_type="category", coverage={})


def _annotate_registration(entries, state_entries, population, process_fields):
    states = state_entries[STATE]["coverage"][population]["groups"]
    for field in process_fields:
        if population not in entries[field]["coverage"]:
            continue
        missing_states = state_entries["__missing_" + field]["coverage"][population]["groups"]
        for group, stats in entries[field]["coverage"][population]["groups"].items():
            counts = dict(states[group]["bars"])
            na = {APPLICABILITY[k]: int(counts.get(k, 0)) for k in APPLICABILITY if k != "eligible"}
            total_na = sum(na.values())
            if stats["missing"] < total_na:
                raise ValueError("Structural nonapplicability exceeds missing joined values")
            stats["missing"] -= total_na
            stats["missing_percent"] = round(100 * stats["missing"] / stats["n"], 4) if stats["n"] else None
            stats["not_applicable"] = total_na
            stats["not_applicable_reasons"] = na
            missing_counts = dict(missing_states[group]["bars"])
            stats["missing_reasons"] = {
                "Source unavailable": int(missing_counts.get("source_unavailable", 0)),
                "Source present; required value/date/quality unknown": int(missing_counts.get("source_or_value_unknown", 0)),
            }
            if sum(stats["missing_reasons"].values()) != stats["missing"]:
                raise ValueError("Eligible source missingness does not reconcile")
            if stats["observed"] + stats["invalid"] + stats["missing"] + total_na != stats["n"]:
                raise ValueError("Registration denominator does not reconcile")


def aggregate_cohort_views(run_dir, cfg, payload, expected_counts=None):
    """Return aggregate-only payload; reading is limited to projected Parquet columns."""
    run = Path(run_dir)
    result = deepcopy(payload)
    entries = result["entries"]
    if "earliest_day_recorded_judge_count" in entries:
        roster = entries["earliest_day_recorded_judge_count"]
        roster["display_name"] = "Earliest recorded roster size"
        roster["timing_derivation"] += " Seat ordinals are parser-generated row positions, not person identifiers. The count does not verify a simultaneous active panel; observation-time active flags are not projected backwards."
    origins = list(cfg.get("origins_days", [30, 60]))
    process = [c for c in SOURCE_TABLE if c in entries]
    context = [c for c in entries if c in {
        "court_name", "court_type", "court_level", "court_class", "province", "branch",
        "case_classification", "registration_month", "registration_date", "endpoint_date",
        "analysis_end_date", "duration_days", "event", "outcome_state", "observation_basis",
        "outcome_eligible", "model_eligible", "exclusion_reason",
    }]
    view_map = {"registration": {}, "checkpoint": {}}
    for origin in origins:
        view_map["registration"][str(origin)] = f"Registration-eligible unique filings — process at day {origin}"
        view_map["checkpoint"][str(origin)] = f"Eligible checkpoint observations — day {origin}"
    view_map["checkpoint"]["combined"] = "Eligible checkpoint observations — combined origins"
    states = {STATE: _state_metadata(STATE)} | {"__missing_" + f: _state_metadata("__missing_" + f) for f in process}
    bank, state_bank = _Bank(entries), _Bank(states)
    totals, seen = Counter(), set()
    paths = sorted((artifact_path(run, 'constructed')).glob("*/outcomes.parquet"))
    if not paths:
        raise FileNotFoundError("No constructed outcomes found")
    projected = context + process + ["case_id", "population_group", "partition", "model_eligible", "duration_days", "event", "event_observed", "origin_days", "landmark_eligible"]
    projected += [c + "_source_id" for c in set(SOURCE_TABLE.values())]
    inputs = []
    for path in paths:
        outcomes = _project(path, projected)
        assert_traffic_free(outcomes)
        if outcomes.case_id.duplicated().any() or seen.intersection(outcomes.case_id):
            raise ValueError("Duplicate filing identity across constructed chunks")
        seen.update(outcomes.case_id)
        landmarks_path = path.parent / "landmarks.parquet"
        landmarks = _project(landmarks_path, projected)
        if landmarks.duplicated(["case_id", "origin_days"]).any():
            raise ValueError("Duplicate checkpoint observation")
        if "landmark_eligible" in landmarks and not landmarks.landmark_eligible.fillna(False).all():
            raise ValueError("Ineligible row in landmark cache")
        if not landmarks.origin_days.isin(origins).all():
            raise ValueError("Unexpected checkpoint in landmark cache")
        absent = set(process) - set(landmarks.columns)
        if absent:
            raise ValueError("Missing process columns: " + ", ".join(sorted(absent)))
        totals["study_filings"] += len(outcomes)
        totals["registration"] += int(outcomes.model_eligible.fillna(False).sum())
        totals["combined"] += len(landmarks)
        totals["unique_checkpoint_filings"] += landmarks.case_id.nunique()
        for origin in origins:
            frame = checkpoint_frame(outcomes, landmarks, origin, process)
            registration_label = view_map["registration"][str(origin)]
            bank.add(registration_label, frame, context + process, "one registration-eligible unique filing; process evidence at the selected checkpoint", False)
            for field in process:
                eligible_missing = frame[STATE].eq("eligible") & _missing(frame[field])
                source = SOURCE_TABLE[field] + "_source_id"
                unavailable = _missing(frame[source]) if source in frame else pd.Series(True, index=frame.index)
                frame["__missing_" + field] = "not_missing"
                frame.loc[eligible_missing & unavailable, "__missing_" + field] = "source_unavailable"
                frame.loc[eligible_missing & ~unavailable, "__missing_" + field] = "source_or_value_unknown"
            state_bank.add(registration_label, frame, list(states), "unique filings", False)
            current = landmarks.loc[landmarks.origin_days.eq(origin)]
            totals[str(origin)] += len(current)
            bank.add(view_map["checkpoint"][str(origin)], current, context + process, "one eligible filing at this checkpoint", False)
        bank.add(view_map["checkpoint"]["combined"], landmarks, context + process + ["origin_days"], "one eligible filing/checkpoint; filings may repeat", True)
        inputs.append({"chunk": path.parent.name, "outcome_bytes": path.stat().st_size, "landmark_bytes": landmarks_path.stat().st_size})
    bank.finish(); state_bank.finish()
    for population in view_map["registration"].values():
        _annotate_registration(entries, states, population, process)
    if expected_counts:
        for key, value in expected_counts.items():
            if totals[str(key)] != value:
                raise ValueError(f"Expected {key}={value}, observed {totals[str(key)]}")
    result["cohort_views"] = dict(populations=view_map, totals=dict(totals), origins=origins, process_fields=process,
        registration_definition="Unique filings with model_eligible=true, not all captured study filings",
        source_files=inputs, source_identifiers_embedded=False)
    return result


def enhanced_html(payload):
    """Reuse existing reviewed renderer and documentation; add explicit cohort controls."""
    html = _html()
    controls = '''<div class="controls cohort-controls"><label>Observation unit<select id="observation-unit"><option value="registration">Registration-eligible unique filings</option><option value="checkpoint">Eligible checkpoint observations</option><option value="source">Source and construction audits</option></select></label><label id="checkpoint-label">Process checkpoint<select id="checkpoint"></select></label></div><div class="predictor-filter"><label><input id="predictors-only" type="checkbox"> Only show selected predictor features</label><span id="feature-count" role="status"></span></div>'''
    html = html.replace('<div class="controls"><label>Search feature', controls + '<div class="controls"><label>Search feature', 1)
    html = html.replace("all.filter(x=>JSON.stringify", "all.filter(x=>(!byId('predictors-only').checked||x.selected_predictor)&&JSON.stringify", 1)
    html = html.replace("old);populations()}", "old);byId('feature-count').textContent=`${byId('feature').options.length} matching fields`;populations()}", 1)
    old = "setOptions('population',d?Object.keys(d.coverage):[],old);groups()}"
    new = "const unit=byId('observation-unit').value,key=byId('checkpoint').value,wanted=DATA.cohort_views.populations[unit]?.[key];const cohortNames=Object.values(DATA.cohort_views.populations).flatMap(x=>Object.values(x));setOptions('population',d?Object.keys(d.coverage).filter(x=>unit==='source'?!cohortNames.includes(x):x===wanted):[],old);groups()}"
    if old not in html:
        raise ValueError("Legacy explorer renderer changed; update cohort integration")
    html = html.replace(old, new, 1)
    html = html.replace("function populations(){", "function unitChanged(){const unit=byId('observation-unit').value,old=byId('checkpoint').value;setOptions('checkpoint',DATA.cohort_views.origins.map(String).concat(unit==='checkpoint'?['combined']:[]),old);byId('checkpoint-label').hidden=unit==='source';populations()}\nfunction populations(){", 1)
    html = html.replace("if(s){\nconst max=", "if(s){\nconst max=", 1)
    needle = "chart+=complete?"
    extra = """if(s.not_applicable!==undefined){chart+=`<div id="applicability-summary"><p><b>${fmt(s.not_applicable)}</b> not applicable at this checkpoint. These filings remain in the unique-registration denominator and are not source-missing observations.</p><ul>${Object.entries(s.not_applicable_reasons).map(([k,n])=>`<li>${esc(k)}: ${fmt(n)}</li>`).join('')}</ul><p>Missing among eligible checkpoint filings:</p><ul>${Object.entries(s.missing_reasons).map(([k,n])=>`<li>${esc(k)}: ${fmt(n)}</li>`).join('')}</ul><p>Denominator = observed + invalid + eligible-source missing + structurally not applicable.</p></div>`;}
chart+=complete?"""
    html = html.replace(needle, extra, 1)
    html = html.replace("byId('search').addEventListener('input',options);", "byId('observation-unit').addEventListener('change',unitChanged);byId('checkpoint').addEventListener('change',populations);byId('predictors-only').addEventListener('change',options);byId('search').addEventListener('input',options);", 1)
    html = html.replace(";options();</script>", ";unitChanged();options();if(DATA.entries.case_classification){byId('feature').value='case_classification';populations()}byId('scope').textContent=`${DATA.cohort_views.totals.registration.toLocaleString()} registration-eligible unique filings. ${DATA.cohort_views.origins.map(s=>`Day ${s}: ${DATA.cohort_views.totals[String(s)].toLocaleString()} eligible filings`).join('; ')}. Combined: ${DATA.cohort_views.totals.combined.toLocaleString()} eligible case-origins, with repeated filings. Context and outcome fields in registration view describe every eligible filing; process values refer only to the selected checkpoint. Source audits retain their separately labelled denominators.`;</script>", 1)
    html = html.replace("</style>", "[hidden]{display:none!important}.cohort-controls{margin-bottom:16px}.predictor-filter{display:flex;gap:16px;align-items:center;margin:16px 0}.predictor-filter input{width:20px;height:20px;margin-right:8px}#applicability-summary{padding:12px;border-left:4px solid #b66a37;background:#faf6ee}select{max-width:100%}</style>", 1)
    return html.replace("__DATA__", json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"))


def build_cohort_explorer(run_dir, cfg, expected_counts=None):
    """Generate enhanced explorer after the legacy dictionary, within this run only."""
    run = Path(run_dir).resolve()
    directory = artifact_path(run, 'dictionary')
    construction_path = artifact_path(run, 'construction_receipt.json')
    construction = json.loads(construction_path.read_text(encoding="utf-8"))
    if construction.get("status") != "passed":
        raise ValueError("Enhanced explorer requires completed construction")
    payload = json.loads((artifact_path(directory, 'dictionary.json')).read_text(encoding="utf-8"))
    enhanced = aggregate_cohort_views(run, cfg, payload, expected_counts)
    target = artifact_path(run,"dictionary/explorer.html")
    from court_survival.presentation.navigation import add_reading_navigation
    target.write_text(add_reading_navigation(enhanced_html(enhanced), "explorer.html"), encoding="utf-8")
    receipt = dict(status="passed", generated_utc=datetime.now(timezone.utc).isoformat(),
        database_opened=False, model_fitting_performed=False, totals=enhanced["cohort_views"]["totals"],
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        construction_receipt_sha256=hashlib.sha256(construction_path.read_bytes()).hexdigest(),
        dictionary_sha256=hashlib.sha256((artifact_path(directory, 'dictionary.json')).read_bytes()).hexdigest(),
        explorer_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        projected_inputs=enhanced["cohort_views"]["source_files"])
    (artifact_path(directory, 'cohort_explorer_receipt.json')).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    manifest_path = artifact_path(directory, 'stats_manifest.json')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["outputs"]["explorer.html"] = dict(bytes=target.stat().st_size, sha256=receipt["explorer_sha256"])
        manifest["cohort_explorer"] = dict(receipt="cohort_explorer_receipt.json", totals=receipt["totals"])
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt

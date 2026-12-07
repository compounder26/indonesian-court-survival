"""Synthetic-only tests for the Parquet evidence audit; no final database reads."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from court_survival.data.construction import COLUMNS, prepare_outcomes, reconstruct_landmarks, source_manifest
from court_survival.validation.evidence import (
    REFUND_FEATURE, SETTING_FEATURE, _extension_value_checks,
    _setting_source_checks, audit_evidence,
)
from court_survival.features.temporal import FEATURES


FREEZE = "2026-10-21T00:00:00Z"


def _manifest(table, cases, source="s"):
    return pd.DataFrame([dict(case_id=cid, table=table, source_id=source) for cid in cases])


def _landmarks(feature, values, cases=None, origins=None, eligible=None):
    cases = cases or ["c"] * len(values)
    origins = origins or [30] * len(values)
    result = pd.DataFrame(dict(case_id=cases, origin_days=origins,
        landmark_eligible=eligible or [True] * len(values)))
    result[feature] = values
    result["all_ledger_outflow_idr_to_date"] = 40.0
    return result


def _check_values(rows, landmarks, feature, table, field):
    cases = list(pd.unique(landmarks.case_id))
    reg = pd.Series(pd.Timestamp("2026-01-01"), index=cases)
    end = pd.Series(pd.Timestamp("2026-04-01"), index=cases)
    return _extension_value_checks(rows, _manifest(table, cases), landmarks, reg, end,
        table=table, field=field, feature=feature, origins=sorted(landmarks.origin_days.unique()))


def test_refund_prior_rows_unknown_types_and_outflow_subset():
    rows = pd.DataFrame([
        dict(case_id="c", source_id="s", transaction_date="2026-01-01", transaction_type="deposit", expense_idr=None, quality_flags="[]"),
        dict(case_id="c", source_id="s", transaction_date="2026-01-10", transaction_type="refund", expense_idr=30, quality_flags="[]"),
        dict(case_id="c", source_id="s", transaction_date="2026-02-05", transaction_type="unclassified", expense_idr=5, quality_flags="[]"),
    ])
    lm = _landmarks(REFUND_FEATURE, [30, np.nan], origins=[30, 60])
    checked = _check_values(rows, lm, REFUND_FEATURE, "cost_transactions", "transaction_date")
    assert not checked.value_mismatch.any()
    assert checked.invalid_prior_refund_or_type.tolist() == [False, True]
    assert not checked.refund_subset_failure.any()
    lm.loc[0, REFUND_FEATURE] = 41
    bad = _check_values(rows, lm, REFUND_FEATURE, "cost_transactions", "transaction_date")
    assert bad.value_mismatch.iloc[0] and bad.refund_subset_failure.iloc[0]


@pytest.mark.parametrize("bad", [None, -1, "unparsed"])
def test_invalid_refund_expense_is_unknown(bad):
    rows = pd.DataFrame([dict(case_id="c", source_id="s", transaction_date="2026-01-10", transaction_type="refund", expense_idr=bad, quality_flags="[]")])
    checked = _check_values(rows, _landmarks(REFUND_FEATURE, [np.nan]), REFUND_FEATURE, "cost_transactions", "transaction_date")
    assert not checked.value_mismatch.any()
    assert checked.invalid_prior_refund_or_type.iloc[0]


def test_refund_parse_flag_and_classified_zero():
    rows = pd.DataFrame([dict(case_id="c", source_id="s", transaction_date="2026-01-10", transaction_type="refund", expense_idr=30, quality_flags='["expense_amount_unparsed"]')])
    checked = _check_values(rows, _landmarks(REFUND_FEATURE, [np.nan]), REFUND_FEATURE, "cost_transactions", "transaction_date")
    assert not checked.value_mismatch.any()
    rows.loc[0, ["transaction_type", "quality_flags"]] = ["procedural_expense", "[]"]
    checked = _check_values(rows, _landmarks(REFUND_FEATURE, [0]), REFUND_FEATURE, "cost_transactions", "transaction_date")
    assert not checked.value_mismatch.any() and checked.expected_zero.iloc[0]


def test_setting_day_zero_no_prior_invalid_dates_and_excluded_origins():
    rows = pd.DataFrame([
        dict(case_id="zero", source_id="s", setting_date="2026-01-01"),
        dict(case_id="late", source_id="s", setting_date="2026-02-01"),
        dict(case_id="invalid", source_id="s", setting_date="2026-01-10"),
        dict(case_id="invalid", source_id="s", setting_date=None),
        dict(case_id="excluded", source_id="s", setting_date="2026-01-01"),
    ])
    cases = ["zero", "late", "invalid", "excluded"]
    lm = _landmarks(SETTING_FEATURE, [0, np.nan, np.nan, np.nan], cases=cases, eligible=[True, True, True, False])
    checked = _check_values(rows, lm, SETTING_FEATURE, "first_hearing_settings", "setting_date")
    assert not checked.value_mismatch.any()
    assert checked.expected_known.tolist() == [True, False, False, False]
    lm.loc[lm.case_id.eq("late"), SETTING_FEATURE] = 0
    assert _check_values(rows, lm, SETTING_FEATURE, "first_hearing_settings", "setting_date").value_mismatch.sum() == 1


@pytest.mark.parametrize("feature,table,field,extra", [
    (REFUND_FEATURE, "cost_transactions", "transaction_date", ["transaction_type", "expense_idr", "quality_flags"]),
    (SETTING_FEATURE, "first_hearing_settings", "setting_date", []),
])
def test_empty_selected_table_stays_unknown(feature, table, field, extra):
    rows = pd.DataFrame(columns=["case_id", "source_id", field] + extra)
    checked = _check_values(rows, _landmarks(feature, [np.nan]), feature, table, field)
    assert not checked.value_mismatch.any()
    assert not checked.expected_known.any()
    assert checked.unknown_selected_history.all()


def test_setting_and_refund_on_endpoint_day_do_not_enter_prior_history():
    # At s30 the endpoint is still later; the endpoint-day setting/refund is
    # outside the origin and cannot make a pending origin appear already set.
    setting = pd.DataFrame([dict(case_id="c", source_id="s", setting_date="2026-04-01")])
    checked = _check_values(setting, _landmarks(SETTING_FEATURE, [np.nan]), SETTING_FEATURE, "first_hearing_settings", "setting_date")
    assert not checked.value_mismatch.any()
    ledger = pd.DataFrame([
        dict(case_id="c", source_id="s", transaction_date="2026-01-01", transaction_type="deposit", expense_idr=None, quality_flags="[]"),
        dict(case_id="c", source_id="s", transaction_date="2026-04-01", transaction_type="refund", expense_idr=100, quality_flags="[]"),
    ])
    checked = _check_values(ledger, _landmarks(REFUND_FEATURE, [0]), REFUND_FEATURE, "cost_transactions", "transaction_date")
    assert not checked.value_mismatch.any() and checked.expected_zero.all()


def test_setting_source_must_match_judge_and_quarantine_tied_setting_content():
    sources = pd.DataFrame([
        dict(source_id=sid, case_id="c", kind="show_penetapan", observed_at="2026-10-19T00:00:00Z", status="available", origin="archive", body_sha256="same")
        for sid in ("a", "b")
    ])
    judges = pd.DataFrame([dict(source_id=sid, case_id="c", row_id=sid, role="single_judge", appointment_date="2026-01-01") for sid in ("a", "b")])
    settings = pd.DataFrame([dict(source_id="a", case_id="c", row_id="sa", setting_date="2026-01-01"), dict(source_id="b", case_id="c", row_id="sb", setting_date="2026-01-02")])
    manifest = pd.DataFrame([dict(case_id="c", table="judge_appointments", source_id="a"), dict(case_id="c", table="first_hearing_settings", source_id="b")])
    mismatch, conflicts = _setting_source_checks(settings, judges, sources, manifest, FREEZE)
    assert mismatch == 1 and conflicts == 1
    manifest.loc[manifest.table.eq("first_hearing_settings"), "source_id"] = None
    assert _setting_source_checks(settings, judges, sources, manifest, FREEZE) == (0, 0)


def _write_run(tmp_path, v2):
    rows = {table: [] for table in COLUMNS}
    c = dict(case_id="c", court_name="SYNTHETIC", court_type="PN", court_level="first_instance", branch="SYNTHETIC", court_class="II", province="SYNTHETIC",
        case_number_category="Pdt.G", case_classification="Synthetic", registration_date="2026-01-01", registration_month=1,
        judgment_date="2026-04-01", event_observed=1, detail_observed_utc="2026-10-19T00:00:00Z",
        listing_detail_registration_match=1, event_status_conflict=0, history_terminal_marker=1, terminal_event_type="judgment")
    rows["cases_clean"] = [c]
    rows["cases"] = [{name: c.get(name) for name in COLUMNS["cases"]}]
    for sid, kind in (("d", "show_putusan"), ("p", "show_penetapan"), ("l", "show_biaya_perkara")):
        rows["source_status"].append(dict(source_id=sid, case_id="c", kind=kind, observed_at="2026-10-19T00:00:00Z", status="available", origin="archive", body_sha256="body-" + sid, quality_flags="[]"))
    def row(rid, sid, **kwargs):
        return dict(row_id=rid, event_key=rid, case_id="c", source_id=sid, observed_at="2026-10-19T00:00:00Z", quality_flags="[]", **kwargs)
    rows["decision_dates"] = [row("d1", "d", decision_date="2026-04-01", label="Tanggal Putusan", eligible_date=1)]
    rows["judge_appointments"] = [row("j1", "p", appointment_date="2026-01-01", role="single_judge", seat_ordinal=1, active_at_observation=1)]
    rows["cost_transactions"] = [row("l1", "l", transaction_date="2026-01-10", income_idr=None, expense_idr=30, transaction_type="refund", ledger_stage="first_instance")]
    if v2:
        rows["first_hearing_settings"] = [row("s1", "p", setting_date="2026-01-01", row_number=1)]
    tables = {table: pd.DataFrame(values, columns=COLUMNS[table]) for table, values in rows.items()}
    outcomes, candidates, pending = prepare_outcomes(tables)
    outcomes["outcome_state"] = "observed_event"
    lm = reconstruct_landmarks(tables, outcomes, evidence_freeze_utc=FREEZE, require_model_eligible=True)
    manifest = source_manifest(tables, evidence_freeze_utc=FREEZE)
    if not v2:
        manifest = manifest.loc[manifest.table.ne("first_hearing_settings")]
    raw, built = tmp_path / "extract/0000", tmp_path / "constructed/0000"
    raw.mkdir(parents=True); built.mkdir(parents=True)
    for table, frame in tables.items():
        if table != "first_hearing_settings" or v2:
            frame.to_parquet(raw / (table + ".parquet"), index=False)
    for name, frame in {"outcomes": outcomes, "endpoint_candidates": candidates, "pending_evidence": pending, "landmarks_all": lm, "source_manifest": manifest}.items():
        frame.to_parquet(built / (name + ".parquet"), index=False)
    cfg = dict(output_path=str(tmp_path), config_sha256="synthetic", study_end="2026-10-14", evidence_freeze_utc=FREEZE, origins_days=[30, 60],
        process_features=list(FEATURES if v2 else FEATURES[:6]), stage=3, run_scope="synthetic_boundary_fixture", mode="synthetic")
    chunk = dict(chunk="0000", case_count=1, config_sha256="synthetic", snapshot_sha256="synthetic", code_hashes={"fixture": "synthetic"})
    (built / "receipt.json").write_text(json.dumps(chunk))
    (tmp_path / "construction_receipt.json").write_text(json.dumps(dict(status="passed", config_sha256="synthetic", snapshot_sha256="synthetic", code_hashes=chunk["code_hashes"], case_count=1, chunks=[chunk])))
    return cfg


def test_full_audit_v1_does_not_require_setting_projection(tmp_path):
    cfg = _write_run(tmp_path, v2=False)
    assert audit_evidence(tmp_path, cfg)["status"] == "passed"
    cfg["process_features"] = list(FEATURES)
    with pytest.raises(FileNotFoundError, match="requires its raw table"):
        audit_evidence(tmp_path, cfg)


def test_full_audit_v2_passes_and_rejects_incorrect_setting_delay(tmp_path):
    cfg = _write_run(tmp_path, v2=True)
    receipt = audit_evidence(tmp_path, cfg)
    assert receipt["status"] == "passed"
    assert receipt["appended_features_audited"] == [REFUND_FEATURE, SETTING_FEATURE, "past_scheduled_hearing_row_count"]
    path = tmp_path / "constructed/0000/landmarks_all.parquet"
    lm = pd.read_parquet(path)
    lm.loc[0, SETTING_FEATURE] = 1
    lm.to_parquet(path, index=False)
    with pytest.raises(RuntimeError, match="Critical evidence"):
        audit_evidence(tmp_path, cfg)
    issues = pd.read_csv(tmp_path / "numerical/evidence_critical_checks.csv")
    assert "reconstructed_value_mismatch:" + SETTING_FEATURE in set(issues.issue)


def test_duplicate_selected_shared_source_saves_critical_receipt(tmp_path):
    cfg = _write_run(tmp_path, v2=True)
    path = tmp_path / "extract/0000/source_status.parquet"
    sources = pd.read_parquet(path)
    pd.concat([sources, sources.loc[sources.source_id.eq("p")]], ignore_index=True).to_parquet(path, index=False)
    with pytest.raises(RuntimeError, match="Critical evidence"):
        audit_evidence(tmp_path, cfg)
    receipt = json.loads((tmp_path / "evidence_audit_receipt.json").read_text())
    assert receipt["status"] == "failed_critical_checks"


@pytest.mark.parametrize("repeat_at_root", [False, True])
def test_v2_nested_signature_receipt_preserves_original_bytes(tmp_path, repeat_at_root):
    cfg = _write_run(tmp_path, v2=True)
    path = tmp_path / "construction_receipt.json"
    construction = json.loads(path.read_text())
    keys = ("snapshot_sha256", "config_sha256", "code_hashes")
    signature = {key: construction[key] for key in keys}
    construction["signature"] = signature
    if not repeat_at_root:
        for key in keys:
            del construction[key]
    # Actual v2 chunks retain root bindings and repeat the extension signature.
    chunk_path = tmp_path / "constructed/0000/receipt.json"
    chunk = json.loads(chunk_path.read_text())
    chunk["extension_signature"] = signature
    construction["chunks"] = [chunk]
    chunk_path.write_text(json.dumps(chunk))
    path.write_text(json.dumps(construction))
    original, original_chunk = path.read_bytes(), chunk_path.read_bytes()
    receipt = audit_evidence(tmp_path, cfg)
    assert receipt["status"] == "passed"
    assert receipt["snapshot_sha256"] == signature["snapshot_sha256"]
    assert receipt["construction_code_hashes"] == signature["code_hashes"]
    assert path.read_bytes() == original and chunk_path.read_bytes() == original_chunk


@pytest.mark.parametrize("key,bad", [
    ("config_sha256", "different-config"),
    ("snapshot_sha256", "different-snapshot"),
    ("code_hashes", {"fixture": "different-code"}),
])
def test_conflicting_root_and_signature_receipts_rejected(tmp_path, key, bad):
    cfg = _write_run(tmp_path, v2=True)
    path = tmp_path / "construction_receipt.json"
    construction = json.loads(path.read_text())
    construction["signature"] = {name: construction[name] for name in ("config_sha256", "snapshot_sha256", "code_hashes")}
    construction[key] = bad
    path.write_text(json.dumps(construction))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Conflicting receipt identity: " + key):
        audit_evidence(tmp_path, cfg)
    assert path.read_bytes() == original


def test_conflicting_chunk_extension_signature_rejected(tmp_path):
    cfg = _write_run(tmp_path, v2=True)
    path = tmp_path / "constructed/0000/receipt.json"
    chunk = json.loads(path.read_text())
    chunk["extension_signature"] = {name: chunk[name] for name in ("config_sha256", "snapshot_sha256", "code_hashes")}
    chunk["extension_signature"]["snapshot_sha256"] = "different-snapshot"
    path.write_text(json.dumps(chunk))
    with pytest.raises(ValueError, match="Conflicting receipt identity: snapshot_sha256"):
        audit_evidence(tmp_path, cfg)

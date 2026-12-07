"""Small scientific boundary fixtures; all identities and dates are synthetic."""
from datetime import date, datetime, timezone

import pandas as pd
import pytest

from court_survival.data.construction import COLUMNS, aggregate_support, prepare_outcomes, reconstruct_landmarks, source_manifest
from court_survival.features.temporal import (
    FEATURES, as_day, as_instant, complete_day_bound, end_of_day_boundary, panel_status,
    pending_evidence, reconcile_endpoint, reconstruct_features,
    select_source_version, unique_row_identity,
)

FREEZE = "2026-10-21T00:00:00Z"


def test_nullable_pandas_scalars_remain_unknown():
    assert as_day(pd.NA) is None
    assert as_day(pd.NaT) is None
    assert as_instant(pd.NaT) is None


def source(sid="s", kind="show_biaya_perkara", observed="2026-10-19T12:00:00Z", **kwargs):
    return dict(source_id=sid, case_id="synthetic", kind=kind, observed_at=observed,
                status="available", origin="archive", body_sha256="body-" + sid, quality_flags="[]", **kwargs)


def event(rid="r", sid="s", **kwargs):
    return dict(row_id=rid, event_key="same_normalized_concept", source_id=sid, case_id="synthetic", quality_flags="[]", **kwargs)


def case(**kwargs):
    result = dict(case_id="synthetic", court_name="SYNTHETIC COURT", court_type="PN", court_level="first_instance",
        case_number_category="Pdt.G", case_classification="Synthetic civil", registration_date="2026-01-01",
        registration_month=1, detail_observed_utc="2026-10-19T12:00:00Z", listing_detail_registration_match=1,
        event_observed=None, judgment_date=None, event_status_conflict=0, history_terminal_marker=0,
        terminal_event_type="unresolved")
    result.update(kwargs)
    return result


def tables(c=None, **overrides):
    c = c or case()
    rows = {t: [] for t in COLUMNS}
    rows["cases_clean"] = [c]
    rows["cases"] = [{k: c.get(k) for k in COLUMNS["cases"]}]
    rows.update(overrides)
    return {t: pd.DataFrame(v, columns=COLUMNS[t]) for t, v in rows.items()}


def decision(day, sid="decision"):
    return event("d-" + day, sid, decision_date=day, label="Tanggal Putusan", eligible_date=1)


def test_end_of_day_includes_day_s_and_utc_conversion():
    b = end_of_day_boundary("2026-01-01", 30)
    assert b.isoformat() == "2026-02-01T00:00:00+07:00"
    assert b.astimezone(timezone.utc).isoformat() == "2026-01-31T17:00:00+00:00"
    assert complete_day_bound("2026-01-02T01:00:00Z") == date(2026, 1, 1)
    assert complete_day_bound("2026-01-02T01:00:00") is None


def test_latest_usable_version_is_fixed_and_ignores_later_failure():
    old = source("old", observed="2026-10-10T00:00:00Z")
    new = source("new")
    failed = dict(source("failed", observed="2026-10-20T00:00:00Z"), status="access_error")
    rows = [event("a", "old"), event("b", "new"), event("c", "failed")]
    selected, status = select_source_version([old, new, failed], rows, kind="show_biaya_perkara", evidence_freeze_utc=FREEZE)
    assert selected["source_id"] == "new"
    assert status == "latest_successful_usable_source"
    selected, _ = select_source_version([old, new], rows, kind="show_biaya_perkara", evidence_freeze_utc="2026-10-11T00:00:00Z")
    assert selected["source_id"] == "old"


def test_equal_capture_conflicting_bodies_quarantined_and_missing_time_not_invented():
    selected, reason = select_source_version([source("a"), source("b")], [event("a", "a"), event("b", "b")],
        kind="show_biaya_perkara", evidence_freeze_utc=FREEZE)
    assert selected is None and reason == "conflicting_bodies_at_latest_capture"
    selected, _ = select_source_version([source(observed=None)], [event()], kind="show_biaya_perkara", evidence_freeze_utc=FREEZE)
    assert selected is None
    with pytest.raises(ValueError, match="freeze"):
        select_source_version([source()], [event()], kind="show_biaya_perkara", evidence_freeze_utc="2026-10-21")


def test_equal_rank_same_body_with_different_parser_content_is_quarantined():
    a, b = source("a"), source("b")
    b["body_sha256"] = a["body_sha256"]
    chosen, reason = select_source_version([a, b], [event("x", "a", transaction_date="2026-01-01"),
        event("y", "b", transaction_date="2026-01-02")], kind="show_biaya_perkara", evidence_freeze_utc=FREEZE)
    assert chosen is None and reason == "conflicting_typed_content_at_latest_capture"


def test_row_deduplication_preserves_legitimate_same_day_multiplicity():
    a = event("a", transaction_date="2026-01-10", income_idr=100, expense_idr=None)
    b = dict(a, row_id="b")
    assert len(unique_row_identity([a, a, b])) == 2
    with pytest.raises(ValueError, match="Conflicting"):
        unique_row_identity([a, dict(a, income_idr=200)])


def test_null_opposite_direction_is_normal_unknown_source_is_not_zero():
    cost = [event("a", transaction_date="2026-01-31", income_idr=100, expense_idr=None),
            event("b", transaction_date="2026-01-31", income_idr=None, expense_idr=40),
            event("c", transaction_date="2026-02-01", income_idr=900, expense_idr=None)]
    f = reconstruct_features("2026-01-01", 30, {"cost_transactions": cost}, {"cost_transactions": source()})
    assert f[FEATURES[0]] == 100 and f[FEATURES[1]] == 40 and f[FEATURES[2]] == 2
    assert f[FEATURES[3]] is None
    earlier = reconstruct_features("2026-01-01", 5, {"cost_transactions": cost}, {"cost_transactions": source()})
    assert earlier[FEATURES[0]] == 0 and earlier[FEATURES[2]] == 0


def test_unparsed_or_undated_rows_do_not_create_complete_amounts_or_counts():
    undated = event(transaction_date=None, income_idr=100, expense_idr=None)
    f = reconstruct_features("2026-01-01", 30, {"cost_transactions": [undated]}, {"cost_transactions": source()})
    assert f[FEATURES[0]] is None and f[FEATURES[2]] is None
    unparsed = event(transaction_date="2026-01-10", income_idr=None, expense_idr=None)
    f = reconstruct_features("2026-01-01", 30, {"cost_transactions": [unparsed]}, {"cost_transactions": source()})
    assert f[FEATURES[0]] is None and f[FEATURES[1]] is None
    assert f[FEATURES[2]] == 1


def test_schedule_days_are_plans_not_certified_occurrence():
    schedule = [event("a", scheduled_date="2026-01-15", occurrence_status="scheduled_not_verified"),
                event("b", scheduled_date="2026-01-15", occurrence_status="scheduled_not_verified"),
                event("c", scheduled_date="2026-03-01", occurrence_status="scheduled_not_verified")]
    f = reconstruct_features("2026-01-01", 30, {"hearing_schedule": schedule},
        {"hearing_schedule": source(kind="show_jadwal_sidang")})
    assert f[FEATURES[4]] == 1
    assert f["scheduled_rows_are_completed_sessions"] is False
    assert "completed_hearing_day_count" not in f


def test_recorded_hearing_days_include_listed_adjournments_without_claiming_occurrence():
    rows = [event('a', scheduled_date='2026-01-22', actual_date=None,
                  occurrence_status='scheduled_occurrence_unverified', postponement_reason='next procedural step'),
            event('b', scheduled_date='2026-01-28', actual_date=None,
                  occurrence_status='scheduled_occurrence_unverified', postponement_reason='additional time'),
            event('c', scheduled_date='2026-01-28', actual_date=None,
                  occurrence_status='scheduled_occurrence_unverified', postponement_reason='another agenda entry'),
            event('d', scheduled_date='2026-02-04', actual_date=None,
                  occurrence_status='scheduled_occurrence_unverified', postponement_reason=''),
            event('e', scheduled_date='2026-02-19', actual_date=None,
                  occurrence_status='scheduled_occurrence_unverified', postponement_reason='chair away')]
    f = reconstruct_features('2026-01-01', 40, {'hearing_schedule': rows},
        {'hearing_schedule': source(kind='show_jadwal_sidang')})
    assert f['past_scheduled_hearing_day_count'] == 3
    assert f['scheduled_rows_are_completed_sessions'] is False
    assert 'completed_hearing_session_count' not in f


def test_refund_subset_is_date_filtered_without_double_counting_outflow():
    rows = [event('a', transaction_date='2026-01-10', transaction_type='refund', income_idr=None, expense_idr=20),
            event('b', transaction_date='2026-01-11', transaction_type='procedural_expense', income_idr=None, expense_idr=30),
            event('c', transaction_date='2026-02-01', transaction_type='refund', income_idr=None, expense_idr=900)]
    f = reconstruct_features('2026-01-01', 30, {'cost_transactions': rows}, {'cost_transactions': source()})
    assert f['all_ledger_refund_idr_to_date'] == 20
    assert f['all_ledger_outflow_idr_to_date'] == 50
    rows[0]['expense_idr'] = None
    f = reconstruct_features('2026-01-01', 30, {'cost_transactions': rows}, {'cost_transactions': source()})
    assert f['all_ledger_refund_idr_to_date'] is None


def test_refund_unknown_type_is_not_a_certified_zero():
    rows = [event(transaction_date='2026-01-10', transaction_type=None, income_idr=None, expense_idr=20)]
    f = reconstruct_features('2026-01-01', 30, {'cost_transactions': rows}, {'cost_transactions': source()})
    assert f['all_ledger_refund_idr_to_date'] is None
    rows[0]['transaction_type'] = 'procedural_expense'
    f = reconstruct_features('2026-01-01', 30, {'cost_transactions': rows}, {'cost_transactions': source()})
    assert f['all_ledger_refund_idr_to_date'] == 0
    rows[0]['transaction_type'] = 'unparsed_amount'
    f = reconstruct_features('2026-01-01', 30, {'cost_transactions': rows}, {'cost_transactions': source()})
    assert f['all_ledger_refund_idr_to_date'] is None


def test_first_setting_delay_uses_setting_day_not_future_hearing_plan():
    rows = [event('a', setting_date='2026-01-04', scheduled_date='2027-01-01'),
            event('b', setting_date='2026-03-01', scheduled_date='2026-03-15')]
    sources = {'first_hearing_settings': source(kind='show_penetapan')}
    f = reconstruct_features('2026-01-01', 30, {'first_hearing_settings': rows}, sources)
    assert f['first_hearing_setting_delay_days'] == 3
    f = reconstruct_features('2026-01-01', 1, {'first_hearing_settings': rows}, sources)
    assert f['first_hearing_setting_delay_days'] is None
    rows[0]['setting_date'] = None
    f = reconstruct_features('2026-01-01', 30, {'first_hearing_settings': rows}, sources)
    assert f['first_hearing_setting_delay_days'] is None


def test_first_setting_and_judge_count_share_appointment_page_source():
    t = tables(source_status=[source('old', 'show_penetapan', observed='2026-10-10T00:00:00Z'),
                              source('new', 'show_penetapan')],
        judge_appointments=[event('j', 'new', appointment_date='2026-01-02', role='single_judge', seat_ordinal=1)],
        first_hearing_settings=[event('f', 'old', setting_date='2026-01-03')])
    manifest = source_manifest(t, evidence_freeze_utc=FREEZE).set_index('table')
    assert manifest.loc['judge_appointments', 'source_id'] == 'new'
    assert manifest.loc['first_hearing_settings', 'source_id'] == 'new'


def test_equal_rank_setting_conflict_is_not_hidden_by_agreeing_judge_rows():
    a, b = source('a', 'show_penetapan'), source('b', 'show_penetapan')
    b['body_sha256'] = a['body_sha256']
    t = tables(source_status=[a, b],
        judge_appointments=[event('ja', 'a', appointment_date='2026-01-02', role='single_judge', seat_ordinal=1),
                            event('jb', 'b', appointment_date='2026-01-02', role='single_judge', seat_ordinal=1)],
        first_hearing_settings=[event('fa', 'a', setting_date='2026-01-03'),
                               event('fb', 'b', setting_date='2026-01-04')])
    manifest = source_manifest(t, evidence_freeze_utc=FREEZE).set_index('table')
    assert pd.isna(manifest.loc['first_hearing_settings', 'source_id'])
    assert manifest.loc['first_hearing_settings', 'selection_status'] == 'conflicting_typed_content_at_latest_capture'


def test_partial_earliest_roster_is_not_replaced_with_later_complete_panel():
    judges = [event("a", appointment_date="2026-01-02", role="chair", seat_ordinal=1)]
    judges += [event(str(i), appointment_date="2026-01-05", role=role, seat_ordinal=i)
               for i, role in enumerate(["chair", "member", "member"], 2)]
    f = reconstruct_features("2026-01-01", 30, {"judge_appointments": judges},
        {"judge_appointments": source(kind="show_penetapan")})
    assert f[FEATURES[5]] is None
    assert f["earliest_roster_date"] == "2026-01-02"
    assert f["earliest_roster_status"] == "inconsistent_or_partial_roster"
    assert panel_status([dict(role="single_judge", seat_ordinal=1)])[0] == 1
    assert panel_status([dict(role="chair", seat_ordinal=1), dict(role="member", seat_ordinal=1)])[0] is None


def test_no_features_on_or_after_target_day_and_no_epsilon_for_zero_day():
    f = reconstruct_features("2026-01-01", 0, {}, {}, endpoint_date="2026-01-01")
    assert all(f[name] is None for name in FEATURES)
    assert f["post_endpoint_features_blocked"] is True
    c = case(judgment_date="2026-01-01", event_observed=1, terminal_event_type="judgment")
    t = tables(c, decision_dates=[decision("2026-01-01")], source_status=[source("decision", "show_putusan")])
    out, _, _ = prepare_outcomes(t)
    assert out.iloc[0].duration_days == 0 and out.iloc[0].zero_day_event
    lm = reconstruct_landmarks(t, out, origins=(0,), evidence_freeze_utc=FREEZE)
    assert not lm.iloc[0].landmark_eligible


def test_distinct_endpoint_dates_are_not_automatically_minimized():
    c = case(judgment_date="2026-01-10", event_observed=1)
    sources = [source("d1", "show_putusan"), source("d2", "show_putusan")]
    d = [decision("2026-01-10", "d1"), decision("2026-01-12", "d2")]
    out, candidates = reconcile_endpoint(c, d, sources)
    assert out["endpoint_date"] is None
    assert out["endpoint_resolution"] == "conflicting_admissible_dates"
    assert len(candidates) == 3
    with pytest.raises(ValueError, match="first-target"):
        reconcile_endpoint(c, d, sources, adjudication=dict(accept=True, endpoint_date="2026-01-10", evidence="review-fixture"))


def test_future_vs_observation_and_before_registration_endpoint_rejected():
    s = source("decision", "show_putusan", observed="2026-01-05T12:00:00Z")
    out, evidence = reconcile_endpoint(case(), [decision("2026-01-10"), decision("2025-12-31")], [s])
    assert out["endpoint_date"] is None
    assert all(not row["admissible"] for row in evidence)
    assert any("after_or_missing_source_observation" in row["exclusion_reason"] for row in evidence)
    assert any("before_or_invalid_registration" in row["exclusion_reason"] for row in evidence)


def test_invalid_target_chronology_does_not_become_pending_censoring():
    listing = dict(case_id="synthetic", observed_at="2026-10-19T12:00:00Z", listing_status="Persidangan", source_path="synthetic-journal")
    t = tables(decision_dates=[decision("2025-12-31")], source_status=[source("decision", "show_putusan")], listing_observations=[listing])
    out, _, _ = prepare_outcomes(t)
    assert pd.isna(out.iloc[0].event_observed)
    assert "unresolved_explicit_target_evidence" in out.iloc[0].exclusion_reason


def test_casewide_detail_after_freeze_cannot_establish_agreement():
    c = case(judgment_date="2026-02-01", event_observed=1, casewide_evidence_under_freeze=False)
    out, evidence = reconcile_endpoint(c, [decision("2026-02-01")], [source("decision", "show_putusan")])
    assert out["endpoint_date"] is None
    assert any("casewide_detail_after_evidence_freeze" in r["exclusion_reason"] for r in evidence)


def test_process_only_endpoint_remains_unknown_despite_pending_status():
    listing = dict(listing_observation_id="l", case_id="synthetic", observed_at="2026-10-19T12:00:00Z", listing_status="Persidangan", source_path="synthetic-journal")
    t = tables(decision_dates=[decision("2026-02-01")], source_status=[source("decision", "show_putusan")], listing_observations=[listing])
    out, _, _ = prepare_outcomes(t)
    assert pd.isna(out.iloc[0].event_observed)
    assert "process_only_needs_adjudication" in out.iloc[0].exclusion_reason


def test_unresolved_terminal_type_allows_explicit_pending_but_missing_linkage_does_not():
    listing = dict(listing_observation_id="l", case_id="synthetic", observed_at="2026-01-10T01:00:00Z", listing_status="Persidangan", source_path="synthetic-journal")
    t = tables(listing_observations=[listing])
    out, _, pending = prepare_outcomes(t)
    assert out.iloc[0].event_observed == 0 and out.iloc[0].duration_days == 8
    assert out.iloc[0].analysis_end_date == "2026-01-09"
    assert pending.iloc[0].accepted
    t = tables(case(listing_detail_registration_match=None), listing_observations=[listing])
    out, _, _ = prepare_outcomes(t)
    assert pd.isna(out.iloc[0].event_observed)


def test_empty_decision_tab_failed_source_and_missing_endpoint_are_not_censoring():
    t = tables(source_status=[dict(source("decision", "show_putusan"), status="empty_response")])
    out, _, _ = prepare_outcomes(t)
    assert pd.isna(out.iloc[0].event_observed)
    assert not out.iloc[0].outcome_eligible


def test_fully_reconciled_first_event_after_cap_supports_administrative_censoring():
    c = case(judgment_date="2026-10-15", event_observed=1, terminal_event_type="judgment")
    t = tables(c, source_status=[source("decision", "show_putusan")], decision_dates=[decision("2026-10-15")])
    out, _, _ = prepare_outcomes(t)
    assert out.iloc[0].event_observed == 0
    assert out.iloc[0].analysis_end_date == "2026-10-14"
    assert out.iloc[0].endpoint_date == "2026-10-15"
    assert out.iloc[0].observation_basis == "admissible_first_target_after_study_end"


def test_null_process_court_type_is_unknown_not_contradiction():
    t = tables(case(judgment_date="2026-02-01", event_observed=1),
        source_status=[source("decision", "show_putusan")], decision_dates=[decision("2026-02-01")])
    t["cases"].loc[0, "court_type"] = None
    out, _, _ = prepare_outcomes(t)
    assert out.iloc[0].outcome_eligible
    t["cases"].loc[0, "registration_date"] = "2026-01-02"
    out, _, _ = prepare_outcomes(t)
    assert not out.iloc[0].outcome_eligible


def test_terminal_contradiction_and_ikrar_are_not_pending_followup():
    listing = dict(case_id="synthetic", observed_at="2026-10-19T12:00:00Z", listing_status="Persidangan", source_path="synthetic-journal")
    t = tables(case(history_terminal_marker=1), listing_observations=[listing])
    out, _, p = prepare_outcomes(t)
    assert pd.isna(out.iloc[0].event_observed) and not p.iloc[0].accepted
    t = tables(listing_observations=[dict(listing, listing_status="Penetapan Hari Sidang Ikrar Talak")])
    out, _, _ = prepare_outcomes(t)
    assert pd.isna(out.iloc[0].event_observed)


def test_landmark_event_at_s_excluded_event_at_s_plus_one_is_residual_one():
    for day, eligible in (("2026-01-31", False), ("2026-02-01", True)):
        t = tables(case(judgment_date=day, event_observed=1),
            source_status=[source("decision", "show_putusan")], decision_dates=[decision(day)])
        out, _, _ = prepare_outcomes(t)
        lm = reconstruct_landmarks(t, out, origins=(30,), evidence_freeze_utc=FREEZE)
        assert bool(lm.iloc[0].landmark_eligible) is eligible
        if eligible:
            assert lm.iloc[0].residual_duration_days == 1
            support = aggregate_support(lm, horizons=(1,))
            assert support.iloc[0].events_by_horizon == 1
            assert support.iloc[0].known_event_free_through_horizon == 0


def test_mixed_institution_level_not_automatically_validated():
    c = case(court_type="DILMILTI", court_level="appellate_and_first_instance", judgment_date="2026-02-01", event_observed=1)
    t = tables(c, source_status=[source("decision", "show_putusan")], decision_dates=[decision("2026-02-01")])
    out, _, _ = prepare_outcomes(t)
    assert out.iloc[0].outcome_eligible and not out.iloc[0].model_eligible

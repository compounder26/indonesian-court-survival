"""Small exact-count checks for the revised study's classification explorer."""
import json

import pandas as pd
import pytest

from court_survival.presentation.dictionary import (
    _Accumulator,
    _Bank,
    _assert_no_traffic_classification,
    _assert_study_rows,
    _definitions,
    _html,
)


def test_classification_keeps_rare_labels_and_missing_separate_in_every_group():
    labels = [f"Recorded classification {i:02}" for i in range(35)]
    frame = pd.DataFrame({
        "case_classification": labels + [labels[0], None, ""],
        "court_type": ["PA"] * 19 + ["PN"] * 19,
    })
    entry = {"case_classification": {"name": "case_classification", "unit_type": "category", "coverage": {}}}
    bank = _Bank(entry)
    # Aggregation must remain exact even when categories arrive in later chunks.
    bank.add("study filings", frame.iloc[:12], ["case_classification"], "one study filing")
    bank.add("study filings", frame.iloc[12:], ["case_classification"], "one study filing")
    bank.finish()
    groups = entry["case_classification"]["coverage"]["study filings"]["groups"]
    summary = groups["All rows"]
    assert summary["n"] == 38
    assert summary["observed"] == 36
    assert summary["missing"] == 2
    assert summary["distinct"] == 35
    assert len(summary["bars"]) == 35
    assert dict(summary["bars"])[labels[-1]] == 1
    assert sum(count for _, count in summary["bars"]) == summary["observed"]
    for group in groups.values():
        assert group["category_display"] == "all_observed"
        assert "other_category_count" not in group
        assert len(group["bars"]) == group["distinct"]
        assert "Other observed categories" not in dict(group["bars"])
        assert sum(count for _, count in group["bars"]) == group["observed"]


def test_unrelated_support_categories_keep_their_explicit_top_twelve_rule():
    acc = _Accumulator("category")
    acc.add(pd.Series([f"Source diagnostic {i}" for i in range(20)]))
    summary = acc.finish()
    assert summary["distinct"] == 20
    assert summary["other_category_count"] == 8
    assert summary["bars"][-1] == ["Other observed categories", 8]


@pytest.mark.parametrize("label", [
    "Perkara Lalu-Lintas", "Lalu Lintas", "Lalu-Lintas",
    "Lalu lintas dan Angkutan Jalan", "Lalu Lintas dan Angkutan Jalan",
    "  PERKARA  LALU\u2011LINTAS  ",
])
def test_dictionary_refuses_traffic_classifications_in_study_cache(label):
    with pytest.raises(ValueError, match="(?i)(traffic|lalu)"):
        _assert_no_traffic_classification(pd.DataFrame({"case_classification": ["Cerai Gugat", label]}))


def test_dictionary_accepts_missing_classification_without_inventing_a_label():
    _assert_no_traffic_classification(pd.DataFrame({"case_classification": ["Cerai Gugat", None, ""]}))
    acc = _Accumulator("category", all_categories=True)
    acc.add(pd.Series(["Cerai Gugat", None, ""]))
    summary = acc.finish()
    assert summary["bars"] == [["Cerai Gugat", 1]]
    assert summary["missing"] == 2


def test_dictionary_rejects_source_rows_from_filings_removed_by_cohort_filter():
    cases = pd.DataFrame({"case_id": ["kept"]})
    _assert_study_rows(pd.DataFrame({"case_id": ["kept", "kept"]}), cases, "synthetic", "typed rows")
    with pytest.raises(ValueError, match="outside the filtered study filings"):
        _assert_study_rows(pd.DataFrame({"case_id": ["kept", "excluded"]}), cases, "synthetic", "typed rows")
    with pytest.raises(ValueError, match="outside the filtered study filings"):
        _assert_study_rows(pd.DataFrame({"case_id": [None]}), cases, "synthetic", "typed rows")


def test_complete_classification_html_provides_search_clear_and_scroll_controls():
    page = _html()
    assert 'id="category-search"' in page
    assert 'id="category-reset"' in page
    assert 'id="category-status"' in page
    assert 'aria-label="Complete observed case-classification distribution"' in page
    assert "overflow-y:auto" in page
    assert "s.bars.filter" in page
    assert "Search filters the display only" in page
    assert "byId('category-search').value=''" in page


def test_excluded_filing_code_has_no_entry_option_or_description_in_html_payload():
    entries = _definitions({"context_features": ["court_name", "case_classification"], "process_features": []})
    assert "case_number_category" not in entries
    # Date-based construction and outcomes remain available as requested.
    assert {"registration_date", "registration_month", "scheduled_date", "endpoint_date", "event"} <= set(entries)
    page = _html().replace("__DATA__", json.dumps({"entries": entries}))
    assert "case_number_category" not in page


def hearing_entries_config():
    return {
        "context_features": ["court_name", "case_classification", "province", "branch", "court_class", "court_type", "court_level"],
        "process_features": [
            "all_ledger_income_idr_to_date", "all_ledger_outflow_idr_to_date", "all_ledger_transaction_count_to_date",
            "history_event_count_to_date", "past_scheduled_hearing_day_count", "past_scheduled_hearing_row_count",
            "earliest_day_recorded_judge_count", "all_ledger_refund_idr_to_date", "first_hearing_setting_delay_days",
        ],
    }


def test_hearing_entries_metadata_preserves_sixteen_authorized_predictor_concepts():
    cfg = hearing_entries_config()
    entries = _definitions(cfg)
    selected = {name for name, entry in entries.items() if entry["selected_predictor"]}
    assert selected == set(cfg["context_features"] + cfg["process_features"])
    assert len(selected) == 16
    assert "case_number_category" not in entries
    row = entries["past_scheduled_hearing_row_count"]
    assert row["display_name"] == "Recorded hearing entries to date"
    assert row["source"] == "hearing_schedule rows and scheduled_date (Tanggal Sidang)"
    assert "multiple entries on the same written hearing day" in row["timing_derivation"]
    assert "before any known endpoint" in row["timing_derivation"]
    assert "not actually held sessions" in row["timing_derivation"]
    assert "observed zero" in row["timing_derivation"]
    assert "unknown" in row["timing_derivation"]
    assert entries["selected_process_features_observed"]["domain"] == "integer 0–9"


def test_hearing_entry_coverage_distinguishes_observed_zero_from_unknown():
    entries = _definitions(hearing_entries_config())
    bank = _Bank(entries)
    bank.add("eligible origins", pd.DataFrame({"past_scheduled_hearing_row_count": [0, 2, None]}),
             ["past_scheduled_hearing_row_count"], "one eligible filing/checkpoint")
    bank.finish()
    stats = entries["past_scheduled_hearing_row_count"]["coverage"]["eligible origins"]["groups"]["All rows"]
    assert stats["observed"] == 2
    assert stats["missing"] == 1
    assert stats["zero_count"] == 1
    assert stats["min"] == 0
    assert stats["max"] == 2

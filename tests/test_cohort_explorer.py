"""Exact unique-filing denominators and structural missingness regressions."""
import json

import pandas as pd
import pytest

from court_survival.presentation.explorer import aggregate_cohort_views, aggregate_unit_counts, build_cohort_explorer, checkpoint_frame, enhanced_html


FEATURE = "all_ledger_income_idr_to_date"


def fixture_payload():
    entries = {}
    for name, unit in [("court_type", "category"), ("case_classification", "category"), ("event", "binary"), (FEATURE, "IDR")]:
        entries[name] = dict(name=name, unit_type=unit, selected_predictor=name != "event", coverage={},
                             meaning=name, role="audit", source="fixture", domain="observed", timing_derivation="dated", related="")
    return dict(entries=entries, selected_predictors=["court_type", "case_classification", FEATURE], case_count=6,
                landmark_rows=4, label="Fixture", evidence_freeze_utc="2026-10-21T00:00:00Z", study_end="2026-10-14")


def fixture_caches(tmp_path):
    folder = tmp_path / "constructed/0000"
    folder.mkdir(parents=True)
    outcomes = pd.DataFrame(dict(case_id=list("abcdef"), court_type=["PA"] * 6,
        case_classification=["Category " + x for x in "abcdef"], model_eligible=[True]*6,
        duration_days=[90,90,90,20,20,90], event=[1,0,1,1,0,0]))
    landmarks = outcomes.iloc[:3].copy()
    landmarks["origin_days"] = 30
    landmarks[FEATURE] = [0., None, None]
    landmarks["cost_transactions_source_id"] = ["known", None, "invalid"]
    later = landmarks.iloc[:1].copy(); later["origin_days"] = 60
    landmarks = pd.concat([landmarks, later], ignore_index=True)
    outcomes.to_parquet(folder / "outcomes.parquet", index=False)
    landmarks.to_parquet(folder / "landmarks.parquet", index=False)
    return outcomes, landmarks


def test_exact_registration_and_checkpoint_denominators(tmp_path):
    fixture_caches(tmp_path)
    counts = aggregate_unit_counts(tmp_path, expected_counts={"registration":6,"30":3,"60":1,"combined":4})
    assert counts["applicability"]["30"] == {"eligible":3,"judged":1,"followup_ended":1,"unsupported":1}
    data = aggregate_cohort_views(tmp_path, {"origins_days":[30,60]}, fixture_payload(),
                                  {"registration":6,"30":3,"60":1,"combined":4})
    maps = data["cohort_views"]["populations"]
    s = data["entries"][FEATURE]["coverage"][maps["registration"]["30"]]["groups"]["All rows"]
    assert (s["n"], s["observed"], s["zero_count"], s["missing"], s["not_applicable"]) == (6,1,1,2,3)
    assert sorted(s["not_applicable_reasons"].values()) == [1,1,1]
    assert list(s["missing_reasons"].values()) == [1,1]
    assert s["missing_percent"] == 33.3333
    assert s["n"] == s["observed"] + s["missing"] + s["invalid"] + s["not_applicable"]
    c = data["entries"]["case_classification"]["coverage"][maps["registration"]["60"]]["groups"]["All rows"]
    assert c["n"] == c["distinct"] == len(c["bars"]) == 6
    combined = data["entries"][FEATURE]["coverage"][maps["checkpoint"]["combined"]]["groups"]["All rows"]
    assert combined["n"] == 4
    assert data["cohort_views"]["totals"]["unique_checkpoint_filings"] == 3
    assert "case_id" not in data["entries"]
    assert "known" not in json.dumps(data["cohort_views"])


def test_duplicate_checkpoint_and_cross_chunk_cases_fail(tmp_path):
    outcomes, landmarks = fixture_caches(tmp_path)
    with pytest.raises(ValueError, match="uniquely"):
        checkpoint_frame(outcomes, pd.concat([landmarks, landmarks.iloc[:1]]), 30, [FEATURE])
    other = tmp_path / "constructed/0001"
    other.mkdir()
    outcomes.to_parquet(other / "outcomes.parquet")
    landmarks.to_parquet(other / "landmarks.parquet")
    with pytest.raises(ValueError, match="Duplicate filing"):
        aggregate_cohort_views(tmp_path, {"origins_days":[30,60]}, fixture_payload())


def test_bad_expected_counts_and_traffic_fail(tmp_path):
    outcomes, _ = fixture_caches(tmp_path)
    with pytest.raises(ValueError, match="Expected registration"):
        aggregate_cohort_views(tmp_path, {"origins_days":[30,60]}, fixture_payload(), {"registration":7})
    outcomes.loc[0, "case_classification"] = "Lalu Lintas"
    outcomes.to_parquet(tmp_path / "constructed/0000/outcomes.parquet")
    with pytest.raises(ValueError):
        aggregate_cohort_views(tmp_path, {"origins_days":[30,60]}, fixture_payload())


def test_controls_preserve_search_filter_and_no_combined_unique_view(tmp_path):
    fixture_caches(tmp_path)
    data = aggregate_cohort_views(tmp_path, {"origins_days":[30,60]}, fixture_payload())
    html = enhanced_html(data)
    for selector in ['id="observation-unit"', 'id="checkpoint"', 'id="predictors-only"', 'id="search"', 'id="category-search"']:
        assert selector in html
    assert "unit==='checkpoint'?['combined']:[]" in html
    assert "eligible-source missing + structurally not applicable" in html
    assert "__DATA__" not in html


def test_builder_refuses_partial_construction_before_writing(tmp_path):
    (tmp_path / "construction_receipt.json").write_text('{"status":"running"}')
    with pytest.raises(ValueError, match="completed construction"):
        build_cohort_explorer(tmp_path, {})
    assert not (tmp_path / "dictionary/explorer.html").exists()

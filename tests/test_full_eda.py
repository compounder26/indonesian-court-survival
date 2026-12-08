"""Conservation, cohort-boundary and zero/missing semantics of the visual atlas."""
import numpy as np
import pandas as pd
import pytest

from court_survival.presentation.eda import (
    CONTEXT, PROCESS_LABELS, _count_matrix, _feature_summary, _labels, _traffic_mask,
    _validate_frames, explore_visual_subset,
)


def fixtures():
    outcomes = pd.DataFrame({
        "case_id": ["a", "b", "c", "d"],
        "court_name": ["Court A", "Court A", "Court B", None],
        "court_type": ["PA", "PA", "PN", "PN"],
        "court_level": ["first_instance"] * 4,
        "case_classification": ["Cerai Gugat", "Cerai Talak", "Class rare", None],
        "province": ["Aceh", "Aceh", "Banten", None],
        "branch": ["agama", "agama", "umum", "umum"],
        "court_class": ["II", "II", "IA", None],
        "registration_date": ["2026-01-02", "2026-06-01", "2026-08-01", "2026-10-01"],
        "population_group": ["PA|first_instance", "PA|first_instance", "PN|first_instance", "PN|first_instance"],
        "model_eligible": [True, True, True, False], "outcome_eligible": [True, True, True, False],
        "event": [1, 0, 1, np.nan], "duration_days": [25, 80, 40, np.nan],
        "outcome_state": ["observed_event", "justified_censor", "observed_event", "unknown_or_conflicting"],
        "observation_basis": ["explicit", "listing", "explicit", "unknown"],
        "endpoint_resolution": ["agreed", "none", "agreed", "conflict"],
        "partition": ["train", "train", "test", "test"],
        "analysis_end_date": ["2026-01-27", "2026-08-20", "2026-09-10", None],
    })
    landmarks = outcomes.iloc[[1, 2]].copy()
    landmarks["origin_days"] = 30
    landmarks["residual_days"] = [50, 10]
    for feature in PROCESS_LABELS:
        landmarks[feature] = [0., np.nan]
    landmarks["past_scheduled_hearing_row_count"] = [2., 4.]
    cfg = {"context_features": CONTEXT, "process_features": list(PROCESS_LABELS),
           "origins_days": [30, 60], "registration_start": "2026-01-01", "registration_end": "2026-10-14"}
    return cfg, outcomes, landmarks


def test_frozen_province_map_uses_current_study_input():
    from court_survival.presentation.eda import _province_map
    from court_survival.runtime import ROOT
    import matplotlib.pyplot as plt
    map_source = ROOT / 'data/adjudications/big_province_polygons.json'
    if not map_source.is_file():
        pytest.skip('The full-source EDA map is supplied separately from the replication bundle')
    geography = pd.DataFrame({'filings':[2], 'institutions':[1]}, index=['Aceh'])
    figure, source = _province_map(geography)
    assert source['path'] == str(map_source)
    assert source['unmapped_province_filings'] == 0
    plt.close(figure)


def test_figure_source_links_resolve_to_the_actual_written_tables(tmp_path, monkeypatch):
    import court_survival.runtime as runtime
    from court_survival.presentation.eda import _figure_source_tables
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    out = tmp_path/'outputs'
    cfg = {'output_path':str(out), 'config_sha256':'fixture', 'run_scope':'fixture', 'mode':'fixture'}
    (tmp_path/'requirements.lock').write_text('fixture')
    written = runtime.numerical_output(cfg, 'eda_counts_court_type', pd.DataFrame({'n':[1]}), 'fixture')
    links = _figure_source_tables(out, ['counts_court_type'])
    assert len(links) == 1 and (out/links[0]) == written
    assert (out/links[0]).is_file()


def test_traffic_variants_are_rejected_before_plotting():
    labels = pd.Series(["Perkara Lalu-Lintas", " PERKARA  LALU LINTAS ", "Perkara Lalu–Lintas", "Lalu lintas", "Cerai Gugat", None])
    assert _traffic_mask(labels).tolist() == [True, True, True, True, False, False]
    cfg, outcomes, landmarks = fixtures()
    outcomes.loc[0, "case_classification"] = "Perkara Lalu-Lintas"
    with pytest.raises(ValueError, match="excluded.*construction"):
        _validate_frames(cfg, outcomes, landmarks)


def test_complete_matrix_preserves_rare_and_missing_classifications():
    # More than a common display page/top-N boundary; the singleton tail remains.
    labels = [f"Class {i:03d}" for i in range(101)] + [None, ""]
    frame = pd.DataFrame({"case_classification": labels, "court_type": ["PA"] * len(labels)})
    matrix = _count_matrix(frame, "case_classification", "court_type")
    assert len(matrix) == 102
    assert matrix.loc["Class 100", "PA"] == 1
    assert matrix.loc["Unknown / unassigned", "PA"] == 2
    assert matrix.to_numpy().sum() == len(labels)
    with pytest.raises(AssertionError, match="lost filtered filings"):
        _count_matrix(frame, "case_classification", "court_type", row_order=["Class 000"])


def test_nonblank_exact_source_classifications_are_not_silently_merged():
    values = _labels(pd.Series(["A", " A ", "  ", None]))
    assert values.tolist() == ["A", " A ", "Unknown / unassigned", "Unknown / unassigned"]
    frame = pd.DataFrame({"classification": values, "type": ["PA"] * 4})
    matrix = _count_matrix(frame, "classification", "type")
    assert matrix.loc["A", "PA"] == matrix.loc[" A ", "PA"] == 1


def test_zero_and_missing_keep_distinct_denominators_and_exact_quantiles():
    frame = pd.DataFrame({"population_group": ["PA"] * 5, "origin_days": [30] * 5,
                          "value": [0., 0., 10., 100., np.nan]})
    summary = _feature_summary(frame, ["value"]).iloc[0]
    assert summary.n_origins == 5
    assert summary.observed == 4
    assert summary.zero == 2
    assert summary.positive == 2
    assert summary.missing == 1
    assert summary.missing + summary.zero + summary.positive == summary.n_origins
    assert summary["median"] == 5.
    assert summary["q75"] == 32.5


def test_subset_exploration_uses_exact_approved_context_and_keeps_all_labels():
    _, outcomes, _ = fixtures()
    selected = explore_visual_subset(outcomes, {"court_type": "PA", "province": ["Aceh"]})
    assert selected["filings"] == 2
    assert selected["recorded_institution_name_type_pairs"] == 1
    assert len(selected["counts"]["case_classification"]) == 2
    assert "case_id" not in selected["counts"]
    with pytest.raises(ValueError, match="approved context"):
        explore_visual_subset(outcomes, {"case_number_category": "Pdt.G"})
    assert explore_visual_subset(outcomes, {"case_classification": "Missing class"})["filings"] == 0


def test_validation_accepts_only_unique_filtered_eligible_origins():
    cfg, outcomes, landmarks = fixtures()
    _validate_frames(cfg, outcomes, landmarks)
    with pytest.raises(ValueError, match="not unique"):
        _validate_frames(cfg, outcomes, pd.concat([landmarks, landmarks]))
    outcomes.loc[outcomes.case_id.eq("b"), "model_eligible"] = False
    with pytest.raises(ValueError, match="model-ineligible"):
        _validate_frames(cfg, outcomes, landmarks)


def test_selected_predictors_are_exactly_the_current_sixteen():
    cfg, outcomes, landmarks = fixtures()
    assert len(CONTEXT) + len(PROCESS_LABELS) == 16
    assert PROCESS_LABELS["past_scheduled_hearing_row_count"] == "Recorded hearing entries to date"
    _validate_frames(cfg, outcomes, landmarks)
    cfg["process_features"] = [name for name in PROCESS_LABELS if name != "past_scheduled_hearing_row_count"]
    with pytest.raises(ValueError, match="nine process predictors"):
        _validate_frames(cfg, outcomes, landmarks)
    cfg["process_features"] = list(PROCESS_LABELS) + ["case_number_category"]
    with pytest.raises(ValueError, match="nine process predictors"):
        _validate_frames(cfg, outcomes, landmarks)

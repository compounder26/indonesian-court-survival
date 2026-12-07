"""Metric identities and paired uncertainty on controlled survival data."""
import numpy as np
import pandas as pd
import pytest

from court_survival.pooled.dataset import task_frames
from court_survival.pooled.metrics import (
    evaluate_task, paired_brier_bootstrap, score_brier_horizon, score_survival, survival_target,
)


def config():
    return {
        "study_end": "2026-10-14", "seed": 20261022,
        "support": {"min_horizon_events": 1, "min_horizon_controls": 1,
                    "minimum_G": .1, "min_effective_n": 1, "max_ipcw_weight": 10,
                    "min_courts": 5},
        "metrics": {"days": [5, 10, 20, 30], "primary_horizon": 30,
                    "censoring_reference": "evaluation", "sensitivity_censoring_reference": "development"},
        "resources": {"bootstrap_replicates": 20},
    }


def test_brier_and_auc_use_survival_with_correct_orientation():
    frame = pd.DataFrame({"event": [1, 1, 1, 1], "residual_days": [2, 3, 40, 50]})
    p = np.array([[0.0], [0.0], [1.0], [1.0]])
    result = score_survival(frame, frame, p, [30], config())
    assert result["scores"].iloc[0].brier == 0
    assert result["scores"].iloc[0].auc == 1
    assert result["integrated"].iloc[0].concordance_ipcw > .5
    assert np.isnan(result["integrated"].iloc[0].integrated_brier)


def test_fast_brier_matches_library_under_censoring():
    from sksurv.metrics import brier_score
    rng = np.random.default_rng(20261022)
    frame = pd.DataFrame({"event": rng.integers(0, 2, 400), "residual_days": rng.integers(1, 80, 400)})
    survival = rng.uniform(.05, .95, len(frame))
    actual = score_brier_horizon(frame, frame, survival, 30, config())
    y = survival_target(frame)
    expected = brier_score(y, y, survival[:, None], [30])[1][0]
    assert actual["supported"]
    np.testing.assert_allclose(actual["brier"], expected, rtol=1e-12)


def test_unsupported_horizons_suppress_scores_and_ibs():
    frame = pd.DataFrame({"event": [1, 1, 0, 1], "residual_days": [10, 20, 40, 50]})
    result = score_survival(frame, frame, np.full((4, 4), .5), [5, 10, 20, 30], config())
    first = result["scores"].iloc[0]
    assert not first.supported and np.isnan(first.brier) and "insufficient_cases" in first.reason
    assert np.isnan(result["integrated"].iloc[0].integrated_brier)


def test_all_censored_and_empty_cohorts_are_explicitly_unsupported():
    frame = pd.DataFrame({"event": [0, 0], "residual_days": [10, 40]})
    for part in (frame, frame.iloc[:0]):
        result = score_survival(part, part, np.full((len(part), 1), .5), [30], config())
        assert not result["scores"].supported.any()
        assert result["scores"].brier.isna().all()


def test_constant_risk_reference_has_half_auc_and_one_calibration_bin():
    frame = pd.DataFrame({"event": [1] * 80, "residual_days": [3] * 40 + [40] * 40})
    result = score_survival(frame, frame, np.full((80, 1), .5), [30], config())
    assert result["scores"].iloc[0].auc == .5
    assert result["scores"].iloc[0].brier == .25
    assert result["integrated"].iloc[0].concordance_ipcw == .5
    assert len(result["calibration"]) == 1
    assert result["calibration"].iloc[0].interval_method == "within_bin_KM_log_log_95pct"


def test_exact_day30_events_are_cases_for_brier_but_excluded_from_uno_tau30():
    frame = pd.DataFrame({"event": [1, 1, 0, 0], "residual_days": [30, 30, 40, 50]})
    result = score_survival(frame, frame, np.array([[.1], [.2], [.8], [.9]]), [30], config())
    assert result["support"].iloc[0].cases == 2
    np.testing.assert_allclose(result["scores"].iloc[0].brier, .025)
    assert np.isnan(result["integrated"].iloc[0].concordance_ipcw)
    assert result["errors"].metric.eq("uno_c").any()


def test_daily_ibs_matches_library_integration_over_declared_range():
    from sksurv.metrics import integrated_brier_score
    frame = pd.DataFrame({"event": [1] * 60, "residual_days": np.tile([2, 15, 45], 20)})
    times = np.arange(5, 31)
    p = np.tile(np.exp(-times / 40), (len(frame), 1))
    result = score_survival(frame, frame, p, times, config())
    y = survival_target(frame)
    np.testing.assert_allclose(result["integrated"].iloc[0].integrated_brier,
                               integrated_brier_score(y, y, p, times), rtol=1e-12)
    assert result["integrated"].iloc[0].ibs_start == 5
    assert result["integrated"].iloc[0].ibs_end == 30


def test_survival_target_refuses_unknown_events_and_nonpositive_time():
    with pytest.raises(ValueError, match="binary"):
        survival_target(pd.DataFrame({"event": [np.nan], "residual_days": [4]}))
    with pytest.raises(ValueError, match="positive"):
        survival_target(pd.DataFrame({"event": [1], "residual_days": [0]}))


def prediction_fixture():
    n = 40
    frame = pd.DataFrame({
        "case_id": [f"test{i:03}" for i in range(n)], "event": [1] * n,
        "residual_days": np.tile([3, 12, 25, 45], n // 4),
        "court_type": "PN", "court_name": np.repeat([f"court{i}" for i in range(5)], 8),
        "population_group": "PN|first_instance", "origin_days": 30,
        "partition": "test", "registration_date": "2026-01-01",
    })
    train = frame.copy().assign(case_id=lambda z: "train_" + z.case_id, partition="train")
    # Late filings remain in the common survival scoring cohort.
    late = frame.iloc[[0]].assign(case_id="late", registration_date="2026-09-01")
    frame = pd.concat([frame, late, train], ignore_index=True)
    cfg = config()
    frames = task_frames(frame, "PN", 30, cfg)
    predictions = []
    for family, arm in [("cox", "context"), ("cox", "process"), ("km", "reference")]:
        for t in cfg["metrics"]["days"]:
            row = frames["test"].copy()
            row["family"], row["arm"], row["time"] = family, arm, t
            row["survival"] = .8 - .01 * t
            predictions.append(row)
    return frames, pd.concat(predictions, ignore_index=True), cfg


def test_models_use_identical_cases_and_censoring_references():
    frames, predictions, cfg = prediction_fixture()
    result = evaluate_task(frames, predictions.sample(frac=1, random_state=3), cfg)
    assert set(result["metrics"].n) == {41}
    assert set(result["metrics"].all_eligible_test_n) == {41}
    assert set(result["metrics"].censoring_reference) == {"evaluation", "development"}
    assert set(result["paired_comparisons"].estimate) == {0}
    assert set(result["paired_comparisons"].lower) == {0}
    assert set(result["paired_comparisons"].upper) == {0}
    assert set(result["paired_comparisons"].successful_resamples) == {20}


def test_missing_prediction_does_not_silently_change_shared_cohort():
    frames, predictions, cfg = prediction_fixture()
    predictions = predictions.loc[~(predictions.arm.eq("context") & predictions.case_id.eq("test000"))]
    with pytest.raises(ValueError, match="identical eligible test"):
        evaluate_task(frames, predictions, cfg)


def test_saved_labels_must_match_canonical_test_rows():
    frames, predictions, cfg = prediction_fixture()
    predictions.loc[predictions.case_id.eq("test000"), "event"] = 0
    with pytest.raises(ValueError, match="event"):
        evaluate_task(frames, predictions, cfg)


def test_paired_court_resampling_recomputes_censoring_and_is_reproducible():
    from sksurv.metrics import brier_score
    frames, _, cfg = prediction_fixture()
    frame = frames["test_evaluation"].copy()
    # Censoring differs across courts, so a single fixed G is not enough.
    frame.loc[frame.court_name.eq("court0") & frame.residual_days.eq(12), "event"] = 0
    p = {"cox__process": np.linspace(.2, .9, len(frame)),
         "cox__context": np.full(len(frame), .6), "km__reference": np.full(len(frame), .5)}
    comparisons = [("cox", "process_minus_context", "cox__process", "cox__context")]
    first = paired_brier_bootstrap(frame, p, comparisons, cfg)
    second = paired_brier_bootstrap(frame, p, comparisons, cfg)
    pd.testing.assert_frame_equal(first["samples"], second["samples"])
    clusters = sorted(frame.court_name.unique())
    rng = np.random.default_rng(cfg["seed"])
    picked = rng.integers(0, len(clusters), len(clusters))
    positions = np.concatenate([np.flatnonzero(frame.court_name.to_numpy() == clusters[i]) for i in picked])
    y = survival_target(frame.iloc[positions])
    values = [brier_score(y, y, p[name][positions, None], [30])[1][0] for name in ("cox__process", "cox__context")]
    np.testing.assert_allclose(first["samples"].iloc[0].difference, values[0] - values[1], rtol=1e-12)


def test_insufficient_courts_reports_no_manufactured_interval():
    frames, predictions, cfg = prediction_fixture()
    cfg["support"]["min_courts"] = 6
    result = evaluate_task(frames, predictions, cfg)
    assert not result["paired_comparisons"].supported.any()
    assert result["paired_comparisons"].lower.isna().all()
    assert result["paired_comparisons"].reason.str.contains("insufficient_courts").all()


def test_fewer_than_80_percent_supported_draws_suppresses_interval():
    frame = pd.DataFrame({"case_id": [f"case{i}" for i in range(50)],
                          "court_name": np.repeat([f"court{i}" for i in range(5)], 10),
                          "event": 1, "residual_days": [3] * 10 + [45] * 40})
    cfg = config()
    cfg["resources"]["bootstrap_replicates"] = 200
    p = {"process": np.full(50, .4), "context": np.full(50, .5)}
    result = paired_brier_bootstrap(frame, p, [("cox", "process_minus_context", "process", "context")], cfg)
    row = result["summary"].iloc[0]
    assert row.successful_resamples < 160
    assert len(result["failures"]) == 200 - row.successful_resamples
    assert not row.supported and np.isnan(row.lower) and np.isnan(row.upper)
    assert row.reason == "insufficient_supported_bootstrap_draws"

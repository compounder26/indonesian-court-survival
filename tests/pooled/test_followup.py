"""Catch horizon leakage, unsupported tails and saved-model prediction drift."""
import numpy as np
import pandas as pd
import pytest

from court_survival.pooled import followup
from court_survival.pooled.metrics import survival_target


def config():
    return {"support": {"min_horizon_events": 1, "min_horizon_controls": 1,
                        "minimum_G": .1, "min_effective_n": 1, "max_ipcw_weight": 10},
            "metrics": {"primary_horizon": 30}}


def test_followup_window_stops_at_unsupported_tail_without_dropping_cases():
    frame = pd.DataFrame({"event": [True, True, False, False],
                          "residual_days": [2., 20., 40., 50.]})
    cfg = config()
    cfg["support"]["minimum_G"] = .6
    times, support = followup.followup_window(frame, frame, cfg, model_end=100)
    np.testing.assert_array_equal(times, np.arange(5, 40))
    assert support.loc[support.time.eq(40), "reason"].iloc[0] == "censoring_positivity_failure"
    assert set(support.n) == {4}


def test_full_followup_concordance_includes_late_events_but_day30_does_not():
    frame = pd.DataFrame({"event": [True] * 4, "residual_days": [10., 20., 40., 50.]})
    risk = np.array([4., 3., 1., 2.])
    s30 = np.array([.1, .2, .8, .9])
    times = np.arange(5, 50)
    p = np.tile(np.exp(-times / 35), (4, 1))
    result, daily = followup.score_followup(frame, p, times, risk, s30, config())
    assert result["harrell_c_tau30"] == 1.
    assert result["harrell_c_followup"] == pytest.approx(5 / 6)
    assert result["events_after_day30"] == 2
    assert result["n"] == 4 and len(daily) == 45
    assert result["maximum_observed_residual_days"] == 50


def test_followup_curve_metrics_and_uno_match_native_estimators():
    from sksurv.metrics import integrated_brier_score, cumulative_dynamic_auc, concordance_index_ipcw
    frame = pd.DataFrame({"event": [True, False, True, True, False, True],
                          "residual_days": [2., 15., 20., 35., 50., 60.]})
    times = np.arange(5, 46)
    risk = np.array([6., 2., 5., 4., 1., 3.])
    p = np.exp(-risk[:, None] * times[None, :] / 100)
    s30 = np.exp(-risk * .3)
    result, daily = followup.score_followup(frame, p, times, risk, s30, config())
    y = survival_target(frame)
    assert result["followup_ibs"] == pytest.approx(integrated_brier_score(y, y, p, times))
    auc = cumulative_dynamic_auc(y, y, 1-p, times)[0]
    assert result["followup_mean_auc"] == pytest.approx(np.trapezoid(auc, times) / 40)
    assert result["uno_c_followup"] == pytest.approx(concordance_index_ipcw(y, y, risk, tau=45)[0])
    assert result["followup_start"] == 5 and result["followup_end"] == 45
    assert daily.time.max() == 45


def test_saved_daily_auc_weighting_matches_native_mean():
    from sksurv.metrics import cumulative_dynamic_auc
    from court_survival.pooled.display import survival_weighted_auc
    frame = pd.DataFrame({"event": [True, False, True, True, False, True],
                          "residual_days": [2., 15., 20., 35., 50., 60.]})
    times = np.arange(5., 46.)
    risk = np.array([2., 6., 5., 1., 4., 3.])
    predictions = 1 - np.exp(-risk[:, None] * times / 100)
    y = survival_target(frame)
    auc, mean = cumulative_dynamic_auc(y, y, predictions, times)
    assert survival_weighted_auc(frame, times, auc) == pytest.approx(mean)
    assert mean != pytest.approx(np.trapezoid(auc, times) / (times[-1] - times[0]))


def test_no_supported_interval_leaves_curve_metrics_unavailable():
    frame = pd.DataFrame({"event": [False, False], "residual_days": [20., 50.]})
    times, support = followup.followup_window(frame, frame, config(), model_end=50)
    assert len(times) == 0 and not support.supported.any()
    result, _ = followup.score_followup(frame, np.empty((2, 0)), times,
                                       np.zeros(2), np.ones(2), config())
    assert np.isnan(result["followup_ibs"])
    assert np.isnan(result["harrell_c_followup"])
    assert np.isnan(result["uno_c_followup"])


def test_exact_day30_event_is_excluded_from_restricted_harrell():
    frame = pd.DataFrame({"event": [True, True, True], "residual_days": [10., 30., 40.]})
    result, _ = followup.score_followup(frame, np.full((3, 2), .5), [5, 35],
                                       [3., 1., 2.], [.1, .9, .2], config())
    assert result["harrell_c_tau30"] == 1.
    assert result["harrell_c_followup"] == pytest.approx(2 / 3)


def test_comparison_renders_two_four_panel_windows_with_distinct_metrics():
    from bs4 import BeautifulSoup
    from court_survival.pooled.display import render_window_comparison
    rows = [dict(scope="complete_case", origin_days=day, specification=spec, family=family,
                 arm="context" if day == 0 else "process", evaluation_group="ALL", n=40,
                 brier=.2, auc=.7, uno_c_tau30_excludes_exact30=.65, harrell_c_tau30=.66,
                 followup_ibs=.22, followup_mean_auc=.72, harrell_c_followup=.68,
                 uno_c_followup=.67, followup_start=5, followup_end=100)
            for day in (0, 15, 30, 45, 60) for spec in ("full", "reduced") for family in ("cox", "rsf")]
    frame = pd.DataFrame(rows)
    soup = BeautifulSoup(render_window_comparison(frame, frame), "html.parser")
    grids = soup.select(".plot-grid")
    assert len(grids) == 2
    assert [len(g.select("figure")) for g in grids] == [4, 4]
    assert len({f["id"] for f in soup.select("figure")}) == 8
    assert "30 days" in soup.select("h3")[0].get_text()
    assert "follow-up" in soup.select("h3")[1].get_text()
    assert all(img["src"].startswith("data:image/png;base64,") for img in soup.select("img"))


def test_comparison_adds_weighted_and_daily_auc_plots():
    from bs4 import BeautifulSoup
    from court_survival.pooled.display import render_window_comparison
    frame = pd.DataFrame([dict(scope='complete_case', origin_days=0, specification='full',
        family='cox', arm='context', evaluation_group='ALL', n=40, brier=.2, auc=.7,
        uno_c_tau30_excludes_exact30=.65, harrell_c_tau30=.66, followup_ibs=.22,
        followup_mean_auc=.72, followup_weighted_auc=.68, harrell_c_followup=.68,
        uno_c_followup=.67, followup_start=5, followup_end=6)])
    daily = pd.DataFrame([dict(scope='complete_case', origin_days=0, specification='full',
        family='cox', arm='context', evaluation_group='ALL', time=t, auc=a)
        for t, a in [(5, .6), (6, .7)]])
    soup = BeautifulSoup(render_window_comparison(frame, frame, daily=daily), 'html.parser')
    assert soup.select_one('#metric-followup-followup_weighted_auc')
    assert len(soup.select('figure[id^="auc-daily-"]')) == 5
    assert 'survival-weighted mean' in soup.get_text()


@pytest.mark.parametrize("family", ["cox", "rsf"])
def test_saved_encoder_and_model_reproduce_curves_and_native_risk(tmp_path, family):
    import joblib
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from court_survival.pooled.encoding import ExpandedEncoder, CONTEXT, PROCESS
    frame = pd.DataFrame({"event": np.tile([True, True, False], 20),
                          "residual_days": np.arange(1, 61, dtype=float),
                          "history_event_count_to_date": np.tile(np.arange(10), 6)})
    for field in CONTEXT:
        frame[field] = "constant"
    for field in PROCESS:
        if field not in frame:
            frame[field] = 0.
    encoder = ExpandedEncoder("process").fit(frame)
    x = encoder.transform(frame)
    y = survival_target(frame)
    if family == "cox":
        est = CoxnetSurvivalAnalysis(alphas=[.1], l1_ratio=1e-6, fit_baseline_model=True).fit(x.toarray(), y)
        fit = {"estimator": est, "alpha": .1}
        expected_risk = est.predict(x.toarray(), alpha=.1)
    else:
        est = RandomSurvivalForest(n_estimators=5, min_samples_leaf=5, random_state=3).fit(x, y)
        fit = {"estimator": est}
        expected_risk = est.predict(x)
    model = dict(fit=fit, family=family, encoder=encoder, names=encoder.names_)
    path = tmp_path/"model.joblib"
    joblib.dump(model, path)
    times = np.array([5., 30., 55.])
    matrix, risk = followup._predict_saved(joblib.load(path), frame, times)
    curves = est.predict_survival_function(x.toarray() if family == "cox" else x)
    expected = np.array([[curve(t) for t in times] for curve in curves])
    np.testing.assert_allclose(matrix, expected, atol=1e-12)
    np.testing.assert_allclose(risk, expected_risk, atol=1e-12)


def test_followup_window_stays_inside_model_support():
    frame = pd.DataFrame({"event": [True] * 4, "residual_days": [2., 20., 40., 80.]})
    times, _ = followup.followup_window(frame, frame, config(), model_end=35)
    assert times[0] == 5 and times[-1] == 34

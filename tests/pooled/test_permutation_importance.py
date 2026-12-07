"""Guard native concordance, whole-predictor shuffling and encoded-field scope."""
import numpy as np
import pandas as pd
import pytest
from sksurv.ensemble import RandomSurvivalForest

from court_survival.pooled.encoding import ExpandedEncoder, centered_gram
from court_survival.pooled.metrics import survival_target


def test_importance_ranks_signal_and_matches_native_score_without_mutating_model():
    from court_survival.presentation.importance import _forest_risk, forest_importance
    rng = np.random.default_rng(29)
    n = 120
    frame = pd.DataFrame({
        "court_type": "PA", "province": "P", "court_name": "Court",
        "court_class": np.tile(["A", "B", "C"], n // 3),
        "case_classification": rng.choice(["X", "Y"], n),
        "event": True,
    })
    frame["residual_days"] = frame.court_class.map({"A": 5., "B": 40., "C": 90.}) + rng.uniform(0, 3, n)
    encoder = ExpandedEncoder("context").fit(frame)
    x = encoder.transform(frame)
    y = survival_target(frame)
    forest = RandomSurvivalForest(n_estimators=12, min_samples_leaf=3, random_state=4).fit(x, y)
    model = dict(encoder=encoder, names=encoder.names_, family="rsf", fit={"estimator": forest})
    before = forest.predict(x)
    np.testing.assert_allclose(_forest_risk(forest)(x), before, rtol=1e-13, atol=1e-12)
    table, baseline = forest_importance(model, frame, n_repeats=5, random_state=9)
    assert baseline == pytest.approx(forest.score(x, y))
    assert set(table.source_feature) == {"court_class", "case_classification"}
    assert table.iloc[0].source_feature == "court_class"
    assert table.iloc[0].importances_mean > .2
    assert table.importances_std.ge(0).all()
    np.testing.assert_array_equal(forest.predict(x), before)
    repeated, _ = forest_importance(model, frame, n_repeats=5, random_state=9)
    pd.testing.assert_frame_equal(table, repeated)

    # Fields absent from an encoder view must not acquire invented importance.
    partial_encoder = encoder.subset(["court_class"], centered_gram(encoder._raw_transform(frame)))
    partial_forest = RandomSurvivalForest(n_estimators=8, random_state=4).fit(partial_encoder.transform(frame), y)
    partial_model = dict(encoder=partial_encoder, names=partial_encoder.names_, family="rsf", fit={"estimator": partial_forest})
    result, _ = forest_importance(partial_model, frame, n_repeats=3, random_state=9)
    assert result.source_feature.tolist() == ["court_class"]


def test_no_predictor_forest_has_no_invented_importances():
    from court_survival.presentation.importance import forest_importance
    frame = pd.DataFrame({"event": [True, True, False], "residual_days": [1., 2., 3.]})
    table, baseline = forest_importance(
        {"names": [], "fit": {"computational_zero_column": True}}, frame)
    assert table.empty
    assert baseline == .5


def test_individual_permutation_swaps_only_actual_reference_and_target():
    from court_survival.presentation.importance import individual_importance
    from sksurv.metrics import concordance_index_censored

    frame = pd.DataFrame({"court_type": "PA", "province": "P", "court_name": "Court",
        "court_class": ["A", "A", "A", "B", "B", "C"], "case_classification": "X",
        "event": [True, True, True, False, True, True], "residual_days": [4., 5., 6., 2., 2., 1.]})
    encoder = ExpandedEncoder("context").fit(frame)
    model = {"encoder": encoder, "names": encoder.names_}

    def predict(x):
        assert np.all(np.asarray(x.sum(axis=1)).ravel() <= 1)
        return np.asarray(x @ np.array([1., 2.])).ravel()

    evaluation = frame.assign(court_class=["A", "unseen", "A", "B", "B", "C"])
    result = individual_importance(model, evaluation, predict, n_repeats=7, random_state=13)
    b = result.set_index("encoded_feature").loc["category__court_class=B"]
    assert b.n_target == 2 and b.n_reference == 2
    y = survival_target(evaluation)
    score = lambda risk: concordance_index_censored(y["event"], y["time"], risk)[0]
    baseline = score(predict(encoder.transform(evaluation)))
    expected = []
    positions = [0, 2, 3, 4]
    values = evaluation.court_class.to_numpy()[positions]
    rng = np.random.default_rng(13)
    for _ in range(7):
        modified = evaluation.copy()
        modified.loc[positions, "court_class"] = rng.permutation(values)
        expected.append(baseline - score(predict(encoder.transform(modified))))
    assert b.importances_mean == pytest.approx(np.mean(expected))
    assert b.importances_std == pytest.approx(np.std(expected))


def test_grouped_wald_order_survives_p_value_underflow():
    from court_survival.presentation.importance_comparison import _source_evidence

    # For χ² with two df the survival probability is exp(-statistic / 2).
    # With four df it is exp(-statistic / 2) * (1 + statistic / 2).
    table = pd.DataFrame({"wald_chi2": [2000., 2010., np.nan], "df": [2, 4, 4]})
    scores = _source_evidence(table)
    assert scores[0] == pytest.approx(1000.)
    assert scores[1] == pytest.approx(1005. - np.log1p(1005.))
    assert np.isnan(scores[2])

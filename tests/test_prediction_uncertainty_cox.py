"""Independent weighted-objective checks for joint Cox prediction influence."""
import numpy as np
import pandas as pd
import pytest
from scipy import optimize, sparse


def _fixture():
    rng = np.random.default_rng(723)
    x = rng.normal(size=(18, 2)) + [2., -1.]
    frame = pd.DataFrame(dict(
        event=[1, 1, 0, 1, 0, 1] * 3,
        residual_days=[2, 3, 3, 5, 7, 9, 2, 4, 6, 6, 8, 10, 3, 4, 4, 7, 9, 11],
        court_type="PA", court_name=np.repeat(["A", "B", "C"], 6),
        registration_date=pd.Timestamp("2026-01-01") + pd.to_timedelta([0, 8, 9, 16, 17, 18] * 3, unit="D")))
    return x, frame


def _objective(beta, x, frame, weights, ridge):
    """Deliberately simple, independent weighted Breslow mean objective."""
    event = frame.event.to_numpy(bool)
    time = frame.residual_days.to_numpy(float)
    risk = np.exp(x @ beta)
    value = 0.
    score = np.zeros(x.shape[1])
    for i in np.flatnonzero(event):
        at_risk = time >= time[i]
        total = np.dot(weights[at_risk], risk[at_risk])
        average = np.sum(weights[at_risk, None] * risk[at_risk, None] * x[at_risk], axis=0) / total
        value += weights[i] * (x[i] @ beta - np.log(total))
        score += weights[i] * (x[i] - average)
    return -value / weights.sum() + .5 * ridge * np.dot(beta, beta), -score / weights.sum() + ridge * beta


def _weighted_fit(x, frame, weights, ridge, center, times):
    result = optimize.minimize(lambda b: _objective(b, x, frame, weights, ridge),
        np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-11})
    # BFGS objective precision alone leaves gradient noise that is magnified
    # by the finite difference; independently solve the score to machine scale.
    refined = optimize.root(lambda b: _objective(b, x, frame, weights, ridge)[1], result.x, tol=1e-11)
    assert np.linalg.norm(refined.fun) < 1e-12
    beta = refined.x
    risk = np.exp((x - center) @ beta)
    duration = frame.residual_days.to_numpy(float)
    event = frame.event.to_numpy(bool)
    hazard = np.array([sum(weights[(duration == t) & event].sum() /
        np.dot(weights[duration >= t], risk[duration >= t])
        for t in np.unique(duration[event]) if t <= query) for query in times])
    return beta, np.log(hazard)


def test_joint_covariance_matches_finite_weighted_refits_with_penalty_and_court_centering():
    # A missing baseline term/cross-covariance, ridge normalization, or size-weighted
    # within-court centering changes the independently refitted covariance here.
    from court_survival.uncertainty.cox import prepare_influence
    x, frame = _fixture()
    times = np.array([3., 6., 10.])
    center, ridge = x.mean(axis=0), .08
    beta, log_baseline = _weighted_fit(x, frame, np.ones(len(x)), ridge, center, times)
    fit = dict(coefficients=beta, alpha=ridge, l1_ratio=0.)
    state = prepare_influence(fit, sparse.csr_matrix(x), frame, times)
    epsilon = 2e-4
    derivatives = []
    for i in range(len(x)):
        weights = np.ones(len(x)); weights[i] += epsilon
        upper = np.r_[_weighted_fit(x, frame, weights, ridge, center, times)]
        weights[i] -= 2 * epsilon
        lower = np.r_[_weighted_fit(x, frame, weights, ridge, center, times)]
        derivatives.append((upper - lower) / (2 * epsilon))
    derivatives = np.asarray(derivatives)
    block = np.array([0, 1, 1, 2, 2, 2, 3, 4, 4, 5, 5, 5, 6, 7, 7, 8, 8, 8])
    block_influence = np.array([derivatives[block == j].sum(axis=0) for j in range(9)])
    for start in (0, 3, 6):
        total = block_influence[start:start+3].sum(axis=0).copy()
        block_influence[start:start+3] -= np.array([1, 2, 3])[:, None] * total / 6
    expected = block_influence.T @ block_influence
    np.testing.assert_allclose(state["center"], center, atol=1e-14)
    np.testing.assert_allclose(state["log_baseline"], log_baseline, atol=1e-10)
    np.testing.assert_allclose(state["cov_beta"], expected[:2, :2], rtol=2e-4, atol=2e-7)
    np.testing.assert_allclose(state["cov_beta_log_baseline"], expected[:2, 2:], rtol=2e-4, atol=2e-7)
    np.testing.assert_allclose(state["var_log_baseline"], np.diag(expected)[2:], rtol=2e-4, atol=2e-7)
    assert state["metadata"]["court_count"] == 3
    assert state["metadata"]["block_count"] == 9
    assert state["metadata"]["point_score_norm"] > .1


def test_full_breslow_score_trace_matches_independent_case_weight_derivatives():
    from court_survival.uncertainty.cox import _breslow_blocks
    x, frame = _fixture()
    beta = np.array([.3, -.1])
    terms = _breslow_blocks(sparse.csr_matrix(x), frame.event.to_numpy(bool),
        frame.residual_days.to_numpy(float), beta, np.array([3., 6.]), np.arange(len(x)))
    expected = []
    epsilon = 1e-5
    for i in range(len(x)):
        weights = np.ones(len(x)); weights[i] += epsilon
        _, up = _objective(beta, x, frame, weights, 0.)
        # Undo mean normalization; this derivative includes every risk-set term.
        upper = -up * weights.sum()
        weights[i] -= 2 * epsilon
        _, low = _objective(beta, x, frame, weights, 0.)
        lower = -low * weights.sum()
        expected.append((upper - lower) / (2 * epsilon))
    np.testing.assert_allclose(terms["raw_score"], expected, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(terms["raw_score"].sum(axis=0), terms["point_score"], atol=1e-12)
    normalized = terms["raw_score"] - terms["point_score"] / len(x)
    np.testing.assert_allclose(normalized.sum(axis=0), 0., atol=1e-12)


def test_unpenalized_one_feature_baseline_and_profiles_match_native_breslow():
    from court_survival.uncertainty.cox import prepare_influence
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv
    rng = np.random.default_rng(319)
    x = (rng.normal(size=180) + 3)[:, None]
    failure = np.ceil(rng.exponential(size=180) * 10 * np.exp(-.4*x[:, 0])) + 1
    censor = rng.integers(4, 35, 180)
    event, time = failure <= censor, np.minimum(failure, censor)
    native = CoxPHSurvivalAnalysis(alpha=0., ties="breslow", tol=1e-12).fit(x, Surv.from_arrays(event, time))
    frame = pd.DataFrame(dict(event=event, residual_days=time, court_type="PA",
        court_name=np.resize(["A", "B", "C"], len(x)),
        registration_date=pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(len(x)) % 50, unit="D")))
    times = np.array([0., 1., 3., 7.])
    state = prepare_influence(dict(coefficients=native.coef_, alpha=0., l1_ratio=0.), x, frame, times)
    for profile in np.array([[2.], [3.], [4.]]):
        ours = np.exp(-np.exp(state["log_baseline"] + (profile-state["center"]) @ native.coef_))
        # Native StepFunction clips queries before its first endpoint to that
        # endpoint. The study's predict_matrix explicitly returns S=1 there.
        index = np.searchsorted(native.unique_times_, times, side="right")-1
        curve = native.predict_survival_function(profile[None], return_array=True)[0]
        expected = np.where(index >= 0, curve[np.maximum(index, 0)], 1.)
        np.testing.assert_allclose(ours, expected, atol=1e-12)
    assert state["pre_event_mask"].tolist() == [True, True, False, False]
    assert np.all(state["var_log_baseline"][:2] == 0.)
    assert np.all(state["cov_beta_log_baseline"][:, :2] == 0.)


def test_substantial_l1_is_rejected_instead_of_silently_using_gaussian_covariance():
    from court_survival.uncertainty.cox import prepare_influence
    x, frame = _fixture()
    with pytest.raises(ValueError, match="L1"):
        prepare_influence(dict(coefficients=np.zeros(2), alpha=.01, l1_ratio=.5), x, frame, [3., 6.])


def test_single_block_courts_are_reported_as_degenerate_not_relabelled_as_robust():
    from court_survival.uncertainty.cox import prepare_influence
    x, frame = _fixture()
    frame["registration_date"] = "2026-01-01"
    beta, _ = _weighted_fit(x, frame, np.ones(len(x)), .08, x.mean(0), [3., 6.])
    result = prepare_influence(dict(coefficients=beta, alpha=.08, l1_ratio=0.), x, frame, [3., 6.])
    assert result["metadata"]["courts_with_one_block"] == 3
    np.testing.assert_allclose(result["cov_beta"], 0., atol=1e-28)
    np.testing.assert_allclose(result["var_log_baseline"], 0., atol=1e-28)


def test_timezone_aware_filing_blocks_match_jakarta_calendar_days():
    from court_survival.uncertainty.cox import prepare_influence
    from court_survival.uncertainty.resampling import block_weights
    x, frame = _fixture()
    # Each pair straddles Jakarta midnight at the absolute-week boundary while
    # remaining on the same UTC day. There are four local weeks per court.
    dates = [f"2026-01-{day:02d}T{hour}:00:00Z"
             for day in (7, 14, 21) for hour in (16, 18)] * 3
    frame["registration_date"] = pd.to_datetime(dates, utc=True)
    local = frame.copy()
    local["registration_date"] = frame.registration_date.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
    beta, _ = _weighted_fit(x, frame, np.ones(len(x)), .08, x.mean(0), [3., 6.])
    fit = dict(coefficients=beta, alpha=.08, l1_ratio=0.)
    expected = prepare_influence(fit, x, local, [3., 6.])
    actual = prepare_influence(fit, x, frame, [3., 6.])
    assert actual["metadata"]["block_count"] == expected["metadata"]["block_count"] == 12
    for key in ("cov_beta", "cov_beta_log_baseline", "cov_log_baseline", "var_log_baseline"):
        np.testing.assert_array_equal(actual[key], expected[key])
    np.testing.assert_array_equal(block_weights(frame, 2), block_weights(local, 2))

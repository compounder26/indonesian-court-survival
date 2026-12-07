"""Exact weighted Cox objective, native parity, and optimizer failure checks."""
import numpy as np
import pytest
from scipy import optimize, sparse


def _sample():
    rng = np.random.default_rng(914)
    x = rng.normal(size=(180, 6))
    x[rng.random(x.shape) < .35] = 0.
    failure = np.ceil(rng.exponential(size=len(x))*15*np.exp(-x @ np.array([.4, -.3, 0, .2, 0, 0])))+1
    censor = rng.integers(7, 50, len(x))
    return sparse.csr_matrix(x), np.minimum(failure, censor), failure <= censor


def _explicit_loss(beta, x, time, event, weight):
    eta = np.asarray(x @ beta).ravel()
    value = sum(weight[i]*(np.log(np.sum(weight[time >= time[i]]*np.exp(eta[time >= time[i]])))-eta[i])
                for i in np.flatnonzero(event & (weight > 0)))
    return value/weight.sum()


def test_weighted_tied_breslow_objective_and_gradient_match_independent_definition():
    from court_survival.uncertainty.cox_weighted import WeightedBreslow
    x, time, event = _sample()
    weight = np.resize([0., .4, 1., 2., 3.5], len(time))
    beta = np.array([.3, -.2, .1, .4, -.1, .05])
    objective = WeightedBreslow(x, time, event, weight)
    value, gradient = objective.value_gradient(beta)
    assert abs(value-_explicit_loss(beta, x, time, event, weight)) < 1e-12
    numerical = optimize._numdiff.approx_derivative(
        lambda b: _explicit_loss(b, x, time, event, weight), beta, method="3-point").ravel()
    np.testing.assert_allclose(gradient, numerical, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("mixing", [1e-6, .5, 1.])
def test_unity_weights_match_native_coefficients_and_absolute_survival(mixing):
    from court_survival.pooled.cox import fit_cox_path
    from court_survival.uncertainty.cox_weighted import fit_one
    x, time, event = _sample()
    native = fit_cox_path(x, event, time, [.025], l1_ratio=mixing)[0]
    # The saved beta is a public, ordinary initial value for this separate solver.
    state = fit_one(native, x, time, event, np.ones(len(time)), np.arange(1,31))
    np.testing.assert_allclose(state["coefficient"], native["coefficients"], atol=2e-4, rtol=2e-4)
    profiles = x[:3].toarray()
    expected = native["estimator"].predict_survival_function(profiles, alpha=.025, return_array=True)
    index = np.searchsorted(native["estimator"].unique_times_, np.arange(1,31), side="right")-1
    expected = np.where(index[None] >= 0, expected[:, np.maximum(index, 0)], 1.)
    ours = np.exp(-np.exp(state["log_baseline"][None]+(profiles@state["coefficient"])[:, None]))
    np.testing.assert_allclose(ours, expected, atol=3e-5, rtol=3e-5)
    assert state["kkt_scaled_max"] <= 2e-5


def test_integer_weights_match_literal_row_replication_in_native_elastic_fit():
    from court_survival.pooled.cox import fit_cox_path
    from court_survival.uncertainty.cox_weighted import fit_one
    x, time, event = _sample()
    weight = np.resize([1, 2, 3], len(time))
    index = np.repeat(np.arange(len(time)), weight)
    point = fit_cox_path(x, event, time, [.025], l1_ratio=.5)[0]
    native = fit_cox_path(x[index], event[index], time[index], [.025], l1_ratio=.5)[0]
    state = fit_one(point, x, time, event, weight, np.arange(1,31))
    np.testing.assert_allclose(state["coefficient"], native["coefficients"], atol=2e-4, rtol=2e-4)
    function = native["estimator"].predict_cumulative_hazard_function(np.zeros((1,x.shape[1])),alpha=.025)[0]
    query = np.arange(1,31)
    expected = np.where(query < function.x[0], 0., function(np.maximum(query,function.x[0])))
    np.testing.assert_allclose(np.exp(state["log_baseline"]), expected, atol=3e-5, rtol=3e-5)


def test_kkt_uses_l1_subgradient_at_zero_and_reports_scaled_violation():
    from court_survival.uncertainty.cox_weighted import _kkt
    beta = np.array([.2, -.4, 0.])
    assert _kkt(beta, np.array([-.1,.1,.05]), .1, np.ones(3)) == (0., 0.)
    raw, scaled = _kkt(beta, np.array([-.1,.1,.15]), .1, np.array([1.,1.,10.]))
    assert raw == pytest.approx(.05)
    assert scaled == pytest.approx(.5)


def test_iteration_limited_nonconverged_fit_is_rejected():
    from court_survival.uncertainty.cox_weighted import fit_one
    x, time, event = _sample()
    with pytest.raises(RuntimeError, match="converg|KKT"):
        fit_one(dict(coefficients=np.zeros(x.shape[1]), alpha=1e-6, l1_ratio=.5),
                x, time, event, np.ones(len(time)), np.arange(1,31), maxiter=1)


@pytest.mark.parametrize("mixing", [.5, 1.])
@pytest.mark.parametrize("scenario", ["independent", "shared_week"])
def test_weak_penalty_fractional_draws_polish_to_strict_kkt_after_function_stop(mixing, scenario):
    # Seed71 previously produced a relative-function stop with scaled KKT up to
    # 8.7e-4; all three declared draws must meet the unchanged strict threshold.
    from court_survival.uncertainty import simulation
    from court_survival.uncertainty.cox_weighted import fit_one
    from court_survival.uncertainty.resampling import block_weights
    from court_survival.pooled.cox import fit_cox_path
    config = simulation.protocol(datasets=1, replicates=3, seed=71, seconds=45, n=160, trees=3)["config"]
    sample = simulation.generate_sample("cox", scenario, 0, config)
    x, frame = sample["x"], sample["frame"]
    point = fit_cox_path(x, frame.event, frame.residual_days, [1e-5], l1_ratio=mixing)[0]
    original = point["coefficients"].copy()
    for replicate in range(3):
        weights = block_weights(frame, replicate, seed=1080, block_days=7)
        result = fit_one(point, x, frame.residual_days, frame.event, weights, np.arange(1.,61.))
        assert result["kkt_scaled_max"] <= 2e-5
        assert np.isfinite(result["coefficient"]).all()
        assert np.all(np.diff(result["log_baseline"]) >= 0)
        np.testing.assert_array_equal(point["coefficients"], original)

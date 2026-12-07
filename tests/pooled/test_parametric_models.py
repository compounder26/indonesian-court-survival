"""Independent probability, likelihood and regression checks on synthetic data."""
import numpy as np
import pytest
from scipy import sparse, stats
from scipy.optimize._numdiff import approx_derivative


def api():
    from court_survival.parametric import distributions, models
    return distributions, models


@pytest.mark.parametrize('family,parameters,reference', [
    ('exponential', [3.], stats.expon(scale=np.exp(3.))),
    ('weibull', [3., np.log(1.7)], stats.weibull_min(1.7, scale=np.exp(3.))),
    ('loglogistic', [3., np.log(1.7)], stats.fisk(1.7, scale=np.exp(3.))),
    ('lognormal', [3., np.log(.8)], stats.lognorm(.8, scale=np.exp(3.))),
    ('gamma', [3., np.log(1.7)], stats.gamma(1.7, scale=np.exp(3.))),
    ('gompertz', [3., np.log(.7)], stats.gompertz(.7, scale=np.exp(3.))),
])
def test_baseline_matches_independent_scipy_probabilities(family, parameters, reference):
    d, _ = api()
    time = np.geomspace(.1, 300, 33)
    hazard, log_hazard, *_ = d.baseline(family, np.log(time), np.array(parameters))
    # SciPy's Gompertz logsf/logpdf underflow through an intermediate sf.
    # Compare the finite reference domain; the separate tail test covers ours.
    finite = np.isfinite(reference.logsf(time)) & np.isfinite(reference.logpdf(time))
    np.testing.assert_allclose(-hazard[finite], reference.logsf(time)[finite], atol=1e-9)
    np.testing.assert_allclose((log_hazard-hazard)[finite], reference.logpdf(time)[finite], atol=1e-9)


@pytest.mark.parametrize('q', [-1.2, -.3, .3, 1.2])
def test_generalized_gamma_matches_stacy_transform_for_both_shape_signs(q):
    d, _ = api()
    time = np.geomspace(1, 150, 21)
    mu, sigma = 3., .8
    k = q**-2
    reference = stats.gengamma(k, q/sigma, scale=np.exp(mu-sigma*np.log(k)/q))
    h, logh, *_ = d.baseline('generalized_gamma', np.log(time), np.array([mu, np.log(sigma), q]))
    np.testing.assert_allclose(-h, reference.logsf(time), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(logh-h, reference.logpdf(time), atol=1e-9)


@pytest.mark.parametrize('structure', ['ph', 'aft'])
@pytest.mark.parametrize('family', ['exponential', 'weibull', 'loglogistic', 'lognormal', 'gamma', 'generalized_gamma', 'gompertz'])
def test_censored_likelihood_gradient_including_shape_and_sparse_predictors(family, structure):
    d, m = api()
    rng = np.random.default_rng(421)
    x = sparse.csr_matrix(rng.normal(size=(41, 3)))
    time = rng.uniform(1, 90, 41)
    event = rng.random(41) < .65
    theta = d.initial(family, time, event)
    if family == 'generalized_gamma':
        theta[-1] = -.4
    parameters = np.r_[theta, [.12, -.08, .04]]
    function = m.objective(family, structure, x, time, event, alpha=.003)
    value, gradient = function(parameters)
    numerical = approx_derivative(lambda p: function(p)[0], parameters, method='3-point').ravel()
    assert np.isfinite(value)
    np.testing.assert_allclose(gradient, numerical, atol=2e-5, rtol=3e-4)


def test_censored_exponential_recovers_closed_form_mle_and_uses_pending_cases():
    _, m = api()
    time = np.array([1., 2., 3., 4., 5.])
    event = np.array([1, 0, 1, 0, 1], bool)
    model = m.fit('exponential', 'aft', sparse.csr_matrix((5, 0)), time, event, alpha=0)
    np.testing.assert_allclose(np.exp(model['baseline'][0]), 5., rtol=1e-6)
    assert model['n'] == 5 and model['events'] == 3
    np.testing.assert_allclose(model['log_likelihood'], 3*np.log(.2)-3, atol=1e-7)


def test_ph_hazard_ratios_and_aft_time_rescaling_are_exact():
    d, m = api()
    baseline = np.array([np.log(40), np.log(1.3)])
    x = sparse.csr_matrix([[0.], [1.]])
    times = np.array([10., 20., 40.])
    model = dict(family='loglogistic', structure='ph', baseline=baseline, coefficients=np.array([np.log(2)]))
    curves = m.predict(model, x, times)
    np.testing.assert_allclose(curves[1], curves[0]**2, atol=1e-12)
    model['structure'] = 'aft'
    curves = m.predict(model, x, times)
    reference = stats.fisk(1.3, scale=40).sf(times/2)
    np.testing.assert_allclose(curves[1], reference, atol=1e-12)


def test_invalid_outcomes_and_unconverged_iterations_cannot_be_successes():
    _, m = api()
    x = sparse.csr_matrix(np.arange(20.)[:, None]/20)
    with pytest.raises(ValueError):
        m.fit('weibull', 'aft', x, np.arange(1., 21), np.zeros(20, bool), alpha=.001)
    with pytest.raises(ValueError):
        m.fit('weibull', 'aft', x, np.arange(1., 21), np.ones(20, bool), alpha=.001, maxiter=1)


def test_survival_predictions_remain_finite_monotone_in_extreme_tails():
    d, m = api()
    for family in d.FAMILIES:
        theta = d.initial(family, np.array([10., 20., 30.]), np.ones(3, bool))
        for structure in ('ph', 'aft'):
            model = dict(family=family, structure=structure, baseline=theta, coefficients=np.array([.1]))
            prediction = m.predict(model, sparse.csr_matrix([[0.], [1.]]), np.geomspace(.001, 1e8, 51))
            assert np.isfinite(prediction).all()
            assert ((prediction >= 0) & (prediction <= 1)).all()
            assert (np.diff(prediction, axis=1) <= 1e-12).all()


def test_optimizer_preconditioning_preserves_censored_exponential_group_mle():
    _, m = api()
    # The rare group has rate 1/100; the common group has rate 1.
    # Rescaling optimization coordinates must not change the statistical model.
    x = sparse.csr_matrix(np.r_[np.zeros(1990), np.ones(10)][:, None])
    time = np.r_[np.ones(1990), np.full(10,100.)]
    event = np.ones(2000, bool)
    model = m.fit('exponential','ph',x,time,event,alpha=0,precondition=True,maxiter=100)
    np.testing.assert_allclose(model['baseline'],[0.],atol=1e-5)
    np.testing.assert_allclose(model['coefficients'],[np.log(.01)],atol=1e-4)

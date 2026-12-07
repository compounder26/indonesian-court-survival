"""Native Coxnet fitting, Breslow curvature and public prediction parity."""
import numpy as np
from scipy import sparse
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.linear_model.coxph import CoxPHOptimizer
from sksurv.util import Surv

from court_survival.pooled.cox import fit_cox


def sample():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(150, 8))
    x[rng.random(x.shape) < .6] = 0
    return x, rng.random(150) < .75, rng.integers(1, 40, 150).astype(float)


def test_fitted_coxnet_and_predictions_match_public_library():
    x, event, time = sample()
    fit = fit_cox(sparse.csr_matrix(x), event, time, .025)
    assert isinstance(fit['estimator'], CoxnetSurvivalAnalysis)
    native = CoxnetSurvivalAnalysis(alphas=[.025], l1_ratio=1e-6, normalize=False,
        fit_baseline_model=True, tol=1e-9, max_iter=100000).fit(x, Surv.from_arrays(event, time))
    np.testing.assert_allclose(fit['coefficients'], native.coef_[:, 0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        fit['estimator'].predict_survival_function(x[:7], alpha=fit['alpha'], return_array=True),
        native.predict_survival_function(x[:7], return_array=True), rtol=1e-10)
    assert fit['ties'] == 'breslow'


def test_smooth_penalized_covariance_matches_native_breslow_information():
    # A /n error, Efron substitution or omission of the ridge fraction fails.
    x, event, time = sample()
    fit = fit_cox(sparse.csr_matrix(x), event, time, .025)
    native = CoxPHOptimizer(x, event, time, np.full(x.shape[1], .025*(1-1e-6)*len(x)), 'breslow')
    native.update(fit['coefficients'])
    np.testing.assert_allclose(fit['covariance'], np.linalg.inv(native.hessian*len(x)), rtol=2e-11, atol=1e-12)
    assert 'L1' in fit['uncertainty']


def test_penalty_path_predicts_each_alpha_from_one_native_fit():
    from court_survival.pooled.cox import fit_cox_path
    x, event, time = sample()
    fits = fit_cox_path(sparse.csr_matrix(x), event, time, [.1, .01])
    assert fits[0]['estimator'] is fits[1]['estimator']
    assert [f['alpha'] for f in fits] == [.1, .01]
    assert not np.allclose(fits[0]['coefficients'], fits[1]['coefficients'])

import numpy as np
import pytest

from court_survival.uncertainty.bands import bootstrap_band, gaussian_critical, monotone_closure


def test_shape_closure_preserves_every_monotone_curve_already_in_band():
    lo, hi = monotone_closure([.2,.3,.1], [.9,.95,.6])
    np.testing.assert_allclose(lo, [.3,.3,.1])
    np.testing.assert_allclose(hi, [.9,.9,.6])
    for curve in ([.8,.7,.5], [.5,.4,.2]):
        assert np.all(lo <= curve) and np.all(curve <= hi)


def test_zero_bootstrap_variance_at_positive_times_is_not_certainty():
    point = np.array([1.,.8,0.])
    lo, hi, meta = bootstrap_band(np.tile(point, (199,1)), point, .95)
    np.testing.assert_array_equal(lo, np.zeros(3))
    np.testing.assert_array_equal(hi, np.ones(3))
    assert meta['unidentified_time_count'] == 3


def test_bootstrap_band_contains_marginal_percentile_limits():
    rng = np.random.default_rng(43)
    draws = np.exp(-rng.lognormal(-2,.4, size=(199,1))*np.arange(1,21))
    point = np.exp(-np.exp(-2)*np.arange(1,21))
    lo, hi, meta = bootstrap_band(draws, point, .95)
    marginal = np.quantile(draws, [.025,.975], axis=0, method='weibull')
    assert np.all(lo <= marginal[0]+1e-12)
    assert np.all(hi >= marginal[1]-1e-12)
    assert np.all(lo <= point) and np.all(point <= hi)
    assert meta['critical_value'] > 0


def test_gaussian_critical_respects_joint_covariance_and_rejects_non_psd():
    one = gaussian_critical(np.ones((3,3)), .95, draws=1999, seed=44)
    independent = gaussian_critical(np.eye(3), .95, draws=1999, seed=44)
    assert 1.95 <= one < 2.1
    assert independent > one+.2
    with pytest.raises(ValueError, match='positive semidefinite'):
        gaussian_critical(np.array([[1,2],[2,1]]), .95)


def test_probability_supremum_union_does_not_depend_on_tiny_local_scale():
    from court_survival.uncertainty.bands import bootstrap_band
    rng=np.random.default_rng(312)
    draws=np.column_stack([np.clip(.8+rng.normal(0,.1,199),.55,.99),
                           np.clip(.1+rng.normal(0,.002,199),0,.2)])
    point=np.array([.8,.1])
    lo,hi,meta=bootstrap_band(draws,point,.95)
    critical=np.quantile(np.max(abs(draws-point),axis=1),.95,method='weibull')
    assert hi[1] >= point[1]+critical-1e-12
    assert lo[1] == 0
    assert meta['probability_supremum_critical']==pytest.approx(critical)

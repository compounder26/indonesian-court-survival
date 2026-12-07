"""Full AFT curvature and stratified-cluster covariance, using native scores."""
import copy

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from court_survival.parametric import models
from court_survival.uncertainty import aft


@pytest.fixture
def data():
    rng = np.random.default_rng(503)
    sizes = np.array([12, 16, 20, 10, 14, 24])
    group = np.repeat(np.arange(6), sizes)
    x = sparse.csr_matrix(rng.normal(size=(len(group), 2)))
    latent = np.exp(2.5 + x @ [.2, -.1] + rng.logistic(size=len(group)) / 2)
    censor = rng.uniform(8, 35, len(group))
    frame = pd.DataFrame(dict(court_type='PA', court_name=np.where(group < 3, 'Court A', 'Court B'),
        registration_date=pd.Timestamp('2026-01-01') + pd.to_timedelta(7 * (group % 3), unit='D'),
        event=latent <= censor, residual_days=np.minimum(latent, censor)))
    point = models.fit('loglogistic', 'aft', x, frame.residual_days, frame.event, .04)
    return point, x, frame, group, sizes


@pytest.mark.parametrize('weighted', [False, True])
def test_exact_observed_bread_matches_native_objective_gradient_derivatives(data, weighted):
    fit, x, frame, group, sizes = data
    weights = np.array([2, 1, 0, 0, 1, 2])[group] if weighted else np.ones(len(frame))
    trial = copy.deepcopy(fit)
    trial['baseline'] += [.12, -.06]
    trial['coefficients'] += [.05, -.07]
    theta = models.parameters(trial)
    function = models.objective('loglogistic', 'aft', x, frame.residual_days, frame.event, trial['alpha'], weights)
    columns = []
    for j in range(len(theta)):
        delta = np.eye(len(theta))[j] * 2e-5
        columns.append((function(theta + delta)[1] - function(theta - delta)[1]) / 4e-5)
    expected = np.column_stack(columns) * weights.sum()
    actual = aft.observed_hessian(trial, x, frame.residual_days, frame.event, weights)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-8)
    np.testing.assert_array_equal(actual, actual.T)


def test_penalty_curvature_uses_weighted_sample_size_only_on_beta(data):
    fit, x, frame, group, sizes = data
    weights = np.array([2, 1, 0, 0, 1, 2])[group]
    unpenalized = dict(fit, alpha=0.)
    actual = aft.observed_hessian(fit, x, frame.residual_days, frame.event, weights)
    base = aft.observed_hessian(unpenalized, x, frame.residual_days, frame.event, weights)
    np.testing.assert_allclose(actual - base, np.diag([0, 0, 1, 1]) * weights.sum() * fit['alpha'], atol=1e-12)


def native_block_scores(fit, x, frame, group, sizes):
    theta = models.parameters(fit)
    scores = []
    for g, size in enumerate(sizes):
        chosen = group == g
        fn = models.objective('loglogistic', 'aft', x[chosen], frame.residual_days[chosen], frame.event[chosen], 0.)
        scores.append(-size * fn(theta)[1])
    return np.array(scores)


@pytest.mark.parametrize('multiplicities', [np.ones(6, int), np.array([2, 1, 0, 0, 1, 2])])
def test_cluster_covariance_matches_native_score_and_literal_bootstrap_multiplicity(data, multiplicities):
    point, x, frame, group, sizes = data
    weights = multiplicities[group]
    keep = weights > 0
    fit = models.fit('loglogistic', 'aft', x[keep], frame.residual_days[keep], frame.event[keep],
        point['alpha'], weights=weights[keep], initial=models.parameters(point))
    scores = native_block_scores(fit, x, frame, group, sizes)
    penalty = np.r_[0., 0., fit['alpha'] * fit['coefficients']]
    phi = scores - sizes[:, None] * penalty
    meat = np.zeros((4, 4))
    wrong_squared = np.zeros_like(meat)
    for selected in (slice(0, 3), slice(3, 6)):
        m = multiplicities[selected]
        centered = phi[selected] - (m @ phi[selected]) / 3
        meat += 3 / 2 * (centered.T * m) @ centered
        wrong_squared += 3 / 2 * (centered.T * m**2) @ centered
    bread = aft.observed_hessian(fit, x, frame.residual_days, frame.event, weights)
    inverse = np.linalg.inv(bread)
    result = aft.cluster_covariance(fit, x, frame, weights)
    np.testing.assert_allclose(result['covariance'], inverse @ meat @ inverse, atol=1e-12, rtol=1e-10)
    assert result['covariance'].dtype == np.float64
    assert np.linalg.eigvalsh(result['covariance']).min() >= -1e-12
    assert result['diagnostics']['weighted_n'] == weights.sum()
    assert result['diagnostics']['bread_rank'] == 4
    if not np.all(multiplicities == 1):
        assert np.linalg.norm(result['covariance'] - inverse @ wrong_squared @ inverse) > 1e-4


@pytest.mark.parametrize('bad', ['fractional', 'row_variant', 'wrong_total', 'negative'])
def test_covariance_rejects_weights_that_are_not_stratified_block_counts(data, bad):
    fit, x, frame, group, sizes = data
    weights = np.ones(len(frame))
    if bad == 'fractional':
        weights[group == 0], weights[group == 1] = 1.5, .5
    elif bad == 'row_variant':
        weights[0] = 0
    elif bad == 'wrong_total':
        weights[group == 0] = 2
    else:
        weights[group == 0], weights[group == 1] = -1, 3
    with pytest.raises(ValueError, match='multiplicit|block|nonnegative'):
        aft.cluster_covariance(fit, x, frame, weights)


def test_only_structural_unpenalized_location_nullspace_is_reduced(data):
    point, x, frame, group, sizes = data
    singular_x = sparse.csr_matrix(np.column_stack([x.toarray()[:, 0], x.toarray()[:, 0]]))
    fit = dict(point, alpha=0.)
    result = aft.cluster_covariance(fit, singular_x, frame)
    null = result['null_basis']
    assert null.shape == (4, 1)
    np.testing.assert_allclose(null[1], 0, atol=1e-14)
    design = sparse.hstack([np.ones((len(frame), 1)), singular_x], format='csr')
    np.testing.assert_allclose(design @ null[[0, 2, 3]], 0, atol=1e-12)
    assert result['information_projection'].shape == (3, 4)
    penalized = aft.cluster_covariance(dict(fit, alpha=.04), singular_x, frame)
    assert penalized['null_basis'].shape == (4, 0)
    assert penalized['information_projection'].shape == (4, 4)


def test_singleton_stratum_and_boundary_fit_are_explicit_failures(data):
    fit, x, frame, group, sizes = data
    one_block = frame.copy()
    one_block['registration_date'] = pd.Timestamp('2026-01-01')
    with pytest.raises(ValueError, match='two|blocks'):
        aft.cluster_covariance(fit, x, one_block)
    with pytest.raises(ValueError, match='bound'):
        aft.cluster_covariance(dict(fit, boundary_parameters=[0]), x, frame)


def test_opt_in_fixed_singletons_contribute_no_resampling_variation_and_are_disclosed(data):
    fit, x, frame, group, sizes = data
    mixed = frame.copy()
    mixed.loc[group < 3, 'registration_date'] = pd.Timestamp('2026-01-01')
    result = aft.cluster_covariance(fit, x, mixed, singleton_policy='condition_fixed')
    scores = native_block_scores(fit, x, frame, group, sizes)
    phi = scores - sizes[:, None] * np.r_[0., 0., fit['alpha'] * fit['coefficients']]
    centered = phi[3:] - phi[3:].mean(axis=0)
    inverse = np.linalg.inv(aft.observed_hessian(fit, x, frame.residual_days, frame.event))
    np.testing.assert_allclose(result['covariance'], inverse @ (3/2 * centered.T @ centered) @ inverse,
        rtol=1e-10, atol=1e-12)
    diagnostics = result['diagnostics']
    assert diagnostics['singleton_policy'] == 'condition_fixed'
    assert diagnostics['singleton_courts'] == 1 and diagnostics['singleton_cases'] == 48
    assert 'not an estimate of zero population variance' in diagnostics['singleton_conditioning']
    assert diagnostics['resampled_courts'] == 1


def test_unknown_singleton_policy_is_rejected(data):
    fit, x, frame, _, _ = data
    with pytest.raises(ValueError, match='policy'):
        aft.cluster_covariance(fit, x, frame, singleton_policy='silently_zero')


def test_factor_and_information_projection_match_independent_functional_solves(data):
    fit, x, frame, group, sizes = data
    result = aft.cluster_covariance(fit, x, frame)
    factor, projection = result['covariance_factor'], result['information_projection']
    assert factor.shape == (4, 4)
    np.testing.assert_array_equal(factor, np.tril(factor))
    np.testing.assert_allclose(factor @ factor.T, result['covariance'], atol=1e-13)
    h = aft.observed_hessian(fit, x, frame.residual_days, frame.event)
    np.testing.assert_allclose(projection.T @ projection, np.linalg.inv(h), rtol=1e-11, atol=1e-13)
    g = np.array([1.4, -.8, .2, 1.])
    solve = np.linalg.solve(h, g)
    scores = native_block_scores(fit, x, frame, group, sizes)
    phi = scores - sizes[:, None] * np.r_[0., 0., fit['alpha'] * fit['coefficients']]
    expected = 0.
    for rows in (phi[:3], phi[3:]):
        expected += 3/2 * np.sum(((rows - rows.mean(axis=0)) @ solve)**2)
    assert np.sum((factor.T @ g)**2) == pytest.approx(expected, rel=1e-11)


def test_scaled_solver_keeps_tiny_likelihood_curvature_in_full_rank_design(data):
    fit, x, frame, _, _ = data
    scaled = x.copy()
    scaled[:, 1] *= 1e-9
    result = aft.cluster_covariance(dict(fit, alpha=0.), scaled, frame)
    assert result['null_basis'].shape == (4, 0)
    assert result['diagnostics']['estimable_parameters'] == 4
    assert result['diagnostics']['scaled_cholesky']
    assert np.isfinite(result['covariance_factor']).all()


def test_almost_collinear_location_directions_are_not_declared_structural_null(data):
    _, x, frame, _, _ = data
    dense = x.toarray()
    almost = sparse.csr_matrix(np.column_stack([dense[:, 0], dense[:, 0] + 1e-8*dense[:, 1]]))
    basis, null, _ = aft._estimable_basis(almost, np.ones(len(frame)), 0.)
    assert null.shape == (4, 0) and basis.shape == (4, 4)


@pytest.mark.parametrize('perturbation,expected_nullity', [(0., 1), (1e-13, 0)])
def test_dummy_alias_certificate_is_exact_even_with_unrelated_rows(perturbation, expected_nullity):
    rng = np.random.default_rng(0)
    x = np.zeros((97, 4))
    x[:13, 0], x[13:39, 1] = 1, 1
    x[:, 2] = x[:, 0] + x[:, 1]
    x[:, 3] = rng.integers(0, 2, len(x))
    x[0, 2] += perturbation
    _, null, _ = aft._estimable_basis(sparse.csr_matrix(x), np.ones(len(x)), 0.)
    assert null.shape == (6, expected_nullity)


def test_zero_sampled_column_has_null_basis_and_short_qr_is_padded(data):
    fit, x, frame, group, _ = data
    absent = sparse.csr_matrix(np.column_stack([x.toarray()[:, 0], np.zeros(len(frame))]))
    result = aft.cluster_covariance(dict(fit, alpha=0.), absent, frame)
    assert result['null_basis'].shape == (4, 1)
    assert abs(result['null_basis'][3, 0]) == pytest.approx(1.)
    fixed = frame.copy()
    fixed['registration_date'] = pd.Timestamp('2026-01-01')
    zero = aft.cluster_covariance(fit, x, fixed, singleton_policy='condition_fixed')
    assert zero['covariance_factor'].shape == (4, 4)
    np.testing.assert_array_equal(zero['covariance_factor'], np.zeros((4, 4)))





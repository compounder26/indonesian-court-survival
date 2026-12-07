"""Supplementary full-parameter log-logistic AFT draws at fixed saved settings."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigh, qr, solve_triangular
from scipy.linalg.lapack import get_lapack_funcs
from scipy.special import expit

from ..parametric import models
from ..parametric.distributions import bounds
from .resampling import _blocks


def _parameters(point_fit):
    if point_fit.get('family') != 'loglogistic' or point_fit.get('structure') != 'aft':
        raise ValueError('Require a saved loglogistic AFT fit')
    baseline, beta = np.asarray(point_fit['baseline'], float), np.asarray(point_fit['coefficients'], float)
    if baseline.shape != (2,) or beta.ndim != 1 or not np.isfinite(np.r_[baseline, beta]).all():
        raise ValueError('Require finite baseline and coefficient vectors')
    return np.r_[baseline, beta]


def fit_one(point_fit, x, time, event, weights, maxiter=900):
    """Warm refit scale, shape and every coefficient, preserving the point fit.

    The caller supplies the fixed saved-encoder design. No tuning, preprocessing
    re-estimation, bias correction or coverage validation occurs here.
    """
    initial = _parameters(point_fit)
    fitted = models.fit('loglogistic', 'aft', x, time, event, point_fit['alpha'],
        weights=weights, initial=initial, maxiter=maxiter)
    if not np.isfinite(models.parameters(fitted)).all():
        raise ValueError('Nonfinite AFT draw')
    return {key: fitted[key].copy() if isinstance(fitted[key], np.ndarray) else fitted[key]
            for key in ('baseline', 'coefficients', 'iterations', 'max_gradient', 'boundary_parameters')}


def fit_draws(point_fit, x, time, event, weights_iter, maxiter=900):
    """Consume weights lazily; failed draws retain aligned NaN rows and reasons."""
    p = len(_parameters(point_fit)) - 2
    baselines, coefficients, successful, failed, diagnostics = [], [], [], [], []
    for replicate, weights in enumerate(weights_iter):
        baselines.append(np.full(2, np.nan))
        coefficients.append(np.full(p, np.nan))
        try:
            draw = fit_one(point_fit, x, time, event, weights, maxiter=maxiter)
            baselines[-1], coefficients[-1] = draw['baseline'], draw['coefficients']
            successful.append(replicate)
            diagnostics.append(dict(replicate=replicate, **{k: v for k, v in draw.items()
                if k not in ('baseline', 'coefficients')}))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
            failed.append(dict(replicate=replicate, reason=str(exc)))
    return dict(baseline_draws=np.asarray(baselines).reshape(len(baselines), 2),
        coefficient_draws=np.asarray(coefficients).reshape(len(coefficients), p),
        attempted=len(baselines), successful=successful, failed=failed, diagnostics=diagnostics)


def _components(fit, x, time, event, weights):
    theta, alpha = _parameters(fit), float(fit['alpha'])
    x, time, event = sparse.csr_matrix(x, dtype=float), np.asarray(time, float), np.asarray(event)
    w = np.ones(len(time)) if weights is None else np.asarray(weights, float)
    if (time.ndim != 1 or not len(time) or event.shape != time.shape or w.shape != time.shape
            or x.shape != (len(time), len(theta)-2) or not np.isfinite(x.data).all()
            or not np.isfinite(time).all() or (time <= 0).any() or not np.isin(event, [0, 1]).all()
            or not np.isfinite(w).all() or (w < 0).any() or not w.sum() > 0
            or not np.dot(w, event) > 0 or not np.isfinite(alpha) or alpha < 0):
        raise ValueError('Require finite aligned AFT data and nonnegative frequency weights')
    a = np.exp(theta[1])
    z = a * (np.log(time) - theta[0] - np.asarray(x @ theta[2:]).ravel())
    b, v = event - (1+event) * expit(z), (1+event) * expit(z) * expit(-z)
    return x, w, theta, alpha, -a*b, event+z*b, a*a*v, a*(b-v*z), v*z*z-b*z


def _bread(parts):
    x, w, theta, alpha, _, _, location, cross, shape = parts
    h = np.empty((len(theta), len(theta)), dtype=float)
    h[0, 0], h[0, 1], h[1, 1] = w @ location, w @ cross, w @ shape
    h[1, 0] = h[0, 1]
    h[0, 2:] = h[2:, 0] = np.asarray(x.T @ (w * location)).ravel()
    h[1, 2:] = h[2:, 1] = np.asarray(x.T @ (w * cross)).ravel()
    h[2:, 2:] = (x.T @ x.multiply((w * location)[:, None])).toarray()
    h[2:, 2:] += w.sum() * alpha * np.eye(len(theta)-2)
    if not np.isfinite(h).all():
        raise ValueError('Nonfinite observed AFT Hessian')
    return (h + h.T) / 2  # Remove sparse-product roundoff asymmetry only.


def observed_hessian(fit, x, time, event, weights=None):
    """Native objective Hessian times weighted N, in [mu0,logshape,beta] order.

    For z=a(log(t)-mu0-x beta), b=d-(1+d)F(z), v=(1+d)F(z)F(-z),
    location curvature is a²v; location/shape is a(b-vz); shape is vz²-bz.
    The beta ridge contributes weighted N*alpha; neither baseline is penalized.
    """
    return _bread(_components(fit, x, time, event, weights))


def _estimable_basis(x, weights, alpha):
    """Reduce only directly verified null vectors of sampled [1,X], never H."""
    q = x.shape[1] + 2
    if alpha > 0:
        return np.eye(q), np.empty((q, 0)), 0.
    sampled = x[weights > 0]
    design = sparse.hstack([np.ones((sampled.shape[0], 1)), sampled], format='csr')
    scale = np.sqrt(np.asarray(design.power(2).sum(axis=0)).ravel())
    active = scale > 0
    candidates = [np.eye(q-1)[:, j] for j in np.flatnonzero(~active)]
    normalized = design[:, active].multiply(1/scale[active])
    gram = (normalized.T @ normalized).toarray()
    values, vectors = eigh((gram+gram.T)/2)
    tolerance = np.finfo(float).eps * len(gram) * max(abs(values))
    for vector in vectors[:, values <= tolerance].T:
        candidate = np.zeros(q-1)
        candidate[active] = vector / scale[active]
        candidates.append(candidate)
    if not candidates:
        return np.eye(q), np.empty((q, 0)), 0.
    candidate = np.column_stack(candidates)
    _, _, pivots = qr(candidate.T, pivoting=True, mode='economic')
    pivots = pivots[:candidate.shape[1]]
    canonical = np.linalg.solve(candidate[pivots].T, candidate.T).T
    certificate = np.rint(canonical)
    # Frozen dummy designs have integer alias relations. Require an exact
    # certificate, rather than mistaking a tiny nonzero direction for null.
    valid = np.all(design @ certificate == 0., axis=0)
    valid &= np.max(np.abs(certificate), axis=0) <= 2**40
    if not valid.any():
        return np.eye(q), np.empty((q, 0)), 0.
    certificate = certificate[:, valid]
    if not np.array_equal(np.rint(canonical[pivots]), np.eye(len(pivots))):
        raise ValueError('Cannot certify independent structural dummy relations')
    orthogonal, _ = qr(certificate, mode='full')
    count = certificate.shape[1]
    location_null = orthogonal[:, :count]
    residual = np.abs(design @ location_null)
    magnitude = np.asarray(abs(design) @ np.abs(location_null))
    relative = float(np.max(np.max(residual, axis=0)/np.maximum(np.max(magnitude, axis=0), np.finfo(float).tiny), initial=0.))
    if relative > 1e-10:
        raise ValueError('Cannot verify structural sampled location nullspace')
    location = np.r_[0, np.arange(2, q)]
    null = np.zeros((q, count)); null[location] = location_null
    basis = np.zeros((q, q-count))
    basis[np.ix_(location, np.arange(q-1-count))] = orthogonal[:, count:]
    basis[1, -1] = 1.  # Shape is always retained.
    return basis, null, relative


def _qr_factor(rows, q):
    """Full-coordinate D=QR; return padded lower F=R.T without forming Q."""
    if not len(rows):
        return np.zeros((q, q))
    work = np.asfortranarray(rows)
    geqrf = get_lapack_funcs('geqrf', (work,))
    _, _, query, status = geqrf(work, lwork=-1, overwrite_a=True)
    if status:
        raise ValueError('AFT influence QR workspace query failed')
    factored, _, _, status = geqrf(work, lwork=int(query[0]), overwrite_a=True)
    if status:
        raise ValueError('AFT influence QR failed')
    upper = np.zeros((q, q))
    size = min(len(rows), q)
    upper[:size] = np.triu(factored[:size])
    return upper.T.copy()


def cluster_covariance(fit, x, frame, weights=None, block_days=7, *, singleton_policy='reject'):
    """Stratified block covariance for original or ordinary bootstrap samples.

    Integer row weights are original-block multiplicities. Each court draws G
    blocks, including repeats/zeros. The normalized penalized estimating score
    for block g is phi_g=sum(s_i)-n_g*alpha*Ptheta. Center by sum(m_g phi_g)/G;
    duplicates contribute m_g, not m_g². Opt-in condition_fixed holds observed
    singleton strata fixed; their zero conditional resampling contribution is
    not an estimate of zero population variance. No jitter/pseudoinverse is used.
    """
    if singleton_policy not in ('reject', 'condition_fixed'):
        raise ValueError('Unknown AFT singleton policy')
    parts = _components(fit, x, frame.residual_days, frame.event, weights)
    x, w, theta, alpha, location_score, shape_score, *_ = parts
    limits = bounds('loglogistic') + [(-20., 20.)] * x.shape[1]
    if fit.get('boundary_parameters') or any(min(t-lo, hi-t) <= 1e-5 for t, (lo, hi) in zip(theta, limits)):
        raise ValueError('AFT covariance requires an interior fit, away from parameter bounds')
    _, strata, blocks = _blocks(frame, block_days)
    codes, labels = pd.factorize(pd.MultiIndex.from_tuples(blocks), sort=True)
    ng = np.bincount(codes)
    first = np.unique(codes, return_index=True)[1]
    m, block_strata = w[first], strata[first]
    groups = np.bincount(block_strata)
    if (not np.equal(w, np.floor(w)).all() or not np.array_equal(w, m[codes])
            or not np.array_equal(np.bincount(block_strata, weights=m), groups)):
        raise ValueError('Require ordinary within-court block multiplicities summing to original G')
    if (groups < 2).any() and singleton_policy == 'reject':
        raise ValueError('AFT cluster covariance requires at least two blocks per court')
    h = _bread(parts)
    basis, null, null_residual = _estimable_basis(x, w, alpha)
    reduced = basis.T @ h @ basis if null.shape[1] else h
    diagonal = np.diag(reduced)
    if not np.isfinite(diagonal).all() or (diagonal <= 0).any():
        raise ValueError('AFT estimable bread has nonpositive diagonal')
    scale = np.sqrt(diagonal)
    correlation = reduced / scale[:, None] / scale[None, :]
    correlation = (correlation+correlation.T)/2
    try:
        factor = cho_factor(correlation, lower=True, check_finite=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError('AFT estimable bread is not positive definite') from exc
    eigen = np.linalg.eigvalsh(correlation)  # Diagnostics only: never truncate weak curvature.
    probe = np.eye(len(reduced))[:, [0, len(reduced)//2, len(reduced)-1]]
    solved = cho_solve(factor, probe)
    residual = float(np.linalg.norm(correlation @ solved-probe, np.inf))
    backward = residual/(np.linalg.norm(correlation, np.inf)*np.linalg.norm(solved, np.inf)+1)
    if not np.isfinite(backward) or backward > 1e-10:
        raise ValueError('AFT equilibrated solve has an invalid backward residual')
    projection = solve_triangular(factor[0], basis.T/scale[:, None], lower=True)
    aggregate = sparse.csr_matrix((np.ones(len(frame)), (codes, np.arange(len(frame)))), shape=(len(labels), len(frame)))
    phi = np.column_stack([aggregate @ location_score, aggregate @ shape_score,
        (aggregate @ x.multiply(location_score[:, None])).toarray()])
    phi -= ng[:, None] * np.r_[0., 0., alpha * theta[2:]]
    for court, g in enumerate(groups):
        if g == 1:
            phi[block_strata == court] = 0.
            continue  # Explicit fixed-observed-stratum conditioning above.
        selected = block_strata == court
        centered = phi[selected] - m[selected] @ phi[selected] / g
        phi[selected] = centered * np.sqrt(m[selected]*g/(g-1))[:, None]
    rows = phi[(m > 0) & (groups[block_strata] > 1)]
    del phi
    if null.shape[1]:
        rows = rows @ basis
    rows /= scale
    influences = cho_solve(factor, rows.T, overwrite_b=True).T
    influences /= scale
    if null.shape[1]:
        influences = influences @ basis.T
    covariance_factor = _qr_factor(influences, len(theta))
    if not np.isfinite(covariance_factor).all() or not np.isfinite(projection).all():
        raise ValueError('Nonfinite AFT cluster factor or information projection')
    return dict(covariance_factor=covariance_factor, null_basis=null, information_projection=projection,
        covariance=covariance_factor @ covariance_factor.T,
        diagnostics=dict(n=len(frame), weighted_n=float(w.sum()),
        parameter_count=len(theta), alpha=alpha, blocks=len(labels), courts=len(groups),
        minimum_court_blocks=int(groups.min()), selected_unique_blocks=int(np.count_nonzero(m)),
        singleton_policy=singleton_policy, singleton_courts=int(np.sum(groups == 1)),
        singleton_cases=int(np.sum(ng[groups[block_strata] == 1])), resampled_courts=int(np.sum(groups > 1)),
        singleton_conditioning='observed singleton court strata held fixed; not an estimate of zero population variance',
        bread_rank=len(reduced), estimable_parameters=len(reduced), structural_nullity=null.shape[1],
        structural_null_max_relative_residual=null_residual,
        bread_policy='equilibrated_estimable_subspace', scaled_cholesky=True,
        scaled_bread_min_eigenvalue=float(eigen[0]), scaled_bread_max_eigenvalue=float(eigen[-1]),
        scaled_bread_condition=float(eigen[-1]/eigen[0]) if eigen[0] > 0 else None,
        scaled_probe_solve_residual=residual, scaled_probe_backward_error=float(backward),
        finite_sample_correction='within-court G/(G-1)',
        parameter_order='mu0,logshape,beta; fixed native alpha and encoder'))

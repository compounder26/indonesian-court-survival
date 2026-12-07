"""Exact sparse weighted Breslow elastic-net refits for supplementary draws.

This independent optimizer preserves the frozen alpha/mixing/encoder objective.
The saved coefficient vector supplies an ordinary SciPy starting value. It does
not use a private native API, replace L1 with curvature, retune, or alter a point
fit. Numerical objective parity is not statistical confidence-coverage evidence.
"""
from time import monotonic

import numpy as np
from scipy import optimize, sparse


class WeightedBreslow:
    """Mean weighted negative partial likelihood and raw-profile baseline."""

    def __init__(self, x, time, event, weights):
        x = sparse.csr_matrix(x, dtype=float)
        time, event, weights = np.asarray(time, float), np.asarray(event), np.asarray(weights, float)
        n = x.shape[0]
        if (x.shape[1] < 1 or any(a.shape != (n,) for a in (time,event,weights))
                or not np.isfinite(x.data).all() or not np.isfinite(time).all()
                or np.any(time <= 0) or not np.isin(event, [0,1,False,True]).all()
                or not np.isfinite(weights).all() or np.any(weights < 0)):
            raise ValueError("Finite aligned X, positive follow-up, binary event and nonnegative weights required")
        keep = np.flatnonzero(weights > 0)
        if not len(keep) or not np.any(event[keep]):
            raise ValueError("Positive total weight and positive-weight observed events required")
        order = keep[np.argsort(-time[keep], kind="stable")]
        self.x, self.time, self.weights = x[order], time[order], weights[order]
        self.total = float(self.weights.sum())
        if not np.isfinite(self.total):
            raise ValueError("Total weight must be finite")
        self.starts = np.r_[0, 1+np.flatnonzero(np.diff(self.time))]
        self.ends = np.r_[self.starts[1:], len(order)]
        self.group = np.repeat(np.arange(len(self.starts)), self.ends-self.starts)
        self.observed = self.weights*event[order].astype(bool)
        self.death = np.bincount(self.group, weights=self.observed, minlength=len(self.starts))

    def _risk(self, beta):
        beta = np.asarray(beta, float)
        if beta.shape != (self.x.shape[1],) or not np.isfinite(beta).all():
            raise ValueError("Finite coefficient vector required")
        eta = np.asarray(self.x @ beta).ravel()
        if not np.isfinite(eta).all():
            raise ArithmeticError("Nonfinite linear predictor")
        shift = float(eta.max())
        risk = self.weights*np.exp(eta-shift)
        total = np.cumsum(risk)[self.ends-1]
        if np.any(total <= 0) or not np.isfinite(total).all():
            raise ArithmeticError("Weighted Breslow risk denominator underflowed or overflowed")
        return eta-shift, shift, risk, total

    def value_gradient(self, beta):
        eta, _, risk, total = self._risk(beta)
        cumulative = np.cumsum((self.death/total)[::-1])[::-1]
        loss = (self.death @ np.log(total)-self.observed @ eta)/self.total
        gradient = -np.asarray(self.x.T @ (self.observed-risk*cumulative[self.group])).ravel()/self.total
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise ArithmeticError("Nonfinite weighted Breslow objective or gradient")
        return float(loss), gradient

    def log_baseline(self, beta, times):
        times = np.asarray(times, float)
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or np.any(times < 0) or np.any(np.diff(times) <= 0) or times[-1] > self.time[0]):
            raise ValueError("Ordered prediction times within observed weighted follow-up required")
        _, shift, _, total = self._risk(beta)
        cumulative = np.cumsum((self.death/total)[::-1])[::-1]
        position = np.searchsorted(-self.time[self.starts], -times, side="left")
        hazard = np.zeros(len(times))
        present = position < len(cumulative)
        hazard[present] = cumulative[position[present]]
        answer = np.full(len(times), -np.inf)
        positive = hazard > 0
        answer[positive] = np.log(hazard[positive])-shift
        return answer


def _kkt(beta, gradient, l1, scale):
    residual = np.maximum(np.abs(gradient)-l1, 0.)
    nonzero = beta != 0
    residual[nonzero] = np.abs(gradient[nonzero]+l1*np.sign(beta[nonzero]))
    return float(residual.max()), float((residual*scale).max())


def fit_one(point_fit, x, time, event, weights, times, maxiter=2000):
    """Fit the exact frozen elastic-net objective; reject failed KKT checks.

    beta=scale*(u-v), u,v>=0 gives an exact smooth convex split formulation.
    Scaling preconditions rare columns only; both penalty terms remain in the
    original encoded coefficient units. ``log_baseline`` uses raw encoded zero
    as its profile, so predictions require no hidden centering offset.
    """
    began = monotonic()
    point_fit = point_fit.get("fit", point_fit)
    alpha, mixing = float(point_fit["alpha"]), float(point_fit["l1_ratio"])
    if not np.isfinite([alpha,mixing]).all() or alpha < 0 or not 0 <= mixing <= 1:
        raise ValueError("Finite nonnegative alpha and mixing in [0,1] required")
    if isinstance(maxiter, bool) or int(maxiter) != maxiter or maxiter < 1:
        raise ValueError("Positive integer maxiter required")
    objective = WeightedBreslow(x, time, event, weights)
    beta = np.asarray(point_fit["coefficients"], float).copy()
    if beta.shape != (objective.x.shape[1],) or not np.isfinite(beta).all():
        raise ValueError("Aligned finite saved coefficients required")
    l1, ridge = alpha*mixing, alpha*(1-mixing)
    second = np.asarray(objective.x.power(2).T @ objective.weights).ravel()/objective.total
    scale = 1/np.sqrt(np.maximum(second+ridge, 1e-12))
    scale = np.minimum(scale, 1000.)
    p = len(beta)
    initial = np.r_[np.maximum(beta,0)/scale, np.maximum(-beta,0)/scale]
    def split(value):
        coefficient = scale*(value[:p]-value[p:])
        loss, gradient = objective.value_gradient(coefficient)
        loss += .5*ridge*np.dot(coefficient,coefficient)+l1*np.dot(scale,value[:p]+value[p:])
        gradient += ridge*coefficient
        return loss, np.r_[scale*(gradient+l1),scale*(-gradient+l1)]
    iterations = 0
    for polish in range(5):
        result = optimize.minimize(split, initial, method="L-BFGS-B", jac=True,
            bounds=[(0.,None)]*(2*p), options=dict(maxiter=int(maxiter)-iterations, maxls=50,
                maxcor=20, ftol=1e-14, gtol=1e-7))
        iterations += int(result.nit)
        coefficient = scale*(result.x[:p]-result.x[p:])
        loss, gradient = objective.value_gradient(coefficient)
        raw, scaled = _kkt(coefficient, gradient+ridge*coefficient, l1, scale)
        if (result.success and scaled <= 2e-5) or iterations >= maxiter:
            break
        # Weak L1 leaves the common u/v direction almost flat. A relative-loss
        # stop can precede KKT convergence. Remove this redundant common part
        # without changing beta, and restart curvature within the SAME budget.
        initial = np.r_[np.maximum(coefficient,0)/scale, np.maximum(-coefficient,0)/scale]
    if not result.success or not np.isfinite([loss,raw,scaled]).all() or scaled > 2e-5:
        raise RuntimeError(f"Weighted Cox convergence/KKT failure: {result.message}; scaled KKT={scaled:.6g}")
    baseline = objective.log_baseline(coefficient, times)
    if np.isnan(baseline).any() or np.isposinf(baseline).any():
        raise ArithmeticError("Invalid weighted Cox baseline")
    return dict(coefficient=coefficient, log_baseline=baseline, kkt_max=raw,
        kkt_scaled_max=scaled, iterations=iterations, polish_restarts=polish, seconds=monotonic()-began,
        objective=float(loss+.5*ridge*np.dot(coefficient,coefficient)+l1*np.abs(coefficient).sum()),
        alpha=alpha, l1_ratio=mixing, weighted_n=objective.total,
        method="exact_sparse_weighted_breslow_elastic_net_split_LBFGSB")

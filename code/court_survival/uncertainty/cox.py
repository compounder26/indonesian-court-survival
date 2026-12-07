"""Supplementary joint Cox coefficient/Breslow prediction influence.

This is a local, conditional approximation for a frozen near-ridge estimator,
encoder and selected penalty. It is not selection/tuning inference and does not
establish population coverage under arbitrary court or calendar dependence.
Court-by-filing-date blocks are centered within each observed named court;
single-block courts contribute no resampling variation and are reported.

The empirical weighted-score derivative includes risk-set compensators and the
mean-loss penalty normalization. Baseline influence and its covariance with beta
are retained. No primary fit, coefficient, baseline or encoder is modified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from ..pooled.cox import smooth_breslow_covariance


def _breslow_blocks(x, event, time, beta, times, blocks):
    """Aggregate exact case-weight derivatives without a dense case-by-p matrix.

    ``raw_score`` differentiates the *total* partial score. Its sum is the
    generally nonzero penalized point score. ``direct_log_baseline`` holds beta
    fixed; ``mean_risk`` supplies the missing beta derivative, -mean_risk.
    Baseline coordinates here use uncentered X; prepare_influence converts them
    to the frozen sample-mean centered prediction coordinates.
    """
    x = sparse.csr_matrix(x, dtype=float)
    event, time = np.asarray(event, bool), np.asarray(time, float)
    beta, times = np.asarray(beta, float), np.asarray(times, float)
    blocks = np.asarray(blocks, int)
    n, p = x.shape
    order = np.argsort(-time, kind="stable")
    x, event, time, blocks = x[order], event[order], time[order], blocks[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(time))]
    ends = np.r_[starts[1:], n]
    group = np.repeat(np.arange(len(starts)), ends-starts)
    unique_time = time[starts]
    eta = np.asarray(x @ beta).ravel()
    shift = float(eta.max())
    weight = np.exp(eta-shift)
    risk = np.cumsum(weight)[ends-1]
    if np.any(risk <= 0) or not np.isfinite(risk).all():
        raise ArithmeticError("Nonpositive or nonfinite Breslow risk denominator")
    death = np.bincount(group, weights=event, minlength=len(starts))
    grouping = sparse.csr_matrix((np.ones(n), np.arange(n), np.r_[starts, n]),
        shape=(len(starts), n))
    first = (grouping @ x.multiply(weight[:, None])).toarray()
    mean = np.cumsum(first, axis=0) / risk[:, None]
    increment = death / risk
    cumulative = np.cumsum(increment[::-1])[::-1]
    cumulative_first = np.cumsum((increment[:, None]*mean)[::-1], axis=0)[::-1]

    count = int(blocks.max())+1
    membership = sparse.csr_matrix((np.ones(n), (blocks, np.arange(n))), shape=(count, n))
    block_event = sparse.csr_matrix((event.astype(float), (blocks, group)), shape=(count, len(starts)))
    block_weight = sparse.csr_matrix((weight, (blocks, group)), shape=(count, len(starts)))
    coefficient = event-weight*cumulative[group]
    score = (membership @ x.multiply(coefficient[:, None])).toarray()
    score += block_weight @ cumulative_first
    score -= block_event @ mean
    point_score = np.asarray(x.T @ event.astype(float)).ravel()-death @ mean

    # At each event time u, each block contributes d_g(u)/R0(u) minus
    # R0_g(u)*d(u)/R0(u)^2. Reverse cumulative sums evaluate all requested t.
    at_risk_weight = np.cumsum(block_weight.toarray(), axis=1)
    direct = block_event.toarray()/risk
    direct -= at_risk_weight*(death/risk**2)[None, :]
    direct = np.cumsum(direct[:, ::-1], axis=1)[:, ::-1]
    positions = np.searchsorted(-unique_time, -times, side="left")
    present = positions < len(unique_time)
    baseline = np.zeros(len(times))
    baseline[present] = cumulative[positions[present]]
    pre_event = baseline <= 0
    valid = ~pre_event
    direct_log = np.zeros((count, len(times)))
    average = np.zeros((p, len(times)))
    log_baseline = np.full(len(times), -np.inf)
    direct_log[:, valid] = direct[:, positions[valid]]/baseline[valid]
    average[:, valid] = cumulative_first[positions[valid]].T/baseline[valid]
    log_baseline[valid] = np.log(baseline[valid])-shift
    return dict(raw_score=score, point_score=point_score,
        direct_log_baseline=direct_log, mean_risk=average,
        log_baseline_raw=log_baseline, pre_event_mask=pre_event,
        block_sizes=np.bincount(blocks, minlength=count))


def prepare_influence(fit, x, frame, times, block_days=7):
    """Return compact joint covariance for arbitrary frozen-encoder profiles.

    For a profile z=X-center and a requested time j, the log cumulative hazard
    variance is z'cov_beta*z + 2*z'cov_beta_log_baseline[:,j] +
    var_log_baseline[j]. A log-log survival interval can then be constructed.
    Pre-event points have H0=0, log(H0)=-inf and zero exported variance, with an
    explicit mask; they must not enter divisions or finite-median interpolation.

    Blocks are absolute ``block_days``-day filing-date bins anchored at
    1970-01-01, separately within each (court_type,court_name). Each block's
    influence is centered by its case count divided by its court's case count.
    No finite-cluster multiplier or assumption of arbitrary court robustness is
    silently added. Full source follow-up, rather than window-truncated Y, is
    required because that is the saved fitting objective.
    """
    fit = fit.get("fit", fit)
    mixing = float(fit.get("l1_ratio", 0.))
    if not np.isfinite(mixing) or mixing < 0 or mixing > 1e-6:
        raise ValueError("Substantial L1 fits require separate non-Gaussian resampling inference")
    alpha = float(fit["alpha"])
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Cox penalty must be finite and nonnegative")
    if isinstance(block_days, bool) or int(block_days) != block_days or block_days < 1:
        raise ValueError("block_days must be a positive integer")
    x = sparse.csr_matrix(x, dtype=float)
    beta = np.asarray(fit["coefficients"], float)
    times = np.asarray(times, float)
    if (x.shape[0] != len(frame) or x.shape[0] < 2 or x.shape[1] < 1
            or beta.shape != (x.shape[1],)):
        raise ValueError("Cox influence requires aligned fitting X, outcomes and coefficients")
    if not np.isfinite(x.data).all() or not np.isfinite(beta).all():
        raise ValueError("Cox fitting X and coefficients must be finite")
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times) <= 0):
        raise ValueError("Prediction times must be finite, nonnegative and strictly increasing")
    required = {"event", "residual_days", "court_name", "registration_date"}
    if not required.issubset(frame.columns):
        raise ValueError("Fitting outcomes, named court and filing date are required")
    if frame[list(required)].isna().any().any() or not frame.event.isin([0, 1, False, True]).all():
        raise ValueError("Fitting outcomes and block identities must be observed")
    event = frame.event.to_numpy(bool)
    time = frame.residual_days.to_numpy(float)
    if not np.isfinite(time).all() or np.any(time <= 0) or not event.any():
        raise ValueError("Positive finite fitting follow-up and observed events are required")
    if times[-1] > time.max():
        raise ValueError("Prediction times exceed observed fitting follow-up")
    if "case_id" in frame and frame.case_id.duplicated().any():
        raise ValueError("Repeated filing rows must not be split across independent blocks")

    court_columns = [c for c in ("court_type", "court_name") if c in frame]
    if frame[court_columns].isna().any().any():
        raise ValueError("Court identities must be observed")
    court, court_labels = pd.factorize(pd.MultiIndex.from_frame(frame[court_columns]), sort=True)
    dates = pd.to_datetime(frame.registration_date, errors="raise")
    if dates.isna().any():
        raise ValueError("Filing dates must be observed")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
    absolute_day = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
    block, block_labels = pd.factorize(pd.MultiIndex.from_arrays([court, absolute_day//int(block_days)]), sort=True)
    block_court = np.asarray(block_labels.get_level_values(0), int)
    terms = _breslow_blocks(x, event, time, beta, times, block)
    sizes = terms["block_sizes"]
    n, p = x.shape
    center = np.asarray(x.mean(axis=0)).ravel()
    bread = fit.get("covariance")
    if bread is None:
        bread = smooth_breslow_covariance(x, event, time, beta, alpha*(1-mixing))
        bread_source = "computed_smooth_penalized_information_inverse"
    else:
        bread = np.asarray(bread, float)
        bread_source = "saved_smooth_penalized_information_inverse"
    if np.shape(bread) != (p, p) or not np.isfinite(bread).all():
        raise ValueError("Finite near-ridge information inverse is required")

    # U != 0 at a penalized optimum. A change in total sample weight also
    # changes N*penalty, so the total-score derivative subtracts n_g*U/N.
    score = terms["raw_score"] - sizes[:, None]*terms["point_score"][None, :]/n
    beta_influence = score @ np.asarray(bread).T
    baseline_direct = terms["direct_log_baseline"].copy()
    court_membership = sparse.csr_matrix((np.ones(len(block_court)),
        (block_court, np.arange(len(block_court)))), shape=(len(court_labels), len(block_court)))
    court_size = np.asarray(court_membership @ sizes).ravel()
    fraction = sizes/court_size[block_court]
    beta_influence -= fraction[:, None]*(court_membership @ beta_influence)[block_court]
    baseline_direct -= fraction[:, None]*(court_membership @ baseline_direct)[block_court]
    baseline_gradient = center[:, None]-terms["mean_risk"]
    baseline_influence = baseline_direct + beta_influence @ baseline_gradient
    baseline_influence[:, terms["pre_event_mask"]] = 0.
    covariance = beta_influence.T @ beta_influence
    cross = beta_influence.T @ baseline_influence
    variance = np.einsum("ij,ij->j", baseline_influence, baseline_influence)
    log_baseline = terms["log_baseline_raw"] + float(center @ beta)
    block_counts = np.bincount(block_court, minlength=len(court_labels))
    return dict(cov_beta=(covariance+covariance.T)/2,
        cov_beta_log_baseline=cross, var_log_baseline=variance,
        cov_log_baseline=baseline_influence.T @ baseline_influence,
        center=center, times=times.copy(), log_baseline=log_baseline,
        point_coefficients=beta.copy(),
        pre_event_mask=terms["pre_event_mask"],
        method="joint_near_ridge_breslow_within_court_filing_block_influence",
        metadata=dict(fitting_n=n, encoded_predictors=p, court_count=len(court_labels),
            block_count=len(block_court), block_days=int(block_days), block_anchor="1970-01-01",
            courts_with_one_block=int(np.count_nonzero(block_counts == 1)),
            minimum_blocks_per_court=int(block_counts.min()),
            median_blocks_per_court=float(np.median(block_counts)),
            point_score_norm=float(np.linalg.norm(terms["point_score"])),
            normalization_score_per_case_norm=float(np.linalg.norm(terms["point_score"])/n),
            bread_source=bread_source, l1_ratio=mixing, alpha=alpha,
            conditioning="frozen encoder, named courts, retained cohort and selected settings",
            exclusions="tuning, selection, preprocessing estimation, regularization bias and prospective transport",
            dependence="working within-court filing-block approximation; not arbitrary court/calendar robustness",
            near_ridge_approximation="tiny L1 curvature ignored; substantial L1 rejected",
            single_block_policy="zero within-court block variation; explicit low-information warning required",
            provenance="supplementary post-examination analysis"))

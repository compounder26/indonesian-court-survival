"""Read-only conditional prediction intervals from supplementary fitted state.

No fitting, records, filesystem or application imports belong in this module.
The scientific producer must validate a method before setting validated=True.
"""
from statistics import NormalDist

import numpy as np


def summarize_bands(times, lower, upper, *, level=.95):
    times = np.asarray(times, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if (times.ndim != 1 or not len(times) or lower.shape != times.shape or upper.shape != times.shape
            or not np.isfinite(times).all() or (times <= 0).any() or (np.diff(times) <= 0).any()
            or not 0 < level < 1 or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or (lower < 0).any() or (upper > 1).any() or (lower > upper + 1e-12).any()
            or (np.diff(lower) > 1e-10).any() or (np.diff(upper) > 1e-10).any()):
        raise ValueError("Invalid survival confidence bounds or supported grid")
    def crossing(curve):
        indices = np.flatnonzero(curve <= .5)
        return float(times[indices[0]]) if len(indices) else None
    lo, hi = crossing(lower), crossing(upper)
    return {"available": True, "confidence_level": level, "median_lower_days": lo,
            "median_upper_days": hi, "median_lower_beyond_window": lo is None,
            "median_upper_beyond_window": hi is None,
            "judgment_probability_lower": float(1 - upper[-1]),
            "judgment_probability_upper": float(1 - lower[-1]),
            "scope": "pointwise survival probabilities and inverted median; not an individual event-date range"}


def _profile(x, p):
    if hasattr(x, "toarray"):
        x = x.toarray()
    value = np.asarray(x, float)
    if value.ndim > 2 or (value.ndim == 2 and value.shape[0] != 1):
        raise ValueError("Uncertainty inference requires exactly one profile")
    value = value.reshape(-1)
    if value.shape != (p,) or not np.isfinite(value).all():
        raise ValueError("Uncertainty profile does not match the fitted encoder")
    return value


def _draws(state, x, count):
    kind = state["kind"]
    if kind == "km":
        answer = np.asarray(state["survival_draws"], float)[:, :count]
    elif kind == "aft":
        beta, baseline = np.asarray(state["coefficient_draws"], float), np.asarray(state["baseline_draws"], float)
        eta = beta @ _profile(x, beta.shape[1])
        times = np.asarray(state["times"], float)[:count]
        z = np.exp(baseline[:, 1, None]) * (np.log(times)[None, :] - baseline[:, 0, None] - eta[:, None])
        answer = np.exp(-np.logaddexp(0, z))
    elif kind == "cox_bootstrap":
        beta = np.asarray(state["coefficient_draws"], float)
        eta = beta @ _profile(x, beta.shape[1])
        log_hazard = np.asarray(state["log_baseline_draws"], float)[:, :count] + eta[:, None]
        answer = np.exp(-np.exp(np.minimum(log_hazard, 709)))
    elif kind == "forest":
        from .forest import predict_forest
        shape = getattr(x, "shape", np.shape(x))
        if len(shape) > 2 or (len(shape) == 2 and shape[0] != 1):
            raise ValueError("Uncertainty inference requires exactly one profile")
        answer = np.stack([predict_forest(forest, x)[0, :count] for forest in state["forests"]])
    else:
        raise ValueError(f"Unknown uncertainty state kind: {kind}")
    required = state.get("replicates_required", 399)
    if answer.ndim != 2 or answer.shape[1] != count or len(answer) < required:
        raise ValueError("Insufficient completed uncertainty replicates")
    if (not np.isfinite(answer).all() or (answer < 0).any() or (answer > 1).any()
            or (np.diff(answer, axis=1) > 1e-10).any()):
        raise ValueError("Invalid or failed uncertainty replicates")
    return answer


def _aft_studentized(state, x, point, times, level):
    """Studentized logit-survival bounds; every fitted draw is retained."""
    beta=np.asarray(state["coefficient_draws"],float)
    base=np.asarray(state["baseline_draws"],float)
    if beta.ndim!=2 or base.shape!=(len(beta),2):
        raise ValueError("Invalid AFT coefficient/baseline draws")
    if "covariance_factor_tri_draws" in state:
        required=("point_covariance_factor_tri","point_null_basis","null_bases_draws","point_information_projection")
        if any(state.get(key) is None for key in required):
            raise ValueError("AFT factor state lacks required point information or structural estimability evidence")
    count,p=len(beta),beta.shape[1]
    q=p+2
    profile=_profile(x,p)
    v=np.r_[1.,0.,profile]
    theta=np.asarray(state.get("point_theta"),float)
    if count<state.get("replicates_required",399) or theta.shape!=(q,):
        raise ValueError("Insufficient AFT draws or frozen point parameters")
    if not np.isfinite(np.r_[theta,base.ravel(),beta.ravel()]).all():
        raise ValueError("Nonfinite AFT uncertainty parameters")
    with np.errstate(over="ignore"):
        a0=np.exp(theta[1]);a=np.exp(base[:,1])
    if not np.isfinite(a0) or not np.isfinite(a).all():
        raise ValueError("Invalid AFT shape")
    ell0=a0*(theta[0]+theta[2:]@profile-np.log(times))
    ell=a[:,None]*(base[:,0,None]+(beta@profile)[:,None]-np.log(times))
    expit=lambda value:np.exp(-np.logaddexp(0,-value))
    if not np.allclose(expit(ell0),point,atol=2e-10,rtol=2e-10):
        raise ValueError("AFT uncertainty does not match the frozen point prediction")
    def full_support(reason, **extra):
        return np.zeros(len(times)),np.ones(len(times)),dict(informative=False,reason=reason,
            unidentified_time_count=len(times),calibration_replicates=count,**extra)
    def nonestimable(null, shape, location, logit):
        if null is None:return False
        null=np.asarray(null,float)
        if null.ndim!=2 or null.shape[0]!=q or not np.isfinite(null).all():
            raise ValueError("Invalid AFT structural null basis")
        if not null.shape[1]:return False
        projected=shape*(v@null)[None,:]+logit[:,None]*null[1,:]
        tolerance=1e-8*(1+shape*np.linalg.norm(v)+np.abs(logit))
        return bool(np.any(np.linalg.norm(projected,axis=1)>tolerance))
    if nonestimable(state.get("point_null_basis"),a0,v,ell0):
        return full_support("aft_profile_not_identified")
    nulls=state.get("null_bases_draws")
    if nulls is not None:
        if len(nulls)!=count:raise ValueError("Incomplete AFT null-basis draws")
        missing=sum(nonestimable(null,a[i],v,ell[i]) for i,null in enumerate(nulls))
        if missing:return full_support("aft_resampled_profile_not_identified",nonestimable_draw_count=missing)
    ti,tj=np.tril_indices(q)
    width=len(ti)
    def factor_se(packed, shapes, logits):
        packed=np.atleast_2d(np.asarray(packed,float))
        if packed.shape!=(len(shapes),width) or not np.isfinite(packed).all():
            raise ValueError("Invalid AFT covariance factor")
        result=np.empty_like(logits)
        for i,row in enumerate(packed):
            lower=np.zeros((q,q));lower[ti,tj]=row
            mu=lower.T@v;eta=lower[1,:]
            # Positive sums of squares avoid cancellation in nearly aliased
            # original coefficient coordinates.
            gradient=shapes[i]*mu[None,:]+logits[i,:,None]*eta[None,:]
            result[i]=np.sqrt(np.sum(gradient*gradient,axis=1))
        return result
    if "covariance_factor_tri_draws" in state:
        if nulls is None:raise ValueError("AFT factor state lacks structural estimability evidence")
        se=factor_se(state["covariance_factor_tri_draws"],a,ell)
        se0=factor_se(state.get("point_covariance_factor_tri"),np.array([a0]),ell0[None,:])[0]
    else:
        # Legacy full-rank synthetic contract; production uses stable factors.
        if "covariance_tri_draws" not in state or "point_covariance_tri" not in state:
            raise ValueError("AFT covariance draws are missing")
        def covariance_se(packed,shapes,logits):
            packed=np.atleast_2d(np.asarray(packed,float))
            if packed.shape!=(len(shapes),width) or not np.isfinite(packed).all():
                raise ValueError("Invalid AFT covariance dimensions")
            mu=packed@(v[ti]*v[tj]*(2-(ti==tj)))
            cross=packed@np.where((ti==1)|(tj==1),v[np.where(ti==1,tj,ti)],0.)
            eta=packed[:,2]
            variance=shapes[:,None]**2*mu[:,None]+2*shapes[:,None]*logits*cross[:,None]+logits**2*eta[:,None]
            if (variance < -1e-9).any():raise ValueError("Invalid AFT joint covariance")
            return np.sqrt(np.maximum(variance,0))
        se=covariance_se(state["covariance_tri_draws"],a,ell)
        se0=covariance_se(state["point_covariance_tri"],np.array([a0]),ell0[None,:])[0]
    if not np.isfinite(se).all() or not np.isfinite(se0).all():
        raise ValueError("Nonfinite AFT pivot standard errors")
    if (se<=1e-12).any() or (se0<=1e-12).any():
        return full_support("aft_studentization_not_identified")
    pivot=(ell-ell0)/se
    tail=(1-level)/2
    low,high=np.quantile(pivot,[tail,1-tail],axis=0,method="weibull")
    lower,upper=expit(ell0-high*se0),expit(ell0-low*se0)
    point_widened=int(np.count_nonzero((lower>point)|(upper<point)))
    lower=np.minimum(lower,point);upper=np.maximum(upper,point)
    info=state.get("point_information_projection")
    if info is not None:
        info=np.asarray(info,float)
        if info.ndim!=2 or info.shape[1]!=q or not np.isfinite(info).all():
            raise ValueError("Invalid point information projection")
        gradients=a0*(info@v)[None,:]+ell0[:,None]*info[:,1][None,:]
        info_se=np.sqrt(np.sum(gradients*gradients,axis=1))
        z=NormalDist().inv_cdf((1+level)/2)
        lower=np.minimum(lower,expit(ell0-z*info_se))
        upper=np.maximum(upper,expit(ell0+z*info_se))
    curve_diagnostics={}
    if state.get("aft_uncertainty_method")=="stratified_block_bootstrap_t_logit_information_curve_union":
        from .bands import bootstrap_band
        # Retain both defined constructions. The curve envelope also avoids
        # relying solely on noisy local standard errors in small court samples.
        curve_lower,curve_upper,calibration=bootstrap_band(expit(ell),point,level)
        lower=np.minimum(lower,curve_lower)
        upper=np.maximum(upper,curve_upper)
        curve_diagnostics={"curve_"+key:value for key,value in calibration.items()}
    # Outward-only shape enforcement preserves every pointwise interval.
    lower=np.minimum.accumulate(lower)
    upper=np.maximum.accumulate(upper[::-1])[::-1]
    informative=not bool(np.all((lower==0)&(upper==1)))
    return lower,upper,dict(informative=informative,calibration_replicates=count,
        unidentified_time_count=curve_diagnostics.get("curve_unidentified_time_count",0),
        point_inclusion_widened_time_count=point_widened,**curve_diagnostics)


def intervals(state, x, point_survival):
    if not state.get("validated", False):
        raise ValueError("Uncertainty state has not been scientifically validated")
    point = np.asarray(point_survival, float)
    times = np.asarray(state["times"], float)
    if (point.ndim != 1 or not len(point) or len(point) > len(times) or not np.isfinite(point).all()
            or (point < 0).any() or (point > 1).any() or (np.diff(point) > 1e-10).any()):
        raise ValueError("Point prediction does not match the uncertainty grid")
    times, level = times[:len(point)], float(state.get("confidence_level", .95))
    simultaneous = state.get("band_method") in ("simultaneous_daily_grid", "union_supremum_daily_grid")
    diagnostics = {}
    if simultaneous and not np.array_equal(times, np.arange(1,len(point)+1)):
        raise ValueError("Simultaneous daily band requires the contiguous grid starting at day1")
    studentized=state["kind"]=="aft" and bool(state.get("studentized"))
    if studentized:
        lower,upper,diagnostics=_aft_studentized(state,x,point,times,level)
    elif state["kind"] == "cox_influence":
        covariance = np.asarray(state["cov_beta"], float)
        profile = _profile(x, len(covariance)) - np.asarray(state["center"], float)
        cross = np.asarray(state["cov_beta_log_baseline"], float)[:, :len(point)]
        baseline = np.asarray(state["var_log_baseline"], float)[:len(point)]
        variance = profile @ covariance @ profile + 2 * profile @ cross + baseline
        if not np.isfinite(variance).all() or (variance < -1e-9).any():
            raise ValueError("Invalid joint coefficient/baseline variance")
        se = np.sqrt(np.maximum(variance, 0))
        z = NormalDist().inv_cdf((1 + level) / 2)
        if simultaneous:
            from .bands import gaussian_critical
            cross_profile = profile @ cross
            full_baseline = np.asarray(state["cov_log_baseline"], float)[:len(point), :len(point)]
            joint = profile @ covariance @ profile + cross_profile[:,None] + cross_profile[None,:] + full_baseline
            if not np.allclose(np.diag(joint), variance, rtol=1e-7, atol=1e-10):
                raise ValueError("Joint baseline covariance disagrees with marginal variance")
            known = ~np.asarray(state.get("pre_event_mask", np.zeros(len(times),bool)),bool)[:len(point)]
            identified = known & (se > 1e-12)
            z = gaussian_critical(joint[np.ix_(identified,identified)], level,
                draws=state.get("gaussian_replicates",1999), seed=state.get("gaussian_seed",20261106))
            diagnostics = dict(critical_value=z, unidentified_time_count=int((~identified).sum()),
                               calibration_replicates=state.get("gaussian_replicates",1999))
        lower, upper = point.copy(), point.copy()
        if "point_coefficients" in state and "log_baseline" in state:
            interior = ~np.asarray(state.get("pre_event_mask", np.zeros(len(times), bool)), bool)[:len(point)]
            log_hazard = np.asarray(state["log_baseline"], float)[:len(point)] + profile @ np.asarray(state["point_coefficients"], float)
            q = log_hazard[interior]
            if not np.isfinite(q).all():
                raise ValueError("Invalid native log cumulative hazard")
        else:
            interior = (point > 0) & (point < 1)
            q = np.log(-np.log(point[interior]))
            if np.any(point == 0):
                raise ValueError("Boundary prediction requires stable native log cumulative hazard")
        lower[interior] = np.exp(-np.exp(np.minimum(q + z * se[interior], 709)))
        upper[interior] = np.exp(-np.exp(np.minimum(q - z * se[interior], 709)))
        # Widen only: preserve conservative inversion if individual bounds cross
        # their temporal neighbors because their standard errors differ.
        if simultaneous:
            from .bands import monotone_closure, gaussian_process
            if identified.any():
                errors=gaussian_process(joint[np.ix_(identified,identified)],
                    draws=state.get("gaussian_replicates",1999),seed=state.get("gaussian_seed",20261106))
                native_q=(np.asarray(state["log_baseline"],float)[:len(point)]
                          +profile@np.asarray(state["point_coefficients"],float))
                sampled=np.exp(-np.exp(np.minimum(native_q[identified]+errors,709)))
                absolute=float(np.quantile(np.max(np.abs(sampled-point[identified]),axis=1),level,method="weibull"))
                lower=np.minimum(lower,np.clip(point-absolute,0,1))
                upper=np.maximum(upper,np.clip(point+absolute,0,1))
                diagnostics["probability_supremum_critical"]=absolute
            lower[~identified], upper[~identified] = 0., 1.
            lower, upper = monotone_closure(lower,upper)
        else:
            lower = np.minimum.accumulate(lower)
            upper = np.maximum.accumulate(upper[::-1])[::-1]
    else:
        draws = _draws(state, x, len(point))
        tail = (1 - level) / 2
        # Type6 positions use q*(B+1), avoiding the inward tail shift of the
        # default linear rule when the number of costly native refits is small.
        if simultaneous:
            from .bands import bootstrap_band
            lower, upper, diagnostics = bootstrap_band(draws,point,level)
        else:
            lower, upper = np.quantile(draws, [tail, 1 - tail], axis=0, method="weibull")
    summary = summarize_bands(times, lower, upper, level=level)
    if simultaneous:
        summary["scope"] = "approximate pointwise survival probabilities and estimated median confidence interval within the horizon; not an individual event-date range"
    summary.update(diagnostics)
    summary.setdefault("informative",not bool(np.all((lower==0)&(upper==1))))
    summary.update(approximate=True, coverage_claim="pointwise_survival_and_median",
                   joint_coverage_supported=False, band_method=state.get("band_method","pointwise"),
                   method=state.get("method", state["kind"]),
                   conditioning=state.get("conditioning", []),
                   successful_replicates=state.get("successful_replicates"))
    if studentized:
        summary["band_method"]=state.get("aft_uncertainty_method","stratified_block_bootstrap_t_logit")
    return summary, lower, upper

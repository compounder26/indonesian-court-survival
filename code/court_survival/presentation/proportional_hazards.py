"""Exploratory PH diagnostics for the frozen Coxnet prognostic indices.

Auxiliary unpenalized one-covariate Breslow models use matched held-out cases.
They recalibrate each saved index, not the original multivariable coefficients.
Court-cluster sandwich inference is conditional on the saved fit. It is not a
Grambsch--Therneau test of every penalized coefficient, nor external validation.
"""
from __future__ import annotations

import gc
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..runtime import ROOT, sha256, write_json

BOUNDS = (0, 15, 30, 60, 90, 120, 180, 270)
PRIMARY_BOUNDS = (0, 15, 30, 60, 90)
WINDOWS = ('primary', 'short_term', 'followup')
LIMITATION = (
    "Tests concern a recalibrated frozen prognostic index, not each original "
    "Coxnet coefficient. Index compression, nonlinear miscalibration, omitted "
    "effects, selection and non-PH can all cause time variation. Court-robust "
    "inference is conditional on the saved fit; development uncertainty and "
    "prior examination of this internal test set are not incorporated."
)


def risk_terms(z, time, event, beta):
    """Exact one-covariate Breslow likelihood, information and case scores.

    Censorings at an event time remain in its risk set. Case scores include
    compensator terms, so their sums by court yield a cluster sandwich meat.
    """
    z, time, event = np.asarray(z, float), np.asarray(time, float), np.asarray(event, bool)
    order = np.argsort(-time, kind="stable")
    x, t, e = z[order], time[order], event[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(t))]
    ends = np.r_[starts[1:], len(t)]
    group = np.repeat(np.arange(len(starts)), ends - starts)
    d = np.add.reduceat(e.astype(float), starts)
    eta = beta * x
    shift = eta.max()
    w = np.exp(eta - shift)
    s0 = np.cumsum(w)[ends - 1]
    s1 = np.cumsum(w * x)[ends - 1]
    s2 = np.cumsum(w * x * x)[ends - 1]
    mean = s1 / s0
    variance = np.maximum(0., s2 / s0 - mean * mean)
    increment = d / s0
    a = np.cumsum(increment[::-1])[::-1]
    b = np.cumsum((increment * mean)[::-1])[::-1]
    residual = e * (x - mean[group]) - w * (x * a[group] - b[group])
    original = np.empty(len(z))
    original[order] = residual
    return dict(
        loglike=float(np.dot(e, eta) - np.dot(d, np.log(s0) + shift)),
        score=float(np.dot(e, x) - np.dot(d, mean)),
        information=float(np.dot(d, variance)), case_score=original,
        order=order, group=group, d=d, mean=mean, variance=variance,
        weight=w, increment=increment, event=e, z=x, time=t,
    )


def fit_index(z, time, event, court, n_courts):
    """Fit a diagnostic calibration slope; no production estimator is altered."""
    z, time, event = np.asarray(z, float), np.asarray(time, float), np.asarray(event, bool)
    if len(z) < 2 or event.sum() == 0 or np.std(z) < 1e-10:
        raise ValueError("Insufficient index variation or events")
    objective = lambda beta: risk_terms(z, time, event, beta)["score"]
    lo, hi = -2., 2.
    while objective(lo) * objective(hi) > 0 and hi < 32:
        lo, hi = lo * 2, hi * 2
    root = optimize.root_scalar(objective, bracket=(lo, hi), xtol=1e-10)
    if not root.converged or abs(root.root) > 30:
        raise ValueError("Unbounded or unconverged diagnostic slope")
    terms = risk_terms(z, time, event, root.root)
    if terms["information"] <= 1e-10:
        raise ValueError("Diagnostic information is singular")
    clustered = np.bincount(court, weights=terms["case_score"], minlength=n_courts)
    influence = clustered / terms["information"]
    se = np.sqrt(np.dot(influence, influence) * n_courts / (n_courts - 1))
    return dict(beta=float(root.root), se=float(se), influence=influence, terms=terms)


def logtime_test(fit, court, n_courts):
    """Court-robust score test for index * log(1+t), with slope as nuisance."""
    r = fit["terms"]
    order, group = r["order"], r["group"]
    g = np.log1p(r["time"])
    g = (g - np.mean(g[r["event"]])) / np.std(g[r["event"]])
    # g is constant inside a tied-time group.
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(r["time"]))]
    gg = g[starts]
    cross = float(np.dot(r["d"] * r["variance"], gg))
    a = np.cumsum((r["increment"] * gg)[::-1])[::-1]
    b = np.cumsum((r["increment"] * gg * r["mean"])[::-1])[::-1]
    psi = (r["event"] * g * (r["z"] - r["mean"][group])
           - r["weight"] * (r["z"] * a[group] - b[group]))
    raw_score = float(np.sum(r["event"] * g * (r["z"] - r["mean"][group])))
    psi -= cross / r["information"] * r["case_score"][order]
    cluster = np.bincount(np.asarray(court)[order], weights=psi, minlength=n_courts)
    variance = float(np.dot(cluster, cluster) * n_courts / (n_courts - 1))
    efficient_score = raw_score - cross / r["information"] * r["score"]
    statistic = efficient_score ** 2 / variance
    return dict(statistic=float(statistic), df=1, p=float(stats.chi2.sf(statistic, 1)))


def interval_support(time, event, courts, bounds=BOUNDS, *, min_events=100, min_risk=200, min_courts=20):
    """Contiguous support from zero; keep the first rejected interval explicit."""
    time, event, courts = np.asarray(time, float), np.asarray(event, bool), np.asarray(courts)
    intervals = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        active = time > left
        observed = event & active & (time <= right)
        entry = dict(start=int(left), end=int(right), n_at_start=int(active.sum()),
                     events=int(observed.sum()), event_courts=len(np.unique(courts[observed])))
        entry['supported'] = bool(entry['n_at_start'] >= min_risk and entry['events'] >= min_events
                                  and entry['event_courts'] >= min_courts)
        intervals.append(entry)
        if not entry['supported']:
            break
    supported = [i for i in intervals if i['supported']]
    return dict(status='complete' if len(supported) == len(bounds)-1 else 'partial',
                requested_horizon=int(bounds[-1]), supported_horizon=supported[-1]['end'] if supported else 0,
                intervals=intervals, thresholds=dict(min_events=min_events, min_risk=min_risk, min_courts=min_courts))


def diagnostic_tasks(tasks, window=90):
    """Select every saved full Cox arm, with an explicit tuning-window key."""
    if window not in BOUNDS or window < 30:
        raise ValueError('Diagnostic window must be a fixed boundary of at least 30 days')
    selected = [tuple(t[:5])+(int(window),) for t in tasks
                if t[0] == 'complete_case' and t[2] == 'full' and t[3] == 'cox']
    keys = {(t[1], t[4]) for t in selected}
    expected = {(0, 'context')} | {(d, a) for d in (15, 30, 45, 60) for a in ('context', 'process')}
    if len(selected) != 9 or keys != expected:
        raise ValueError('Nine full Cox checkpoint/arm models required')
    return selected


def adjust_index_tests(records, windows=WINDOWS):
    """Keep all planned models in each BH family; unsupported tests get no q."""
    from ..pooled.utils import _bh_adjust
    for window in windows:
        tests = [r[window] for r in records]
        estimable = [t.get('status') == 'estimable' and 'p' in t for t in tests]
        adjusted = _bh_adjust([t['p'] if ok else 1. for t, ok in zip(tests, estimable)])
        for test, ok, q in zip(tests, estimable, adjusted):
            test.pop('q', None)
            if ok:
                test['q'] = float(q)
        # Identical horizons can belong to different families. Preserve that
        # distinction rather than silently overwriting their log-time q values.
        trend = [r.get('logtime', {}).get(str(r[window].get('horizon'))) for r in records]
        valid = [ok and t is not None and 'p' in t for ok, t in zip(estimable, trend)]
        adjusted = _bh_adjust([t['p'] if ok else 1. for t, ok in zip(trend, valid)])
        for test, ok, q in zip(trend, valid, adjusted):
            if ok:
                test.setdefault('q_by_family', {})[window] = float(q)
                if window == 'followup':
                    test['q'] = float(q)  # legacy follow-up display key


def analyse_index(z, time, event, courts, *, min_events=100, min_risk=200, min_courts=20,
                  primary_horizon=90):
    """Common matched cases; fixed follow-up bins admitted by support only."""
    z, time, event = np.asarray(z, float), np.asarray(time, float), np.asarray(event, bool)
    if not (np.isfinite(z).all() and np.isfinite(time).all() and (time > 0).all()):
        raise ValueError("Finite scores and positive residual times required")
    court, labels = pd.factorize(courts, sort=True)
    n_courts = len(labels)
    if n_courts < min_courts:
        raise ValueError("Insufficient independent courts")
    sd = z.std()
    if sd < 1e-10:
        raise ValueError("Constant prognostic index")
    z = (z - z.mean()) / sd
    if primary_horizon not in BOUNDS or primary_horizon < 30:
        raise ValueError('Primary horizon must be a fixed boundary of at least 30 days')
    support = interval_support(time, event, court, min_events=min_events, min_risk=min_risk, min_courts=min_courts)
    bins, influences = [], []
    cutoff = stats.t.ppf(.975, n_courts - 1)
    for interval in support['intervals']:
        if not interval['supported']:
            break
        left, right = interval['start'], interval['end']
        active = time > left
        observed = event[active] & (time[active] <= right)
        event_courts = len(np.unique(court[active][observed]))
        if observed.sum() < min_events or active.sum() < min_risk or event_courts < min_courts:
            break
        fit = fit_index(z[active], np.minimum(time[active], right) - left,
                        observed, court[active], n_courts)
        beta, se = fit["beta"], fit["se"]
        bins.append(dict(start=left, end=right, n_at_start=int(active.sum()),
                         events=int(observed.sum()), event_courts=event_courts,
                         beta=beta, se=se, hr=float(np.exp(beta)),
                         hr_low=float(np.exp(beta - cutoff * se)),
                         hr_high=float(np.exp(beta + cutoff * se))))
        influences.append(fit["influence"])
    beta = np.array([b["beta"] for b in bins])
    influence = np.array(influences)
    cov = influence @ influence.T * n_courts / (n_courts - 1)

    def equal_slopes(horizon):
        k = sum(b['end'] <= horizon for b in bins)
        detail = dict(horizon=int(horizon), supported_horizon=min(support['supported_horizon'], int(horizon)),
                      interval_bounds=[b for b in BOUNDS if b <= horizon])
        if k < 2 or support['supported_horizon'] < horizon:
            return dict(detail, status='unsupported', reason='Required follow-up intervals fail prespecified support gates')
        contrast = np.column_stack([-np.ones(k - 1), np.eye(k - 1)])
        diff = contrast @ beta[:k]
        variance = contrast @ cov[:k, :k] @ contrast.T
        rank = np.linalg.matrix_rank(variance)
        if rank != k - 1:
            return dict(detail, status='unsupported', reason='Singular court-robust slope contrast',
                        nominal_df=k-1, covariance_rank=int(rank))
        statistic = float(diff @ np.linalg.solve(variance, diff))
        return dict(detail, status='estimable', statistic=statistic, df=k - 1,
                    p=float(stats.chi2.sf(statistic, k - 1)))

    trend, residual_bins = {}, []
    followup_horizon = support['supported_horizon']
    for horizon in sorted({30, primary_horizon, followup_horizon}):
        if horizon < 30 or horizon > followup_horizon:
            continue
        key = str(horizon)
        observed = event & (time <= horizon)
        fit = fit_index(z, np.minimum(time, horizon), observed, court, n_courts)
        trend[key] = dict(horizon=horizon, calibration_beta=fit["beta"],
                          calibration_se=fit["se"], **logtime_test(fit, court, n_courts))
        if horizon == followup_horizon:
            r = fit["terms"]
            mask = r["event"]
            # Globally scaled Schoenfeld residuals of the auxiliary index model.
            residual = (r["z"] - r["mean"][r["group"]])[mask] * observed.sum() / r["information"]
            event_times = r["time"][mask]
            for left in np.arange(0, horizon, 5):
                take = (event_times > left) & (event_times <= left + 5)
                if take.sum() >= 30:
                    residual_bins.append(dict(day=float(event_times[take].mean()),
                                              mean=float(residual[take].mean()), events=int(take.sum())))
    delta = beta[1] - beta[0] if len(bins) >= 2 else np.nan
    delta_se = np.sqrt(max(0., cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])) if len(bins) >= 2 else np.nan
    return dict(n_cases=len(z), events=int(event.sum()), n_courts=n_courts,
                index_sd=float(sd), bins=bins, primary=equal_slopes(primary_horizon),
                short_term=equal_slopes(30), followup=equal_slopes(followup_horizon),
                support=support, logtime=trend,
                later_to_early_hr_ratio=float(np.exp(delta)),
                later_to_early_hr_ratio_low=float(np.exp(delta - cutoff * delta_se)),
                later_to_early_hr_ratio_high=float(np.exp(delta + cutoff * delta_se)),
                residual_bins=residual_bins)


def saved_diagnostics(window=90):
    """Reuse exact saved estimators/encoders and verify their prediction identity."""
    from joblib import load
    from ..pooled.checkpoints import load_checkpoint_rows
    from ..pooled.dataset import pooled_frames
    from ..pooled.training import fitted_config, select_cohort, planned_tasks, directory_for, checked_receipt, OUT
    from ..pooled.utils import signature
    cfg = fitted_config()
    if window not in cfg['analysis_settings']['target']['windows']:
        raise ValueError('Requested tuning window is absent from the frozen model configuration')
    tasks = diagnostic_tasks(planned_tasks(), window)
    bindings = {}
    for task in tasks:
        directory = directory_for(task)
        if checked_receipt(directory) is None:
            raise ValueError(f"Incomplete saved Coxnet fit: {directory}")
        bindings[str(directory.relative_to(ROOT))] = sha256(directory / "receipt.json")
    rows, _ = load_checkpoint_rows(cfg)
    digest = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes()).hexdigest()
    producers = {name: sha256(ROOT / "code/court_survival" / name) for name in (
        "presentation/proportional_hazards.py", "pooled/encoding.py", "pooled/checkpoints.py",
        "pooled/dataset.py", "pooled/cohort.py")}
    settings = dict(bounds=BOUNDS, min_events=100, min_risk=200, min_courts=20,
                    tuning_window_days=int(window), primary_horizon=int(window), short_term_horizon=30,
                    primary_basis='omnibus equality of all interval slopes through the exact primary horizon',
                    unsupported_policy='Exact primary unavailable when any required interval fails; never silently truncate',
                    model_scope='all nine full checkpoint/information-arm Coxnet models',
                    cohort="entire matched test_evaluation; no subsampling", ties="Breslow",
                    uncertainty="court-cluster sandwich conditional on frozen score",
                    multiplicity=f"BH separately across {len(tasks)} planned models for each test/window; unsupported slots count as p=1 internally and receive no q")
    current = signature(dict(models=bindings, rows=digest, producers=producers, settings=settings, cfg=cfg))
    path = OUT / "proportional_hazards.json"
    if path.exists():
        previous = json.loads(path.read_text("utf-8"))
        if previous.get("signature") == current and previous.get("status") == "complete":
            return previous
    receipt = dict(status="running", signature=current, saved_estimators_refitted=False,
                   auxiliary_calibration_models_fitted=True, exploratory_after_previous_results=True,
                   limitations=LIMITATION, model_receipt_sha256=bindings, producer_sha256=producers,
                   checkpoint_rows_sha256=digest, settings=settings, results=[])
    for day in (0, 15, 30, 45, 60):
        selected = select_cohort(rows, "complete_case", day, cfg)
        evaluation = pooled_frames(selected, day, cfg)["test_evaluation"]
        courts = evaluation.court_type.astype(str) + "|" + evaluation.court_name.astype(str)
        for task in [t for t in tasks if t[1] == day]:
            directory = directory_for(task)
            print(f"PH diagnostic day{day}/{task[4]}/{task[2]}/window{window}: {len(evaluation):,} matched test cases", flush=True)
            model = load(directory / "model.joblib")
            x = model["encoder"].transform(evaluation)
            if list(model["encoder"].names_) != list(model["names"]):
                raise ValueError("Saved design columns differ")
            if model.get('tuning_window_days') != window:
                raise ValueError('Saved model tuning-window key differs')
            z = np.asarray(x @ model["fit"]["coefficients"]).ravel()
            saved = pd.read_parquet(directory / "predictions.parquet", columns=["case_id", "time", "survival", "score_member"])
            saved = saved.loc[saved.time.eq(30) & saved.score_member].set_index("case_id")
            s30 = np.concatenate([np.array([curve(30) for curve in
                model["fit"]["estimator"].predict_survival_function(x[i:i+1024].toarray())])
                for i in range(0, len(evaluation), 1024)])
            np.testing.assert_allclose(s30, saved.loc[evaluation.case_id, "survival"], rtol=1e-10, atol=1e-12)
            result = analyse_index(z, evaluation.residual_days, evaluation.event, courts, primary_horizon=window)
            result.update(origin_days=day, arm=task[4], specification=task[2],
                          tuning_window_days=int(window), model_key=str(directory.relative_to(ROOT)),
                          encoded_predictors=len(model["names"]), s30_identity_verified=True,
                          case_ids_sha256=hashlib.sha256(pd.util.hash_pandas_object(evaluation.case_id, index=False).to_numpy().tobytes()).hexdigest())
            receipt["results"].append(result)
            write_json(path, receipt)
            del model, x, saved
            gc.collect()
    adjust_index_tests(receipt['results'])
    receipt.update(status="complete", completed_utc=pd.Timestamp.now(tz="UTC").isoformat())
    write_json(path, receipt)
    return receipt


def notebook_proportional_hazards(window=90):
    """Return numerical results plus two figures, and save one current receipt."""
    import matplotlib.pyplot as plt
    from IPython.display import display
    receipt = saved_diagnostics(window=window)
    records = receipt["results"]
    summary = pd.DataFrame([dict(day=r["origin_days"],arm=r['arm'],specification=r['specification'],
        tuning_window_days=r['tuning_window_days'],model_key=r['model_key'],
        cases=r["n_cases"], courts=r["n_courts"], encoded_predictors=r["encoded_predictors"],
        hr_0_15=r['bins'][0]['hr'] if r['bins'] else np.nan,
        hr_15_30=r['bins'][1]['hr'] if len(r['bins'])>1 else np.nan,
        later_early_ratio=r["later_to_early_hr_ratio"], ratio_low=r["later_to_early_hr_ratio_low"],
        ratio_high=r["later_to_early_hr_ratio_high"],primary_status=r['primary']['status'],
        primary_horizon=r['primary']['horizon'],primary_supported_horizon=r['primary']['supported_horizon'],
        primary_chi2=r['primary'].get('statistic',np.nan),primary_df=r['primary'].get('df',np.nan),
        primary_p=r['primary'].get('p',np.nan),primary_q=r['primary'].get('q',np.nan),
        short_term_status=r['short_term']['status'],short_term_p=r['short_term'].get('p',np.nan),
        short_term_q=r['short_term'].get('q',np.nan),followup_status=r['followup']['status'],
        followup_end=r['followup']['horizon'],followup_chi2=r['followup'].get('statistic',np.nan),
        followup_df=r['followup'].get('df',np.nan),followup_q=r['followup'].get('q',np.nan),
        logtime_q=r['logtime'].get(str(r['followup']['horizon']),{}).get('q',np.nan)) for r in records])
    for kind in ("slopes", "residuals"):
        fig, axes = plt.subplots(5, 2, figsize=(15, 18), squeeze=False)
        axes[0,1].axis('off')
        axes[0,1].text(.5,.5,'Day 0: context only',ha='center',va='center',transform=axes[0,1].transAxes)
        for r in records:
            ax = axes[(0, 15, 30, 45, 60).index(r["origin_days"]), ('context','process').index(r['arm'])]
            if kind == "slopes":
                b = pd.DataFrame(r["bins"])
                if len(b):
                    ax.errorbar(np.arange(len(b)), b.hr, yerr=[b.hr-b.hr_low, b.hr_high-b.hr],
                            fmt="o-", color="#155e75", capsize=4)
                    ax.set_xticks(np.arange(len(b)), [f"({int(a)}, {int(c)}]" for a, c in zip(b.start, b.end)], rotation=25)
                ax.set_yscale("log")
                ax.set_ylabel("Judgment HR per 1 SD of saved risk score")
                ax.axhline(1, color="gray", ls=":", lw=1)
                ax.set_xlabel("Residual follow-up window (days)")
            else:
                b = pd.DataFrame(r["residual_bins"])
                if len(b):
                    ax.plot(b.day, b["mean"], "o-", color="#7c3aed", markersize=3)
                ax.axhline(0, color="gray", ls="--", lw=1)
                ax.set_xlabel("Residual days after prediction checkpoint")
                ax.set_ylabel("Mean scaled Schoenfeld residual")
            primary=r['primary']
            status=(f"primary {window}d q={primary['q']:.3g}" if 'q' in primary else
                    f"primary {window}d unavailable; support through {primary['supported_horizon']}d")
            ax.set_title(f"Day {r['origin_days']} · {r['arm']} | {r['n_cases']:,} cases, {r['n_courts']} courts\n{status}",fontsize=10)
            ax.grid(alpha=.2)
        title = (f"Frozen {window}-day-tuned Coxnet risk-score effect by follow-up window\n95% court-cluster intervals; primary tests compare all windows through {window} days"
                 if kind == "slopes" else "Residual time patterns in auxiliary risk-score calibration models\nFive-day event bins; descriptive curves, without confidence bands")
        fig.suptitle(title, fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, .96))
        fig.savefig(ROOT / f"outputs/figures/cox_ph_{kind}.png", dpi=135, bbox_inches="tight")
        display(fig)
        plt.close(fig)
    receipt["figure_sha256"] = {f"outputs/figures/cox_ph_{kind}.png":
        sha256(ROOT / f"outputs/figures/cox_ph_{kind}.png") for kind in ("slopes", "residuals")}
    write_json(ROOT / "outputs/expanded_pooled/proportional_hazards.json", receipt)
    return summary

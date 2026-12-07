"""Bounded synthetic operating checks, never proof of population coverage.

Known marginal truths assess candidate conditional intervals. Twenty datasets
and 39 draws cannot establish nominal 95% coverage, especially for sparse
profiles, selected penalties, finite forests or unexamined dependence patterns.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
from statistics import NormalDist
import threading
import time as clock

import numpy as np
import pandas as pd
import psutil
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from . import inference, producer
from .cox import prepare_influence
from .forest import pack_forest, predict_forest
from .km import weighted_curve
from .resampling import block_summary, block_weights
from ..parametric import models
from ..pooled.cox import fit_cox_path

METHODS = ('cox_influence', 'cox_elastic_frw', 'cox_lasso_frw', 'aft', 'aft_unpenalized', 'km', 'forest')
SCENARIOS = ('independent', 'shared_week')


def _profile_names(method):
    return ('pooled_reference',) if method == 'km' else ('reference', 'zero_effect_court_contrast')


def protocol(datasets=20, replicates=39, seed=20261106, seconds=900, n=400, trees=40):
    """Declare settings before examining any synthetic performance."""
    if (any(type(v) is not int for v in (datasets, replicates, seed, n, trees))
            or datasets < 1 or replicates < 2 or seed < 0 or n < 80 or trees < 1
            or not np.isfinite(seconds) or not 0 < seconds <= 2400):
        raise ValueError('Require positive bounded pilot settings, n>=80 and at least two draws')
    config = dict(datasets_per_scenario=datasets, replicates=replicates, seed=seed, seconds=float(seconds),
        n=n, courts=8, weeks=20, shared_week_rho=.35, block_days=7, min_blocks=8,
        times=list(range(1, 181)), windows=[30, 60, 90, 180], baseline_scale=90., aft_shape=2.,
        administrative_cutoff_days=400, random_censor_lower_days=15., random_censor_upper_days=300.,
        censoring_law='minimum_of_administrative_and_independent_uniform',
        cox_alpha=1e-5, aft_alpha=.0001, aft_unpenalized_alpha=0., forest_trees=trees, forest_leaf=10,
        forest_max_samples=min(n, 200), max_rss_bytes=2**30, cpu_threads=1,
        scenarios=list(SCENARIOS), methods=list(METHODS), release_validation=False,
        conditioning='known fixed design encoding, named courts, fixed selected penalties and forest settings',
        generators='exponential PH; log-logistic AFT; homogeneous exponential KM; nonlinear PH forest',
        censoring='minimum of 400 minus registration day and independent Uniform(15,300) follow-up days',
        dependence='Gaussian copula with known logistic/exponential margins; independent court-week shocks',
        estimands='separate daily marginal and endpoint probability coverage; coarsened first daily median within each horizon; joint metrics retained without a joint95% claim',
        profiles=['reference', 'zero_effect_court_contrast'], km_profile='pooled_reference',
        release_claim='pointwise_survival_and_median',
        band_method='union_supremum_daily_grid', confidence_level=.95,
        band_construction='union_standardized_and_probability_supremum',
        band_recalibration='each_window_prefix',
        median_target='first_daily_crossing_or_not_identified_within_horizon',
        aft_uncertainty_method='stratified_block_bootstrap_t_logit_information_curve_union',
        singleton_stratum_policy='condition_fixed',aft_bread_policy='equilibrated_estimable_subspace',
        gaussian_replicates=1999, gaussian_seed=20261106,
        interval_quantile_method='weibull_type6',
        precision_reason=f'{datasets} datasets and {replicates} draws per chunk are insufficient for production 95% coverage validation')
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(config=config, config_sha256=digest)


def generate_sample(family, scenario, dataset, config):
    """Return synthetic observations, a reference-court profile and exact truth."""
    if family not in ('cox', 'aft', 'km', 'forest') or scenario not in SCENARIOS:
        raise ValueError('Unknown synthetic family or dependence scenario')
    rng = np.random.default_rng(np.random.SeedSequence([config['seed'], dataset,
        ('cox', 'aft', 'km', 'forest').index(family), SCENARIOS.index(scenario)]))
    n, courts, weeks = config['n'], config['courts'], config['weeks']
    court = np.arange(n) % courts
    rng.shuffle(court)
    week = rng.integers(0, weeks, n)
    day = week * 7 + rng.integers(0, 7, n)
    continuous = rng.normal(size=(n, 2))
    x = np.column_stack([continuous, np.eye(courts)[court, 1:]])
    profile = np.zeros(x.shape[1])
    eta = x @ np.r_[.35, -.2, np.linspace(-.2, .2, courts - 1)]
    profile_eta = 0.
    if family == 'forest':
        eta += .35 * (continuous[:, 0]**2 - 1)
        profile_eta = -.35
    if family == 'km':
        eta[:] = 0.
    rho = 0. if scenario == 'independent' else config['shared_week_rho']
    shock = rng.normal(size=courts * weeks)
    z = np.sqrt(rho) * shock[court * weeks + week] + np.sqrt(1 - rho) * rng.normal(size=n)
    uniform = np.clip(ndtr(z), 1e-12, 1 - 1e-12)
    times = np.asarray(config['times'], float)
    scale = config['baseline_scale']
    if family == 'aft':
        latent = scale * np.exp(eta) * (uniform / (1 - uniform))**(1 / config['aft_shape'])
        truth = 1 / (1 + (times / scale)**config['aft_shape'])
        median = int(np.ceil(scale))
    else:
        latent = -np.log1p(-uniform) * scale * np.exp(-eta)
        truth = np.exp(-times * np.exp(profile_eta) / scale)
        median = int(np.ceil(scale * np.log(2) * np.exp(-profile_eta)))
    censor = np.minimum(config['administrative_cutoff_days'] - day,
        rng.uniform(config['random_censor_lower_days'], config['random_censor_upper_days'], n))
    frame = pd.DataFrame(dict(case_id=np.arange(n), court_type='PA',
        court_name=np.array([f'Synthetic court {j}' for j in range(courts)])[court],
        registration_date=pd.Timestamp('2026-01-01') + pd.to_timedelta(day, unit='D'),
        event=latent <= censor, residual_days=np.minimum(latent, censor)))
    profiles = {'pooled_reference' if family == 'km' else 'reference':
        dict(x=profile.copy(), truth_survival=truth.copy(), truth_median=median,
             court_name=None if family == 'km' else 'Synthetic court 0')}
    if family != 'km':
        contrast = profile.copy()
        contrast[5] = 1.  # Court4 has true coefficient zero in the declared grid.
        profiles['zero_effect_court_contrast'] = dict(x=contrast, truth_survival=truth.copy(),
            truth_median=median, court_name='Synthetic court 4')
    return dict(frame=frame, x=x, profile=profile, truth_survival=truth,
                truth_median=median, dependence_rho=rho, profiles=profiles, censor_time=censor)


def negative_controls():
    """Sparse named-court profiles are unavailable, rather than labelled 95%."""
    controls = []
    for name, dates in [('few_blocks', ['2026-01-01'] * 4 + ['2026-01-09'] * 4),
                        ('rare_court', ['2026-01-01'])]:
        frame = pd.DataFrame(dict(court_type='PA', court_name='Sparse synthetic court', registration_date=dates))
        row = block_summary(frame)['courts'][0]
        controls.append(dict(name=name, available=row['available'], reason=row['reason'],
            n=row['n'], n_blocks=row['n_blocks'], nominal_coverage_claim=False))
    return controls


def wilson(covered, n, level=.95):
    """Binomial Monte Carlo uncertainty for coverage, including zero trials."""
    if not n:
        return dict(covered=covered, n=0, estimate=None, lower=None, upper=None)
    z = NormalDist().inv_cdf((1 + level) / 2)
    p, denominator = covered / n, 1 + z*z / n
    center = (p + z*z / (2*n)) / denominator
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return dict(covered=covered, n=n, estimate=p,
                lower=0. if covered == 0 else max(0., center-half),
                upper=1. if covered == n else min(1., center+half))


def _daily_coverage(times, covered, n):
    """Separate marginal binomial counts, never pool correlated time points."""
    days, counts = np.asarray(times, float), np.asarray(covered, float)
    if (days.ndim != 1 or not len(days) or counts.shape != days.shape
            or not np.isfinite(days).all() or np.any(days < 1) or np.any(days != np.floor(days))
            or np.any(np.diff(days) != 1) or n < 0 or int(n) != n
            or not np.isfinite(counts).all() or np.any(counts != np.floor(counts))
            or np.any(counts < 0) or np.any(counts > n)):
        raise ValueError('Invalid daily grid or marginal coverage counts')
    intervals = [wilson(int(count), int(n)) for count in counts]
    return dict(times=days.astype(int).tolist(), covered=counts.astype(int).tolist(), n=int(n),
        **{key: [value[key] for value in intervals] for key in ('estimate', 'lower', 'upper')})


def _median_target(summary, truth_median, window):
    """A crossing beyond the display is a reporting category, not infinite T."""
    beyond = truth_median > window
    lo, hi = summary['median_lower_days'], summary['median_upper_days']
    covered = (bool(summary['median_upper_beyond_window']) if beyond else
        lo is not None and lo <= truth_median
        and (summary['median_upper_beyond_window'] or hi is not None and truth_median <= hi))
    return dict(median_covered=bool(covered), finite_median_truth=not beyond,
        beyond_window_median_truth=bool(beyond),
        truth_median_category='not_identified_within_horizon' if beyond else 'finite')


class _Budget:
    def __init__(self, config):
        self.config, self.started, self.process = config, clock.monotonic(), psutil.Process()
        self.peak, self.stop = self.process.memory_info().rss, threading.Event()
        self.monitor = threading.Thread(target=self._sample, daemon=True)
        self.monitor.start()

    def _sample(self):
        while not self.stop.wait(.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def check(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        if clock.monotonic() - self.started > self.config['seconds'] or self.peak > self.config['max_rss_bytes']:
            raise TimeoutError('Synthetic pilot resource budget exhausted')


def _native_curve(fit, profile, times):
    function = fit['estimator'].predict_survival_function(profile[None, :], alpha=fit['alpha'])[0]
    return np.where(times < function.x[0], 1., function(np.maximum(times, function.x[0])))


def _evaluate(method, sample, config, budget):
    if method not in METHODS:
        raise ValueError('Unknown operating-check method')
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
    frame, x = sample['frame'], sample['x']
    event, time = frame.event.to_numpy(bool), frame.residual_days.to_numpy(float)
    times = np.asarray(config['times'], float)
    state = dict(times=times, confidence_level=config['confidence_level'], validated=True,
        replicates_required=config['replicates'], synthetic_only=True, band_method=config['band_method'],
        band_construction=config['band_construction'],
        gaussian_replicates=config['gaussian_replicates'], gaussian_seed=config['gaussian_seed'])
    profiles = sample['profiles']
    profile_matrix = np.stack([value['x'] for value in profiles.values()])
    if method.startswith('cox'):
        fit = fit_cox_path(x, event, time, [config['cox_alpha']],
            l1_ratio=1e-6 if method == 'cox_influence' else .5 if method == 'cox_elastic_frw' else 1.)[0]
        points = np.stack([_native_curve(fit, profile, times) for profile in profile_matrix])
        if method == 'cox_influence':
            state.update(prepare_influence(fit, x, frame, times), kind='cox_influence')
        family = 'cox'
    elif method in ('aft','aft_unpenalized'):
        alpha = config['aft_unpenalized_alpha'] if method == 'aft_unpenalized' else config['aft_alpha']
        fit = models.fit('loglogistic', 'aft', x, time, event, alpha)
        points = models.predict(fit, profile_matrix, times)
        family = 'loglogistic_aft'
    elif method == 'km':
        fit, family = {}, 'km'
        points = weighted_curve(event, time, np.ones(len(frame)), times)[None, :]
    else:
        estimator = RandomSurvivalForest(n_estimators=config['forest_trees'], min_samples_leaf=config['forest_leaf'],
            max_samples=config['forest_max_samples'], random_state=config['seed'], n_jobs=1).fit(x, Surv.from_arrays(event, time))
        fit, family = dict(estimator=estimator), 'rsf'
        points = predict_forest(pack_forest(estimator, times), profile_matrix)
    failed = []
    if method != 'cox_influence':
        draws = []
        for replicate in range(config['replicates']):
            budget.check()
            try:
                if method in ('cox_elastic_frw', 'cox_lasso_frw'):
                    from .cox_weighted import fit_one
                    weights = block_weights(frame, replicate, config['seed'] + 1009, config['block_days'])
                    draws.append(fit_one(fit, x, time, event, weights, times))
                else:
                    draws.append(producer.fit_draw(family, fit, x, frame, times, replicate,
                        dict(seed=config['seed'] + 1009, block_days=config['block_days'],
                            **{key:config[key] for key in
                                ('aft_uncertainty_method','singleton_stratum_policy','aft_bread_policy')})))
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                failed.append(dict(replicate=replicate, reason=str(exc)))
        if failed:
            return [dict(profile=name, window=window, failed_replicates=failed,
                failure='Incomplete bootstrap; no failed draw was silently removed')
                for name in profiles for window in config['windows']]
        if method in ('aft','aft_unpenalized'):
            state.update(producer.assemble_aft_draws(draws,config,replicates_required=config['replicates']))
        elif method == 'km':
            state.update(kind='km', survival_draws=np.stack([d['survival'] for d in draws]))
        elif method == 'forest':
            state.update(kind='forest', forests=[d['forest'] for d in draws])
        else:
            state.update(kind='cox_bootstrap', coefficient_draws=np.stack([d['coefficient'] for d in draws]),
                         log_baseline_draws=np.stack([d['log_baseline'] for d in draws]))
    result = []
    support = {row['court_name']: row for row in block_summary(frame)['courts']}
    for (name, target), point in zip(profiles.items(), points):
        for window in config['windows']:
            if target['court_name'] is not None and not support[target['court_name']]['available']:
                result.append(dict(profile=name, window=window,
                    failure='Profile has insufficient independent calendar blocks'))
                continue
            try:
                # Reinvoke inference on every prefix: critical values are calibrated
                # for that horizon, while fitting and all resample draws are shared.
                summary, lower, upper = inference.intervals(state, target['x'][None, :], point[:window])
                index, truth = window - 1, target['truth_survival'][:window]
                vacuous = (lower == 0) & (upper == 1)
                covered_times = (lower <= truth) & (truth <= upper)
                result.append(dict(profile=name, window=window,
                    whole_curve_covered=bool(np.all(covered_times)), covered_times=covered_times.tolist(),
                    survival_covered=bool(covered_times[index]),
                    **_median_target(summary, target['truth_median'], window),
                    survival_point_bias=float(point[index] - truth[index]), survival_width=float(upper[index] - lower[index]),
                    band_width=float(np.mean(upper - lower)), max_band_width=float(np.max(upper - lower)),
                    unidentified_time_count=summary.get('unidentified_time_count', 0),
                    vacuous_time_count=int(vacuous.sum()), fully_vacuous=bool(vacuous.all()),
                    median_lower=summary['median_lower_days'], median_upper=summary['median_upper_days'],
                    failed_replicates=[]))
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                result.append(dict(profile=name, window=window, failure=str(exc)))
    return result


def _write(output, value):
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
        temporary.replace(output)


def _sources():
    directory = Path(__file__).parent
    paths = [directory / name for name in ('simulation.py', 'producer.py', 'cox.py',
        'aft.py', 'km.py', 'forest.py', 'resampling.py', 'inference.py', 'bands.py', 'cox_weighted.py')]
    paths += [directory.parent / 'pooled/cox.py', directory.parent / 'parametric/models.py',
              directory.parent / 'parametric/distributions.py']
    return {path.relative_to(directory.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _summarize_rows(rows):
    answer = []
    for original in rows.values():
        records = original['records']
        row = {key: value for key, value in original.items() if key not in ('records', 'times')}
        times = original['times']
        counts = np.sum([r['covered_times'] for r in records], axis=0) if records else np.zeros(len(times), int)
        row['pointwise_coverage'] = _daily_coverage(times, counts, len(records))
        row['pointwise_failure_as_noncoverage'] = _daily_coverage(times, counts, row['attempted_datasets'])
        row['completed_datasets'] = len(records)
        row['survival_coverage'] = wilson(sum(r['survival_covered'] for r in records), len(records))
        row['endpoint_probability_coverage'] = dict(row['survival_coverage'])
        row['median_coverage'] = wilson(sum(r['median_covered'] for r in records), len(records))
        for category in ('finite', 'beyond_window'):
            selected = [r for r in records if r[f'{category}_median_truth']]
            row[f'{category}_median_truth_count'] = len(selected)
            row[f'{category}_median_coverage'] = wilson(sum(r['median_covered'] for r in selected), len(selected))
        row['failure_as_noncoverage'] = wilson(sum(r['survival_covered'] for r in records), row['attempted_datasets'])
        row['whole_curve_coverage'] = wilson(sum(r['whole_curve_covered'] for r in records), len(records))
        row['whole_curve_failure_as_noncoverage'] = wilson(sum(r['whole_curve_covered'] for r in records), row['attempted_datasets'])
        for output, field in [('mean_survival_point_bias', 'survival_point_bias'),
                ('mean_survival_interval_width', 'survival_width'), ('mean_band_width', 'band_width'),
                ('mean_max_band_width', 'max_band_width'), ('mean_unidentified_time_count', 'unidentified_time_count'),
                ('mean_vacuous_time_count', 'vacuous_time_count')]:
            row[output] = float(np.mean([r[field] for r in records])) if records else None
        row['unbounded_median_upper_count'] = sum(r['median_upper'] is None for r in records)
        row['failed_replicate_count'] = sum(len(f.get('failed_replicates', [])) for f in row['failures'])
        row['fully_vacuous_dataset_count'] = sum(r['fully_vacuous'] for r in records)
        row['unidentified_dataset_count'] = sum(r['unidentified_time_count'] > 0 for r in records)
        answer.append(row)
    return answer


def aggregate_chunks(chunks):
    """Merge independent chunks from counts, recomputing Wilson precision.

    Completed-dataset weighting preserves bias/width means when chunks stop
    early. Failures retain their chunk seed and never enter a hidden deletion.
    """
    grouped = {}
    for chunk in chunks:
        seed = chunk['protocol']['config']['seed']
        for row in chunk.get('results', []):
            grouped.setdefault((row['scenario'], row['method'], row.get('profile', 'reference'),
                row.get('window')), []).append((seed, row))
    answer = []
    for (scenario, method, profile, window), entries in grouped.items():
        n = sum(row['completed_datasets'] for _, row in entries)
        attempted = sum(row['attempted_datasets'] for _, row in entries)
        covered = sum(row['survival_coverage']['covered'] for _, row in entries)
        whole_n = sum(row.get('whole_curve_coverage', {}).get('n', 0) for _, row in entries)
        whole = sum(row.get('whole_curve_coverage', {}).get('covered', 0) for _, row in entries)
        merged = dict(scenario=scenario, method=method, profile=profile, attempted_datasets=attempted, completed_datasets=n,
            survival_coverage=wilson(covered, n),
            whole_curve_coverage=wilson(whole, whole_n), whole_curve_failure_as_noncoverage=wilson(whole, attempted),
            median_coverage=wilson(sum(row['median_coverage']['covered'] for _, row in entries), n),
            failure_as_noncoverage=wilson(covered, attempted),
            failures=[dict(chunk_seed=seed, **failure) for seed, row in entries for failure in row['failures']],
            failed_replicate_count=sum(row['failed_replicate_count'] for _, row in entries),
            unbounded_median_upper_count=sum(row['unbounded_median_upper_count'] for _, row in entries),
            fully_vacuous_dataset_count=sum(row.get('fully_vacuous_dataset_count', 0) for _, row in entries),
            unidentified_dataset_count=sum(row.get('unidentified_dataset_count', 0) for _, row in entries))
        if window is not None:
            merged.update(window=window, target_day=window)
        merged['endpoint_probability_coverage'] = dict(merged['survival_coverage'])
        for category in ('finite', 'beyond_window'):
            count = sum(row.get(f'{category}_median_truth_count', 0) for _, row in entries)
            covered_count = sum(row.get(f'{category}_median_coverage', {}).get('covered', 0) for _, row in entries)
            merged[f'{category}_median_truth_count'] = count
            merged[f'{category}_median_coverage'] = wilson(covered_count, count)
        for field in ('mean_survival_point_bias', 'mean_survival_interval_width', 'mean_band_width',
                      'mean_max_band_width', 'mean_unidentified_time_count', 'mean_vacuous_time_count'):
            valid = [(row[field], row['completed_datasets']) for _, row in entries if row.get(field) is not None]
            count = sum(count for _, count in valid)
            merged[field] = sum(value * count for value, count in valid) / count if count else None
        daily = [row['pointwise_coverage'] for _, row in entries if 'pointwise_coverage' in row]
        if daily:
            times = daily[0]['times']
            if any(value['times'] != times for value in daily):
                raise ValueError('Cannot merge different daily coverage grids')
            counts = np.sum([value['covered'] for value in daily], axis=0)
            merged['pointwise_coverage'] = _daily_coverage(times, counts, sum(value['n'] for value in daily))
            merged['pointwise_failure_as_noncoverage'] = _daily_coverage(times, counts, attempted)
        answer.append(merged)
    return answer


def run_pilot(datasets=20, replicates=39, seed=20261106, seconds=900, *, output=None, n=400, trees=40):
    """Run only the declared synthetic pilot, preserving failures and precision."""
    declared = protocol(datasets, replicates, seed, seconds, n, trees)
    config = declared['config']
    now = lambda: datetime.now(timezone.utc).isoformat()
    result = dict(status='declared_before_computation', protocol=declared, declared_utc=now(),
        release_validation=False, negative_controls=negative_controls(), results=[],
        source_sha256=_sources(), versions={name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'scikit-learn', 'scikit-survival')},
        limitations=['No held-out study data or production state is read or validated.',
            'Fixed penalties and encoding omit selection, preprocessing uncertainty and regularization bias.',
            'Forest finite-learner approximation/smoothing bias is unknown and assessed at only two profiles.',
            'Only independent and within-court-week Gaussian-copula dependence are examined.',
            'Pointwise and coarsened-median targets do not claim95% joint coverage of the whole curve.',
            'AFT information-Wald union is an additional working-model guard; it does not repair nonidentification.',
            'Coverage uses completed datasets; failures are also reported as noncoverage.'])
    _write(output, result)
    budget, affinity = _Budget(config), psutil.Process().cpu_affinity()
    psutil.Process().cpu_affinity([affinity[0]])
    rows = {(s, m, p, w): dict(scenario=s, method=m, profile=p, window=w,
            target_day=w, times=config['times'][:w],
            attempted_datasets=0, records=[], failures=[])
            for s in SCENARIOS for m in METHODS for p in _profile_names(m) for w in config['windows']}
    active_rows = []
    try:
        with threadpool_limits(limits=1):
            for scenario in SCENARIOS:
                for dataset in range(datasets):
                    samples = {family: generate_sample(family, scenario, dataset, config) for family in ('cox', 'aft', 'km', 'forest')}
                    for method in METHODS:
                        budget.check()
                        active_rows = [rows[scenario, method, profile, window]
                            for profile in _profile_names(method) for window in config['windows']]
                        for row in active_rows:
                            row['attempted_datasets'] += 1
                        try:
                            family = 'cox' if method.startswith('cox') else 'aft' if method.startswith('aft') else method
                            for value in _evaluate(method, samples[family], config, budget):
                                row = rows[scenario, method, value['profile'], value['window']]
                                if value.get('failure'):
                                    row['failures'].append(dict(dataset=dataset, **value))
                                else:
                                    row['records'].append(dict(dataset=dataset, **value))
                        except (ValueError, ArithmeticError, RuntimeError) as exc:
                            for row in active_rows:
                                row['failures'].append(dict(dataset=dataset, reason=str(exc)))
                    print(f'Synthetic pilot {scenario}: dataset {dataset + 1}/{datasets}', flush=True)
                    result.update(status='pilot_running', results=_summarize_rows(rows), updated_utc=now(),
                        resource=dict(seconds=clock.monotonic() - budget.started, peak_rss_bytes=budget.peak, cpu_threads=1))
                    _write(output, result)
        result['status'] = 'pilot_insufficient_precision'
    except TimeoutError as exc:
        result.update(status='pilot_budget_exhausted', resource_reason=str(exc))
        for row in active_rows:
            if row['attempted_datasets'] > len(row['records']) + len(row['failures']):
                row['failures'].append(dict(dataset=dataset, reason=str(exc)))
    finally:
        budget.stop.set()
        budget.monitor.join()
        psutil.Process().cpu_affinity(affinity)
    result['results'] = _summarize_rows(rows)
    result.update(completed_utc=now(), resource=dict(seconds=clock.monotonic() - budget.started,
        peak_rss_bytes=budget.peak, cpu_threads=1), precision_reason=config['precision_reason'])
    result['source_unchanged'] = result['source_sha256'] == _sources()
    if not result['source_unchanged']:
        result['status'] = 'pilot_source_changed_during_run'
    _write(output, result)
    return result


def main():
    from ..runtime import ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', type=int, default=20)
    parser.add_argument('--replicates', type=int, default=39)
    parser.add_argument('--seconds', type=float, default=900)
    args = parser.parse_args()
    result = run_pilot(args.datasets, args.replicates, seconds=args.seconds,
        output=ROOT / 'outputs/expanded_pooled/uncertainty/simulation.json')
    print(json.dumps(dict(status=result['status'], resource=result['resource']), indent=2))


if __name__ == '__main__':
    main()

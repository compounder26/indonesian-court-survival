"""Memory-bounded concurrent fitting, provenance and matched comparisons.

Each independent family/structure task owns one result. Checkpoints run in two
bounded batches so expensive AFT jobs overlap across checkpoints. Workers share read-only
inputs, use one native math thread by default and never refit production models.
"""
import gc
import importlib.metadata
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from ..runtime import ROOT, configure_environment, sha256, write_json
from ..pooled.training import fitted_config, select_cohort
from ..pooled.checkpoints import load_checkpoint_rows
from ..pooled.dataset import pooled_frames
from ..pooled.metrics import score_ibs_windows
from ..pooled.comparisons import paired_curve_bootstrap
from ..pooled.windows import load_curves
from ..pooled.utils import signature, _json_safe
from ..ph.runner import Job, schedule, GIB
from ..ph.analysis import input_bindings, reference_bindings
from . import analysis as a
from . import distributions as d
from .diagnostics import distribution_fit
from .models import predict

DAYS = (0, 15, 30, 45, 60)
TABLES = ('scores', 'candidates', 'failures', 'daily', 'calibration',
          'distributions', 'selection', 'benchmarks', 'contrasts', 'coefficients')


def fit_producers():
    names = ['parametric/distributions.py', 'parametric/models.py', 'parametric/analysis.py',
        'runtime.py', 'pooled/encoding.py', 'pooled/diagnostics.py', 'pooled/utils.py',
        'pooled/training.py', 'pooled/settings.py', 'pooled/dataset.py', 'pooled/cohort.py',
        'pooled/checkpoints.py', 'pooled/metrics.py']
    return {f'code/court_survival/{name}':sha256(ROOT/'code/court_survival'/name) for name in names}


def versions():
    return {name:importlib.metadata.version(name) for name in
            ('numpy', 'scipy', 'pandas', 'scikit-learn', 'scikit-survival', 'joblib')}


def aggregate_producers():
    names = ['pooled/comparisons.py','pooled/windows.py','pooled/followup.py',
             'pooled/references.py','ph/analysis.py']
    return {f'code/court_survival/{name}':sha256(ROOT/'code/court_survival'/name) for name in names}


def select_winners(scores):
    good = scores.loc[scores.status.eq('complete') & np.isfinite(scores.validation_ibs)].copy()
    return good.sort_values(['validation_ibs', 'family', 'structure'], kind='stable').drop_duplicates(['day', 'arm', 'window'])


def _diagnostic_task(family, frame, options, directory, binding, day, group):
    identity = a.frame_digest(frame[['case_id', 'residual_days', 'event']])
    current = signature(dict(binding=binding, family=family, rows=identity, day=day, group=group,
        window=max(options['windows']), replicates=options['ks_replicates'], seed=options['seed']))
    result = a.load_task(directory, current)
    if result is not None:
        return str(directory)
    try:
        result = distribution_fit(family, frame.residual_days.to_numpy(float), frame.event.to_numpy(bool),
            window=max(options['windows']), replicates=options['ks_replicates'],
            seed=int(signature([options['seed'], day, group, family])[:8], 16))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result = dict(summary=dict(family=family, n=len(frame), events=int(frame.event.sum()),
            status='failed', error=str(exc)), curve={}, model=None)
    result.update(signature=current, day=day, group=group)
    a._save_task(directory, result)
    print(f'Distribution day{day}/{group}/{family}: {result["summary"]["status"]}', flush=True)
    return str(directory)


def _aggregate(tasks, diagnostics):
    lists = {name:[] for name in ('scores', 'candidates', 'failures', 'daily', 'calibration', 'coefficients')}
    for task in tasks:
        result = a.load_task(ROOT/task['directory'])
        meta = {k:task[k] for k in ('day', 'arm', 'family', 'structure')}
        for name in ('scores', 'candidates', 'failures'):
            if result[name]:
                lists[name].append(pd.DataFrame(result[name]).assign(**meta))
        for name in ('daily', 'calibration'):
            if len(result[name]):
                lists[name].append(result[name].assign(**meta))
        for window, model in result['models'].items():
            baseline_names = ['log_time_scale']
            if model['family'] != 'exponential':
                baseline_names += ['log_sigma' if model['family'] in ('lognormal', 'generalized_gamma') else 'log_shape']
            if model['family'] == 'generalized_gamma':
                baseline_names += ['Q']
            rows = [dict(window=window, feature='baseline__'+name, coefficient=float(value), effect_ratio=np.nan)
                    for name, value in zip(baseline_names, model['baseline'])]
            rows += [dict(window=window, feature=name, coefficient=float(value), effect_ratio=float(np.exp(value)))
                     for name, value in zip(result['encoder'].names_, model['coefficients'])]
            lists['coefficients'].append(pd.DataFrame(rows).assign(**meta))
    tables = {k:pd.concat(v, ignore_index=True) if v else pd.DataFrame(columns=['status', 'error']) for k,v in lists.items()}
    distribution_rows = []
    for task in diagnostics:
        result = a.load_task(ROOT/task['directory'])
        row = dict(result['summary'], day=task['day'], group=task['group'])
        row['ks_failure_counts'] = json.dumps(row.get('ks_failure_counts', {}))
        distribution_rows.append(row)
    tables['distributions'] = pd.DataFrame(distribution_rows)
    tables['selection'] = select_winners(tables['scores'])
    return tables


def _prepared(bundle, end):
    cases, weights, support = bundle['prepared']['test_evaluation']
    return cases[:, :end], weights[:, :end], support.iloc[:end].copy()


def _comparisons(rows, cfg, options, tables):
    benchmarks, contrasts = [], []
    selected = tables['selection']
    cfg = dict(cfg, resources=dict(cfg.get('resources', {}), bootstrap_replicates=options['bootstrap_replicates']))
    primary = 90 if 90 in options['windows'] else max(options['windows'])
    for day in DAYS:
        frames = pooled_frames(select_cohort(rows, 'complete_case', day, cfg), day, cfg)
        frame = frames['test_evaluation']
        primary_vectors = {}
        for arm in (('context',) if day == 0 else ('context', 'process')):
            # Reuse the original metric implementation on the exact same cases.
            from ..pooled.metrics import prepare_brier
            all_times = np.arange(1, max(options['windows'])+1, dtype=float)
            prepared = prepare_brier(frame, frame, all_times, cfg)
            for window in options['windows']:
                times = np.arange(1, window+1, dtype=float)
                chosen = selected.loc[selected.day.eq(day) & selected.arm.eq(arm) & selected.window.eq(window)]
                probability = None
                if len(chosen):
                    winner = chosen.iloc[0]
                    directory = a.OUT/f's{day}_{arm}'/f'{winner.family}_{winner.structure}'
                    result = a.load_task(directory)
                    probability = predict(result['models'][window], result['encoder'].transform(frame), times)
                    if window == primary:
                        primary_vectors[arm] = probability
                for family in ('cox', 'rsf', 'km'):
                    task = ('complete_case', day, 'full', family, 'context' if family == 'km' else arm, 0 if family == 'km' else window)
                    reference = load_curves(task, frames['test'], frame, times)
                    part = (prepared[0][:, :window], prepared[1][:, :window], prepared[2].iloc[:window].copy())
                    scored = score_ibs_windows(frame, frame, reference, times, [window], cfg, prepared=part)[window]
                    benchmarks.append(dict(day=day, arm=arm, window=window, family=family,
                        test_ibs=scored['ibs'], n=len(frame), supported=scored['supported'], reason=scored['reason']))
                    if window == primary and probability is not None:
                        comparison = paired_curve_bootstrap(frame, reference, probability, times, cfg, window=window)['summary']
                        comparison['difference_direction'] = f'{family} minus selected parametric; positive favors parametric'
                        contrasts.append(dict(day=day, arm=arm, window=window, comparison=family+'_minus_parametric', **comparison))
                    del reference
                if window != primary:
                    del probability
            print(f'Compared day{day}/{arm} against saved benchmarks', flush=True)
        if day > 0 and all(arm in primary_vectors for arm in ('context', 'process')):
            times = np.arange(1, primary+1, dtype=float)
            result = paired_curve_bootstrap(frame, primary_vectors['context'], primary_vectors['process'], times, cfg, window=primary)['summary']
            contrasts.append(dict(day=day, arm='paired', window=primary,
                comparison='parametric_context_minus_process', **result))
        del frames, primary_vectors
        gc.collect()
    tables['benchmarks'] = pd.DataFrame(benchmarks)
    tables['contrasts'] = pd.DataFrame(contrasts)


def run_study(value=None, *, max_workers=8, math_threads=1, ram_headroom_gib=2.):
    configure_environment()
    options = a.settings(value)
    if max_workers < 1 or math_threads < 1 or max_workers*math_threads > (psutil.cpu_count() or 1):
        raise ValueError('Worker/native-thread product must fit the available logical CPUs')
    a.OUT.mkdir(parents=True, exist_ok=True)
    cfg = fitted_config()
    inputs, producers, runtime = input_bindings(cfg), fit_producers(), versions()
    binding = signature(dict(inputs=inputs, producers=producers, versions=runtime, cfg=cfg))
    diagnostic_producers = {name:sha256(ROOT/name) for name in (
        'code/court_survival/parametric/diagnostics.py',
        'code/court_survival/parametric/models.py', 'code/court_survival/parametric/distributions.py')}
    diagnostic_binding = signature(dict(inputs=inputs, producers=diagnostic_producers, versions=runtime))
    print('Reading existing verified checkpoint projections; no database scan or source rebuilding', flush=True)
    rows, data_receipt = load_checkpoint_rows(cfg)
    tasks, diagnostics, pending_jobs, priorities = [], [], [], {}
    started = time.monotonic()
    for day in reversed(DAYS):
        frames = pooled_frames(select_cohort(rows, 'complete_case', day, cfg), day, cfg)
        jobs, bundles = [], {}
        with threadpool_limits(limits=math_threads):
            for arm in (('context',) if day == 0 else ('context', 'process')):
                print(f'Encode day{day}/{arm}: train={len(frames["train"]):,}, test={len(frames["test_evaluation"]):,}', flush=True)
                bundles[arm] = a.make_bundle(frames, arm, cfg, options)
                bundle = bundles[arm]
                for family in d.FAMILIES:
                    for structure in ('ph', 'aft'):
                        directory = a.OUT/f's{day}_{arm}'/f'{family}_{structure}'
                        metadata = dict(day=day, arm=arm, family=family, structure=structure,
                                        directory=str(directory.relative_to(ROOT)))
                        tasks.append(metadata)
                        def call(bundle=bundle, family=family, structure=structure, directory=directory):
                            a.fit_task(bundle, family, structure, options, directory, binding)
                            return str(directory)
                        # Sparse optimization + one bounded survival matrix and
                        # special-function/metric buffers; no dense n-by-p design.
                        peak = int(512*2**20 + len(frames['test_evaluation'])*max(options['windows'])*32)
                        jobs.append(Job(f's{day}_{arm}/{family}_{structure}', peak, call))
                        cost = (20 if family == 'generalized_gamma' else 8 if family == 'gamma' else 3) if structure == 'aft' else 1
                        priorities[jobs[-1].key] = cost*len(frames['train'])
            for group in ('POOLED', 'PA', 'PN', 'MS'):
                frame = frames['train'] if group == 'POOLED' else frames['train'].loc[frames['train'].court_type.eq(group)]
                for family in d.FAMILIES:
                    directory = a.OUT/'distributions'/f's{day}_{group}'/family
                    diagnostics.append(dict(day=day, group=group, family=family, directory=str(directory.relative_to(ROOT))))
                    def call(frame=frame, family=family, directory=directory, day=day, group=group):
                        return _diagnostic_task(family, frame, options, directory, diagnostic_binding, day, group)
                    jobs.append(Job(f'distribution/s{day}_{group}/{family}', 256*2**20, call))
                    priorities[jobs[-1].key] = 0
        pending_jobs.extend(jobs)
        if day not in (45,0):
            continue
        pending_jobs.sort(key=lambda job:priorities[job.key],reverse=True)
        schedule(pending_jobs, max_workers=max_workers, math_threads=math_threads,
                 headroom_bytes=int(ram_headroom_gib*GIB))
        pending_jobs.clear()
        del bundles, bundle, frames, jobs
        gc.collect()
    tables = _aggregate(tasks, diagnostics)
    print('All parametric fits attempted; scoring saved primary benchmarks and paired court contrasts', flush=True)
    with threadpool_limits(limits=math_threads):
        _comparisons(rows, cfg, options, tables)
    for name in TABLES:
        tables[name].to_csv(a.OUT/f'{name}.csv', index=False)
    references = {str(w):reference_bindings(w) for w in options['windows']}
    receipt = dict(status='complete', settings=options, producer_sha256=producers,
        diagnostic_producer_sha256=diagnostic_producers, aggregate_producer_sha256=aggregate_producers(),
        versions=runtime, inputs=inputs,
        references=references, runner_sha256=sha256(Path(__file__)), tasks=tasks, diagnostics=diagnostics,
        task_receipts={t['directory']:sha256(ROOT/t['directory']/'receipt.json') for t in tasks+diagnostics},
        artifacts={f'{name}.csv':sha256(a.OUT/f'{name}.csv') for name in TABLES},
        execution=dict(max_workers=max_workers, native_threads=math_threads, ram_headroom_gib=ram_headroom_gib,
                       seconds=time.monotonic()-started),
        exploratory_after_previous_results=True,
        selection='train fits; validation IBS chooses ridge per family/structure/window and the overall parametric winner; development-only numerical fallback',
        scope='all seven declared baseline families, PH and AFT, five checkpoints, nine full-predictor information arms, four exact windows',
        ks='training-only working-iid parametric bootstrap; reverse-KM independent censoring; re-estimation and nearest-day rounding; not court-cluster-valid inference',
        likelihood='continuous right-censored likelihood approximation for integer days; fit all follow-up, not truncated to scoring windows',
        criteria='univariate unpenalized AIC/BIC; penalized regression nominal parameter-count AIC/BIC descriptive only; no Cox partial/full AIC comparison',
        uncertainty='90-day paired whole-court bootstrap conditional on frozen fits; evaluation censoring re-estimated per draw')
    write_json(a.OUT/'receipt.json', _json_safe(receipt))
    return read_results(options)


def read_results(value=None):
    options = a.settings(value)
    path = a.OUT/'receipt.json'
    if not path.is_file():
        raise FileNotFoundError('No completed parametric results; deliberately run with REFIT=True')
    receipt = json.loads(path.read_text('utf8'))
    if receipt.get('status') != 'complete' or receipt['settings'] != options:
        raise ValueError('Complete results matching notebook settings required')
    if receipt['producer_sha256'] != fit_producers() or receipt['versions'] != versions():
        raise ValueError('Parametric fitting producers/runtime changed; deliberately refresh results')
    if receipt['runner_sha256'] != sha256(Path(__file__)):
        raise ValueError('Parametric controller changed; refresh aggregate results')
    if receipt.get('aggregate_producer_sha256') != aggregate_producers():
        raise ValueError('Parametric aggregation dependencies changed; refresh comparisons')
    for name, digest in receipt['diagnostic_producer_sha256'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError('Distribution diagnostic producer changed')
    for name, digest in receipt['inputs'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError(f'Changed parametric input: {name}')
    for window in options['windows']:
        if receipt['references'][str(window)] != reference_bindings(window):
            raise ValueError('Saved benchmark model receipts changed')
    for relative, digest in receipt['task_receipts'].items():
        directory = ROOT/relative
        if sha256(directory/'receipt.json') != digest:
            raise ValueError('Changed parametric task receipt')
        a.load_task(directory)
    result = dict(receipt=receipt)
    for name, digest in receipt['artifacts'].items():
        if sha256(a.OUT/name) != digest:
            raise ValueError(f'Changed parametric table: {name}')
        result[Path(name).stem] = pd.read_csv(a.OUT/name)
    return result


if __name__ == '__main__':
    run_study()

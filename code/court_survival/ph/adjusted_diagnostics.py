"""Held-out residual time-variation checks conditional on frozen Cox models.

The changing fitted linear predictor is evaluated for EVERY at-risk case at
the event time, never at that case's eventual observed endpoint. Auxiliary
corrections are diagnostic only; no development model or prediction is changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats

from ..presentation.predictor_ph import BreslowDesign, make_design, JOINT_HEARING, HEARING_PAIR
from ..presentation.proportional_hazards import interval_support
from ..pooled.encoding import rank_columns
from .data import prediction_matrix

BOUNDS = (0, 15, 30, 45, 60, 75, 90)


def interval_scores(view, frame, model, bounds=BOUNDS):
    """LP in each (left,right]; diagnostic intervals cannot cross model jumps."""
    if model.get('stratified'):
        raise ValueError('This diagnostic compares unstratified models only')
    cuts = model['cuts'] if model['time_names'] else []
    values = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        if any(left < cut < right for cut in cuts):
            raise ValueError('Diagnostic interval crosses a fitted coefficient jump')
        period = int(np.searchsorted(cuts, left, side='right'))
        values.append(np.asarray(prediction_matrix(view, frame, model, period) @ model['coefficients']).ravel())
    return np.column_stack(values)


def _support(time, event, court, bounds):
    if len(bounds) < 3 or bounds[0] != 0 or np.any(np.diff(bounds) <= 0):
        raise ValueError('Require ordered positive diagnostic intervals from zero')
    return interval_support(time, event, court, bounds=bounds)


def _contrast(fits, influences, positions, pairs):
    differences = np.concatenate([np.asarray(fits[b]['coefficients'])[positions]-np.asarray(fits[a]['coefficients'])[positions]
                                  for a, b in pairs])
    psi = np.concatenate([influences[b][:, positions]-influences[a][:, positions] for a, b in pairs], axis=1)
    clusters = psi.shape[0]
    covariance = psi.T @ psi * clusters/(clusters-1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = max(1., eigenvalues.max(initial=0))*1e-10
    keep = eigenvalues > tolerance
    rank = int(keep.sum())
    if rank != len(differences):
        return dict(status='unsupported cluster covariance', nominal_df=len(differences), covariance_rank=rank)
    statistic = float(np.sum((eigenvectors[:, keep].T @ differences)**2/eigenvalues[keep]))
    return dict(status='estimable', statistic=statistic, df=rank, p=float(stats.chi2.sf(statistic, rank)))


def interval_diagnostics(x, time, event, court, offsets, blocks, bounds=BOUNDS):
    """Fit extra jointly varying predictor corrections to the frozen LP offset.

    H0: correction coefficients equal across intervals. Constant recalibration
    is allowed under H0. Full tests and within-production-band contrasts are
    separate; neither is a test that the fitted model's HR must be constant.
    """
    x, time, event, offsets = np.asarray(x, float), np.asarray(time, float), np.asarray(event, bool), np.asarray(offsets, float)
    if x.ndim != 2 or offsets.shape != (len(time), len(bounds)-1) or len(x) != len(time):
        raise ValueError('Incompatible diagnostic design/offset shapes')
    if not np.isfinite(x).all() or not np.isfinite(offsets).all() or not np.isfinite(time).all() or np.any(time <= 0):
        raise ValueError('Require finite covariates/offsets and positive follow-up')
    support = _support(time, event, court, bounds)
    detail = dict(bounds=list(bounds), support=support, fits=[], tests=[])
    if support['status'] != 'complete':
        return dict(detail, status='unsupported', reason='Exact 90-day interval support gate failed')
    cluster, labels = pd.factorize(court, sort=True)
    clusters = len(labels)
    fits, influences = [], []
    for k, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        active = time > left
        observed = event[active] & (time[active] <= right)
        design = BreslowDesign(x[active], np.minimum(time[active], right)-left, observed, offsets[active, k])
        fitted = design.fit(np.zeros(x.shape[1]))
        grouping = sparse.csr_matrix((np.ones(active.sum()), (cluster[active], np.arange(active.sum()))), shape=(clusters, active.sum()))
        influence = (grouping @ design.case_scores(fitted)) @ fitted['inverse']
        covariance = influence.T @ influence * clusters/(clusters-1)
        fits.append(dict(start=int(left), end=int(right), cases=int(active.sum()), events=int(observed.sum()),
                         coefficients=fitted['beta'].tolist(), standard_errors=np.sqrt(np.diag(covariance)).tolist(),
                         max_newton_step=fitted['max_newton_step'], iterations=fitted['iterations']))
        influences.append(influence)
    tests = []
    within = [(a, a+1) for a in range(len(fits)-1)
              if int(bounds[a]//30) == int(bounds[a+1]//30)]
    for field, positions in blocks.items():
        test = dict(source_feature=field, **_contrast(fits, influences, positions, [(0, k) for k in range(1, len(fits))]))
        values = x[:, positions]-x[:, positions].mean(axis=0)
        changes = [np.asarray(f['coefficients'])[positions]-np.asarray(fits[0]['coefficients'])[positions] for f in fits[1:]]
        test['max_rms_correction_change'] = float(max(np.sqrt(np.mean((values @ delta)**2)) for delta in changes))
        if within:
            test.update({'within_band_'+key: value for key, value in _contrast(fits, influences, positions, within).items()})
        tests.append(test)
    return dict(detail, status='estimable', fits=fits, tests=tests)


class _PooledDesign(BreslowDesign):
    """Sum interval risk-set likelihoods; a single calibration multiplier."""
    def __init__(self, designs):
        self.designs = designs
        self.x = designs[0].x

    def evaluate(self, beta, *, details=False):
        parts = [d.evaluate(beta, details=details) for d in self.designs]
        result = {key: sum(r[key] for r in parts) for key in ('loglike', 'score', 'information')}
        if details:
            result['interval_results'] = parts
        return result


def global_diagnostics(eta, time, event, court, bounds=BOUNDS):
    """Calibration multiplier a_k on eta(u); ideal=1, time-constant=a_k equal."""
    eta, time, event = np.asarray(eta, float), np.asarray(time, float), np.asarray(event, bool)
    if eta.shape != (len(time), len(bounds)-1) or not np.isfinite(eta).all():
        raise ValueError('Finite time-specific score matrix required')
    support = _support(time, event, court, bounds)
    if support['status'] != 'complete':
        return dict(status='unsupported', support=support, fits=[], residual_bins=[], test={})
    scale = float(eta[:, 0].std())
    if scale <= 1e-10:
        return dict(status='unsupported', reason='Constant reference score', support=support, fits=[], residual_bins=[], test={})
    # Each interval uses its current score for every member of the risk set.
    # Fit separately, then form a court-cluster contrast on RAW multipliers.
    cluster, labels = pd.factorize(court, sort=True)
    clusters = len(labels)
    fits, influences, designs = [], [], []
    for k, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        active = time > left
        observed = event[active] & (time[active] <= right)
        design = BreslowDesign(eta[active, k, None]/scale, np.minimum(time[active], right)-left, observed)
        fitted = design.fit(np.array([scale]))
        grouping = sparse.csr_matrix((np.ones(active.sum()), (cluster[active], np.arange(active.sum()))), shape=(clusters, active.sum()))
        influence = (grouping @ design.case_scores(fitted)) @ fitted['inverse']/scale
        se = float(np.sqrt(np.sum(influence**2)*clusters/(clusters-1)))
        multiplier = float(fitted['beta'][0]/scale)
        fits.append(dict(start=int(left), end=int(right), coefficients=[multiplier], multiplier=multiplier,
                         se=se, low=multiplier-1.96*se, high=multiplier+1.96*se))
        influences.append(influence)
        designs.append(design)
    test = _contrast(fits, influences, [0], [(0, k) for k in range(1, len(fits))])
    pooled = _PooledDesign(designs).fit(np.array([scale]))
    residuals = []
    total_events = int((event & (time <= bounds[-1])).sum())
    for (left, right), design, r in zip(zip(bounds[:-1], bounds[1:]), designs, pooled['interval_results']):
        mask = design.event
        residual = ((design.x-r['mean'][design.group])[mask, 0]*total_events/pooled['information'][0, 0]/scale)
        event_time = design.time[mask]+left
        for low in np.arange(left, right, 5):
            take = (event_time > low) & (event_time <= low+5)
            if take.sum() >= 30:
                residuals.append(dict(day=float(event_time[take].mean()), mean=float(residual[take].mean()), events=int(take.sum())))
    return dict(status='estimable', support=support, fits=fits, test=test,
                common_multiplier=float(pooled['beta'][0]/scale), residual_bins=residuals,
                multiplier_range=float(np.ptp([f['multiplier'] for f in fits])))


def common_design(native, view, frame, bounds=BOUNDS):
    """Identical supported correction basis for all three frozen models.

    Native contrasts/large-factor score directions plus development-fitted
    spline curvature and the explicit joint hearing time direction. Thus
    spline terms are tested as source blocks, never individual p-value filters.
    """
    courts = frame.court_type.astype(str)+'|'+frame.court_name.astype(str)
    x, _, _, metadata, omitted, _ = make_design(native, frame, bounds, courts)
    columns = list(x.T)
    if view.arm == 'process':
        z, znames = view.time_terms(frame)
        extras = [(JOINT_HEARING, 'joint_hearing_time_direction', z[:, znames.index(JOINT_HEARING)])]
        expanded = view.transform(frame)
        for j, name in enumerate(view.names):
            if name.startswith('spline__'):
                field = name[8:].split('::')[0]
                if field in HEARING_PAIR:
                    field = JOINT_HEARING
                extras.append((field, name, expanded[:, j].toarray().ravel()))
        for field, name, values in extras:
            sd = float(values.std())
            if sd <= 1e-10:
                omitted.append(dict(source_feature=field, column=name, reason='constant spline/time direction'))
                continue
            columns.append((values-values.mean())/sd)
            metadata.append(dict(source_feature=field, column=name, kind='spline curvature or joint time direction', sd=sd))
    x = np.column_stack(columns)
    dropped = set()
    for left in bounds[:-1]:
        active = frame.residual_days.to_numpy() > left
        centered = x[active]-x[active].mean(axis=0)
        _, constants, aliases = rank_columns(centered.T @ centered)
        dropped.update(constants+aliases)
    keep = [j for j in range(x.shape[1]) if j not in dropped]
    for j in dropped:
        omitted.append(dict(source_feature=metadata[j]['source_feature'], column=metadata[j]['column'], reason='constant/exact alias in at least one diagnostic risk set'))
    metadata = [metadata[j] for j in keep]
    blocks = {}
    for j, item in enumerate(metadata):
        blocks.setdefault(item['source_feature'], []).append(j)
    return x[:, keep], metadata, omitted, blocks


def supported_design(x, metadata, omitted, time, event, scores, bounds=BOUNDS):
    """Common conservative rank support, BEFORE inspecting diagnostic p-values.

    Curvature may vary among censored cases but have no independent event
    support. Reject such directions and nearly aliased weighted directions for
    EVERY comparator, retaining the same supported design for all models.
    """
    dropped = set()
    for k, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        active = time > left
        observed = event[active] & (time[active] <= right)
        failures = x[active][observed]
        centered = failures-failures.mean(axis=0)
        matrices = [centered.T @ centered]
        for eta in scores:
            design = BreslowDesign(x[active], np.minimum(time[active], right)-left, observed, eta[active, k])
            matrices.append(design.evaluate(np.zeros(x.shape[1]))['information'])
        for matrix in matrices:
            _, constants, aliases = rank_columns(matrix, tolerance=1e-7)
            dropped.update(constants+aliases)
    keep = [j for j in range(x.shape[1]) if j not in dropped]
    omitted = list(omitted)
    for j in sorted(dropped):
        omitted.append(dict(source_feature=metadata[j]['source_feature'], column=metadata[j]['column'],
                            reason='insufficient independent event/risk-information support in at least one interval/comparator; common rank tolerance 1e-7'))
    metadata = [metadata[j] for j in keep]
    blocks = {}
    for j, item in enumerate(metadata):
        blocks.setdefault(item['source_feature'], []).append(j)
    if not keep:
        raise ValueError('No common event-supported diagnostic directions')
    return x[:, keep], metadata, omitted, blocks


def _bindings(options):
    from ..runtime import ROOT, sha256
    from .analysis import read_results
    # Also checks runtime, production references, task artifacts and producers.
    results = read_results(options)
    receipt = results['receipt']
    names = ('ph/adjusted_diagnostics.py', 'presentation/predictor_ph.py',
             'presentation/proportional_hazards.py')
    return dict(settings=options, bounds=list(BOUNDS),
                producers={name: sha256(ROOT/'code/court_survival'/name) for name in names},
                fit_producers=receipt['producer_sha256'], versions=receipt['versions'],
                inputs=receipt['inputs'], references=receipt['references'],
                tasks=receipt['task_receipts'])


def adjusted_diagnostics(options=None):
    """Compute/resume read-only model diagnostics, with one current receipt."""
    import gc
    import json
    import joblib
    from threadpoolctl import threadpool_limits
    from ..runtime import ROOT, sha256, write_json, configure_environment
    from ..pooled.utils import signature, _json_safe, _bh_adjust
    from ..pooled.training import fitted_config, select_cohort, directory_for, checked_receipt
    from ..pooled.checkpoints import load_checkpoint_rows
    from ..pooled.dataset import pooled_frames
    from .analysis import OUT, settings
    from .models import curves
    configure_environment()
    options = settings(options)
    binding = _bindings(options)
    cfg = fitted_config()
    # read_results verifies the recorded inventory's files; ensure no new source
    # files have appeared, as in the PH report's preflight.
    from .analysis import input_bindings
    if binding['inputs'] != input_bindings(cfg):
        raise ValueError('Diagnostic input inventory changed')
    current = signature(binding)
    path = OUT/'adjusted_diagnostics.json'
    previous = json.loads(path.read_text('utf8')) if path.exists() else {}
    if previous.get('signature') == current:
        if previous.get('status') == 'complete':
            for name, digest in previous['artifacts'].items():
                if sha256(OUT/name) != digest:
                    raise ValueError(f'Adjusted diagnostic artifact changed: {name}')
            return previous
        records = previous.get('results', [])
    else:
        records = []
    receipt = dict(status='running', signature=current, bindings=binding, results=records,
                   saved_estimators_refitted=False, auxiliary_diagnostics_fitted=True,
                   exploratory_after_previous_results=True,
                   comparison='native Coxnet; same-backend ordinary spline; spline plus selected time-varying effects; context aliases explicit',
                   null='additional correction coefficients constant over six diagnostic intervals; not constant total HR',
                   global_null='time-specific saved-score calibration multipliers equal; ideal multiplier 1',
                   within_band_null='corrections equal within each fitted 30-day band; separate test family',
                   limitations='Conditional on saved models and common supported diagnostic basis; large categorical factors directional; unsupported pieces remain frozen offsets. No training/selection uncertainty, no fresh test set, no proof of PH or causality. Global score check is a compression diagnostic, not exhaustive predictor inference.')
    write_json(path, _json_safe(receipt))
    rows, _ = load_checkpoint_rows(cfg)
    with threadpool_limits(limits=6):
        for day in (0, 15, 30, 45, 60):
            frames = pooled_frames(select_cohort(rows, 'complete_case', day, cfg), day, cfg)
            frame = frames['test_evaluation'].reset_index(drop=True)
            for arm in (('context',) if day == 0 else ('context', 'process')):
                if any(r['day'] == day and r['arm'] == arm for r in records):
                    continue
                print(f'Adjusted PH diagnostics day{day}/{arm}: {len(frame):,} matched cases', flush=True)
                directory = OUT/f's{day}_{arm}'
                task_receipt = json.loads((directory/'receipt.json').read_text('utf8'))
                if task_receipt['rows']['test_evaluation'] != signature(pd.util.hash_pandas_object(frames['test_evaluation'], index=False).tolist()):
                    raise ValueError('Diagnostic case frame differs from saved sensitivity evaluation')
                task = ('complete_case', day, 'full', 'cox', arm, 90)
                if checked_receipt(directory_for(task)) is None:
                    raise ValueError('Native model receipt/artifacts unavailable')
                native = joblib.load(directory_for(task)/'model.joblib')
                bundle = joblib.load(directory/'models.joblib')
                view = bundle['views']['time_varying']
                if arm == 'process' and view.form != 'spline':
                    raise ValueError('Requested adjusted diagnostic requires saved spline time-varying model')
                courts = (frame.court_type.astype(str)+'|'+frame.court_name.astype(str)).to_numpy()
                time, event = frame.residual_days.to_numpy(float), frame.event.to_numpy(bool)
                native_x = native['encoder'].transform(frame)
                eta = np.asarray(native_x @ native['fit']['coefficients']).ravel()
                saved = pd.read_parquet(directory/'predictions.parquet').set_index('case_id').loc[frame.case_id]
                if not frame.case_id.is_unique or not saved.index.is_unique:
                    raise ValueError('Nonunique diagnostic case identity')
                # Verify each extended prediction against its saved curves before
                # interpreting its LP. Cut points use the preceding band.
                for key in ('ordinary', 'time_varying'):
                    model = bundle['models'][key]
                    actual = curves(bundle['views'][key], frame, model, BOUNDS[1:])
                    expected = saved[[f'{key}__s_{t}' for t in BOUNDS[1:]]].to_numpy()
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
                native_saved = pd.read_parquet(directory_for(task)/'predictions.parquet', columns=['case_id','time','survival','score_member'])
                native_saved = native_saved.loc[native_saved.time.eq(30) & native_saved.score_member].set_index('case_id')
                prediction = np.concatenate([np.array([fn(30) for fn in native['fit']['estimator'].predict_survival_function(native_x[i:i+1024].toarray())])
                                             for i in range(0, len(frame), 1024)])
                np.testing.assert_allclose(prediction, native_saved.loc[frame.case_id, 'survival'], rtol=1e-10, atol=1e-12)
                support = _support(time, event, courts, BOUNDS)
                score_matrices = [np.repeat(eta[:, None], len(BOUNDS)-1, axis=1)]
                score_matrices += [interval_scores(bundle['views'][key], frame, bundle['models'][key]) for key in ('ordinary', 'time_varying')]
                common_error = None
                try:
                    x, metadata, omitted, blocks = common_design(native, view, frame)
                    if support['status'] == 'complete':
                        x, metadata, omitted, blocks = supported_design(x, metadata, omitted, time, event, score_matrices)
                except (ValueError, np.linalg.LinAlgError) as error:
                    common_error = str(error)
                    metadata, omitted, blocks = [], [], {}
                record = dict(day=day, arm=arm, n_cases=len(frame), n_courts=len(np.unique(courts)),
                              row_signature=task_receipt['rows']['test_evaluation'],
                              case_ids_signature=signature(frame.case_id.tolist()),
                              prediction_identity_verified=True, common_metadata=metadata, omitted=omitted,
                              common_design_error=common_error, support=support, models=[])
                for (label, key), score in zip((('original_coxnet', None), ('spline_ordinary', 'ordinary'), ('spline_time_varying', 'time_varying')), score_matrices):
                    result = dict(model=label, context_alias=bool(arm == 'context' and key == 'time_varying'),
                                  actual_form='linear' if key is None else bundle['views'][key].form)
                    try:
                        result['global'] = global_diagnostics(score, time, event, courts)
                    except (ValueError, np.linalg.LinAlgError) as error:
                        result['global'] = dict(status='failed', reason=str(error), fits=[], residual_bins=[], test={})
                    try:
                        if common_error:
                            raise ValueError(common_error)
                        result['predictors'] = interval_diagnostics(x, time, event, courts, score, blocks)
                    except (ValueError, np.linalg.LinAlgError) as error:
                        result['predictors'] = dict(status='failed', reason=str(error), fits=[], tests=[])
                    for test in result['predictors']['tests']:
                        field = test['source_feature']
                        test['partial_block'] = any(o['source_feature'] == field for o in omitted)
                        test['columns'] = [metadata[j]['column'] for j in blocks[field]]
                    record['models'].append(result)
                    print(' ', label, result['global']['status'], result['predictors']['status'], flush=True)
                records.append(record)
                write_json(path, _json_safe(receipt))
                del native, bundle, native_x, saved
                gc.collect()
            del frames, frame
            gc.collect()
    # Separate BH families by comparator, test type and scope. Include planned
    # unavailable global slots as p=1 internally; never display invented q.
    for label in ('original_coxnet', 'spline_ordinary', 'spline_time_varying'):
        models = [next(m for m in r['models'] if m['model'] == label) for r in records]
        tests = [m['global']['test'] for m in models]
        adjusted = _bh_adjust([t.get('p', 1.) for t in tests])
        for test, q in zip(tests, adjusted):
            if test.get('status') == 'estimable':
                test['q'] = float(q)
        for prefix in ('', 'within_band_'):
            tests = [t for m in models for t in m['predictors']['tests'] if t.get(prefix+'status') == 'estimable']
            for test, q in zip(tests, _bh_adjust([t[prefix+'p'] for t in tests])):
                test[prefix+'q'] = float(q)
    global_rows, predictor_rows, coefficient_rows = [], [], []
    for record in records:
        for model in record['models']:
            key = dict(day=record['day'], arm=record['arm'], model=model['model'], context_alias=model['context_alias'])
            g = model['global']
            global_row = dict(key, status=g['status'], reason=g.get('reason'), common_multiplier=g.get('common_multiplier'),
                              multiplier_range=g.get('multiplier_range'))
            global_row.update(g['test'])
            global_rows.append(global_row)
            predictor_rows += [dict(key, **test) for test in model['predictors']['tests']]
            for fit in model['predictors']['fits']:
                for meta, beta, se in zip(record['common_metadata'], fit['coefficients'], fit['standard_errors']):
                    coefficient_rows.append(dict(key, start=fit['start'], end=fit['end'], source_feature=meta['source_feature'],
                                                 column=meta['column'], correction_coefficient=beta, court_cluster_se=se))
    artifacts = {}
    for name, table in (('adjusted_global.csv', global_rows), ('adjusted_predictors.csv', predictor_rows), ('adjusted_coefficients.csv', coefficient_rows)):
        pd.DataFrame(table).to_csv(OUT/name, index=False)
        artifacts[name] = sha256(OUT/name)
    receipt.update(status='complete', artifacts=artifacts, completed_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                   multiplicity='BH separately for each comparator: nine global tests; every estimable model-by-source residual test across nine cohorts; separate within-band family. Context extension aliases are labelled, not independent corroboration.')
    write_json(path, _json_safe(receipt))
    return receipt

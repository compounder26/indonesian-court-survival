"""Resumable training/validation/development fits with matched test scoring."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from ..runtime import ROOT, sha256, write_json
from ..pooled.encoding import ExpandedEncoder
from ..pooled.metrics import prepare_brier, score_ibs_windows, brier_curve, _calibration, survival_target
from ..pooled.utils import signature, _json_safe
from . import distributions as d
from . import models

OUT = ROOT/'outputs/expanded_pooled/parametric'
DEFAULT = dict(windows=[30, 60, 90, 180], alphas=[0., .0001, .001, .01],
               ks_replicates=99, bootstrap_replicates=200, seed=20261105, maxiter=900)


def settings(value=None):
    result = dict(DEFAULT, **(value or {}))
    if set(result)-set(DEFAULT):
        raise ValueError('Unknown parametric analysis settings')
    if not result['windows'] or result['windows'] != sorted(set(result['windows'])) or any(type(w) is not int or w < 2 for w in result['windows']):
        raise ValueError('Require increasing distinct integer windows >=2')
    if not result['alphas'] or any(not np.isfinite(a) or a < 0 for a in result['alphas']) or len(set(result['alphas'])) != len(result['alphas']):
        raise ValueError('Require distinct nonnegative ridge penalties')
    if result['ks_replicates'] < 2 or result['bootstrap_replicates'] < 2 or result['maxiter'] < 2:
        raise ValueError('Require at least two replicates/iterations')
    return result


def frame_digest(frame):
    values = pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    return signature(dict(columns=list(frame), dtypes=[str(v) for v in frame.dtypes],
        rows=hashlib.sha256(values).hexdigest()))


def make_bundle(frames, arm, cfg, options):
    train_view = ExpandedEncoder(arm).fit(frames['train'])
    dev_view = ExpandedEncoder(arm).fit(frames['development'])
    matrices = {k:(train_view if k in ('train', 'tune_evaluation') else dev_view).transform(frames[k])
                for k in ('train', 'tune_evaluation', 'development', 'test_evaluation')}
    times = np.arange(1, max(options['windows'])+1, dtype=float)
    return dict(frames=frames, arm=arm, cfg=cfg, matrices=matrices, train_view=train_view,
        dev_view=dev_view, times=times,
        identity={k:frame_digest(frames[k]) for k in matrices},
        prepared={k:prepare_brier(frames[k], frames[k], times, cfg)
                  for k in ('tune_evaluation', 'test_evaluation')})


def load_task(directory, expected=None):
    directory = Path(directory)
    path = directory/'receipt.json'
    if not path.exists():
        return None
    receipt = json.loads(path.read_text('utf8'))
    if receipt.get('status') != 'complete' or expected is not None and receipt['signature'] != expected:
        return None
    artifact = directory/'result.joblib'
    if not artifact.is_file() or sha256(artifact) != receipt['artifact_sha256']:
        raise ValueError(f'Changed parametric artifact: {artifact}')
    return joblib.load(artifact)


def _save_task(directory, result):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory/'result.tmp.joblib'
    joblib.dump(result, temporary, compress=3)
    temporary.replace(directory/'result.joblib')
    write_json(directory/'receipt.json', dict(status='complete', signature=result['signature'],
        artifact_sha256=sha256(directory/'result.joblib')))


def _fit(family, structure, x, frame, alpha, options, initial=None):
    return models.fit(family, structure, x, frame.residual_days.to_numpy(float),
        frame.event.to_numpy(bool), alpha, initial=initial, maxiter=options['maxiter'])


def _test_evaluation(model,bundle,options,failures):
    """Evaluation cannot trigger development fitting or alter validation ranks."""
    frame = bundle['frames']['test_evaluation']
    times = bundle['times']
    empty_curve = pd.DataFrame(columns=['time','brier'])
    empty_calibration = pd.DataFrame(columns=['time'])
    unavailable = {w:dict(ibs=np.nan,supported=False,reason='test_evaluation_failed') for w in options['windows']}
    try:
        probability = models.predict(model,bundle['matrices']['test_evaluation'],times)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        failures.append(dict(phase='test_prediction',alpha=model['alpha'],error=str(exc)))
        return unavailable,empty_curve,empty_calibration
    try:
        values = score_ibs_windows(frame,frame,probability,times,options['windows'],bundle['cfg'],
            prepared=bundle['prepared']['test_evaluation'])
        curve = brier_curve(frame,frame,probability,times,bundle['cfg'],
            prepared=bundle['prepared']['test_evaluation'])
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        failures.append(dict(phase='test_scoring',alpha=model['alpha'],error=str(exc)))
        values,curve = unavailable,empty_curve
    try:
        calibration = pd.concat([_calibration(survival_target(frame),1-probability[:,h-1],h)
            for h in options['windows']],ignore_index=True)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        failures.append(dict(phase='test_calibration',alpha=model['alpha'],error=str(exc)))
        calibration = empty_calibration
    return values,curve,calibration


def fit_task(bundle, family, structure, options, directory, binding):
    current = signature(dict(binding=binding, rows=bundle['identity'], arm=bundle['arm'],
                             family=family, structure=structure, settings=options))
    previous = load_task(directory, current)
    if previous is not None:
        print(f'Reuse {Path(directory).name}', flush=True)
        return previous
    tick = time.monotonic()
    frames, x = bundle['frames'], bundle['matrices']
    candidates, failures, fitted, warm = [], [], {}, None
    for alpha in sorted(options['alphas'], reverse=True):
        try:
            model = _fit(family, structure, x['train'], frames['train'], alpha, options, warm)
            # An opposite-sign generalized-gamma start examines both shape branches.
            if family == 'generalized_gamma' and warm is None:
                alternate = models.parameters(model).copy()
                alternate[2] = -.5
                try:
                    other = _fit(family, structure, x['train'], frames['train'], alpha, options, alternate)
                    def criterion(m):
                        return -m['log_likelihood']/m['n']+.5*alpha*np.dot(m['coefficients'], m['coefficients'])
                    if criterion(other) < criterion(model):
                        model = other
                except ValueError as exc:
                    failures.append(dict(phase='opposite_shape_start', alpha=alpha, error=str(exc)))
            warm = models.parameters(model)
            probability = models.predict(model, x['tune_evaluation'], bundle['times'])
            scores = score_ibs_windows(frames['tune_evaluation'], frames['tune_evaluation'],
                probability, bundle['times'], options['windows'], bundle['cfg'],
                prepared=bundle['prepared']['tune_evaluation'])
            fitted[alpha] = model
            for window, value in scores.items():
                candidates.append(dict(window=window, alpha=alpha, status='complete' if value['supported'] else 'unsupported',
                    validation_ibs=value['ibs'], reason=value['reason'], iterations=model['iterations'],
                    max_gradient=model['max_gradient'], boundary_parameters=model['boundary_parameters'],
                    train_log_likelihood=model['log_likelihood'], train_nominal_aic=model['nominal_aic'],
                    train_nominal_bic=model['nominal_bic'], information_criterion=model['information_criterion']))
            del probability
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            for window in options['windows']:
                candidates.append(dict(window=window, alpha=alpha, status='failed', validation_ibs=np.nan, error=str(exc)))
        print(f'{Path(directory).parent.name}/{family}/{structure} alpha={alpha:g}: '
              f'{candidates[-1].get("validation_ibs", np.nan):.6f} {candidates[-1]["status"]}', flush=True)
    selected, scores, daily, calibration, refitted = {}, [], [], [], {}
    for window in options['windows']:
        ranked = sorted([r for r in candidates if r['window'] == window and r['status'] == 'complete'
            and np.isfinite(r['validation_ibs'])], key=lambda r:(r['validation_ibs'], -r['alpha']))
        chosen = None
        for rank, candidate in enumerate(ranked, 1):
            alpha = candidate['alpha']
            if alpha in refitted and refitted[alpha] is None:
                continue
            if alpha not in refitted:
                previous = fitted[alpha]
                coefficients = dict(zip(bundle['train_view'].names_, previous['coefficients']))
                initial = np.r_[previous['baseline'], [coefficients.get(n, 0.) for n in bundle['dev_view'].names_]]
                try:
                    model = _fit(family, structure, x['development'], frames['development'], alpha, options, initial)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    failures.append(dict(phase='development', alpha=alpha, error=str(exc)))
                    refitted[alpha] = None
                    continue
                # The successful development fit is fixed before evaluating test.
                values,curve,cal = _test_evaluation(model,bundle,options,failures)
                refitted[alpha] = (model,values,curve,cal)
            model, values, curve, cal = refitted[alpha]
            chosen = dict(window=window, alpha=alpha, validation_ibs=candidate['validation_ibs'],
                validation_rank=rank, test_ibs=values[window]['ibs'], supported=values[window]['supported'],
                reason=values[window]['reason'], n=len(frames['test_evaluation']),
                iterations=model['iterations'], max_gradient=model['max_gradient'],
                boundary_parameters=model['boundary_parameters'], parameter_count=model['parameter_count'],
                development_log_likelihood=model['log_likelihood'], nominal_aic=model['nominal_aic'],
                nominal_bic=model['nominal_bic'], information_criterion=model['information_criterion'], status='complete')
            selected[window] = model
            daily.append(curve.loc[curve.time <= window].assign(window=window))
            calibration.append(cal.loc[cal.time <= window].assign(window=window))
            break
        if chosen is None:
            chosen = dict(window=window, status='failed', supported=False, test_ibs=np.nan,
                          validation_ibs=np.nan, reason='No numerically feasible validation-ranked development fit')
        scores.append(chosen)
    result = dict(signature=current, family=family, structure=structure, arm=bundle['arm'],
        candidates=candidates, failures=failures, scores=scores, models=selected,
        encoder=bundle['dev_view'], daily=pd.concat(daily, ignore_index=True) if daily else pd.DataFrame(),
        calibration=pd.concat(calibration, ignore_index=True) if calibration else pd.DataFrame(),
        row_identity=bundle['identity'], seconds=time.monotonic()-tick)
    _save_task(directory, result)
    return result

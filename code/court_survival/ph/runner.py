"""Concurrent execution wrapper; the scientific fitting functions stay unchanged.

Independent checkpoint/arm jobs share read-only frames. One controller owns
native thread limits, RAM admission and final aggregation. Completed fits keep
their original producer bindings; this wrapper never migrates their receipts.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
import gc
import json
import time

import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from . import analysis
from .data import PredictorView
from ..runtime import ROOT, configure_environment, sha256, write_json

GIB = 2**30


@dataclass
class Job:
    key: str
    peak_bytes: int
    call: object


def can_admit(peak, *, committed, rss_growth, available, headroom):
    """Reserve future allocations without counting already resident RAM twice."""
    unallocated = max(0, committed - max(0, rss_growth))
    return peak + unallocated <= max(0, available - headroom)


def schedule(jobs, *, max_workers=3, math_threads=6, headroom_bytes=3*GIB, sample=None):
    if max_workers < 1 or math_threads < 1 or headroom_bytes < 0:
        raise ValueError('Require positive CPU limits and nonnegative RAM headroom')
    pending = list(jobs)
    if len({job.key for job in pending}) != len(pending):
        raise ValueError('Each output task must have exactly one writer')
    process = psutil.Process()
    sample = sample or (lambda: (psutil.virtual_memory().available, process.memory_info().rss))
    _, baseline_rss = sample()
    results, running = {}, {}
    heartbeat = time.monotonic()
    # threadpoolctl limits are process-global, so workers never change them.
    with threadpool_limits(limits=math_threads), ThreadPoolExecutor(max_workers=max_workers) as pool:
        while pending or running:
            available, rss = sample()
            committed = sum(job.peak_bytes for job in running.values())
            admitted = None
            if len(running) < max_workers:
                admitted = next((job for job in pending if can_admit(job.peak_bytes,
                    committed=committed, rss_growth=rss-baseline_rss,
                    available=available, headroom=headroom_bytes)), None)
            if admitted is not None:
                pending.remove(admitted)
                print(f'Start {admitted.key}: peak reservation {admitted.peak_bytes/GIB:.2f} GiB; '
                      f'{len(running)+1}/{max_workers} active, {math_threads} native threads each', flush=True)
                running[pool.submit(admitted.call)] = admitted
                continue
            if not running:
                names = ', '.join(job.key for job in pending)
                raise MemoryError(f'Cannot admit {names} with {available/GIB:.2f} GiB available '
                                  f'and {headroom_bytes/GIB:.2f} GiB headroom')
            finished, _ = wait(running, timeout=1., return_when=FIRST_COMPLETED)
            for future in finished:
                job = running.pop(future)
                results[job.key] = future.result()
                gc.collect()
                print(f'Completed {job.key}', flush=True)
            if time.monotonic()-heartbeat >= 20:
                print('Active: '+', '.join(job.key for job in running.values())+
                      f'; queued={len(pending)}; available RAM={sample()[0]/GIB:.2f} GiB', flush=True)
                heartbeat = time.monotonic()
    return results


def peak_memory(frames, arm):
    """Use actual fitting dictionaries and all-follow-up expanded row counts."""
    width = 0
    for key in ('train', 'development'):
        for form in (('linear', 'spline') if arm == 'process' else ('linear',)):
            view = PredictorView(arm, form).fit(frames[key])
            width = max(width, len(view.names))
            del view
    frame = frames['development']
    rows = len(frame)
    if arm == 'process':
        rows += sum(int((frame.residual_days > cut).sum()) for cut in (30, 60))
        width += 4
    # Same dense design factor as fit_ridge, plus scoring/optimizer buffers.
    return int(2.5*rows*width*8 + 768*2**20)


def check_resources(directory):
    """A resource-blocked candidate must be retried, never lose by admission."""
    candidates = pd.read_csv(directory/'candidates.csv')
    errors = candidates.get('error', pd.Series(dtype=str)).fillna('').astype(str)
    if errors.str.contains('Insufficient available memory', regex=False).any():
        path = directory/'receipt.json'
        receipt = json.loads(path.read_text('utf8'))
        receipt.update(status='resource_retry_required', resource_errors=errors[errors.ne('')].tolist())
        write_json(path, receipt)
        raise MemoryError(f'{directory.name}: resource-limited candidates require a serial retry')


def run_study(value=None, *, max_workers=3, math_threads=6, ram_headroom_gib=3.):
    """Prefit concurrently, then use the original verified aggregation path."""
    configure_environment()
    runner_digest = sha256(ROOT/'code/court_survival/ph/runner.py')
    if max_workers*math_threads > (psutil.cpu_count() or 1):
        raise ValueError('Worker/native-thread product exceeds available logical CPUs')
    options = analysis.settings(value)
    cfg = analysis.fitted_config()
    cfg['resources']['bootstrap_replicates'] = options['bootstrap_replicates']
    print('Preparing concurrent PH fits; completed scientific caches remain unchanged', flush=True)
    rows, _ = analysis.load_checkpoint_rows(cfg)
    jobs, cached, frames_by_day = [], {}, {}
    frames, fit = None, None
    producers, versions = analysis.producers(), analysis.versions()
    with threadpool_limits(limits=math_threads):
        for day in (60, 45, 30, 15, 0):
            for arm in (('context',) if day == 0 else ('context', 'process')):
                key = f's{day}_{arm}'
                directory = analysis.OUT/key
                old = analysis._verified(directory)
                if (old and old['producer_sha256'] == producers and old['versions'] == versions
                        and old['settings'] == options and old['cfg_signature'] == analysis.signature(cfg)):
                    cached[key] = sha256(directory/'receipt.json')
                    print(f'Preserve {key}: completed cache; row identities rechecked at finalization', flush=True)
                    continue
                if day not in frames_by_day:
                    selected = analysis.select_cohort(rows, 'complete_case', day, cfg)
                    frames_by_day[day] = analysis.pooled_frames(selected, day, cfg)
                    del selected
                frames = frames_by_day[day]
                peak = peak_memory(frames, arm)
                def fit(frames=frames, arm=arm, directory=directory):
                    result = analysis.fit_task(frames, arm, cfg, options, directory)
                    check_resources(directory)
                    return result
                jobs.append(Job(key, peak, fit))
    del rows
    gc.collect()
    started = time.time()
    retry_reason = None
    try:
        outcomes = schedule(jobs, max_workers=max_workers, math_threads=math_threads,
                            headroom_bytes=int(ram_headroom_gib*GIB))
    except (MemoryError, ValueError) as exc:
        retry_reason = str(exc)
        print(f'Concurrent attempt stopped: {retry_reason}; retry unfinished jobs alone', flush=True)
        outcomes = schedule(jobs, max_workers=1, math_threads=math_threads,
                            headroom_bytes=int(ram_headroom_gib*GIB))
    del jobs, outcomes, frames_by_day, frames, fit
    gc.collect()
    # No task may still be writing when the canonical controller verifies and scores.
    with threadpool_limits(limits=math_threads):
        analysis.run_study(options)
    receipt_path = analysis.OUT/'receipt.json'
    receipt = json.loads(receipt_path.read_text('utf8'))
    receipt['execution'] = dict(controller='ph.runner concurrent prefit + unchanged analysis finalizer',
        runner_sha256=runner_digest,
        max_workers=max_workers, native_threads_per_worker=math_threads,
        ram_headroom_gib=ram_headroom_gib, seconds=time.time()-started,
        serial_retry_reason=retry_reason,
        preserved_task_receipts=cached,
        cache_policy='Original producer signatures and artifact bytes retained; finalizer rechecks row identities')
    write_json(receipt_path, receipt)
    return analysis.read_results(options)

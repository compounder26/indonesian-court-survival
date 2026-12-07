"""Resource admission and numerical independence of concurrent Cox fits."""
import threading

import numpy as np
import pytest
from scipy import sparse


def test_admission_reserves_unallocated_peak_without_double_counting_live_ram():
    from court_survival.ph.runner import can_admit
    assert not can_admit(40, committed=60, rss_growth=0, available=90, headroom=10)
    assert can_admit(40, committed=60, rss_growth=30, available=90, headroom=10)
    assert not can_admit(40, committed=60, rss_growth=100, available=45, headroom=10)


def test_queue_runs_independent_jobs_concurrently_and_limits_peak_memory():
    from court_survival.ph.runner import Job, schedule
    barrier = threading.Barrier(2)
    active = 0
    maximum = 0
    mutex = threading.Lock()
    def work():
        nonlocal active, maximum
        with mutex:
            active += 1
            maximum = max(maximum, active)
        barrier.wait(timeout=10)
        with mutex:
            active -= 1
        return 7
    results = schedule([Job(str(i), 10, work) for i in range(2)], max_workers=2,
        math_threads=1, headroom_bytes=0, sample=lambda: (25, 0))
    assert results == {'0': 7, '1': 7}
    assert maximum == 2


def test_queue_rejects_a_job_that_cannot_fit_in_available_ram():
    from court_survival.ph.runner import Job, schedule
    with pytest.raises(MemoryError, match='headroom'):
        schedule([Job('large', 100, lambda: None)], max_workers=2,
            math_threads=1, headroom_bytes=10, sample=lambda: (50, 0))


def test_concurrent_native_cox_objectives_match_serial_fits():
    from court_survival.ph.runner import Job, schedule
    from court_survival.ph.models import fit_ridge
    rng = np.random.default_rng(123)
    x = sparse.csr_matrix(rng.normal(size=(160, 3)))
    time = rng.integers(1, 90, 160).astype(float)
    event = rng.random(160) < .8
    strata = np.where(np.arange(160) % 2, 'PA', 'PN')
    def fit(alpha):
        return fit_ridge(x, time, event, strata, alpha)['coefficients']
    serial = {str(a): fit(a) for a in (.01, .1)}
    parallel = schedule([Job(str(a), 1, lambda a=a: fit(a)) for a in (.01, .1)],
        max_workers=2, math_threads=1, headroom_bytes=0)
    for key in serial:
        np.testing.assert_allclose(parallel[key], serial[key], rtol=1e-8, atol=1e-10)


def test_memory_pressure_cannot_silently_remove_tuning_candidates(tmp_path):
    import json
    import pandas as pd
    from court_survival.ph.runner import check_resources
    pd.DataFrame([dict(status='failed', error='Insufficient available memory for exact PHReg design')]).to_csv(
        tmp_path/'candidates.csv', index=False)
    (tmp_path/'receipt.json').write_text(json.dumps(dict(status='complete', artifacts={})))
    with pytest.raises(MemoryError, match='retry'):
        check_resources(tmp_path)
    assert json.loads((tmp_path/'receipt.json').read_text())['status'] == 'resource_retry_required'


def test_parallel_encoders_leave_shared_checkpoint_values_unchanged():
    import pandas as pd
    from court_survival.ph.runner import Job, schedule
    from court_survival.ph.data import PredictorView
    from court_survival.pooled.encoding import PROCESS
    rng = np.random.default_rng(25)
    n = 160
    frame = pd.DataFrame(dict(court_type=np.where(np.arange(n)%2, 'PA', 'PN'),
        court_name=np.where(np.arange(n)%2, 'A', 'B'), province='P', court_class='I',
        case_classification=np.where(np.arange(n)%3, 'C', 'D')))
    for field in PROCESS:
        frame[field] = rng.integers(0, 30, n).astype(float)
    before = frame.copy(deep=True)
    def encode():
        return PredictorView('process', 'spline').fit(frame).transform(frame).toarray()
    expected = encode()
    results = schedule([Job(str(i), 1, encode) for i in range(2)], max_workers=2,
        math_threads=1, headroom_bytes=0)
    pd.testing.assert_frame_equal(frame, before)
    for result in results.values():
        np.testing.assert_allclose(result, expected, rtol=0, atol=0)

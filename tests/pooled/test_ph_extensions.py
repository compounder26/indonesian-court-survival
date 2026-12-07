"""Independent checks of interval Cox likelihood and prediction conventions."""
import numpy as np
import pandas as pd
from scipy import sparse

from court_survival.ph.data import intervals
from court_survival.ph.models import fit_ridge, predict_survival, breslow_baselines


def fixture():
    rng = np.random.default_rng(937)
    n = 300
    x = rng.normal(size=(n, 2))
    time = rng.integers(1, 91, n).astype(float)
    event = rng.random(n) < .7
    strata = np.where(np.arange(n) % 2, 'PA', 'PN')
    return x, time, event, strata


def test_intervals_keep_checkpoint_values_and_single_event_at_boundaries():
    frame = pd.DataFrame(dict(case_id=['a', 'b', 'c'], residual_days=[30., 70., 60.],
                              event=[True, True, False], partition=['train', 'test', 'tune']))
    result = intervals(frame, [30, 60])
    assert list(result.start) == [0, 0, 30, 60, 0, 30]
    assert list(result.stop) == [30, 30, 60, 70, 30, 60]
    assert result.groupby('case_id').event.sum().to_dict() == {'a': 1, 'b': 1, 'c': 0}
    assert result.groupby('case_id').partition.nunique().eq(1).all()
    assert not ((result.start < 30) & (result.stop < 30)).any()


def test_split_constant_effect_likelihood_and_fit_equal_unsplit_with_tied_events():
    from statsmodels.duration.hazard_regression import PHReg
    x, time, event, strata = fixture()
    frame = pd.DataFrame(dict(case_id=np.arange(len(x)), residual_days=time, event=event))
    rows = intervals(frame, [30, 60])
    index = rows.case_index.to_numpy(int)
    start = np.nextafter(rows.start.to_numpy(float), np.inf)
    split = PHReg(rows.stop, x[index], status=rows.event, entry=start, strata=strata[index], ties='breslow')
    whole = PHReg(time, x, status=event, strata=strata, ties='breslow')
    beta = np.array([.1, -.2])
    np.testing.assert_allclose(split.loglike(beta), whole.loglike(beta), atol=1e-9)
    np.testing.assert_allclose(split.score(beta), whole.score(beta), atol=1e-9)
    a = fit_ridge(sparse.csr_matrix(x), time, event, strata, alpha=.02)
    b = fit_ridge(sparse.csr_matrix(x[index]), rows.stop.to_numpy(), rows.event.to_numpy(), strata[index],
                  alpha=.02, start=rows.start.to_numpy(), n_cases=len(x))
    np.testing.assert_allclose(a['coefficients'], b['coefficients'], atol=2e-6)


def test_breslow_baseline_includes_event_at_prediction_time():
    x = np.zeros((4, 1))
    times = np.array([1., 2., 2., 3.])
    event = np.array([True, True, False, True])
    base = breslow_baselines(x, times, event, np.array(['ALL']*4), np.zeros(1))
    np.testing.assert_allclose(base['ALL']['increments'], [1/4, 1/3, 1])
    model = dict(coefficients=np.zeros(1), baselines=base)
    result = predict_survival(model, x, np.array(['ALL']*4), [1, 2, 3])
    np.testing.assert_allclose(result[0], np.exp(-np.cumsum([1/4, 1/3, 1])))


def test_baseline_preserves_small_late_risk_after_a_high_risk_case_leaves():
    x=np.array([[40.],[0.]])
    baseline=breslow_baselines(x,np.array([1.,2.]),np.ones(2,bool),np.array(['ALL']*2),np.ones(1))
    b=baseline['ALL']
    np.testing.assert_allclose(b['increments']*np.exp(-b['shift']),[1/(np.exp(40)+1),1.],rtol=1e-12)


def test_ridge_solution_matches_native_coxnet_and_predictions_are_monotone():
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    x, time, event, _ = fixture()
    model = fit_ridge(sparse.csr_matrix(x), time, event, np.array(['ALL']*len(x)), alpha=.1)
    native = CoxnetSurvivalAnalysis(alphas=[.1], l1_ratio=1e-6, fit_baseline_model=True,
                                   tol=1e-10, max_iter=100000).fit(x, Surv.from_arrays(event, time))
    np.testing.assert_allclose(model['coefficients'], native.coef_[:, 0], atol=2e-5)
    prediction = predict_survival(model, x[:20], np.array(['ALL']*20), np.arange(1, 91))
    assert np.isfinite(prediction).all()
    assert (np.diff(prediction, axis=1) <= 1e-12).all()
    reference = np.array([fn(np.arange(1, 91)) for fn in native.predict_survival_function(x[:20])])
    np.testing.assert_allclose(prediction, reference, atol=2e-5)


def test_time_dependent_prediction_integrates_each_period_without_future_covariates():
    from court_survival.ph.models import curves
    class View:
        def transform(self, frame):
            return sparse.csr_matrix(np.ones((len(frame), 1)))
        def time_terms(self, frame):
            return np.ones((len(frame), 1)), ['activity']
    base = {'ALL': dict(time=np.array([10., 30., 31., 60., 61.]),
                        increments=np.ones(5)*.1, shift=0.)}
    model = dict(coefficients=np.array([0., np.log(2), np.log(3)]), baselines=base,
                 base_keep=[0], time_names=['activity'], cuts=[30,60], stratified=False)
    frame = pd.DataFrame(dict(court_type=['PA']))
    predicted = curves(View(), frame, model, [10,30,31,60,61])[0]
    np.testing.assert_allclose(predicted, np.exp(-np.cumsum([.1,.1,.2,.2,.3])))


def test_within_stratum_constant_columns_are_removed_without_losing_cases():
    from court_survival.ph.data import model_matrix
    class View:
        names = ['type', 'numeric']
        def transform(self, frame):
            return sparse.csr_matrix(np.column_stack([frame.court_type.eq('PA'), np.arange(len(frame))%3]))
        def time_terms(self, frame):
            return np.empty((len(frame),0)), []
    frame = pd.DataFrame(dict(case_id=np.arange(20), court_type=['PA']*10+['PN']*10,
                              residual_days=np.arange(1,21), event=True))
    result = model_matrix(View(), frame, 'stratified')
    assert result['names'] == ['numeric']
    assert result['x'].shape == (20,1)


def test_context_task_keeps_all_four_formulations_and_reuses_identical_time_models(tmp_path):
    from court_survival.ph.analysis import fit_task, settings
    rng = np.random.default_rng(71)
    n = 240
    frame = pd.DataFrame(dict(case_id=np.arange(n),court_type=np.where(np.arange(n)%2,'PA','PN'),
        court_name=np.where(np.arange(n)%2,'A','B'),province='P',court_class='I',
        case_classification=np.where(np.arange(n)%3,'C','D'),
        residual_days=rng.integers(1,160,n).astype(float),event=rng.random(n)<.8))
    frames=dict(train=frame.iloc[:120].copy(),tune_evaluation=frame.iloc[120:180].copy(),
                development=frame.iloc[:180].copy(),test_evaluation=frame.iloc[180:].copy())
    cfg=dict(support=dict(minimum_G=.05,max_ipcw_weight=20,min_effective_n=5))
    receipt = fit_task(frames,'context',cfg,settings(dict(alphas=[.1])),tmp_path)
    assert receipt['status']=='complete'
    scores=pd.read_csv(tmp_path/'scores.csv').set_index('formulation')
    assert set(scores.index)=={'ordinary','stratified','time_varying','combined'}
    assert scores.loc['ordinary','test_ibs']==scores.loc['time_varying','test_ibs']
    assert scores.loc['stratified','test_ibs']==scores.loc['combined','test_ibs']
    assert fit_task(frames,'context',cfg,settings(dict(alphas=[.1])),tmp_path)==receipt
    changed=fit_task(frames,'context',dict(support=dict(cfg['support'],min_effective_n=6)),
                     settings(dict(alphas=[.1])),tmp_path)
    assert changed['signature']!=receipt['signature']


def test_process_task_retains_explicit_linear_and_spline_probability_comparison(tmp_path):
    from court_survival.ph.analysis import fit_task, settings
    from court_survival.ph.data import HEARING, HISTORY
    rng=np.random.default_rng(107)
    n=240
    frame=pd.DataFrame(dict(case_id=np.arange(n),court_type=np.where(np.arange(n)%2,'PA','PN'),
        court_name=np.where(np.arange(n)%2,'A','B'),province='P',court_class='I',
        case_classification=np.where(np.arange(n)%3,'C','D'),earliest_day_recorded_judge_count=3.,
        residual_days=rng.integers(1,160,n).astype(float),event=rng.random(n)<.8))
    for name in [HISTORY,*HEARING,'all_ledger_income_idr_to_date','all_ledger_outflow_idr_to_date',
                 'all_ledger_transaction_count_to_date','first_hearing_setting_delay_days']:
        frame[name]=rng.integers(0,20,n).astype(float)
    frames=dict(train=frame.iloc[:120].copy(),tune_evaluation=frame.iloc[120:180].copy(),
                development=frame.iloc[:180].copy(),test_evaluation=frame.iloc[180:].copy())
    cfg=dict(support=dict(minimum_G=.05,max_ipcw_weight=20,min_effective_n=5))
    fit_task(frames,'process',cfg,settings(dict(alphas=[.1])),tmp_path)
    scores=pd.read_csv(tmp_path/'scores.csv').set_index('formulation')
    assert scores.loc['form_linear','selected_form']=='linear'
    assert scores.loc['form_spline','selected_form']=='spline'
    predictions=pd.read_parquet(tmp_path/'predictions.parquet')
    assert predictions.case_id.tolist()==frame.iloc[180:].case_id.tolist()
    assert predictions.filter(like='form_linear__').shape[1]==90
    assert predictions.filter(like='form_spline__').shape[1]==90
    assert (predictions.filter(like='time_varying__').diff(axis=1).iloc[:,1:]<=1e-10).all().all()


def test_time_effect_fit_recovers_a_known_reversing_coefficient():
    rng=np.random.default_rng(541)
    n=4000
    x=rng.normal(size=n)
    early=.02*np.exp(.8*x);late=.02*np.exp(-.8*x)
    u=-np.log(rng.random(n))
    failure=np.where(u<30*early,u/early,30+(u-30*early)/late)
    frame=pd.DataFrame(dict(case_id=np.arange(n),residual_days=np.minimum(failure,90),event=failure<=90))
    rows=intervals(frame,[30,60]);ix=rows.case_index.to_numpy(int)
    design=np.column_stack([x[ix],x[ix]*(rows.period==1),x[ix]*(rows.period==2)])
    model=fit_ridge(sparse.csr_matrix(design),rows.stop.to_numpy(),rows.event.to_numpy(),
                    np.full(len(rows),'ALL'),.0001,start=rows.start.to_numpy(),n_cases=n)
    beta=model['coefficients']
    assert beta[0]>.6
    assert beta[0]+beta[1]<-.5
    assert beta[0]+beta[2]<-.5


def test_stratum_baselines_recover_different_group_risks_with_shared_coefficient():
    rng=np.random.default_rng(142)
    n=4000;x=rng.normal(size=(n,1));strata=np.where(np.arange(n)%2,'PA','PN')
    rate=np.where(strata=='PA',.02,.08)*np.exp(.5*x[:,0])
    failure=rng.exponential(1/rate)
    model=fit_ridge(sparse.csr_matrix(x),np.minimum(failure,90),failure<=90,strata,.0001)
    assert abs(model['coefficients'][0]-.5)<.1
    prediction=predict_survival(model,np.zeros((2,1)),np.array(['PA','PN']),[30])[:,0]
    assert prediction[0]>prediction[1]+.25

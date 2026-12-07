"""Independent multivariable/tie/offset checks and attribution simulation."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from court_survival.presentation.predictor_ph import BreslowDesign,window_diagnostics,make_design,JOINT_HEARING


def test_multivariable_offset_likelihood_information_and_case_scores():
    PHReg=pytest.importorskip('statsmodels.duration.hazard_regression').PHReg
    rng=np.random.default_rng(812)
    x=rng.normal(size=(600,3))
    time=rng.integers(1,45,600).astype(float)
    event=rng.random(600)<.7
    offset=rng.normal(size=600)*.2
    court=np.repeat(np.arange(60),10)
    design=BreslowDesign(x,time,event,offset)
    native=PHReg(time,x,status=event,offset=offset,ties='breslow')
    beta=np.array([.1,-.2,.3])
    result=design.evaluate(beta,details=True)
    np.testing.assert_allclose(result['loglike'],native.loglike(beta),atol=1e-10)
    np.testing.assert_allclose(result['score'],native.score(beta),atol=1e-10)
    np.testing.assert_allclose(result['information'],-native.hessian(beta),atol=1e-10)
    np.testing.assert_allclose(design.case_scores(result).sum(axis=0),result['score'],atol=1e-10)
    fitted=design.fit(np.zeros(3))
    reference=native.fit(groups=court,disp=False)
    np.testing.assert_allclose(fitted['beta'],reference.params,atol=1e-6)
    scores=design.case_scores(fitted)
    clustered=np.array([scores[court==c].sum(axis=0) for c in range(60)])
    covariance=fitted['inverse'] @ clustered.T @ clustered @ fitted['inverse']
    np.testing.assert_allclose(covariance,reference.cov_params(),rtol=2e-5,atol=1e-8)


def test_window_fit_matches_explicit_left_truncation():
    PHReg=pytest.importorskip('statsmodels.duration.hazard_regression').PHReg
    rng=np.random.default_rng(199)
    x=rng.normal(size=(180,2))
    time=rng.integers(1,20,180).astype(float)
    event=rng.random(180)<.7
    active=time>5
    end=np.minimum(time[active],12)
    observed=event[active] & (time[active]<=12)
    design=BreslowDesign(x[active],end-5,observed)
    fitted=design.fit(np.zeros(2))
    native=PHReg(end,x[active],status=observed,entry=np.full(active.sum(),5),ties='breslow').fit(disp=False)
    np.testing.assert_allclose(fitted['beta'],native.params,atol=1e-6)


def test_conditional_test_attributes_known_time_variation_to_correct_predictor():
    rng=np.random.default_rng(197)
    n=12000
    x=rng.normal(size=(n,3))
    # Only x0 changes coefficient after day 15; x1/x2 remain constant.
    early=.025*np.exp(1.1*x[:,0]+.3*x[:,1]-.2*x[:,2])
    late=.025*np.exp(-.7*x[:,0]+.3*x[:,1]-.2*x[:,2])
    u=-np.log(rng.random(n))
    failure=np.where(u<=15*early,u/early,15+(u-15*early)/late)
    time=np.minimum(failure,30.)
    event=failure<=30
    result,fits=window_diagnostics(x,time,event,np.zeros(n),np.zeros(3),np.arange(n)%100,
        {'changing':[0],'constant1':[1],'constant2':[2]},[0,15,30])
    assert result[0]['p']<1e-10
    assert all(r['p']>.01 for r in result[1:])
    assert fits[0]['coefficients'][0]>.8 and fits[1]['coefficients'][0]<-.4


def test_joint_hearing_check_preserves_saved_score_and_does_not_attribute_to_members():
    rng=np.random.default_rng(44)
    days=rng.integers(0,8,1200).astype(float)
    rows=days+(rng.random(1200)<.01)
    history=rng.normal(size=1200)
    matrix=sparse.csr_matrix(np.column_stack([days,rows,history]))
    class Encoder:
        def transform(self,frame):
            return matrix
    names=['numeric__past_scheduled_hearing_day_count','numeric__past_scheduled_hearing_row_count',
           'numeric__history_event_count_to_date']
    beta=np.array([.2,.3,.1])
    model=dict(encoder=Encoder(),names=names,fit=dict(coefficients=beta))
    frame=pd.DataFrame(dict(event=True,residual_days=rng.integers(1,60,1200)))
    x,offset,initial,metadata,omitted,blocks=make_design(model,frame,[0,15,30],np.arange(1200)%100)
    np.testing.assert_allclose(offset+x @ initial,np.asarray(matrix @ beta).ravel(),atol=1e-12)
    assert JOINT_HEARING in blocks
    assert 'past_scheduled_hearing_day_count' not in blocks
    assert 'past_scheduled_hearing_row_count' not in blocks
    assert next(m for m in metadata if m['source_feature']==JOINT_HEARING)['original_encoded_columns']==2


def test_predictor_90_day_omnibus_retains_late_coefficient_variation():
    rng = np.random.default_rng(177)
    n = 10000
    x = rng.normal(size=(n, 2))
    u = -np.log(rng.random(n))
    early = .014*np.exp(.4*x[:, 0]+.2*x[:, 1])
    late = .014*np.exp(-.8*x[:, 0]+.2*x[:, 1])
    failure = np.where(u <= 30*early, u/early, 30+(u-30*early)/late)
    tests, fits = window_diagnostics(x, np.minimum(failure, 90), failure <= 90,
        np.zeros(n), np.zeros(2), np.arange(n) % 100,
        {'changing': [0], 'constant': [1]}, [0, 15, 30, 60, 90])
    assert len(fits) == 4
    assert tests[0]['df'] == 3 and tests[0]['p'] < 1e-10
    assert tests[1]['p'] > .01


def test_predictor_support_rejects_missing_final_90_day_interval():
    from court_survival.presentation.predictor_ph import diagnose_predictors
    rng = np.random.default_rng(883)
    matrix = sparse.csr_matrix(rng.normal(size=(1200, 1)))
    class Encoder:
        def transform(self, frame):
            return matrix
    model = dict(encoder=Encoder(), names=['numeric__history_event_count_to_date'],
                 fit=dict(coefficients=np.array([.2])))
    frame = pd.DataFrame(dict(event=True, residual_days=rng.integers(1, 55, 1200),
        court_type='PA', court_name=np.arange(1200) % 100))
    result = diagnose_predictors(model, frame, [0, 15, 30, 60, 90])
    assert result['status'] == 'unsupported'
    assert result['horizon'] == 90 and result['supported_horizon'] == 60
    assert result['tests'] == [] and result['fits'] == []


def test_supported_followup_with_no_estimable_design_is_labelled_unavailable():
    from court_survival.presentation.predictor_ph import diagnose_predictors
    n=4000
    matrix=sparse.csr_matrix(np.ones((n,1)))
    class Encoder:
        def transform(self,frame):
            return matrix
    model=dict(encoder=Encoder(),names=['numeric__history_event_count_to_date'],
               fit=dict(coefficients=np.array([.2])))
    frame=pd.DataFrame(dict(event=True,residual_days=np.arange(n)%90+1,
        court_type='PA',court_name=np.arange(n)%101))
    result=diagnose_predictors(model,frame,[0,15,30,60,90])
    assert result['status']=='unsupported'
    assert result['support']['status']=='complete'
    assert result['tests']==[]
    assert 'No supported diagnostic columns' in result['reason']


def test_predictor_bh_family_pools_estimable_sources_across_both_arms():
    from court_survival.presentation.predictor_ph import adjust_predictor_tests
    models = [dict(arm='context', primary=dict(tests=[dict(status='estimable', p=.01),
                  dict(status='unsupported cluster covariance')])),
              dict(arm='process', primary=dict(tests=[dict(status='estimable', p=.04)]))]
    adjust_predictor_tests(models, windows=('primary',))
    assert models[0]['primary']['tests'][0]['q'] == pytest.approx(.02)
    assert models[1]['primary']['tests'][0]['q'] == pytest.approx(.04)
    assert 'q' not in models[0]['primary']['tests'][1]


@pytest.mark.parametrize('supported',[True,False])
def test_predictor_figures_and_table_show_all_checkpoint_arms(monkeypatch, tmp_path,supported):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import copy
    import json
    import IPython.display
    from court_survival.presentation import predictor_ph as ph
    field='history_event_count_to_date'
    info=dict(horizon=90,status='estimable',supported_horizon=90,
        tests=[dict(source_feature=field,status='estimable',p=.01,q=.02)],
        calibration_columns=[dict(source_feature=field,kind='numeric value')],
        fits=[dict(start=a,end=b,coefficients=[.2],standard_errors=[.1])
              for a,b in [(0,15),(15,30),(30,60),(60,90)]])
    if not supported:
        info.update(status='unsupported',tests=[],fits=[])
    models=[]
    for day,arms in [(0,['context'])]+[(d,['context','process']) for d in (15,30,45,60)]:
        for arm in arms:
            models.append(dict(origin_days=day,arm=arm,specification='full',tuning_window_days=90,
                model_key=f'day{day}/{arm}/window90',
                **{label:copy.deepcopy(info) for label in ('primary','short_term','followup')}))
    result=dict(models=models)
    (tmp_path/'outputs/figures').mkdir(parents=True)
    (tmp_path/'outputs/expanded_pooled').mkdir(parents=True)
    (tmp_path/'outputs/expanded_pooled/proportional_hazards.json').write_text(json.dumps(dict(predictor_diagnostics=result)))
    monkeypatch.setattr(ph,'ROOT',tmp_path)
    monkeypatch.setattr(ph,'saved_predictor_diagnostics',lambda window: result)
    figures=[]
    monkeypatch.setattr(IPython.display,'display',figures.append)
    table=ph.notebook_predictor_ph(window=90)
    if supported:
        assert len(table)==27 and table.arm.eq('process').sum()==12
        assert table.tuning_window_days.eq(90).all()
        assert set(table.window)=={'primary','short_term','followup'}
    else:
        assert table.empty and len(table.attrs['support'])==27
        assert all(not ax.get_legend_handles_labels()[0] for ax in figures[1].axes)
    labels=[tick.get_text() for ax in figures[0].axes for tick in ax.get_xticklabels()]
    assert any('context' in label for label in labels) and any('process' in label for label in labels)

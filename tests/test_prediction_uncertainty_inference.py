import numpy as np
import pytest


def module():
    from court_survival.uncertainty import inference
    return inference


def test_curve_quantiles_keep_median_non_crossing_endpoints():
    draws = np.array([[.9,.7,.4],[.95,.8,.6],[.8,.6,.3],[.9,.7,.55]])
    result = module().summarize_bands([1,2,3], draws.min(0), draws.max(0), level=.95)
    assert result["median_lower_days"] == 3
    assert result["median_upper_days"] is None
    assert result["median_upper_beyond_window"]
    assert result["judgment_probability_lower"] == pytest.approx(.4)
    assert result["judgment_probability_upper"] == pytest.approx(.7)


def test_both_median_limits_beyond_window_are_explicit():
    result = module().summarize_bands([1,2], [.9,.8], [1.,.95], level=.95)
    assert result["median_lower_days"] is result["median_upper_days"] is None
    assert result["median_lower_beyond_window"] and result["median_upper_beyond_window"]


def test_unvalidated_state_cannot_be_served_as_confidence_interval():
    state = {"validated": False, "times": [1,2], "kind": "km", "survival_draws": [[.8,.4]]}
    with pytest.raises(ValueError, match="validated"):
        module().intervals(state, None, [.8,.4])


def test_inference_rejects_insufficient_or_nonfinite_resamples():
    state = {"validated": True, "times": [1,2], "kind": "km", "replicates_required": 20,
             "survival_draws": [[.8,.4]], "confidence_level": .95}
    with pytest.raises(ValueError, match="replicates"):
        module().intervals(state, None, [.8,.4])


def test_inference_checks_ordered_bands_and_grid():
    for times, lower, upper in [([1,2],[.8,.9],[.9,1]),([1,1],[.8,.4],[.9,.5]),
                                 ([1,2],[.8,.4],[.7,.6])]:
        with pytest.raises(ValueError):
            module().summarize_bands(times, lower, upper, level=.95)


def test_joint_baseline_coefficient_covariance_is_not_discarded():
    state = {"validated": True, "kind": "cox_influence", "times": [1,2], "cov_beta": [[1.]],
             "center": [0.], "cov_beta_log_baseline": [[-1.,-1.]], "var_log_baseline": [1.,1.]}
    summary, lower, upper = module().intervals(state, [1.], [.8,.4])
    np.testing.assert_allclose(lower, [.8,.4])
    np.testing.assert_allclose(upper, [.8,.4])
    assert summary["median_lower_days"] == summary["median_upper_days"] == 2


def test_cox_and_aft_draws_include_baseline_parameters():
    co = np.zeros((20, 1))
    cox = {"validated": True, "kind": "cox_bootstrap", "times": [1,2], "replicates_required": 20,
           "coefficient_draws": co, "log_baseline_draws": np.tile(np.log([.2,1.]), (20,1))}
    _, lo, hi = module().intervals(cox, [0.], np.exp(-np.array([.2,1.])))
    np.testing.assert_allclose(lo, np.exp(-np.array([.2,1.])))
    np.testing.assert_allclose(hi, lo)


    aft = {"validated": True, "kind": "aft", "times": [1,2], "replicates_required": 20,
           "coefficient_draws": co, "baseline_draws": np.tile([np.log(2),0.], (20,1))}
    _, lo, hi = module().intervals(aft, [0.], [2/3,.5])
    np.testing.assert_allclose(lo, [2/3,.5])
    np.testing.assert_allclose(hi, lo)


def test_bootstrap_tail_order_uses_finite_sample_weibull_positions():
    # B39: first/last order statistics correspond to2.5%/97.5% in expectation.
    state = {"validated": True, "kind": "km", "times": [1], "replicates_required": 39,
             "survival_draws": (np.arange(1,40)/40)[:,None]}
    _, lower, upper = module().intervals(state, None, [.5])
    np.testing.assert_allclose(lower, [.025])
    np.testing.assert_allclose(upper, [.975])


def test_cox_underflow_keeps_uncertainty_in_log_hazard_coordinates():
    state = {"validated": True, "kind": "cox_influence", "times": [1], "cov_beta": [[0.]],
             "center": [0.], "cov_beta_log_baseline": [[0.]], "var_log_baseline": [9.],
             "log_baseline": [7.], "point_coefficients": [0.], "pre_event_mask": [False]}
    summary, lower, upper = module().intervals(state, [0.], [0.])
    assert lower[0] == 0
    assert .04 < upper[0] < .06
    assert summary["judgment_probability_lower"] < 1


def test_cox_pre_event_survival_is_distinct_from_rounding_to_one():
    state = {"validated": True, "kind": "cox_influence", "times": [1], "cov_beta": [[0.]],
             "center": [0.], "cov_beta_log_baseline": [[0.]], "var_log_baseline": [900.],
             "log_baseline": [-37.], "point_coefficients": [0.], "pre_event_mask": [False]}
    _, lower, upper = module().intervals(state, [0.], [1.])
    assert lower[0] < .1 and upper[0] == 1
    state["pre_event_mask"] = [True]
    _, lower, upper = module().intervals(state, [0.], [1.])
    np.testing.assert_array_equal(lower, [1.])
    np.testing.assert_array_equal(upper, [1.])






def test_simultaneous_grid_and_single_profile_contracts():
    state = dict(validated=True, kind='km', times=[1,3], band_method='simultaneous_daily_grid')
    with pytest.raises(ValueError,match='contiguous'):
        module().intervals(state,None,[.8,.4])
    state = dict(validated=True,kind='forest',times=[1,2],forests=[])
    with pytest.raises(ValueError,match='one profile'):
        module().intervals(state,np.zeros((2,3)),[.8,.4])


def test_simultaneous_cox_probability_union_handles_underflow_with_full_covariance():
    state=dict(validated=True,kind='cox_influence',times=[1],cov_beta=[[0.]],center=[0.],
        cov_beta_log_baseline=[[0.]],var_log_baseline=[9.],cov_log_baseline=[[9.]],
        log_baseline=[7.],point_coefficients=[0.],pre_event_mask=[False],
        band_method='simultaneous_daily_grid',gaussian_replicates=1999)
    summary,lo,hi=module().intervals(state,[0.],[0.])
    assert lo[0]==0 and hi[0]>.04
    assert summary['probability_supremum_critical']>0
    assert summary['approximate']


def test_pointwise_claim_keeps_the_frozen_band_numbers_without_joint_claim():
    from copy import deepcopy
    rng=np.random.default_rng(43)
    draws=np.exp(-rng.lognormal(-2,.4,size=(199,1))*np.arange(1,21))
    point=np.exp(-np.exp(-2)*np.arange(1,21))
    legacy=dict(validated=True,kind='km',times=list(range(1,21)),survival_draws=draws,
                replicates_required=199,band_method='simultaneous_daily_grid')
    current=deepcopy(legacy);current['band_method']='union_supremum_daily_grid'
    _,old_lo,old_hi=module().intervals(legacy,None,point)
    summary,lo,hi=module().intervals(current,None,point)
    np.testing.assert_array_equal(lo,old_lo)
    np.testing.assert_array_equal(hi,old_hi)
    assert summary['coverage_claim']=='pointwise_survival_and_median'
    assert summary['joint_coverage_supported'] is False
    assert 'simultaneous' not in summary['scope']


def studentized_state():
    offsets=np.linspace(-.5,.5,199)
    theta=np.array([np.log(20.),np.log(2.),0.])
    covariance=np.array([.04,0.,0.,0.,0.,.01])
    state=dict(validated=True,kind='aft',studentized=True,times=np.arange(1,61),
        replicates_required=199,coefficient_draws=np.zeros((199,1)),
        baseline_draws=np.column_stack([theta[0]+offsets,np.full(199,theta[1])]),
        covariance_tri_draws=np.tile(covariance,(199,1)),point_covariance_tri=covariance,
        point_theta=theta,band_method='union_supremum_daily_grid')
    point=1/(1+(state['times']/20.)**2)
    return state,point,offsets


def test_aft_logit_bootstrap_t_uses_pivot_inversion_and_frozen_point():
    state,point,offsets=studentized_state()
    summary,lo,hi=module().intervals(state,[0.],point)
    qlo,qhi=np.quantile(offsets,[.025,.975],method='weibull')
    times=state['times']
    np.testing.assert_allclose(lo,1/(1+(times/np.exp(np.log(20)-qhi))**2),atol=1e-14)
    np.testing.assert_allclose(hi,1/(1+(times/np.exp(np.log(20)-qlo))**2),atol=1e-14)
    assert summary['band_method']=='stratified_block_bootstrap_t_logit'
    assert summary['joint_coverage_supported'] is False
    assert summary['median_lower_days']==13 and summary['median_upper_days']==33


def test_aft_bootstrap_t_rejects_missing_or_nonpositive_pivot_variance():
    state,point,_=studentized_state()
    state['point_covariance_tri']=np.zeros(6)
    summary,lo,hi=module().intervals(state,[0.],point)
    assert summary['informative'] is False
    np.testing.assert_array_equal(lo,np.zeros(len(point)))
    np.testing.assert_array_equal(hi,np.ones(len(point)))
    del state['covariance_tri_draws']
    with pytest.raises(ValueError,match='covariance'):
        module().intervals(state,[0.],point)


def test_aft_factor_contract_agrees_with_full_covariance_and_guards_nulls():
    from copy import deepcopy
    state,point,_=studentized_state()
    _,expected_lo,expected_hi=module().intervals(state,[0.],point)
    state.pop('covariance_tri_draws');state.pop('point_covariance_tri')
    state.update(covariance_factor_tri_draws=np.tile([.2,0.,0.,0.,0.,.1],(199,1)),
        point_covariance_factor_tri=np.array([.2,0.,0.,0.,0.,.1]),
        null_bases_draws=[np.empty((3,0)) for _ in range(199)],point_null_basis=np.empty((3,0)),
        point_information_projection=np.zeros((3,3)))
    summary,lo,hi=module().intervals(state,[0.],point)
    np.testing.assert_allclose(lo,expected_lo,atol=1e-14)
    np.testing.assert_allclose(hi,expected_hi,atol=1e-14)
    assert summary['informative'] is True
    state['point_information_projection']=np.diag([.5,.2,.1])
    _,wider_lo,wider_hi=module().intervals(state,[0.],point)
    assert np.all(wider_lo<=lo) and np.all(wider_hi>=hi)
    for required in ('point_null_basis','point_information_projection','null_bases_draws'):
        incomplete=deepcopy(state);incomplete.pop(required)
        with pytest.raises(ValueError,match='AFT factor state'):
            module().intervals(incomplete,[0.],point)
    absent=deepcopy(state)
    absent['null_bases_draws'][17]=np.array([[1.],[0.],[0.]])
    summary,lo,hi=module().intervals(absent,[0.],point)
    assert summary['informative'] is False and summary['nonestimable_draw_count']==1
    assert summary['reason']=='aft_resampled_profile_not_identified'
    np.testing.assert_array_equal(lo,np.zeros(len(point)))
    np.testing.assert_array_equal(hi,np.ones(len(point)))


@pytest.mark.parametrize('window',[30,60])
def test_aft_envelope_retains_both_existing_constructions(window):
    from copy import deepcopy
    from court_survival.uncertainty.bands import bootstrap_band
    state,point,_=studentized_state()
    point=point[:window]
    _,student_lower,student_upper=module().intervals(state,[0.],point)
    sampled=module()._draws(state,[0.],window)
    curve_lower,curve_upper,_=bootstrap_band(sampled,point,.95)
    state['aft_uncertainty_method']='stratified_block_bootstrap_t_logit_information_curve_union'
    summary,lower,upper=module().intervals(state,[0.],point)
    expected_lower=np.minimum.accumulate(np.minimum(student_lower,curve_lower))
    expected_upper=np.maximum.accumulate(np.maximum(student_upper,curve_upper)[::-1])[::-1]
    np.testing.assert_allclose(lower,expected_lower,atol=1e-14)
    np.testing.assert_allclose(upper,expected_upper,atol=1e-14)
    assert np.all(lower<=student_lower) and np.all(upper>=student_upper)
    assert np.all(lower<=curve_lower) and np.all(upper>=curve_upper)
    assert summary['joint_coverage_supported'] is False
    assert summary['curve_calibration_replicates']==199
    assert summary['informative'] is True
    np.testing.assert_array_equal(point,1/(1+(np.arange(1,window+1)/20.)**2))
    failed=deepcopy(state);failed['point_covariance_tri']=np.zeros(6)
    summary,lower,upper=module().intervals(failed,[0.],point)
    assert summary['informative'] is False
    np.testing.assert_array_equal(lower,np.zeros(window))
    np.testing.assert_array_equal(upper,np.ones(window))

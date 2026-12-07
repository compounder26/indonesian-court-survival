import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def test_literal_block_draw_keeps_courts_and_filing_rows_together():
    from court_survival.uncertainty.producer import block_sample
    frame = pd.DataFrame({"court_type": ["PA"]*6, "court_name": ["A"]*4+["B"]*2,
        "registration_date": ["2024-01-01"]*2+["2024-01-15"]*2+["2024-01-01"]*2})
    draw = block_sample(frame, 4, seed=7, block_days=7)
    assert set(frame.iloc[draw].court_name) == {"A", "B"}
    assert sum(draw == 0) == sum(draw == 1)
    assert sum(draw == 2) == sum(draw == 3)
    assert sum(draw == 4) == sum(draw == 5)
    np.testing.assert_array_equal(draw, block_sample(frame, 4, seed=7, block_days=7))


def test_cox_bootstrap_exports_raw_profile_baseline_not_native_centered_baseline():
    from court_survival.uncertainty.producer import fit_draw
    from court_survival.pooled.cox import fit_cox
    x = sparse.csr_matrix([[0.],[1.],[2.],[3.],[4.],[5.],[6.],[7.]])
    frame = pd.DataFrame({"court_type": ["PA"]*8, "court_name": ["A"]*8,
        "registration_date": ["2024-01-01"]*8, "event": [1,0,1,1,0,1,0,1],
        "residual_days": [1,2,3,4,5,6,7,8]})
    fitted = fit_cox(x, frame.event, frame.residual_days, .01, l1_ratio=.5)
    times = np.arange(1,9)
    state = fit_draw("cox", fitted, x, frame, times, 0, {"seed": 1, "block_days": 7})
    beta = state["coefficient"]
    actual = np.exp(-np.exp(state["log_baseline"] + (x.toarray()[3] @ beta)))
    from court_survival.pooled.training import predict_matrix
    np.testing.assert_allclose(actual, predict_matrix(fitted, "cox", x[3:4], times)[0], atol=2e-10)


def test_fit_draw_rejects_unknown_family():
    from court_survival.uncertainty.producer import fit_draw
    with pytest.raises(ValueError, match="family"):
        fit_draw("unknown", {}, None, None, None, 0, {})


def test_forest_fingerprint_ignores_uninitialized_struct_padding_only():
    from types import SimpleNamespace
    from court_survival.uncertainty.producer import fingerprint
    dtype = np.dtype({"names": ["left_child","right_child"], "formats": ["i8","i8"],
                      "offsets": [0,16], "itemsize": 32})
    def bundle(padding):
        nodes = np.empty(2, dtype=dtype)
        nodes.view("u1")[:] = padding
        nodes["left_child"] = [-1,-1]
        nodes["right_child"] = [-1,-1]
        class Tree:
            def __getstate__(self):
                return {"nodes": nodes, "values": np.ones((2,2,2))}
        estimator = SimpleNamespace(get_params=lambda: {"n_jobs":1,"random_state":7},
            unique_times_=np.array([1,2]), estimators_=[SimpleNamespace(tree_=Tree())])
        return {"encoder": None, "fit": {"estimator": estimator}}
    descriptor = {"family":"rsf", "checkpoint":0}
    assert fingerprint(bundle(1), descriptor, "same-input") == fingerprint(bundle(2), descriptor, "same-input")


@pytest.mark.parametrize("replicate", [0,1])
def test_aft_draw_uses_whole_block_counts_and_preserves_point_covariance_without_refit(monkeypatch, replicate):
    from court_survival.uncertainty import aft, producer
    frame = pd.DataFrame(dict(court_type=["PA"]*6, court_name=["A"]*4+["B"]*2,
        registration_date=["2024-01-01"]*2+["2024-01-09","2024-01-17","2024-01-01","2024-01-09"],
        residual_days=[1.,2.,3.,4.,5.,6.], event=[1,0,1,1,0,1]))
    x = sparse.csr_matrix(np.arange(6.)[:,None])
    point = dict(family="loglogistic", structure="aft", alpha=.013,
        baseline=np.array([2.,.3]), coefficients=np.array([.2]))
    sample = np.array([0,1,0,1,3,5,5])
    counts = np.bincount(sample,minlength=len(frame))
    monkeypatch.setattr(producer,"block_sample",lambda *args:sample)
    fits, covariances = [], []
    def fitting(saved, design, time, event, weights):
        fits.append((saved,design,np.asarray(time),np.asarray(weights)))
        return dict(baseline=np.array([2.1,.4]),coefficients=np.array([.25]),max_gradient=1e-8,boundary_parameters=[2])
    # QR signs need not be positive; packing must preserve the signed factor.
    factor = np.array([[-1.,0.,0.],[.2,2.,0.],[.3,.4,3.]])
    def sandwich(fit, design, rows, weights=None, block_days=7, *, singleton_policy="reject"):
        covariances.append((fit,design,rows,np.asarray(weights),block_days,singleton_policy))
        return dict(covariance_factor=factor*len(covariances),null_basis=np.empty((3,0)),
            information_projection=np.eye(3)*len(covariances),diagnostics={"valid":True})
    monkeypatch.setattr(aft,"fit_one",fitting)
    monkeypatch.setattr(aft,"cluster_covariance",sandwich,raising=False)
    state = producer.fit_draw("loglogistic_aft",point,x,frame,np.arange(1,4),replicate,
        {"seed":7,"block_days":7,"aft_uncertainty_method":"stratified_block_bootstrap_t_logit_information_curve_union",
         "singleton_stratum_policy":"condition_fixed","aft_bread_policy":"equilibrated_estimable_subspace"})
    assert len(fits) == 1
    keep = counts > 0
    np.testing.assert_array_equal(fits[0][1].toarray(),x[keep].toarray())
    np.testing.assert_array_equal(fits[0][2],frame.residual_days.to_numpy()[keep])
    np.testing.assert_array_equal(fits[0][3],counts[keep])
    assert len(covariances) == (2 if replicate == 0 else 1)
    assert covariances[0][0]["alpha"] == point["alpha"]
    assert covariances[0][0]["boundary_parameters"] == [2]
    assert covariances[0][1] is x and covariances[0][2] is frame
    np.testing.assert_array_equal(covariances[0][3],counts)
    assert covariances[0][5] == "condition_fixed"
    np.testing.assert_array_equal(state["covariance_factor_tri"],factor[np.tril_indices(3)])
    assert state["covariance_factor_tri"].dtype == np.float64 and state["studentized"] is True
    assert state["null_basis"].shape == (3,0)
    assert state["aft_uncertainty_method"] == "stratified_block_bootstrap_t_logit_information_curve_union"
    if replicate == 0:
        assert covariances[1][0] is point
        np.testing.assert_array_equal(covariances[1][3],np.ones(len(frame)))
        np.testing.assert_array_equal(state["point_theta"],np.r_[point["baseline"],point["coefficients"]])
        np.testing.assert_array_equal(state["point_covariance_factor_tri"],2*factor[np.tril_indices(3)])
        assert state["point_null_basis"].shape == (3,0)
        np.testing.assert_array_equal(state["point_information_projection"],np.eye(3)*2)
    else:
        assert "point_theta" not in state and "point_covariance_factor_tri" not in state
    np.testing.assert_array_equal(point["baseline"],[2.,.3])
    np.testing.assert_array_equal(point["coefficients"],[.2])


@pytest.mark.parametrize("alpha", [0.,.002])
def test_aft_studentization_runs_on_tiny_censored_data_with_original_ridge_alpha(alpha):
    from court_survival.parametric.models import fit
    from court_survival.uncertainty.producer import fit_draw
    rng = np.random.default_rng(753)
    n = 160
    x = sparse.csr_matrix(rng.normal(size=(n,2)))
    latent = np.exp(3.+np.asarray(x @ [.25,-.15]).ravel()+rng.logistic(size=n)/2.)
    censor = rng.uniform(5.,70.,n)
    frame = pd.DataFrame(dict(court_type="PA",court_name=np.where(np.arange(n)%2,"B","A"),
        registration_date=pd.Timestamp("2024-01-01")+pd.to_timedelta(np.arange(n)%16*7,unit="D"),
        residual_days=np.minimum(latent,censor),event=latent<=censor))
    point = fit("loglogistic","aft",x,frame.residual_days,frame.event,alpha=alpha)
    original = np.r_[point["baseline"],point["coefficients"]].copy()
    state = fit_draw("loglogistic_aft",point,x,frame,np.arange(1,31),0,
        {"seed":7,"block_days":7,"aft_uncertainty_method":"stratified_block_bootstrap_t_logit_information_curve_union",
         "singleton_stratum_policy":"condition_fixed","aft_bread_policy":"equilibrated_estimable_subspace"})
    assert state["covariance_factor_tri"].shape == state["point_covariance_factor_tri"].shape == (10,)
    assert np.isfinite(state["covariance_factor_tri"]).all() and np.isfinite(state["point_covariance_factor_tri"]).all()
    np.testing.assert_array_equal(state["point_theta"],original)
    np.testing.assert_array_equal(np.r_[point["baseline"],point["coefficients"]],original)


def test_unpenalized_aft_draw_retains_a_sampled_design_null_basis(monkeypatch):
    from court_survival.parametric.models import fit
    from court_survival.uncertainty import producer
    rng = np.random.default_rng(756)
    n = 160
    week = np.arange(n)%16
    dense = np.column_stack([rng.normal(size=(n,2)),week == 0])
    x = sparse.csr_matrix(dense)
    latent = np.exp(3.+dense @ [.25,-.15,.1]+rng.logistic(size=n)/2.)
    censor = rng.uniform(5.,70.,n)
    frame = pd.DataFrame(dict(court_type="PA",court_name=np.where(np.arange(n)%2,"B","A"),
        registration_date=pd.Timestamp("2024-01-01")+pd.to_timedelta(week*7,unit="D"),
        residual_days=np.minimum(latent,censor),event=latent<=censor))
    point = fit("loglogistic","aft",x,frame.residual_days,frame.event,alpha=0.)
    counts = np.ones(n,dtype=int)
    counts[week == 0] = 0
    counts[week == 2] = 2
    monkeypatch.setattr(producer,"block_sample",lambda *args:np.repeat(np.arange(n),counts))
    state = producer.fit_draw("loglogistic_aft",point,x,frame,np.arange(1,31),0,
        {"seed":7,"block_days":7,"aft_uncertainty_method":"stratified_block_bootstrap_t_logit_information_curve_union",
         "singleton_stratum_policy":"condition_fixed","aft_bread_policy":"equilibrated_estimable_subspace"})
    assert state["null_basis"].shape == (5,1)
    assert abs(state["null_basis"][-1,0]) == pytest.approx(1.)
    assert state["point_null_basis"].shape == (5,0)
    assert state["point_information_projection"].shape == (5,5)

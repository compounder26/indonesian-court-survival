import json
import hashlib
from statistics import NormalDist

import joblib
import numpy as np
import pytest


def operating_report(n=100, upper=.99):
    from court_survival.uncertainty.release import DEFAULT_METHODS
    return {"source_unchanged":True, "negative_controls":[{"available":False}], "source_sha256":{},
        "results":[{"scenario":s,"method":m,"profile":p,"completed_datasets":n,"attempted_datasets":n,
            "survival_coverage":{"n":n,"upper":upper}, "median_coverage":{"n":n,"upper":upper},
            "whole_curve_coverage":{"n":n,"upper":upper}, "failed_replicate_count":0,"failures":[]}
            for s in ("independent","shared_week") for m in DEFAULT_METHODS
            for p in (("pooled_reference",) if m == "km" else ("reference", "zero_effect_court_contrast"))]}


def coverage(covered, n):
    if not n:
        return dict(covered=0, n=0, estimate=None, lower=None, upper=None)
    z = NormalDist().inv_cdf(.975)
    rate = covered / n
    denominator = 1 + z*z/n
    center = (rate + z*z/(2*n)) / denominator
    half = z*np.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / denominator
    return dict(covered=covered, n=n, estimate=rate, lower=max(0.,center-half), upper=min(1.,center+half))


def pointwise_report(n=100, covered=96):
    report = operating_report(n)
    report["results"] += [dict(row,method="aft_unpenalized") for row in report["results"] if row["method"] == "aft"]
    rows = []
    for original in report["results"]:
        for window in (30,60,90,180):
            row = dict(original, window=window, endpoint_probability_coverage=coverage(covered,n),
                median_coverage=coverage(covered,n), whole_curve_coverage=coverage(min(90,covered),n),
                fully_vacuous_dataset_count=0,unidentified_dataset_count=0,
                mean_unidentified_time_count=0.,mean_vacuous_time_count=0.)
            pointwise = coverage(covered,n)
            row["pointwise_coverage"] = dict(times=list(range(1,window+1)), n=n,
                **{key:[pointwise[key]]*window for key in ("covered","estimate","lower","upper")})
            finite = n if window >= 90 else 0
            row.update(finite_median_truth_count=finite, beyond_window_median_truth_count=n-finite,
                finite_median_coverage=coverage(covered if finite else 0,finite),
                beyond_window_median_coverage=coverage(covered if not finite else 0,n-finite))
            rows.append(row)
    report["results"] = rows
    return report


def test_pointwise_assessment_is_a_separate_claim_and_preserves_failed_joint_gate():
    from court_survival.uncertainty.release import assess, assess_pointwise
    assert not assess(operating_report(100,.94))["eligible"]
    result = assess_pointwise(pointwise_report(100,94))
    assert result["eligible"]
    assert result["coverage_claim"] == "pointwise_survival_and_median"
    assert result["joint_coverage_supported"] is False


@pytest.mark.parametrize("count", [None,1])
def test_scalar_acceptance_requires_no_fully_vacuous_regular_mc_profiles(count):
    from court_survival.uncertainty.release import assess_pointwise
    report = pointwise_report()
    if count is None:
        del report["results"][0]["fully_vacuous_dataset_count"]
    else:
        report["results"][0]["fully_vacuous_dataset_count"] = count
    assert not assess_pointwise(report)["eligible"]


def test_partial_unidentified_early_days_do_not_replace_the_coarsened_median_target():
    from court_survival.uncertainty.release import assess_pointwise
    report = pointwise_report()
    report["results"][0].update(unidentified_dataset_count=5,mean_unidentified_time_count=1.,mean_vacuous_time_count=1.)
    assert assess_pointwise(report)["eligible"]


@pytest.mark.parametrize("change", ["missing_window","missing_method","missing_unpenalized_aft","missing_profile","duplicate",
    "short_grid","daily_undercoverage","forged_wilson","endpoint_inconsistent","median_undercoverage","failed"])
def test_pointwise_assessment_requires_every_deployed_scalar_target(change):
    from court_survival.uncertainty.release import assess_pointwise
    report = pointwise_report()
    row = report["results"][0]
    if change == "missing_window":
        report["results"] = [r for r in report["results"] if r["window"] != 180]
    elif change == "missing_method":
        report["results"] = [r for r in report["results"] if r["method"] != "cox_elastic_frw"]
    elif change == "missing_unpenalized_aft":
        report["results"] = [r for r in report["results"] if r["method"] != "aft_unpenalized"]
    elif change == "missing_profile":
        report["results"] = [r for r in report["results"] if r["profile"] != "zero_effect_court_contrast"]
    elif change == "duplicate":
        report["results"].append(dict(row))
    elif change == "short_grid":
        row["pointwise_coverage"]["times"] = list(range(2,row["window"]+1))
    elif change in ("daily_undercoverage","forged_wilson"):
        bad = coverage(89,100)
        if change == "forged_wilson":
            bad["upper"] = .999
        for key in ("covered","estimate","lower","upper"):
            row["pointwise_coverage"][key][3] = bad[key]
    elif change == "endpoint_inconsistent":
        row["endpoint_probability_coverage"] = coverage(97,100)
    elif change == "median_undercoverage":
        row["median_coverage"] = coverage(89,100)
    elif change == "failed":
        row["failed_replicate_count"] = 1
    assert not assess_pointwise(report, required_methods=("km",))["eligible"]


def test_working_validation_cannot_turn_small_or_failing_pilots_into_release():
    from court_survival.uncertainty.release import assess
    assert not assess(operating_report(20,1))["eligible"]
    assert not assess(operating_report(100,.89))["eligible"]
    value = assess(operating_report(100,.99))
    assert value["eligible"]
    assert "not" in value["scope"]


def test_pointwise_success_does_not_substitute_for_whole_curve_operating_checks():
    from court_survival.uncertainty.release import assess
    report = operating_report()
    for row in report["results"]:
        del row["whole_curve_coverage"]
    result = assess(report)
    assert not result["eligible"]
    assert any("whole_curve_coverage" in reason for reason in result["reasons"])


def test_distinct_profiles_are_required_without_pooling_correlated_trials():
    from court_survival.uncertainty.release import assess
    report = operating_report()
    report["results"] = [row for row in report["results"] if row["profile"] != "zero_effect_court_contrast"]
    assert not assess(report)["eligible"]
    report = operating_report()
    report["results"].append(dict(report["results"][0]))
    assert not assess(report)["eligible"]


def test_configurable_methods_cannot_remove_deployed_backend_checks():
    from court_survival.uncertainty.release import assess
    report = operating_report()
    report["results"] = [row for row in report["results"] if row["method"] == "km"]
    assert not assess(report, required_methods=("km",))["eligible"]


@pytest.fixture
def release_candidate(monkeypatch, tmp_path):
    from court_survival.uncertainty import release
    out = tmp_path / "outputs"
    out.mkdir()
    (tmp_path / "config").mkdir()
    config = dict(windows=[30,60,90,180], production_replicates=199, confidence_level=.95, conditioning=[],
        release_claim="pointwise_survival_and_median", band_method="union_supremum_daily_grid", gaussian_replicates=1999, seed=7,
        block_days=7,minimum_court_blocks=8,band_construction="union_standardized_and_probability_supremum",
        aft_uncertainty_method="stratified_block_bootstrap_t_logit_information_curve_union",
        singleton_stratum_policy="condition_fixed",aft_bread_policy="equilibrated_estimable_subspace",
        bootstrap_quantile="weibull", validation_design=dict(censoring_law="minimum_of_administrative_and_independent_uniform",
        administrative_cutoff_days=400,random_censor_lower_days=15.,random_censor_upper_days=300.,baseline_scale=90.))
    config_path = tmp_path / "config/uncertainty.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manifest = {"files":{"config/uncertainty.json":release.sha256(config_path)}, "versions":{}}
    producer = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    group = dict(id="cox_test", near_ridge=True, descriptor={"family":"cox"},
        point_models=[dict(sha256="point",family="cox",checkpoint=0,window=180)])
    index = dict(groups=[group], expected_models=1, producer_sha256=producer,
        config_sha256=release.sha256(config_path), court_support={})
    directory = out / "groups/cox_test"
    directory.mkdir(parents=True)
    path = directory / "influence.joblib"
    state = dict(kind="cox_influence", times=np.arange(1,181), cov_log_baseline=np.eye(180),
        validated=False, point_model_sha256=["point"], producer_sha256=producer)
    joblib.dump(state, path)
    release.write_json(path.with_suffix(".json"), {"producer_sha256":producer, "sha256":release.sha256(path),
        "point_model_sha256":["point"]})
    release.write_json(out / "inventory.json", index)
    report = pointwise_report()
    sources = [f"uncertainty/{name}.py" for name in ("bands", "inference", "cox", "cox_weighted",
        "aft", "km", "resampling", "forest", "producer", "simulation")]
    sources += ["pooled/cox.py", "parametric/models.py", "parametric/distributions.py"]
    for relative in sources:
        source = tmp_path / "code/court_survival" / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("frozen scientific source", encoding="utf-8")
        report["source_sha256"][relative] = release.sha256(source)
    declared = dict(band_method="union_supremum_daily_grid", release_claim="pointwise_survival_and_median", replicates=199,
        gaussian_replicates=1999, confidence_level=.95,block_days=7,min_blocks=8,
        band_construction="union_standardized_and_probability_supremum",interval_quantile_method="weibull_type6",
        windows=[30,60,90,180],times=list(range(1,181)),censoring_law="minimum_of_administrative_and_independent_uniform",
        administrative_cutoff_days=400,random_censor_lower_days=15.,random_censor_upper_days=300.,baseline_scale=90.)
    declared.update(band_recalibration="each_window_prefix", median_target="first_daily_crossing_or_not_identified_within_horizon")
    declared.update(aft_uncertainty_method="stratified_block_bootstrap_t_logit_information_curve_union",
        singleton_stratum_policy="condition_fixed",aft_bread_policy="equilibrated_estimable_subspace")
    report["protocol"] = dict(config=declared, config_sha256=hashlib.sha256(
        json.dumps(declared, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    release.write_json(out / "simulation.json", report)
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "OUT", out)
    monkeypatch.setattr(release, "producer_hash", lambda: producer)
    monkeypatch.setattr(release, "producer_manifest", lambda: manifest, raising=False)
    return release, out, state


def test_released_state_preserves_simultaneous_grid_configuration(release_candidate):
    release, out, _ = release_candidate
    result = release.finalize()
    state = joblib.load(out / "groups/cox_test/state.joblib")
    assert state["band_method"] == "union_supremum_daily_grid"
    assert state["gaussian_replicates"] == 1999
    assert result["band_method"] == "union_supremum_daily_grid"
    assert state["coverage_claim"] == result["coverage_claim"] == "pointwise_survival_and_median"
    assert state["joint_coverage_supported"] is result["joint_coverage_supported"] is False
    assert result.get("config_sha256") == release.sha256(release.ROOT / "config/uncertainty.json")
    manifest = result.get("producer_manifest")
    assert manifest is not None
    assert result["producer_sha256"] == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def test_release_rejects_candidate_bound_to_a_different_point_model(release_candidate):
    release, out, state = release_candidate
    path = out / "groups/cox_test/influence.joblib"
    state["point_model_sha256"] = ["other"]
    joblib.dump(state, path)
    proof = path.with_suffix(".json")
    binding = json.loads(proof.read_text("utf-8"))
    binding["sha256"] = release.sha256(path)
    release.write_json(proof, binding)
    with pytest.raises(ValueError, match="point model"):
        release.finalize()


def test_release_requires_full_near_ridge_time_covariance(release_candidate):
    release, out, state = release_candidate
    path = out / "groups/cox_test/influence.joblib"
    del state["cov_log_baseline"]
    joblib.dump(state, path)
    proof = path.with_suffix(".json")
    binding = json.loads(proof.read_text("utf-8"))
    binding["sha256"] = release.sha256(path)
    release.write_json(proof, binding)
    with pytest.raises(ValueError, match="time covariance"):
        release.finalize()


def test_fractional_weight_draw_assembly_retains_every_coefficient_and_baseline(release_candidate):
    release, out, _ = release_candidate
    path = out / "inventory.json"
    index = json.loads(path.read_text("utf-8"))
    index["groups"][0]["near_ridge"] = False
    release.write_json(path, index)
    directory = out / "groups/cox_test"
    for replicate in range(199):
        draw = dict(coefficient=np.array([replicate + .1]), log_baseline=np.log(np.linspace(.1,.4,180)),
            producer_sha256=index["producer_sha256"], point_model_sha256=["point"],
            times=np.arange(1,181), kkt_scaled_max=1e-8)
        target = directory / f"draw_{replicate:04d}.joblib"
        joblib.dump(draw, target)
        release.write_json(target.with_suffix(".json"), dict(producer_sha256=index["producer_sha256"],
            point_model_sha256=["point"], sha256=release.sha256(target)))
    release.finalize()
    state = joblib.load(directory / "state.joblib")
    np.testing.assert_array_equal(state["coefficient_draws"], (np.arange(199) + .1)[:,None])
    np.testing.assert_array_equal(state["log_baseline_draws"], np.tile(np.log(np.linspace(.1,.4,180)), (199,1)))
    assert state["successful_replicates"] == state["replicates_required"] == 199
    assert state["kind"] == "cox_bootstrap" and state["gaussian_seed"] == 7


@pytest.mark.parametrize("missing", [None,"point_covariance_factor_tri","covariance_factor_tri",
    "null_basis","point_null_basis","point_information_projection"])
def test_aft_studentized_release_requires_all_draw_and_frozen_point_covariances(release_candidate,missing):
    release,out,_ = release_candidate
    path = out / "inventory.json"
    index = json.loads(path.read_text("utf-8"))
    group = index["groups"][0]
    group["near_ridge"] = False
    group["descriptor"]["family"] = "loglogistic_aft"
    group["point_models"][0]["family"] = "loglogistic_aft"
    release.write_json(path,index)
    directory = out / "groups/cox_test"
    triangular = np.eye(3)[np.tril_indices(3)]
    for replicate in range(199):
        draw = dict(coefficient=np.array([.2]),baseline=np.array([2.1,.3]),covariance_factor_tri=triangular,
            null_basis=np.empty((3,0)) if replicate%2 == 0 else np.eye(3)[:,-1:],
            producer_sha256=index["producer_sha256"],point_model_sha256=["point"],studentized=True,
            aft_uncertainty_method="stratified_block_bootstrap_t_logit_information_curve_union",times=np.arange(1,181),
            singleton_stratum_policy="condition_fixed",aft_bread_policy="equilibrated_estimable_subspace")
        if replicate%2:
            draw["covariance_factor_tri"] = triangular.copy()
            draw["covariance_factor_tri"][-1] = 0.
        if replicate == 0:
            draw.update(point_theta=np.array([2.,.3,.2]),point_covariance_factor_tri=triangular*.5,
                point_null_basis=np.empty((3,0)),point_information_projection=np.eye(3))
        if missing and replicate == 0:
            del draw[missing]
        target = directory / f"draw_{replicate:04d}.joblib"
        joblib.dump(draw,target)
        release.write_json(target.with_suffix(".json"),dict(producer_sha256=index["producer_sha256"],
            point_model_sha256=["point"],sha256=release.sha256(target)))
    if missing:
        with pytest.raises(ValueError,match="AFT.*(covariance|factor|projection|basis)"):
            release.finalize()
        return
    release.finalize()
    state = joblib.load(directory / "state.joblib")
    assert state["kind"] == "aft" and state["studentized"] is True
    assert state["covariance_factor_tri_draws"].shape == (199,6)
    assert len(state["null_bases_draws"]) == 199 and state["null_bases_draws"][1].shape == (3,1)
    np.testing.assert_array_equal(state["point_theta"],[2.,.3,.2])
    np.testing.assert_array_equal(state["point_covariance_factor_tri"],triangular*.5)
    assert state["point_null_basis"].shape == (3,0)
    np.testing.assert_array_equal(state["point_information_projection"],np.eye(3))
    assert state["aft_uncertainty_method"] == "stratified_block_bootstrap_t_logit_information_curve_union"


def test_release_rejects_missing_scientific_source_bindings(release_candidate):
    release, out, _ = release_candidate
    path = out / "simulation.json"
    report = json.loads(path.read_text("utf-8"))
    report["source_sha256"] = {}
    release.write_json(path, report)
    with pytest.raises(ValueError, match="source bindings"):
        release.finalize()


@pytest.mark.parametrize("field,value", [("band_method","pointwise"), ("replicates",198),
    ("gaussian_replicates",1998), ("confidence_level",.9), ("windows",[30,60,90]),
    ("band_recalibration","single_longest_window"), ("median_target","continuous_unbounded_median"),
    ("censoring_law","administrative_only"), ("random_censor_upper_days",180.),
    ("aft_uncertainty_method","fractional_weight_percentile"),
    ("singleton_stratum_policy","reject"),("aft_bread_policy","unscaled_eigen_truncation")])
def test_release_rejects_incompatible_declared_protocol(release_candidate, field, value):
    release, out, _ = release_candidate
    path = out / "simulation.json"
    report = json.loads(path.read_text("utf-8"))
    declared = report["protocol"]["config"]
    declared[field] = value
    report["protocol"]["config_sha256"] = hashlib.sha256(json.dumps(declared,
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    release.write_json(path, report)
    with pytest.raises(ValueError, match="protocol"):
        release.finalize()


def test_release_accepts_wrapped_protocol_and_normalizes_historical_source_paths(release_candidate):
    release, out, _ = release_candidate
    path = out / "simulation.json"
    report = json.loads(path.read_text("utf-8"))
    declared = {"base_configuration":report["protocol"]["config"], "datasets_per_scenario":100}
    report["protocol"] = dict(config=declared, config_sha256=hashlib.sha256(
        json.dumps(declared, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    report["source_sha256"] = {key.replace("/", "\\"):value for key,value in report["source_sha256"].items()}
    release.write_json(path, report)
    assert release.finalize()["expected_models"] == 1


def test_source_change_or_missing_method_prevents_final_interval_assembly():
    from court_survival.uncertainty.release import assess
    result = assess({"source_unchanged":False,"results":[]})
    assert not result["eligible"]
    assert result["reasons"]


@pytest.mark.parametrize("field,value", [("block_days",30),("band_construction","other"),("minimum_court_blocks",3)])
def test_operating_checks_bind_actual_resampling_construction(release_candidate,field,value):
    release,out,_=release_candidate
    report=json.loads((out/'simulation.json').read_text(encoding='utf-8'))
    config=json.loads((release.ROOT/'config/uncertainty.json').read_text(encoding='utf-8'))
    config[field]=value
    with pytest.raises(ValueError,match='specification'):
        release.verify_operating_bindings(report,config)

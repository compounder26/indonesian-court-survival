"""Fail-closed assembly of an all-model, conditional research-interval release.

Operating checks are deliberately labelled limited synthetic checks. They do
not establish population or prospective coverage for arbitrary user profiles.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np

from ..runtime import ROOT, sha256
from .runner import OUT, producer_hash, producer_manifest, write_json
from .producer import assemble_aft_draws

DEFAULT_METHODS = ("cox_influence", "cox_elastic_frw", "cox_lasso_frw", "aft", "km", "forest")
POINTWISE_METHODS = (*DEFAULT_METHODS,"aft_unpenalized")
SCALAR_WINDOWS = (30,60,90,180)
SCALAR_CLAIM = "pointwise_survival_and_median"
REQUIRED_SOURCES = tuple(f"uncertainty/{name}.py" for name in
    ("bands", "inference", "cox", "cox_weighted", "aft", "km", "resampling", "forest", "producer", "simulation")) + (
    "pooled/cox.py", "parametric/models.py", "parametric/distributions.py")


def assess(report, required_methods=DEFAULT_METHODS):
    """Screen, rather than prove, compatibility with nominal model-based95%.

    Rules are set after the small diagnostic pilot and before inspecting the
    extended trials. This is post-examination supplementary scientific work.
    """
    # Additional references may be required, but config cannot remove checks
    # for a backend that is actually deployed.
    required_methods = tuple(dict.fromkeys((*DEFAULT_METHODS, *required_methods)))
    reasons = []
    if not report.get("source_unchanged"):
        reasons.append("Scientific source changed during the operating checks")
    controls = report.get("negative_controls", [])
    if not controls or any(c.get("available", True) for c in controls):
        reasons.append("Sparse-domain negative controls did not remain unavailable")
    rows = {}
    for row in report.get("results", []):
        key = (row.get("scenario"), row.get("method"), row.get("profile"))
        if key in rows:
            reasons.append("Duplicate operating-check scenario/method/profile")
        rows[key] = row
    for scenario in ("independent", "shared_week"):
        for method in required_methods:
            profiles = ("pooled_reference",) if method == "km" else ("reference", "zero_effect_court_contrast")
            for profile in profiles:
                row = rows.get((scenario, method, profile), {})
                label = f"{scenario}/{method}/{profile}"
                if (row.get("completed_datasets", 0) < 100 or row.get("completed_datasets") != row.get("attempted_datasets")
                        or row.get("failed_replicate_count", 0) or row.get("failures")):
                    reasons.append(f"Incomplete or failed operating checks: {label}")
                    continue
                for target in ("survival_coverage", "median_coverage", "whole_curve_coverage"):
                    coverage = row.get(target, {})
                    upper = coverage.get("upper")
                    if (coverage.get("n") != row["completed_datasets"] or upper is None
                            or not np.isfinite(upper) or upper < .95 or upper > 1):
                        reasons.append(f"Detectable undercoverage or missing trials: {label}/{target}")
    return {"eligible": not reasons, "reasons": reasons,
            "scope": "Limited synthetic operating checks, not proof of95% population coverage or prospective calibration",
            "scientific_status": "exploratory_model_based_conditional_intervals"}


def _compatible_scalar_coverage(value, n):
    """Check counts and their ordinary95% Wilson upper compatibility screen."""
    if not isinstance(value, dict) or value.get("n") != n:
        return False
    covered = value.get("covered")
    if type(covered) is not int or not 0 <= covered <= n:
        return False
    if n == 0:
        return all(value.get(key) is None for key in ("estimate","lower","upper"))
    try:
        estimate, lower, upper = (float(value[key]) for key in ("estimate","lower","upper"))
    except (KeyError, ValueError, TypeError):
        return False
    z, rate = NormalDist().inv_cdf(.975), covered/n
    denominator = 1+z*z/n
    center = (rate+z*z/(2*n))/denominator
    half = z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denominator
    expected_lower, expected_upper = max(0.,center-half), min(1.,center+half)
    return bool(np.isfinite([estimate,lower,upper]).all() and abs(estimate-rate) <= 1e-12
        and abs(lower-expected_lower) <= 1e-10 and abs(upper-expected_upper) <= 1e-10 and upper >= .95)


def assess_pointwise(report, required_methods=POINTWISE_METHODS):
    """Screen each displayed-day probability and coarsened median separately.

    This post-examination claim amendment never promotes the failed joint
    curve claim. Correlated days, windows and profiles remain separate rows.
    """
    required_methods = tuple(dict.fromkeys((*POINTWISE_METHODS, *required_methods)))
    reasons, rows = [], {}
    if report.get("source_unchanged") is not True:
        reasons.append("Scientific source changed during the scalar operating checks")
    controls = report.get("negative_controls", [])
    if not controls or any(control.get("available") is not False for control in controls):
        reasons.append("Sparse-domain negative controls did not remain unavailable")
    for row in report.get("results", []):
        key = tuple(row.get(name) for name in ("scenario","method","profile","window"))
        if key in rows:
            reasons.append("Duplicate scalar operating-check scenario/method/profile/window")
        rows[key] = row
    for scenario in ("independent","shared_week"):
        for method in required_methods:
            profiles = ("pooled_reference",) if method == "km" else ("reference","zero_effect_court_contrast")
            for profile in profiles:
                for window in SCALAR_WINDOWS:
                    row = rows.get((scenario,method,profile,window), {})
                    label = f"{scenario}/{method}/{profile}/{window}"
                    n = row.get("completed_datasets")
                    if (type(n) is not int or n < 100 or n != row.get("attempted_datasets")
                            or row.get("failed_replicate_count") != 0 or row.get("failures") != []):
                        reasons.append(f"Incomplete or failed scalar operating checks: {label}")
                        continue
                    if type(row.get("fully_vacuous_dataset_count")) is not int or row["fully_vacuous_dataset_count"] != 0:
                        reasons.append(f"Fully uninformative regular MC profiles or missing informativeness evidence: {label}")
                    pointwise = row.get("pointwise_coverage", {})
                    valid_grid = (pointwise.get("n") == n
                        and pointwise.get("times") == list(range(1,window+1))
                        and all(isinstance(pointwise.get(key), list) and len(pointwise[key]) == window
                                for key in ("covered","estimate","lower","upper")))
                    if not valid_grid:
                        reasons.append(f"Missing contiguous daily coverage grid: {label}")
                    else:
                        for day in range(window):
                            daily = dict(n=n, **{key:pointwise[key][day] for key in ("covered","estimate","lower","upper")})
                            if not _compatible_scalar_coverage(daily,n):
                                reasons.append(f"Detectable marginal undercoverage or invalid counts: {label}/day{day+1}")
                        if row.get("endpoint_probability_coverage", {}).get("covered") != pointwise["covered"][-1]:
                            reasons.append(f"Endpoint probability counts disagree with the daily grid: {label}")
                    for target in ("endpoint_probability_coverage","median_coverage"):
                        if not _compatible_scalar_coverage(row.get(target),n):
                            reasons.append(f"Detectable scalar undercoverage or invalid counts: {label}/{target}")
                    finite, beyond = row.get("finite_median_truth_count"), row.get("beyond_window_median_truth_count")
                    if (type(finite) is not int or type(beyond) is not int or min(finite,beyond) < 0 or finite+beyond != n):
                        reasons.append(f"Invalid finite/beyond-window median truth counts: {label}")
                    else:
                        parts = (row.get("finite_median_coverage"),row.get("beyond_window_median_coverage"))
                        if not all(_compatible_scalar_coverage(part,count) for part,count in zip(parts,(finite,beyond))):
                            reasons.append(f"Detectable coarsened-median undercoverage or invalid subgroup counts: {label}")
                        elif sum(part["covered"] for part in parts) != row.get("median_coverage",{}).get("covered"):
                            reasons.append(f"Coarsened-median coverage parts do not reconcile: {label}")
    return {"eligible":not reasons, "reasons":reasons, "coverage_claim":SCALAR_CLAIM,
        "joint_coverage_supported":False,
        "scope":"Limited synthetic checks of each daily survival probability and coarsened median; not joint95% curve coverage, population proof or prospective calibration",
        "scientific_status":"exploratory_model_based_conditional_pointwise_and_median_intervals"}


def verify_operating_bindings(report, config):
    """Require a hash-bound matching protocol and every scientific dependency."""
    protocol = report.get("protocol", {})
    declared = protocol.get("config")
    if not isinstance(declared, dict):
        raise ValueError("Operating-check protocol is missing")
    digest = hashlib.sha256(json.dumps(declared, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if protocol.get("config_sha256") != digest:
        raise ValueError("Operating-check protocol hash changed")
    base = declared.get("base_configuration", declared)
    if not isinstance(base, dict):
        raise ValueError("Operating-check protocol has no base configuration")
    production = config.get("production_replicates")
    replicates = base.get("replicates")
    if (type(production) is not int or production < 199 or type(replicates) is not int
            or replicates < production
            or base.get("band_method") != config.get("band_method")
            or base.get("band_method") != "union_supremum_daily_grid"
            or base.get("release_claim") != config.get("release_claim")
            or base.get("release_claim") != SCALAR_CLAIM
            or base.get("windows") != list(SCALAR_WINDOWS) or config.get("windows") != list(SCALAR_WINDOWS)
            or base.get("times") != list(range(1,max(SCALAR_WINDOWS)+1))
            or base.get("gaussian_replicates") != config.get("gaussian_replicates")
            or base.get("gaussian_replicates") != 1999
            or base.get("confidence_level") != config.get("confidence_level")
            or base.get("confidence_level") != .95
            or base.get("block_days") != config.get("block_days")
            or base.get("min_blocks") != config.get("minimum_court_blocks")
            or base.get("band_construction") != config.get("band_construction")
            or base.get("band_construction") != "union_standardized_and_probability_supremum"
            or base.get("band_recalibration") != "each_window_prefix"
            or base.get("median_target") != "first_daily_crossing_or_not_identified_within_horizon"
            or base.get("aft_uncertainty_method") != config.get("aft_uncertainty_method")
            or base.get("aft_uncertainty_method") != "stratified_block_bootstrap_t_logit_information_curve_union"
            or base.get("singleton_stratum_policy") != config.get("singleton_stratum_policy")
            or base.get("singleton_stratum_policy") != "condition_fixed"
            or base.get("aft_bread_policy") != config.get("aft_bread_policy")
            or base.get("aft_bread_policy") != "equilibrated_estimable_subspace"
            or base.get("interval_quantile_method") != "weibull_type6"
            or config.get("bootstrap_quantile") != "weibull"):
        raise ValueError("Operating-check protocol does not match the production interval specification")
    design = config.get("validation_design", {})
    design_keys = ("censoring_law","administrative_cutoff_days","random_censor_lower_days",
                   "random_censor_upper_days","baseline_scale")
    if (design.get("censoring_law") != "minimum_of_administrative_and_independent_uniform"
            or any(key not in design or base.get(key) != design[key] for key in design_keys)):
        raise ValueError("Operating-check protocol does not match the scalar validation design specification")
    sources = report.get("source_sha256", {})
    if not isinstance(sources, dict):
        raise ValueError("Operating-check scientific source bindings are missing")
    normalized = {relative.replace("\\", "/"): digest for relative, digest in sources.items()}
    if len(normalized) != len(sources) or not set(REQUIRED_SOURCES).issubset(normalized):
        raise ValueError("Operating-check scientific source bindings are incomplete or ambiguous")
    code = (ROOT / "code/court_survival").resolve()
    for relative, digest in normalized.items():
        path = (code / relative).resolve()
        if not path.is_relative_to(code) or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Operating-check source changed: {relative}")


def finalize():
    config = json.loads((ROOT / "config/uncertainty.json").read_text("utf-8"))
    if config.get("band_method") != "union_supremum_daily_grid" or config.get("release_claim") != SCALAR_CLAIM:
        raise ValueError("The release requires the explicitly amended pointwise probability and median claim")
    index = json.loads((OUT / "inventory.json").read_text("utf-8"))
    report = json.loads((OUT / "simulation.json").read_text("utf-8"))
    required = config.get("validation_methods", DEFAULT_METHODS)
    assessment = assess_pointwise(report, required)
    if not assessment["eligible"]:
        raise ValueError("Uncertainty operating checks did not pass: " + "; ".join(assessment["reasons"]))
    verify_operating_bindings(report, config)
    manifest = producer_manifest()
    manifest_digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if (index["producer_sha256"] != producer_hash() or index["producer_sha256"] != manifest_digest
            or index["config_sha256"] != sha256(ROOT / "config/uncertainty.json")):
        raise ValueError("Fitting producer/specification changed after indexing")
    group_artifacts, completed = {}, 0
    for group in index["groups"]:
        directory = OUT / "groups" / group["id"]
        hashes = [m["sha256"] for m in group["point_models"]]
        files = []
        if group["near_ridge"]:
            path = directory / "influence.joblib"
            proof = json.loads(path.with_suffix(".json").read_text("utf-8"))
            if (proof["producer_sha256"] != index["producer_sha256"] or sha256(path) != proof["sha256"]
                    or set(proof.get("point_model_sha256", [])) != set(hashes)):
                raise ValueError("Near-ridge inference state changed")
            state = joblib.load(path)
            if (set(state.get("point_model_sha256", [])) != set(hashes)
                    or state.get("producer_sha256") != index["producer_sha256"]):
                raise ValueError("Near-ridge inference does not bind the indexed point model")
            covariance = np.asarray(state.get("cov_log_baseline"), float)
            width = max(config["windows"])
            if covariance.shape != (width, width) or not np.isfinite(covariance).all():
                raise ValueError("Near-ridge simultaneous inference requires full baseline time covariance")
        else:
            records = []
            for draw in range(config["production_replicates"]):
                path = directory / f"draw_{draw:04d}.joblib"
                proof = json.loads(path.with_suffix(".json").read_text("utf-8"))
                if (proof["producer_sha256"] != index["producer_sha256"] or sha256(path) != proof["sha256"]
                        or set(proof.get("point_model_sha256", [])) != set(hashes)):
                    raise ValueError("A bootstrap draw changed or has a stale producer")
                files.append({"path": path.relative_to(ROOT).as_posix(), "sha256": proof["sha256"]})
                if group["descriptor"]["family"] != "rsf":
                    record = joblib.load(path)
                    if (set(record.get("point_model_sha256", [])) != set(hashes)
                            or record.get("producer_sha256") != index["producer_sha256"]):
                        raise ValueError("A bootstrap draw does not bind the indexed point model")
                    records.append(record)
            family = group["descriptor"]["family"]
            state = {"kind": {"cox":"cox_bootstrap", "rsf":"forest", "km":"km", "loglogistic_aft":"aft"}[family],
                     "times": np.arange(1,max(config["windows"])+1),
                     "successful_replicates": len(files), "replicates_required": config["production_replicates"],
                     "method": "Within-court filing-period fractional-weight refits"}
            if family == "rsf":
                state["forest_shards"] = files
            elif family == "km":
                state["survival_draws"] = np.stack([r["survival"] for r in records])
                files = []
            else:
                if family == "loglogistic_aft":
                    state.update(assemble_aft_draws(records,config,replicates_required=config["production_replicates"]))
                else:
                    state["coefficient_draws"] = np.stack([r["coefficient"] for r in records])
                    state["log_baseline_draws"] = np.stack([r["log_baseline"] for r in records])
                files = []
        state.update(validated=True, approximate=True, confidence_level=config["confidence_level"],
            conditioning=config["conditioning"], point_model_sha256=hashes,
            producer_sha256=index["producer_sha256"], validation_scope=assessment["scope"],
            band_method=config["band_method"], gaussian_replicates=config["gaussian_replicates"],
            gaussian_seed=config["seed"], coverage_claim=SCALAR_CLAIM, joint_coverage_supported=False)
        path = directory / "state.joblib"
        temporary = path.with_suffix(".joblib.tmp")
        joblib.dump(state, temporary, compress=3)
        temporary.replace(path)
        receipt = {"status":"validated", "scientific_status":assessment["scientific_status"],
            "point_model_sha256":hashes, "producer_sha256":index["producer_sha256"],
            "state_sha256":sha256(path), "operating_checks_sha256":sha256(OUT/"simulation.json"),
            "validation_scope":assessment["scope"], "source_config_sha256":index["config_sha256"]}
        receipt.update(coverage_claim=SCALAR_CLAIM, joint_coverage_supported=False)
        proof = directory / "receipt.json"
        write_json(proof, receipt)
        group_artifacts[group["id"]] = {"path":path.relative_to(ROOT).as_posix(), "sha256":sha256(path),
            "receipt_path":proof.relative_to(ROOT).as_posix(), "receipt_sha256":sha256(proof), "files":files}
        completed += len(group["point_models"])
    if completed != index["expected_models"]:
        raise ValueError("The interval release is incomplete")
    models = [dict(family=m["family"], checkpoint=m["checkpoint"], window=m["window"], point_sha256=m["sha256"],
        uncertainty=group_artifacts[g["id"]]) for g in index["groups"] for m in g["point_models"]]
    release = {"status":"validated", "release_validation":True, "expected_models":completed,
        "confidence_level":config["confidence_level"], "court_support":index["court_support"],
        "band_method":config["band_method"], "gaussian_replicates":config["gaussian_replicates"],
        "aft_uncertainty_method":config["aft_uncertainty_method"],
        "singleton_stratum_policy":config["singleton_stratum_policy"], "aft_bread_policy":config["aft_bread_policy"],
        "producer_sha256":index["producer_sha256"], "producer_manifest":manifest,
        "config_sha256":index["config_sha256"], "models":models,
        "coverage_claim":SCALAR_CLAIM, "joint_coverage_supported":False,
        "scientific_status":assessment["scientific_status"], "validation_scope":assessment["scope"],
        "operating_checks_path":(OUT/"simulation.json").relative_to(ROOT).as_posix(),
        "operating_checks_sha256":sha256(OUT/"simulation.json")}
    write_json(OUT / "release.json", release)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = finalize()
    print(json.dumps({"interval_models":result["expected_models"], "scientific_status":result["scientific_status"]}))

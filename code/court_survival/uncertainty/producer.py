"""Offline-only source verification, exact fit grouping and native refit draws."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..runtime import sha256
from .resampling import block_weights, _blocks


def block_sample(frame, replicate, seed=20261106, block_days=7):
    """Literal bootstrap of complete filing blocks within each named court.

    Native Cox uses literal rows; studentized AFT uses their row multiplicities.
    The number of blocks per court is fixed; unequal block sizes can change N.
    """
    _, strata, blocks = _blocks(frame, block_days)
    answer = []
    for court in np.unique(strata):
        rows = np.flatnonzero(strata == court)
        unique = sorted({blocks[i] for i in rows})
        encoded = json.dumps([int(seed), int(replicate), *unique[0][:2]], separators=(",", ":"))
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(encoded.encode()).digest()[:8], "big"))
        lookup = {key: [i for i in rows if blocks[i] == key] for key in unique}
        for index in rng.integers(0, len(unique), size=len(unique)):
            answer.extend(lookup[unique[index]])
    return np.asarray(answer, int)


def _factor_tri(value, dimension):
    factor = np.asarray(value,dtype=np.float64)
    if (factor.shape != (dimension,dimension) or not np.isfinite(factor).all()
            or np.any(factor[np.triu_indices(dimension,1)] != 0)):
        raise ValueError("Invalid AFT lower-triangular covariance factor")
    return factor[np.tril_indices(dimension)].copy()


def _null_basis(value, dimension):
    basis = np.asarray(value,dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != dimension or basis.shape[1] > dimension or not np.isfinite(basis).all():
        raise ValueError("Invalid AFT structural null basis")
    return basis.copy()


def assemble_aft_draws(records, config, *, replicates_required):
    """One validated factor/null/info schema for release and synthetic checks."""
    if type(replicates_required) is not int or replicates_required < 2 or len(records) != replicates_required:
        raise ValueError("AFT requires every planned studentized draw")
    try:
        coefficients = np.asarray(np.stack([r["coefficient"] for r in records]),dtype=np.float64)
        baselines = np.asarray(np.stack([r["baseline"] for r in records]),dtype=np.float64)
        factors = np.asarray(np.stack([r["covariance_factor_tri"] for r in records]),dtype=np.float64)
        point_factor = np.asarray(records[0]["point_covariance_factor_tri"],dtype=np.float64)
        point_theta = np.asarray(records[0]["point_theta"],dtype=np.float64)
        null_bases = [np.asarray(r["null_basis"],dtype=np.float64) for r in records]
        point_null = np.asarray(records[0]["point_null_basis"],dtype=np.float64)
        point_information = np.asarray(records[0]["point_information_projection"],dtype=np.float64)
    except (KeyError,ValueError,TypeError) as exc:
        raise ValueError("AFT studentized factor/basis/projection state is missing or inconsistent") from exc
    if coefficients.ndim != 2:
        raise ValueError("AFT studentized coefficient draws are not aligned")
    dimension = 2+coefficients.shape[1]
    width = dimension*(dimension+1)//2
    policies = ("aft_uncertainty_method","singleton_stratum_policy","aft_bread_policy")
    expected = ("stratified_block_bootstrap_t_logit_information_curve_union","condition_fixed","equilibrated_estimable_subspace")
    if (factors.shape != (replicates_required,width) or point_factor.shape != (width,)
            or point_theta.shape != (dimension,) or baselines.shape != (replicates_required,2)
            or not all(np.isfinite(value).all() for value in (coefficients,baselines,factors,point_factor,point_theta,point_information))
            or point_information.ndim != 2 or point_information.shape[1] != dimension or point_information.shape[0] > dimension
            or any(basis.ndim != 2 or basis.shape[0] != dimension or basis.shape[1] > dimension
                   or not np.isfinite(basis).all() for basis in [point_null,*null_bases])
            or tuple(config.get(key) for key in policies) != expected
            or any(r.get("studentized") is not True or any(r.get(key) != config[key] for key in policies) for r in records)):
        raise ValueError("AFT studentized factor/basis/projection state is invalid or has a stale policy")
    return dict(kind="aft",studentized=True,coefficient_draws=coefficients,baseline_draws=baselines,
        covariance_factor_tri_draws=factors,null_bases_draws=null_bases,point_covariance_factor_tri=point_factor,
        point_theta=point_theta,point_null_basis=point_null,point_information_projection=point_information,
        successful_replicates=len(records),replicates_required=replicates_required,
        method="Stratified whole-block bootstrap-t with information-Wald and survival-curve envelope",**dict(zip(policies,expected)))


def fit_draw(family, fit, x, frame, times, replicate, config):
    if family not in {"cox", "rsf", "loglogistic_aft", "km"}:
        raise ValueError("Unknown uncertainty model family")
    seed, days = config["seed"], config["block_days"]
    if family == "cox":
        from ..pooled.cox import fit_cox_path
        index = block_sample(frame, replicate, seed, days)
        native = fit_cox_path(x[index], frame.event.to_numpy(bool)[index],
            frame.residual_days.to_numpy(float)[index], [fit["alpha"]], l1_ratio=fit["l1_ratio"])[0]
        # Native Coxnet centers the design. A zero-raw-profile query exports the
        # matching baseline, so arbitrary encoded X needs no hidden offset.
        estimator = native["estimator"]
        function = estimator.predict_cumulative_hazard_function(np.zeros((1, x.shape[1])), alpha=fit["alpha"])[0]
        hazard = np.where(times < function.x[0], 0., function(np.maximum(times, function.x[0])))
        with np.errstate(divide="ignore"):
            baseline = np.log(hazard)
        return {"coefficient": native["coefficients"], "log_baseline": baseline}
    if family == "loglogistic_aft":
        from .aft import fit_one, cluster_covariance
        method = "stratified_block_bootstrap_t_logit_information_curve_union"
        if (config.get("aft_uncertainty_method") != method
                or config.get("singleton_stratum_policy") != "condition_fixed"
                or config.get("aft_bread_policy") != "equilibrated_estimable_subspace"):
            raise ValueError("Unsupported or missing AFT uncertainty/estimability policy")
        index = block_sample(frame,replicate,seed,days)
        counts = np.bincount(index,minlength=len(frame))
        keep = counts > 0
        result = fit_one(fit,x[keep],frame.residual_days.to_numpy()[keep],frame.event.to_numpy()[keep],counts[keep])
        refit = dict(fit,**result)
        covariance = cluster_covariance(refit,x,frame,weights=counts,block_days=days,singleton_policy="condition_fixed")
        dimension = 2+len(result["coefficients"])
        state = dict(coefficient=result["coefficients"],baseline=result["baseline"],max_gradient=result["max_gradient"],
            covariance_factor_tri=_factor_tri(covariance["covariance_factor"],dimension),
            null_basis=_null_basis(covariance["null_basis"],dimension),
            covariance_diagnostics=covariance["diagnostics"],studentized=True,aft_uncertainty_method=method,
            singleton_stratum_policy="condition_fixed",aft_bread_policy="equilibrated_estimable_subspace")
        if replicate == 0:
            point = cluster_covariance(fit,x,frame,weights=np.ones(len(frame),dtype=int),block_days=days,
                singleton_policy="condition_fixed")
            projection = np.asarray(point["information_projection"],dtype=np.float64)
            if (projection.ndim != 2 or projection.shape[1] != dimension or projection.shape[0] > dimension
                    or not np.isfinite(projection).all()):
                raise ValueError("Invalid AFT point information projection")
            state.update(point_theta=np.r_[fit["baseline"],fit["coefficients"]].astype(np.float64),
                point_covariance_factor_tri=_factor_tri(point["covariance_factor"],dimension),
                point_null_basis=_null_basis(point["null_basis"],dimension),
                point_information_projection=projection.copy(),
                point_covariance_diagnostics=point["diagnostics"])
        return state
    weights = block_weights(frame, replicate, seed, days)
    if family == "km":
        from .km import weighted_curve
        return {"survival": weighted_curve(frame.event, frame.residual_days, weights, times)}
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
    from scipy import sparse
    from .forest import pack_forest
    params = dict(fit["parameters"] if "parameters" in fit else fit["estimator"].get_params())
    params.update(n_jobs=1, warm_start=False)
    if fit.get("computational_zero_column"):
        x = sparse.csr_matrix((len(frame), 1))
    estimator = RandomSurvivalForest(**params).fit(x, Surv.from_arrays(frame.event.to_numpy(bool),
        frame.residual_days.to_numpy(float)), sample_weight=weights)
    return {"forest": pack_forest(estimator, times)}


def load_context(root, descriptor):
    """Only existing, hash-bound prepared data; never collect or rebuild data."""
    root = Path(root).resolve()
    def source(relative):
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Uncertainty source leaves the study")
        return path
    path = source(descriptor["path"])
    if sha256(path) != descriptor["sha256"] or sha256(source(descriptor["receipt_path"])) != descriptor["receipt_sha256"]:
        raise ValueError("Point model or receipt changed")
    day, arm = descriptor["checkpoint"], descriptor["arm"]
    data = source(f".cache/expanded-pooled/complete_case_{day}.parquet")
    receipt = json.loads(source(f".cache/expanded-pooled/encoded_complete_case_{day}_{arm}/receipt.json").read_text("utf-8"))
    if sha256(data) != receipt["source"]["input"]:
        raise ValueError("Prepared retained-cohort input changed")
    bundle = joblib.load(path)
    encoder = bundle.get("encoder")
    fields = list(dict.fromkeys(["case_id", "court_type", "court_name", "registration_date", "event", "residual_days"]
                               + (encoder.fields_ if encoder is not None else [])))
    frame = pd.read_parquet(data, columns=fields, filters=[("partition", "in", ["train", "tune"])])
    frame = frame.sort_values("case_id", kind="stable").reset_index(drop=True)
    if frame.case_id.duplicated().any() or frame.event.isna().any() or not frame.residual_days.gt(0).all():
        raise ValueError("Invalid development filing identities or outcomes")
    fit = bundle["models"][descriptor["window"]] if descriptor["family"] == "loglogistic_aft" else bundle["fit"]
    x = encoder.transform(frame) if encoder is not None else None
    return bundle, fit, x, frame, receipt["source"]["input"]


def fingerprint(bundle, descriptor, source_hash):
    """Match actual fitted state as well as cohort, encoding and settings."""
    digest = hashlib.sha256()
    digest.update(json.dumps([descriptor["family"], descriptor["checkpoint"], source_hash,
                             joblib.hash(bundle.get("encoder"))]).encode())
    def array(value):
        value = np.ascontiguousarray(value)
        if value.dtype.names:
            # sklearn's node records include unused padding bytes. Hash every
            # actual field; padding is not a fitted parameter or prediction.
            for name in value.dtype.names:
                digest.update(name.encode())
                array(value[name])
            return
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(memoryview(value).cast("B"))
    family = descriptor["family"]
    fit = bundle["models"][descriptor["window"]] if family == "loglogistic_aft" else bundle["fit"]
    if family == "km":
        array(fit["times"]); array(fit["survival"])
    elif family == "loglogistic_aft":
        digest.update(str(fit["alpha"]).encode()); array(fit["baseline"]); array(fit["coefficients"])
    elif family == "cox":
        array(fit["coefficients"])
        digest.update(json.dumps([fit["alpha"], fit["l1_ratio"]]).encode())
        estimator = fit["estimator"]
        array(estimator.predict_cumulative_hazard_function(np.zeros((1, len(fit["coefficients"]))),
                                                        alpha=fit["alpha"])[0].y)
        array(estimator.unique_times_)
    else:
        estimator = fit["estimator"]
        settings = {k: v for k, v in estimator.get_params().items() if k not in {"n_jobs", "verbose", "warm_start"}}
        digest.update(json.dumps(settings, sort_keys=True).encode())
        array(estimator.unique_times_)
        for tree in estimator.estimators_:
            state = tree.tree_.__getstate__()
            array(state["nodes"]); array(state["values"])
    return digest.hexdigest()

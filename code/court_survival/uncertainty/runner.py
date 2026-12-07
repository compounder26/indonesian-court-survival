"""Resumable supplementary fitting; no primary refits or test-set evaluation.

Run from the study: python -m court_survival.uncertainty.runner --inventory PATH
Default execution is the bounded pilot. Production requires --production and
still produces candidate state until a matching scientific validation exists.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import psutil

from ..runtime import ROOT, sha256
from .producer import fingerprint, fit_draw, load_context
from .resampling import block_summary, block_weights

OUT = ROOT / "outputs/expanded_pooled/uncertainty"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def producer_manifest():
    """Return the complete source/version payload behind the producer digest."""
    files = list(Path(__file__).parent.glob("*.py")) + [ROOT / "config/uncertainty.json"]
    files += [ROOT / "code/court_survival" / relative for relative in
        ("runtime.py", "pooled/encoding.py", "pooled/diagnostics.py", "pooled/training.py",
         "pooled/cox.py", "parametric/models.py", "parametric/distributions.py")]
    versions = {name: importlib.metadata.version(name) for name in
        ("numpy", "scipy", "pandas", "scikit-learn", "scikit-survival", "joblib")}
    return {"files": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(files))}, "versions": versions}


def producer_hash():
    return hashlib.sha256(json.dumps(producer_manifest(), sort_keys=True).encode()).hexdigest()


def verify_input_pin(data, checkpoint, digest):
    relative = f".cache/expanded-pooled/complete_case_{checkpoint}.parquet"
    expected = data.get("source_sha256", {}).get(relative)
    if expected is None:
        raise ValueError("The model inventory has no independently frozen input pin")
    if digest != expected:
        raise ValueError("Prepared data differ from the model inventory's frozen input")
    return expected


def index_inventory(inventory, config):
    """One group per truly identical fitted predictor and development input."""
    payload = Path(inventory).read_bytes()
    data = json.loads(payload)
    inventory_hash = hashlib.sha256(payload).hexdigest()
    for name, expected in data["numerical_versions"].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"Point-model numerical version mismatch: {name}")
    for relative, digest in data["runtime_sha256"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f"Point-runtime source changed: {relative}")
    groups, support = {}, {}
    for descriptor in data["models"]:
        bundle, fit, x, frame, source_hash = load_context(ROOT, descriptor)
        verify_input_pin(data, descriptor["checkpoint"], source_hash)
        key = fingerprint(bundle, descriptor, source_hash)
        group_id = f"{descriptor['family']}_s{descriptor['checkpoint']}_{key[:12]}"
        if group_id not in groups:
            smooth = descriptor["family"] == "cox" and fit["l1_ratio"] <= 1e-6
            groups[group_id] = {"id": group_id, "descriptor": descriptor, "point_models": [],
                "source_sha256": source_hash, "fit_fingerprint": key, "near_ridge": smooth,
                "development_n": len(frame), "encoded_columns": 0 if x is None else x.shape[1]}
        groups[group_id]["point_models"].append({k: descriptor[k] for k in ("sha256", "family", "checkpoint", "window")})
        day = str(descriptor["checkpoint"])
        if day not in support:
            summary = block_summary(frame, config["block_days"], config["minimum_court_blocks"])
            support[day] = {row["court_name"]: dict(row, available=row["available"] and row["n"] >= config["minimum_court_cases"],
                reason=row["reason"] if row["n"] >= config["minimum_court_cases"] else "insufficient_court_cases") for row in summary["courts"]}
        del bundle, fit, x, frame
        gc.collect()
    result = {"schema_version": 1, "status": "candidate", "producer_sha256": producer_hash(),
              "config_sha256": sha256(ROOT / "config/uncertainty.json"), "inventory_sha256": inventory_hash,
              "expected_models": len(data["models"]), "groups": list(groups.values()), "court_support": support}
    write_json(OUT / "inventory.json", result)
    return result


def _worker(group_id, draw, config):
    info = json.loads((OUT / "inventory.json").read_text("utf-8"))
    if info["producer_sha256"] != producer_hash():
        raise ValueError("Scientific producer changed; do not reuse an old uncertainty index")
    group = next(g for g in info["groups"] if g["id"] == group_id)
    descriptor = group["descriptor"]
    bundle, fit, x, frame, source_hash = load_context(ROOT, descriptor)
    if source_hash != group["source_sha256"]:
        raise ValueError("Development input changed since uncertainty indexing")
    if fingerprint(bundle, descriptor, source_hash) != group["fit_fingerprint"]:
        raise ValueError("Fitted point state changed since uncertainty indexing")
    times = np.arange(1, max(config["windows"]) + 1)
    directory = OUT / "groups" / group_id
    started = time.monotonic()
    if group["near_ridge"]:
        from .cox import prepare_influence
        state = prepare_influence(fit, x, frame, times, config["block_days"])
        state["kind"] = "cox_influence"
        output = directory / "influence.joblib"
    else:
        if descriptor["family"] == "cox":
            from .cox_weighted import fit_one
            weights = block_weights(frame, draw, config["seed"], config["block_days"])
            state = fit_one(fit, x, frame.residual_days, frame.event, weights, times)
        else:
            if descriptor["family"] == "rsf":
                # Do not retain the large original forest alongside its refit.
                fit = {"parameters": fit["estimator"].get_params(),
                       "computational_zero_column": fit.get("computational_zero_column", False)}
                del bundle
                gc.collect()
            state = fit_draw(descriptor["family"], fit, x, frame, times, draw, config)
            if descriptor["family"] == "loglogistic_aft" and (not state.get("studentized")
                    or any(state.get(key) != config.get(key) for key in
                        ("aft_uncertainty_method","singleton_stratum_policy","aft_bread_policy"))):
                raise ValueError("AFT draw does not match the configured studentized uncertainty method")
        output = directory / f"draw_{draw:04d}.joblib"
    state.update(validated=False, point_model_sha256=[m["sha256"] for m in group["point_models"]],
                 times=times, producer_sha256=info["producer_sha256"], confidence_level=config["confidence_level"],
                 conditioning=config["conditioning"], band_method=config["band_method"],
                 gaussian_replicates=config["gaussian_replicates"], gaussian_seed=config["seed"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".joblib.tmp")
    joblib.dump(state, temporary, compress=3)
    os.replace(temporary, output)
    write_json(output.with_suffix(".json"), {"status": "candidate", "replicate": draw,
        "seconds": time.monotonic() - started, "bytes": output.stat().st_size, "sha256": sha256(output),
        "producer_sha256": info["producer_sha256"], "point_model_sha256": state["point_model_sha256"]})


def job_reserve(group):
    """Admission headroom, with actual RSS enforced separately during execution.

    Substantial-L1 fits now keep their design sparse; the former dense native
    day-zero reservation is unnecessary. Native forests remain the largest
    per-worker reservation. These are operational estimates, not hard caps.
    """
    family = group["descriptor"]["family"]
    return int((3 if family == "rsf" else .5 if family == "km" else 2) * 2**30)


def select_admissible(pending, skipped_groups, headroom):
    """Choose the first job that fits, so a large job cannot block smaller ones."""
    return next((i for i, (group, _) in enumerate(pending)
                 if group["id"] not in skipped_groups and job_reserve(group) <= headroom), None)


def worker_limit(limits, workers=None):
    value = limits["cpu_threads"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("cpu_threads must be a positive integer")
    if workers is not None and (type(workers) is not int or not 1 <= workers <= 4):
        raise ValueError("workers must be an integer from 1 to 4")
    return min(value, 4, workers if workers is not None else 4)


def process_tree_rss():
    """Sample resident bytes of this controller and its live descendants."""
    controller = psutil.Process()
    processes, seen, total = [controller, *controller.children(recursive=True)], set(), 0
    for process in processes:
        if process.pid in seen:
            continue
        seen.add(process.pid)
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def positive_seconds(value):
    try:
        parsed = int(value)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("seconds must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("seconds must be a positive integer")
    return parsed


def run_jobs(index, config, *, production=False, seconds=None, workers=None):
    active = []
    try:
        return _run_jobs(index, config, active, production=production, seconds=seconds, workers=workers)
    finally:
        for task in active:
            if task["process"].poll() is None:
                task["process"].kill()
                task["process"].wait()
            task["log"].close()


def _run_jobs(index, config, active, *, production=False, seconds=None, workers=None):
    """Bound the whole process tree; preserve failed/unfinished work honestly."""
    limits = config["pilot_limits"]
    concurrency = worker_limit(limits, workers)
    seconds = limits["elapsed_seconds"] if seconds is None else seconds
    if type(seconds) is not int or seconds < 1:
        raise ValueError("seconds must be a positive integer")
    count = config["production_replicates"] if production else config["pilot_replicates"]
    selected = index["groups"] if production else [g for g in index["groups"]
        if g["descriptor"]["checkpoint"] in (0,60) or (g["descriptor"]["family"] == "cox" and not g["near_ridge"])]
    pending = [(g, d) for g in selected for d in ([0] if g["near_ridge"] else range(count))]
    results, skipped_groups = [], set()
    start = time.monotonic()
    peak_process_tree_rss = process_tree_rss()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "code"))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    memory_limit = limits["memory_gib"] * 2**30
    disk_limit = limits["additional_disk_gib"] * 2**30
    def disk_bytes():
        return sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    while pending or active:
        peak_process_tree_rss = max(peak_process_tree_rss, process_tree_rss())
        if time.monotonic()-start >= seconds or disk_bytes() > disk_limit:
            for task in active:
                task["process"].kill(); task["process"].wait(); task["log"].close()
                results.append({"group": task["group"]["id"], "replicate": task["draw"], "status": "stopped_at_resource_bound"})
            break
        used = 0
        for task in active:
            try:
                used += psutil.Process(task["process"].pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        if used > memory_limit:
            victim = active.pop()
            victim["process"].kill(); victim["process"].wait(); victim["log"].close()
            skipped_groups.add(victim["group"]["id"])
            results.append({"group": victim["group"]["id"], "replicate": victim["draw"], "status": "memory_limit"})
        for task in active[:]:
            process = task["process"]
            if process.poll() is None and time.monotonic()-task["start"] > 900:
                process.kill(); process.wait(); skipped_groups.add(task["group"]["id"])
            if process.poll() is not None:
                task["log"].close()
                results.append({"group": task["group"]["id"], "replicate": task["draw"],
                                "status": "candidate_complete" if process.returncode == 0 else "failed_or_timed_out"})
                active.remove(task)
        pending[:] = [(g, d) for g, d in pending if g["id"] not in skipped_groups]
        if pending and len(active) < concurrency:
            admission_limit = min(memory_limit, used + max(0, psutil.virtual_memory().available - 2 * 2**30))
            selected_index = select_admissible(pending, skipped_groups,
                admission_limit - sum(t["reserve"] for t in active))
            if selected_index is None:
                if not active:
                    group, draw = pending.pop(0)
                    results.append({"group": group["id"], "replicate": draw, "status": "insufficient_available_memory"})
                    skipped_groups.add(group["id"])
                time.sleep(.2)
                continue
            group, draw = pending.pop(selected_index)
            reserve = job_reserve(group)
            directory = OUT / "groups" / group["id"]
            target = directory / ("influence.joblib" if group["near_ridge"] else f"draw_{draw:04d}.joblib")
            receipt = target.with_suffix(".json")
            if target.is_file() and receipt.is_file():
                old = json.loads(receipt.read_text("utf-8"))
                if old.get("producer_sha256") == index["producer_sha256"] and sha256(target) == old["sha256"]:
                    results.append({"group": group["id"], "replicate": draw, "status": "verified_reuse"})
                    continue
                raise ValueError("Existing uncertainty artifact has stale producer/content; reconcile explicitly")
            directory.mkdir(parents=True, exist_ok=True)
            log = (directory / f"draw_{draw:04d}.log").open("w", encoding="utf-8")
            command = [sys.executable, "-B", "-m", "court_survival.uncertainty.runner", "--worker", group["id"], "--draw", str(draw)]
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            active.append({"group": group, "draw": draw, "process": process, "log": log, "start": time.monotonic(), "reserve": reserve})
        time.sleep(.2)
    receipt = {"status": "candidate_pilot" if not production else "candidate_production",
        "validated": False, "producer_sha256": index["producer_sha256"], "seconds": time.monotonic()-start,
        "effective_workers": concurrency,
        "peak_process_tree_rss_bytes": max(peak_process_tree_rss, process_tree_rss()),
        "planned_replicates_per_bootstrap_fit": count, "pending_jobs": len(pending), "results": results,
        "bytes": disk_bytes(), "release_reason": "Scientific coverage validation and all-model completeness are required"}
    write_json(OUT / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, help="The application's pinned data/catalog.json")
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--seconds", type=positive_seconds)
    parser.add_argument("--workers", type=int, choices=range(1,5), help="Cap fitting workers below the configured maximum")
    parser.add_argument("--worker")
    parser.add_argument("--draw", type=int, default=0)
    args = parser.parse_args()
    config = json.loads((ROOT / "config/uncertainty.json").read_text("utf-8"))
    if args.worker:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            _worker(args.worker, args.draw, config)
        return
    if args.inventory is None:
        parser.error("--inventory is required")
    index = index_inventory(args.inventory, config)
    print(json.dumps({"models": index["expected_models"], "distinct_fits": len(index["groups"])}), flush=True)
    if not args.index_only:
        result = run_jobs(index, config, production=args.production, seconds=args.seconds, workers=args.workers)
        print(json.dumps({k: v for k, v in result.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()

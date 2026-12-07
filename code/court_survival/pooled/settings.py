"""Notebook-editable grids and the four separately tuned residual-time windows."""
from copy import deepcopy
import numpy as np

DEFAULT_SETTINGS = {
    "target": {"start_day": 1, "windows": [30, 60, 90, 180],
               "report_horizons": [30, 90, 180], "selection_metric": "ibs",
               "tuning_policy": "separate_windows", "diagnostic_window": 90,
               "calibration_checkpoint": 30},
    "cox_grid": {"l1_ratio": [1e-6, .5, 1.], "alpha_min": 1e-6,
                 "alpha_max": 1., "n_alphas": 25},
    "rsf_grid": {"min_samples_leaf": [5, 20, 50],
                 "max_features": ["sqrt", .3, 1.], "max_samples": [5000, 10000]},
    "rsf_trees": 200,
}


def resolve_settings(settings=None):
    result = deepcopy(DEFAULT_SETTINGS)
    for key, value in (settings or {}).items():
        if key not in result:
            raise ValueError(f"Unknown study setting: {key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict) or set(value) - set(result[key]):
                raise ValueError(f"Unknown or invalid {key} settings")
            result[key].update(value)
        else:
            result[key] = value
    target, cox, forest = result["target"], result["cox_grid"], result["rsf_grid"]
    if target["start_day"] != 1 or target["selection_metric"] != "ibs" or target["tuning_policy"] != "separate_windows":
        raise ValueError("This analysis tunes separate winners using IBS from residual day 1")
    windows = target["windows"]
    if not windows or windows != sorted(set(windows)) or any(not isinstance(h, int) or h < 2 for h in windows):
        raise ValueError("Window endpoints must be distinct increasing integer days >=2")
    if target["diagnostic_window"] not in windows:
        raise ValueError("Diagnostic window must be one of the tuned windows")
    if not 0 < cox["alpha_min"] < cox["alpha_max"] or cox["n_alphas"] < 2:
        raise ValueError("Cox alpha range must be positive with at least two values")
    if not cox["l1_ratio"] or any(not 0 < r <= 1 for r in cox["l1_ratio"]):
        raise ValueError("Coxnet l1_ratio must be in (0,1]")
    if any(not forest[key] for key in forest) or result["rsf_trees"] < 1:
        raise ValueError("Forest grid and tree count must be nonempty/positive")
    return result


def alpha_grid(settings):
    grid = settings["cox_grid"]
    return np.geomspace(grid["alpha_min"], grid["alpha_max"], grid["n_alphas"])[::-1]


def describe_plan(settings=None):
    import pandas as pd
    value = resolve_settings(settings)
    return pd.DataFrame([
        {"setting": key, "value": str(item)}
        for key, item in value.items()
    ] + [{"setting": "Cox candidates per checkpoint/arm", "value":
          len(value["cox_grid"]["l1_ratio"]) * value["cox_grid"]["n_alphas"]},
         {"setting": "Forest candidates per checkpoint/arm", "value":
          int(np.prod([len(v) for v in value["rsf_grid"].values()]))},
         {"setting": "Fitting policy", "value": "Each candidate fitted once; four validation IBS scores; separate development winners"}])

"""Development-data coefficient paths for the validation-selected Coxnet models."""
from __future__ import annotations

import hashlib
import json
from textwrap import fill

import numpy as np
import pandas as pd

from ..runtime import ROOT, sha256, write_json


def _winners(cfg, window):
    from ..pooled.training import checked_receipt, directory_for, planned_models

    winners = {}
    for task in planned_models(cfg):
        _, day, _, family, arm, horizon = task
        if family != "cox" or horizon != window:
            continue
        directory = directory_for(task)
        receipt = checked_receipt(directory)
        if receipt is None or not np.isfinite(receipt["tuning_ibs"]):
            raise ValueError(f"A complete Coxnet model with validation IBS is required: {directory}")
        key = (receipt["tuning_ibs"], arm)
        if day not in winners or key < winners[day][0]:
            winners[day] = (key, directory, receipt)
    if not winners:
        raise ValueError(f"No Coxnet models were tuned for days 1–{window}")
    return {day: (directory, receipt) for day, (_, directory, receipt) in sorted(winners.items())}


def _coefficient_path(model, development, candidates):
    from sklearn.exceptions import ConvergenceWarning
    from ..pooled.cox import fit_cox_path

    fit, encoder, names = model["fit"], model["encoder"], model["names"]
    if list(encoder.names_) != list(names) or encoder.fit_n_ != len(development):
        raise ValueError("Development cohort or coefficient order differs from the saved Coxnet fit")
    alpha, ratio = fit["alpha"], fit["l1_ratio"]
    grid = np.sort(candidates.loc[candidates.l1_ratio.eq(ratio), "alpha"].unique())
    selected, = np.flatnonzero(np.isclose(grid, alpha, rtol=1e-10, atol=0))
    grid[selected] = alpha
    successful = candidates.loc[candidates.l1_ratio.eq(ratio) & candidates.status.eq("complete"), "alpha"]
    positions = [i for i, value in enumerate(grid) if i != selected and
                 np.isclose(successful, value, rtol=1e-10, atol=0).any()]
    coefs = np.full((len(names), len(grid)), np.nan)
    coefs[:, selected] = fit["coefficients"]
    x = encoder.transform(development)

    def calculate(indices):
        fits = fit_cox_path(x, development.event, development.residual_days,
                            grid[indices], l1_ratio=ratio)
        for result in fits:
            index, = np.flatnonzero(grid == result["alpha"])
            coefs[:, index] = result["coefficients"]

    # Small native paths limit early stopping and provide warm starts.
    positions.reverse()
    for offset in range(0, len(positions), 5):
        group = positions[offset:offset + 5]
        try:
            calculate(group)
        except (ArithmeticError, ConvergenceWarning):
            for index in group:
                try:
                    calculate([index])
                except (ArithmeticError, ConvergenceWarning):
                    pass  # Preserve a visible gap for unresolved estimates.
    return grid, coefs, selected


def _feature_label(name):
    from ..pooled.display import LABEL

    kind, field = name.split("__", 1)
    field, _, value = field.partition("=")
    label = LABEL.get(field, field)
    if kind == "category":
        return fill(f"{label} = {value}", width=42)
    return f"{label} (missing)" if kind == "missing" else label


def notebook_coxnet_paths(*, window):
    """Save one reusable five-panel figure and return it as a notebook image."""
    from IPython.display import Image
    from joblib import load
    import matplotlib.pyplot as plt
    from ..pooled.checkpoints import load_checkpoint_rows
    from ..pooled.dataset import pooled_frames
    from ..pooled.display import ARM
    from ..pooled.training import OUT, fitted_config, select_cohort, signature

    cfg = fitted_config()
    winners = _winners(cfg, window)
    rows, _ = load_checkpoint_rows(cfg)
    row_hash = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes()).hexdigest()
    sources = ("presentation/coxnet_paths.py", "pooled/cox.py", "pooled/encoding.py",
               "pooled/dataset.py", "pooled/cohort.py", "pooled/display.py")
    binding = dict(window=window, checkpoint_rows_sha256=row_hash,
                   models={str(day): sha256(directory / "receipt.json")
                           for day, (directory, _) in winners.items()},
                   producers={name: sha256(ROOT / "code/court_survival" / name) for name in sources})
    current = signature(dict(binding=binding, cfg=cfg))
    figure = ROOT / "outputs/figures/coxnet_coefficient_paths.png"
    receipt_path = OUT / "coxnet_coefficient_paths.json"
    if figure.exists() and receipt_path.exists():
        saved = json.loads(receipt_path.read_text("utf-8"))
        if saved.get("signature") == current and saved.get("figure_sha256") == sha256(figure):
            return Image(filename=str(figure), width=900)

    fig, axes = plt.subplots(len(winners), 1, figsize=(10.4, 3.12 * len(winners)), sharex=True,
                             squeeze=False, layout="constrained")
    records = []
    try:
        for ax, (day, (directory, receipt)) in zip(axes[:, 0], winners.items()):
            arm = receipt["arm"]
            model = load(directory / "model.joblib")
            development = pooled_frames(select_cohort(rows, "complete_case", day, cfg), day, cfg)["development"]
            candidates = pd.read_csv(directory / "candidates.csv", float_precision="round_trip")
            print(f"Coxnet paths day {day} / {arm}: {len(development):,} development cases", flush=True)
            grid, coefs, selected = _coefficient_path(model, development, candidates)
            alpha, ratio = grid[selected], model["fit"]["l1_ratio"]
            highlight = np.argsort(-np.abs(coefs[:, selected]), kind="stable")[:5]
            background = np.ones(len(coefs), dtype=bool)
            background[highlight] = False
            ax.plot(grid, coefs[background].T, color="#64748b", alpha=.16, lw=.65)
            ax.axhline(0, color="#64748b", lw=.7, alpha=.55)
            ax.axvline(alpha, color="#172033", ls="--", lw=1.2)
            for index in highlight:
                line, = ax.plot(grid, coefs[index], ".-", lw=1.6, ms=3,
                                label=_feature_label(model["names"][index]))
                ax.scatter(alpha, coefs[index, selected], color=line.get_color(), s=22, zorder=4)
            missing = grid[~np.isfinite(coefs).all(axis=0)]
            subtitle = f"α = {alpha:.3g}   ·   L1 ratio = {ratio:.3g}   ·   Validation IBS = {receipt['tuning_ibs']:.4f}"
            if len(missing):
                subtitle += f"   ·   {len(missing)} unavailable grid points"
            ax.set(title=f"Day {day}  |  {ARM[arm]}\n{subtitle}", ylabel="Cox coefficient", xscale="log")
            ax.grid(axis="x", alpha=.18)
            ax.legend(title="Largest |coefficient| at selected α", loc="center left",
                      bbox_to_anchor=(1.01, .5), fontsize=8, title_fontsize=8, frameon=False)
            records.append(dict(day=day, arm=arm, development_n=len(development),
                                validation_ibs=receipt["tuning_ibs"], alpha=alpha, l1_ratio=ratio,
                                encoded_coefficients=len(coefs), fitted_alphas=len(grid) - len(missing),
                                unavailable_alphas=missing.tolist()))
        axes[-1, 0].set_xlabel("Regularization strength α (log scale)")
        fig.suptitle(f"Coxnet coefficient paths · days 1–{window} validation winners", fontsize=15)
        fig.savefig(figure, dpi=150, facecolor="white")
    finally:
        plt.close(fig)
    write_json(receipt_path, dict(signature=current, binding=binding, results=records,
                                 figure_sha256=sha256(figure), production_models_refitted=False))
    return Image(filename=str(figure), width=900)

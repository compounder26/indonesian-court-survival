"""A complete, aggregate-only visual atlas of the filtered survival study.

The atlas consumes constructed Parquet, never portal bodies or SQLite.  It uses
only configured predictors plus the dates, labels and eligibility needed to
describe the cohort.  Predictor explanations belong in the HTML dictionary.
"""
from __future__ import annotations
from court_survival.runtime import artifact_path

from datetime import datetime, timezone
import hashlib
import math
import json
from pathlib import Path
import re
import textwrap
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from court_survival.runtime import ROOT, numerical_output, sha256, write_json


UNKNOWN = "Unknown / unassigned"
TYPE_ORDER = ["PN", "PA", "MS", "PTUN", "PTTUN", "DILMIL", "DILMILTI"]
CONTEXT = ["court_name", "case_classification", "province", "branch", "court_class", "court_type", "court_level"]
PROCESS_LABELS = {
    "all_ledger_income_idr_to_date": "Recorded income (IDR)",
    "all_ledger_outflow_idr_to_date": "Recorded outflow (IDR)",
    "all_ledger_transaction_count_to_date": "Recorded transactions",
    "history_event_count_to_date": "Recorded history entries",
    "past_scheduled_hearing_day_count": "Recorded hearing days to date",
    "past_scheduled_hearing_row_count": "Recorded hearing entries to date",
    "earliest_day_recorded_judge_count": "Earliest recorded roster rows",
    "all_ledger_refund_idr_to_date": "Recorded refunds (IDR)",
    "first_hearing_setting_delay_days": "First hearing setting delay (days)",
}
OUTCOME_COLUMNS = CONTEXT + ["case_id", "registration_date", "population_group", "model_eligible", "outcome_eligible", "event", "duration_days", "outcome_state", "observation_basis", "endpoint_resolution", "partition", "analysis_end_date"]
LANDMARK_META = ["case_id", "population_group", "origin_days", "partition", "residual_days", "event"]
COLORS = ["#28766b", "#4275ae", "#b9703e", "#8d5296", "#b09235", "#6a8795", "#a64d58"]


def _labels(series):
    result = series.astype("string")
    return result.mask(result.str.strip().eq("").fillna(False), UNKNOWN).fillna(UNKNOWN)


def _traffic_mask(series):
    """Fail-closed guard for the specifically excluded classification."""
    try:
        from court_survival.data.cohort import traffic_mask
        return traffic_mask(series)
    except ImportError:
        pass
    def canonical(value):
        if pd.isna(value):
            return ""
        value = unicodedata.normalize("NFKC", str(value)).casefold()
        return re.sub(r"[^a-z0-9]+", "", value)
    return series.map(canonical).str.contains("lalulintas", regex=False)


def _order(values):
    values = list(values)
    return [x for x in TYPE_ORDER if x in values] + sorted(set(values) - set(TYPE_ORDER))


def _institution(frame):
    name = _labels(frame.court_name)
    return (name + " | " + _labels(frame.court_type)).where(name.ne(UNKNOWN))


def _narrow_load(cfg, name, columns):
    files = sorted((artifact_path(cfg,"constructed")).glob(f"*/{name}.parquet"))
    if not files:
        raise FileNotFoundError(f"No filtered constructed {name} files")
    frames, sources = [], []
    for path in files:
        frames.append(pd.read_parquet(path, columns=columns))
        sources.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
    return pd.concat(frames, ignore_index=True), sources


def _complete_supplied(cfg, frame, name, columns):
    missing = [column for column in columns if column not in frame]
    if not missing:
        return frame, []
    keys = ["case_id", "origin_days"] if name == "landmarks" else ["case_id"]
    supplement, sources = _narrow_load(cfg, name, keys + missing)
    result = frame.merge(supplement, on=keys, how="left", validate="one_to_one")
    if len(result) != len(frame):
        raise ValueError("Narrow visual EDA supplement changed the supplied cohort")
    return result, sources


def _province_map(geography):
    """Reuse frozen official polygons without restoring excluded location X."""
    path = ROOT / "data/adjudications/big_province_polygons.json"
    expected = "e135bc64d04926a477e78c2080bc16a6406b569e31779c02c1ea803f1e27a3cb"
    if sha256(path) != expected:
        raise ValueError("Frozen province geometry differs from the reference atlas identity")
    geojson = json.loads(path.read_text(encoding="utf-8"))
    known = {item["properties"]["WADMPR"] for item in geojson["features"]}
    unassigned = geography.index[~geography.index.isin(known)]
    fig, axes = plt.subplots(2, 1, figsize=(17, 12))
    for ax, field, label in zip(axes, ["filings", "institutions"], ["Assigned retained filings", "Recorded court-name/type pairs"]):
        patches, values = [], []
        for feature in geojson["features"]:
            geometry = feature["geometry"]
            polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
            value = int(geography[field].get(feature["properties"]["WADMPR"], 0))
            for polygon in polygons:
                patches.append(Polygon(np.asarray(polygon[0], dtype=object)[:, :2].astype(float), closed=True))
                values.append(value)
        values = np.asarray(values, dtype=float)
        cmap = plt.colormaps["YlGnBu"].with_extremes(bad="#e6e7e5")
        collection = PatchCollection(patches, cmap=cmap, norm=LogNorm(1, max(2, float(values.max()))), linewidth=.2, edgecolor="#aebac5")
        collection.set_array(np.ma.masked_where(values == 0, values))
        ax.add_collection(collection)
        ax.set(xlim=(94, 142), ylim=(-12, 7), xlabel="Longitude (degrees east)", ylabel="Latitude", title=label)
        ax.set_aspect("equal")
        ax.grid(alpha=.1)
        fig.colorbar(collection, ax=ax, fraction=.025, pad=.02, label=label + " · log colour")
    return fig, {"path": str(path), "sha256": expected, "unmapped_province_filings": int(geography.loc[unassigned, "filings"].sum()), "unmapped_labels": unassigned.tolist()}


def _validate_frames(cfg, outcomes, landmarks):
    missing = set(OUTCOME_COLUMNS) - set(outcomes)
    if missing:
        raise ValueError(f"Visual EDA outcome columns absent: {sorted(missing)}")
    expected = set(CONTEXT + LANDMARK_META + list(PROCESS_LABELS))
    if expected - set(landmarks):
        raise ValueError(f"Visual EDA landmark columns absent: {sorted(expected - set(landmarks))}")
    if cfg.get('cohort_revision')=='reviewed_pending_2950_v6':
        if not set(cfg['context_features']).issubset(CONTEXT) or not set(cfg['process_features']).issubset(PROCESS_LABELS):
            raise ValueError('Revised visual EDA predictors exceed the accepted concepts')
    elif set(cfg["context_features"]) != set(CONTEXT) or set(cfg["process_features"]) != set(PROCESS_LABELS):
        raise ValueError("Visual EDA requires the accepted seven context and nine process predictors")
    if outcomes.empty or outcomes.case_id.isna().any() or outcomes.case_id.duplicated().any():
        raise ValueError("Visual EDA needs a nonempty, unique filing cohort")
    if landmarks[["case_id", "origin_days"]].duplicated().any():
        raise ValueError("Visual EDA case-origin rows are not unique")
    if _traffic_mask(outcomes.case_classification).any() or _traffic_mask(landmarks.case_classification).any():
        raise ValueError("Perkara Lalu-Lintas must be excluded by cohort construction before EDA")
    if not landmarks.case_id.isin(outcomes.case_id).all():
        raise ValueError("Landmarks are not a subset of the filtered filing cohort")
    eligible = outcomes.set_index("case_id").model_eligible
    if not landmarks.case_id.map(eligible).fillna(False).all():
        raise ValueError("Visual EDA landmarks include model-ineligible filings")
    if not landmarks.origin_days.isin(cfg["origins_days"]).all():
        raise ValueError("Unexpected landmark checkpoint")
    numeric = landmarks[list(PROCESS_LABELS)].apply(pd.to_numeric, errors="raise")
    if np.isinf(numeric.to_numpy(float)).any() or (numeric < 0).any().any():
        raise ValueError("Accepted elapsed/count/money predictors must be finite or missing, and nonnegative")
    registered = pd.to_datetime(outcomes.registration_date, errors="raise")
    if not registered.between(pd.Timestamp(cfg["registration_start"]), pd.Timestamp(cfg["registration_end"])).all():
        raise ValueError("Visual EDA filing dates exceed the configured registration window")


def _count_matrix(frame, row, column, row_order=None, column_order=None):
    matrix = pd.crosstab(_labels(frame[row]), _labels(frame[column]), dropna=False)
    matrix = matrix.reindex(index=row_order if row_order is not None else matrix.index,
                            columns=column_order if column_order is not None else matrix.columns, fill_value=0)
    if int(matrix.to_numpy().sum()) != len(frame):
        raise AssertionError(f"Grouping lost filtered filings: {row} × {column}")
    return matrix


def _matrix_table(matrix, row_name):
    return matrix.rename_axis(row_name).reset_index()


def _bars(ax, series, *, color=COLORS[0], labels=True, wrap=38):
    series = series.iloc[::-1]
    positions = np.arange(len(series))
    ax.barh(positions, series.to_numpy(float), color=color, alpha=.92)
    ax.set_yticks(positions, [textwrap.fill(str(x), wrap) for x in series.index], fontsize=9)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis="x", alpha=.15)
    if labels:
        limit = float(series.max()) if len(series) else 1
        for pos, count in zip(positions, series):
            ax.text(float(count) + max(limit, 1) * .012, pos, f"{int(count):,}", va="center", fontsize=8)
        ax.set_xlim(0, max(limit, 1) * 1.2)


def _heat(ax, frame, *, percent=False, annotate=False, wrap=36):
    values = frame.to_numpy(float)
    cmap = plt.colormaps["Blues"].copy()
    cmap.set_bad("#e6e7e5")
    if percent:
        im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=cmap, vmin=0, vmax=100)
    else:
        positive = values[values > 0]
        vmax = max(2., float(positive.max())) if positive.size else 2.
        im = ax.imshow(np.ma.masked_where(values <= 0, values), aspect="auto", cmap=cmap, norm=LogNorm(vmin=1, vmax=vmax))
    ax.set_xticks(np.arange(len(frame.columns)), [textwrap.fill(str(x), 16) for x in frame.columns], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(frame)), [textwrap.fill(str(x), wrap) for x in frame.index], fontsize=8)
    if annotate:
        for y in range(len(frame)):
            for x in range(len(frame.columns)):
                value = values[y, x]
                label = "N/A" if not np.isfinite(value) else f"{value:.1f}" if percent else f"{int(value):,}"
                ax.text(x, y, label, ha="center", va="center", fontsize=8,
                        color="white" if np.isfinite(value) and value > (65 if percent else max(2., np.nanmax(values)) * .25) else "#243746")
    return im


def _feature_summary(landmarks, features):
    rows = []
    for (pop, origin), group in landmarks.groupby(["population_group", "origin_days"], dropna=False, sort=True):
        for name in features:
            series = pd.to_numeric(group[name], errors="raise")
            observed = series.dropna()
            quantiles = observed.quantile([0, .25, .5, .75, .95, .99, 1])
            rows.append({"population_group": pop, "origin_days": int(origin), "feature": name,
                         "n_origins": len(group), "observed": len(observed), "missing": int(series.isna().sum()),
                         "zero": int(series.eq(0).sum()), "positive": int(series.gt(0).sum()),
                         **{label: float(quantiles.loc[q]) if len(observed) else np.nan for label, q in
                            [("min", 0), ("q25", .25), ("median", .5), ("q75", .75), ("q95", .95), ("q99", .99), ("max", 1)]}})
    return pd.DataFrame(rows)


def explore_visual_subset(outcomes, filters=None):
    """Return complete aggregate counts for an editable approved-context slice.

    This helper never mutates the study cohort or returns case identifiers.
    None means no filter; each other value is an exact label or list of labels.
    """
    filters = filters or {}
    forbidden = set(filters) - set(CONTEXT)
    if forbidden:
        raise ValueError(f"Subset filters must be approved context predictors: {sorted(forbidden)}")
    subset = outcomes
    for field, value in filters.items():
        if value is not None:
            choices = value if isinstance(value, (tuple, list, set)) else [value]
            subset = subset[_labels(subset[field]).isin(choices)]
    return {"filters": filters, "filings": len(subset),
            "recorded_institution_name_type_pairs": int(_institution(subset).nunique()),
            "counts": {field: _labels(subset[field]).value_counts().rename("filings").rename_axis(field).reset_index()
                       for field in CONTEXT}}


def _figure_source_tables(out, names):
    from court_survival.runtime import artifact_path
    return [str(artifact_path(out, 'numerical', f'eda_{name}.csv').relative_to(out)) for name in names]


def build_visual_eda(cfg, outcomes=None, landmarks=None):
    """Write the full filtered-cohort atlas and return its traceable receipt.

    Optional frames are useful when notebook 01 has already loaded these narrow
    projections.  The default loads only the named constructed-cache columns.
    Every classification is drawn, in pages; none is collapsed into "Other".
    """
    out = Path(cfg["output_path"])
    supplied = {"outcomes": outcomes is not None, "landmarks": landmarks is not None}
    figure_dir = out / "figures" / "eda"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    if outcomes is None:
        outcomes, paths = _narrow_load(cfg, "outcomes", OUTCOME_COLUMNS)
        sources.extend(paths)
    else:
        outcomes, paths = _complete_supplied(cfg, outcomes, "outcomes", OUTCOME_COLUMNS)
        sources.extend(paths)
    if landmarks is None:
        landmarks, paths = _narrow_load(cfg, "landmarks", CONTEXT + LANDMARK_META + list(PROCESS_LABELS))
        sources.extend(paths)
    else:
        landmarks, paths = _complete_supplied(cfg, landmarks, "landmarks", CONTEXT + LANDMARK_META + list(PROCESS_LABELS))
        sources.extend(paths)
    _validate_frames(cfg, outcomes, landmarks)
    outcomes = outcomes[OUTCOME_COLUMNS].copy()
    landmarks = landmarks[CONTEXT + LANDMARK_META + list(PROCESS_LABELS)].copy()
    for field in CONTEXT:
        outcomes[field] = _labels(outcomes[field])
        landmarks[field] = _labels(landmarks[field])
    input_frame_hashes = {}
    for name, frame in [("outcomes", outcomes), ("landmarks", landmarks)]:
        digest = hashlib.sha256()
        digest.update(json.dumps({"columns": frame.columns.tolist(), "dtypes": [str(dtype) for dtype in frame.dtypes]}, sort_keys=True).encode("utf-8"))
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
        input_frame_hashes[name] = {"algorithm": "sha256(schema_json + pandas_hash_pandas_object_uint64_values)", "rows": len(frame), "sha256": digest.hexdigest()}
    outcomes["institution"] = _institution(outcomes)
    outcomes["registered"] = pd.to_datetime(outcomes.registration_date, errors="raise")
    outcomes["month"] = outcomes.registered.dt.strftime("%Y-%m")
    outcomes["weekday"] = outcomes.registered.dt.dayofweek
    outcomes["week"] = outcomes.registered.dt.to_period("W-SUN").dt.start_time
    n, nlm = len(outcomes), len(landmarks)
    types = _order(outcomes.court_type.unique())
    classes = outcomes.case_classification.value_counts().sort_values(ascending=False, kind="stable")
    class_order = classes.index.tolist()
    figures, tables, checks = [], [], []

    def table(name, frame, meaning):
        path = numerical_output(cfg, "eda_" + name, frame, meaning)
        tables.append({"path": str(path.relative_to(out)), "rows": len(frame), "sha256": sha256(path)})
        return path

    def save(fig, stem, section, title, caption):
        section = {"composition": "institutions", "classification": "classifications", "observation": "outcomes", "coverage": "features", "process": "features"}.get(section, section)
        fig.suptitle(title, x=.02, ha="left", fontsize=15, weight="bold", y=.995)
        wrapped = textwrap.fill(caption, width=145)
        lines = len(wrapped.splitlines())
        height = fig.get_figheight()
        bottom = min(.24, (.21 * lines + .32) / height)
        fig.text(.02, .015, wrapped, fontsize=9, color="#42515a", va="bottom")
        fig.tight_layout(rect=(0, bottom, 1, .95))
        artifacts = {}
        for suffix in ("png", "svg"):
            path = figure_dir / f"{stem}.{suffix}"
            fig.savefig(path, dpi=150, facecolor="#faf9f5", bbox_inches="tight")
            artifacts[suffix] = {"path": str(path.relative_to(out)), "sha256": sha256(path)}
        plt.close(fig)
        source_names = {
            "01": ["counts_branch", "counts_court_type", "counts_court_level", "counts_court_class"],
            "01b": ["institution_counts_by_hierarchy"],
            "02": ["court_class_by_type"], "03": ["classification_counts_all"],
            "04": ["classification_by_court_type_all"], "05": ["classification_by_province_all"],
            "06": ["classification_by_month_all"], "07": ["classification_counts_all"],
            "08": ["province_counts_all"], "08b": ["province_counts_all"], "09": ["province_by_type"],
            "10": ["institution_counts_all"], "11": ["registrations_by_month_type", "institutions_by_month_type"],
            "12": ["daily_registrations", "weekly_registrations_by_type"], "13": ["weekday_by_type"],
            "14": ["outcome_state_by_type"], "15": ["model_eligibility_by_type", "observation_basis_by_type"],
            "16": ["classification_outcome_states_all"], "17": ["administrative_opportunity_by_filing", "administrative_opportunity_distribution", "observed_duration_summary", "observed_duration_distribution"],
            "18": ["observed_duration_summary", "observed_duration_distribution", "zero_day_events"], "19": ["context_missingness_by_type"],
            "20": ["process_summary_by_population_origin"], "21": ["process_missingness_by_classification_all", "classification_origin_counts_all"],
            "23": ["process_histograms"], "24": ["process_population_ecdf"], "25": ["training_process_correlations"],
        }
        prefix = stem.split("_")[0]
        names = ["process_value_states_day" + stem.rsplit("day", 1)[1]] if prefix == "22" else source_names[prefix]
        figures.append({"id": stem, "section": section, "title": title, "caption": caption,
                        "png": artifacts["png"]["path"], "svg": artifacts["svg"]["path"],
                        "png_sha256": artifacts["png"]["sha256"], "svg_sha256": artifacts["svg"]["sha256"],
                        "source_tables": _figure_source_tables(out, names)})

    def paginated_heat(matrix, prefix, section, title, caption, *, percent=False, page_size=26):
        total = math.ceil(len(matrix) / page_size)
        for page, start in enumerate(range(0, len(matrix), page_size), 1):
            panel = matrix.iloc[start:start + page_size]
            max_label_lines = max(len(textwrap.wrap(str(label), 36)) for label in panel.index)
            row_height = max(.34, .16 * max_label_lines + .08)
            fig, ax = plt.subplots(figsize=(max(10, min(21, 7 + len(panel.columns) * .32)), max(5, 2 + len(panel) * row_height)))
            im = _heat(ax, panel, percent=percent, annotate=len(panel.columns) <= 9)
            fig.colorbar(im, ax=ax, fraction=.025, pad=.025, label="Percent" if percent else "Filings · logarithmic colour; grey = zero")
            save(fig, f"{prefix}_{page:02d}", section, f"{title} · page {page}/{total}", caption)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.prop_cycle": plt.cycler(color=COLORS), "figure.facecolor": "#faf9f5", "axes.facecolor": "#faf9f5"}):
        # Institution and case composition.
        fig, axes = plt.subplots(2, 2, figsize=(15, 11))
        for ax, field, color in zip(axes.flat, ["branch", "court_type", "court_level", "court_class"], COLORS):
            counts = outcomes[field].value_counts()
            table("counts_" + field, counts.rename("filings").rename_axis(field).reset_index(), f"One filtered filing; complete {field} categories, including unknown")
            _bars(ax, counts, color=color)
            ax.set_title(field.replace("_", " ").capitalize(), loc="left")
            ax.set_xlabel("Filtered filings")
            checks.append({"grouping": field, "count": int(counts.sum()), "expected": n})
        save(fig, "01_institution_composition", "composition", "The filtered cohort spans different institution dimensions", f"Denominator: all {n:,} retained filings, after the traffic-classification exclusion. Each panel sums to that denominator. Institution labels describe this collected cohort; they are not performance rankings or national incidence.")
        institution_rows = []
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for ax, field in zip(axes, ["branch", "court_type"]):
            counts = outcomes.groupby(field).institution.nunique().sort_values(ascending=False, kind="stable")
            institution_rows.extend({"dimension": field, "category": key, "institutions": int(value)} for key, value in counts.items())
            _bars(ax, counts, color=COLORS[1])
            ax.set(title=field.replace("_", " ").capitalize(), xlabel="Distinct recorded court-name/type pairs")
        table("institution_counts_by_hierarchy", pd.DataFrame(institution_rows), "Distinct nonmissing recorded court-name/type pairs within each hierarchy category; not a national institutional roster")
        save(fig, "01b_institution_breadth", "institutions", "How many recorded institutions contribute to each branch and type?", f"Nonmissing court-name/type pairs among all {n:,} retained filings. Institution breadth gives context for filing counts; missing court names do not form a fabricated institution. These are contributing institutions in the collected cohort.")

        matrix = _count_matrix(outcomes, "court_class", "court_type", column_order=types)
        table("court_class_by_type", _matrix_table(matrix, "court_class"), "Filtered filing counts; zero is no observed combination, not legal impossibility")
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for ax, percent in zip(axes, [False, True]):
            panel = matrix.div(matrix.sum(axis=0), axis=1) * 100 if percent else matrix
            im = _heat(ax, panel, percent=percent, annotate=True)
            ax.set_title("Within-type composition (%)" if percent else "Observed counts")
            fig.colorbar(im, ax=ax, fraction=.03, pad=.03)
        save(fig, "02_class_by_type", "composition", "Administrative classes and institution types are separate categories", f"All {n:,} retained filings. The percentage panel divides each column by that type's filing count. Unknown class remains explicit; zero does not mean inapplicable.")

        class_summary = outcomes.groupby("case_classification", dropna=False).agg(filings=("case_id", "size"), institutions=("institution", "nunique"), provinces=("province", lambda x: x[x.ne(UNKNOWN)].nunique()), eligible_filings=("model_eligible", "sum")).reindex(class_order).reset_index()
        class_summary["share_percent"] = class_summary.filings / n * 100
        class_summary["cumulative_percent"] = class_summary.share_percent.cumsum()
        table("classification_counts_all", class_summary, "Every retained exact classification, with complete counts; no top-N or Other pooling")
        for page, start in enumerate(range(0, len(classes), 36), 1):
            panel = classes.iloc[start:start + 36]
            fig, axes = plt.subplots(1, 2, figsize=(18, 12))
            for ax, series in zip(axes, [panel.iloc[:18], panel.iloc[18:]]):
                if series.empty:
                    ax.set_axis_off()
                else:
                    _bars(ax, series, wrap=46)
                    ax.set_xlabel("Retained filings · independent linear scale")
            save(fig, f"03_classifications_all_{page:02d}", "classification", f"Every retained classification · ranks {start + 1}–{start + len(panel)} of {len(classes)}", f"Exact original labels; every retained classification appears once across these pages. Counts sum to all {n:,} retained filings. Perkara Lalu-Lintas is excluded; spelling variants among other classes are not silently merged.")
        for field, prefix in [("court_type", "04_classification_type"), ("province", "05_classification_province"), ("month", "06_classification_month")]:
            matrix = _count_matrix(outcomes, "case_classification", field, row_order=class_order, column_order=types if field == "court_type" else None)
            table("classification_by_" + field + "_all", _matrix_table(matrix, "case_classification"), f"Complete classification × {field} filtered filing counts; all categories retained")
            paginated_heat(matrix, prefix, "classification", f"All classifications × {field.replace('_', ' ')}", f"All {len(classes)} retained classification labels appear across the pages, in filing-frequency order. Denominator: {n:,} filtered filings. Colour is logarithmic; grey cells contain zero observed filings. Registration month and office province describe collection composition.")
            checks.append({"grouping": "classification_by_" + field, "count": int(matrix.to_numpy().sum()), "expected": n})
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].plot(np.arange(1, len(class_summary) + 1), class_summary.cumulative_percent, color=COLORS[0])
        axes[0].set(xlabel="Classification rank by retained filing count", ylabel="Cumulative share of retained filings (%)", ylim=(0, 102))
        axes[1].scatter(class_summary.institutions, class_summary.filings, alpha=.6, color=COLORS[1], s=25)
        axes[1].set(yscale="log", xlabel="Distinct recorded court-name/type pairs", ylabel="Retained filings · log scale")
        save(fig, "07_classification_concentration_breadth", "classification", "Case volume and institutional breadth answer different questions", f"Every one of the {len(classes)} retained classifications is represented. Court counts use distinct nonmissing court-name/type pairs; province is an office-location attribute. These are archive composition summaries.")

        # Geography is count-based, with no inferred coordinates or litigant locations.
        geography = outcomes.groupby("province", dropna=False).agg(filings=("case_id", "size"), institutions=("institution", "nunique")).sort_values("filings", ascending=False)
        table("province_counts_all", geography.reset_index(), "All retained filings by recorded office province; institutions are distinct nonmissing court-name/type pairs within province")
        fig, axes = plt.subplots(1, 2, figsize=(17, max(8, len(geography) * .33)))
        _bars(axes[0], geography.filings)
        _bars(axes[1], geography.institutions, color=COLORS[1])
        axes[0].set_xlabel("Retained filings")
        axes[1].set_xlabel("Distinct recorded court-name/type pairs")
        save(fig, "08_provinces_all", "geography", "All recorded provinces: filings and contributing institutions", f"Denominator: {n:,} filtered filings, including unknown province. The institution panel counts nonmissing recorded court-name/type pairs within each province. Province is an office-location proxy; no population adjustment, litigant-residence inference or fabricated coordinates.")
        fig, geometry_source = _province_map(geography)
        save(fig, "08b_province_choropleths", "geography", "The retained cohort on the frozen province map", f"Counts are assigned by the recorded office province. The second map counts distinct recorded court-name/type pairs within each province. Grey = no observed assigned filings/institutions. {geometry_source['unmapped_province_filings']:,} retained filings have no matching polygon label and remain in the full count tables. Frozen BIG outer rings; unprojected geographic overview; no office coordinates, litigant locations, national incidence or population adjustment.")
        province_type = _count_matrix(outcomes, "province", "court_type", row_order=geography.index, column_order=types)
        table("province_by_type", _matrix_table(province_type, "province"), "Complete retained filing counts by office province and institution type")
        paginated_heat(province_type, "09_province_type", "geography", "Office-province composition differs by institution type", f"All {n:,} retained filings. Every observed province appears, including unknown. Logarithmic colour makes smaller counts visible.", page_size=38)
        institutions = outcomes.dropna(subset=["institution"]).groupby(["institution", "court_name", "court_type"], dropna=False).size().rename("filings").reset_index().sort_values("filings", ascending=False, kind="stable")
        table("institution_counts_all", institutions, "Complete recorded nonmissing court-name/type pairs; not a frozen national roster")
        fig, axes = plt.subplots(1, 2, figsize=(17, 10))
        _bars(axes[0], institutions.head(25).set_index("institution").filings, wrap=42)
        axes[0].set_xlabel("Retained filings · largest 25 contributors")
        if len(institutions):
            axes[1].plot(np.arange(1, len(institutions) + 1), institutions.filings.cumsum() / n * 100, color=COLORS[1])
        axes[1].set(xlabel="Recorded institution rank by retained filings", ylabel="Cumulative share of all retained filings (%)", ylim=(0, 102))
        save(fig, "10_institution_concentration", "geography", "Institutional concentration in the retained cohort", f"Left: the largest 25 contributing recorded court-name/type pairs; the complete institution CSV retains all {len(institutions):,}. Right: every nonmissing recorded pair. The filing denominator is {n:,}, so missing institution names do not silently increase the cumulative share.")

        # Registration dates describe observed filings, not collection activity.
        monthly = _count_matrix(outcomes, "month", "court_type", column_order=types)
        table("registrations_by_month_type", _matrix_table(monthly, "month"), "Registration-month counts; all retained filings, including partial final month")
        monthly_courts = outcomes.groupby(["month", "court_type"]).institution.nunique().unstack(fill_value=0).reindex(index=monthly.index, columns=types, fill_value=0)
        table("institutions_by_month_type", _matrix_table(monthly_courts, "month"), "Distinct recorded court-name/type pairs contributing a filing in each registration month")
        fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
        monthly.plot.bar(stacked=True, ax=axes[0], width=.8)
        monthly_courts.plot(ax=axes[1], marker="o")
        axes[0].set(ylabel="Retained registrations", xlabel="")
        axes[1].set(ylabel="Recorded institutions", xlabel="Registration month")
        axes[0].legend(ncol=4, title="Institution type", frameon=False)
        axes[1].legend().remove()
        save(fig, "11_registration_months", "calendar", "Registration coverage and institutional participation through time", f"All {n:,} retained filings. The last month ends on the configured study cap; month lengths and available follow-up differ. Counts describe this observed archive, not verified complete court intake.")
        days = pd.date_range(cfg["registration_start"], cfg["registration_end"], freq="D")
        daily = outcomes.groupby("registered").size().reindex(days, fill_value=0)
        table("daily_registrations", daily.rename("filings").rename_axis("registration_day").reset_index(), "All calendar days in the configured registration window; zero means no retained observed filings")
        weekly = outcomes.groupby(["week", "court_type"]).size().unstack(fill_value=0).reindex(columns=types, fill_value=0)
        table("weekly_registrations_by_type", _matrix_table(weekly, "week_start"), "Monday-start registration weeks; boundary weeks are partial")
        fig, axes = plt.subplots(2, 1, figsize=(15, 9))
        axes[0].plot(daily.index, daily, color="#9da8ac", linewidth=.8, label="Daily")
        axes[0].plot(daily.index, daily.rolling(7, min_periods=1).mean(), color=COLORS[0], linewidth=1.8, label="Trailing seven-day mean")
        axes[0].set(ylabel="Retained registrations", xlabel="Registration date")
        axes[0].legend(frameon=False)
        weekly.plot.area(ax=axes[1], linewidth=0, alpha=.85)
        axes[1].set(ylabel="Retained registrations", xlabel="Registration week start")
        axes[1].legend(ncol=4, frameon=False)
        save(fig, "12_daily_weekly_registrations", "calendar", "Daily concentrations and weekly registration composition", f"All {n:,} retained filings. Zero days remain on the daily axis. Week boundaries and the study cap create partial weeks. Registration date is a cohort descriptor; it is not a model predictor.")
        weekday = pd.crosstab(outcomes.weekday, outcomes.court_type).reindex(index=range(7), columns=types, fill_value=0)
        weekday.index = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        table("weekday_by_type", _matrix_table(weekday, "registration_weekday"), "Retained filing counts by written registration weekday and court type; no adjustment for weekday opportunity")
        fig, ax = plt.subplots(figsize=(13, 6))
        im = _heat(ax, weekday.div(weekday.sum(axis=0), axis=1) * 100, percent=True, annotate=True)
        fig.colorbar(im, ax=ax, label="Percent of retained filings within each type")
        save(fig, "13_registration_weekdays", "calendar", "Written registration weekdays vary across institution types", f"All {n:,} retained filings. Each column sums to 100%; this is not adjusted for the number of each weekday in the window. Weekend labels are retained as written, without assuming collection or registration error.")

        # Observation and outcome states must remain visible before survival estimates.
        states = _count_matrix(outcomes, "court_type", "outcome_state", row_order=types)
        table("outcome_state_by_type", _matrix_table(states, "court_type"), "All filtered filings; unknown/conflicting outcomes remain separate from justified censors")
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        states.plot.barh(stacked=True, ax=axes[0], color=COLORS[:len(states.columns)])
        (states.div(states.sum(axis=1), axis=0) * 100).plot.barh(stacked=True, ax=axes[1], color=COLORS[:len(states.columns)])
        axes[0].set_xlabel("Retained filings")
        axes[1].set_xlabel("Within-type retained filings (%)")
        axes[1].set_xlim(0, 100)
        axes[0].legend().remove()
        axes[1].legend(loc="upper center", bbox_to_anchor=(.4, -.18), ncol=2, frameon=False, fontsize=8)
        save(fig, "14_outcome_states", "observation", "Recorded events, justified censors and unresolved outcomes", f"Denominator: all {n:,} filtered filings. Missing or conflicting outcome evidence is not automatically a censor. Justified censoring still relies on the pending-evidence assumptions specified in the report.")
        eligibility = outcomes.assign(eligible=outcomes.model_eligible.fillna(False).astype(bool)).groupby(["court_type", "eligible"]).size().unstack(fill_value=0).reindex(index=types, columns=[False, True], fill_value=0)
        eligibility.columns = ["Not model eligible", "Model eligible"]
        table("model_eligibility_by_type", _matrix_table(eligibility, "court_type"), "All retained filings, separated by accepted population/clock/outcome eligibility")
        bases = _count_matrix(outcomes, "observation_basis", "court_type", column_order=types)
        table("observation_basis_by_type", _matrix_table(bases, "observation_basis"), "Recorded observation-basis labels on every filtered filing")
        fig, axes = plt.subplots(1, 2, figsize=(17, max(6, len(bases) * .34)))
        eligibility.plot.barh(stacked=True, ax=axes[0], color=["#bdc5c5", COLORS[0]])
        axes[0].set_xlabel("Retained filings")
        axes[0].legend(frameon=False)
        im = _heat(axes[1], bases)
        fig.colorbar(im, ax=axes[1], fraction=.03, pad=.03, label="Filings · logarithmic colour")
        save(fig, "15_eligibility_observation_basis", "observation", "Study eligibility and the evidence supporting follow-up", f"All {n:,} retained filings. Model eligibility additionally requires a validated filing clock and admissible outcome evidence. Source labels and successful listing records do not independently authenticate historical pending truth or prospective availability.")
        class_states = _count_matrix(outcomes, "case_classification", "outcome_state", row_order=class_order)
        table("classification_outcome_states_all", _matrix_table(class_states, "case_classification"), "Complete outcome-evidence counts for every retained classification")
        paginated_heat(class_states.div(class_states.sum(axis=1), axis=0) * 100, "16_classification_outcome", "observation", "Outcome-evidence proportions in every classification", "Each row divides by that retained classification's count; the complete count CSV gives the denominator. Small groups can give unstable-looking 0% or 100% values. Unknown/conflicting remains distinct from censoring.", percent=True)
        opportunity = (pd.Timestamp(cfg["study_end"]) - outcomes.registered).dt.days
        table("administrative_opportunity_by_filing", pd.DataFrame({"partition": outcomes.partition, "month": outcomes.month, "opportunity_days": opportunity}).groupby(["partition", "month"]).opportunity_days.agg(["size", "min", "median", "max"]).reset_index(), "Calendar opportunity to fixed study cap; descriptive upper bound, not authenticated event-free follow-up")
        table("administrative_opportunity_distribution", pd.DataFrame({"partition": outcomes.partition, "opportunity_days": opportunity}).groupby(["partition", "opportunity_days"]).size().rename("filings").reset_index(), "Exact calendar-opportunity day counts for the histogram; not authenticated event-free follow-up")
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        bins = np.arange(-.5, max(int(opportunity.max()), 1) + 8, 7)
        for part, group in outcomes.groupby("partition"):
            values = (pd.Timestamp(cfg["study_end"]) - group.registered).dt.days
            axes[0].hist(values, bins=bins, histtype="step", linewidth=1.7, label=f"{part} (n={len(group):,})")
        axes[0].set(xlabel="Days from registration to study cap", ylabel="Retained filings")
        axes[0].legend(frameon=False)
        eligible = outcomes[outcomes.model_eligible.fillna(False)].copy()
        duration_rows = []
        for pop, group in eligible.groupby("population_group"):
            for event, sample in group.groupby("event"):
                vals = pd.to_numeric(sample.duration_days, errors="raise")
                duration_rows.append({"population_group": pop, "event": int(event), "n": len(vals), "zero_days": int(vals.eq(0).sum()), "median_observed_duration": float(vals.median()), "q25": float(vals.quantile(.25)), "q75": float(vals.quantile(.75)), "max": float(vals.max())})
            vals = np.sort(pd.to_numeric(group.duration_days, errors="raise").to_numpy(float))
            if len(vals):
                axes[1].step(vals, np.arange(1, len(vals) + 1) / len(vals), where="post", label=f"{str(pop).split('|')[0]} (n={len(vals):,})", alpha=.8)
        table("observed_duration_summary", pd.DataFrame(duration_rows), "Observed eligible durations, split event/censor; medians are not KM event-time estimates")
        table("observed_duration_distribution", eligible.groupby(["population_group", "event", "duration_days"], dropna=False).size().rename("filings").reset_index(), "Exact complete observed-duration day counts, population and event/censor status; source of empirical duration curves and histograms")
        axes[1].set(xlabel="Observed event/censor duration (days)", ylabel="Empirical cumulative fraction", ylim=(0, 1))
        axes[1].legend(frameon=False)
        save(fig, "17_calendar_observed_duration", "observation", "Calendar opportunity and observed duration are different quantities", f"Left: all {n:,} filtered filings; calendar cap minus registration, not certified follow-up. Right: {len(eligible):,} model-eligible filings; empirical duration curves combine events and censors and therefore are not survival curves. Zero-day events are retained.")
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        durbins = np.arange(-.5, max(1, int(eligible.duration_days.max()) if len(eligible) else 1) + 8, 7)
        for event, color, label in [(1, COLORS[0], "Recorded event"), (0, COLORS[1], "Justified censor")]:
            values = pd.to_numeric(eligible.loc[eligible.event.eq(event), "duration_days"], errors="raise")
            axes[0].hist(values, bins=durbins, histtype="step", linewidth=1.7, color=color, label=f"{label} (n={len(values):,})")
        zero = eligible.assign(zero_day_event=eligible.event.eq(1) & eligible.duration_days.eq(0)).groupby("population_group").agg(filings=("case_id", "size"), events=("event", "sum"), zero_day_events=("zero_day_event", "sum"))
        table("zero_day_events", zero.reset_index(), "Same-day explicit recorded events within model-eligible filtered populations; no imputed causal attribution")
        _bars(axes[1], zero.zero_day_events, color=COLORS[2])
        axes[0].set(xlabel="Observed event/censor duration (days)", ylabel="Eligible filings")
        axes[0].legend(frameon=False)
        axes[1].set_xlabel("Explicit recorded zero-day events")
        save(fig, "18_event_censor_zero_days", "observation", "Event durations, censor durations and same-day decisions", f"Denominator: {len(eligible):,} model-eligible retained filings. Histogram bins are seven days wide and include day zero. Censor duration is an observation bound, not an event duration; unknown outcomes are excluded from these duration panels.")

        # Missingness: only approved context and reconstructed process predictors.
        context_missing = pd.DataFrame({field: outcomes[field].eq(UNKNOWN) for field in CONTEXT})
        cm = context_missing.groupby(outcomes.court_type)[CONTEXT].mean().T.reindex(columns=types) * 100
        table("context_missingness_by_type", _matrix_table(cm, "feature"), "Percent unknown among all retained filings in each type; recorded context descriptors, including descriptive-only court level")
        fig, ax = plt.subplots(figsize=(13, 6))
        im = _heat(ax, cm, percent=True, annotate=True)
        fig.colorbar(im, ax=ax, label="Unknown among retained filings (%)")
        save(fig, "19_context_missingness", "coverage", "Unknown values in the recorded context descriptors", f"All {n:,} filtered filings, grouped by institution type. Blank and null labels are displayed as unknown. This panel describes recorded context; only configured context_features enter X. Court level is descriptive only. Excluded raw portal fields are not restored.")
        features = cfg["process_features"]
        summary = _feature_summary(landmarks, features)
        table("process_summary_by_population_origin", summary, "All eligible retained case-origins; exact observed quantiles, zeros and missing values, no row sampling")
        if len(summary):
            summary["group"] = summary.population_group.str.split("|").str[0] + " · day " + summary.origin_days.astype(str)
            missing = (summary.assign(percent=summary.missing / summary.n_origins * 100).pivot(index="feature", columns="group", values="percent").reindex(features))
            missing.index = [PROCESS_LABELS[x] for x in missing.index]
            fig, ax = plt.subplots(figsize=(16, 6))
            im = _heat(ax, missing, percent=True, annotate=True)
            fig.colorbar(im, ax=ax, label="Unknown case-origins (%)")
            save(fig, "20_process_missingness", "process", "Reconstructed process coverage by population and checkpoint", f"All {nlm:,} eligible retained case-origins. Each cell divides by that population/checkpoint's origin count. A filing can contribute once at each checkpoint; these denominators are not independent filings. Missing values are not replaced with zero for EDA.")
        else:
            summary["group"] = pd.Series(dtype=str)
        all_class_coverage = landmarks.groupby("case_classification")[features].agg(lambda x: x.isna().mean() * 100).reindex([x for x in class_order if x in set(landmarks.case_classification)])
        table("process_missingness_by_classification_all", _matrix_table(all_class_coverage, "case_classification"), "Unknown process values among all eligible case-origins of every represented classification; both checkpoints combined")
        if len(all_class_coverage):
            labelled = all_class_coverage.rename(columns=PROCESS_LABELS)
            paginated_heat(labelled, "21_classification_process_missingness", "process", "Process missingness in every eligible classification", "Percent unknown among eligible case-origins of the row's classification; checkpoints are combined for this descriptive coverage panel. Complete classification origin counts are saved alongside. No top-N classification truncation.", percent=True)
        lmcounts = landmarks.groupby(["case_classification", "origin_days"], dropna=False).size().rename("case_origins").reset_index()
        table("classification_origin_counts_all", lmcounts, "Denominators for complete classification process-coverage panels; every represented classification and checkpoint")
        histogram_rows, ecdf_rows, correlation_rows = [], [], []
        for origin, sample in landmarks.groupby("origin_days", sort=True):
            origin = int(origin)
            state_rows = []
            for feature in features:
                vals = pd.to_numeric(sample[feature], errors="raise")
                state_rows.append({"feature": feature, "missing": int(vals.isna().sum()), "zero": int(vals.eq(0).sum()), "positive": int(vals.gt(0).sum())})
            state = pd.DataFrame(state_rows).set_index("feature")
            table(f"process_value_states_day{origin}", state.reset_index(), f"All {len(sample)} eligible retained day-{origin} origins; missing + zero + positive equals the row denominator")
            fig, ax = plt.subplots(figsize=(13, 6))
            state.index = [PROCESS_LABELS[x] for x in state.index]
            (state / max(len(sample), 1) * 100).plot.barh(stacked=True, ax=ax, color=["#bcc5c7", "#d8bd7c", COLORS[0]])
            ax.set(xlim=(0, 100), xlabel="Eligible case-origins (%)", ylabel="")
            ax.legend(frameon=False, ncol=3)
            save(fig, f"22_process_states_day{origin}", "process", f"Missing, observed zero and positive values · day {origin}", f"All {len(sample):,} eligible retained day-{origin} origins. Each row sums to 100%. An observed zero is retained as a value; an unknown source/measurement remains missing. Refund is part of outflow, not a second amount to add to it.")
            feature_rows = math.ceil(len(features) / 2)
            fig_hist, axes_hist = plt.subplots(feature_rows, 2, figsize=(15, 3.75 * feature_rows), squeeze=False)
            fig_ecdf, axes_ecdf = plt.subplots(feature_rows, 2, figsize=(15, 3.75 * feature_rows), squeeze=False)
            for axes in (axes_hist, axes_ecdf):
                for unused in axes.flat[len(features):]:
                    unused.set_axis_off()
            for feature, axh, axe in zip(features, axes_hist.flat, axes_ecdf.flat):
                observed = pd.to_numeric(sample[feature], errors="raise").dropna().to_numpy(float)
                transformed = np.log1p(observed)
                edges = np.linspace(0, max(float(transformed.max()) if len(transformed) else 0, 1), 41)
                counts, _ = np.histogram(transformed, bins=edges)
                axh.stairs(counts, edges, fill=True, color=COLORS[0], alpha=.75)
                axh.set(title=PROCESS_LABELS[feature], xlabel="log(1 + recorded value)", ylabel="Observed case-origins")
                axh.yaxis.set_major_locator(MaxNLocator(integer=True))
                axh.text(.98, .95, f"observed {len(observed):,}\nmissing {int(sample[feature].isna().sum()):,}", transform=axh.transAxes, ha="right", va="top", fontsize=8)
                for i, count in enumerate(counts):
                    histogram_rows.append({"origin_days": origin, "feature": feature, "bin": i, "left_log1p": float(edges[i]), "right_log1p": float(edges[i+1]), "n": int(count), "observed_total": len(observed), "missing_total": int(sample[feature].isna().sum())})
                for pop, group in sample.groupby("population_group", sort=True):
                    values = pd.to_numeric(group[feature], errors="raise").dropna().to_numpy(float)
                    if not len(values):
                        continue
                    # Exact full-data empirical probabilities at deterministic
                    # quantile landmarks; a plotting reduction, never a sample.
                    values.sort()
                    indices = np.unique(np.linspace(0, len(values) - 1, min(401, len(values)), dtype=int))
                    knots = np.unique(values[indices])
                    probabilities = np.searchsorted(values, knots, side="right") / len(values)
                    axe.step(np.log1p(knots), probabilities, where="post", label=f"{str(pop).split('|')[0]} (n={len(values):,})", linewidth=1.5)
                    ecdf_rows.extend({"origin_days": origin, "population_group": pop, "feature": feature, "value": float(x), "ecdf": float(y), "observed_total": len(values)} for x, y in zip(knots, probabilities))
                axe.set(title=PROCESS_LABELS[feature], xlabel="log(1 + recorded value)", ylabel="Empirical cumulative fraction", ylim=(0, 1.02))
                axe.legend(frameon=False, fontsize=7)
            save(fig_hist, f"23_process_histograms_day{origin}", "process", f"All selected process distributions · day {origin}", f"All {len(sample):,} eligible retained day-{origin} origins; histogram counts use every observed value, including zero. All 40 bins span the full log(1+value) range; no tail clipping. Missing counts are separate. The transformed axes accommodate large monetary and count ranges.")
            save(fig_ecdf, f"24_process_population_ecdf_day{origin}", "process", f"Population comparison of every selected process value · day {origin}", "Each curve conditions on observed values within that population/checkpoint. Probabilities use every observed value; at most 401 deterministic rank knots draw each curve. This plotting reduction is not row sampling. Different coverage and filing mix can explain apparent differences; no causal court comparison.")
            training = sample[sample.partition.eq("train")]
            corr = training[features].astype(float).corr(method="spearman")
            joint = training[features].notna().astype(np.int64).T @ training[features].notna().astype(np.int64)
            for a in features:
                for b in features:
                    correlation_rows.append({"origin_days": origin, "feature_a": a, "feature_b": b, "spearman": corr.loc[a, b], "joint_observed_training_origins": int(joint.loc[a, b]), "training_origins": len(training)})
            fig, ax = plt.subplots(figsize=(13, 10))
            cmap = plt.colormaps["RdBu_r"].copy()
            cmap.set_bad("#e6e7e5")
            im = ax.imshow(np.ma.masked_invalid(corr.to_numpy()), vmin=-1, vmax=1, cmap=cmap)
            labels = [textwrap.fill(PROCESS_LABELS[x], 22) for x in features]
            ax.set_xticks(range(len(features)), labels, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(features)), labels, fontsize=8)
            for a in range(len(features)):
                for b in range(len(features)):
                    val = corr.iloc[a, b]
                    ax.text(b, a, "N/A" if pd.isna(val) else f"{val:.2f}", ha="center", va="center", fontsize=8, color="white" if pd.notna(val) and abs(val) > .65 else "#203047")
            fig.colorbar(im, ax=ax, label="Pairwise-observed Spearman correlation")
            save(fig, f"25_training_process_correlations_day{origin}", "process", f"Training-history dependence · day {origin}", f"Only {len(training):,} retained training case-origins; pairwise observed values, without imputation. Exact joint-observation counts are in the CSV. Grey/N/A includes constant or insufficiently observed pairs. Correlations describe dependence and are not feature-screening tests; populations are mixed in this panel.")
        table("process_histograms", pd.DataFrame(histogram_rows), "Full-value log1p histogram bins and observed/missing denominators for all selected process features")
        table("process_population_ecdf", pd.DataFrame(ecdf_rows), "Exact empirical full-data CDF probabilities at up to 401 deterministic rank knots per feature/population/origin; no sampled rows")
        table("training_process_correlations", pd.DataFrame(correlation_rows), "Pairwise observed training-only Spearman correlations and exact joint observed counts; no p-value selection")

    if any(item["count"] != item["expected"] for item in checks):
        raise AssertionError("Visual EDA complete-denominator check failed")
    if len(figures) != len({item["id"] for item in figures}):
        raise AssertionError("Visual EDA figure IDs are not unique")
    if any(not (out / source).is_file() for figure in figures for source in figure["source_tables"]):
        raise AssertionError("Visual EDA figure lacks its numerical source table")
    table("denominator_checks", pd.DataFrame(checks), "Complete-cohort grouping reconciliations; every expected count equals all retained filings")
    receipt = {"schema_version": 1, "status": "passed", "generated_utc": datetime.now(timezone.utc).isoformat(),
               "config_sha256": cfg["config_sha256"], "producer_sha256": sha256(Path(__file__)),
               "scope": "filtered full-study cohort; approved predictors plus outcome/registration/eligibility descriptors",
               "filtered_filings": n, "eligible_filings": int(outcomes.model_eligible.sum()), "eligible_case_origins": nlm,
               "classifications": len(classes), "classification_count_sum": int(classes.sum()),
               "observed_institution_name_type_pairs": int(outcomes.institution.nunique()),
               "all_classifications_drawn": True, "traffic_classifications_present": 0,
               "context_predictors": cfg['context_features'], "process_predictors": cfg['process_features'],
               "context_descriptors": CONTEXT,
               "source_files": sources, "supplied_frames": supplied, "input_frame_hashes": input_frame_hashes,
               "province_geometry": geometry_source,
               "figure_count": len(figures), "figures": figures, "tables": tables,
               "denominator_checks_passed": True, "database_read": False, "raw_portal_fields_read": False,
               "limitations": ["Retrospective collected cohort; historical source/label availability remains unverified", "Pending-derived censoring bounds are assumptions, not independently authenticated pending truth", "Office province and recorded court-name/type pairs are descriptive proxies; no national incidence or performance inference", "A filing can contribute at both checkpoints; case-origin counts are not independent filing counts", "Process summaries use observed values without imputation; missingness and zero remain distinct", "Every classification is retained across pages; no raw portal-field inventory or excluded predictor is restored"]}
    write_json(artifact_path(out, 'eda_receipt.json'), receipt)
    return receipt

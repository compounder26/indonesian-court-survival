"""Uncapped, fitting-only category encoding with bounded sparse rank diagnostics."""
from __future__ import annotations

from copy import copy
import numpy as np
import pandas as pd
from scipy import sparse


from .diagnostics import encoded_source, _blocks, _gvif

CONTEXT = ["court_type", "province", "court_class", "court_name", "case_classification"]
PROCESS = ["history_event_count_to_date", "past_scheduled_hearing_day_count",
    "earliest_day_recorded_judge_count", "all_ledger_income_idr_to_date",
    "all_ledger_outflow_idr_to_date", "all_ledger_transaction_count_to_date",
    "past_scheduled_hearing_row_count", "first_hearing_setting_delay_days"]
UNKNOWN = "__UNKNOWN__"


def labels(series):
    result = series.astype("string").fillna(UNKNOWN).astype(str)
    if (series.notna() & result.eq(UNKNOWN)).any():
        raise ValueError("Observed label collides with the missing-label state")
    return result


def centered_gram(x):
    x = sparse.csr_matrix(x)
    total = np.asarray(x.sum(axis=0)).ravel()
    gram = (x.T @ x).toarray() - np.outer(total, total) / x.shape[0]
    return (gram + gram.T) / 2


def rank_columns(gram, tolerance=1e-10):
    """Priority-preserving Cholesky on correlation; never build dense case rows.

    Input order preserves court type, province and court class contrasts before
    nested court identity. Exact dependent columns are recorded as aliases.
    """
    variance = np.diag(gram)
    variable = np.flatnonzero(variance > np.finfo(float).eps * max(1., variance.max(initial=0)))
    constant = sorted(set(range(len(gram))) - set(variable))
    if not len(variable):
        return np.array([], dtype=int), constant, []
    correlation = gram[np.ix_(variable, variable)] / np.sqrt(np.outer(variance[variable], variance[variable]))
    chol = np.zeros_like(correlation)
    retained, aliases = [], []
    for j in range(len(variable)):
        k = len(retained)
        residual = correlation[j, j] - chol[j, :k] @ chol[j, :k]
        if residual <= tolerance:
            aliases.append(int(variable[j]))
            continue
        chol[:, k] = (correlation[:, j] - chol[:, :k] @ chol[j, :k]) / np.sqrt(residual)
        retained.append(int(variable[j]))
    return np.asarray(retained, dtype=int), constant, aliases


class ExpandedEncoder:
    def __init__(self, arm="process"):
        if arm not in ("context", "process"):
            raise ValueError("Unknown information arm")
        self.arm = arm

    def fit(self, frame):
        if len(frame) < 2:
            raise ValueError("At least two fitting rows required")
        self.fields_ = CONTEXT + (PROCESS if self.arm == "process" else [])
        self.numeric_ = [f for f in self.fields_ if f in PROCESS and f != "earliest_day_recorded_judge_count"]
        self.categories_ = [f for f in self.fields_ if f not in self.numeric_]
        self.category_rules_ = {}
        self.raw_names_ = []
        for field in self.categories_:
            values = labels(frame[field])
            counts = values.value_counts().to_dict()
            levels = sorted(counts, key=lambda v: (-counts[v], v))
            reference = next((v for v in levels if v != UNKNOWN), UNKNOWN)
            self.category_rules_[field] = {"levels": levels, "reference": reference,
                "counts": {k: int(v) for k, v in counts.items()}, "pooled_training_rows": 0,
                "rule": "every observed fitting level retained; one reference; no pooling or cap"}
            self.raw_names_.extend(f"category__{field}={v}" for v in levels if v != reference)
        if self.numeric_:
            values = _numeric_values(frame, self.numeric_)
            missing = np.isnan(values)
            self.medians_ = np.array([np.median(v[~np.isnan(v)]) if np.isfinite(v).any() else 0. for v in values.T])
            self.indicator_indices_ = np.flatnonzero(missing.any(axis=0))
            imputed = np.where(missing, self.medians_, values)
            if len(self.indicator_indices_):
                imputed = np.column_stack([imputed, missing[:, self.indicator_indices_]])
            self.scales_ = imputed.std(axis=0)
            self.scales_[self.scales_ < 1e-12] = 1.
            self.raw_names_ += [f"numeric__{f}" for f in self.numeric_]
            self.raw_names_ += [f"missing__{self.numeric_[i]}" for i in self.indicator_indices_]
        raw = self._raw_transform(frame)
        gram = centered_gram(raw)
        self.indices_, constant, aliases = rank_columns(gram)
        self.names_ = [self.raw_names_[i] for i in self.indices_]
        self.constants_ = [self.raw_names_[i] for i in constant]
        self.aliases_ = [self.raw_names_[i] for i in aliases]
        self.fit_n_ = len(frame)
        return self

    def _raw_transform(self, frame):
        pieces = []
        n = len(frame)
        for field, rule in self.category_rules_.items():
            levels = [v for v in rule["levels"] if v != rule["reference"]]
            lookup = {v: i for i, v in enumerate(levels)}
            positions = labels(frame[field]).map(lookup).fillna(-1).to_numpy(dtype=int)
            rows = np.flatnonzero(positions >= 0)
            pieces.append(sparse.csr_matrix((np.ones(len(rows)), (rows, positions[rows])), shape=(n, len(levels))))
        if self.numeric_:
            values = _numeric_values(frame, self.numeric_)
            missing = np.isnan(values)
            values = np.where(missing, self.medians_, values)
            if len(self.indicator_indices_):
                values = np.column_stack([values, missing[:, self.indicator_indices_]])
            pieces.append(sparse.csr_matrix(values / self.scales_))
        return sparse.hstack(pieces, format="csr") if pieces else sparse.csr_matrix((n, 0))

    def transform(self, frame, fields=None):
        x = self._raw_transform(frame)[:, self.indices_]
        if fields is not None:
            x = x[:, [i for i, n in enumerate(self.names_) if encoded_source(n) in fields]]
        return sparse.csr_matrix(x)

    def subset(self, fields, gram):
        """Re-rank frozen raw columns after source blocks are removed.

        An alias supplied by a removed block must become available again; e.g.
        court-only models need all court contrasts after province is removed.
        Dictionaries, references, imputation and scales are never refitted here.
        """
        selected = copy(self)
        positions = [i for i,n in enumerate(self.raw_names_) if encoded_source(n) in fields]
        indices, constants, aliases = rank_columns(gram[np.ix_(positions, positions)])
        selected.indices_ = np.asarray([positions[i] for i in indices],dtype=int)
        selected.names_ = [self.raw_names_[i] for i in selected.indices_]
        selected.constants_ = [self.raw_names_[positions[i]] for i in constants]
        selected.aliases_ = [self.raw_names_[positions[i]] for i in aliases]
        selected.selected_fields_ = list(fields)
        return selected

    def unseen_counts(self, frame):
        return {f: int((~labels(frame[f]).isin(r["levels"])).sum()) for f, r in self.category_rules_.items()}

    def metadata(self):
        return {"source_features": getattr(self,"selected_fields_",self.fields_), "numeric_features": self.numeric_,
            "categorical": self.category_rules_, "effective_features": self.names_,
            "dropped_constant_columns": self.constants_, "dropped_aliases": self.aliases_,
            "rank_rule": "priority-preserving centered sparse Gram Cholesky; tolerance 1e-10",
            "numeric_scaling": "fitting SD, no centering; log1p ledger amounts; median imputation; explicit missingness",
            "unseen_handling": "reference encoding; unseen counts reported separately",
            "fit_n": self.fit_n_}


def gram_diagnostics(x, names):
    """Equivalent to existing dense-design diagnostics, using only a p×p Gram."""
    names = list(names)
    gram = centered_gram(x)
    if not names:
        return {"gvif": _gvif(np.empty((0, 0)), {}), "vif": pd.DataFrame(columns=["encoded_feature", "source_feature", "vif"]),
            "condition": pd.DataFrame(columns=["component", "eigenvalue", "condition_index"])}
    sd = np.sqrt(np.diag(gram))
    if (sd <= 0).any():
        raise ValueError("Constant column in selected design")
    correlation = gram / np.outer(sd, sd)
    eigenvalues = np.linalg.eigvalsh(correlation)
    if eigenvalues[0] <= np.finfo(float).eps * len(names) * eigenvalues[-1]:
        raise ValueError("Selected design is singular")
    inverse = np.linalg.inv(correlation)
    vif = pd.DataFrame({"encoded_feature": names, "source_feature": [encoded_source(n) for n in names], "vif": np.maximum(1., np.diag(inverse))})
    groups = grouped_gvif(correlation, names, inverse)
    condition = pd.DataFrame({"component": np.arange(1, len(names) + 1), "eigenvalue": eigenvalues,
        "condition_index": np.sqrt(eigenvalues[-1] / eigenvalues)})
    return {"vif": vif, "gvif": groups, "condition": condition}


def grouped_gvif(correlation, names, inverse=None):
    """Jacobi determinant identity avoids one huge complement determinant/block."""
    inverse = np.linalg.inv(correlation) if inverse is None else inverse
    rows = []
    for field, positions in _blocks(names).items():
        left = np.linalg.slogdet(correlation[np.ix_(positions, positions)])
        right = np.linalg.slogdet(inverse[np.ix_(positions, positions)])
        if left[0] <= 0 or right[0] <= 0:
            raise ValueError("Grouped GVIF requires positive definite blocks")
        logvalue = max(0., left[1] + right[1])
        rows.append(dict(source_feature=field, df=len(positions),
            gvif=float(np.exp(logvalue)) if logvalue < 709 else np.inf,
            adjusted_gvif=float(np.exp(logvalue / (2 * len(positions)))),
            vif_equivalent=float(np.exp(logvalue / len(positions)))))
    return pd.DataFrame(rows)

LOG_AMOUNTS = ("all_ledger_income_idr_to_date", "all_ledger_outflow_idr_to_date")

def _numeric_values(frame, columns):
    values = frame[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Numeric predictors must be finite or missing")
    for i, name in enumerate(columns):
        if name in LOG_AMOUNTS:
            if np.any(values[:, i] < 0):
                raise ValueError(f"Declared log1p predictor {name} must be nonnegative")
            values[:, i] = np.log1p(values[:, i])
    return values


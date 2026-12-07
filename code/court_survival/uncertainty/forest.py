"""Lossless daily survival inference state for fitted native survival forests.

Only split routing and leaf survival changes are retained. This module performs
no fitting and supplies no confidence-interval construction by itself.
"""
from __future__ import annotations

import numpy as np


def pack_forest(estimator, times) -> dict:
    """Export positive, increasing integer days, within native support and 180.

    Thresholds and survival values retain float64 precision. Time positions use
    uint8 because at most 180 requested integer days can pass the domain checks.
    The returned dictionary contains only arrays and scalar metadata.
    """
    days = np.asarray(times)
    if (days.ndim != 1 or not len(days) or days.dtype.kind not in "iuf"
            or not np.isfinite(days).all() or np.any(days != np.floor(days))
            or np.any(days < 1) or np.any(days > 180) or np.any(np.diff(days) <= 0)):
        raise ValueError("Forest target days must be increasing integers from 1 to 180.")
    if not hasattr(estimator, "estimators_") or not len(estimator.estimators_):
        raise ValueError("A fitted survival forest is required.")
    if estimator.low_memory:
        raise ValueError("A low-memory forest has no exportable survival functions.")
    support = np.asarray(estimator.unique_times_)
    if days[-1] > support[-1]:
        raise ValueError("Forest target days exceed the native observed time support.")
    query = np.searchsorted(support, days, side="right") - 1
    parts = {key: [] for key in ("roots", "left", "right", "feature", "threshold", "leaf_idx")}
    change_days, change_values, change_counts = [], [], []
    node_offset = leaf_offset = 0
    for model in estimator.estimators_:
        tree = model.tree_
        node_ids = np.arange(tree.node_count)
        leaves = tree.children_left == -1
        if node_offset + tree.node_count > np.iinfo(np.int32).max:
            raise ValueError("Forest exceeds the compact node-index limit.")
        parts["roots"].append(node_offset)
        for key, children in (("left", tree.children_left), ("right", tree.children_right)):
            parts[key].append(np.where(leaves, node_ids + node_offset, children + node_offset).astype(np.int32))
        parts["feature"].append(tree.feature.astype(np.int32))
        parts["threshold"].append(tree.threshold.astype(np.float64, copy=True))
        lookup = np.full(tree.node_count, -1, np.int32)
        lookup[leaves] = np.arange(np.sum(leaves)) + leaf_offset
        parts["leaf_idx"].append(lookup)
        values = tree.value[leaves, :, 1]
        values = np.where(query[None, :] >= 0, values[:, np.maximum(query, 0)], 1.)
        changed = np.concatenate((values[:, :1] != 1., values[:, 1:] != values[:, :-1]), axis=1)
        leaf, position = np.nonzero(changed)
        change_days.append(position.astype(np.uint8))
        change_values.append(values[leaf, position])
        change_counts.append(np.bincount(leaf, minlength=len(values)))
        node_offset += tree.node_count
        leaf_offset += int(np.sum(leaves))
    packed = {key: np.array(value, np.int32) if key == "roots" else np.concatenate(value)
              for key, value in parts.items()}
    table, indices = np.unique(np.concatenate(change_values), return_inverse=True)
    offsets = np.r_[0, np.cumsum(np.concatenate(change_counts))]
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("Forest exceeds the compact survival-change index limit.")
    packed.update(change_offsets=offsets.astype(np.int32), change_days=np.concatenate(change_days),
                  value_table=table, value_index=indices.astype(np.uint16 if len(table) <= 65536 else np.uint32),
                  times=days.astype(np.int16), schema_version=1, n_features=int(estimator.n_features_in_),
                  n_trees=len(estimator.estimators_), support_end=float(support[-1]),
                  computational_zero_column=bool(estimator.n_features_in_ == 1 and np.all(packed["feature"] < 0)))
    return packed


def _leaf_curves(packed, leaves):
    width = len(packed["times"])
    if not len(packed["value_table"]):
        return np.ones((len(leaves), width))
    starts = packed["change_offsets"][leaves]
    stops = packed["change_offsets"][leaves + 1]
    indices = starts[:, None] + np.arange(int(np.max(stops - starts)))
    valid = indices < stops[:, None]
    rows = np.broadcast_to(np.arange(len(leaves))[:, None], indices.shape)[valid]
    positions = indices[valid]
    steps = np.zeros((len(leaves), width), np.int32)
    steps[rows, packed["change_days"][positions]] = positions + 1
    np.maximum.accumulate(steps, axis=1, out=steps)
    values = packed["value_table"][packed["value_index"][np.maximum(steps - 1, 0)]]
    return np.where(steps == 0, 1., values)


def predict_forest(packed, x) -> np.ndarray:
    """Predict encoded profiles using bounded batches of tree/profile routes.

    Dense and scipy sparse two-dimensional inputs are accepted. A zero-column
    input is safe only for the single dummy-column, feature-independent forest.
    At most 64 profiles are materialized at once; no profile-by-all-nodes array
    is constructed. Native trees compare float32 inputs to float64 thresholds.
    """
    if packed.get("schema_version") != 1:
        raise ValueError("Unsupported compact forest schema.")
    if not hasattr(x, "shape"):
        x = np.asarray(x)
    if len(x.shape) != 2:
        raise ValueError("Encoded forest input must be two-dimensional.")
    dummy = x.shape[1] == 0 and packed["computational_zero_column"]
    if x.shape[1] != packed["n_features"] and not dummy:
        raise ValueError("Encoded input has the wrong forest feature count.")
    result = np.empty((x.shape[0], len(packed["times"])), np.float64)
    for start in range(0, x.shape[0], 64):
        chunk = x[start:start + 64]
        if dummy:
            profiles = np.zeros((chunk.shape[0], 1), np.float32)
        else:
            if hasattr(chunk, "toarray"):
                chunk = chunk.toarray()
            with np.errstate(over="ignore", invalid="ignore"):
                profiles = np.asarray(chunk, dtype=np.float32)
        if not np.isfinite(profiles).all():
            raise ValueError("Encoded forest profiles must be finite float32 values.")
        count = len(profiles)
        nodes = np.repeat(packed["roots"], count)
        rows = np.tile(np.arange(count), packed["n_trees"])
        active = packed["feature"][nodes] >= 0
        while np.any(active):
            selected = nodes[active]
            go_left = profiles[rows[active], packed["feature"][selected]] <= packed["threshold"][selected]
            nodes[active] = np.where(go_left, packed["left"][selected], packed["right"][selected])
            active = packed["feature"][nodes] >= 0
        curves = _leaf_curves(packed, packed["leaf_idx"][nodes])
        result[start:start + count] = curves.reshape(packed["n_trees"], count, -1).sum(axis=0) / packed["n_trees"]
    return result

"""Small numerical/provenance helpers shared by the pooled workflow."""
import hashlib
import json
import numpy as np

def _json_safe(value):
    """Convert NumPy scalars/nonfinite values before producing strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _bh_adjust(values):
    """Benjamini-Hochberg adjustment over only the supplied finite family."""
    values = np.asarray(values, dtype=float)
    answer = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return answer
    if np.any((values[valid] < 0) | (values[valid] > 1)):
        raise ValueError("Nominal p values must lie in [0, 1]")
    order = valid[np.argsort(values[valid], kind="stable")]
    adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
    answer[order] = np.clip(np.minimum.accumulate(adjusted[::-1])[::-1], 0, 1)
    return answer


def signature(value):
    return hashlib.sha256(json.dumps(_json_safe(value), sort_keys=True, default=str).encode()).hexdigest()

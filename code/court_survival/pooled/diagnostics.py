"""Whole-predictor encoding blocks and generalized VIF."""
import numpy as np
import pandas as pd

def encoded_source(name):
    prefix, sep, remainder = str(name).partition('__')
    if sep and prefix in ('numeric', 'missing', 'category'):
        return remainder.split('=', 1)[0] if prefix == 'category' else remainder
    return None


def _blocks(names):
    result = {}
    for i, name in enumerate(names):
        feature = encoded_source(name)
        if feature is None:
            raise ValueError(f'Unrecognized predictor encoding {name}')
        result.setdefault(feature, []).append(i)
    return result


def _gvif(correlation, blocks):
    def logdet(indices):
        if not indices:
            return 0.
        sign, value = np.linalg.slogdet(correlation[np.ix_(indices, indices)])
        if sign <= 0 or not np.isfinite(value):
            raise ValueError('GVIF requires positive definite, rank-clean correlation')
        return value
    all_indices = list(range(len(correlation)))
    total = logdet(all_indices)
    rows = []
    for feature, positions in blocks.items():
        complement = [i for i in all_indices if i not in positions]
        value = max(0., logdet(positions) + logdet(complement) - total)
        rows.append({'source_feature': feature, 'df': len(positions),
            'gvif': float(np.exp(value)) if value < 709 else np.inf,
            'adjusted_gvif': float(np.exp(value / (2 * len(positions)))),
            'vif_equivalent': float(np.exp(value / len(positions)))})
    return pd.DataFrame(rows, columns=['source_feature', 'df', 'gvif', 'adjusted_gvif', 'vif_equivalent'])


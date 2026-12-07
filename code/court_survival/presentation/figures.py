"""Retained-cohort descriptions using scikit-survival's public estimators."""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from sksurv import __version__
from sksurv.compare import compare_survival
from sksurv.nonparametric import kaplan_meier_estimator, nelson_aalen_estimator
from sksurv.util import Surv

from court_survival.runtime import ROOT
from court_survival.pooled.utils import _bh_adjust

COURTS = ('PA', 'PN', 'MS', 'PTUN', 'DILMIL')
SCOPE = 'Unique retained filings at checkpoints 15-60; retrospective selection'


def describe_complete(outcomes=None, *, output=None):
    """Save KM/NA curves and global/pairwise tests between court types.

    Each filing appears once. Membership uses information after registration;
    these are descriptive registration-clock curves, not prospective estimates.
    Nelson–Aalen estimates H(t); exp(-H(t)) permits comparison with KM S(t).
    """
    import matplotlib.pyplot as plt
    if outcomes is None:
        from court_survival.pooled.training import expanded_config
        from court_survival.pooled.display import load_cohorts
        outcomes, _, _, _ = load_cohorts(expanded_config())
    output = ROOT / 'outputs' if output is None else output
    (output / 'figures').mkdir(parents=True, exist_ok=True)
    (output / 'tables').mkdir(parents=True, exist_ok=True)
    summaries, risks, curves, hazards = [], [], [], []
    fig, ax = plt.subplots(figsize=(10, 5.5))
    na_fig, (hazard_ax, survival_ax) = plt.subplots(1, 2, figsize=(13, 5.2))
    for court in COURTS:
        group = outcomes.loc[outcomes.court_type.eq(court)]
        if group.empty:
            summaries.append(dict(court_type=court, n=0, events=0, median_days=np.nan))
            continue
        event = group.event_observed.to_numpy(bool)
        duration = group.duration_days.to_numpy(float)
        time, survival, interval = kaplan_meier_estimator(event, duration, conf_type='log-log')
        na_time, hazard = nelson_aalen_estimator(event, duration)
        median = time[survival <= .5]
        summaries.append(dict(court_type=court, n=len(group), events=int(event.sum()),
                              median_days=float(median[0]) if len(median) else np.nan))
        x, s = np.r_[0., time], np.r_[1., survival]
        color = ax.step(x, s, where='post', label=f'{court} (n={len(group):,})')[0].get_color()
        ax.fill_between(time, interval[0], interval[1], step='post', color=color, alpha=.1)
        hazard_ax.step(np.r_[0., na_time], np.r_[0., hazard], where='post', color=color, label=court)
        survival_ax.step(x, s, where='post', color=color, label=f'{court} KM')
        survival_ax.step(np.r_[0., na_time], np.r_[1., np.exp(-hazard)], where='post',
                         linestyle='--', color=color, label=f'{court} exp(−NA)')
        curves.append(pd.DataFrame(dict(day=time, survival=survival,
                                        lower=interval[0], upper=interval[1], court_type=court)))
        hazards.append(pd.DataFrame(dict(day=na_time, cumulative_hazard=hazard,
                                         survival=np.exp(-hazard), court_type=court)))
        for day in (0, 30, 60, 90, 180, 270):
            risks.append(dict(court_type=court, day=day, n_at_risk=int((duration >= day).sum())))
    ax.set(xlim=(0, 270), ylim=(0, 1.02), xlabel='Days since registration',
           ylabel='Kaplan–Meier survival S(t)', title='Filings retained at one or more checkpoints 15–60')
    hazard_ax.set(xlim=(0, 270), xlabel='Days since registration', ylabel='Nelson–Aalen H(t)',
                  title='Cumulative hazard by court type')
    survival_ax.set(xlim=(0, 270), ylim=(0, 1.02), xlabel='Days since registration',
                    ylabel='Survival probability', title='KM (solid) versus exp(−NA) (dashed)')
    for axis in (ax, hazard_ax, survival_ax):
        axis.grid(alpha=.15)
        if curves:
            axis.legend(fontsize=8)
    for figure, name in [(fig, 'waiting_curves'), (na_fig, 'nelson_aalen_curves')]:
        figure.tight_layout()
        figure.savefig(output / 'figures' / f'{name}.png', dpi=150)
        plt.close(figure)

    tests, group_stats = [], pd.DataFrame()
    present = [court for court in COURTS if outcomes.court_type.eq(court).any()]
    comparisons = [('Global: all court types', present)] if len(present) > 1 else []
    comparisons += [(f'{a} versus {b}', [a, b]) for a, b in combinations(present, 2)]
    for label, courts in comparisons:
        group = outcomes.loc[outcomes.court_type.isin(courts)]
        target = Surv.from_arrays(group.event_observed.to_numpy(bool), group.duration_days.to_numpy(float))
        try:
            statistic, p_value, stats, _ = compare_survival(target, group.court_type.to_numpy(), return_stats=True)
            if label.startswith('Global'):
                group_stats = stats.rename_axis('court_type').reset_index()
            status = 'estimated'
        except (ValueError, np.linalg.LinAlgError) as exc:
            statistic = p_value = np.nan
            status = f'unavailable: {exc}'
        tests.append(dict(comparison=label, n=len(group), df=len(courts)-1,
                          statistic=statistic, p_value=p_value, status=status))
    tests = pd.DataFrame(tests, columns=['comparison', 'n', 'df', 'statistic', 'p_value', 'status'])
    tests['pairwise_bh_adjusted_p'] = np.nan
    pairwise = ~tests.comparison.str.startswith('Global')
    tests.loc[pairwise, 'pairwise_bh_adjusted_p'] = _bh_adjust(tests.loc[pairwise, 'p_value'])
    tables = dict(km_summary=pd.DataFrame(summaries), km_risk_table=pd.DataFrame(risks),
                  km_curves=pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
                  nelson_aalen_curves=pd.concat(hazards, ignore_index=True) if hazards else pd.DataFrame(),
                  descriptive_logrank=tests, logrank_group_statistics=group_stats)
    for name, frame in tables.items():
        frame.to_csv(output / 'tables' / f'{name}.csv', index=False)
        (output / 'tables' / f'{name}.json').write_text(json.dumps(dict(
            scope=SCOPE, rows=len(frame), library='scikit-survival', version=__version__,
            logrank_groups='court_type', multiple_testing='BH across pairwise comparisons only')),
            encoding='utf-8')
    return tables

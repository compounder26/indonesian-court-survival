import numpy as np
import pandas as pd
from court_survival.pooled.comparisons import paired_curve_bootstrap
from court_survival.pooled.metrics import brier_curve


def test_aggregated_bootstrap_matches_explicit_court_resampling_with_ties():
    frame=pd.DataFrame(dict(case_id=list(map(str,range(12))),court_type="PA",
        court_name=np.repeat(["a","b","c"],4),
        event=[True,False,True,True]*3,residual_days=[2.,2.,5.,12.,3.,4.,8.,13.,2.,6.,9.,14.]))
    times=np.arange(1.,11.)
    context=np.exp(-times[None,:]/np.linspace(5,15,12)[:,None])
    process=np.exp(-times[None,:]/np.linspace(7,18,12)[:,None])
    cfg=dict(seed=8,resources=dict(bootstrap_replicates=12),
             support=dict(min_effective_n=0,minimum_G=.001,max_ipcw_weight=1000,min_courts=2))
    result=paired_curve_bootstrap(frame,context,process,times,cfg,window=10,return_draws=True)
    for i,multiplicity in enumerate(result["multiplicity"]):
        positions=np.concatenate([np.tile(np.flatnonzero(frame.court_name.eq(c)),int(k))
                                  for c,k in zip(["a","b","c"],multiplicity)])
        sample=frame.iloc[positions]
        a=brier_curve(sample,sample,context[positions],times,cfg)
        b=brier_curve(sample,sample,process[positions],times,cfg)
        np.testing.assert_allclose(result["draws"][i],a.brier-b.brier,atol=1e-14)


def test_zero_bootstrap_draws_reports_unavailable_intervals():
    frame=pd.DataFrame(dict(case_id=["a","b"],court_type="PA",court_name=["a","b"],
        event=[True,False],residual_days=[2.,12.]))
    times=np.arange(1.,11.)
    probability=np.full((2,10),.5)
    result=paired_curve_bootstrap(frame,probability,probability,times,
        dict(resources=dict(bootstrap_replicates=0),support=dict(min_effective_n=0)),window=10)
    assert not result["summary"]["supported"]
    assert result["daily"].lower.isna().all()

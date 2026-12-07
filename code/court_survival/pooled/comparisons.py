"""Paired whole-court probability-error contrasts with reverse-KM reweighting."""
import math
import numpy as np
import pandas as pd
from .metrics import brier_curve, survival_target


def paired_curve_bootstrap(frame, context, process, times, cfg, *, window, return_draws=False):
    """Context minus process; exact aggregation avoids resampling huge curves.

    Case rows are aggregated by court and event time before drawing courts.
    Each draw re-estimates reverse-KM G, with event-before-censor tie handling.
    Draw uncertainty is conditional on the fitted and selected estimators.
    """
    times=np.asarray(times,float)
    y=survival_target(frame)
    identity=frame.court_type.astype(str)+"|"+frame.court_name.astype(str)
    codes, courts=pd.factorize(identity,sort=True)
    unique, positions=np.unique(y["time"],return_inverse=True)
    n_courts, nt, nq=len(courts),len(unique),len(times)
    counts=np.zeros((n_courts,nt)); events=np.zeros_like(counts)
    np.add.at(counts,(codes,positions),1.)
    np.add.at(events,(codes,positions),y["event"].astype(float))
    event_times=np.flatnonzero((unique<=times[-1]) & (events.sum(axis=0)>0))
    event_lookup={position:i for i,position in enumerate(event_times)}
    loss=np.zeros((n_courts,len(event_times),nq))
    event_difference=context**2-process**2
    active=y["event"] & (y["time"]<=times[-1])
    for index in np.flatnonzero(active):
        loss[codes[index],event_lookup[positions[index]]] += event_difference[index]*(times>=y["time"][index])
    controls=np.zeros((n_courts,nq))
    control_difference=(1-context)**2-(1-process)**2
    np.add.at(controls,codes,control_difference*(y["time"][:,None]>times))
    trials=int(cfg.get("resources",{}).get("bootstrap_replicates",200))
    minimum=max(2,int(cfg.get("support",{}).get("min_courts",5)))
    seed=int(cfg.get("seed",20261022))
    rng=np.random.default_rng(seed)
    multiplicity=np.zeros((trials,n_courts))
    for i in range(trials):
        multiplicity[i]=np.bincount(rng.integers(0,n_courts,n_courts),minlength=n_courts)
    sampled=multiplicity@counts
    deaths=multiplicity@events
    risk=np.cumsum(sampled[:,::-1],axis=1)[:,::-1]
    denominator=risk-deaths
    censor=sampled-deaths
    factors=1-np.divide(censor,denominator,out=np.zeros_like(censor),where=denominator>0)
    g=np.cumprod(factors,axis=1)
    j=np.searchsorted(unique,times,side="right")-1
    gh=np.where(j[None,:]>=0,g[:,np.maximum(j,0)],1.)
    ge=g[:,event_times]
    numerators=(multiplicity@loss.reshape(n_courts,-1)).reshape(trials,len(event_times),nq)
    event_terms=np.sum(numerators/np.maximum(ge[:,:,None],1e-12),axis=1)
    control_terms=(multiplicity@controls)/np.maximum(gh,1e-12)
    sizes=sampled.sum(axis=1)
    draws=(event_terms+control_terms)/sizes[:,None]
    policy=cfg.get("support",{})
    event_min=np.ones((trials,nq))
    for k,t in enumerate(times):
        used=(unique[event_times]<=t)[None,:] & (deaths[:,event_times]>0)
        event_min[:,k]=np.where(used,ge,1.).min(axis=1,initial=1.)
    minimum_g=np.minimum(gh,event_min)
    after=np.cumsum(sampled,axis=1)
    n_controls=sizes[:,None]-np.where(j[None,:]>=0,after[:,np.maximum(j,0)],0.)
    inv_ge=np.divide(deaths[:,event_times],np.maximum(ge,1e-12))
    inv_ge2=np.divide(deaths[:,event_times],np.maximum(ge,1e-12)**2)
    event_mask=unique[event_times,None]<=times[None,:]
    sum_w=inv_ge@event_mask+n_controls/np.maximum(gh,1e-12)
    sum_w2=inv_ge2@event_mask+n_controls/np.maximum(gh,1e-12)**2
    effective=np.divide(sum_w**2,sum_w2,out=np.zeros_like(sum_w),where=sum_w2>0)
    last=np.max(np.where(sampled>0,unique[None,:],0.),axis=1)
    supported=(minimum_g>=policy.get("minimum_G",.1)) & (1/np.maximum(minimum_g,1e-12)<=policy.get("max_ipcw_weight",10))
    supported &= effective>=policy.get("min_effective_n",20)
    supported &= times[None,:]<last[:,None]
    if n_courts<minimum or trials<2:supported[:]=False
    left=brier_curve(frame,frame,context,times,cfg)
    right=brier_curve(frame,frame,process,times,cfg)
    point=left.brier.to_numpy()-right.brier.to_numpy()
    daily=[]
    threshold=math.ceil(.8*trials)
    for k,t in enumerate(times):
        valid=draws[supported[:,k],k]
        available=trials>=2 and len(valid)>=threshold and np.isfinite(point[k])
        bounds=np.quantile(valid,[.025,.975]) if available else [np.nan,np.nan]
        daily.append(dict(time=t,difference=point[k],lower=bounds[0],upper=bounds[1],
            supported=available,successful_resamples=len(valid)))
    selected=times<=window
    good=supported[:,selected].all(axis=1)
    ibs_draws=np.trapezoid(draws[good][:,selected],times[selected],axis=1)/(window-1)
    available=trials>=2 and len(ibs_draws)>=threshold and np.isfinite(point[selected]).all()
    bounds=np.quantile(ibs_draws,[.025,.975]) if available else [np.nan,np.nan]
    summary=dict(delta_ibs=float(np.trapezoid(point[selected],times[selected])/(window-1)),
        lower=bounds[0],upper=bounds[1],supported=bool(available),n=len(frame),n_courts=n_courts,
        successful_resamples=int(good.sum()),requested_resamples=trials,
        difference_direction="context_minus_process; positive favors process",
        uncertainty_scope="paired whole courts; frozen fits; evaluation G re-estimated each draw; pointwise 95% intervals")
    result=dict(summary=summary,daily=pd.DataFrame(daily))
    if return_draws:result.update(draws=draws,multiplicity=multiplicity,supported_draws=supported)
    return result

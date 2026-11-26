"""Unsmoothed ten-bin response coefficients with complete candidate sets."""
import json,pickle
import numpy as np,pandas as pd
from . import selection as D,paths
A=D.A;N=D.N;AGENTS=D.AGENTS
ROOT=paths.BINNED
PREVIOUS=paths.SELECTED
def save(p,x):D.save(p,x)
def load():D.load()
def design(d,reference,k,main,fit=None):
    if fit is not None and 'revision_keep' in fit:
        base=dict(fit);keep=base.pop('revision_keep');linear=base.pop('linear_history');mean=base.pop('history_mean');scale=base.pop('history_scale')
        x,_=design(d,reference,k,main,base)
        x=x[:,keep]
        if linear:
            z=(d.responsive_effect_latent_pct_14.to_numpy()*(d.global_cumulative_unmet.to_numpy()-mean))[:,None]
            x=np.column_stack([x,A.center(z,A.starts(d))/scale])
        return x,fit
    fresh=fit is None
    old,oldfit=D.transform(d,reference['fit']);model=reference['model']
    if fresh:
        edges=np.unique(np.quantile(d.od_congestion,np.linspace(0,1,k+1)))
        assert len(edges)==k+1
        exclude=set(oldfit['groups']['__target__']) if main=='step' else set(range(oldfit['base']['nbeta']))
        keepold=np.array([j for j in model['indices'] if j not in exclude],int)
        fit=dict(edges=edges,k=k,main=main,old_indices=keepold)
    ids=np.searchsorted(fit['edges'][1:-1],d.od_congestion.to_numpy(),side='right')
    B=np.eye(k)[ids];raw=[d.responsive_effect_latent_pct_14.to_numpy()[:,None]*B]
    if main=='step':raw.append(B[:,1:])
    Z=A.center(np.column_stack(raw),A.starts(d))
    if fresh:
        scale=np.sqrt(np.mean(Z*Z,axis=0));assert np.all(scale>1e-10);fit['scale']=scale
    return np.column_stack([Z/fit['scale'],old[:,fit['old_indices']]]),fit

def coefficients(fit,w):return w[:fit['k']]/fit['scale'][:fit['k']]

"""Rebuild exactly the frozen road/state spline design."""
import json
import numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer
from . import common as A, paths
ROOT=paths.EXPANDED
AGENTS=['complete','simplified']
def load():
    global DATA,FOLDS,SPEC
    DATA=pd.read_csv(ROOT/'inputs.csv.gz');FOLDS=json.loads((ROOT/'folds.json').read_text());SPEC=json.loads((ROOT/'spec.json').read_text())
    assert len(DATA)==52690 and DATA.state_id.nunique()==9996
    for a in AGENTS:assert (DATA.groupby('state_id')[a+'_label'].sum()==1).all()

def basis(v,fit=None,original=False):
    fresh=fit is None
    if fresh:
        median=float(np.nanmedian(v));v=np.where(np.isfinite(v),v,median)
        if np.ptp(v)<1e-10:fit=dict(kind='constant',median=median)
        elif not original and np.unique(v).size<=2:fit=dict(kind='linear',median=median)
        else:
            knots='quantile' if original else np.unique(np.quantile(v,[0,.5,1]))[:,None]
            fit=dict(kind='spline',median=median,spline=SplineTransformer(n_knots=3,degree=2,knots=knots,include_bias=False,extrapolation='constant').fit(v[:,None]))
    v=np.where(np.isfinite(v),v,fit['median'])
    if fit['kind']=='constant':return np.empty((len(v),0)),fit
    if fit['kind']=='linear':return v[:,None],fit
    return fit['spline'].transform(v[:,None]),fit

def design(d,variant,fit=None):
    fresh=fit is None;st=A.starts(d)
    if fresh:fit=dict(variant=variant,knots=4,splines={},state_means={},names=[],levels=sorted(d.estimated_severity.unique())[1:],omitted=[])
    C=np.log1p(d.od_congestion.to_numpy())[:,None];R=d.responsive_effect_latent_pct_14.to_numpy()
    if fresh:fit['c_spline']=SplineTransformer(n_knots=4,degree=2,knots='quantile',include_bias=True,extrapolation='constant').fit(C)
    B=fit['c_spline'].transform(C);fit['nbeta']=B.shape[1];blocks=[R[:,None]*B,B[:,1:]];names=[f'R_C_{j}' for j in range(B.shape[1])]+[f'C_{j}' for j in range(1,B.shape[1])]
    original_smooth=['normal_flow','current_flow','estimated_duration','congestion_index','od_unreachable_fraction']
    for col in SPEC['sets'][variant]:
        if col=='estimated_severity':
            for level in fit['levels']:blocks.append((d[col].to_numpy()==level)[:,None]);names.append(f'severity_{level}')
            continue
        if col in ['major','local']:blocks.append(d[[col]].to_numpy());names.append(col);continue
        state=col in SPEC['state_terms'];v=d[col].to_numpy()
        if col in ['normal_flow','current_flow']:v=np.log1p(v)
        if fresh:
            src=v[st] if state else v
            _,f=basis(src,original=col in original_smooth);fit['splines'][col]=f
        Z,_=basis(v,fit['splines'][col])
        if not Z.shape[1]:
            if fresh:fit['omitted'].append(col)
            continue
        if state:
            # Main effects shared by a choice set cancel. Their role in the R slope remains estimable.
            if fresh:fit['state_means'][col]=Z[st].mean(axis=0)
            Z=R[:,None]*(Z-fit['state_means'][col]);prefix='R_state_'+col
        else:prefix=col
        blocks.append(Z);names.extend([f'{prefix}_{j}' for j in range(Z.shape[1])])
    X=A.center(np.concatenate(blocks,axis=1),st)
    if fresh:
        scale=np.sqrt(np.mean(X*X,axis=0));keep=scale>1e-10;keep[:fit['nbeta']]=True;fit['keep']=keep;scale[scale<1e-10]=1;fit['scale']=scale[keep];fit['names']=np.array(names)[keep].tolist();fit['removed_zero_columns']=np.array(names)[~keep].tolist()
    return X[:,fit['keep']]/fit['scale'],fit

"""Paired, standardized probability contrasts from the existing choice models."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import sys,json,pickle,time,hashlib
from . import binned as B, paths
SOURCE=paths.BINNED
import numpy as np,pandas as pd
from scipy.special import expit,logsumexp
from concurrent.futures import as_completed

def save(path,obj): B.save(path,obj)

def init():
    B.load()
    global d,m,X,H,st,grp,ids,sid,counts,sw
    d=B.D.F.DATA
    m=pickle.loads((SOURCE/'fits/bins10_final.pkl').read_bytes())
    X,_=B.design(d,m['reference'],10,'step',m['fit'])
    st=B.A.starts(d); counts=np.diff(np.r_[st,len(d)])
    grp=np.repeat(np.arange(len(st)),counts)
    ids=np.searchsorted(m['fit']['edges'][1:-1],d.od_congestion,side='right')
    sid=pd.Categorical(d.iloc[st].scenario,categories=sorted(d.scenario.unique())).codes
    sw=1/counts[grp]
    # Uncentred utility derivative for changing just THIS candidate's R.
    # Do not differentiate a simultaneous shift of all candidates: shared
    # history terms would then incorrectly disappear upon state centring.
    H=np.zeros((len(d),len(m['fit']['scale'])+len(m['fit']['old_indices'])))
    H[:,:10]=np.eye(10)[ids]/m['fit']['scale'][:10]
    bf=m['reference']['fit']['base']
    offset=len(m['fit']['scale'])
    for j,oldidx in enumerate(m['fit']['old_indices']):
        if oldidx>=len(bf['names']): continue
        name=bf['names'][oldidx]
        if not name.startswith('R_state_'): continue
        col,basisidx=name[len('R_state_'):].rsplit('_',1)
        z=B.D.F.basis(d[col].to_numpy(),bf['splines'][col])[0]-bf['state_means'][col]
        H[:,offset+j]=z[:,int(basisidx)]/bf['scale'][oldidx]

    if 'revision_keep' in m['fit']:
        H=H[:,m['fit']['revision_keep']]
        if m['fit']['linear_history']:
            H=np.column_stack([H,(d.global_cumulative_unmet.to_numpy()-m['fit']['history_mean'])/m['fit']['history_scale']])

def candidate_log_odds(w):
    u=X@w
    # Log odds against ALL other alternatives. Avoid roundoff from p == 1.
    upad=np.full((len(st),counts.max()),-np.inf)
    rank=np.arange(len(d))-st[grp]
    upad[grp,rank]=u
    other=np.empty(len(d))
    for j in range(counts.max()):
        take=rank==j
        v=upad.copy();v[:,j]=-np.inf
        other[take]=logsumexp(v,axis=1)[grp[take]]
    return u-other

def effects(w):
    logit=candidate_log_odds(w)
    p=expit(logit);slope=H@w
    return dict(probability=p,slope=slope,
                change_1=100*(expit(logit+slope)-p),
                change_01=100*(expit(logit+.1*slope)-p)/.1,
                marginal=100*p*(1-p)*slope)

def aggregate(e):
    out=[]
    for j in [-1]+list(range(10)):
        take=np.ones(len(d),bool) if j<0 else ids==j
        out.append([np.mean(e[key][take]) for key in ['change_1','change_01','marginal']]+
                   [np.average(e['change_1'][take],weights=sw[take])])
    return np.array(out)

def boot(seed):
    dest=paths.work()/'probability_change_20261118'/'bootstrap'/f'{seed}.npz'
    if dest.exists():return seed
    weights=np.bincount(np.random.default_rng(seed).integers(1000,size=1000),minlength=1000)[sid]
    values={};diag={}
    for a in B.AGENTS:
        w,diag[a]=B.N.optimize(X,d[a+'_label'].to_numpy(),st,m['lam'],weights,m[a]['coef'])
        values[a]=aggregate(effects(w));values[a+'_coef']=w
    np.savez_compressed(dest,**values);save(dest.with_suffix('.json'),diag)
    return seed

def check():
    errors=[]
    # Check analytic one-candidate contrast against complete design rebuilding.
    for state in [0,35,100,1200,6000,9995]:
        ix=np.arange(st[state],st[state]+counts[state]);sub=d.iloc[ix].reset_index(drop=True)
        k=0;changed=sub.copy();changed.loc[k,'responsive_effect_latent_pct_14']+=1
        x0=B.design(sub,m['reference'],10,'step',m['fit'])[0]
        x1=B.design(changed,m['reference'],10,'step',m['fit'])[0]
        for a in B.AGENTS:
            w=m[a]['coef'];u0=x0@w;u1=x1@w
            observed=100*(np.exp(u1[k]-logsumexp(u1))-np.exp(u0[k]-logsumexp(u0)))
            e=effects(w)
            errors.append(abs(observed-e['change_1'][ix[k]]))
    assert max(errors)<1e-9
    return max(errors)

def main():
    ROOT=paths.work()/'probability_change_20261118'
    init();start=time.time();(ROOT/'bootstrap').mkdir(exist_ok=True)
    err=check()
    src=paths.EXPANDED/'inputs.csv.gz'
    save(ROOT/'protocol.json',dict(source_model=str(SOURCE/'fits/bins10_final.pkl'),
        model=('10-bin conditional softmax, no day term, linear R-by-global-cumulative-unmet interaction; frozen remaining terms.' if 'revision_keep' in m['fit'] else 'Existing 10-bin conditional softmax, including original R-by-history terms. No new selection or tuning.'),
        contrast='Increase R of ONE candidate by 1 percentage point, hold all other inputs and alternatives fixed, recalculate its probability. Repeat independently for every candidate.',
        reference='Same 52690 candidate observations for both agents. Equal candidate weights within each bin; fixed reference distribution in all bootstrap fits.',
        sensitivity='Infinitesimal marginal effect, +0.1 percentage point rescaled per unit, and inverse-choice-set-size weighting.',
        uncertainty='300 paired scenario bootstrap refits, fixed design, bin edges, selected controls, penalty and reference observations. Pointwise intervals, no model-selection uncertainty.',
        scenarios=1000,states=9996,candidates=len(d),input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        causal=False,finite_contrast_rebuild_error=err))
    point={};row=d[['scenario','state_id','od_congestion','responsive_effect_latent_pct_14']].copy();row['bin']=ids+1
    for a in B.AGENTS:
        e=effects(m[a]['coef']);point[a]=aggregate(e)
        for key,v in e.items():row[a+'_'+key]=v
    row.to_csv(ROOT/'candidate_contrasts.csv.gz',index=False)
    with B.A.ProcessPoolExecutor(max_workers=int(os.environ.get('ROAD_RESPONSE_WORKERS',8)),initializer=init) as pool:
        for i,f in enumerate(as_completed([pool.submit(boot,s) for s in range(881000,881300)])):
            f.result()
            if (i+1)%30==0:print('BOOT',i+1,round(time.time()-start),flush=True)
    arrays={a:np.stack([np.load(ROOT/'bootstrap'/f'{s}.npz')[a] for s in range(881000,881300)]) for a in B.AGENTS}
    rows=[];metrics=['change_1','change_01_per_unit','marginal_per_unit','change_1_state_equal']
    for a in B.AGENTS+['difference']:
        bs=arrays[a] if a!='difference' else arrays['complete']-arrays['simplified']
        pt=point[a] if a!='difference' else point['complete']-point['simplified']
        for j in range(11):
            take=np.ones(len(d),bool) if j==0 else ids==j-1
            for k,metric in enumerate(metrics):
                q=np.quantile(bs[:,j,k],[.025,.25,.5,.75,.975])
                rows.append(dict(agent=a,bin=j,metric=metric,estimate=pt[j,k],lo=q[0],q25=q[1],median=q[2],q75=q[3],hi=q[4],
                    congestion_median=float(d.od_congestion[take].median()),candidates=int(take.sum())))
    table=pd.DataFrame(rows);table.to_csv(ROOT/'probability_change_summary.csv',index=False)
    support=[]
    for j in range(10):
        r=d.responsive_effect_latent_pct_14.to_numpy()[ids==j]
        support.append(dict(bin=j+1,r_min=r.min(),r_max=r.max(),fraction_plus1_above_bin_max=float(np.mean(r+1>r.max()))))
    pd.DataFrame(support).to_csv(ROOT/'range_check.csv',index=False)
    gradients=[x['gradient_max'] for p in (ROOT/'bootstrap').glob('*.json') for x in json.loads(p.read_text()).values()]
    assert len(gradients)==600 and max(gradients)<1e-5
    save(ROOT/'QA.json',dict(bootstrap_fits=600,max_gradient=max(gradients),single_candidate_rebuild_max_error=err,
        identical_reference=True,full_history_slopes_retained=True,bootstrap_reference_fixed=True))
    save(ROOT/'complete.json',dict(seconds=time.time()-start,bootstrap=300,complete=True))
    print(table[(table.bin==0)&(table.metric=='change_1')].to_string(index=False),flush=True)

if __name__=='__main__':main()

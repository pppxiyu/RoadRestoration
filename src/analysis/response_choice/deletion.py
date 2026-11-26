"""Refitted five-fold deletion audit of both current ten-bin choice models."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,pickle,time,hashlib
from . import binned as B, paths
ROOT=paths.work()/'choice_model_importance_20261118'
SOURCE=paths.BINNED
from . import families as audit
import numpy as np,pandas as pd
from concurrent.futures import as_completed

def requests():
    selected=json.loads((B.PREVIOUS/'selected_variables_final.json').read_text())
    out=[('family',k,v) for k,v in audit.FAMILIES.items()]
    out += [('variable',k,[k]) for k in selected['controls']]
    out += [('interaction',k,[k]) for k in selected['interactions']]
    out += [('target','response_all',[]),('target','congestion_main',[]),('target','response_and_congestion',[])]
    return out

def positions(m,kind,name,remove):
    bf=m['reference']['fit']['base'];oldgroups=m['reference']['fit']['groups']
    blocked=set(remove)
    for key in oldgroups:
        if key.startswith('interaction:') and any(v in remove for v in key.split(':',1)[1].split('*')):blocked.add(key)
    deleted=set(j for key in blocked for j in oldgroups.get(key,[]))
    offset=len(m['fit']['scale']);drop=[]
    for j,oldidx in enumerate(m['fit']['old_indices']):
        isnR=oldidx<len(bf['names']) and bf['names'][oldidx].startswith('R_state_')
        if oldidx in deleted or (name in ['response_all','response_and_congestion'] and isnR):drop.append(offset+j)
    if name in ['response_all','response_and_congestion']:drop+=list(range(10))
    if name in ['congestion_main','response_and_congestion']:drop+=list(range(10,19))
    if 'revision_keep' in m['fit']:
        keep=m['fit']['revision_keep']
        ix=[j for j,old in enumerate(keep) if old not in set(drop)]
        if m['fit']['linear_history'] and 'global_cumulative_unmet' not in blocked and name not in ['response_all','response_and_congestion']:
            ix.append(len(keep))
        return np.array(ix,int)
    return np.array([j for j in range(len(m['complete']['coef'])) if j not in set(drop)],int)

def task(fold):
    dest=ROOT/'folds'/f'{fold}.csv'
    if dest.exists():return pd.read_csv(dest)
    B.load();m=pickle.loads((SOURCE/'fits'/f'bins10_{fold}.pkl').read_bytes());f=B.D.F.FOLDS[fold]
    tr=B.D.F.DATA[B.D.F.DATA.scenario.isin(f['train_scenarios'])].reset_index(drop=True)
    te=B.D.F.DATA[B.D.F.DATA.scenario.isin(f['test_scenarios'])].reset_index(drop=True)
    X,_=B.design(tr,m['reference'],10,'step',m['fit']);Xt,_=B.design(te,m['reference'],10,'step',m['fit']);st=B.A.starts(tr)
    base={a:B.D.evaluate(te,Xt,m[a]['coef'],a) for a in B.AGENTS};rows=[]
    for i,(kind,name,remove) in enumerate(requests()):
        ix=positions(m,kind,name,remove)
        for a in B.AGENTS:
            if len(ix)==X.shape[1]:score=base[a];diag={'gradient_max':0}
            else:
                w,diag=B.N.optimize(X[:,ix],tr[a+'_label'].to_numpy(),st,m['lam'],warm=m[a]['coef'][ix])
                assert diag['gradient_max']<1e-5
                score=B.D.evaluate(te,Xt[:,ix],w,a)
            rows.append(dict(fold=fold,kind=kind,name=name,agent=a,present=len(ix)<X.shape[1],removed_parameters=X.shape[1]-len(ix),
                base_nll=base[a]['nll'],nll=score['nll'],delta_nll=score['nll']-base[a]['nll'],
                base_accuracy=base[a]['unique_choice_match'],accuracy=score['unique_choice_match'],accuracy_drop=base[a]['unique_choice_match']-score['unique_choice_match'],gradient=diag['gradient_max']))
        if (i+1)%12==0:print('FOLD',fold,'DELETIONS',i+1,flush=True)
    result=pd.DataFrame(rows);result.to_csv(dest,index=False);return result

def main():
    start=time.time();(ROOT/'folds').mkdir(exist_ok=True)
    B.save(ROOT/'protocol.json',dict(source=str(SOURCE),model='bins10',agents=B.AGENTS,
        method='Delete one variable with all its interactions, or a predefined family, refit remaining coefficients on the same training fold, evaluate intact choice sets in held-out scenarios. Fixed original penalty, basis and training-fold-selected variables. No rescreening or retuning.',
        response_all='Delete all ten R-bin slopes AND all R-by-history terms. R is explanatory simulated consequence, not an added policy input.',
        congestion_main='Delete nine congestion-bin baseline utility terms only; R-by-congestion remains.',
        ranking='Mean held-out NLL increase, higher means more unique information. Also report percentage-point drop in unique top-choice recovery.',
        limitations='Conditional predictive contribution, not causal dependence. Redundant predictors substitute for removed variables. Deletions overlap and are not additive.',
        requests=requests()))
    with B.A.ProcessPoolExecutor(max_workers=int(os.environ.get('ROAD_RESPONSE_WORKERS',5))) as pool:
        rows=[f.result() for f in as_completed([pool.submit(task,i) for i in range(5)])]
    df=pd.concat(rows,ignore_index=True);df.to_csv(ROOT/'deletion_folds.csv',index=False)
    summary=df.groupby(['agent','kind','name']).agg(delta_nll=('delta_nll','mean'),accuracy_drop=('accuracy_drop','mean'),
        base_nll=('base_nll','mean'),base_accuracy=('base_accuracy','mean'),accuracy=('accuracy','mean'),present_folds=('present','sum'),
        positive_nll_folds=('delta_nll',lambda x:int((x>1e-8).sum())),sd_nll=('delta_nll','std')).reset_index()
    summary['accuracy_drop_percentage_points']=100*summary.accuracy_drop
    summary.sort_values(['agent','delta_nll'],ascending=[True,False]).to_csv(ROOT/'importance_summary.csv',index=False)
    B.save(ROOT/'QA.json',dict(rows=len(df),unique_deletion_requests=len(requests()),max_gradient=float(df.gradient.max()),all_five_folds=True,
        base_accuracy=summary.groupby('agent').base_accuracy.first().to_dict()))
    B.save(ROOT/'complete.json',dict(complete=True,seconds=time.time()-start))
    for a in B.AGENTS:
        print(a,flush=True)
        print(summary[(summary.agent==a)&(summary.kind.isin(['family','target']))].sort_values('delta_nll',ascending=False).to_string(index=False),flush=True)
        print(summary[(summary.agent==a)&(summary.kind=='variable')].sort_values('delta_nll',ascending=False).head(10).to_string(index=False),flush=True)

if __name__=='__main__':main()

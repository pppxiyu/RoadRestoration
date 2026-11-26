"""Build a new no-date, linear-history revision from the frozen original models."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,copy,json,pickle,shutil,subprocess,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from . import binned as B,paths

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
 out=args.output.resolve();assert not out.exists();out.mkdir(parents=True)
 source=paths.EXPERIMENT
 assert not json.loads((source/'experiment.json').read_text()).get('linear_history_revision',False)
 for folder in ['inputs','lineage','frozen_upstream']:shutil.copytree(source/folder,out/folder)
 for name in ['remote_inputs.json','environment.json']:shutil.copy2(source/name,out/name)
 B.load();d=B.D.F.DATA;rows=[]
 for fold in list(range(5))+['final']:
  m=pickle.loads((B.ROOT/'fits'/f'bins10_{fold}.pkl').read_bytes())
  if fold=='final':tr=d.copy();te=d.copy()
  else:
   f=B.D.F.FOLDS[fold];tr=d[d.scenario.isin(f['train_scenarios'])].reset_index(drop=True);te=d[d.scenario.isin(f['test_scenarios'])].reset_index(drop=True)
  x,_=B.design(tr,m['reference'],10,'step',m['fit']);names=m['reference']['fit']['base']['names'];offset=len(m['fit']['scale']);day=[];hist=[]
  for j,idx in enumerate(m['fit']['old_indices']):
   name=names[idx] if idx<len(names) else ''
   if name.startswith('R_state_day_'):day.append(offset+j)
   if name.rsplit('_',1)[0]=='R_state_global_cumulative_unmet':hist.append(offset+j)
  keep=[j for j in range(x.shape[1]) if j not in day+hist];st=B.A.starts(tr);mean=float(tr.iloc[st].global_cumulative_unmet.mean())
  z=B.A.center((tr.responsive_effect_latent_pct_14.to_numpy()*(tr.global_cumulative_unmet.to_numpy()-mean))[:,None],st);scale=float(np.sqrt(np.mean(z*z)))
  m['fit'].update(revision_keep=keep,linear_history=bool(hist),history_mean=mean,history_scale=scale)
  xx,_=B.design(tr,m['reference'],10,'step',m['fit']);tt,_=B.design(te,m['reference'],10,'step',m['fit']);scores=[]
  for agent in B.AGENTS:
   warm=m[agent]['coef'][keep]
   if hist:warm=np.r_[warm,0.]
   w,diag=B.N.optimize(xx,tr[agent+'_label'].to_numpy(),st,m['lam'],warm=warm)
   m[agent]['coef']=w;a=B.D.evaluate(tr,xx,w,agent);b=B.D.evaluate(te,tt,w,agent)
   score=dict(agent=agent,**b);scores.append(score)
   rows.append(dict(fold=fold,agent=agent,parameters=len(w),train_match=a['unique_choice_match'],unique_choice_match=b['unique_choice_match'],nll=b['nll'],gradient=diag['gradient_max'],linear_history_present=bool(hist)))
  m['scores']=scores
  (out/'inputs/binned/fits'/f'bins10_{fold}.pkl').write_bytes(pickle.dumps(m,protocol=5))
  print('REFIT',fold,flush=True)
 pd.DataFrame(rows).to_csv(out/'inputs/binned/revised_fit_metrics.csv',index=False)
 protocol=dict(linear_history_revision=True,source=str(source),date_removed=True,history='One linear R * global_cumulative_unmet term if selected in original training fold; all other terms retained',workers=args.workers,hpc_status='Original inputs aligned; revised source and results local only, not uploaded')
 (out/'experiment.json').write_text(json.dumps(protocol,indent=2))
 work=out.with_name(out.name+'_work');work.mkdir()
 for folder in ['choice_model_importance_20261118','probability_change_20261118']:(work/folder).mkdir()
 env=dict(os.environ,ROAD_RESPONSE_EXPERIMENT=str(out),ROAD_RESPONSE_WORK=str(work),ROAD_RESPONSE_WORKERS=str(args.workers),PYTHONUTF8='1')
 for module in ['deletion','probability']:subprocess.run([sys.executable,'-m','src.analysis.response_choice.'+module],env=env,check=True)
 for folder in ['choice_model_importance_20261118','probability_change_20261118']:shutil.copytree(work/folder,out/folder)
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 deps={str(p.relative_to(out)).replace('\\','/'):{'sha256':sha(p)} for folder in ['inputs','lineage','frozen_upstream'] for p in (out/folder).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
 (out/'dependency_manifest.json').write_text(json.dumps(deps,indent=2))
 files={p.relative_to(out).as_posix():sha(p) for folder in ['choice_model_importance_20261118','probability_change_20261118'] for p in (out/folder).rglob('*') if p.is_file()}
 (out/'archive_manifest.json').write_text(json.dumps({'files':files},indent=2))
 subprocess.run([sys.executable,'-m','src.analysis.response_choice.pipeline','verify'],env=env,check=True,stdout=(out/'verification.json').open('w'))
 (out/'complete.json').write_text(json.dumps(dict(verified=True,source=str(source))))
if __name__=='__main__':main()

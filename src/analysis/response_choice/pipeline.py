"""Verify, refit or prepare an isolated copy of the retained choice analyses.

The saved control selection is an input. These commands do not train an RL
policy, reselect controls, submit Slurm jobs or overwrite historical caches.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
from . import paths


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,x):
    Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')


def identity():
    return dict(code={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                inputs={p.relative_to(paths.INPUTS).as_posix():digest(p) for p in sorted(paths.INPUTS.rglob('*')) if p.is_file()})


def verify(deep=True):
    prepared=paths.REPO.parent/'prepared_manifest.json'
    if prepared.exists():
        for rel,expected in json.loads(prepared.read_text(encoding='utf8'))['files'].items():
            if digest(prepared.parent/rel)!=expected:raise ValueError('Prepared bundle was changed: '+rel)
    from src.analysis.decision_response import _verify_archive as check_archive
    result=check_archive()
    dependency=json.loads((paths.EXPERIMENT/'dependency_manifest.json').read_text(encoding='utf8'))
    for relative,record in dependency.items():
        if digest(paths.EXPERIMENT/relative)!=record['sha256']:
            raise ValueError('Input mismatch: '+relative)
    result['dependency_files']=len(dependency)
    if not deep:return result
    import numpy as np,pandas as pd
    from . import binned as B
    B.load();data=B.D.F.DATA
    keys=['scenario','decision','state_id','road']
    raw_inputs=pd.read_csv(paths.EXPERIMENT/'lineage/affected_od_20261117/results/refit_inputs.csv.gz')
    public_features=pd.read_csv(paths.EXPERIMENT/'lineage/gps_matching_20261117/features.csv.gz')
    assembled=raw_inputs.merge(public_features[keys+[c for c in data if c not in raw_inputs]],on=keys,validate='one_to_one').sort_values(keys).reset_index(drop=True)
    expected=data.sort_values(keys).reset_index(drop=True)
    for column in data:
        if pd.api.types.is_numeric_dtype(expected[column]):
            np.testing.assert_allclose(assembled[column],expected[column],rtol=0,atol=1e-10,equal_nan=True)
        else:assert assembled[column].equals(expected[column]),column
    assert data.scenario.nunique()==1000 and data.state_id.nunique()==9996 and len(data)==52690
    assert not data.duplicated(['state_id','road']).any()
    observed=set(data.scenario);held=[];scores=[]
    for i,fold in enumerate(B.D.F.FOLDS):
        train=set(fold['train_scenarios']);test=set(fold['test_scenarios'])
        assert not train&test and train|test==observed
        held.extend(test)
        model=pickle.loads((paths.BINNED/f'fits/bins10_{i}.pkl').read_bytes())
        frame=data[data.scenario.isin(test)].reset_index(drop=True)
        X,_=B.design(frame,model['reference'],10,'step',model['fit'])
        for agent in B.AGENTS:
            score=B.D.evaluate(frame,X,model[agent]['coef'],agent)
            saved=next(s for s in model['scores'] if s['agent']==agent)
            np.testing.assert_allclose([score['nll'],score['unique_choice_match']],
                                       [saved['nll'],saved['unique_choice_match']],rtol=0,atol=1e-10)
            scores.append(dict(fold=i,agent=agent,**score))
    assert len(held)==len(set(held))==1000
    raw=pd.read_csv(paths.EXPERIMENT/'choice_model_importance_20261118/deletion_folds.csv')
    summary=pd.read_csv(paths.EXPERIMENT/'choice_model_importance_20261118/importance_summary.csv').set_index(['agent','kind','name'])
    for key,group in raw.groupby(['agent','kind','name']):
        assert set(group.fold)==set(range(5))
        np.testing.assert_allclose(100*group.accuracy_drop.mean(),summary.loc[key,'accuracy_drop_percentage_points'],atol=1e-10)
    # Independently reconstruct each box from all archived scenario replicates.
    probability=paths.EXPERIMENT/'probability_change_20261118'
    table=pd.read_csv(probability/'probability_change_summary.csv')
    arrays={a:np.stack([np.load(probability/f'bootstrap/{seed}.npz')[a] for seed in range(881000,881300)]) for a in B.AGENTS}
    for row in table.itertuples():
        k=['change_1','change_01_per_unit','marginal_per_unit','change_1_state_equal'].index(row.metric)
        values=arrays[row.agent] if row.agent!='difference' else arrays['complete']-arrays['simplified']
        q=np.quantile(values[:,row.bin,k],[.025,.25,.5,.75,.975])
        np.testing.assert_allclose(q,[row.lo,row.q25,row.median,row.q75,row.hi],rtol=0,atol=1e-10)
    with tempfile.TemporaryDirectory(prefix='road_response_verify_') as temp:
        os.environ['ROAD_RESPONSE_WORK']=temp
        from . import probability as P
        P.init()
        for agent in B.AGENTS:
            estimate=P.aggregate(P.effects(P.m[agent]['coef']))
            for row in table[table.agent==agent].itertuples():
                k=['change_1','change_01_per_unit','marginal_per_unit','change_1_state_equal'].index(row.metric)
                np.testing.assert_allclose(estimate[row.bin,k],row.estimate,atol=1e-9,rtol=0)
        contrast_error=P.check()
    result.update(scenarios=1000,states=9996,candidates=52690,folds_disjoint=True,
                  assembled_input_columns_verified=len(data.columns),
                  bootstrap_replicates=300,choice_scores=scores,contrast_rebuild_error=contrast_error)
    return result


def prepare(destination):
    verify(deep=False)
    dest=Path(destination).resolve()
    if dest.exists():raise FileExistsError('A new directory is required: '+str(dest))
    if dest==paths.EXPERIMENT or paths.EXPERIMENT in dest.parents:raise ValueError('Cannot prepare inside the frozen experiment')
    dest.mkdir(parents=True)
    code=dest/'code'
    for rel in ['src/__init__.py','src/analysis/__init__.py','src/analysis/decision_response.py','requirements.txt']:
        source=paths.REPO/rel;target=code/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        if source.exists():shutil.copy2(source,target)
        else:target.touch()
    shutil.copytree(Path(__file__).parent,code/'src/analysis/response_choice',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(paths.EXPERIMENT,dest/'data/experiment',ignore=shutil.ignore_patterns('__pycache__','reproduction_*'))
    (dest/'logs').mkdir()
    # The new refit command will create results only after input and code checks.
    write='''#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
export ROAD_RESPONSE_EXPERIMENT="$ROOT/data/experiment"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code"
"${PYTHON:-python}" -m src.analysis.response_choice.pipeline verify
"${PYTHON:-python}" -m src.analysis.response_choice.pipeline refit --output "$ROOT/results" --workers "${WORKERS:-8}"
'''
    (dest/'run.sh').write_text(write,encoding='utf8',newline='\n')
    manifest={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob('*') if p.is_file()}
    save(dest/'prepared_manifest.json',dict(files=manifest,identity=identity(),submitted=False,
         policy='Code and data are frozen. New output directory only. No original HPC cache writes.'))
    return dict(directory=str(dest),files=len(manifest),submitted=False)


def refit(output,workers):
    verify(deep=False)
    dest=Path(output).resolve()
    if dest.exists():raise FileExistsError('Use a fresh results directory; historical results are never overwritten')
    if dest==paths.EXPERIMENT or paths.EXPERIMENT in dest.parents:raise ValueError('Cannot write inside frozen inputs')
    dest.mkdir(parents=True)
    save(dest/'run_identity.json',identity())
    for folder in ['choice_model_importance_20261118','probability_change_20261118']:(dest/folder).mkdir()
    env=dict(os.environ,ROAD_RESPONSE_WORK=str(dest),ROAD_RESPONSE_WORKERS=str(workers),PYTHONUTF8='1')
    for module in ['deletion','probability']:
        subprocess.run([sys.executable,'-m','src.analysis.response_choice.'+module],env=env,check=True)
    comparison=compare(dest)
    save(dest/'complete.json',comparison)
    return comparison


def compare(result):
    import numpy as np,pandas as pd
    reports=[]
    for folder,filename,keys,tol in [
        ('choice_model_importance_20261118','deletion_folds.csv',['fold','agent','kind','name'],1e-7),
        ('probability_change_20261118','probability_change_summary.csv',['agent','bin','metric'],1e-6)]:
        reference=pd.read_csv(paths.EXPERIMENT/folder/filename).set_index(keys).sort_index()
        current=pd.read_csv(Path(result)/folder/filename).set_index(keys).sort_index()
        assert current.index.equals(reference.index)
        cols=[c for c in reference.select_dtypes('number').columns if c!='gradient']
        diff=float(np.max(np.abs(current[cols].to_numpy()-reference[cols].to_numpy())))
        np.testing.assert_allclose(current[cols],reference[cols],rtol=0,atol=tol)
        reports.append(dict(file=filename,rows=len(current),max_absolute_difference=diff,tolerance=tol))
    return dict(verified=True,comparisons=reports,meaning='Numerical reproduction with frozen selected models, not reselection or RL training')


def audit_hpc(output):
    """Read only exact cached files listed by their original extraction manifests."""
    spec=json.loads((paths.EXPERIMENT/'remote_inputs.json').read_text(encoding='utf8'))
    missing=[];changed=[];count=0;size=0
    for name,record in spec['files'].items():
        path=Path(name)
        if not path.is_absolute() or not str(path).startswith('/scratch/xp2239/'):
            raise ValueError('Unexpected historical cache path: '+name)
        if not path.is_file():missing.append(name);continue
        size+=path.stat().st_size
        if digest(path)!=record['sha256']:changed.append(name)
        else:count+=1
    result=dict(verified=not missing and not changed,matched=count,expected=len(spec['files']),
                bytes_read=size,missing=missing,changed=changed,recursive_scan=False,modified_original_files=False)
    save(output,result)
    if not result['verified']:raise ValueError('HPC provenance mismatch; see '+str(output))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','prepare','refit','compare','audit-hpc'])
    p.add_argument('--output',type=Path);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if a.workers<1:p.error('workers must be positive')
    if a.action!='verify' and a.output is None:p.error('--output is required')
    result=verify() if a.action=='verify' else prepare(a.output) if a.action=='prepare' else refit(a.output,a.workers) if a.action=='refit' else audit_hpc(a.output) if a.action=='audit-hpc' else compare(a.output)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

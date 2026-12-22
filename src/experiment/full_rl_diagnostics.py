"""Recompute held-out action rankings and daily diagnostics for an adopted RL.

Run this local-source script against the immutable full_rl_ab experiment copy.
It never trains, edits original evaluations, or changes behavior-effects data.
The first argument is the frozen run directory. An optional second argument
selects a new diagnostic output directory and rejects an existing destination.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, hashlib, copy, time, traceback, tarfile
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'submission/runtime_recovery_20261108'))
import numpy as np
import pandas as pd
import torch
from rl_execution import ProcessPoolExecutor, install_solver_budget
from src.experiment.daily import prepare
from src.environment.daily import DailyTraffic, DailyEpisode
from src.environment.daily_history import DemandMemoryObservedEpisode
from src.environment.evaluate import build_damaged_edges, od_travel_times
from src.methods.daily_junction import JunctionEncoder
from src.methods.daily_s2v import DailyQ
from src.methods.daily_improvement import read_pickle, weights_digest
OUT=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT/'analysis/full_rl_performance_A'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')

def freeflow(ctx,damage):
    e=build_damaged_edges(ctx,damage)
    return od_travel_times(pd.DataFrame({'from':np.r_[e.u,e.v],'to':np.r_[e.v,e.u],
        'cost':np.r_[e.free_flow_time,e.free_flow_time]}),ctx)

class DiagnosticEpisode(DailyEpisode):
    def __init__(self,sim,scenario):
        self.abc=[];self.ff_cache={};self.normal_ff=freeflow(sim.ctx,{})
        super().__init__(sim,scenario,'response7d',disconnected_flow='unserved')
    def _charge_today(self):
        t=self.traffic
        damage={e:r.true_severity for e,r in self.restoration.truth.items() if e not in self.completed}
        key=tuple(sorted(damage.items()))
        if key not in self.ff_cache:self.ff_cache[key]=freeflow(self.simulator.ctx,damage)
        ff=self.ff_cache[key];_,_,ref=self.simulator.reference(self.day)
        reachable=t.reachable & np.isfinite(ff) & np.isfinite(t.costs)
        assert np.array_equal(reachable,t.reachable) and reachable.any()
        a=ff[reachable]-self.normal_ff[reachable];b=t.costs[reachable]-ff[reachable]
        c=ref[reachable]-self.normal_ff[reachable];delta=t.costs[reachable]-ref[reachable]
        assert np.max(abs(a+b-c-delta))<1e-10
        w=t.external[reachable]/t.external[reachable].sum()
        self.abc.append(dict(day=self.day,A=float(w@a),B=float(w@b),C=float(w@c),net=float(w@delta),
            demand_gap_normal=float((t.external-t.served_demand).sum()/self.simulator.ctx['H0'].sum()),
            unreachable_external_share=float(t.external[~reachable].sum()/t.external.sum())))
        return super()._charge_today()

def initialize(problem,hp,weights,trajectories):
    global SIM,ENC,MODELS,OLD
    torch.set_num_threads(1)
    SIM=DailyTraffic(problem,cache_dir=None)
    ENC=JunctionEncoder(problem,SIM.ctx,SIM.gamma,demand_memory=True,bidirectional=True)
    MODELS=[]
    for weight in weights:
        m=DailyQ(ENC,hp);m.net.load_state_dict(weight,strict=True);m.net.eval();MODELS.append(m)
    OLD={t['result']['scenario']:t for t in trajectories}

def evaluate(scenario):
    sid=scenario.scenario_id;old=OLD[sid];started=time.perf_counter()
    ep=DemandMemoryObservedEpisode(SIM,scenario,'response7d',disconnected_flow='unserved')
    for road in old['result']['order'][:2]:ep.step(road)
    state=ENC.encode(ep.observation())
    for k,v in state.items():
        if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,old['states'][2][k])
        else:assert v==old['states'][2][k]
    roads=list(map(int,state['roads']));prefix=float(ep.total_loss)
    with torch.no_grad():qs=[m(state).numpy().astype(float).tolist() for m in MODELS]
    result_path=OUT/'action_results'/f'{sid}.json'
    previous=read(result_path) if result_path.exists() else None
    if previous is not None:
        reuse=read(OUT/'reuse_actions.json')
        assert reuse['files'][result_path.name]==sha(result_path)
        assert previous['scenario']==sid and previous['roads']==roads
        assert previous['day']==int(ep.day) and previous['prefix_loss']==prefix
        np.testing.assert_array_equal(previous['q_values'],qs)
        assert previous['encoded_state_matches_saved_test'] and previous['native_final_policy_reproduced']
        assert [b['road'] for b in previous['branches']]==roads
    branches=[] if previous is None else previous['branches']
    for road in (roads if previous is None else []):
        branch=copy.deepcopy(ep,{id(SIM):SIM});branch.step(road)
        while not branch.finished:
            assert branch.day<=365
            st=ENC.encode(branch.observation())
            with torch.no_grad():q=MODELS[3](st).numpy()
            branch.step(int(st['roads'][int(q.argmax())]))
        result=branch.result();remaining=float(result['objective']-prefix)
        assert np.isfinite(remaining)
        if road==old['result']['order'][2]:
            assert branch.order==old['result']['order']
            assert abs(result['objective']-old['result']['objective'])<1e-8
        branches.append(dict(road=road,remaining_loss=remaining,result=result))
    row=dict(scenario=sid,decision_index=2,day=int(ep.day),roads=roads,q_values=qs,branches=branches,
        prefix_loss=prefix,encoded_state_matches_saved_test=True,native_final_policy_reproduced=True)
    if previous is None:save(result_path,row)
    diagnostic=DiagnosticEpisode(SIM,scenario)
    for road in old['result']['order']:diagnostic.step(road)
    actual=diagnostic.result()
    assert actual['order']==old['result']['order']
    assert abs(actual['objective']-old['result']['objective'])<1e-9
    metrics=['day','cost','time_loss','flow_loss','total_flow_fraction']
    np.testing.assert_allclose(pd.DataFrame(actual['daily'])[metrics],pd.DataFrame(old['result']['daily'])[metrics],rtol=0,atol=1e-9)
    save(OUT/'daily_results'/f'{sid}.json',dict(scenario=sid,rows=diagnostic.abc))
    return dict(scenario=sid,branches=len(roads),seconds=time.perf_counter()-started)

def main():
    from src.experiment.hpc_rl_ab import verify
    verify(ROOT/'submission/manifest.json')
    install_solver_budget();torch.set_num_threads(1)
    problem,splits,sim,_,folder,_=prepare(11,42);sim.close()
    method=folder/'data/methods/rl_s2v_dual_od16_memory_horizon_paired_train_response7d_seed42'
    paths=[method/'base/results/model_best_validation.pt']+[method/f'improvement/round_{r:03d}/candidate.pt' for r in range(1,9)]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    weights=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    assert weights_digest(weights[3])=='4f00827a4a548fd1371c460a224276df385966899eb6662983f1d0ccd3a6c9e0'
    payload=read_pickle(method/'results/test_trajectories.pkl')
    assert payload['model_sha256']==weights_digest(weights[3])
    protocol=read(method/'config/protocol.json')
    assert [s.record() for s in splits['test']]==protocol['test']
    contract=dict(model_hashes=hashes,model_tensor_sha256=weights_digest(weights[3]),test_worlds=50,
        decision_index=2,continuation='A selected round3 for every candidate first action',
        diagnostics_models=['Base RL']+[f'Round {r}'+(' (selected)' if r==3 else '') for r in range(1,9)],
        training=False,source_sha256=sha(Path(__file__)),original_manifest_sha256=sha(ROOT/'submission/manifest.json'))
    save(OUT/'action_contract.json',contract)
    with ProcessPoolExecutor(max_workers=32,initializer=initialize,initargs=(problem,protocol['base_hp'],weights,payload['trajectories'])) as pool:
        rows=list(pool.map(evaluate,splits['test']))
    assert hashes=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    daily=[dict(method='RL',scenario=s.scenario_id,**d) for s in splits['test'] for d in read(OUT/'daily_results'/f'{s.scenario_id}.json')['rows']]
    pd.DataFrame(daily).to_csv(OUT/'daily_abc.csv',index=False)
    save(OUT/'action_complete.json',dict(states=50,branches=sum(r['branches'] for r in rows),inputs_unchanged=True))
    files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.json','.csv') and p.name not in ('manifest.json','return_package.json','failure.json')}
    save(OUT/'manifest.json',files)
    archive=OUT/'results.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for rel in [*files,'manifest.json']:tar.add(OUT/rel,arcname=rel)
    save(OUT/'return_package.json',dict(sha256=sha(archive),bytes=archive.stat().st_size,members=len(files)+1))
    print(json.dumps(read(OUT/'return_package.json')),flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and OUT.exists():
        raise FileExistsError('Diagnostic output directory must be new: '+str(OUT))
    try:main()
    except BaseException:
        save(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise

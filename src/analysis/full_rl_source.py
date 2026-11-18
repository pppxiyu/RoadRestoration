"""Resolve the active full-environment RL without changing behavior profiles."""
from pathlib import Path
import json
import hashlib
ROOT=Path(__file__).resolve().parents[2]

def profile():
    return json.loads((ROOT/'src/results_profiles.json').read_text(encoding='utf8'))['profiles']['full_rl']

def source():return ROOT/profile()['model_artifacts']
def diagnostics():return ROOT/profile()['diagnostics']

def verify():
    p=profile();folder=ROOT/p['experiment']
    manifest=json.loads((folder/'support/adopted_A_manifest.json').read_text())
    for rel,r in manifest.items():
        assert hashlib.sha256((source()/rel).read_bytes()).hexdigest()==r['sha256'],rel
    manifest=json.loads((diagnostics()/'manifest.json').read_text())
    for rel,h in manifest.items():
        assert hashlib.sha256((diagnostics()/rel).read_bytes()).hexdigest()==h,rel
    contract=json.loads((diagnostics()/'action_contract.json').read_text())
    assert contract['model_tensor_sha256']==p['protocol']['selected_tensor_sha256']
    assert hashlib.sha256((source()/'results/model_best_validation.pt').read_bytes()).hexdigest()==p['protocol']['model_file_sha256']
    import numpy as np
    import pandas as pd
    branches=pairs=0
    for i in range(50):
        r=json.loads((diagnostics()/f'action_results/test_{i:03d}.json').read_text())
        costs=np.asarray([b['remaining_loss'] for b in r['branches']]);q=np.asarray(r['q_values'])
        assert r['scenario']==f'test_{i:03d}' and r['decision_index']==2
        assert r['encoded_state_matches_saved_test'] and r['native_final_policy_reproduced']
        assert [b['road'] for b in r['branches']]==r['roads']
        assert q.shape==(len(contract['diagnostics_models']),len(costs))
        assert np.isfinite(q).all() and np.isfinite(costs).all()
        np.testing.assert_allclose(costs,[b['result']['objective']-r['prefix_loss'] for b in r['branches']],rtol=0,atol=1e-10)
        branches+=len(costs);pairs+=len(costs)*(len(costs)-1)//2
    complete=json.loads((diagnostics()/'action_complete.json').read_text())
    assert complete['states']==50 and complete['branches']==branches and complete['inputs_unchanged']
    daily=pd.read_csv(source()/'results/test_daily.csv');summary=pd.read_csv(source()/'results/test_results.csv')
    abc=pd.read_csv(diagnostics()/'daily_abc.csv')
    assert sorted(daily.scenario.unique())==sorted(abc.scenario.unique())==[f'test_{i:03d}' for i in range(50)]
    assert not abc.duplicated(['scenario','day']).any()
    assert set(zip(abc.scenario,abc.day))==set(zip(daily.scenario,daily.day))
    np.testing.assert_allclose(abc.A+abc.B-abc.C,abc.net,rtol=0,atol=1e-10)
    for raw,total in [('cost','F'),('time_loss','time_loss'),('flow_loss','flow_loss')]:
        np.testing.assert_allclose(daily.groupby('scenario')[raw].sum().sort_index(),summary.set_index('scenario')[total].sort_index(),rtol=0,atol=1e-9)
    return dict(verified=True,profile='full_rl',model=p['protocol']['selected_tensor_sha256'],diagnostic_states=50,branches=branches,pairs=pairs)

"""Selected control groups and within-road interactions, frozen by scenario CV."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from . import features as F,common as A,solver as N
PAIRS=[('normal_flow','estimated_duration'),('current_flow','estimated_duration'),
       ('estimated_severity','estimated_duration'),('normal_flow','congestion_index'),
       ('current_flow','congestion_index'),('estimated_duration','shared_path_pending_work')]

AGENTS=['complete','simplified']

def save(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def load():
    F.load()
    # Exactly redundant external recovery variable removed before outcome-based selection.
    F.SPEC['sets']['network']=[x for x in F.SPEC['sets']['network'] if x!='local_external_ratio']

def transform(d,fit=None):
    fresh=fit is None
    X,bf=F.design(d,'network',None if fresh else fit['base'])
    if fresh:
        fit={'base':bf,'groups':{},'interaction_scales':{}}
        for j,name in enumerate(bf['names']):fit['groups'].setdefault(group_for(name),[]).append(j)
    blocks=[X];groups={k:list(v) for k,v in fit['groups'].items() if not k.startswith('interaction:')}
    offset=X.shape[1]
    for a,b in PAIRS:
        # Uncentred road spline bases; state-centre each tensor product afterwards.
        def raw(col):
            if col=='estimated_severity':return np.column_stack([(d[col].to_numpy()==v).astype(float) for v in bf['levels']])
            v=d[col].to_numpy()
            if col in ['normal_flow','current_flow']:v=np.log1p(v)
            return F.basis(v,bf['splines'][col])[0]
        aa,bb=raw(a),raw(b)
        z=A.center((aa[:,:,None]*bb[:,None,:]).reshape(len(d),-1),A.starts(d))
        key='interaction:'+a+'*'+b
        if fresh:
            scale=np.sqrt(np.mean(z*z,axis=0));keep=scale>1e-10
            fit['interaction_scales'][key]=(scale[keep],keep)
        scale,keep=fit['interaction_scales'][key];z=z[:,keep]/scale
        blocks.append(z);groups[key]=list(range(offset,offset+z.shape[1]));offset+=z.shape[1]
    fit['groups']=groups
    return np.concatenate(blocks,axis=1),fit

def evaluate(d,X,w,agent):
    dd=d.copy();dd['label']=dd[agent+'_label'];return A.score(dd,X,w)

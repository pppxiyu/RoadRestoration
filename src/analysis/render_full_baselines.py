"""Compare three retained baselines with the current adopted full RL."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from src.analysis.full_daily_data import load, matrix, curve, assert_unchanged
import pandas as pd

root = Path(__file__).resolve().parents[2]/'outputs/experiments/full_baseline_comparison_20261021'
data, daily, _, days, sources = load()
assert len(data['scenarios']) == 50
system_rows = []
for method, frame in daily.items():
    values = matrix(frame, 'cost', days, data['scenarios'])
    data['curves'].append(dict(method=method, metric='system_loss', days=days.tolist(), **curve(values)))
    for i, day in enumerate(days):
        for j, scenario in enumerate(data['scenarios']):
            system_rows.append(dict(method=method, scenario=scenario, day=int(day), system_loss=float(values[i,j])))
data['no_road_damage_baselines']['system_loss'] = (.5 * (
    np.asarray(data['no_road_damage_baselines']['time_loss']) +
    np.asarray(data['no_road_damage_baselines']['flow_loss']))).tolist()
styles = [
    ('flow', 'Rule-based: normal flow', '#006DB6', (0,(3,3)), '#006DB6', .09),
    ('accessibility', 'Rule-based: accessibility', '#F6AB58', (1.5,(3,3)), '#F6AB58', .11),
    ('GA', 'Genetic algorithm', '#008F72', (3,(3,3)), '#008F72', .10),
    ('RL', 'Reinforcement learning', '#76559A', (4.5,(3,3)), '#76559A', .12),
]
metrics = ['time_loss','flow_loss','system_loss']
titles = ['Travel-time loss','Flow loss','Weighted system loss']
labels = ['Travel-time loss','Demand loss','System loss']
plt.rcParams.update({'font.family':'Arial','font.size':18,'axes.titlesize':21,
    'axes.labelsize':22,'xtick.labelsize':18,'ytick.labelsize':18,
    'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':1.2,'axes.titlepad':16})
fig, grid = plt.subplots(3,1,figsize=(12,8.5),sharex=True)
fig.subplots_adjust(left=.15,right=.98,bottom=.10,top=.87,hspace=.12)
handles=[]
for j,(ax,metric,title,label) in enumerate(zip(grid.ravel(),metrics,titles,labels)):
    for method,name,color,ls,fill,alpha in styles:
        matches=[c for c in data['curves'] if c['method']==method and c['metric']==metric]
        assert len(matches)==1
        c=matches[0]
        days=np.array(c['days'])
        assert np.isfinite(np.array([c['mean'],c['p10'],c['p90']])).all()
        ax.fill_between(days,c['p10'],c['p90'],color=fill,alpha=alpha,linewidth=0,zorder=1)
        line,=ax.plot(days,c['mean'],color=color,ls=ls,lw=1.7,zorder=4 if method=='RL' else 3)
        if j==0:
            handles.append((Patch(facecolor=fill,alpha=.135,linewidth=0),line))
    ref,=ax.plot(days,data['no_road_damage_baselines'][metric],color='#50545C',ls=(0,(3,3)),lw=2,zorder=2)
    if j==0:
        reference_handle=ref
    ax.set(ylabel=label,xlim=(1,int(days[-1])),xticks=np.arange(1,int(days[-1])+1,20))
    ax.grid(axis='y',color='#858585',lw=1.1,linestyle=(0,(1,1.8)))
    ax.set_axisbelow(True)
    ticks=ax.get_yticks();lower,upper=ax.get_ylim()
    visible=ticks[(ticks>=lower)&(ticks<=upper)]
    for position,line in zip(ticks,ax.get_ygridlines()):
        if position in (visible[0],visible[-1]):line.set_visible(False)
grid[-1].set_xlabel('Days after disaster')
fig.align_ylabels(grid)
fig.legend(handles+[reference_handle,Patch(facecolor='#808080',alpha=.16,edgecolor='none')],
    [s[1] for s in styles]+['Hypothetical: no damage','10th–90th percentiles'],
    loc='upper center',bbox_to_anchor=(.55,.99),ncol=3,frameon=False,fontsize=15,
    handlelength=2.5,columnspacing=1.3,labelspacing=.7,handler_map={tuple:HandlerTuple(ndivide=1)})
target=Path(__import__('os').environ.get('RESULTS_OUTPUT',Path(__file__).resolve().parents[2]/'outputs/sections/2-full_rl_performance'))/'04_baseline_comparison.png'
target.parent.mkdir(parents=True,exist_ok=True)
from src.analysis.panel_alignment import require_matplotlib_panel_alignment
(target.parent/'support').mkdir(exist_ok=True)
(target.parent/'support/source_data').mkdir(exist_ok=True)
pd.DataFrame(system_rows).to_csv(target.parent/'support/source_data/baseline_system_loss_scenarios.csv',index=False)
(target.parent/'support/baseline_comparison_audit.json').write_text(json.dumps(dict(
    source_sha256=sources, scenarios=50, horizon=len(days), weights=dict(time_loss=.5,flow_loss=.5),
    aggregation='System loss calculated per scenario-day before computing means and 10th/90th percentiles',
    after_episode_end='Last observation carried forward, unchanged from original figure',
    curves=[c for c in data['curves'] if c['method'] in daily and c['metric'] in metrics],
    references={m:data['no_road_damage_baselines'][m] for m in metrics}),indent=2),encoding='utf8')
assert_unchanged(sources)
require_matplotlib_panel_alignment(fig,json_out=target.parent/'support/baseline_alignment.json',strict=True)
fig.savefig(target,dpi=600,bbox_inches='tight',pad_inches=.15,facecolor='white')
plt.close(fig)
print(target)

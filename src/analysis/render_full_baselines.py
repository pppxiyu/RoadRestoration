"""Render endoRL/exoRL daily curves and the five-method cumulative-loss table."""
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src.analysis.full_daily_data import load, matrix, curve, assert_unchanged
import pandas as pd

def main():
    ROOT = Path(__file__).resolve().parents[2]
    root = ROOT/'outputs/experiments/full_baselines'
    data, daily, _, days, sources = load()
    assert len(data['scenarios']) == 50
    from src import config
    archive=ROOT/config.results_profile('behavior_transfer')['source_archive']/'frozen/policy/returned_round4_full'
    import hashlib
    rows=[]
    for sid in data['scenarios']:
     path=archive/'result/round4_full_evaluation/rl'/f'{sid}.json'
     record=json.loads(path.read_text())
     assert record['behavior']=='response7d'
     result=record['result']
     np.testing.assert_allclose(sum(x['cost'] for x in result['daily']),result['objective'],atol=1e-8)
     rows.extend(dict(scenario=sid,**row) for row in result['daily'])
     sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    daily['exoRL']=pd.DataFrame(rows)
    assert sorted(daily['exoRL'].scenario.unique()) == data['scenarios']
    assert not daily['exoRL'].duplicated(['scenario','day']).any()
    np.testing.assert_allclose(daily['exoRL'].cost,.5*(daily['exoRL'].time_loss+daily['exoRL'].flow_loss),atol=1e-12)
    for metric in ('time_loss','flow_loss'):
     data['curves'].append(dict(method='exoRL',metric=metric,days=days.tolist(),**curve(matrix(daily['exoRL'],metric,days,data['scenarios']))))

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

    TARGET=Path(os.environ.get('RESULTS_OUTPUT', ROOT/'.codex/reproductions/full_baselines'))
    TARGET.mkdir(parents=True, exist_ok=True)
    SUPPORT=TARGET/'support'
    SUPPORT.mkdir(exist_ok=True)
    SOURCE_DATA=SUPPORT/'source_data'
    SOURCE_DATA.mkdir(exist_ok=True)
    styles=[('RL','endoRL','#006DB6',None,'-'),('exoRL','exoRL','#F6AB58',None,'-')]
    plt.rcParams.update({'font.family':'Arial','font.size':18,'axes.labelsize':22,
     'xtick.labelsize':18,'ytick.labelsize':18,'axes.linewidth':1.2})
    fig,axes=plt.subplots(3,1,figsize=(12,8.5),sharex=True)
    fig.subplots_adjust(left=.15,right=.98,bottom=.10,top=.90,hspace=.12)
    handles=[]
    for k,(ax,metric,label) in enumerate(zip(axes,['time_loss','flow_loss','system_loss'],['Travel-time loss','Demand loss','System loss =\n(travel-time loss\n+ demand loss)/2'])):
     for j,(method,name,col,marker,ls) in enumerate(styles):
      c=next(c for c in data['curves'] if c['method']==method and c['metric']==metric)
      ax.fill_between(days,c['p10'],c['p90'],color=col,alpha=.10,linewidth=0)
      line,=ax.plot(days,c['mean'],color=col,ls=ls,lw=1.8,marker=marker,markersize=4,markevery=(3+j*5,19),label=name)
      if k==0:handles.append(line)
     ax.set(ylabel=label,xlim=(1,int(days[-1])),xticks=np.arange(1,int(days[-1])+1,20))
     ax.grid(axis='y',color='#858585',lw=1.1,linestyle=(0,(1,1.8)));ax.set_axisbelow(True)
     ticks=ax.get_yticks();lo,hi=ax.get_ylim();inside=ticks[(ticks>=lo)&(ticks<=hi)]
     for position,line in zip(ticks,ax.get_ygridlines()):
      if position in (inside[0],inside[-1]):line.set_visible(False)
    axes[-1].yaxis.label.set_size(22)
    axes[-1].set_xlabel('Days after disaster');fig.align_ylabels(axes)
    fig.legend(handles+[Patch(facecolor='#808080',alpha=.16,edgecolor='none')],
     ['endoRL','exoRL','10th–90th percentiles'],loc='upper center',bbox_to_anchor=(.56,.995),ncol=3,
     frameon=False,fontsize=22,handlelength=2,columnspacing=1.3)
    fig.savefig(TARGET/'04_baseline_comparison.png',dpi=400,bbox_inches='tight',pad_inches=.15,facecolor='white');plt.close(fig)
    # Cumulative performance uses observed daily records up to each scenario's termination.
    # The curve alone preserves the previous figure's carry-forward convention.
    methods=[('flow','Rule-based: normal flow'),('accessibility','Rule-based: accessibility'),('GA','Genetic algorithm'),('exoRL','exoRL'),('RL','endoRL')]
    per=[]
    for method,label in methods:
     grouped=daily[method].groupby('scenario')[['time_loss','flow_loss','cost']].sum().reindex(data['scenarios'])
     assert len(grouped)==50 and not grouped.isna().any().any()
     np.testing.assert_allclose(grouped.cost,.5*(grouped.time_loss+grouped.flow_loss),atol=1e-10)
     for sid,row in grouped.iterrows():per.append(dict(method=label,scenario=sid,**row.to_dict()))
    per=pd.DataFrame(per);per.to_csv(SOURCE_DATA/'baseline_cumulative_losses_scenarios.csv',index=False)

    metric_specs=[('time_loss','Travel-time loss'),('flow_loss','Demand loss'),('cost','System loss')]
    endo=per[per.method=='endoRL'][['time_loss','flow_loss','cost']].mean()
    summary=[];cells=[]
    for method,label in methods:
     df=per[per.method==label];row={'Method':label};display=[label]
     for metric,title in metric_specs:
      mean=float(df[metric].mean());p10,p90=np.quantile(df[metric],[.1,.9])
      change=100*(mean-endo[metric])/mean if method!='RL' else np.nan
      row.update({metric+'_mean':mean,metric+'_p10':p10,metric+'_p90':p90,metric+'_endoRL_reduction_percent':change})
      display.extend([f'{mean:.2f} ({p10:.2f}–{p90:.2f})',f'{change:.2f}' if np.isfinite(change) else '—'])
     summary.append(row);cells.append(display)
    summary=pd.DataFrame(summary);summary.to_csv(SOURCE_DATA/'baseline_comparison_summary.csv',index=False)

    # Measure each text row so single-line and multiline cells share equal visual padding.
    plt.rcParams.update({'font.family':'Times New Roman'})
    fig=plt.figure(figsize=(7.18,2),dpi=100)
    ax=fig.add_axes([.01,0,.98,1]);ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,144)
    left,right=.008,.992
    widths=np.array([.165,.1656666667,.1026666666,.1656666667,.1026666666,.1656666667,.1026666667])
    widths /= widths.sum()
    edges=left+np.r_[0,np.cumsum(widths)]*(right-left)
    centres=(edges[:-1]+edges[1:])/2
    text_rows=[[],[]]
    for j,(_,title) in enumerate(metric_specs):
     col=1+2*j
     text_rows[0].append(ax.text((edges[col]+edges[col+2])/2,72,
      'System loss\n(travel-time loss + demand loss)/2' if j==2 else title,
      ha='center',va='center',fontsize=9,fontweight='bold',linespacing=1.0))
     text_rows[1].append(ax.text(centres[col],72,'Mean (P10–P90)',ha='center',va='center',fontsize=8))
     text_rows[1].append(ax.text(centres[col+1],72,'Reduction with\nendoRL (%)',ha='center',va='center',fontsize=8,linespacing=1.0))
    for i,row in enumerate(cells):
     text_rows.append([ax.text(edges[0]+.003 if j==0 else centres[j],72,value,
      ha='left' if j==0 else 'center',va='center',fontsize=8.3,
      fontweight='bold' if i==4 else 'normal',color='black',linespacing=1.0)
      for j,value in enumerate(row)])
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    heights=[max(t.get_window_extent(renderer).height for t in row)*72/fig.dpi for row in text_rows]
    gap=4.0  # Equal visible gaps between text blocks, measured in typographic points.
    outer_padding=gap/2
    total=sum(heights)+gap*(len(heights)-1)+2*outer_padding
    fig.set_size_inches(7.18,total/72)
    ax.set_ylim(total,0)
    cursor=outer_padding
    row_bounds=[]
    for height,row in zip(heights,text_rows):
     row_bounds.append((cursor,cursor+height))
     for t in row:t.set_y(cursor+height/2)
     cursor+=height+gap
    separator=(row_bounds[1][1]+row_bounds[2][0])/2
    ax.hlines([0,separator,total],left,right,colors='black',linewidths=[.9,.55,.9],clip_on=False)
    ax.text(edges[0]+.003,(row_bounds[0][0]+row_bounds[1][1])/2,'Method',
     ha='left',va='center',fontsize=9,fontweight='bold',color='black')
    fig.savefig(TARGET/'04_baseline_comparison_table.png',dpi=600,bbox_inches='tight',pad_inches=.06,facecolor='white');plt.close(fig)
    headers=['Method','Travel-time loss (P10–P90)','Reduction with endoRL (%)','Demand loss (P10–P90)','Reduction with endoRL (%)','System loss ((travel-time loss + demand loss)/2), mean (P10–P90)','Reduction with endoRL (%)']
    md=['| '+' | '.join(headers)+' |','|---|---:|---:|---:|---:|---:|---:|']
    md+=['| '+' | '.join(r)+' |' for r in cells]
    (TARGET/'04_baseline_comparison_table.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    (SUPPORT/'baseline_comparison_audit.json').write_text(json.dumps(dict(
     source_sha256=sources,scenarios=data['scenarios'],horizon=len(days),
     weights={'time_loss':.5,'flow_loss':.5},
     displayed_methods=['RL','exoRL'], table_methods=[name for _,name in methods],
     curves=[c for c in data['curves'] if c['method'] in daily and c['metric'] in ['time_loss','flow_loss','system_loss']],
     curve_aggregation='Daily equal-scenario means and 10th–90th percentiles; last observation carried forward after termination',
     table_aggregation='Sum observed daily losses to termination per scenario, then mean and linear-interpolated P10/P90 across the same 50 scenarios',
     reduction='100 * (baseline mean - endoRL mean) / baseline mean for each metric',
     percentile_interpretation='Between-scenario distribution, not a confidence interval'),indent=2),encoding='utf8')
    pd.DataFrame(system_rows).to_csv(SOURCE_DATA/'baseline_system_loss_scenarios.csv',index=False)
    assert_unchanged(sources)
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()

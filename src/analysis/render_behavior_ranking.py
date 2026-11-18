"""Render only the two requested figures from independently verified new data."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.cbook import boxplot_stats
from src.analysis import sankey_style

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'outputs/experiments/demand_response_anchor_20261103'
DATA=ROOT/'returned/result/report'
OUT=Path(__import__('os').environ.get('RESULTS_OUTPUT',REPO/'outputs/sections/1-behavior_effects'))
SUPPORT=OUT/'support'

def main():
    assert json.loads((ROOT/'import_audit.json').read_text())['verified']
    OUT.mkdir(parents=True,exist_ok=True);SUPPORT.mkdir(exist_ok=True)
    rows=json.loads((DATA/'state_results.json').read_text())
    summary=json.loads((DATA/'summary.json').read_text())
    values=np.array([r['relative_cost_percent'] for r in rows if r['relative_cost_percent'] is not None],float)
    assert np.isfinite(values).all() and (values>=-1e-10).all()
    positive=values[values>0]
    assert len(positive)>0,'No positive costs: do not fabricate the requested distribution'
    sankey_style.DATA=DATA;sankey_style.OUTPUT=OUT
    with mpl.rc_context(sankey_style.STYLE):
        sankey_style.sankey()
        ordered=np.sort(positive)
        gap_index=int(np.argmax(np.diff(ordered)))
        broken=bool(ordered[-1]>3*ordered[gap_index] and np.diff(ordered)[gap_index]>50)
        if broken:
            left_max=float(np.ceil(ordered[gap_index]/10)*10)
            right_min=float(np.floor(ordered[gap_index+1]/10)*10)
            right_max=float(np.ceil(ordered[-1]/10)*10)
            fig,(tail,ax)=plt.subplots(2,1,figsize=(4.0,8.5),sharex=True,
                gridspec_kw=dict(height_ratios=[1,6],hspace=.16))
            axes=[ax,tail]
            limits=[(-2,left_max),(right_min,right_max)]
        else:
            fig,ax=plt.subplots(figsize=(4.0,8.5));axes=[ax]
            limits=[(-2,max(5,float(np.ceil(positive.max()/5)*5)))]
        fig.subplots_adjust(left=.34,right=.98,top=.97,bottom=.055)
        jitter=np.random.default_rng(20261103).uniform(-.12,.12,len(positive))
        blue,box_blue,ink='#006DB6','#B4D3E8','#454545'
        for panel,lim in zip(axes,limits):
            panel.scatter(jitter+.25,positive,s=30,color=blue,alpha=.55,linewidths=0,zorder=3)
            panel.set(ylim=lim,xlim=(.06,.74))
            panel.set_xticks([]);panel.spines['bottom'].set_visible(False)
            panel.spines['left'].set_visible(True)
            panel.tick_params(axis='y',labelsize=21,colors='black')
            panel.spines['left'].set_color('black')
            panel.spines['left'].set_linewidth(1.1)
            panel.grid(axis='y',color='#858585',lw=1.1,linestyle=(0,(1,2.8)),alpha=1);panel.set_axisbelow(True)
        if broken:
            ax.set_yticks(np.arange(0,left_max+1,20));tail.set_yticks([right_min,right_max])
            for panel,y in [(ax,1),(tail,0)]:
                dy=.009*(ax.get_position().height/panel.get_position().height)
                panel.plot([-.012,.012],[y-dy,y+dy],transform=panel.transAxes,
                    color=ink,lw=1.2,clip_on=False)
        ax.boxplot([positive],positions=[.25],orientation='vertical',widths=.28,
            showfliers=False,whis=1.5,patch_artist=True,
            boxprops=dict(facecolor=box_blue,edgecolor=ink,linewidth=1.7),
            medianprops=dict(color=ink,linewidth=2.3),
            whiskerprops=dict(color=ink,linewidth=1.7),capprops=dict(color=ink,linewidth=1.7))
        ax.set_xticks([])
        stats=boxplot_stats(positive,whis=1.5)[0]
        for key in ('whislo','q1','med','q3','whishi'):
            value=float(stats[key]);label=f'{value:.4f}%' if key=='whislo' else f'{value:.2f}%'
            ax.text(.44,value,label,ha='left',
                va='center',fontsize=19,color=ink,clip_on=False)
        fig.supylabel('Increase in cumulative system loss (%)',x=.055,fontsize=23)
        fig.savefig(OUT/'decision_cost_positive_scatter_boxplot_labeled.png',dpi=600,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    audit=dict(states=len(rows),positive_states=len(positive),zero_states=int(np.sum(values==0)),
        undefined_relative_states=len(rows)-len(values),sankey_states=summary['sankey_states'],
        sankey_tie_excluded=summary['sankey_excluded'],numerical_exclusions=summary['numerical_exclusions'],
        box_statistics={k:float(stats[k]) for k in ('whislo','q1','med','q3','whishi')},
        data_sha256=hashlib.sha256((DATA/'state_results.json').read_bytes()).hexdigest(),
        sankey_sha256=hashlib.sha256((DATA/'sankey.csv').read_bytes()).hexdigest(),
        axis_limits=limits,value_axis='y',broken_axis=broken,maximum_positive_percent=float(positive.max()),
        note='Positive values only; all outliers retained; optimistic resolution within simplified near-best actions; 1.5 IQR whiskers')
    (SUPPORT/'ranking_figure_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    with (SUPPORT/'decision_cost_relative.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['state_id','world','loss_increase_percent'])
        writer.writerows((r['state_id'],r['world'],r['relative_cost_percent']) for r in rows)
    print(json.dumps({k:v for k,v in audit.items() if k!='numerical_exclusions'}))

if __name__=='__main__':main()

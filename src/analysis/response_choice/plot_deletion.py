"""Plot signed changes in held-out choice recovery after refitted deletion."""
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import paths
SOURCE=paths.REPO/'outputs/experiments/decision_response/paper_analysis/support/choice_model_importance_20261118'
ROOT=paths.REPO/'.codex/reproductions/standalone_choice_deletion'
OUT=ROOT/'figures'
GROUPS=[('static_road','Road attributes\nand normal\ntraffic'),
        ('current_traffic','Current\ntraffic\nconditions'),
        ('response_all','Additional\ndemand\nrestoration'),
        ('repair','Damage and\nrepair\nconditions')]
AGENTS=[('complete','endoRL agent','#8064A2'),
        ('simplified','exoRL agent','#3979B9')]

def main():
    OUT.mkdir(exist_ok=True)
    (ROOT/'BAR_FIGURE_CONTRACT.md').write_text('''# 1 · Purpose

Compare the change in held-out choice recovery after separately removing four information groups and refitting the remaining coefficients. Negative values indicate poorer recovery of the frozen agent's choices. No preselected conclusion beyond displaying the measured changes.

# 2 · Design

One grouped bar chart with a common linear scale and a stacked legend in the lower right. Colors match the probability contrast figure. The vertical axis shows changes in the rate of agreement with policy choices, expressed in percentage points and labeled with the percent symbol. Dark capped lines span the five fold estimates. Signed numbers above the bars report the mean across folds.

# 3 · Data

Plot 100 times the mean over five held-out folds of ablated accuracy minus original accuracy. Accuracy means uniquely selecting the same road as the relevant frozen agent. Both policies share the same scenario folds. Each removal is separate, not cumulative. Drop the related-OD demand-history category from this figure only, without changing any fitted model or previous results. The displayed four groups follow the user's selected table. The demand-restoration group includes all R-bin terms and R-by-history modifiers.

# 4 · Limits

These are conditional predictive contributions in explanatory choice models, not fractions of causal importance. Overlapping or correlated information can substitute across groups. The common linear scale preserves the much larger static-feature deletion effect for the simplified agent, even though the tiny positive bars become difficult to see. Exact values are exported in the source CSV.
''',encoding='utf-8')
    t=pd.read_csv(ROOT/'importance_summary.csv')
    t=t[t.name.isin([g[0] for g in GROUPS])].copy()
    t['accuracy_change_percentage_points']=-t.accuracy_drop_percentage_points
    folds=pd.read_csv(ROOT/'deletion_folds.csv')
    folds=folds[folds.name.isin([g[0] for g in GROUPS])].copy()
    folds['change']=-100*folds.accuracy_drop
    ranges=folds.groupby(['agent','name']).change.agg(fold_min='min',fold_max='max',fold_mean='mean',fold_count='count').reset_index()
    t=t.merge(ranges,on=['agent','name'],validate='one_to_one')
    assert (t.fold_count==5).all()
    np.testing.assert_allclose(t.accuracy_change_percentage_points,t.fold_mean,atol=1e-10)
    t.to_csv(OUT/'feature_group_deletion_bars_with_ranges_source.csv',index=False)
    style={'font.family':'Arial','font.size':17,'axes.labelsize':16,
           'xtick.labelsize':16,'ytick.labelsize':16,'legend.fontsize':13,
           'legend.frameon':False,'axes.linewidth':1.1}
    with plt.rc_context(style):
        fig,ax=plt.subplots(figsize=(7.14,6.1))
        x=np.arange(len(GROUPS));width=.31
        for j,(agent,label,color) in enumerate(AGENTS):
            group=t[t.agent==agent].set_index('name').loc[[g[0] for g in GROUPS]]
            values=group.accuracy_change_percentage_points.to_numpy()
            assert np.isfinite(values).all()
            pos=x+(j-.5)*(width+.035)
            ax.bar(pos,values,width=width,color=color,edgecolor='none',linewidth=0,label=label,zorder=3)
            ax.errorbar(pos,values,yerr=np.vstack([values-group.fold_min.to_numpy(),group.fold_max.to_numpy()-values]),
                fmt='none',ecolor='#383838',elinewidth=1.3,capsize=5.5,capthick=1.3,zorder=5)
            for px,value,upper in zip(pos,values,group.fold_max.to_numpy()):
                ax.annotate(f'{value:+.2f}'.replace('-', '\N{MINUS SIGN}'),
                    xy=(px,1.0),xytext=(-3 if j==0 else 3,0),textcoords='offset points',
                    ha='center',va='bottom',fontsize=12.5,color='#333333',zorder=6)
        ax.set_ylim(-38,4.5);ax.set_xlim(-.6,3.6)
        ax.set_yticks(np.arange(-35,1,5))
        for y in np.arange(-30,0,5):ax.axhline(y,color='#999999',ls=(0,(1,2)),lw=.8,zorder=0)
        ax.axhline(0,color='#333333',lw=1.2,zorder=4)
        ax.set_xticks(x,[g[1] for g in GROUPS])
        ax.tick_params(axis='x',length=0,pad=12)
        ax.set_ylabel('Change in repair choice\nagreement rate (%)')
        legend=ax.legend(loc='lower right',bbox_to_anchor=(.968,.045),ncol=1,fontsize=16,
                         handlelength=1.25,handletextpad=.5,labelspacing=.4,borderaxespad=0)
        fig.subplots_adjust(left=.18,right=.98,bottom=.16,top=.943)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        legend_bounds=legend.get_window_extent(renderer)
        assert ax.bbox.contains(*legend_bounds.p0) and ax.bbox.contains(*legend_bounds.p1)
        assert legend_bounds.x0>ax.transData.transform((.6,0))[0]
        label_bounds=[label.get_window_extent(renderer) for label in ax.get_xticklabels()]
        assert all(a.x1 < b.x0 for a,b in zip(label_bounds,label_bounds[1:]))
        fig.savefig(OUT/'feature_group_deletion_bars_with_ranges_labeled.png',dpi=240,facecolor='white')
        plt.close(fig)
    qa=dict(source='importance_summary.csv',sign='ablated accuracy minus original accuracy',
        groups=[g[0] for g in GROUPS],omitted_display_only='local_history',model_refit=False,
        range_definition='Minimum and maximum of five held-out fold differences, not a confidence interval',
        figure_width_inches=7.14,figure_height_inches=6.1,width_reduction_percent=30,
        mean_labels='Signed five-fold means, two decimals, aligned on the same horizontal baseline at y=1.0; upper axis limit=4.5',
        values=t[['agent','name','accuracy_change_percentage_points','fold_min','fold_max']].to_dict('records'),
        sha256=hashlib.sha256((OUT/'feature_group_deletion_bars_with_ranges_source.csv').read_bytes()).hexdigest())
    (OUT/'feature_group_deletion_bars_with_ranges_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    manifest=ROOT/'manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text(encoding='utf-8'))
        m['files']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='manifest.json'}
        manifest.write_text(json.dumps(m,indent=2),encoding='utf-8')
    print(t[['agent','name','accuracy_change_percentage_points']].to_string(index=False))

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    for name in ('importance_summary.csv','deletion_folds.csv'):
        shutil.copy2(SOURCE/name,ROOT/name)
    main()

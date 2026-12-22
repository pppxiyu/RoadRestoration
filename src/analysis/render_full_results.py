"""Render three reproducible full-response RL result groups, PNG only."""
from pathlib import Path
import sys,json,hashlib,itertools,argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
from src.analysis.full_rl_source import source, diagnostics
HERE=diagnostics()
INPUTS=HERE/'inputs'
OUT=Path(__import__('os').environ.get('RESULTS_OUTPUT',ROOT/'.codex/reproductions/full_rl'));OUT.mkdir(parents=True,exist_ok=True)
SUPPORT=OUT/'support';SUPPORT.mkdir(exist_ok=True)
SRC=SUPPORT/'source_data';SRC.mkdir(exist_ok=True)
from src.analysis.panel_alignment import require_matplotlib_panel_alignment
BASE=source()/'base'
ROUNDS=[source()/f'improvement/round_{i:03d}' for i in range(1,9)]
SOURCES={};STATS={}
BLUE='#4579AB';PURPLE='#7046A3';GRAY='#9EA7B1';ORANGE='#D18A42';GREEN='#328C82'
plt.rcParams.update({'font.family':'Arial','font.size':18,'axes.titlesize':21,'axes.labelsize':19,'xtick.labelsize':16,'ytick.labelsize':16,'legend.fontsize':15,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1,'lines.linewidth':2.6,'axes.titlepad':18,'savefig.facecolor':'white','figure.facecolor':'white'})
def record(p):SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def js(p):return json.loads(record(p).read_text(encoding='utf8'))
def csv(p):return pd.read_csv(record(p))
def tidy(ax):ax.grid(axis='y',color='#E3E6EB',lw=.8);ax.set_axisbelow(True)
def export(fig,name,dpi=300):
    fig.canvas.draw()
    if len(fig.axes)>1:require_matplotlib_panel_alignment(fig,json_out=SUPPORT/f'{name}.alignment.json',strict=True)
    fig.savefig(OUT/f'{name}.png',dpi=dpi,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
def training():
    d=csv(BASE/'log/training.csv');validation=d.dropna(subset=['validation_objective'])
    rewards=js(BASE/'log/episode_rewards.json')
    assert len(d)==len(rewards)==426
    np.testing.assert_allclose(d.training_reward,[np.mean([w['cumulative_reward'] for w in row['worlds']]) for row in rewards],rtol=0,atol=1e-10)
    d['reward_trailing20']=d.training_reward.rolling(20,min_periods=1).mean()
    d['loss_trailing20']=d.training_objective.rolling(20,min_periods=1).mean()
    d.to_csv(SRC/'training_log.csv',index=False)
    rounds=[js(p/'summary.json')['validation'] for p in ROUNDS]
    pd.DataFrame(dict(round=range(9),validation_loss=[float(d.validation_objective.min())]+rounds)).to_csv(SRC/'outer_rounds.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,7.5));right=ax.twinx()
    fig.subplots_adjust(left=.115,right=.885,bottom=.14,top=.87)
    lines=ax.plot(d.episode,d.loss_trailing20,color='#006DB6',lw=2.5,label='Training loss')
    lines+=ax.plot(validation.episode,validation.validation_objective,color='#F6AB58',marker='o',ls='--',lw=2.7,ms=6,markeredgewidth=0,label='Validation loss')
    lines+=right.plot(d.episode,d.reward_trailing20,color='#008F72',lw=2.5,label='Training reward')
    selection=js(BASE/'results/policy_selection.json')
    selected_episode=int(selection['selected_episode'])
    selected_row=validation.loc[validation.episode.eq(selected_episode)]
    assert len(selected_row)==1
    selected_loss=float(selected_row.validation_objective.iloc[0])
    np.testing.assert_allclose(selected_loss,selection['validation_objective'],rtol=0,atol=1e-10)
    ax.scatter([selected_episode],[selected_loss],marker='o',s=105,color='#C8752D',edgecolors='none',zorder=6)
    ax.annotate('Selected model',xy=(selected_episode,selected_loss),xytext=(0,-56),textcoords='offset points',ha='center',va='top',fontsize=17,color='#252525',arrowprops=dict(arrowstyle='-',color='#252525',lw=1))
    ax.set(xlabel='Training episode',ylabel='Mean cumulative system loss',xlim=(0,int(d.episode.max())))
    right.set_ylabel('Mean cumulative reward',color='black')
    for axis in (ax,right):
        axis.tick_params(axis='both',labelsize=20,colors='black',width=1.1)
        axis.xaxis.label.set_size(23);axis.yaxis.label.set_size(23)
        axis.yaxis.label.set_color('black')
        for spine in axis.spines.values():
            spine.set_visible(True);spine.set_color('black');spine.set_linewidth(1.2)
    ax.grid(axis='y',color='#858585',lw=1.1,linestyle=(0,(1,2.8)),alpha=1)
    ax.set_axisbelow(True)
    legend_lines=[lines[2],lines[0],lines[1]]
    fig.legend(legend_lines,[l.get_label() for l in legend_lines],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.985),fontsize=ax.xaxis.label.get_size(),handlelength=1.7,columnspacing=1.0,handletextpad=.6)
    export(fig,'01_training_process',dpi=600)
    STATS['training']=dict(episodes=len(d),reward_recorded=True,worlds_per_episode=8,validation_worlds=11,selected_base_episode=selected_episode,selected_round=3,round_losses=rounds,training_timing='Pre-update policy; validation is post-update; reward is not negative system loss')

def recovery():
    from src.analysis.full_daily_data import load, matrix, curve, assert_unchanged
    saved, daily, abc, days, sources = load()
    SOURCES.update(sources)
    frame = abc[abc.method == 'RL'].copy()
    ids = saved['scenarios']
    assert sorted(frame.scenario.unique()) == ids
    arrays = {m: matrix(frame, m, days, ids) for m in ['A','B','C','net','demand_gap_normal']}
    np.testing.assert_allclose(arrays['A'] + arrays['B'] - arrays['C'], arrays['net'], rtol=0, atol=1e-10)
    # These two series are exactly the RL means removed from figure 04.
    for metric in ['A','B']:
        old = next(c for c in saved['curves'] if c['method']=='RL' and c['metric']==metric)
        np.testing.assert_allclose(arrays[metric].mean(axis=1),old['mean'],rtol=0,atol=1e-10)
    # Check the demand gap against the independently stored served-trip fraction.
    served = matrix(daily['RL'],'total_flow_fraction',days,ids)
    forecast = 1 - np.asarray(saved['no_road_damage_baselines']['flow_loss'])
    np.testing.assert_allclose(arrays['demand_gap_normal'],forecast[:,None]-served,rtol=0,atol=1e-9)
    means = pd.DataFrame({'day': days,
        'no_road_damage_demand_percent_normal':100*forecast,
        'actual_served_demand_percent_normal':100*served.mean(axis=1),
        'demand_gap_percent_normal':100*arrays['demand_gap_normal'].mean(axis=1),
        **{m:arrays[m].mean(axis=1) for m in ['A','B','C','net']}})
    np.testing.assert_allclose(means.no_road_damage_demand_percent_normal-means.actual_served_demand_percent_normal,
        means.demand_gap_percent_normal,rtol=0,atol=1e-7)
    # Preserve diagnostic B (total congestion), and derive the displayed excess per scenario.
    arrays['additional_congestion'] = arrays['B'] - arrays['C']
    np.testing.assert_allclose(arrays['A'] + arrays['additional_congestion'], arrays['net'], rtol=0, atol=1e-10)
    means['additional_congestion'] = arrays['additional_congestion'].mean(axis=1)
    means.to_csv(SRC/'recovery_mechanism_means.csv',index=False)
    rows=[]
    for i,day in enumerate(days):
        for j,scenario in enumerate(ids):
            rows.append(dict(scenario=scenario,day=int(day),no_road_damage_demand_fraction=float(forecast[i]),
                actual_served_demand_fraction=float(served[i,j]),**{m:float(v[i,j]) for m,v in arrays.items()}))
    pd.DataFrame(rows).to_csv(SRC/'recovery_mechanism_scenarios.csv',index=False)
    fig,panels=plt.subplots(2,1,figsize=(14,8.65),sharex=True,gridspec_kw={'height_ratios':[.55,.8]})
    fig.subplots_adjust(left=.13,right=.87,bottom=.15,top=.90,hspace=.65)
    demand_ax,ax=panels;right=ax.twinx()
    # Pointwise scenario percentiles use the same carried-forward trajectories as the means.
    quantiles = {'day': days}
    for axis, metric, values, color, scale in [
        (demand_ax, 'no_road_damage_demand_fraction', np.broadcast_to(forecast[:, None], served.shape), '#F6AB58', 100),
        (demand_ax, 'actual_served_demand_fraction', served, '#006DB6', 100),
        (ax, 'demand_gap_normal', arrays['demand_gap_normal'], '#76559A', 100),
        (right, 'A', arrays['A'], '#D85C45', 1),
        (right, 'additional_congestion', arrays['additional_congestion'], '#008F72', 1),
    ]:
        low, high = np.quantile(values * scale, [.1, .9], axis=1, method='linear')
        quantiles[metric + '_p10'] = low
        quantiles[metric + '_p90'] = high
        axis.fill_between(days, low, high, color=color, alpha=.17, linewidth=0, zorder=1)
    pd.DataFrame(quantiles).to_csv(SRC/'recovery_mechanism_percentiles.csv', index=False)
    demand_ax.plot(days,means.no_road_damage_demand_percent_normal,color='#F6AB58',ls='-',lw=2.8,label='Hypothetical: no damage')
    demand_ax.plot(days,means.actual_served_demand_percent_normal,color='#006DB6',lw=2.8,label='Actual: under restoration by endoRL')
    demand_ax.set(ylabel='Demand\n(% of normal\ndemand)',xlim=(1,int(days[-1])),
        xticks=np.arange(1,int(days[-1])+1,20),ylim=(-1,103),yticks=np.arange(0,101,25))
    legend_fontsize = 23
    demand_ax.legend(loc='lower center',bbox_to_anchor=(.5,1.035),ncol=2,
                     frameon=False,fontsize=legend_fontsize,handlelength=1.4,
                     handletextpad=.5,columnspacing=.9,borderaxespad=0)
    lines=ax.plot(days,means.demand_gap_percent_normal,color='#76559A',lw=2.8,label='Unmet demand')
    for metric,color,ls,label in [('A','#D85C45','-','Direct damage-induced delay (min)'),
                                ('additional_congestion','#008F72','-','Additional congestion-induced delay (min)')]:
        lines+=right.plot(days,means[metric],color=color,ls=ls,lw=2.7,label=label)
    ax.set(xlabel='Days after disaster',ylabel='Unmet demand\n(% of normal demand)',xlim=(1,int(days[-1])),xticks=np.arange(1,int(days[-1])+1,20),yticks=np.arange(0,25.1,5))
    right.set_ylabel('Delay time (min)')
    for axis in (demand_ax,ax,right):
        axis.tick_params(axis='both',labelsize=20,colors='black',width=1.1)
        axis.xaxis.label.set_size(23);axis.yaxis.label.set_size(23)
        axis.yaxis.label.set_color('black')
        for spine in axis.spines.values():
            spine.set_visible(True);spine.set_color('black');spine.set_linewidth(1.2)
    ax.set_ylim(bottom=min(0,float(means.demand_gap_percent_normal.min()))-.1)
    right.set_ylim(bottom=min(-.1, min(quantiles[m+'_p10'].min() for m in ['A','additional_congestion'])-.1))
    for axis in panels:
        axis.grid(axis='y',color='#858585',lw=1.1,linestyle=(0,(1,1.8)))
        axis.set_axisbelow(True)
        # Hide the outermost horizontal gridlines while retaining ticks and frames.
        ticks = axis.get_yticks()
        lower, upper = axis.get_ylim()
        visible_positions = ticks[(ticks >= lower) & (ticks <= upper)]
        for position, line in zip(ticks, axis.get_ygridlines()):
            if position in (visible_positions[0], visible_positions[-1]):
                line.set_visible(False)
    legend_options=dict(loc='lower center',frameon=False,fontsize=legend_fontsize,
                        handlelength=1.4,handletextpad=.5,columnspacing=1.0,borderaxespad=0)
    long_legend=ax.legend([lines[2]],[lines[2].get_label()],bbox_to_anchor=(.5,1.035),
                          ncol=1,**legend_options)
    ax.add_artist(long_legend)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    row_top=ax.transAxes.inverted().transform((0,long_legend.get_window_extent(renderer).y1+4))[1]
    short_legend=ax.legend(lines[:2],[line.get_label() for line in lines[:2]],
                           bbox_to_anchor=(.5,row_top),ncol=2,**legend_options)
    fig.canvas.draw()
    for legend in (long_legend,short_legend):
        box=legend.get_window_extent(fig.canvas.get_renderer())
        frame_box=ax.get_window_extent()
        assert box.x0>=frame_box.x0 and box.x1<=frame_box.x1
        assert abs((box.x0+box.x1)-(frame_box.x0+frame_box.x1))<1e-6

    for axis in (demand_ax, ax, right):
        for line in axis.lines:
            line.set_zorder(3)
    STATS['recovery']=dict(scenarios=50,horizon=len(days),method='Final full-environment RL, validation-selected A round 3',
        aggregation='Equal-weight mean over the same 50 test scenarios',
        demand_gap='100 * (external demand minus actually served demand) / normal total OD demand; not 100 minus the original recovery percentage',
        demand_panel='No-road-damage demand recovery and actual served demand, both as percent of normal total OD. Their vertical difference equals the lower-panel demand gap in percentage points.',
        time_weighting='External demand weights on reachable OD pairs, then equal scenario weights',
        components=dict(A='Damaged-network free-flow cost minus intact-network free-flow cost',B='Actual traffic cost minus damaged-network free-flow cost',C='Intact reference traffic cost minus intact-network free-flow cost',additional_congestion='B minus C, computed per scenario before aggregation; A plus additional congestion equals net'),
        after_episode_end='Last observed values carried forward to day 118, not newly simulated',
        uncertainty='Pointwise 10th–90th empirical percentiles across the 50 scenarios, with linear interpolation; central curves remain equal-weight means',
        displayed_delays=['A','additional_congestion'],
        additional_congestion_peak=dict(day=int(means.loc[means.additional_congestion.idxmax(),'day']),minutes=float(means.additional_congestion.max())),
        removed_baselines=True,adopted_A_trajectory_replayed=True)
    assert_unchanged(sources)
    (SUPPORT/'recovery_trajectory_audit.json').write_text(json.dumps(dict(statistics=STATS['recovery'],source_sha256=sources),indent=2),encoding='utf8')
    export(fig,'03_recovery_trajectory',dpi=600)

def actions():
    js(HERE/'action_complete.json');contract=js(HERE/'action_contract.json')
    names=contract['diagnostics_models'];pairs=[];state_acc=[];top_rows=[]
    for i in range(50):
        d=js(HERE/'action_results'/f'test_{i:03d}.json');cost=np.array([b['remaining_loss'] for b in d['branches']]);qs=np.array(d['q_values'])
        a,b=np.triu_indices(len(cost),1);actual=cost[b]-cost[a];eligible=abs(actual)>1e-8
        # The simulation ranking is shared by all networks. Include cutoff ties.
        top_masks={}
        for n in [3,6,9]:
            cutoff=np.sort(cost)[min(n,len(cost))-1]
            member=cost<=cutoff+1e-8
            top_masks[n]=((member[a]&member[b])&eligible,member)
        assert np.array_equal(top_masks[9][0],eligible)
        acc=[]
        for k,name in enumerate(names):
            pred=qs[k,a]-qs[k,b]
            acc.append(float(np.mean((pred[eligible]*actual[eligible])>0)))
            for n in [3,6,9]:
                mask,member=top_masks[n]
                assert mask.any()
                correct=int(np.count_nonzero(pred[mask]*actual[mask]>0))
                top_rows.append(dict(scenario=d['scenario'],model=name,round=k,top_x=n,
                    candidates=len(cost),top_action_count=int(member.sum()),
                    eligible_pairs=int(mask.sum()),correct_pairs=correct,
                    accuracy=correct/int(mask.sum())))
            for j in range(len(a)):pairs.append(dict(scenario=d['scenario'],model=name,round=k,road_a=d['roads'][a[j]],road_b=d['roads'][b[j]],actual_advantage=float(actual[j]),predicted_advantage=float(pred[j]),eligible_for_accuracy=bool(eligible[j]),**{f'within_top_{n}':bool(top_masks[n][0][j]) for n in [3,6,9]}))
        state_acc.append(acc)
    pair=pd.DataFrame(pairs);pair.to_csv(SRC/'heldout_action_pairs.csv',index=False)
    values=np.array(state_acc);pd.DataFrame(values,index=[f'test_{i:03d}' for i in range(50)],columns=names).to_csv(SRC/'state_pair_accuracy.csv',index_label='scenario')
    means=100*values.mean(axis=0);rng=np.random.default_rng(20261107)
    boot=100*values[rng.integers(0,50,(2000,50))].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975],axis=0)
    top=pd.DataFrame(top_rows);top.to_csv(SRC/'topx_pair_state_accuracy.csv',index=False)
    np.testing.assert_allclose(top[top.top_x==9].pivot(index='scenario',columns='round',values='accuracy').reindex(columns=range(len(names))).to_numpy(),values)
    top_summary=[]
    for n in [3,6,9]:
        t=top[top.top_x==n].pivot(index='scenario',columns='round',values='accuracy').reindex(columns=range(len(names))).to_numpy()
        draws=np.random.default_rng(20261107).integers(0,50,(2000,50))
        intervals=np.quantile(100*t[draws].mean(axis=1),[.025,.975],axis=0)
        for k,name in enumerate(names):
            top_summary.append(dict(model=name,round=k,top_x=n,accuracy_percent=float(100*t[:,k].mean()),
                total_pairs=int(top[(top.top_x==n)&(top['round']==k)].eligible_pairs.sum()),states=50,
                bootstrap_lower=float(intervals[0,k]),bootstrap_upper=float(intervals[1,k])))
    ts=pd.DataFrame(top_summary);ts.to_csv(SRC/'topx_pair_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(16,9.2));fig.subplots_adjust(left=.085,right=.985,bottom=.17,top=.88,wspace=.23)
    for ax in axes:
        ax.set_box_aspect(1)
        ax.tick_params(labelsize=21,colors='black',width=1.1)
        ax.xaxis.label.set_size(24);ax.yaxis.label.set_size(24)
        ax.title.set_fontsize(25)
        for spine in ax.spines.values():
            spine.set_visible(True);spine.set_color('black');spine.set_linewidth(1.2)
    displayed=pair[pair['round']<=3];observations=np.r_[displayed.actual_advantage,displayed.predicted_advantage]
    low=float(observations.min());high=float(observations.max());pad=.04*(high-low);low-=pad;high+=pad
    # Compress only an empty negative interval shared by both axes. Keep every point.
    unique=np.unique(observations);gaps=np.diff(unique);possible=np.flatnonzero((gaps>2)&(unique[1:]<-2))
    broken=None
    if len(possible):
        i=possible[np.argmax(gaps[possible])];bl,bh=float(unique[i]+.1),float(unique[i+1]-.1);gap=.35
        def forward(v):
            v=np.asarray(v);return np.where(v<bl,v,np.where(v<=bh,bl+(v-bl)*gap/(bh-bl),v-(bh-bl-gap)))
        def inverse(v):
            v=np.asarray(v);return np.where(v<bl,v,np.where(v<=bl+gap,bl+(v-bl)*(bh-bl)/gap,v+(bh-bl-gap)))
        axes[0].set_xscale('function',functions=(forward,inverse));axes[0].set_yscale('function',functions=(forward,inverse));broken=[bl,bh]
    ax=axes[0];trends=[]
    for k,color in enumerate(['#006DB6','#F6AB58','#008F72','#76559A']):
        d=pair[pair['round']==k];ax.scatter(d.actual_advantage,d.predicted_advantage,s=20,alpha=.5,color=color,edgecolors='none',label=names[k])
        slope,intercept=np.polyfit(d.actual_advantage,d.predicted_advantage,1)
        xx=np.linspace(broken[1] if broken else low,high,300);yy=slope*xx+intercept
        ax.plot(xx,yy,color=color,alpha=.8,lw=2.5)
        trends.append(dict(model=names[k],slope=float(slope),intercept=float(intercept)))
    segments=[(low,broken[0]),(broken[1],high)] if broken else [(low,high)]
    for a,b in segments:ax.plot([a,b],[a,b],'--',color='#444B55',lw=1.5)
    ax.axhline(0,color='#858585',lw=1,linestyle=(0,(1,2.8)));ax.axvline(0,color='#858585',lw=1,linestyle=(0,(1,2.8)))
    ax.set(xlabel='Simulated Q-value difference\nbetween two alternative roads',ylabel='Predicted Q-value difference\nbetween two alternative roads',xlim=(low,high),ylim=(low,high));ax.set_aspect('equal',adjustable='box')
    if broken:
        frac=float((forward((bl+bh)/2)-forward(low))/(forward(high)-forward(low)))
        ticks=ax.get_xticks();ticks=ticks[(ticks<=bl)|(ticks>=bh)];ax.set_xticks(ticks);ax.set_yticks(ticks);ax.set_xlim(low,high);ax.set_ylim(low,high)
        for off in [-.004,.004]:
            for xs,ys in [([frac+off-.004,frac+off+.004],[-.009,.009]),([-.009,.009],[frac+off-.004,frac+off+.004]),([frac+off-.004,frac+off+.004],[.991,1.009]),([.991,1.009],[frac+off-.004,frac+off+.004])]:
                ax.plot(xs,ys,transform=ax.transAxes,color='white',lw=5,clip_on=False);ax.plot(xs,ys,transform=ax.transAxes,color='#333333',lw=1.4,clip_on=False)
    ax=axes[1]
    for n,color,marker,ls,label in [(9,'#76559A','o','-','All action pairs'),(6,'#008F72','s','--','Pairs within top 6'),(3,'#006DB6','^','-.','Pairs within top 3')]:
        t=ts[(ts.top_x==n)&(ts['round']<=3)].sort_values('round')
        ax.plot(range(4),t.accuracy_percent,color=color,marker=marker,ls=ls,ms=8,markeredgewidth=0,lw=2.6,label=label)
        ax.fill_between(range(4),t.bootstrap_lower,t.bootstrap_upper,color=color,alpha=.12,linewidth=0)
    ax.fill_between([],[],[],color=GRAY,alpha=.2,label='95% bootstrap CI')
    ax.set(xlabel='Improvement round',ylabel='Correctly ordered action pairs (%)',xticks=range(4),xticklabels=['0\nBase','1','2','3\nSelected'],ylim=(35,85),yticks=np.arange(40,81,10))
    ax.grid(axis='y',color='#858585',lw=1.1,linestyle=(0,(1,2.8)));ax.set_axisbelow(True)
    for tick,gridline in zip(ax.get_yticks(),ax.get_ygridlines()):
        if np.isclose(tick,40):gridline.set_visible(False)
    for panel in axes:
        handles,labels=panel.get_legend_handles_labels()
        box=panel.get_position()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=((box.x0+box.x1)/2,box.y1+.018),
                   frameon=False,fontsize=24,ncol=2,markerscale=1.6,borderaxespad=0,
                   handlelength=1.2,columnspacing=.5,handletextpad=.5,labelspacing=.35)
    fig.canvas.draw();bb=axes[0].get_window_extent();xy=axes[0].transData.transform([[0,0],[1,1]])
    angle=float(np.degrees(np.arctan2(*(xy[1]-xy[0])[::-1])));assert abs(angle-45)<1e-8 and abs(bb.width-bb.height)<1e-6
    (SUPPORT/'action_plot_geometry.json').write_text(json.dumps(dict(all_points_visible=True,broken_interval=broken,y_equals_x_angle_degrees=angle,displayed_rounds=[0,1,2,3]),indent=2))
    (SUPPORT/'action_trend_lines.json').write_text(json.dumps(trends,indent=2))
    export(fig,'02_action_value_verification',dpi=600)
    STATS['actions']=dict(states=50,decision_index=2,unique_action_pairs=int(len(pair)/len(names)),models=names,accuracy_percent=means.tolist(),displayed_rounds=[0,1,2,3],contract=contract,topx_pair_summary=top_summary,pair_weighting='Both actions within simulated top X, ties within 1e-8, equal-state average, 2000 scenario bootstrap replicates')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--without-actions',action='store_true');ap.add_argument('--recovery-only',action='store_true');ap.add_argument('--training-only',action='store_true');ap.add_argument('--actions-only',action='store_true');a=ap.parse_args()
    if a.actions_only:
        from src.analysis.full_rl_source import verify
        verification=verify()
        actions()
        for p,h in SOURCES.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
        (SUPPORT/'action_plot_audit.json').write_text(json.dumps(dict(statistics=STATS['actions'],source_verification=verification,source_sha256=SOURCES,png_only=True),indent=2),encoding='utf8')
        return
    if a.training_only:
        training()
        for p,h in SOURCES.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
        (SUPPORT/'training_plot_audit.json').write_text(json.dumps(dict(statistics=STATS['training'],source_sha256=SOURCES,png_only=True),indent=2),encoding='utf8')
        return
    if a.recovery_only:
        recovery();return
    training();recovery()
    if not a.without_actions:actions()
    for p,h in SOURCES.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    (SUPPORT/'plot_audit.json').write_text(json.dumps(dict(statistics=STATS,source_sha256=SOURCES,png_only=True),indent=2),encoding='utf8')
    print(json.dumps(STATS,indent=2))
if __name__=='__main__':main()

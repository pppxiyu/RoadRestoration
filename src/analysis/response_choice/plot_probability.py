"""Display paired probability contrasts without smoothing."""
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from . import paths
SOURCE=paths.REPO/'outputs/experiments/decision_response/paper_analysis/support/probability_change_20261118'
ROOT=paths.REPO/'.codex/reproductions/standalone_choice_probability'
COLORS={'complete':'#7B5FA3','simplified':'#3775BA'}

def main():
    table=pd.read_csv(ROOT/'probability_change_summary.csv')
    (ROOT/'figures').mkdir(exist_ok=True)
    (ROOT/'FIGURE_CONTRACT.md').write_text('''# 1 · Purpose

Compare the model-predicted selection probability change for the same one-percentage-point increase in one candidate's additional demand restoration, evaluated over identical reference candidate records. Do not presuppose which agent has a larger contrast.

# 2 · Display

Use the existing Python matplotlib workflow. One panel, ten congestion bins, paired bootstrap boxes, full frame, zero reference, interior dotted grids, no smoothing or overall title. Purple indicates the full-environment agent and blue the simplified-environment agent. The diamond shows the original fitted estimate. Boxes show bootstrap quartiles and whiskers show the pointwise 95% interval from 300 paired scenario resamples. PNG only, 10.2 by 6.5 inches at 230 dpi, large Arial text. Export numerical source tables and reproducible scripts.

# 3 · Scope

This is a standardized descriptive contrast from the existing regressions, not an intervention on agent inputs or a causal estimate. Full candidate sets are kept. Candidate-average contrasts use the actual history modifiers, rather than the centred history reference of the old coefficient plot. The final bin includes extreme congestion observations and is located at its median, not its upper edge. Bootstrap selection, basis and reference records are fixed.
''',encoding='utf-8')
    plot=table[(table.bin>0)&(table.metric=='change_1')&(table.agent!='difference')]
    centres=plot[plot.agent=='complete'].congestion_median.to_numpy()
    width=np.minimum(np.r_[np.diff(centres)[0],np.diff(centres)],np.r_[np.diff(centres),np.diff(centres)[-1]])*.25
    width=np.clip(width,.16,.85)
    style={'font.family':'Arial','font.size':17,'axes.labelsize':19,'xtick.labelsize':16,'ytick.labelsize':16,'axes.linewidth':1.1,'legend.frameon':False}
    with plt.rc_context(style):
        fig,ax=plt.subplots(figsize=(10.2,6.5))
        for a,side in [('complete',-1),('simplified',1)]:
            t=plot[plot.agent==a];color=COLORS[a];pos=centres+side*.65*width
            stats=[dict(med=r.median,q1=r.q25,q3=r.q75,whislo=r.lo,whishi=r.hi,fliers=[]) for r in t.itertuples()]
            ax.bxp(stats,positions=pos,widths=width,manage_ticks=False,showfliers=False,patch_artist=True,
                boxprops=dict(facecolor=matplotlib.colors.to_rgba(color,.2),edgecolor=color,linewidth=1.3),
                medianprops=dict(color=color,linewidth=1.6),whiskerprops=dict(color=color,linewidth=1.1),capprops=dict(color=color,linewidth=1.1))
            ax.scatter(pos,t.estimate,color=color,marker='D',s=30,edgecolors='white',linewidths=.5,zorder=4)
        ax.axhline(0,color='#444444',lw=1.1)
        ax.set_xlim(0,35)
        span=plot.hi.max()-plot.lo.min();ax.set_ylim(min(0,plot.lo.min())-.08*span,plot.hi.max()+.08*span)
        ax.set_xlabel('Related-OD congestion before the decision\n(minutes per served trip)')
        ax.set_ylabel('Average change in selection probability\n(percentage points)')
        handles=[Patch(facecolor=matplotlib.colors.to_rgba(COLORS[a],.2),edgecolor=COLORS[a],label=label) for a,label in [('complete','Full-environment agent'),('simplified','Simplified-environment agent')]]
        fig.legend(handles=handles,ncol=2,loc='upper center',bbox_to_anchor=(.57,.99),fontsize=16,handlelength=1.4,columnspacing=1.5)
        fig.subplots_adjust(left=.17,right=.98,bottom=.21,top=.88)
        fig.canvas.draw()
        low,high=ax.get_ylim();ticks=[x for x in ax.get_yticks() if low<=x<=high]
        for y in ticks[1:-1]:
            if abs(y)>1e-12:ax.axhline(y,color='#999999',lw=.8,ls=(0,(1,2)),zorder=0)
        fig.savefig(ROOT/'figures/probability_change_by_congestion.png',dpi=230,facecolor='white')
        plt.close(fig)
    lines=['# 1 · 计算对象','','沿用上一版10个拥堵区间的条件选择模型，不重新筛选变量或调整模型复杂度。完整与简化agent使用完全相同的1000个场景、9996个决策状态和52690条候选道路记录。','',
    '每次只把一条候选道路的额外需求恢复R增加1个百分点，保持该道路的其他属性、全部竞争道路及它们的R不变。重新计算该候选道路的选择概率。对每条候选道路独立重复这一操作，不把所有道路的R同时增加。','',
    '设该道路原有概率为p，其所在状态下的完整R系数为b，则新概率为 p exp(b) / (1-p+p exp(b))。报告100倍的新旧概率差，单位是选择概率的百分点。b包含该拥堵区间的R系数以及R与实际历史状态的交互。为避免高概率的数值舍入，程序直接使用候选道路相对于其他全部道路的log odds计算。','',
    '# 2 · 汇总结果','','下表在同一批候选道路记录上等权平均。两个agent的差值使用同一次场景重抽样配对计算。','','| Agent或差值 | 平均概率变化，百分点 | 95%区间 |','|---|---:|---|']
    for a,label in [('complete','完整agent'),('simplified','简化agent'),('difference','完整减简化')]:
        r=table[(table.bin==0)&(table.metric=='change_1')&(table.agent==a)].iloc[0]
        lines.append(f'| {label} | {r.estimate:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] |')
    lines+=['','# 3 · 分段结果','','| 拥堵中位数 | 完整agent | 简化agent | 配对差值的95%区间 |','|---|---:|---:|---|']
    for j in range(1,11):
        t=table[(table.bin==j)&(table.metric=='change_1')].set_index('agent');a=t.loc['complete'];b=t.loc['simplified'];c=t.loc['difference']
        lines.append(f'| {a.congestion_median:.2f} | {a.estimate:+.3f} | {b.estimate:+.3f} | [{c.lo:+.3f}, {c.hi:+.3f}] |')
    lines+=['','# 4 · 步长与权重核验','','| 计算方式 | 完整agent | 简化agent |','|---|---:|---:|']
    for metric,label in [('change_1','增加1个百分点'),('change_01_per_unit','增加0.1个百分点，再除以0.1'),('marginal_per_unit','原位置的瞬时边际变化'),('change_1_state_equal','增加1个百分点，按候选集合大小倒数加权')]:
        t=table[(table.bin==0)&(table.metric==metric)].set_index('agent')
        lines.append(f'| {label} | {t.loc["complete","estimate"]:+.3f} | {t.loc["simplified","estimate"]:+.3f} |')
    lines+=['','有限步长与瞬时边际变化不同，这是概率非线性的结果，不能把增加1个百分点的变化外推成任意幅度的线性变化。全体记录的主分析按候选道路等权，候选数量较多的状态权重较大。敏感性分析用候选数量倒数加权，使整体汇总中各决策状态权重相同。分段内仍沿用该行权重。','',
    '# 5 · 与旧系数图的关系','','旧图展示历史基函数取中心值时的log odds系数。本图使用每条记录的实际历史状态，先得到完整的局部R系数，再计算选择概率差。因此并不是把旧曲线的纵轴简单换算。两种agent可以在共同的概率单位上比较预测变化，但该结果仍依赖各自回归模型的还原能力、控制变量和候选集合。','',
    '两种回归的原五折唯一选择还原率分别约为67.23%和94.07%。本次没有更改选择模型，所以这些指标没有改变。较低的完整agent还原率意味着其解释仍有遗漏，不能把概率差当成对真实agent的直接干预效果。','',
    '# 6 · 不确定性与复现','','300次配对场景自助抽样，每次重新拟合两个agent的完整系数，再统一在原52690条参考记录上计算概率变化。固定模型选择、区间边界、基函数、惩罚参数与参考分布，区间不包含模型筛选不确定性。箱体表示自助估计的中间50%，须线表示逐点95%区间，菱形表示原始拟合结果。','',
    '单候选变化公式已经与实际修改一条记录后重建完整设计矩阵、重算全部候选概率的结果核对。range_check.csv给出R增加1个百分点后超过本拥堵区间观测最大值的比例。位于观测范围内也不保证有充分的联合条件支持。所有结果属于模型调整后的统计关联，不是已经识别的因果效应。','',
    '先运行 python analyze.py，再运行 python plot_and_report.py。模型、原数据与上一版结果均保留。新数据、完整自助系数和复现程序只写入本沙盒目录。']
    lines+=['','概率变化也受原始预测概率影响。接近0或1的预测概率对同样的log odds变化可能较不敏感。因此，两个agent的概率变化差异可以比较，但不等同于纯粹的偏好权重差异。跨拥堵区间的样本组成也不同，图形不能单独证明拥堵造成了这种变化。']
    (ROOT/'RESULTS_CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='manifest.json'}
    (ROOT/'manifest.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
    print(table[(table.metric=='change_1')].to_string(index=False))

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    shutil.copy2(SOURCE/'probability_change_summary.csv',ROOT/'probability_change_summary.csv')
    main()

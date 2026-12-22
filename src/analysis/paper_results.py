"""Verify preserved paper artifacts or export an exact copy to a new directory.

This does not claim that copying the accepted images is a simulation rerun.
Use src.analysis.results to verify experimental inputs and regenerate plots.
"""
from pathlib import Path
import argparse,hashlib,json,re,shutil

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'doc/slides/paper_artifact_manifest.json'

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def registry():
    if not MANIFEST.is_file():
        raise FileNotFoundError('The local publication archive is required: '+str(MANIFEST))
    return json.loads(MANIFEST.read_text(encoding='utf8'))

def table_statistics():
    import numpy as np
    import pandas as pd
    metrics=['time_loss','flow_loss','cost']
    raw=pd.read_csv(ROOT/'outputs/deliverable/tables/1/scenario_cumulative_losses.csv')
    table=pd.read_csv(ROOT/'outputs/deliverable/tables/1/summary.csv').set_index('Method')
    for method,group in raw.groupby('method'):
        assert len(group)==50 and group.scenario.nunique()==50
        for metric in metrics:
            np.testing.assert_allclose([group[metric].mean(),*group[metric].quantile([.1,.9]).to_numpy()],
                [table.loc[method,f'{metric}_{suffix}'] for suffix in ['mean','p10','p90']],rtol=0,atol=1e-10)
    latex=(ROOT/'outputs/deliverable/tables/1/table.tex').read_text(encoding='utf8')
    for method,row in table.iterrows():
        line=next(s for s in latex.splitlines() if s.startswith(method+' &') or s.startswith('\\textbf{'+method+'} &'))
        actual=[float(x) for x in re.findall(r'\d+\.\d+',line.split('&',1)[1])]
        expected=[]
        for metric in metrics:
            expected += [float(f'{row[f"{metric}_{v}"]:.2f}') for v in ['mean','p10','p90']]
            if method!='endoRL':expected.append(float(f'{row[f"{metric}_endoRL_reduction_percent"]:.2f}'))
        np.testing.assert_array_equal(actual,expected)
    raw=pd.read_csv(ROOT/'outputs/deliverable/tables/2/sensitivity_scenario_losses.csv')
    summary=pd.read_csv(ROOT/'outputs/deliverable/tables/2/sensitivity_summary.csv')
    for row in summary.itertuples():
        group=raw[(raw.setting==row.setting)&(raw.method==row.method)]
        assert len(group)==50 and group.scenario.nunique()==50
        np.testing.assert_allclose([group[row.metric].mean(),*group[row.metric].quantile([.1,.9]).to_numpy()],
                                  [row.mean,row.p10,row.p90],rtol=0,atol=1e-10)
    order=['recovery_30','reference','recovery_40','unmet_40','reference','unmet_60',
           'response_5','reference','response_10','report_early_2','reference','report_delay_2',
           'capacity_80','reference','capacity_120']
    means=summary[summary.metric=='cost'].pivot(index='setting',columns='method',values='mean')
    methods=['endoRL','exoRL','Genetic algorithm','Rule-based: normal flow','Rule-based: accessibility']
    latex=(ROOT/'outputs/deliverable/tables/2/table.tex').read_text(encoding='utf8')
    lines=[s for s in latex.splitlines() if '& \\textbf{' in s and re.match(r'(?:\d|\$)',s)]
    assert len(lines)==len(order)
    for line,setting in zip(lines,order):
        actual=[float(x) for x in re.findall(r'\d+\.\d+',line.split('&',1)[1])]
        expected=[];endo=means.loc[setting,'endoRL']
        for method in methods:
            mean=means.loc[setting,method];expected.append(float(f'{mean:.3f}'))
            if method!='endoRL':expected.append(float(f'{100*(mean-endo)/endo:.2f}'))
        np.testing.assert_array_equal(actual,expected)
    inference=pd.read_csv(ROOT/'outputs/deliverable/tables/3/constant_beta_wald_inference.csv',float_precision='round_trip').set_index(['agent','metric'])
    latex=(ROOT/'outputs/deliverable/tables/3/table.tex').read_text(encoding='utf8')
    lines=[line for line in latex.splitlines() if line.startswith('$')]
    terms=[('beta',3),('gamma',4),('combined_pp',2),('beta_only_pp',2),('history_only_pp',2)]
    assert len(lines)==len(terms)
    for line,(metric,digits) in zip(lines,terms):
        cells=line.split('&')
        for offset,agent in [(1,'endoRL'),(4,'exoRL')]:
            row=inference.loc[(agent,metric)]
            actual=[float(x) for x in re.findall(r'-?\d+\.\d+',cells[offset]+cells[offset+1])]
            expected=[float(f'{row[v]:.{digits}f}') for v in ['estimate','lower_95','upper_95']]
            np.testing.assert_array_equal(actual,expected)
            cell=cells[offset+2]
            scientific=re.search(r'([\d.]+)\\times10\^\{(-?\d+)\}',cell)
            if scientific:
                actual_p=float(scientific[1])*10**int(scientific[2]);expected_p=float(f'{row.p_wald:.2e}')
            else:
                actual_p=float(re.search(r'\d+\.\d+',cell)[0]);expected_p=float(f'{row.p_wald:.3f}')
            np.testing.assert_allclose(actual_p,expected_p,rtol=1e-15,atol=0)
            assert ('**' in cells[offset])==(row.p_wald<.01)
    return {'table_1_scenarios':250,'table_2_scenarios':len(raw),'table_3_estimates':len(inference),
            'all_printed_numbers':'match saved unrounded statistics',
            'table_3_refit':'Checked separately by the constant-beta redraw and round-trip CSV comparison.'}

def verify(science=False):
    saved=registry()
    for name,row in saved['files'].items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT):raise ValueError('Artifact outside workspace')
        if not p.is_file() or digest(p)!=row['sha256']:
            raise ValueError('Missing or changed accepted artifact: '+name)
    if digest(ROOT/saved['manuscript'])!=saved['manuscript_sha256']:
        raise ValueError('The manuscript changed after this publication snapshot')
    result={'accepted_artifacts':len(saved['files']),'results_figures':9,'method_figures':2,
            'tables':3,'exact_artifact_hashes_match':True,'statistics':table_statistics()}
    if science:
        from src.analysis.results import verify as verify_profile
        from src import config
        result['profiles']={name:verify_profile(name) for name in config.results_profiles()['profiles']}
    return result

def export(destination):
    verify();destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Export destination must be new: '+str(destination))
    destination.mkdir(parents=True)
    for name,row in registry()['files'].items():
        base='doc' if name.startswith('doc/') else 'outputs'
        relative=Path(name).relative_to(base);target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
        assert digest(target)==row['sha256']
    shutil.copy2(MANIFEST,destination/'manifest.json')
    return {'destination':str(destination),'kind':'Exact accepted artifact copy, not a simulation rerun'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','export']);p.add_argument('--output',type=Path);p.add_argument('--science',action='store_true')
    args=p.parse_args()
    if args.action=='export' and args.output is None:p.error('export requires --output')
    print(json.dumps(verify(args.science) if args.action=='verify' else export(args.output),ensure_ascii=False,indent=2))

if __name__=='__main__':main()

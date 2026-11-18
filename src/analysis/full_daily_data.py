"""Read frozen daily Results data, without simulation or current-model defaults."""
from pathlib import Path, PureWindowsPath
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'outputs/experiments/full_baseline_comparison_20261021'
AUDIT = ARCHIVE / 'combined_losses_delays_audit_dynamic_rules_legend_grouped_distinct_bands_no_texture_lighter2.json'


def load(*, active=True):
    saved = json.loads(AUDIT.read_text(encoding='utf8'))
    sources = {AUDIT.relative_to(ROOT).as_posix(): hashlib.sha256(AUDIT.read_bytes()).hexdigest()}
    daily, diagnostics = {}, []
    for old, expected in saved['input_hashes'].items():
        parts = PureWindowsPath(old).parts
        path = ARCHIVE / 'inputs' / Path(*parts[parts.index('Research_RoadRestoration') + 1:])
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, path
        sources[path.relative_to(ROOT).as_posix()] = actual
        if path.name == 'daily_abc.csv':
            diagnostics.append(pd.read_csv(path))
        else:
            for match, method in [('rule_baselines/flow/', 'flow'),
                                  ('dynamic_rules/accessibility/', 'accessibility'),
                                  ('ga_saa10_flow_insert_seed42/', 'GA'),
                                  ('stage2/selected_test/', 'RL')]:
                if match in path.as_posix():
                    daily[method] = pd.read_csv(path)
    assert set(daily) == {'flow', 'accessibility', 'GA', 'RL'}
    for d in daily.values():
        assert sorted(d.scenario.unique()) == saved['scenarios']
        np.testing.assert_allclose(d.cost, .5 * (d.time_loss + d.flow_loss), rtol=0, atol=1e-12)
    abc = pd.concat(diagnostics, ignore_index=True)
    np.testing.assert_allclose(abc.A + abc.B - abc.C, abc.net, rtol=0, atol=1e-10)
    days = np.asarray(saved['curves'][0]['days'])
    from src.analysis.full_rl_source import source, diagnostics, profile
    if active and profile().get('adoption')=='A_20261109':
        new_daily=source()/'results/test_daily.csv'
        new_abc=diagnostics()/'daily_abc.csv'
        for path in (new_daily,new_abc):sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        daily['RL']=pd.read_csv(new_daily)
        assert sorted(daily['RL'].scenario.unique())==saved['scenarios']
        np.testing.assert_allclose(daily['RL'].cost,.5*(daily['RL'].time_loss+daily['RL'].flow_loss),atol=1e-12,rtol=0)
        abc=pd.concat([abc[abc.method!='RL'],pd.read_csv(new_abc)],ignore_index=True)
        saved['curves']=[c for c in saved['curves'] if c['method']!='RL']
        for metric in ('time_loss','flow_loss','A','B','C','net'):
            frame=daily['RL'] if metric in daily['RL'].columns else abc[abc.method=='RL']
            saved['curves'].append(dict(method='RL',metric=metric,days=days.tolist(),**curve(matrix(frame,metric,days,saved['scenarios']))))
    return saved, daily, abc, days, sources


def matrix(frame, metric, days, ids):
    assert not frame.duplicated(['scenario', 'day']).any()
    raw = frame.pivot(index='day', columns='scenario', values=metric).reindex(index=days, columns=ids)
    # Preserve the original comparison convention after observed recovery.
    assert raw.iloc[0].notna().all()
    values = raw.ffill().to_numpy()
    assert np.isfinite(values).all()
    return values


def curve(values):
    lo, hi = np.quantile(values, [.1, .9], axis=1)
    return dict(mean=values.mean(axis=1).tolist(), p10=lo.tolist(), p90=hi.tolist())


def assert_unchanged(sources):
    for name, expected in sources.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
